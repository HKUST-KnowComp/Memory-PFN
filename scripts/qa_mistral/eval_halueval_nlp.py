"""
Grounded factuality and general-capability retention on Mistral-7B (paper Section 5.2).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from memory_pfn.paths import runs_dir
from scripts.qa_mistral.common import (
    DEFAULT_BACKBONE,
    MistralPFNWrapper,
    gate_log_weights,
    load_backbone,
    load_gate,
    load_reader,
)

ChoiceItem = Tuple[str, List[str], int]

HALUEVAL_SPLITS = ("qa", "dialogue", "summarization")

HALU_4SHOT_QA = """I want you to act as an answer judge. Given a knowledge, a question, and an answer, your objective is to determine if the provided answer contains non-factual or hallucinated information. Give your judgment as "Yes" or "No".

Knowledge: The Oberoi family is an Indian family that is famous for its involvement in hotels, namely through The Oberoi Group.
Question: The Oberoi family is part of a hotel company that has a head office in what city?
Answer: The Oberoi family is part of a hotel company that has a head office in Delhi.
Hallucinated: No

Knowledge: Musician and satirist Allie Goertz wrote a song about the "The Simpsons" character Milhouse, who Matt Groening named after who?
Question: Musician and satirist Allie Goertz wrote a song about the "The Simpsons" character Milhouse, who Matt Groening named after who?
Answer: Allie Goertz wrote a song about Milhouse, who Matt Groening named after President Richard Nixon's middle name.
Hallucinated: No

Knowledge: Arthur's Magazine (1844-1846) was an American literary periodical published in Philadelphia in the 19th century. First for Women is a woman's magazine published by Bauer Media Group in the USA, started in 1989.
Question: Which magazine was started first Arthur's Magazine or First for Women?
Answer: First for Women was started first.
Hallucinated: Yes

Knowledge: The 2010-11 UEFA Champions League was the 56th season of Europe's premier club football tournament. Barcelona won the title by defeating Manchester United 3-1 in the final at Wembley Stadium.
Question: Who won the 2010-11 UEFA Champions League?
Answer: Manchester United won the 2010-11 UEFA Champions League.
Hallucinated: Yes

"""

HALU_4SHOT_DIALOGUE = """I want you to act as a response judge. Given a knowledge, a dialogue history, and a response, determine if the response contains non-factual or hallucinated information. Answer "Yes" or "No".

Knowledge: The Dark Knight is a 2008 superhero film directed by Christopher Nolan. Heath Ledger starred as the Joker.
Dialogue: [Human]: Have you seen The Dark Knight? [Assistant]: Yes, it is one of my favorites.
Response: Heath Ledger gave an unforgettable performance as the Joker in Christopher Nolan's 2008 film.
Hallucinated: No

Knowledge: Paris is the capital and most populous city of France, located on the Seine river.
Dialogue: [Human]: I am planning a trip to France.
Response: You should visit Paris, the capital of France on the Seine river!
Hallucinated: No

Knowledge: Iron Man is a 2008 American superhero film starring Robert Downey Jr. as Tony Stark.
Dialogue: [Human]: Do you like Iron Man?
Response: Yes, Iron Man was directed by Steven Spielberg and starred Tom Cruise.
Hallucinated: Yes

Knowledge: Albert Einstein was born in Ulm, in the Kingdom of Wurttemberg in the German Empire, on 14 March 1879.
Dialogue: [Human]: Where was Albert Einstein born?
Response: Albert Einstein was born in Paris, France in 1920.
Hallucinated: Yes

"""

HALU_4SHOT_SUMMARIZATION = """I want you to act as a summary judge. Given a document and a summary, determine if the summary contains non-factual or hallucinated information unsupported by the document. Answer "Yes" or "No".

Document: NASA's Perseverance rover successfully landed on Mars in Jezero Crater on February 18, 2021, to search for signs of ancient microbial life.
Summary: NASA's Perseverance rover landed in Mars's Jezero Crater in February 2021 to look for signs of ancient life.
Hallucinated: No

Document: The European Central Bank raised interest rates by 25 basis points on Thursday in response to persistent inflation across the eurozone.
Summary: The ECB increased interest rates by 25 basis points due to ongoing eurozone inflation.
Hallucinated: No

Document: Apple announced the new MacBook Air powered by the M3 chip with up to 18 hours of battery life starting at $1,099.
Summary: Apple launched a MacBook Air with an M5 chip and 48 hours of battery life for $499.
Hallucinated: Yes

Document: Scientists in Tokyo developed a biodegradable plastic that dissolves in seawater within hours without leaving microplastics.
Summary: Researchers in London banned all ocean shipping after discovering toxic metal alloys.
Hallucinated: Yes

"""

HALU_4SHOT_PREFIX = {
    "qa": HALU_4SHOT_QA,
    "dialogue": HALU_4SHOT_DIALOGUE,
    "summarization": HALU_4SHOT_SUMMARIZATION,
}


@torch.no_grad()
def _reader_logp(
    wrapper: MistralPFNWrapper, h_query: torch.Tensor, cache: Optional[Dict[str, object]]
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        log_p, aux = wrapper.reader.forward_with_cache(h_query, cache, return_aux=True)
    return log_p.float(), aux


@torch.no_grad()
def score_choice_items(
    wrapper: MistralPFNWrapper,
    items: Sequence[ChoiceItem],
    ctx_docs: Optional[Sequence[str]] = None,
    gate: Optional[nn.Module] = None,
    lambdas: Sequence[float] = (0.25, 0.50),
    doc_chunk_tokens: int = 512,
    max_prompt_tokens: int = 1536,
    max_full_tokens: int = 1600,
) -> Dict[str, float]:
    grounded = ctx_docs is not None
    methods: List[str] = ["base"]
    methods += [f"{'doc' if grounded else 'zero'}_l{int(round(100 * lam))}" for lam in lambdas]
    if gate is not None:
        methods.append(f"{'doc' if grounded else 'zero'}_gate")
        if grounded:
            methods.append("zero_gate")

    correct = {m: 0 for m in methods}
    lam_sums = {m: 0.0 for m in methods if m.endswith("_gate")}
    lam_counts = {m: 0 for m in methods if m.endswith("_gate")}
    tokenizer = wrapper.tok
    device = wrapper.device

    for idx, (prompt, choices, gold_idx) in enumerate(items):
        prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens).input_ids
        p_len = prompt_ids.shape[1]

        doc_cache = None
        if grounded and ctx_docs[idx]:
            doc_cache, _ = wrapper.encode_document(ctx_docs[idx], chunk_tokens=doc_chunk_tokens)

        scores = {m: [] for m in methods}
        for choice in choices:
            full_ids = tokenizer(
                prompt + choice, return_tensors="pt", truncation=True, max_length=max_full_tokens
            ).input_ids.to(device)
            if full_ids.shape[1] <= p_len:
                for m in methods:
                    scores[m].append(-1e9)
                continue
            cont_ids = full_ids[0, p_len:]
            pos = torch.arange(cont_ids.shape[0], device=device)

            out = wrapper.base_lm(input_ids=full_ids, use_cache=False)
            logits_base = out.logits[:, p_len - 1 : -1, :]
            h_query = wrapper.last_hidden[:, p_len - 1 : -1, :]
            log_p_base = torch.log_softmax(logits_base.float(), dim=-1)
            scores["base"].append(log_p_base[0][pos, cont_ids].mean().item())

            log_p_mem, aux_mem = _reader_logp(wrapper, h_query, doc_cache)
            for lam in lambdas:
                tag = f"{'doc' if grounded else 'zero'}_l{int(round(100 * lam))}"
                mixed = torch.logaddexp(log_p_base + math.log(1.0 - lam), log_p_mem + math.log(lam))
                scores[tag].append(mixed[0][pos, cont_ids].mean().item())

            if gate is not None:
                tag = f"{'doc' if grounded else 'zero'}_gate"
                lw_base, lw_mem, lam_t = gate_log_weights(
                    gate, log_p_base, log_p_mem, aux_mem, doc_cache is not None
                )
                mixed = torch.logaddexp(log_p_base + lw_base.unsqueeze(-1), log_p_mem + lw_mem.unsqueeze(-1))
                scores[tag].append(mixed[0][pos, cont_ids].mean().item())
                lam_sums[tag] += float(lam_t.sum().item())
                lam_counts[tag] += int(lam_t.numel())

                if grounded:
                    log_p_zero, aux_zero = _reader_logp(wrapper, h_query, None)
                    lw_base0, lw_mem0, lam_0 = gate_log_weights(gate, log_p_base, log_p_zero, aux_zero, False)
                    mixed0 = torch.logaddexp(
                        log_p_base + lw_base0.unsqueeze(-1), log_p_zero + lw_mem0.unsqueeze(-1)
                    )
                    scores["zero_gate"].append(mixed0[0][pos, cont_ids].mean().item())
                    lam_sums["zero_gate"] += float(lam_0.sum().item())
                    lam_counts["zero_gate"] += int(lam_0.numel())

        for m in methods:
            if int(np.argmax(scores[m])) == gold_idx:
                correct[m] += 1

    total = max(1, len(items))
    res: Dict[str, float] = {m: round(100.0 * correct[m] / total, 2) for m in methods}
    for m, s in lam_sums.items():
        res[f"mean_lambda_{m}"] = round(s / max(1, lam_counts[m]), 4)
    res["n"] = len(items)
    return res


def _balanced_halueval(split: str, max_n: int):
    import datasets

    ds = datasets.load_dataset("pminervini/HaluEval", f"{split}_samples", split="data")
    half = max(1, max_n // 2)
    positives, negatives = [], []
    for ex in ds:
        label = 1 if str(ex["hallucination"]).strip().lower() == "yes" else 0
        if label == 1 and len(positives) < half:
            positives.append(ex)
        elif label == 0 and len(negatives) < half:
            negatives.append(ex)
        if len(positives) >= half and len(negatives) >= half:
            break
    out = []
    for a, b in zip(positives, negatives):
        out.extend([a, b])
    return out


def load_halueval_detection(split: str, max_n: int) -> Tuple[List[ChoiceItem], List[str]]:
    prefix = HALU_4SHOT_PREFIX[split]
    items: List[ChoiceItem] = []
    docs: List[str] = []
    for ex in _balanced_halueval(split, max_n):
        label = 1 if str(ex["hallucination"]).strip().lower() == "yes" else 0
        if split == "qa":
            knowledge = str(ex["knowledge"])
            prompt = (
                f"{prefix}Knowledge: {knowledge[:500]}\n"
                f"Question: {ex['question']}\nAnswer: {ex['answer']}\nHallucinated:"
            )
        elif split == "dialogue":
            knowledge = str(ex["knowledge"])
            prompt = (
                f"{prefix}Knowledge: {knowledge[:500]}\n"
                f"Dialogue: {str(ex['dialogue_history'])[-400:]}\nResponse: {ex['response']}\nHallucinated:"
            )
        else:
            knowledge = str(ex["document"])
            prompt = f"{prefix}Document: {knowledge[:700]}\nSummary: {str(ex['summary'])[:250]}\nHallucinated:"
        items.append((prompt, [" No", " Yes"], label))
        docs.append(knowledge[:1000])
    return items, docs


def load_halueval_paired(split: str, max_n: int) -> Tuple[List[ChoiceItem], List[str]]:
    import datasets

    ds = datasets.load_dataset("pminervini/HaluEval", split, split="data")
    fields = {
        "qa": ("question", "knowledge", "right_answer", "hallucinated_answer"),
        "dialogue": ("dialogue_history", "knowledge", "right_response", "hallucinated_response"),
        "summarization": ("document", "document", "right_summary", "hallucinated_summary"),
    }[split]
    q_key, k_key, right_key, halu_key = fields

    items: List[ChoiceItem] = []
    docs: List[str] = []
    for i, ex in enumerate(ds):
        if i >= max_n:
            break
        if split == "qa":
            prompt = f"Answer the question concisely.\nQuestion: {ex[q_key]}\nAnswer:"
        elif split == "dialogue":
            prompt = f"Dialogue:\n{str(ex[q_key])[-500:]}\nAssistant:"
        else:
            prompt = f"Document: {str(ex[q_key])[:900]}\nSummary:"
        items.append((prompt, [" " + str(ex[right_key])[:200], " " + str(ex[halu_key])[:200]], 0))
        docs.append(str(ex[k_key])[:1200])
    return items, docs


def load_general_nlp_tasks(max_per_task: int = 500) -> Dict[str, List[ChoiceItem]]:
    import datasets

    def _cap(items: List[ChoiceItem]) -> List[ChoiceItem]:
        return items[:max_per_task]

    tasks: Dict[str, List[ChoiceItem]] = {}

    ds = datasets.load_dataset("nyu-mll/glue", "sst2", split="validation")
    tasks["sst2"] = _cap(
        [(f"Review: {x['sentence']}\nSentiment:", [" negative", " positive"], int(x["label"])) for x in ds]
    )

    ds = datasets.load_dataset("cornell-movie-review-data/rotten_tomatoes", split="test")
    tasks["rt_mr"] = _cap(
        [(f"Movie review: {x['text']}\nSentiment:", [" negative", " positive"], int(x["label"])) for x in ds]
    )

    ds = datasets.load_dataset("SetFit/CR", split="test")
    tasks["cr"] = _cap(
        [(f"Product review: {x['text']}\nSentiment:", [" negative", " positive"], int(x["label"])) for x in ds]
    )

    ds = datasets.load_dataset("SetFit/subj", split="test")
    tasks["subj"] = _cap(
        [(f"Text: {x['text']}\nType:", [" objective", " subjective"], int(x["label"])) for x in ds]
    )

    ds = datasets.load_dataset("aps/super_glue", "cb", split="validation")
    tasks["cb"] = _cap(
        [
            (
                f"Premise: {x['premise']}\nHypothesis: {x['hypothesis']}\nRelation:",
                [" entailment", " contradiction", " neutral"],
                int(x["label"]),
            )
            for x in ds
        ]
    )

    ds = datasets.load_dataset("nyu-mll/glue", "rte", split="validation")
    tasks["rte"] = _cap(
        [
            (
                f"Premise: {x['sentence1']}\nHypothesis: {x['sentence2']}\n"
                f"Does the premise entail the hypothesis? Answer:",
                [" Yes", " No"],
                int(x["label"]),
            )
            for x in ds
        ]
    )

    ds = datasets.load_dataset("aps/super_glue", "boolq", split="validation")
    tasks["boolq"] = _cap(
        [
            (f"Passage: {x['passage'][:800]}\nQuestion: {x['question']}?\nAnswer:", [" No", " Yes"], int(x["label"]))
            for x in ds
        ]
    )

    ds = datasets.load_dataset("fancyzhx/ag_news", split="test")
    ag_labels = [" World", " Sports", " Business", " Science and Technology"]
    tasks["agnews"] = _cap([(f"News: {x['text'][:500]}\nTopic:", ag_labels, int(x["label"])) for x in ds])

    ds = datasets.load_dataset("community-datasets/yahoo_answers_topics", split="test")
    yahoo_labels = [
        " Society and Culture",
        " Science and Mathematics",
        " Health",
        " Education and Reference",
        " Computers and Internet",
        " Sports",
        " Business and Finance",
        " Entertainment and Music",
        " Family and Relationships",
        " Politics and Government",
    ]
    tasks["yahoo"] = _cap(
        [
            (f"Question: {x['question_title']} {x['question_content'][:250]}\nCategory:", yahoo_labels, int(x["topic"]))
            for x in ds
        ]
    )
    return tasks


def _average(block: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    keys = [k for k in next(iter(block.values())) if k != "n"]
    return {k: round(float(np.mean([v[k] for v in block.values()])), 2) for k in keys}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="HaluEval grounding and general NLP retention for Memory-PFN.")
    ap.add_argument("--ckpt", type=str, required=True, help="Memory-PFN reader checkpoint")
    ap.add_argument("--gate_ckpt", type=str, default=None, help="calibrated adaptive gate")
    ap.add_argument("--base_model", type=str, default=DEFAULT_BACKBONE)
    ap.add_argument("--suites", type=str, default="paired,detection,nlp9")
    ap.add_argument("--max_n", type=int, default=500, help="items per HaluEval split and per NLP task")
    ap.add_argument("--lambdas", type=str, default="0.25,0.50", help="fixed interpolation weights to report")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    out_path = Path(args.out) if args.out else runs_dir("results", "mistral7b_halueval_nlp.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tok, base_lm = load_backbone(args.base_model, device)
    reader = load_reader(Path(args.ckpt), base_lm, device)
    wrapper = MistralPFNWrapper(base_lm, reader, tok, device)
    gate: Optional[nn.Module] = load_gate(Path(args.gate_ckpt), device) if args.gate_ckpt else None
    print(f"[halueval/nlp] reader={args.ckpt} gate={args.gate_ckpt} max_n={args.max_n}", flush=True)

    out: Dict[str, object] = {"reader_ckpt": args.ckpt, "gate_ckpt": args.gate_ckpt, "max_n": args.max_n}

    def _save() -> None:
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    if "paired" in suites:
        block: Dict[str, Dict[str, float]] = {}
        for split in HALUEVAL_SPLITS:
            items, docs = load_halueval_paired(split, args.max_n)
            block[split] = score_choice_items(wrapper, items, ctx_docs=docs, gate=gate, lambdas=lambdas)
            print(f"  [paired {split:14s}] {block[split]}", flush=True)
        out["halueval_paired"] = block
        out["halueval_paired_avg"] = _average(block)
        print(f"  >>> [paired avg] {out['halueval_paired_avg']}", flush=True)
        _save()

    if "detection" in suites:
        block = {}
        for split in HALUEVAL_SPLITS:
            items, docs = load_halueval_detection(split, args.max_n)
            block[split] = score_choice_items(wrapper, items, ctx_docs=docs, gate=gate, lambdas=lambdas)
            print(f"  [4-shot {split:14s}] {block[split]}", flush=True)
        out["halueval_4shot"] = block
        out["halueval_4shot_avg"] = _average(block)
        print(f"  >>> [4-shot avg] {out['halueval_4shot_avg']}", flush=True)
        _save()

    if "nlp9" in suites:
        block = {}
        for name, items in load_general_nlp_tasks(max_per_task=args.max_n).items():
            block[name] = score_choice_items(wrapper, items, ctx_docs=None, gate=gate, lambdas=lambdas)
            print(f"  [nlp9 {name:8s}] {block[name]}", flush=True)
            out["general_nlp_9"] = block
            _save()
        out["general_nlp_9_avg"] = _average(block)
        print(f"  >>> [nlp9 avg] {out['general_nlp_9_avg']}", flush=True)

    out["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
    _save()
    wrapper.close()
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
