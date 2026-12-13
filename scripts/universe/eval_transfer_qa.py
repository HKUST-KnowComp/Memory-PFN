"""
Zero-shot cross-model QA transfer of Memory-PFN-Universe (paper Section 5.4, Table 5).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import string
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from memory_pfn.datasets.multi_llm import BACKBONE_REGISTRY, READER_INPUT_DIM, HostSpace
from memory_pfn.hooks import MLPInputCapturer
from memory_pfn.layers import rms_normalize_last
from memory_pfn.paths import data_dir, ensure_dir, runs_dir
from memory_pfn.support import corpus_meta
from memory_pfn.universe import MemoryPFNUniverse, build_isometric_pad

from .eval_transfer_lm import EXPERIMENTS, load_readers

TASKS: Sequence[str] = ("nq", "webqa")


def load_task_samples(task: str, data_root: Path, max_samples: int = 0) -> List[Dict]:
    out: List[Dict] = []
    if task == "nq":
        import datasets

        ds = datasets.load_dataset(str(data_root / "nq_open"), split="validation")
        for ex in ds:
            answers = list(set(ex["answer"]))
            if ")" in answers:
                continue
            out.append({"question": ex["question"], "answers": answers})
    elif task == "webqa":
        with open(data_root / task / "test.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                answers = ex["answer"]
                out.append({"question": ex["question"], "answers": answers if isinstance(answers, list) else [answers]})
    else:
        raise ValueError(f"unknown task {task!r}")
    return out[:max_samples] if max_samples > 0 else out


def load_retrieved_passages(path: Path, max_samples: int = 0) -> List[List[Dict[str, str]]]:
    out: List[List[Dict[str, str]]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.append(json.loads(line)["passages"])
            if max_samples > 0 and len(out) >= max_samples:
                break
    return out


def build_prompt(task: str, question: str) -> str:
    if task == "nq":
        q = question if question.endswith("?") else question + "?"
        q = q[0].lower() + q[1:]
        return f"Answer these questions:\nQuestion: {q}\nAnswer:"
    return f"Answer the questions:\n\nQuestion: {question}? The answer is:"


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(prediction: str, ground_truth: str) -> float:
    norm_pred, norm_gt = normalize_answer(prediction), normalize_answer(ground_truth)
    if norm_gt in ("yes", "no", "noanswer"):
        return 1.0 if norm_gt in norm_pred else 0.0
    pred_toks, gt_toks = norm_pred.split(), norm_gt.split()
    num_same = sum((Counter(pred_toks) & Counter(gt_toks)).values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gt_toks)
    return 2.0 * prec * rec / (prec + rec)


try:
    import regex as _regex

    _WORD_RE = _regex.compile(
        r"([\p{L}\p{N}\p{M}]+)|([^\p{Z}\p{C}])",
        flags=_regex.IGNORECASE | _regex.UNICODE | _regex.MULTILINE,
    )
except ImportError:
    _WORD_RE = re.compile(r"([A-Za-z0-9]+)|([^\s])", flags=re.IGNORECASE | re.UNICODE)


def _simple_tokens(text: str) -> List[str]:
    return [m.group().lower() for m in _WORD_RE.finditer(unicodedata.normalize("NFD", text))]


def has_answer(answers: Sequence[str], text: str) -> bool:
    text_toks = _simple_tokens(text)
    for ans in answers:
        ans_toks = _simple_tokens(str(ans))
        if not ans_toks:
            continue
        for s in range(len(text_toks) - len(ans_toks) + 1):
            if ans_toks == text_toks[s : s + len(ans_toks)]:
                return True
    return False


def score_task(task: str, samples: List[Dict], preds: List[str]) -> Dict[str, float]:
    if task == "nq":
        ems, f1s, subs = [], [], []
        for sample, pred in zip(samples, preds):
            answer_line = pred.split("\n")[0]
            ems.append(max(float(normalize_answer(answer_line) == normalize_answer(a)) for a in sample["answers"]))
            f1s.append(max(token_f1(answer_line, a) for a in sample["answers"]))
            subs.append(
                float(any(normalize_answer(a) in normalize_answer(answer_line) for a in sample["answers"]))
            )
        return {
            "n": len(samples),
            "EM": round(100.0 * float(np.mean(ems)), 2),
            "F1": round(100.0 * float(np.mean(f1s)), 2),
            "SubMatch": round(100.0 * float(np.mean(subs)), 2),
        }
    hits = [float(has_answer(s["answers"], p.strip())) for s, p in zip(samples, preds)]
    return {"n": len(samples), "Acc": round(100.0 * float(np.mean(hits)), 2)}


def build_host_space(lm, src_dim: int, device: torch.device, seed: int = 42) -> HostSpace:
    pad = (
        build_isometric_pad(src_dim, READER_INPUT_DIM, seed=seed, device=device)
        if src_dim != READER_INPUT_DIM
        else None
    )
    emb = rms_normalize_last(lm.model.embed_tokens.weight.detach().float().to(device))
    lm_head = lm.lm_head.weight.detach().float().to(device)
    lm_head = lm_head / torch.sqrt(lm_head.pow(2).mean()).clamp(min=1e-6)
    space = HostSpace(
        emb_normed=emb,
        lm_head_normed=lm_head,
        pad=pad,
        src_dim=src_dim,
        dst_dim=READER_INPUT_DIM,
        seed=seed,
    )
    space.emb_normed = space.lift(emb).to(torch.bfloat16)
    space.lm_head_normed = space.lift(lm_head).to(torch.bfloat16)
    return space


@torch.no_grad()
def encode_support(
    lm,
    tok,
    capturer: MLPInputCapturer,
    space: HostSpace,
    passages: List[Dict[str, str]],
    n_passages: int,
    passage_tokens: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    texts = [f"{p['title']}: {p['text']}" for p in passages[:n_passages]]
    tok.padding_side = "right"
    enc = tok(
        texts, padding="max_length", truncation=True, max_length=passage_tokens, return_tensors="pt"
    ).to(device)
    lm(input_ids=enc.input_ids, attention_mask=enc.attention_mask, use_cache=False)
    ctx_h = capturer.captured[:, :-1, :].reshape(1, -1, space.src_dim)
    ctx_h = space.lift(ctx_h).to(torch.bfloat16)
    ctx_w = enc.input_ids[:, 1:].reshape(1, -1)
    ctx_meta = corpus_meta(ctx_w.shape[1]).to(device).unsqueeze(0)
    return ctx_h, ctx_w, ctx_meta


@torch.no_grad()
def greedy_decode(
    lm,
    tok,
    capturer: MLPInputCapturer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    reader: Optional[MemoryPFNUniverse] = None,
    space: Optional[HostSpace] = None,
    support: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    lam: float = 0.0,
) -> str:
    out = lm(input_ids=prompt_ids, use_cache=True)
    past = out.past_key_values
    generated: List[torch.Tensor] = []
    for _ in range(max_new_tokens):
        logits = out.logits[:, -1:, :]
        if reader is None:
            next_lp = logits.float()
        else:
            ctx_h, ctx_w, ctx_meta = support
            q_h = space.lift(capturer.captured[:, -1:, :]).to(torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp_mem = reader(
                    q_h,
                    ctx_h,
                    ctx_w,
                    emb_weight_normed=space.emb_normed,
                    lm_head_normed=space.lm_head_normed,
                    ctx_meta=ctx_meta,
                )
            lp_host = F.log_softmax(logits.float(), dim=-1)
            next_lp = torch.logaddexp(lp_host + math.log(1.0 - lam), lp_mem.float() + math.log(lam))
        next_token = next_lp[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_token)
        piece = tok.decode(next_token[0].tolist(), skip_special_tokens=False)
        if int(next_token.item()) == tok.eos_token_id or "\n" in piece:
            break
        out = lm(input_ids=next_token, past_key_values=past, use_cache=True)
        past = out.past_key_values
    return tok.decode(torch.cat(generated, dim=1)[0].tolist(), skip_special_tokens=True).strip()


@torch.no_grad()
def eval_backbone_task(
    backbone: str,
    task: str,
    readers: Dict[str, MemoryPFNUniverse],
    data_root: Path,
    retrieval_dir: Path,
    device: torch.device,
    args,
    results: Dict[str, Dict[str, Dict[str, float]]],
    out_json: Path,
) -> None:
    t0 = time.time()
    info = BACKBONE_REGISTRY[backbone]
    hf_id = str(info["hf_id"])
    src_dim = int(info["dim"])
    section = f"{backbone}_{task}"
    results.setdefault(section, {})

    samples = load_task_samples(task, data_root, max_samples=args.n_samples)
    passages = load_retrieved_passages(retrieval_dir / f"{task}_top64.jsonl", max_samples=len(samples))
    print(
        f"\n[{section}] {hf_id} (D={src_dim} -> {READER_INPUT_DIM}, V={info['vocab']}) "
        f"on {len(samples)} questions",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=torch.bfloat16).to(device).eval()
    capturer = MLPInputCapturer(lm, layer_idx=-1)
    space = build_host_space(lm, src_dim, device, seed=args.isometry_seed)

    def _flush() -> None:
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if "base" not in results[section]:
        preds = [
            greedy_decode(
                lm,
                tok,
                capturer,
                tok(build_prompt(task, s["question"]), return_tensors="pt").input_ids.to(device),
                args.max_new_tokens,
            )
            for s in samples
        ]
        results[section]["base"] = score_task(task, samples, preds)
        print(f"  [{section} base] {results[section]['base']}", flush=True)
        _flush()

    combos = [
        (name, lam, f"{name}_l{int(round(lam * 100))}")
        for name in readers
        for lam in args.lambdas
        if f"{name}_l{int(round(lam * 100))}" not in results[section]
    ]
    if combos:
        print(f"  [{section}] {len(combos)} (checkpoint, lambda) combinations to run", flush=True)
        preds_by_tag: Dict[str, List[str]] = {tag: [] for _, _, tag in combos}
        t_loop = time.time()
        for idx, (sample, sample_passages) in enumerate(zip(samples, passages)):
            support = encode_support(
                lm, tok, capturer, space, sample_passages, args.n_passages, args.passage_tokens, device
            )
            prompt_ids = tok(build_prompt(task, sample["question"]), return_tensors="pt").input_ids.to(device)
            for name, lam, tag in combos:
                preds_by_tag[tag].append(
                    greedy_decode(
                        lm,
                        tok,
                        capturer,
                        prompt_ids,
                        args.max_new_tokens,
                        reader=readers[name],
                        space=space,
                        support=support,
                        lam=lam,
                    )
                )
            if (idx + 1) % 100 == 0 or (idx + 1) == len(samples):
                print(f"    [{section}] {idx + 1}/{len(samples)} ({time.time() - t_loop:.0f}s)", flush=True)

        for _, _, tag in combos:
            results[section][tag] = score_task(task, samples, preds_by_tag[tag])
            print(f"  [{section} {tag}] {results[section][tag]}", flush=True)
        _flush()

    capturer.close()
    del lm, space
    torch.cuda.empty_cache()
    print(f"[{section}] done in {time.time() - t0:.0f}s", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--ckpt_root", type=str, default=None, help="reader checkpoints (default: $PFN_RUNS_DIR/memory_pfn_universe)")
    p.add_argument("--qa_data", type=str, default=None, help="benchmark root (default: $PFN_DATA_DIR/qa_benchmarks)")
    p.add_argument("--retrieval", type=str, default=None, help="retrieved passages (default: $PFN_DATA_DIR/qa_retrieved_wiki)")
    p.add_argument("--out", type=str, default=None, help="result JSON (default: <ckpt_root>/transfer_qa.json)")
    p.add_argument("--exps", type=str, default=",".join(EXPERIMENTS))
    p.add_argument("--backbones", type=str, default="qwen25,llama3", help="target backbones, both unseen in training")
    p.add_argument("--tasks", type=str, default=",".join(TASKS))
    p.add_argument(
        "--lambdas",
        type=str,
        default="0.20,0.35,0.50",
        help="interpolation weights; the reported WebQA runs used 0.20 and 0.35 only",
    )
    p.add_argument("--n_samples", type=int, default=500)
    p.add_argument("--n_passages", type=int, default=16, help="retrieved passages per question in the support set")
    p.add_argument("--passage_tokens", type=int, default=256)
    p.add_argument("--max_new_tokens", type=int, default=15)
    p.add_argument("--isometry_seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    args.lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    device = torch.device(f"cuda:{args.gpu}")
    ckpt_root = Path(args.ckpt_root) if args.ckpt_root else runs_dir("memory_pfn_universe")
    qa_root = Path(args.qa_data) if args.qa_data else data_dir("qa_benchmarks")
    retrieval_dir = Path(args.retrieval) if args.retrieval else data_dir("qa_retrieved_wiki")
    out_json = Path(args.out) if args.out else ckpt_root / "transfer_qa.json"
    ensure_dir(out_json.parent)

    readers = load_readers(ckpt_root, [x.strip() for x in args.exps.split(",") if x.strip()], device)
    if not readers:
        raise FileNotFoundError(f"no reader checkpoints found under {ckpt_root}")

    results: Dict[str, Dict[str, Dict[str, float]]] = (
        json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    )
    for backbone in [x.strip() for x in args.backbones.split(",") if x.strip()]:
        for task in [x.strip() for x in args.tasks.split(",") if x.strip()]:
            eval_backbone_task(
                backbone, task, readers, qa_root, retrieval_dir, device, args, results, out_json
            )

    print(f"wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
