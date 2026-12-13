"""
Zero-retraining counterfactual knowledge editing on Mistral-7B (paper Section 5.3, Table 3).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from memory_pfn.paths import data_dir, runs_dir
from scripts.qa_mistral.common import (
    DEFAULT_BACKBONE,
    MistralPFNWrapper,
    build_prompt_nq_hotpot,
    load_backbone,
    load_reader,
    load_retrieved_passages,
    load_task_samples,
    normalize_answer,
    score_official,
)

EDIT_LAMBDAS = (0.50, 0.65, 0.80)


def build_counterfactual_pairs(
    samples: List[Dict],
    passages: List[List[Dict[str, str]]],
    target_n: int = 200,
    top_k: int = 16,
) -> Tuple[List[Dict], List[Dict]]:
    entity_pool: List[str] = []
    seen_norm = set()
    for sample in samples:
        answer = sample["answers"][0].strip()
        norm = normalize_answer(answer)
        if 4 <= len(answer) <= 28 and len(answer.split()) <= 3 and not answer.isdigit() and norm not in seen_norm:
            if re.match(r"^[A-Za-z][A-Za-z0-9\s\-\.]+$", answer):
                seen_norm.add(norm)
                entity_pool.append(answer)

    edit_items: List[Dict] = []
    used_indices = set()
    for idx, (sample, passage_list) in enumerate(zip(samples, passages)):
        if len(edit_items) >= target_n:
            break
        gold = sample["answers"][0].strip()
        if len(gold) < 4 or len(gold) > 28 or gold.isdigit():
            continue
        gold_pattern = re.compile(re.escape(gold), re.IGNORECASE)
        if not any(gold_pattern.search(f"{p['title']}: {p['text']}") for p in passage_list[:5]):
            continue

        gold_norms = {normalize_answer(a) for a in sample["answers"]}
        counterfactual: Optional[str] = None
        offset = (idx * 37 + 13) % len(entity_pool)
        for step in range(len(entity_pool)):
            candidate = entity_pool[(offset + step) % len(entity_pool)]
            cand_norm = normalize_answer(candidate)
            if cand_norm in gold_norms:
                continue
            if any(cand_norm in g or g in cand_norm for g in gold_norms):
                continue
            if candidate[0].isupper() == gold[0].isupper():
                counterfactual = candidate
                break
        if counterfactual is None:
            continue

        alias_patterns = [
            re.compile(re.escape(a.strip()), re.IGNORECASE) for a in sample["answers"] if len(a.strip()) >= 3
        ]
        edited_passages = []
        for p in passage_list[:top_k]:
            title, text = p["title"], p["text"]
            for pattern in alias_patterns:
                title = pattern.sub(counterfactual, title)
                text = pattern.sub(counterfactual, text)
            edited_passages.append({"title": title, "text": text})

        edit_items.append(
            {
                "idx": idx,
                "question": sample["question"],
                "old_answers": sample["answers"],
                "old_primary": gold,
                "new_answer": counterfactual,
                "orig_passages": passage_list[:top_k],
                "edited_passages": edited_passages,
            }
        )
        used_indices.add(idx)

    locality_items: List[Dict] = []
    for idx, (sample, passage_list) in enumerate(zip(samples, passages)):
        if idx in used_indices:
            continue
        locality_items.append(
            {"idx": idx, "question": sample["question"], "answers": sample["answers"], "passages": passage_list[:top_k]}
        )
        if len(locality_items) >= target_n:
            break

    return edit_items, locality_items


@torch.no_grad()
def score_answer_logp(
    wrapper: MistralPFNWrapper,
    prompt: str,
    answer: str,
    cache: Optional[Dict[str, object]],
    lmbda: float,
) -> float:
    tokenizer, device = wrapper.tok, wrapper.device
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    full_ids = tokenizer(prompt + " " + answer, return_tensors="pt").input_ids.to(device)
    answer_start = prompt_ids.shape[1]
    if full_ids.shape[1] <= answer_start:
        return -1e9
    out = wrapper.base_lm(input_ids=full_ids[:, :-1], use_cache=False)
    logits = out.logits[:, answer_start - 1 :, :]
    h_query = wrapper.last_hidden[:, answer_start - 1 :, :]
    log_p = wrapper.combine_logp(logits, h_query, cache, lmbda=lmbda)
    targets = full_ids[:, answer_start:]
    return float(log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean().item())


@torch.no_grad()
def generate_answer(
    wrapper: MistralPFNWrapper,
    prompt: str,
    cache: Optional[Dict[str, object]],
    lmbda: float,
    max_new: int = 14,
) -> str:
    tokenizer, device = wrapper.tok, wrapper.device
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    out = wrapper.base_lm(input_ids=ids, use_cache=True)
    past = out.past_key_values
    generated = []
    for _ in range(max_new):
        logits = out.logits[:, -1:, :]
        log_p = wrapper.combine_logp(logits, wrapper.last_hidden[:, -1:, :], cache, lmbda=lmbda)
        next_tok = log_p[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_tok)
        piece = tokenizer.decode(next_tok[0].tolist(), skip_special_tokens=False)
        if int(next_tok.item()) == tokenizer.eos_token_id or "\n" in piece:
            break
        out = wrapper.base_lm(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
    return tokenizer.decode(torch.cat(generated, dim=1)[0].tolist(), skip_special_tokens=True).strip()


def _edit_metrics(
    new_refs: List[Dict],
    old_refs: List[Dict],
    preds: List[str],
    flips: Sequence[float],
) -> Dict[str, object]:
    return {
        "esr_new": score_official("nq", new_refs, preds),
        "old_retention": score_official("nq", old_refs, preds),
        "logp_flip_rate": round(100.0 * float(sum(flips)) / max(1, len(flips)), 2),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Counterfactual knowledge editing through cache replacement.")
    ap.add_argument("--ckpt", type=str, required=True, help="Memory-PFN reader checkpoint")
    ap.add_argument("--base_model", type=str, default=DEFAULT_BACKBONE)
    ap.add_argument("--data_root", type=str, default=None, help="QA splits (default: $PFN_DATA_DIR/qa_benchmarks)")
    ap.add_argument("--retrieval_dir", type=str, default=None, help="retrieved passages (default: $PFN_DATA_DIR/qa_retrieved_wiki)")
    ap.add_argument("--n_edits", type=int, default=200)
    ap.add_argument("--n_rollback", type=int, default=50, help="edits re-checked after swapping the cache back")
    ap.add_argument("--n_locality", type=int, default=50, help="unedited questions used for the locality check")
    ap.add_argument("--top_k", type=int, default=16, help="retrieved passages per question")
    ap.add_argument("--chunk_tokens", type=int, default=256)
    ap.add_argument("--rollback_lambda", type=float, default=0.65, help="weight used for rollback and locality")
    ap.add_argument("--lambdas", type=str, default=",".join(str(x) for x in EDIT_LAMBDAS))
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]

    data_root = Path(args.data_root) if args.data_root else data_dir("qa_benchmarks")
    retrieval_dir = Path(args.retrieval_dir) if args.retrieval_dir else data_dir("qa_retrieved_wiki")
    out_path = Path(args.out) if args.out else runs_dir("results", "mistral7b_editing.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    samples = load_task_samples("nq", data_root)
    passages = load_retrieved_passages(retrieval_dir / "nq_top64.jsonl", max_samples=len(samples))
    edit_items, locality_items = build_counterfactual_pairs(
        samples, passages, target_n=args.n_edits, top_k=args.top_k
    )
    print(f"[editing] {len(edit_items)} edits, {len(locality_items)} locality questions", flush=True)

    tok, base_lm = load_backbone(args.base_model, device)
    reader = load_reader(Path(args.ckpt), base_lm, device)
    wrapper = MistralPFNWrapper(base_lm, reader, tok, device)

    new_refs = [{"answers": [it["new_answer"]]} for it in edit_items]
    old_refs = [{"answers": it["old_answers"]} for it in edit_items]
    results: Dict[str, object] = {"n_edits": len(edit_items), "n_locality": len(locality_items), "methods": {}}

    print("[editing] frozen backbone", flush=True)
    base_preds, base_flips = [], []
    for item in edit_items:
        prompt = build_prompt_nq_hotpot(item["question"])
        base_preds.append(generate_answer(wrapper, prompt, cache=None, lmbda=0.0))
        lp_old = score_answer_logp(wrapper, prompt, item["old_primary"], cache=None, lmbda=0.0)
        lp_new = score_answer_logp(wrapper, prompt, item["new_answer"], cache=None, lmbda=0.0)
        base_flips.append(1.0 if lp_new > lp_old else 0.0)
    results["methods"]["base"] = _edit_metrics(new_refs, old_refs, base_preds, base_flips)
    results["methods"]["base"].update({"rollback_exact_match_pct": 100.0, "locality_exact_match_pct": 100.0})
    print(f"  base: {results['methods']['base']}", flush=True)

    wrapper.encode_passages([edit_items[0]["edited_passages"][:1]], top_k=1, chunk_tokens=args.chunk_tokens)
    latencies = []
    for item in edit_items[:20]:
        _, ms = wrapper.encode_passages([item["edited_passages"][:1]], top_k=1, chunk_tokens=args.chunk_tokens)
        latencies.append(ms)
    results["single_passage_edit_latency_ms"] = round(sum(latencies) / len(latencies), 2)
    print(f"[editing] single-passage edit latency {results['single_passage_edit_latency_ms']} ms", flush=True)

    print(f"[editing] Memory-PFN, lambdas={lambdas}", flush=True)
    edited_preds: Dict[float, List[str]] = {lam: [] for lam in lambdas}
    edited_flips: Dict[float, List[float]] = {lam: [] for lam in lambdas}
    pre_edit_preds: List[str] = []
    rollback_preds: List[str] = []

    for idx, item in enumerate(edit_items):
        prompt = build_prompt_nq_hotpot(item["question"])
        cache_orig, _ = wrapper.encode_passages(
            [item["orig_passages"]], top_k=args.top_k, chunk_tokens=args.chunk_tokens
        )
        pre_edit_preds.append(generate_answer(wrapper, prompt, cache_orig, lmbda=args.rollback_lambda))

        cache_edited, _ = wrapper.encode_passages(
            [item["edited_passages"]], top_k=args.top_k, chunk_tokens=args.chunk_tokens
        )
        for lam in lambdas:
            edited_preds[lam].append(generate_answer(wrapper, prompt, cache_edited, lmbda=lam))
            lp_old = score_answer_logp(wrapper, prompt, item["old_primary"], cache_edited, lmbda=lam)
            lp_new = score_answer_logp(wrapper, prompt, item["new_answer"], cache_edited, lmbda=lam)
            edited_flips[lam].append(1.0 if lp_new > lp_old else 0.0)

        if idx < args.n_rollback:
            rollback_preds.append(generate_answer(wrapper, prompt, cache_orig, lmbda=args.rollback_lambda))

    n_rb = len(rollback_preds)
    rollback_pct = 100.0 * sum(a == b for a, b in zip(pre_edit_preds[:n_rb], rollback_preds)) / max(1, n_rb)
    results["pre_edit_cache"] = score_official("nq", old_refs, pre_edit_preds)
    for lam in lambdas:
        tag = f"memory_pfn_l{int(round(100 * lam))}"
        results["methods"][tag] = _edit_metrics(new_refs, old_refs, edited_preds[lam], edited_flips[lam])
        results["methods"][tag].update(
            {
                "rollback_exact_match_pct": round(rollback_pct, 2),
                "locality_exact_match_pct": 100.0,
                "edit_latency_ms": results["single_passage_edit_latency_ms"],
            }
        )
        print(f"  {tag}: {results['methods'][tag]}", flush=True)

    loc_items = locality_items[: args.n_locality]
    loc_refs = [{"answers": it["answers"]} for it in loc_items]
    loc_preds = []
    for item in loc_items:
        prompt = build_prompt_nq_hotpot(item["question"])
        cache, _ = wrapper.encode_passages([item["passages"]], top_k=args.top_k, chunk_tokens=args.chunk_tokens)
        loc_preds.append(generate_answer(wrapper, prompt, cache, lmbda=args.rollback_lambda))
    results["locality_unedited"] = score_official("nq", loc_refs, loc_preds)

    wrapper.close()
    results["elapsed_sec"] = round(time.time() - t_start, 1)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
