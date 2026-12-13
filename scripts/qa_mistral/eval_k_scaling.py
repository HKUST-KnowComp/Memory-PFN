"""
Retrieval-depth scaling for Memory-PFN on Mistral-7B (paper Section 5.3, Figure 6(b,c)).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from memory_pfn.paths import data_dir, runs_dir
from scripts.qa_mistral.common import (
    DEFAULT_BACKBONE,
    MistralPFNWrapper,
    load_backbone,
    load_reader,
    load_retrieved_passages,
    load_task_samples,
    run_qa_task,
)

TASK_LAMBDA = {"nq": 0.55, "webqa": 0.50}
SHALLOW_LAMBDA = 0.25
DEFAULT_K_VALUES = (0, 1, 2, 4, 8, 16, 32)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="QA accuracy as a function of retrieval depth K.")
    ap.add_argument("--ckpt", type=str, required=True, help="Memory-PFN reader checkpoint")
    ap.add_argument("--base_model", type=str, default=DEFAULT_BACKBONE)
    ap.add_argument("--data_root", type=str, default=None, help="QA splits (default: $PFN_DATA_DIR/qa_benchmarks)")
    ap.add_argument("--retrieval_dir", type=str, default=None, help="retrieved passages (default: $PFN_DATA_DIR/qa_retrieved_wiki)")
    ap.add_argument("--task", type=str, required=True, choices=sorted(TASK_LAMBDA))
    ap.add_argument("--k_values", type=str, default=",".join(str(k) for k in DEFAULT_K_VALUES))
    ap.add_argument("--n_samples", type=int, default=500)
    ap.add_argument("--chunk_tokens", type=int, default=256)
    ap.add_argument("--empty_memory_at_k0", action="store_true", help="use M = 0 at K = 0 instead of one passage")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    k_values: List[int] = [int(k) for k in args.k_values.split(",") if k.strip()]

    data_root = Path(args.data_root) if args.data_root else data_dir("qa_benchmarks")
    retrieval_dir = Path(args.retrieval_dir) if args.retrieval_dir else data_dir("qa_retrieved_wiki")
    out_path = Path(args.out) if args.out else runs_dir("results", f"mistral7b_k_scaling_{args.task}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: Dict[str, object] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"task": args.task, "memory_pfn": {}}
    )
    results.setdefault("memory_pfn", {})

    tok, base_lm = load_backbone(args.base_model, device)
    reader = load_reader(Path(args.ckpt), base_lm, device)
    wrapper = MistralPFNWrapper(base_lm, reader, tok, device)

    samples = load_task_samples(args.task, data_root)[: args.n_samples]
    passages = load_retrieved_passages(retrieval_dir / f"{args.task}_top64.jsonl", max_samples=args.n_samples)
    task_lambda = TASK_LAMBDA[args.task]

    for k in k_values:
        key = f"k{k}"
        if key in results["memory_pfn"]:
            print(f"  [{args.task} K={k:2d}] already done: {results['memory_pfn'][key]}", flush=True)
            continue
        top_k = 0 if (k == 0 and args.empty_memory_at_k0) else max(1, k)
        lmbda = SHALLOW_LAMBDA if k == 0 else task_lambda
        batch_size = 4 if k >= 32 else 8
        res = run_qa_task(
            args.task,
            samples,
            passages,
            wrapper,
            top_k=top_k,
            chunk_tokens=args.chunk_tokens,
            lmbda=lmbda,
            batch_size=batch_size,
        )
        res["top_k"] = top_k
        res["lambda"] = lmbda
        results["memory_pfn"][key] = res
        print(f"  [{args.task} K={k:2d}] {res}", flush=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    wrapper.close()
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
