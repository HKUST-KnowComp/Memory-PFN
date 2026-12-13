"""
Open-domain QA evaluation for Memory-PFN on Mistral-7B (paper Section 5.2, Table 2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from memory_pfn.paths import data_dir, runs_dir
from scripts.qa_mistral.common import (
    DEFAULT_BACKBONE,
    GENERATIVE_TASKS,
    MistralPFNWrapper,
    load_backbone,
    load_gate,
    load_reader,
    load_retrieved_passages,
    load_task_samples,
    run_qa_task,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Open-domain QA evaluation for Memory-PFN on Mistral-7B.")
    ap.add_argument("--ckpt", type=str, required=True, help="Memory-PFN reader checkpoint")
    ap.add_argument("--gate_ckpt", type=str, default=None, help="calibrated adaptive gate (required for --methods gate)")
    ap.add_argument("--base_model", type=str, default=DEFAULT_BACKBONE)
    ap.add_argument("--data_root", type=str, default=None, help="QA splits (default: $PFN_DATA_DIR/qa_benchmarks)")
    ap.add_argument("--retrieval_dir", type=str, default=None, help="retrieved passages (default: $PFN_DATA_DIR/qa_retrieved_wiki)")
    ap.add_argument("--tasks", type=str, default=",".join(GENERATIVE_TASKS))
    ap.add_argument("--methods", type=str, default="fixed,gate")
    ap.add_argument("--top_k", type=int, default=16, help="retrieved passages per question")
    ap.add_argument("--chunk_tokens", type=int, default=256, help="tokens kept per retrieved passage")
    ap.add_argument("--lmbda", type=float, default=0.5, help="interpolation weight of the fixed variant")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_samples", type=int, default=0, help="0 evaluates the full split")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}")

    data_root = Path(args.data_root) if args.data_root else data_dir("qa_benchmarks")
    retrieval_dir = Path(args.retrieval_dir) if args.retrieval_dir else data_dir("qa_retrieved_wiki")
    out_path = Path(args.out) if args.out else runs_dir("results", "mistral7b_qa.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tasks: List[str] = [t.strip() for t in args.tasks.split(",") if t.strip()]
    methods: List[str] = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = set(methods) - {"fixed", "gate"}
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    if "gate" in methods and not args.gate_ckpt:
        raise ValueError("--gate_ckpt is required when 'gate' is in --methods")

    results: Dict[str, Dict] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    tok, base_lm = load_backbone(args.base_model, device)
    reader = load_reader(Path(args.ckpt), base_lm, device)
    wrapper = MistralPFNWrapper(base_lm, reader, tok, device)
    gate: Optional[nn.Module] = load_gate(Path(args.gate_ckpt), device) if "gate" in methods else None
    print(f"[qa] reader={args.ckpt} top_k={args.top_k} tasks={tasks} methods={methods}", flush=True)

    for task in tasks:
        retrieval_path = retrieval_dir / f"{task}_top64.jsonl"
        if not retrieval_path.exists():
            print(f"[qa] skip {task}: no retrieval file at {retrieval_path}", flush=True)
            continue
        samples = load_task_samples(task, data_root, max_samples=args.max_samples or None)
        passages = load_retrieved_passages(retrieval_path, max_samples=len(samples))
        results.setdefault(task, {})
        print(f"\n=== {task} (n={len(samples)}) ===", flush=True)

        for method in methods:
            if method in results[task]:
                print(f"  [{task} | {method}] already done: {results[task][method]}", flush=True)
                continue
            wrapper.reset_lambda_stats()
            res = run_qa_task(
                task,
                samples,
                passages,
                wrapper,
                top_k=args.top_k,
                chunk_tokens=args.chunk_tokens,
                lmbda=args.lmbda,
                gate=gate if method == "gate" else None,
                batch_size=args.batch_size,
            )
            results[task][method] = res
            print(f"  [{task} | {method}] {res}", flush=True)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    wrapper.close()
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
