"""
Zero-shot language-modeling transfer of Memory-PFN-Universe (paper Section 5.4, Table 4).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from memory_pfn.datasets.multi_llm import TRANSFER_BACKBONES, HostSpace, TransferEvalStore
from memory_pfn.losses import evaluate_joint_ppl
from memory_pfn.paths import data_dir, ensure_dir, runs_dir
from memory_pfn.universe import MemoryPFNUniverse

EXPERIMENTS: Sequence[str] = (
    "single_mistral_ortho0",
    "single_mistral_ortho100",
    "universal_3model_ortho100",
)

LAMBDA_SWEEP: List[float] = [0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 1.0]

ISOMETRY_SEEDS: Sequence[int] = (42, 123, 999)


def load_readers(
    ckpt_root: Path,
    exp_names: Sequence[str],
    device: torch.device,
) -> Dict[str, MemoryPFNUniverse]:
    readers: Dict[str, MemoryPFNUniverse] = {}
    for name in exp_names:
        ckpt_path = ckpt_root / name / "best.pt"
        if not ckpt_path.exists():
            print(f"  [skip] no checkpoint at {ckpt_path}", flush=True)
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_key = "model_state_dict" if "model_state_dict" in ckpt else "model"
        reader = MemoryPFNUniverse.from_config(ckpt["config"]).to(device).eval()
        reader.load_state_dict(ckpt[state_key], strict=True)
        readers[name] = reader
        print(f"  [load] {name}: {reader.num_trainable_parameters:,} trainable parameters", flush=True)
    return readers


@torch.no_grad()
def evaluate_backbone(
    readers: Dict[str, MemoryPFNUniverse],
    store: TransferEvalStore,
    space: HostSpace,
    n_neighbors: int,
) -> Dict[str, object]:
    base_lp: List[torch.Tensor] = []
    mem_lp: Dict[str, List[torch.Tensor]] = {name: [] for name in readers}

    for i in range(store.n_test):
        q_h, q_w, q_lp = store.query(i, space)
        c_h, c_w, c_m = store.support(i, space, n_neighbors=n_neighbors)
        base_lp.append(q_lp.squeeze(0).float().cpu())
        for name, reader in readers.items():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_p = reader(
                    q_h,
                    c_h,
                    c_w,
                    emb_weight_normed=space.emb_normed,
                    lm_head_normed=space.lm_head_normed,
                    ctx_meta=c_m,
                )
            lp_true = log_p.float().gather(-1, q_w.unsqueeze(-1)).squeeze(-1)
            mem_lp[name].append(lp_true.squeeze(0).cpu())

    b_lp = torch.cat(base_lp)
    per_reader: Dict[str, Dict[str, float]] = {}
    out: Dict[str, object] = {
        "n_blocks": store.n_test,
        "base_ppl": round(math.exp(-b_lp.mean().item()), 4),
        "readers": per_reader,
    }
    for name in readers:
        grid = evaluate_joint_ppl(b_lp, torch.cat(mem_lp[name]), lambdas=LAMBDA_SWEEP)
        per_reader[name] = {
            "best_joint_ppl": grid["best_joint_ppl"],
            "best_lambda": grid["best_lambda"],
            "joint_ppl_lambda_0.25": grid["lambda_0.25"],
            "standalone_ppl": grid["standalone_ppl"],
        }
    return out


def run_transfer_lm(
    ckpt_root: Path,
    data_root: Path,
    device: torch.device,
    exp_names: Sequence[str] = EXPERIMENTS,
    backbones: Sequence[str] = TRANSFER_BACKBONES,
    max_eval_blocks: int = 256,
    n_neighbors: int = 8,
    isometry_seeds: Sequence[int] = ISOMETRY_SEEDS,
    out_json: Optional[Path] = None,
) -> Dict[str, object]:
    readers = load_readers(ckpt_root, exp_names, device)
    if not readers:
        raise FileNotFoundError(f"no reader checkpoints found under {ckpt_root}")

    results: Dict[str, object] = {
        "trainable_params": {n: m.num_trainable_parameters for n, m in readers.items()},
        "n_neighbor_blocks": n_neighbors,
        "backbones": {},
        "isometry_seed_check": {},
    }

    for key in backbones:
        store_dir = data_root / f"eval_{key}"
        if not (store_dir / "DONE.json").exists():
            print(f"  [skip] no evaluation store at {store_dir}", flush=True)
            continue
        store = TransferEvalStore(store_dir, device, max_blocks=max_eval_blocks)
        space = store.host_space(seed=isometry_seeds[0])
        entry = evaluate_backbone(readers, store, space, n_neighbors)
        entry.update(
            {
                "hf_id": store.hf_id,
                "hidden_dim": store.src_dim,
                "vocab": store.vocab,
                "seen_in_training": store.seen_in_training,
            }
        )
        results["backbones"][key] = entry
        print(f"  [transfer {key:8s}] {json.dumps(entry['readers'])}", flush=True)

        if store.src_dim != store.dst_dim and len(isometry_seeds) > 1:
            per_seed = {f"seed{isometry_seeds[0]}": entry["readers"]}
            for seed in isometry_seeds[1:]:
                alt = evaluate_backbone(readers, store, store.host_space(seed=seed), n_neighbors)
                per_seed[f"seed{seed}"] = alt["readers"]
            results["isometry_seed_check"][key] = per_seed
            print(f"  [isometry check {key}] {json.dumps(per_seed)}", flush=True)

    if out_json is not None:
        ensure_dir(out_json.parent)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"wrote {out_json}", flush=True)
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--ckpt_root", type=str, default=None, help="reader checkpoints (default: $PFN_RUNS_DIR/memory_pfn_universe)")
    p.add_argument("--data", type=str, default=None, help="multi-backbone stores (default: $PFN_DATA_DIR/multi_llm)")
    p.add_argument("--out", type=str, default=None, help="result JSON (default: <ckpt_root>/transfer_lm.json)")
    p.add_argument("--exps", type=str, default=",".join(EXPERIMENTS))
    p.add_argument("--backbones", type=str, default=",".join(TRANSFER_BACKBONES))
    p.add_argument("--max_eval_blocks", type=int, default=256)
    p.add_argument("--n_neighbors", type=int, default=8, help="retrieved store blocks per query")
    p.add_argument("--isometry_seeds", type=str, default=",".join(str(s) for s in ISOMETRY_SEEDS))
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    ckpt_root = Path(args.ckpt_root) if args.ckpt_root else runs_dir("memory_pfn_universe")
    data_root = Path(args.data) if args.data else data_dir("multi_llm")
    out_json = Path(args.out) if args.out else ckpt_root / "transfer_lm.json"

    run_transfer_lm(
        ckpt_root=ckpt_root,
        data_root=data_root,
        device=device,
        exp_names=[x.strip() for x in args.exps.split(",") if x.strip()],
        backbones=[x.strip() for x in args.backbones.split(",") if x.strip()],
        max_eval_blocks=args.max_eval_blocks,
        n_neighbors=args.n_neighbors,
        isometry_seeds=[int(x) for x in args.isometry_seeds.split(",") if x.strip()],
        out_json=out_json,
    )


if __name__ == "__main__":
    main()
