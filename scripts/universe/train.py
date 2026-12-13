"""
Train Memory-PFN-Universe and evaluate its zero-shot transfer (paper Section 5.4, Table 4).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from memory_pfn.config import parse_args_with_config
from memory_pfn.datasets.multi_llm import TRAIN_BACKBONES, TrainBlockStore
from memory_pfn.layers import rms_normalize_last
from memory_pfn.losses import compute_incontext_knn_kl_and_ce
from memory_pfn.paths import data_dir, ensure_dir, runs_dir
from memory_pfn.rotation import sample_haar_orthogonal
from memory_pfn.universe import MemoryPFNUniverse

from .eval_transfer_lm import run_transfer_lm

EXPERIMENTS: Dict[str, Tuple[Tuple[str, ...], float]] = {
    "single_mistral_ortho0": (("mistral",), 0.0),
    "single_mistral_ortho100": (("mistral",), 1.0),
    "universal_3model_ortho100": (TRAIN_BACKBONES, 1.0),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--name", type=str, default="memory_pfn_universe")
    p.add_argument("--data", type=str, default=None, help="multi-backbone stores (default: $PFN_DATA_DIR/multi_llm)")
    p.add_argument("--out", type=str, default=None, help="output directory (default: $PFN_RUNS_DIR/<name>)")
    p.add_argument("--exps", type=str, default=",".join(EXPERIMENTS), help="experiments to train, in order")
    p.add_argument("--input_dim", type=int, default=4096)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--n_cross_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--ptr_topk", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--cos_init", type=float, default=12.0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=2, help="query blocks per micro-batch")
    p.add_argument("--grad_accum", type=int, default=4, help="micro-batches per optimizer step")
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--lr_floor_frac", type=float, default=0.1, help="cosine floor as a fraction of the peak LR")
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--kl_alpha", type=float, default=0.4)
    p.add_argument("--joint_nll_weight", type=float, default=0.55, help="omega")
    p.add_argument("--joint_nll_lambda", type=float, default=0.35, help="lambda_train")
    p.add_argument("--teacher_topk", type=int, default=64)
    p.add_argument(
        "--knn_temp",
        type=float,
        default=200.0,
        help="kNN teacher temperature on squared-L2 distances between unit-RMS states",
    )
    p.add_argument("--max_ctx_blocks", type=int, default=4, help="retrieved neighbor blocks per support set")
    p.add_argument("--max_ram_blocks", type=int, default=4096, help="blocks held in RAM per backbone store")
    p.add_argument("--seed", type=int, default=42, help="seed for parameter initialization and rotations")
    p.add_argument("--sampler_seed", type=int, default=1337, help="seed of the block sampler (released runs used 1337)")
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--skip_eval", action="store_true", help="train only, do not run the transfer evaluation")
    p.add_argument("--max_eval_blocks", type=int, default=256)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--config", type=str, default=None, help="optional YAML config; flags override it")
    return parse_args_with_config(p)


def build_optimizer(model: MemoryPFNUniverse, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in n or "bias" in n or "scale" in n or "ls_" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def cosine_with_floor(total_steps: int, warmup_steps: int, floor_frac: float = 0.1):

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(max(1, warmup_steps))
        prog = float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return floor_frac + (1.0 - floor_frac) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return lr_lambda


def block_loss(
    log_p: torch.Tensor,
    q_h: torch.Tensor,
    q_w: torch.Tensor,
    q_base_lp: torch.Tensor,
    c_h: Optional[torch.Tensor],
    c_w: Optional[torch.Tensor],
    args,
) -> Tuple[torch.Tensor, float, float]:
    loss, ce_val, _ = compute_incontext_knn_kl_and_ce(
        log_p,
        rms_normalize_last(q_h.float()),
        q_w,
        None if c_h is None else rms_normalize_last(c_h.float()),
        c_w,
        knn_temp=args.knn_temp,
        kl_alpha=args.kl_alpha,
        teacher_topk=args.teacher_topk,
    )
    lam = args.joint_nll_lambda
    pfn_lp = log_p.float().gather(1, q_w.unsqueeze(1)).squeeze(1)
    joint_nll = -torch.logaddexp(q_base_lp + math.log(1.0 - lam), pfn_lp + math.log(lam)).mean()
    omega = args.joint_nll_weight
    return (1.0 - omega) * loss + omega * joint_nll, ce_val, float(joint_nll.item())


def train_one_experiment(
    exp_name: str,
    args,
    device: torch.device,
    data_root: Path,
    out_root: Path,
    store_cache: Dict[str, TrainBlockStore],
) -> Path:
    backbones, ortho_prob = EXPERIMENTS[exp_name]
    out_dir = ensure_dir(out_root / exp_name)
    ckpt_path = out_dir / "best.pt"

    stores: List[TrainBlockStore] = []
    for key in backbones:
        if key not in store_cache:
            print(f"  [store] loading {key}", flush=True)
            store_cache[key] = TrainBlockStore(
                data_root / f"train_{key}",
                device,
                max_ram_blocks=args.max_ram_blocks,
            )
        stores.append(store_cache[key])

    model = MemoryPFNUniverse(
        input_dim=args.input_dim,
        d_model=args.d_model,
        n_cross_layers=args.n_cross_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        ptr_topk=args.ptr_topk,
        cos_scale_init=args.cos_init,
    ).to(device)
    print(
        f"[{exp_name}] backbones={list(backbones)} ortho_prob={ortho_prob} "
        f"trainable={model.num_trainable_parameters/1e6:.2f}M steps={args.steps} "
        f"effective_batch={args.batch_size * args.grad_accum}",
        flush=True,
    )

    opt = build_optimizer(model, args.lr, args.weight_decay)
    warmup_steps = max(2, min(200, args.steps // 15))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_with_floor(args.steps, warmup_steps, args.lr_floor_frac)
    )
    rng = random.Random(args.sampler_seed)

    t0 = time.perf_counter()
    history: List[Dict[str, float]] = []
    ce_acc, joint_acc, n_acc = 0.0, 0.0, 0

    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        store = stores[(step - 1) % len(stores)]
        use_ortho = ortho_prob > 0.0 and rng.random() < ortho_prob
        ortho_R = sample_haar_orthogonal(args.input_dim, device) if use_ortho else None

        for _ in range(args.grad_accum):
            q_h, q_w, q_lp, c_h, c_w, c_m = store.sample_batch(
                args.batch_size, max_ctx_blocks=args.max_ctx_blocks, rng=rng, device=device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_p = model(
                    q_h,
                    c_h,
                    c_w,
                    emb_weight_normed=store.emb_normed,
                    lm_head_normed=store.lm_head_normed,
                    ctx_meta=c_m,
                    ortho_R=ortho_R,
                )
            loss_sum = 0.0
            for bi in range(q_h.shape[0]):
                l_i, ce_i, j_i = block_loss(
                    log_p[bi],
                    q_h[bi],
                    q_w[bi],
                    q_lp[bi],
                    None if c_h is None else c_h[bi],
                    None if c_w is None else c_w[bi],
                    args,
                )
                loss_sum = loss_sum + l_i
                ce_acc += ce_i
                joint_acc += j_i
                n_acc += 1
            ((loss_sum / q_h.shape[0]) / args.grad_accum).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            rec = {
                "step": step,
                "solo_nll": round(ce_acc / max(1, n_acc), 4),
                "joint_nll": round(joint_acc / max(1, n_acc), 4),
                "cos_scale": round(float(model.ptr_cos_scale.item()), 3),
                "vocab_logit_scale": round(float(model.vocab_logit_scale.item()), 3),
                "lr": round(sched.get_last_lr()[0], 8),
                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            }
            history.append(rec)
            print(
                f"  [{exp_name} {step:5d}/{args.steps}] solo_nll={rec['solo_nll']:.4f} "
                f"joint_nll={rec['joint_nll']:.4f} cos_s={rec['cos_scale']:.2f} "
                f"v_s={rec['vocab_logit_scale']:.2f} lr={rec['lr']:.2e} ({rec['elapsed_min']:.1f}m)",
                flush=True,
            )
            ce_acc, joint_acc, n_acc = 0.0, 0.0, 0

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": model.get_config(),
            "exp_name": exp_name,
            "train_backbones": list(backbones),
            "ortho_prob": ortho_prob,
            "steps": args.steps,
            "trainable_params": model.num_trainable_parameters,
            "learned_cos_scale": round(float(model.ptr_cos_scale.item()), 4),
            "train_min": train_min,
            "history": history,
        },
        ckpt_path,
    )
    print(f"  [{exp_name}] saved {ckpt_path} ({train_min:.1f} min)", flush=True)
    return ckpt_path


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(f"cuda:{args.gpu}")
    data_root = Path(args.data) if args.data else data_dir("multi_llm")
    out_root = ensure_dir(Path(args.out) if args.out else runs_dir(args.name))
    exp_names: Sequence[str] = [x.strip() for x in args.exps.split(",") if x.strip()]
    for name in exp_names:
        if name not in EXPERIMENTS:
            raise ValueError(f"unknown experiment {name!r}; choose from {list(EXPERIMENTS)}")

    store_cache: Dict[str, TrainBlockStore] = {}
    for name in exp_names:
        train_one_experiment(name, args, device, data_root, out_root, store_cache)
    del store_cache
    torch.cuda.empty_cache()

    if not args.skip_eval:
        run_transfer_lm(
            ckpt_root=out_root,
            data_root=data_root,
            device=device,
            exp_names=exp_names,
            max_eval_blocks=args.max_eval_blocks,
            out_json=out_root / "transfer_lm.json",
        )

    (out_root / "train_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"[{args.name}] complete", flush=True)


if __name__ == "__main__":
    main()
