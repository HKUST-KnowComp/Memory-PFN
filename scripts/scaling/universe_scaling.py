"""
Universe scaling laws for Memory-PFN-Universe (paper Section 5.5, Figure 6).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from memory_pfn.datasets.multi_llm import TrainBlockStore
from memory_pfn.gate import build_gate_features, eval_gate, fit_gate
from memory_pfn.layers import rms_normalize_last
from memory_pfn.losses import FULL_LAMBDAS, evaluate_joint_ppl
from memory_pfn.paths import data_dir, ensure_dir, runs_dir
from memory_pfn.rotation import sample_haar_orthogonal
from memory_pfn.universe import MemoryPFNUniverse, build_isometric_pad

TRAIN_BACKBONES: Tuple[str, ...] = ("mistral", "llama2", "yi15")
UNSEEN_BACKBONES: Tuple[str, ...] = ("llama3", "qwen25")
EVAL_BACKBONES: Tuple[str, ...] = TRAIN_BACKBONES + UNSEEN_BACKBONES
CONTEXT_SWEEP_BACKBONES: Tuple[str, ...] = ("mistral", "llama3", "qwen25")

UNIVERSE_LAMBDAS: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, 0.35, 1.0)
JOINT_LAMBDAS: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, 0.35)

CONTEXT_M_GRID: Tuple[int, ...] = (0, 256, 512, 1024, 2048, 4096, 8192, 16384)
CONTEXT_SWEEP_NEIGHBORS = 34
EVAL_NEIGHBOR_BLOCKS = 8

MAX_NEIGHBOR_BLOCKS = 8

RECENCY_SCALE = 32768.0

VAL_CHECKPOINT_STEPS: Tuple[int, ...] = (500, 1000, 2000, 4000)
VAL_BLOCKS_FAST = 64
VAL_BLOCKS_FULL = 256

TEACHER_TOPK = 64
TEACHER_TEMP = 2.0
TEACHER_DIST_SCALE = 100.0
KL_ALPHA = 0.40


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--mode", type=str, required=True,
                   choices=["train_point", "eval_qa", "sweep_context_M", "eval_gpt2_axis"])
    p.add_argument("--data", type=str, default=None,
                   help="multi-backbone store root (default: $PFN_DATA_DIR/multi_llm)")
    p.add_argument("--gpt2_stores", type=str, default=None,
                   help="root of the GPT-2 scaling datastores (default: $PFN_DATA_DIR/scaling_stores)")
    p.add_argument("--qa_data", type=str, default=None,
                   help="QA question files (default: $PFN_DATA_DIR/qa)")
    p.add_argument("--qa_retrieved", type=str, default=None,
                   help="retrieved QA passages (default: $PFN_DATA_DIR/qa_retrieved)")
    p.add_argument("--out", type=str, default=None,
                   help="output directory (default: $PFN_RUNS_DIR/scaling_universe/<run_name>)")
    p.add_argument("--run_name", type=str, default="universe_scaling_point")
    p.add_argument("--input_dim", type=int, default=4096,
                   help="shared hidden width; narrower backbones are lifted into it")
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--n_cross_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--ptr_topk", type=int, default=512)
    p.add_argument("--cos_init", type=float, default=12.0)
    p.add_argument("--blocks_per_model", type=int, default=4096,
                   help="training blocks held in RAM per backbone; this is the data-size axis")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--joint_nll_weight", type=float, default=0.55)
    p.add_argument("--joint_nll_lambda", type=float, default=0.35)
    p.add_argument("--qa_samples", type=int, default=500)
    p.add_argument("--ckpt", type=str, default="",
                   help="trained reader for the evaluation-only modes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def _data_root(args) -> Path:
    return Path(args.data) if args.data else data_dir("multi_llm")


def _out_dir(args) -> Path:
    return ensure_dir(Path(args.out) if args.out else runs_dir("scaling_universe", args.run_name))


def _load_universe(ckpt_path: Path, device: torch.device) -> MemoryPFNUniverse:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MemoryPFNUniverse.from_config(ckpt["config"]).to(device).eval()
    sd_key = "model_state_dict" if "model_state_dict" in ckpt else "model"
    model.load_state_dict(ckpt[sd_key], strict=True)
    return model


def _nll_record(base_nlls: List[float], lam_nlls: Dict[float, List[float]]) -> Dict[str, float]:
    best_lam = min(JOINT_LAMBDAS, key=lambda l: float(np.mean(lam_nlls[l])))
    best = float(np.mean(lam_nlls[best_lam]))
    base = float(np.mean(base_nlls))
    solo = float(np.mean(lam_nlls[1.0]))
    return {
        "base_nll": round(base, 6),
        "base_ppl": round(math.exp(base), 4),
        "best_nll": round(best, 6),
        "best_ppl": round(math.exp(best), 4),
        "delta_nll": round(base - best, 6),
        "best_lambda": best_lam,
        "solo_nll": round(solo, 6),
        "solo_ppl": round(math.exp(solo), 4),
    }


def _accumulate_lambda_nlls(
    lam_nlls: Dict[float, List[float]],
    base_lp: torch.Tensor,
    pfn_lp: torch.Tensor,
):
    for lam in lam_nlls:
        if lam >= 1.0:
            lam_nlls[lam].append(float(-pfn_lp.mean().item()))
        else:
            joint = torch.logaddexp(base_lp + math.log(1.0 - lam), pfn_lp + math.log(lam))
            lam_nlls[lam].append(float(-joint.mean().item()))


class HostModelView:
    """Everything needed to run the shared reader on one host backbone."""

    def __init__(self, eval_dir: Path, input_dim: int, device: torch.device):
        meta = json.loads((eval_dir / "DONE.json").read_text(encoding="utf-8"))
        self.eval_dir = eval_dir
        self.src_dim = int(meta["dim"])
        self.device = device
        w = torch.load(eval_dir / "weights.pt", map_location="cpu", weights_only=True)
        emb_w = w["emb_normed"].to(device=device, dtype=torch.bfloat16)
        lm_w = w["lm_normed"].to(device=device, dtype=torch.bfloat16)
        self.lift = (
            build_isometric_pad(self.src_dim, input_dim, seed=42, device=device).to(torch.bfloat16)
            if self.src_dim != input_dim
            else None
        )
        if self.lift is not None:
            emb_w = torch.matmul(emb_w, self.lift.t())
            lm_w = torch.matmul(lm_w, self.lift.t())
        self.emb_normed = emb_w
        self.lm_normed = lm_w

        self.store_h = np.load(eval_dir / "wt_store_H.npy")
        self.store_ids = np.load(eval_dir / "wt_store_ids.npy")
        self.test_h = np.load(eval_dir / "wt_test_H.npy")
        self.test_ids = np.load(eval_dir / "wt_test_ids.npy")
        self.test_lp = np.load(eval_dir / "wt_test_lp.npy")
        self.block_rows = int(self.test_h.shape[1]) - 1

    def to_shared_space(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.lift.t()) if self.lift is not None else x


@torch.no_grad()
def evaluate_wt103(
    model: MemoryPFNUniverse,
    data_root: Path,
    device: torch.device,
    input_dim: int,
    max_blocks: int = VAL_BLOCKS_FULL,
) -> Dict[str, object]:
    model.eval()
    per_model: Dict[str, Dict[str, float]] = {}
    for mk in EVAL_BACKBONES:
        eval_dir = data_root / f"eval_{mk}"
        if not (eval_dir / "DONE.json").exists():
            continue
        host = HostModelView(eval_dir, input_dim, device)
        nbrs = np.load(eval_dir / "wt_test_nbrs.npy")
        rows = host.block_rows
        n_te = min(len(host.test_h), max_blocks)

        base_nlls: List[float] = []
        lam_nlls: Dict[float, List[float]] = {lam: [] for lam in UNIVERSE_LAMBDAS}
        for i in range(n_te):
            q_h = host.to_shared_space(
                torch.from_numpy(host.test_h[i, :-1]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            )
            q_w = torch.from_numpy(host.test_ids[i, 1:].astype(np.int64)).unsqueeze(0).to(device)
            q_lp = torch.from_numpy(host.test_lp[i, :-1].astype(np.float32)).unsqueeze(0).to(device)
            base_nlls.append(float(-q_lp.mean().item()))

            c_h, c_w, c_m = [], [], []
            if i > 0:
                c_h.append(host.test_h[i - 1, :-1])
                c_w.append(host.test_ids[i - 1, 1:])
                meta = np.zeros((rows, 2), dtype=np.float32)
                meta[:, 0] = 1.0
                meta[:, 1] = np.linspace(0.0, 1.0, rows)
                c_m.append(meta)
            for rank, nb in enumerate(nbrs[i, :EVAL_NEIGHBOR_BLOCKS]):
                c_h.append(host.store_h[nb, :-1])
                c_w.append(host.store_ids[nb, 1:])
                meta = np.zeros((rows, 2), dtype=np.float32)
                meta[:, 1] = 1.0 - rank / EVAL_NEIGHBOR_BLOCKS
                c_m.append(meta)

            ctx_h = host.to_shared_space(
                torch.from_numpy(np.concatenate(c_h, axis=0)).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            )
            ctx_w = torch.from_numpy(np.concatenate(c_w, axis=0).astype(np.int64)).unsqueeze(0).to(device)
            ctx_m = torch.from_numpy(np.concatenate(c_m, axis=0)).unsqueeze(0).to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_p = model(q_h, ctx_h, ctx_w, host.emb_normed, host.lm_normed, ctx_meta=ctx_m)
            pfn_lp = log_p.float().gather(-1, q_w.unsqueeze(-1)).squeeze(-1)
            _accumulate_lambda_nlls(lam_nlls, q_lp, pfn_lp)

        per_model[mk] = _nll_record(base_nlls, lam_nlls)

    in_family = [per_model[k]["best_nll"] for k in TRAIN_BACKBONES if k in per_model]
    unseen = [per_model[k]["best_nll"] for k in UNSEEN_BACKBONES if k in per_model]
    return {
        "per_model": per_model,
        "in_family_mean_nll": round(float(np.mean(in_family)), 6) if in_family else None,
        "in_family_mean_ppl": round(math.exp(float(np.mean(in_family))), 4) if in_family else None,
        "unseen_mean_nll": round(float(np.mean(unseen)), 6) if unseen else None,
        "unseen_mean_ppl": round(math.exp(float(np.mean(unseen))), 4) if unseen else None,
    }


def _universe_knn_kl(
    log_p: torch.Tensor,
    q_h: torch.Tensor,
    ctx_h: torch.Tensor,
    ctx_w: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        q_u = rms_normalize_last(q_h).float()
        c_u = rms_normalize_last(ctx_h).float()
        inv_d = 1.0 / TEACHER_DIST_SCALE
        d2 = (
            (q_u ** 2).sum(-1, keepdim=True) * inv_d
            + (c_u ** 2).sum(-1).unsqueeze(1) * inv_d
            - 2.0 * torch.bmm(q_u, c_u.transpose(1, 2)) * inv_d
        ).clamp(min=0.0)
        top_d, top_i = torch.topk(d2, k=min(TEACHER_TOPK, c_u.shape[1]), dim=-1, largest=False)
        t_logw = F.log_softmax(-top_d / TEACHER_TEMP, dim=-1)
        t_p = torch.exp(t_logw)
        t_tok = torch.gather(ctx_w.long().unsqueeze(1).expand(-1, q_u.shape[1], -1), 2, top_i)
    pred_lp = log_p.float().gather(-1, t_tok)
    return (-(t_p * pred_lp).sum(-1) + (t_p * t_logw).sum(-1)).mean().clamp(min=0.0)


def run_train_point(args):
    device = torch.device(f"cuda:{args.gpu}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_root = _data_root(args)
    out_dir = _out_dir(args)

    stores = []
    for mk in TRAIN_BACKBONES:
        print(f"  [preload] {mk} (blocks_per_model={args.blocks_per_model})", flush=True)
        stores.append(
            TrainBlockStore(data_root / f"train_{mk}", device, max_ram_blocks=args.blocks_per_model)
        )

    model = MemoryPFNUniverse(
        input_dim=args.input_dim,
        d_model=args.d_model,
        n_cross_layers=args.n_cross_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        ptr_topk=args.ptr_topk,
        cos_scale_init=args.cos_init,
    ).to(device)
    n_params = model.num_trainable_parameters
    print(
        f"\n[universe scaling:{args.run_name}] d={args.d_model} L={args.n_cross_layers} "
        f"h={args.n_heads} | params={n_params/1e6:.2f}M | "
        f"blocks/backbone={args.blocks_per_model} | steps={args.steps}",
        flush=True,
    )

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in n or "bias" in n or "scale" in n or "ls_" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    warmup = max(2, min(200, args.steps // 15))

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(args.seed)
    val_points = set(VAL_CHECKPOINT_STEPS) | {args.steps}
    val_curve: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        store = stores[(step - 1) % len(stores)]
        ortho_R = sample_haar_orthogonal(model.input_dim, device)
        for _ in range(args.grad_accum):
            q_h, q_w, q_lp, ctx_h, ctx_w, ctx_m = store.sample_batch(
                args.batch_size, MAX_NEIGHBOR_BLOCKS, rng, device
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                log_p = model(q_h, ctx_h, ctx_w, store.emb_normed, store.lm_normed,
                              ctx_meta=ctx_m, ortho_R=ortho_R)
            pfn_lp = log_p.float().gather(-1, q_w.unsqueeze(-1)).squeeze(-1)
            nll_pfn = -pfn_lp.mean()

            kl_loss = torch.tensor(0.0, device=device)
            if ctx_h is not None and ctx_w is not None:
                kl_loss = _universe_knn_kl(log_p, q_h, ctx_h, ctx_w)

            standalone_obj = (1.0 - KL_ALPHA) * nll_pfn + KL_ALPHA * kl_loss
            lj = args.joint_nll_lambda
            nll_joint = -torch.logaddexp(q_lp + math.log(1.0 - lj), pfn_lp + math.log(lj)).mean()
            loss = (1.0 - args.joint_nll_weight) * standalone_obj + args.joint_nll_weight * nll_joint
            (loss / args.grad_accum).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in val_points:
            ev = evaluate_wt103(model, data_root, device, args.input_dim, max_blocks=VAL_BLOCKS_FAST)
            tokens_seen = step * args.batch_size * args.grad_accum * store.rows
            rec = {
                "step": step,
                "tokens_seen_m": round(tokens_seen / 1e6, 2),
                "approx_flops": float(6.0 * n_params * tokens_seen),
                "in_family_nll": ev["in_family_mean_nll"],
                "unseen_nll": ev["unseen_mean_nll"],
                "cos_scale": round(float(model.ptr_cos_scale.item()), 3),
                "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            }
            for mk in UNSEEN_BACKBONES:
                rec[f"{mk}_nll"] = ev["per_model"].get(mk, {}).get("best_nll")
            val_curve.append(rec)
            unseen_detail = ", ".join(
                f"{mk}={rec[f'{mk}_nll']:.4f}" for mk in UNSEEN_BACKBONES if rec.get(f"{mk}_nll") is not None
            )
            print(
                f"  [{args.run_name} step={step:4d}] in_family={rec['in_family_nll']:.4f} | "
                f"unseen={rec['unseen_nll']:.4f} ({unseen_detail}) | {rec['elapsed_min']}m",
                flush=True,
            )
            model.train()

    torch.save(
        {"model_state_dict": model.state_dict(), "config": model.get_config(), "trainable_params": n_params},
        out_dir / "best.pt",
    )
    del stores
    torch.cuda.empty_cache()

    full_ev = evaluate_wt103(model, data_root, device, args.input_dim, max_blocks=VAL_BLOCKS_FULL)
    results = {
        "run_name": args.run_name,
        "config": model.get_config(),
        "trainable_params": n_params,
        "blocks_per_backbone": args.blocks_per_model,
        "steps": args.steps,
        "val_curve": val_curve,
        "wt103": full_ev,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[universe scaling:{args.run_name}] complete in {results['elapsed_min']:.1f} min "
          f"-> {out_dir / 'results.json'}", flush=True)


def run_eval_qa(args):
    from scripts.universe.eval_transfer_qa import eval_model_on_task

    device = torch.device(f"cuda:{args.gpu}")
    out_dir = _out_dir(args)
    out_path = out_dir / f"qa_{args.run_name}.json"
    model = _load_universe(Path(args.ckpt), device)

    qa_data = Path(args.qa_data) if args.qa_data else data_dir("qa")
    qa_retrieved = Path(args.qa_retrieved) if args.qa_retrieved else data_dir("qa_retrieved")
    results = {
        "run_name": args.run_name,
        "ckpt": str(args.ckpt),
        "trainable_params": model.num_trainable_parameters,
    }
    for mk in UNSEEN_BACKBONES:
        for task in ("nq", "webqa"):
            eval_model_on_task(
                model_key=mk,
                task_name=task,
                ckpts={args.run_name: model},
                data_root=qa_data,
                ret_dir=qa_retrieved,
                device=device,
                n_samples=args.qa_samples,
                lambdas=[0.20, 0.35, 0.50],
                ckpt_names_to_run=[args.run_name],
                out_results=results,
                out_path=out_path,
            )
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[universe qa:{args.run_name}] complete -> {out_path}", flush=True)


@torch.no_grad()
def run_sweep_context_M(args):
    device = torch.device(f"cuda:{args.gpu}")
    data_root = _data_root(args)
    out_dir = _out_dir(args)
    model = _load_universe(Path(args.ckpt), device)

    res: Dict[str, object] = {
        "ckpt": str(args.ckpt),
        "trainable_params": model.num_trainable_parameters,
        "models": {},
    }
    for mk in CONTEXT_SWEEP_BACKBONES:
        host = HostModelView(data_root / f"eval_{mk}", model.input_dim, device)
        rows = host.block_rows
        n_te = min(len(host.test_h), VAL_BLOCKS_FULL)

        store_mean = F.normalize(
            rms_normalize_last(torch.from_numpy(host.store_h).to(device, dtype=torch.float32)).mean(dim=1),
            p=2, dim=-1,
        )
        test_mean = F.normalize(
            rms_normalize_last(torch.from_numpy(host.test_h[:n_te]).to(device, dtype=torch.float32)).mean(dim=1),
            p=2, dim=-1,
        )
        q_idx = [max(0, i - 1) for i in range(n_te)]
        top_nbrs = torch.topk(
            test_mean[q_idx] @ store_mean.t(), k=CONTEXT_SWEEP_NEIGHBORS, dim=-1
        ).indices.cpu().numpy()

        res["models"][mk] = {}
        for m_size in CONTEXT_M_GRID:
            base_nlls: List[float] = []
            lam_nlls: Dict[float, List[float]] = {lam: [] for lam in UNIVERSE_LAMBDAS}
            for i in range(n_te):
                q_h = host.to_shared_space(
                    torch.from_numpy(host.test_h[i, :-1]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                )
                q_w = torch.from_numpy(host.test_ids[i, 1:].astype(np.int64)).unsqueeze(0).to(device)
                q_lp = torch.from_numpy(host.test_lp[i, :-1].astype(np.float32)).unsqueeze(0).to(device)
                base_nlls.append(float(-q_lp.mean().item()))

                if m_size == 0:
                    ctx_h, ctx_w, ctx_m = None, None, None
                else:
                    n_need = max(1, (m_size + rows - 1) // rows)
                    h_parts, w_parts, m_parts = [], [], []
                    for rank, nb in enumerate(top_nbrs[i, :n_need]):
                        h_parts.append(host.store_h[nb, :-1])
                        w_parts.append(host.store_ids[nb, 1:])
                        meta = np.zeros((rows, 2), dtype=np.float32)
                        meta[:, 1] = 1.0 - rank / max(1, n_need)
                        m_parts.append(meta)
                    ctx_h = host.to_shared_space(
                        torch.from_numpy(np.concatenate(h_parts, axis=0)[:m_size])
                        .unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    )
                    ctx_w = torch.from_numpy(
                        np.concatenate(w_parts, axis=0)[:m_size].astype(np.int64)
                    ).unsqueeze(0).to(device)
                    ctx_m = torch.from_numpy(
                        np.concatenate(m_parts, axis=0)[:m_size]
                    ).unsqueeze(0).to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    log_p = model(q_h, ctx_h, ctx_w, host.emb_normed, host.lm_normed, ctx_meta=ctx_m)
                pfn_lp = log_p.float().gather(-1, q_w.unsqueeze(-1)).squeeze(-1)
                _accumulate_lambda_nlls(lam_nlls, q_lp, pfn_lp)

            rec = _nll_record(base_nlls, lam_nlls)
            res["models"][mk][str(m_size)] = rec
            print(
                f"  [context {mk:7s} M={m_size:5d}] base={rec['base_nll']:.4f} -> "
                f"best={rec['best_nll']:.4f} (PPL={rec['best_ppl']:.3f}, "
                f"delta={rec['delta_nll']:+.4f})",
                flush=True,
            )

    out_path = out_dir / "universe_context_m.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[universe context_M] complete -> {out_path}", flush=True)


@torch.no_grad()
def _gpt2_axis_split(
    model: MemoryPFNUniverse,
    split: Dict[str, torch.Tensor],
    top_chunks: np.ndarray,
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    chunk_len: int,
    mode: str,
    m_size: int,
    lift: torch.Tensor,
    emb_normed: torch.Tensor,
    lm_normed: torch.Tensor,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    H, Y = split["h"], split["y"].long()
    base_lp = split["base_lp"].float()
    base_ent = split["base_ent"].float()
    base_pmax = split["base_pmax"].float()
    nb, L, D = H.shape
    past_h, past_y = H.reshape(-1, D), Y.reshape(-1)

    m_lps, p_ents, p_pmaxs, p_gates, s_matches = [], [], [], [], []
    for bi in range(nb):
        q_h = torch.matmul(H[bi].to(device=device, dtype=torch.bfloat16).unsqueeze(0), lift.t())
        y_t = Y[bi].to(device=device, dtype=torch.long)

        if mode == "corpus":
            cids = top_chunks[bi, : max(1, m_size // chunk_len)]
            ck = np.concatenate(
                [np.array(keys_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in cids],
                axis=0,
            )[:m_size]
            cv = np.concatenate(
                [np.array(vals_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in cids],
                axis=0,
            )[:m_size]
            ctx_h = torch.from_numpy(ck).to(device=device, dtype=torch.bfloat16)
            ctx_w = torch.from_numpy(cv).to(device=device, dtype=torch.long)
            ctx_m = torch.zeros((ctx_h.shape[0], 2), device=device, dtype=torch.float32)
            ctx_m[:, 1] = torch.linspace(1.0, 0.0, ctx_h.shape[0], device=device)
        else:
            ep_end = bi * L
            ep_len = min(m_size // 2, ep_end)
            rem = m_size - ep_len
            cids = top_chunks[bi, : (rem + chunk_len - 1) // chunk_len]
            ck = np.concatenate(
                [np.array(keys_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in cids],
                axis=0,
            )[:rem]
            cv = np.concatenate(
                [np.array(vals_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in cids],
                axis=0,
            )[:rem]
            ch_c = torch.from_numpy(ck).to(device=device, dtype=torch.bfloat16)
            cw_c = torch.from_numpy(cv).to(device=device, dtype=torch.long)
            cm_c = torch.zeros((ch_c.shape[0], 2), device=device, dtype=torch.float32)
            cm_c[:, 1] = torch.linspace(1.0, 0.0, ch_c.shape[0], device=device)
            if ep_len > 0:
                ch_e = past_h[ep_end - ep_len : ep_end].to(device=device, dtype=torch.bfloat16)
                cw_e = past_y[ep_end - ep_len : ep_end].to(device=device, dtype=torch.long)
                cm_e = torch.zeros((ep_len, 2), device=device, dtype=torch.float32)
                cm_e[:, 0] = 1.0
                dist = torch.arange(ep_len, 0, -1, device=device, dtype=torch.float32)
                cm_e[:, 1] = 1.0 - (torch.log1p(dist) / math.log1p(RECENCY_SCALE)).clamp(0.0, 1.0)
                ctx_h = torch.cat([ch_e, ch_c], dim=0)
                ctx_w = torch.cat([cw_e, cw_c], dim=0)
                ctx_m = torch.cat([cm_e, cm_c], dim=0)
            else:
                ctx_h, ctx_w, ctx_m = ch_c, cw_c, cm_c

        ctx_h = torch.matmul(ctx_h.unsqueeze(0), lift.t())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, aux = model(q_h, ctx_h, ctx_w.unsqueeze(0), emb_normed, lm_normed,
                            ctx_meta=ctx_m.unsqueeze(0), return_aux=True)
        lp_f = lp.squeeze(0).float()
        p_f = torch.exp(lp_f)
        m_lps.append(lp_f.gather(1, y_t.unsqueeze(1)).squeeze(1).cpu())
        p_ents.append((-(p_f * lp_f).sum(-1)).cpu())
        p_pmaxs.append(p_f.max(-1).values.cpu())
        p_gates.append(aux["ptr_gate"].squeeze(0).float().cpu())
        s_matches.append(aux["s_match"].squeeze(0).float().cpu())

    feats = build_gate_features(
        base_ent.reshape(-1),
        base_pmax.reshape(-1),
        torch.cat(p_ents),
        torch.cat(p_pmaxs),
        torch.cat(p_gates),
        has_ctx=True,
        s_match=torch.cat(s_matches),
    )
    return {"b_lp": base_lp.reshape(-1), "m_lp": torch.cat(m_lps), "feats": feats}


def _discover_gpt2_stores(root: Path) -> List[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists())


@torch.no_grad()
def run_eval_gpt2_axis(args):
    device = torch.device(f"cuda:{args.gpu}")
    stores_root = Path(args.gpt2_stores) if args.gpt2_stores else data_dir("scaling_stores")
    out_dir = _out_dir(args)
    model = _load_universe(Path(args.ckpt), device)

    res: Dict[str, object] = {
        "ckpt": str(args.ckpt),
        "trainable_params": model.num_trainable_parameters,
        "zero_shot": {},
    }
    for store_dir in _discover_gpt2_stores(stores_root):
        meta = json.loads((store_dir / "meta.json").read_text(encoding="utf-8"))
        tag = str(meta["model_name"])
        D = int(meta["d_model"])
        chunk_len, n_contig = int(meta["chunk_len"]), int(meta["contig_tokens"])
        base_w = torch.load(store_dir / "base_weights.pt", map_location="cpu", weights_only=True)
        emb_raw = rms_normalize_last(base_w["wte"].float()).to(device=device, dtype=torch.bfloat16)
        lm_f = base_w["lm_head"].float()
        lm_raw = (lm_f / torch.sqrt(lm_f.pow(2).mean() + 1e-8)).to(device=device, dtype=torch.bfloat16)

        lift = build_isometric_pad(D, model.input_dim, seed=42, device=device).to(torch.bfloat16)
        emb_normed = torch.matmul(emb_raw, lift.t())
        lm_normed = torch.matmul(lm_raw, lift.t())

        keys_mm = np.memmap(store_dir / "contig_keys.f16.mmap", mode="r", dtype=np.float16, shape=(n_contig, D))
        vals_mm = np.memmap(store_dir / "contig_vals.i32.mmap", mode="r", dtype=np.int32, shape=(n_contig,))
        val_d = torch.load(store_dir / "val_split.pt", map_location="cpu", weights_only=False)
        test_d = torch.load(store_dir / "test_split.pt", map_location="cpu", weights_only=False)
        val_top = np.load(store_dir / "val_top64.npy")
        test_top = np.load(store_dir / "test_top64.npy")

        base_ppl = float(
            meta.get("test_base_ppl")
            or meta.get("base_test_ppl")
            or meta.get("test_stats", {}).get("base_ppl")
        )
        entry: Dict[str, object] = {
            "hidden_dim": D,
            "base_test_ppl": base_ppl,
            "base_test_nll": round(math.log(base_ppl), 6),
        }
        for rname, mode in (("corpus_16384", "corpus"), ("hybrid_16384", "hybrid")):
            vp = _gpt2_axis_split(model, val_d, val_top, keys_mm, vals_mm, chunk_len, mode, 16384,
                                  lift, emb_normed, lm_normed, device)
            tp = _gpt2_axis_split(model, test_d, test_top, keys_mm, vals_mm, chunk_len, mode, 16384,
                                  lift, emb_normed, lm_normed, device)
            grid = evaluate_joint_ppl(tp["b_lp"], tp["m_lp"], lambdas=FULL_LAMBDAS)
            with torch.enable_grad():
                gate, _ = fit_gate(vp["feats"], vp["b_lp"], vp["m_lp"], device=device)
            g = eval_gate(gate, tp["feats"], tp["b_lp"], tp["m_lp"], device=device)
            entry[rname] = {
                "base_nll": round(math.log(grid["base_ppl"]), 6),
                "solo_nll": round(math.log(grid["standalone_ppl"]), 6),
                "fixed_nll": round(math.log(grid["best_joint_ppl"]), 6),
                "fixed_ppl": round(grid["best_joint_ppl"], 4),
                "fixed_lambda": grid["best_lambda"],
                "gate_nll": round(g["gate_test_nll"], 6),
                "gate_ppl": round(g["gate_test_ppl"], 4),
            }
            print(
                f"  [gpt2_axis {tag:32s} {rname}] base={entry[rname]['base_nll']:.4f} -> "
                f"fixed={entry[rname]['fixed_nll']:.4f} ({entry[rname]['fixed_ppl']:.3f}) | "
                f"gate={entry[rname]['gate_nll']:.4f} ({entry[rname]['gate_ppl']:.3f})",
                flush=True,
            )
        res["zero_shot"][tag] = entry

    out_path = out_dir / "universe_gpt2_zero_shot.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[universe gpt2_axis] complete -> {out_path}", flush=True)


def main():
    args = parse_args()
    if args.mode == "train_point":
        run_train_point(args)
    elif args.mode == "eval_qa":
        run_eval_qa(args)
    elif args.mode == "sweep_context_M":
        run_sweep_context_M(args)
    elif args.mode == "eval_gpt2_axis":
        run_eval_gpt2_axis(args)


if __name__ == "__main__":
    main()
