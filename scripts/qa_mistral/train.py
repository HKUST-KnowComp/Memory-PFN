"""
Train Memory-PFN on Mistral-7B over Wikipedia (paper Sections 5.2 and 5.3).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from memory_pfn.datasets.mistral import (
    QUERY_TOKENS,
    SHORT_QUERY_TOKENS,
    MistralWikiDataset,
    collate_items,
)
from memory_pfn.config import parse_args_with_config
from memory_pfn.gate import build_gate_features, eval_gate, fit_gate
from memory_pfn.losses import FULL_LAMBDAS, compute_incontext_knn_kl_and_ce, evaluate_joint_ppl
from memory_pfn.model import MemoryPFN
from memory_pfn.paths import data_dir, ensure_dir, runs_dir
from memory_pfn.rotation import sample_haar_orthogonal
from memory_pfn.support import corpus_meta, episodic_meta, gather_chunks_mmap

REGIMES: Tuple[Tuple[str, str, int], ...] = (
    ("zero_M0", "zero", 0),
    ("corpus_4096", "corpus", 4096),
    ("corpus_10240", "corpus", 10240),
    ("corpus_16384", "corpus", 16384),
    ("episodic_16384", "episodic", 16384),
    ("hybrid_16384", "hybrid", 16384),
)

GATE_FIT_REGIMES: Tuple[str, ...] = ("zero_M0", "corpus_16384", "episodic_16384", "hybrid_16384")

CONFIG_ALIASES: Dict[str, str] = {"cos_scale_init": "cos_init"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Memory-PFN on Mistral-7B hidden states.")
    p.add_argument("--name", type=str, default="memory_pfn_mistral_7b")
    p.add_argument("--data", type=str, default=None, help="datastore directory (default: $PFN_DATA_DIR/mistral7b_wiki)")
    p.add_argument("--out", type=str, default=None, help="output directory (default: $PFN_RUNS_DIR/<name>)")
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--n_cross_layers", type=int, default=6)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--ptr_topk", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--cos_init", type=float, default=12.0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_blocks", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--log_every", type=int, default=500, help="training batches between log lines")
    p.add_argument("--max_batches", type=int, default=0, help="limit batches per epoch for a quick run")
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--lr_floor", type=float, default=1.0e-5, help="learning rate the cosine schedule decays to")
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--kl_alpha", type=float, default=0.4)
    p.add_argument("--teacher_topk", type=int, default=128, help="support rows forming the in-context kNN teacher")
    p.add_argument("--joint_nll_weight", type=float, default=0.55, help="omega in the joint-NLL objective")
    p.add_argument("--joint_nll_lambda", type=float, default=0.35, help="lambda_train in the joint-NLL objective")
    p.add_argument("--max_context", type=int, default=16384)
    p.add_argument("--ortho_prob", type=float, default=0.5)
    p.add_argument(
        "--ortho_episodic_only",
        dest="ortho_episodic_only",
        action="store_true",
        default=True,
        help="rotate local-history items only (the released setting)",
    )
    p.add_argument(
        "--ortho_all_regimes",
        dest="ortho_episodic_only",
        action="store_false",
        help="rotate items from every regime",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0, help="device index when running without torchrun")
    p.add_argument("--config", type=str, default=None, help="optional YAML config; flags override it")
    return p


def parse_args() -> argparse.Namespace:
    return parse_args_with_config(build_parser(), CONFIG_ALIASES)


def load_datastore(store_dir: Path, with_eval_splits: bool) -> Dict[str, object]:
    meta = json.loads((store_dir / "meta.json").read_text(encoding="utf-8"))
    D = int(meta["d_model"])
    n_contig = int(meta["contig_tokens"])
    out: Dict[str, object] = {
        "meta": meta,
        "D": D,
        "V": int(meta["vocab_size"]),
        "n_contig": n_contig,
        "block_tokens": int(meta["block_tokens"]),
        "chunk_len": int(meta["chunk_len"]),
        "dist_norm": float(meta.get("dist_norm_factor", 1000.0)),
        "knn_temp": float(meta.get("knn_temp_norm", 4.0)),
        "train_top": np.load(store_dir / "train_top64.npy"),
        "base_weights": torch.load(store_dir / "base_weights.pt", map_location="cpu", weights_only=True),
    }
    if with_eval_splits:
        out["val_top"] = np.load(store_dir / "val_top64.npy")
        out["test_top"] = np.load(store_dir / "test_top64.npy")
        out["val_split"] = torch.load(store_dir / "val_split.pt", map_location="cpu", weights_only=True)
        out["keys_mm"] = np.memmap(
            store_dir / "contig_keys.f16.mmap", mode="r", dtype=np.float16, shape=(n_contig, D)
        )
        out["vals_mm"] = np.memmap(
            store_dir / "contig_vals.i32.mmap", mode="r", dtype=np.int32, shape=(n_contig,)
        )
    return out


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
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


def cosine_with_floor(total_steps: int, warmup_steps: int, floor_frac: float = 0.05):

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(max(1, warmup_steps))
        prog = float(s - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return floor_frac + (1.0 - floor_frac) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return lr_lambda


def _eval_support(
    mode: str,
    m_size: int,
    block_idx: int,
    block_tokens: int,
    past_h: torch.Tensor,
    past_y: torch.Tensor,
    top_chunks: np.ndarray,
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    chunk_len: int,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if mode == "zero" or m_size == 0:
        return None, None, None

    if mode == "corpus":
        ck, cw = gather_chunks_mmap(keys_mm, vals_mm, top_chunks[block_idx], chunk_len, m_size)
        cm = corpus_meta(ck.shape[0])
    elif mode == "episodic":
        ep_end = block_idx * block_tokens
        ep_len = min(m_size, ep_end)
        if ep_len == 0:
            return None, None, None
        ck, cw = past_h[ep_end - ep_len : ep_end], past_y[ep_end - ep_len : ep_end]
        cm = episodic_meta(ep_len)
    elif mode == "hybrid":
        ep_end = block_idx * block_tokens
        ep_len = min(m_size // 2, ep_end)
        ck_c, cw_c = gather_chunks_mmap(keys_mm, vals_mm, top_chunks[block_idx], chunk_len, m_size - ep_len)
        ck_c = ck_c.to(device=device, dtype=torch.bfloat16)
        cw_c = cw_c.to(device=device, dtype=torch.long)
        cm_c = corpus_meta(ck_c.shape[0]).to(device)
        if ep_len == 0:
            ck, cw, cm = ck_c, cw_c, cm_c
        else:
            ck = torch.cat([past_h[ep_end - ep_len : ep_end].to(device=device, dtype=torch.bfloat16), ck_c], dim=0)
            cw = torch.cat([past_y[ep_end - ep_len : ep_end].to(device=device, dtype=torch.long), cw_c], dim=0)
            cm = torch.cat([episodic_meta(ep_len).to(device), cm_c], dim=0)
    else:
        raise ValueError(f"unknown regime mode: {mode}")

    return (
        ck.to(device=device, dtype=torch.bfloat16).unsqueeze(0),
        cw.to(device=device, dtype=torch.long).unsqueeze(0),
        cm.to(device=device, dtype=torch.float32).unsqueeze(0),
    )


@torch.no_grad()
def evaluate_regime(
    model: MemoryPFN,
    split: Dict[str, torch.Tensor],
    top_chunks: np.ndarray,
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    chunk_len: int,
    mode: str,
    m_size: int,
    device: torch.device,
    max_blocks: int = 500,
) -> Dict[str, torch.Tensor]:
    model.eval()
    H = split["h"][:max_blocks]
    Y = split["y"][:max_blocks].long()
    base_lp = split["base_lp"][:max_blocks].float()
    base_ent = split["base_ent"][:max_blocks].float()
    base_pmax = split["base_pmax"][:max_blocks].float()
    nb, block_tokens, D = H.shape
    past_h = H.reshape(-1, D)
    past_y = Y.reshape(-1)
    regime_has_ctx = mode != "zero" and m_size > 0

    mem_lp, pfn_ent, pfn_pmax, ptr_gate, s_match = [], [], [], [], []
    for bi in range(nb):
        q_blk = H[bi].to(device=device, dtype=torch.bfloat16)
        y_blk = Y[bi].to(device=device, dtype=torch.long)
        ch, cw, cm = _eval_support(
            mode, m_size, bi, block_tokens, past_h, past_y,
            top_chunks, keys_mm, vals_mm, chunk_len, device,
        )
        block_has_ctx = ch is not None

        lp_parts, g_parts, sm_parts = [], [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cache = model.prepare_context_cache(ch, cw, cm)
            for s in range(0, block_tokens, QUERY_TOKENS):
                lp_i, aux_i = model.forward_with_cache(
                    q_blk[s : s + QUERY_TOKENS].unsqueeze(0), cache, return_aux=True
                )
                lp_parts.append(lp_i.squeeze(0).float())
                g_parts.append(aux_i["ptr_gate"].squeeze(0).float())
                if block_has_ctx and "s_match" in aux_i:
                    sm_parts.append(aux_i["s_match"].squeeze(0).float())

        lp = torch.cat(lp_parts, dim=0)
        p = torch.exp(lp)
        mem_lp.append(lp.gather(1, y_blk.unsqueeze(1)).squeeze(1).cpu())
        pfn_ent.append((-(p * lp).sum(dim=-1)).cpu())
        pfn_pmax.append(p.max(dim=-1).values.cpu())
        ptr_gate.append(torch.cat(g_parts, dim=0).cpu())
        s_match.append(
            torch.cat(sm_parts, dim=0).cpu()
            if sm_parts
            else torch.zeros(block_tokens, dtype=torch.float32)
        )

    feats = build_gate_features(
        base_ent.reshape(-1),
        base_pmax.reshape(-1),
        torch.cat(pfn_ent),
        torch.cat(pfn_pmax),
        torch.cat(ptr_gate),
        has_ctx=regime_has_ctx,
        s_match=torch.cat(s_match),
    )
    return {"base_lp": base_lp.reshape(-1), "mem_lp": torch.cat(mem_lp), "feats": feats}


def main():
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl")
        gpu_index = local_rank
    else:
        gpu_index = args.gpu
    torch.cuda.set_device(gpu_index)
    device = torch.device(f"cuda:{gpu_index}")
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    np.random.seed(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank)

    t0 = time.time()
    store_dir = Path(args.data) if args.data else data_dir("mistral7b_wiki")
    out_dir = Path(args.out) if args.out else runs_dir(args.name)
    if is_main:
        ensure_dir(out_dir)
    if world_size > 1:
        dist.barrier()

    ds = load_datastore(store_dir, with_eval_splits=is_main)
    D, V = int(ds["D"]), int(ds["V"])
    block_tokens, chunk_len = int(ds["block_tokens"]), int(ds["chunk_len"])
    teacher_temp = float(ds["dist_norm"]) * float(ds["knn_temp"])

    base_w = ds["base_weights"]
    model = MemoryPFN.from_config(
        {
            "input_dim": D,
            "d_model": args.d_model,
            "vocab_size": V,
            "n_cross_layers": args.n_cross_layers,
            "n_heads": args.n_heads,
            "dropout": args.dropout,
            "use_ctx_meta": True,
            "use_ctx_znorm": True,
            "ptr_topk": args.ptr_topk,
            "norm_ctx_inputs": True,
            "use_cosine_prior": True,
            "cos_scale_init": args.cos_init,
            "use_cos_stats": True,
        },
        token_emb_weight=base_w["wte"],
        lm_head_weight=base_w["lm_head"],
        freeze_lm_head=True,
    ).to(device)

    if is_main:
        print(
            f"[{args.name}] world={world_size} D={D} d={args.d_model} L={args.n_cross_layers} "
            f"trainable={model.num_trainable_parameters/1e6:.2f}M | "
            f"blocks={ds['train_top'].shape[0]:,} x {args.epochs}ep | store={store_dir}",
            flush=True,
        )

    ddp_model = DDP(model, device_ids=[gpu_index], find_unused_parameters=False) if world_size > 1 else model

    block_ds = MistralWikiDataset(
        data_dir=store_dir,
        n_contig=int(ds["n_contig"]),
        d_model=D,
        block_tokens=block_tokens,
        chunk_len=chunk_len,
        train_top=ds["train_top"],
        max_context=args.max_context,
        seed=args.seed,
    )
    sampler = (
        DistributedSampler(block_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if world_size > 1
        else None
    )
    loader = DataLoader(
        block_ds,
        batch_size=args.batch_blocks,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0 if args.max_batches > 0 else args.num_workers,
        pin_memory=True,
        prefetch_factor=None if args.max_batches > 0 else 4,
        collate_fn=collate_items,
    )

    opt = build_optimizer(ddp_model, args.lr, args.weight_decay)
    eff_batches = min(len(loader), args.max_batches) if args.max_batches > 0 else len(loader)
    total_steps = max(1, (eff_batches * args.epochs) // args.grad_accum)
    warmup_steps = max(2, int(args.warmup_frac * total_steps))
    floor_frac = min(1.0, max(0.0, args.lr_floor / args.lr))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_with_floor(total_steps, warmup_steps, floor_frac))

    eval_every_batches = max(1, eff_batches // 3)
    eval_val_blocks = 8 if args.max_batches > 0 else 200
    best_score = float("inf")
    history: List[Dict[str, float]] = []
    seg_loss = seg_ce = 0.0
    seg_cnt = 0

    for ep in range(1, args.epochs + 1):
        block_ds.set_epoch(ep - 1)
        if sampler is not None:
            sampler.set_epoch(ep - 1)
        ddp_model.train()
        opt.zero_grad(set_to_none=True)

        for bi, batch in enumerate(loader):
            if args.max_batches > 0 and bi >= args.max_batches:
                break
            is_opt_step = ((bi + 1) % args.grad_accum == 0)

            for item_i, (q_h, y_t, b_lp, ck, cw, cm, is_episodic, is_short) in enumerate(batch):
                q_h = q_h.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                y_t = y_t.to(device=device, dtype=torch.long, non_blocking=True)
                b_lp = b_lp.to(device=device, dtype=torch.float32, non_blocking=True)
                if is_short:
                    s0 = int(torch.randint(0, QUERY_TOKENS - SHORT_QUERY_TOKENS, (1,)).item())
                    sl = slice(s0, s0 + SHORT_QUERY_TOKENS)
                    q_h, y_t, b_lp = q_h[sl], y_t[sl], b_lp[sl]

                if ck.numel() == 0:
                    ck_g = cw_g = cm_g = ortho_R = None
                else:
                    ck_g = ck.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                    cw_g = cw.to(device=device, dtype=torch.long, non_blocking=True)
                    cm_g = cm.to(device=device, dtype=torch.float32, non_blocking=True)
                    rotate = (
                        args.ortho_prob > 0.0
                        and ((not args.ortho_episodic_only) or is_episodic == 1)
                        and rng.random() < args.ortho_prob
                    )
                    ortho_R = sample_haar_orthogonal(D, device) if rotate else None

                sync_now = is_opt_step and (item_i == len(batch) - 1)
                sync_ctx = contextlib.nullcontext() if (world_size == 1 or sync_now) else ddp_model.no_sync()
                with sync_ctx:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        log_p = ddp_model(
                            q_h.unsqueeze(0),
                            ck_g.unsqueeze(0) if ck_g is not None else None,
                            cw_g.unsqueeze(0) if cw_g is not None else None,
                            cm_g.unsqueeze(0) if cm_g is not None else None,
                            ortho_R=ortho_R,
                        ).squeeze(0)
                        loss, ce_val, _ = compute_incontext_knn_kl_and_ce(
                            log_p, q_h, y_t, ck_g, cw_g,
                            knn_temp=teacher_temp,
                            kl_alpha=args.kl_alpha,
                            teacher_topk=args.teacher_topk,
                        )
                        if args.joint_nll_weight > 0.0:
                            pfn_tgt = log_p.float().gather(1, y_t.unsqueeze(1)).squeeze(1)
                            lj = args.joint_nll_lambda
                            jnll = -torch.logaddexp(
                                b_lp + math.log(1.0 - lj), pfn_tgt + math.log(lj)
                            ).mean()
                            loss = (1.0 - args.joint_nll_weight) * loss + args.joint_nll_weight * jnll
                        if ck_g is None and world_size > 1:
                            loss = loss + 0.0 * sum(
                                p.sum() for p in ddp_model.parameters() if p.requires_grad
                            )

                    (loss / (len(batch) * args.grad_accum)).backward()

                seg_loss += float(loss.item())
                seg_ce += ce_val
                seg_cnt += 1

            if is_opt_step:
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            if is_main and args.log_every > 0 and ((bi + 1) % args.log_every == 0):
                raw_m = ddp_model.module if world_size > 1 else ddp_model
                print(
                    f"[Ep {ep}/{args.epochs} b {bi+1}/{eff_batches}] "
                    f"loss={seg_loss/max(1,seg_cnt):.4f} ce={seg_ce/max(1,seg_cnt):.4f} "
                    f"cos_scale={raw_m.ptr_cos_scale.item():.2f} lr={sched.get_last_lr()[0]:.2e} "
                    f"elapsed={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )

            if ((bi + 1) % eval_every_batches == 0) or (bi + 1 == eff_batches):
                if is_main:
                    raw_m = ddp_model.module if world_size > 1 else ddp_model
                    v_corp = evaluate_regime(
                        raw_m, ds["val_split"], ds["val_top"], ds["keys_mm"], ds["vals_mm"],
                        chunk_len, "corpus", 16384, device, max_blocks=eval_val_blocks,
                    )
                    v_hyb = evaluate_regime(
                        raw_m, ds["val_split"], ds["val_top"], ds["keys_mm"], ds["vals_mm"],
                        chunk_len, "hybrid", 16384, device, max_blocks=eval_val_blocks,
                    )
                    gc = evaluate_joint_ppl(v_corp["base_lp"], v_corp["mem_lp"], lambdas=FULL_LAMBDAS)
                    gh = evaluate_joint_ppl(v_hyb["base_lp"], v_hyb["mem_lp"], lambdas=FULL_LAMBDAS)
                    score = 0.6 * gc["best_joint_ppl"] + 0.4 * gh["best_joint_ppl"]
                    rec = {
                        "tag": f"Ep{ep}.b{bi+1}",
                        "train_loss": round(seg_loss / max(1, seg_cnt), 4),
                        "train_ce": round(seg_ce / max(1, seg_cnt), 4),
                        "val_corp16k_ppl": gc["best_joint_ppl"],
                        "val_corp16k_solo": gc["standalone_ppl"],
                        "val_hyb16k_ppl": gh["best_joint_ppl"],
                        "val_hyb16k_solo": gh["standalone_ppl"],
                        "val_score": round(score, 4),
                        "cos_scale": round(float(raw_m.ptr_cos_scale.item()), 3),
                        "lr": round(sched.get_last_lr()[0], 7),
                        "elapsed_min": round((time.time() - t0) / 60.0, 2),
                    }
                    history.append(rec)
                    seg_loss, seg_ce, seg_cnt = 0.0, 0.0, 0
                    star = ""
                    if score < best_score:
                        best_score = score
                        star = " *BEST*"
                        torch.save(
                            {
                                "model_state_dict": raw_m.state_dict(),
                                "config": raw_m.get_config(),
                                "val_rec": rec,
                            },
                            out_dir / "best.pt",
                        )
                    (out_dir / "progress.json").write_text(
                        json.dumps({"history": history, "best_score": best_score}, indent=2)
                    )
                    print(
                        f"  [{rec['tag']}] base={gc['base_ppl']:.3f} | "
                        f"val_corp16k={gc['best_joint_ppl']:.3f} (solo {gc['standalone_ppl']:.2f}) | "
                        f"val_hyb16k={gh['best_joint_ppl']:.3f} (solo {gh['standalone_ppl']:.2f}) | "
                        f"cos_scale={rec['cos_scale']:.2f} | {rec['elapsed_min']}m{star}",
                        flush=True,
                    )
                if world_size > 1:
                    dist.barrier()
                ddp_model.train()

    if is_main:
        raw_m = ddp_model.module if world_size > 1 else ddp_model
        ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        raw_m.load_state_dict(ckpt["model_state_dict"], strict=True)
        raw_m.eval()

        test_split = torch.load(store_dir / "test_split.pt", map_location="cpu", weights_only=True)
        n_val_blocks = 8 if args.max_batches > 0 else 500
        n_test_blocks = 8 if args.max_batches > 0 else 1000

        val_packs: Dict[str, Dict[str, torch.Tensor]] = {}
        test_packs: Dict[str, Dict[str, torch.Tensor]] = {}
        for rname, mode, m_size in REGIMES:
            if rname in GATE_FIT_REGIMES:
                val_packs[rname] = evaluate_regime(
                    raw_m, ds["val_split"], ds["val_top"], ds["keys_mm"], ds["vals_mm"],
                    chunk_len, mode, m_size, device, max_blocks=n_val_blocks,
                )
            test_packs[rname] = evaluate_regime(
                raw_m, test_split, ds["test_top"], ds["keys_mm"], ds["vals_mm"],
                chunk_len, mode, m_size, device, max_blocks=n_test_blocks,
            )

        u_feats = torch.cat([val_packs[r]["feats"] for r in GATE_FIT_REGIMES], dim=0)
        u_blp = torch.cat([val_packs[r]["base_lp"] for r in GATE_FIT_REGIMES], dim=0)
        u_plp = torch.cat([val_packs[r]["mem_lp"] for r in GATE_FIT_REGIMES], dim=0)
        gate, gate_val_ppl = fit_gate(u_feats, u_blp, u_plp, device=device)
        print(f"  [unified gate] joint val PPL={gate_val_ppl:.4f}", flush=True)

        eval_results: Dict[str, Dict[str, float]] = {}
        for rname, mode, m_size in REGIMES:
            tp = test_packs[rname]
            grid = evaluate_joint_ppl(tp["base_lp"], tp["mem_lp"], lambdas=FULL_LAMBDAS)
            g = eval_gate(gate, tp["feats"], tp["base_lp"], tp["mem_lp"], device=device)
            entry = {
                "base_ppl": round(grid["base_ppl"], 4),
                "standalone_ppl": round(grid["standalone_ppl"], 4),
                "grid_best_test_ppl": round(grid["best_joint_ppl"], 4),
                "grid_best_lambda": grid["best_lambda"],
                "gate_test_ppl": round(g["gate_test_ppl"], 4),
                "gate_test_nll": round(g["gate_test_nll"], 6),
                "gate_lam_mean": round(g["gate_lam_mean"], 4),
            }
            if rname in val_packs:
                gv = evaluate_joint_ppl(val_packs[rname]["base_lp"], val_packs[rname]["mem_lp"], lambdas=FULL_LAMBDAS)
                vlam = gv["best_lambda"]
                fixed_nll = (
                    -torch.logaddexp(
                        tp["base_lp"] + math.log(max(1e-6, 1.0 - vlam)),
                        tp["mem_lp"] + math.log(max(1e-6, vlam)),
                    ).mean()
                ).item()
                entry["val_selected_lambda"] = vlam
                entry["fixed_test_ppl"] = round(math.exp(fixed_nll), 4)
                entry["fixed_test_nll"] = round(fixed_nll, 6)
            eval_results[rname] = entry
            print(
                f"  [test:{rname:15s}] grid={entry['grid_best_test_ppl']:.3f} "
                f"(lam={entry['grid_best_lambda']}) | gate={entry['gate_test_ppl']:.3f} "
                f"(lam_bar={entry['gate_lam_mean']:.3f}) | solo={entry['standalone_ppl']:.2f}",
                flush=True,
            )

        ckpt["unified_gate_7d"] = gate.state_dict()
        torch.save(ckpt, out_dir / "best.pt")

        results = {
            "name": args.name,
            "config": raw_m.get_config(),
            "trainable_params": raw_m.num_trainable_parameters,
            "total_params": raw_m.num_total_parameters,
            "learned_cos_scale": round(float(raw_m.ptr_cos_scale.item()), 4),
            "teacher_temp": teacher_temp,
            "base_test_stats": ds["meta"].get("test_stats", {}),
            "gate_val_ppl": round(gate_val_ppl, 4),
            "history": history,
            "test_eval": eval_results,
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[{args.name}] complete in {results['elapsed_min']:.1f} min", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
