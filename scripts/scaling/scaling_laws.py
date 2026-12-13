"""
Single-backbone scaling laws for Memory-PFN (paper Section 5.5, Figure 6).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from memory_pfn.gate import AdaptiveGate, build_gate_features, eval_gate, fit_gate
from memory_pfn.losses import FULL_LAMBDAS, compute_incontext_knn_kl_and_ce, evaluate_joint_ppl
from memory_pfn.model import MemoryPFN
from memory_pfn.paths import data_dir, ensure_dir, runs_dir
from memory_pfn.support import corpus_meta
from scripts.scaling.index import build_substore_index

EVAL_RECENCY_SCALE = 65536.0
TRAIN_RECENCY_SCALE = 32768.0

POINT_REGIMES: Tuple[Tuple[str, str, int], ...] = (
    ("zero_M0", "zero", 0),
    ("corpus_16384", "corpus", 16384),
    ("episodic_16384", "episodic", 16384),
    ("hybrid_16384", "hybrid", 16384),
)

D_STORE_GRID: Tuple[int, ...] = (1_000_000, 3_000_000, 10_000_000, 30_000_000, 120_000_000)

CORPUS_M_GRID: Tuple[int, ...] = (0, 256, 512, 1024, 2048, 4096, 8192, 16384)
EPISODIC_M_GRID: Tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)

P_EMPTY = 0.08
P_CORPUS_CUM = 0.50
P_EPISODIC_CUM = 0.78
MIN_EPISODIC_TOKENS = 2048
TRAIN_EPISODIC_TOKENS = 16384
TRAIN_HYBRID_EPISODIC_TOKENS = 8192
TRAIN_MAX_CONTEXT = 16384
TOP_CHUNKS_PER_BLOCK = 64

VAL_CHECKPOINT_BLOCKS: Tuple[int, ...] = (5000, 10000, 20000, 40000, 60000)
VAL_BLOCKS = 128


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--mode", type=str, required=True,
                   choices=["train_point", "sweep_d_store", "sweep_context_M"])
    p.add_argument("--store", type=str, default=None,
                   help="scaling datastore directory (default: $PFN_DATA_DIR/scaling_stores)")
    p.add_argument("--out", type=str, default=None,
                   help="output directory (default: $PFN_RUNS_DIR/scaling/<run_name>)")
    p.add_argument("--run_name", type=str, default="scaling_point")
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_cross_layers", type=int, default=2)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--ptr_topk", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--cos_init", type=float, default=12.0)
    p.add_argument("--max_train_tokens", type=int, default=120_000_000,
                   help="datastore budget for the data-size axis; truncates the store")
    p.add_argument("--train_blocks", type=int, default=80000)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--kl_alpha", type=float, default=0.4)
    p.add_argument("--joint_nll_weight", type=float, default=0.55)
    p.add_argument("--joint_nll_lambda", type=float, default=0.35)
    p.add_argument("--ckpt", type=str, default="",
                   help="trained reader for --mode sweep_d_store / sweep_context_M")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def _store_dir(args) -> Path:
    return Path(args.store) if args.store else data_dir("scaling_stores")


def _out_dir(args) -> Path:
    return ensure_dir(Path(args.out) if args.out else runs_dir("scaling", args.run_name))


def _episodic_meta_scaled(n_rows: int, scale: float, device: torch.device) -> torch.Tensor:
    cm = torch.zeros((n_rows, 2), device=device, dtype=torch.float32)
    cm[:, 0] = 1.0
    dist = torch.arange(n_rows, 0, -1, device=device, dtype=torch.float32)
    cm[:, 1] = 1.0 - (torch.log1p(dist) / math.log1p(scale)).clamp(0.0, 1.0)
    return cm


def _read_chunks(
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    chunk_ids: np.ndarray,
    chunk_len: int,
    n_rows: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    k = np.concatenate(
        [np.array(keys_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in chunk_ids],
        axis=0,
    )[:n_rows]
    v = np.concatenate(
        [np.array(vals_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in chunk_ids],
        axis=0,
    )[:n_rows]
    return torch.from_numpy(k), torch.from_numpy(v)


def _metric_block(grid: Dict[str, float], gate_res: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    out = {
        "base_nll": round(math.log(grid["base_ppl"]), 6),
        "base_ppl": round(grid["base_ppl"], 4),
        "solo_nll": round(math.log(grid["standalone_ppl"]), 6),
        "solo_ppl": round(grid["standalone_ppl"], 4),
        "fixed_nll": round(math.log(grid["best_joint_ppl"]), 6),
        "fixed_ppl": round(grid["best_joint_ppl"], 4),
        "fixed_lambda": grid["best_lambda"],
    }
    if gate_res is not None:
        out["gate_nll"] = round(gate_res["gate_test_nll"], 6)
        out["gate_ppl"] = round(gate_res["gate_test_ppl"], 4)
        out["gate_lam_mean"] = round(gate_res["gate_lam_mean"], 4)
    return out


@torch.no_grad()
def eval_scaling_split(
    model: MemoryPFN,
    split: Dict[str, torch.Tensor],
    top_chunks: np.ndarray,
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    chunk_len: int,
    mode: str,
    m_size: int,
    device: torch.device,
    max_blocks: int = 0,
) -> Dict[str, torch.Tensor]:
    model.eval()
    H, Y = split["h"], split["y"].long()
    base_lp = split["base_lp"].float()
    base_ent = split["base_ent"].float()
    base_pmax = split["base_pmax"].float()
    nb, L, D = H.shape
    if max_blocks > 0:
        nb = min(nb, max_blocks)
    H, Y = H[:nb], Y[:nb]
    base_lp, base_ent, base_pmax = base_lp[:nb], base_ent[:nb], base_pmax[:nb]
    past_h = H.reshape(-1, D)
    past_y = Y.reshape(-1)

    m_lps, p_ents, p_pmaxs, p_gates, s_matches = [], [], [], [], []
    for bi in range(nb):
        q_h = H[bi].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
        y_t = Y[bi].to(device=device, dtype=torch.long)

        if mode == "zero" or m_size == 0:
            ch, cw, cm, blk_has_ctx = None, None, None, False
        elif mode == "corpus":
            n_c = max(1, (m_size + chunk_len - 1) // chunk_len)
            ck, cv = _read_chunks(keys_mm, vals_mm, top_chunks[bi, :n_c], chunk_len, m_size)
            ch = ck.to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            cw = cv.to(device=device, dtype=torch.long).unsqueeze(0)
            cm = corpus_meta(ch.shape[1]).to(device).unsqueeze(0)
            blk_has_ctx = True
        elif mode == "episodic":
            ep_end = bi * L
            ep_len = min(m_size, ep_end)
            if ep_len == 0:
                ch, cw, cm, blk_has_ctx = None, None, None, False
            else:
                ch = past_h[ep_end - ep_len : ep_end].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                cw = past_y[ep_end - ep_len : ep_end].to(device=device, dtype=torch.long).unsqueeze(0)
                cm = _episodic_meta_scaled(ep_len, EVAL_RECENCY_SCALE, device).unsqueeze(0)
                blk_has_ctx = True
        elif mode == "hybrid":
            ep_end = bi * L
            ep_len = min(m_size // 2, ep_end)
            rem = m_size - ep_len
            n_c = max(1, (rem + chunk_len - 1) // chunk_len)
            ck_c, cv_c = _read_chunks(keys_mm, vals_mm, top_chunks[bi, :n_c], chunk_len, rem)
            ch_c = ck_c.to(device=device, dtype=torch.bfloat16)
            cw_c = cv_c.to(device=device, dtype=torch.long)
            cm_c = corpus_meta(ch_c.shape[0]).to(device)
            if ep_len > 0:
                ch_e = past_h[ep_end - ep_len : ep_end].to(device=device, dtype=torch.bfloat16)
                cw_e = past_y[ep_end - ep_len : ep_end].to(device=device, dtype=torch.long)
                cm_e = _episodic_meta_scaled(ep_len, EVAL_RECENCY_SCALE, device)
                ch = torch.cat([ch_e, ch_c], dim=0).unsqueeze(0)
                cw = torch.cat([cw_e, cw_c], dim=0).unsqueeze(0)
                cm = torch.cat([cm_e, cm_c], dim=0).unsqueeze(0)
            else:
                ch, cw, cm = ch_c.unsqueeze(0), cw_c.unsqueeze(0), cm_c.unsqueeze(0)
            blk_has_ctx = True
        else:
            raise ValueError(f"unknown regime mode: {mode}")

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, aux = model(q_h, ch, cw, cm, return_aux=True)
        lp_f = lp.squeeze(0).float()
        p_f = torch.exp(lp_f)
        m_lps.append(lp_f.gather(1, y_t.unsqueeze(1)).squeeze(1).cpu())
        p_ents.append((-(p_f * lp_f).sum(dim=-1)).cpu())
        p_pmaxs.append(p_f.max(dim=-1).values.cpu())
        p_gates.append(aux["ptr_gate"].squeeze(0).float().cpu())
        if blk_has_ctx and "s_match" in aux:
            s_matches.append(aux["s_match"].squeeze(0).float().cpu())
        else:
            s_matches.append(torch.zeros(L, dtype=torch.float32))

    s_match_cat = torch.cat(s_matches)
    feats = build_gate_features(
        base_ent.reshape(-1),
        base_pmax.reshape(-1),
        torch.cat(p_ents),
        torch.cat(p_pmaxs),
        torch.cat(p_gates),
        has_ctx=(mode != "zero" and m_size > 0),
        s_match=s_match_cat,
    )
    if mode == "episodic" and m_size > 0:
        feats[:, 5] = (s_match_cat.abs() > 1e-8).float()
    return {"b_lp": base_lp.reshape(-1), "m_lp": torch.cat(m_lps), "feats": feats}


def _load_store(store_dir: Path, need_surp: bool = False) -> Dict[str, object]:
    meta = json.loads((store_dir / "meta.json").read_text(encoding="utf-8"))
    D = int(meta["d_model"])
    n_contig = int(meta["contig_tokens"])
    store: Dict[str, object] = {
        "meta": meta,
        "D": D,
        "V": int(meta["vocab_size"]),
        "block_len": int(meta["block_tokens"]),
        "chunk_len": int(meta["chunk_len"]),
        "n_contig": n_contig,
        "knn_temp": float(
            meta.get("knn_temp", meta.get("best_knn_temp", meta.get("knn_temp_norm")))
        ),
        "keys_mm": np.memmap(store_dir / "contig_keys.f16.mmap", mode="r", dtype=np.float16, shape=(n_contig, D)),
        "vals_mm": np.memmap(store_dir / "contig_vals.i32.mmap", mode="r", dtype=np.int32, shape=(n_contig,)),
        "val_split": torch.load(store_dir / "val_split.pt", map_location="cpu", weights_only=False),
        "test_split": torch.load(store_dir / "test_split.pt", map_location="cpu", weights_only=False),
    }
    if need_surp:
        store["surp_mm"] = np.memmap(
            store_dir / "contig_surp.f16.mmap", mode="r", dtype=np.float16, shape=(n_contig,)
        )
    return store


def _load_reader_and_gate(
    ckpt_path: Path, base_weights_path: Path, device: torch.device
) -> Tuple[MemoryPFN, AdaptiveGate]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_w = torch.load(base_weights_path, map_location="cpu", weights_only=True)
    model = MemoryPFN.from_config(
        ckpt["config"],
        token_emb_weight=base_w["wte"],
        lm_head_weight=base_w["lm_head"],
        freeze_lm_head=True,
    ).to(device).eval()
    sd_key = "model_state_dict" if "model_state_dict" in ckpt else "model"
    model.load_state_dict(ckpt[sd_key], strict=True)
    gate = AdaptiveGate(in_dim=7).to(device).eval()
    gate.load_state_dict(ckpt["unified_gate_7d"], strict=True)
    return model, gate


def _sample_train_support(
    b: int,
    st_tok: int,
    u: float,
    train_top: np.ndarray,
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    chunk_len: int,
    device: torch.device,
):
    if u < P_EMPTY:
        return None, None, None

    if u < P_CORPUS_CUM:
        n_corpus = TOP_CHUNKS_PER_BLOCK * chunk_len
        ck, cv = _read_chunks(keys_mm, vals_mm, train_top[b, :TOP_CHUNKS_PER_BLOCK], chunk_len, n_corpus)
        ch = ck.to(device=device, dtype=torch.bfloat16)
        cw = cv.to(device=device, dtype=torch.long)
        cm = torch.zeros((ch.shape[0], 2), device=device, dtype=torch.float32)
        cm[:, 1] = torch.linspace(1.0, 0.0, ch.shape[0], device=device)
        return ch, cw, cm

    if u < P_EPISODIC_CUM and st_tok >= MIN_EPISODIC_TOKENS:
        ep_len = min(TRAIN_EPISODIC_TOKENS, st_tok)
        ch = torch.from_numpy(np.array(keys_mm[st_tok - ep_len : st_tok], copy=True)).to(
            device=device, dtype=torch.bfloat16
        )
        cw = torch.from_numpy(np.array(vals_mm[st_tok - ep_len : st_tok], copy=True)).to(
            device=device, dtype=torch.long
        )
        return ch, cw, _episodic_meta_scaled(ep_len, TRAIN_RECENCY_SCALE, device)

    ep_len = min(TRAIN_HYBRID_EPISODIC_TOKENS, (st_tok // chunk_len) * chunk_len)
    n_c = (TRAIN_MAX_CONTEXT - ep_len) // chunk_len
    ck_c, cv_c = _read_chunks(keys_mm, vals_mm, train_top[b, :n_c], chunk_len, TRAIN_MAX_CONTEXT - ep_len)
    if ep_len > 0:
        ck_e = torch.from_numpy(np.array(keys_mm[st_tok - ep_len : st_tok], copy=True))
        cv_e = torch.from_numpy(np.array(vals_mm[st_tok - ep_len : st_tok], copy=True))
        ch = torch.cat([ck_e, ck_c], dim=0).to(device=device, dtype=torch.bfloat16)
        cw = torch.cat([cv_e.long(), cv_c.long()], dim=0).to(device=device, dtype=torch.long)
        cm = torch.zeros((ch.shape[0], 2), device=device, dtype=torch.float32)
        cm[:ep_len] = _episodic_meta_scaled(ep_len, TRAIN_RECENCY_SCALE, device)
        cm[ep_len:, 1] = torch.linspace(1.0, 0.0, ch.shape[0] - ep_len, device=device)
        return ch, cw, cm

    ch = ck_c.to(device=device, dtype=torch.bfloat16)
    cw = cv_c.to(device=device, dtype=torch.long)
    cm = torch.zeros((ch.shape[0], 2), device=device, dtype=torch.float32)
    cm[:, 1] = torch.linspace(1.0, 0.0, ch.shape[0], device=device)
    return ch, cw, cm


def run_train_point(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    store_dir = _store_dir(args)
    out_dir = _out_dir(args)

    ds = _load_store(store_dir, need_surp=True)
    meta = ds["meta"]
    D, V = ds["D"], ds["V"]
    block_len, chunk_len = ds["block_len"], ds["chunk_len"]
    keys_mm, vals_mm, surp_mm = ds["keys_mm"], ds["vals_mm"], ds["surp_mm"]
    knn_temp = ds["knn_temp"]
    base_w = torch.load(store_dir / "base_weights.pt", map_location="cpu", weights_only=True)
    val_d, test_d = ds["val_split"], ds["test_split"]

    max_chunks = min(int(meta["n_chunks"]), max(128, (args.max_train_tokens // chunk_len) // 2 * 2))
    max_blks = max_chunks // 2
    eff_tokens = max_chunks * chunk_len
    train_top, val_top, test_top = build_substore_index(
        store_dir, keys_mm, vals_mm, meta, max_chunks, device, need_train_top=True
    )

    model = MemoryPFN(
        input_dim=D,
        d_model=args.d_model,
        vocab_size=V,
        n_cross_layers=args.n_cross_layers,
        n_heads=args.n_heads,
        dropout=args.dropout,
        use_ctx_meta=True,
        use_ctx_znorm=True,
        ptr_topk=args.ptr_topk,
        token_emb_weight=base_w["wte"],
        lm_head_weight=base_w["lm_head"],
        freeze_lm_head=True,
        norm_ctx_inputs=False,
        use_cosine_prior=True,
        cos_scale_init=args.cos_init,
        use_cos_stats=True,
    ).to(device)
    n_params = model.num_trainable_parameters
    print(
        f"\n[scaling:{args.run_name}] {meta['model_name']} D={D} | d={args.d_model} "
        f"L={args.n_cross_layers} | params={n_params/1e6:.2f}M | "
        f"data={eff_tokens/1e6:.2f}M tok | train_blocks={args.train_blocks:,}",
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
    total_opt_steps = max(10, args.train_blocks // args.grad_accum)
    warmup = max(2, int(0.04 * total_opt_steps))

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, total_opt_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(args.seed)
    val_points = set(VAL_CHECKPOINT_BLOCKS) | {args.train_blocks}
    val_curve: List[Dict[str, float]] = []
    best_val_nll = float("inf")
    t0 = time.time()

    model.train()
    opt.zero_grad(set_to_none=True)
    acc_loss, acc_n = 0.0, 0
    for step_b in range(1, args.train_blocks + 1):
        b = int(rng.integers(0, max_blks))
        st_tok = b * block_len
        q_h = torch.from_numpy(np.array(keys_mm[st_tok : st_tok + block_len], copy=True)).to(
            device=device, dtype=torch.bfloat16
        )
        y_t = torch.from_numpy(np.array(vals_mm[st_tok : st_tok + block_len], copy=True)).to(
            device=device, dtype=torch.long
        )
        b_lp = -torch.from_numpy(np.array(surp_mm[st_tok : st_tok + block_len], copy=True)).to(
            device=device, dtype=torch.float32
        )

        ch, cw, cm = _sample_train_support(
            b, st_tok, rng.random(), train_top, keys_mm, vals_mm, chunk_len, device
        )

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp = model(
                q_h.unsqueeze(0),
                ch.unsqueeze(0) if ch is not None else None,
                cw.unsqueeze(0) if cw is not None else None,
                cm.unsqueeze(0) if cm is not None else None,
            ).squeeze(0)
            l_base, _, _ = compute_incontext_knn_kl_and_ce(lp, q_h, y_t, ch, cw, knn_temp, args.kl_alpha)
            pfn_tgt = lp.float().gather(1, y_t.unsqueeze(1)).squeeze(1)
            lj = args.joint_nll_lambda
            jnll = -torch.logaddexp(b_lp + math.log(1.0 - lj), pfn_tgt + math.log(lj)).mean()
            loss = (1.0 - args.joint_nll_weight) * l_base + args.joint_nll_weight * jnll

        (loss / args.grad_accum).backward()
        acc_loss += float(loss.item())
        acc_n += 1

        if step_b % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()

        if step_b in val_points:
            v_corp = eval_scaling_split(model, val_d, val_top, keys_mm, vals_mm, chunk_len,
                                        "corpus", 16384, device, max_blocks=VAL_BLOCKS)
            v_hyb = eval_scaling_split(model, val_d, val_top, keys_mm, vals_mm, chunk_len,
                                       "hybrid", 16384, device, max_blocks=VAL_BLOCKS)
            gc = evaluate_joint_ppl(v_corp["b_lp"], v_corp["m_lp"], lambdas=FULL_LAMBDAS)
            gh = evaluate_joint_ppl(v_hyb["b_lp"], v_hyb["m_lp"], lambdas=FULL_LAMBDAS)
            c_nll = math.log(gc["best_joint_ppl"])
            h_nll = math.log(gh["best_joint_ppl"])
            score = 0.5 * c_nll + 0.5 * h_nll
            rec = {
                "blocks": step_b,
                "tokens_seen_m": round(step_b * block_len / 1e6, 2),
                "approx_flops": float(6.0 * n_params * (step_b * block_len)),
                "train_loss": round(acc_loss / max(1, acc_n), 4),
                "val_corp16k_nll": round(c_nll, 6),
                "val_corp16k_ppl": round(gc["best_joint_ppl"], 4),
                "val_hyb16k_nll": round(h_nll, 6),
                "val_hyb16k_ppl": round(gh["best_joint_ppl"], 4),
                "cos_scale": round(float(model.ptr_cos_scale.item()), 3),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            val_curve.append(rec)
            acc_loss, acc_n = 0.0, 0
            star = ""
            if score < best_val_nll:
                best_val_nll = score
                star = " *BEST*"
                torch.save(
                    {"model_state_dict": model.state_dict(), "config": model.get_config()},
                    out_dir / "best.pt",
                )
            print(
                f"  [{args.run_name} blk={step_b:6d}] corp_nll={c_nll:.4f} ({gc['best_joint_ppl']:.3f}) | "
                f"hyb_nll={h_nll:.4f} ({gh['best_joint_ppl']:.3f}) | "
                f"cos_s={rec['cos_scale']:.2f} | {rec['elapsed_min']}m{star}",
                flush=True,
            )
            model.train()

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_p, test_p = {}, {}
    for rname, mode, m_size in POINT_REGIMES:
        val_p[rname] = eval_scaling_split(model, val_d, val_top, keys_mm, vals_mm, chunk_len,
                                          mode, m_size, device)
        test_p[rname] = eval_scaling_split(model, test_d, test_top, keys_mm, vals_mm, chunk_len,
                                           mode, m_size, device)

    u_feats = torch.cat([val_p[r]["feats"] for r, _, _ in POINT_REGIMES], dim=0)
    u_blp = torch.cat([val_p[r]["b_lp"] for r, _, _ in POINT_REGIMES], dim=0)
    u_plp = torch.cat([val_p[r]["m_lp"] for r, _, _ in POINT_REGIMES], dim=0)
    gate, u_val_ppl = fit_gate(u_feats, u_blp, u_plp, device=device)
    ckpt["unified_gate_7d"] = gate.state_dict()
    torch.save(ckpt, out_dir / "best.pt")

    test_res = {}
    for rname, _, _ in POINT_REGIMES:
        tp = test_p[rname]
        grid = evaluate_joint_ppl(tp["b_lp"], tp["m_lp"], lambdas=FULL_LAMBDAS)
        g = eval_gate(gate, tp["feats"], tp["b_lp"], tp["m_lp"], device=device)
        test_res[rname] = _metric_block(grid, g)
        print(
            f"  [test:{rname:15s}] base={test_res[rname]['base_nll']:.4f} "
            f"({test_res[rname]['base_ppl']:.3f}) | gate={test_res[rname]['gate_nll']:.4f} "
            f"({test_res[rname]['gate_ppl']:.3f}) | solo={test_res[rname]['solo_ppl']:.2f}",
            flush=True,
        )

    results = {
        "run_name": args.run_name,
        "base_model": meta["model_name"],
        "input_dim": D,
        "config": model.get_config(),
        "trainable_params": n_params,
        "datastore_tokens": eff_tokens,
        "train_blocks": args.train_blocks,
        "learned_cos_scale": round(float(model.ptr_cos_scale.item()), 4),
        "gate_val_ppl": round(u_val_ppl, 4),
        "val_curve": val_curve,
        "test": test_res,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[scaling:{args.run_name}] complete in {results['elapsed_min']:.1f} min "
          f"-> {out_dir / 'results.json'}", flush=True)


@torch.no_grad()
def run_sweep_d_store(args):
    device = torch.device(f"cuda:{args.gpu}")
    store_dir = _store_dir(args)
    out_dir = _out_dir(args)

    ds = _load_store(store_dir)
    meta = ds["meta"]
    chunk_len = ds["chunk_len"]
    keys_mm, vals_mm = ds["keys_mm"], ds["vals_mm"]
    test_d = ds["test_split"]
    model, gate = _load_reader_and_gate(Path(args.ckpt), store_dir / "base_weights.pt", device)

    res = {"ckpt": args.ckpt, "base_model": meta["model_name"], "sweep": {}}
    for d_tok in D_STORE_GRID:
        max_chunks = min(int(meta["n_chunks"]), max(128, (d_tok // chunk_len) // 2 * 2))
        _, _, test_top = build_substore_index(
            store_dir, keys_mm, vals_mm, meta, max_chunks, device, need_train_top=False
        )
        tag = f"d_store_{max_chunks * chunk_len / 1e6:.1f}M"
        res["sweep"][tag] = {"tokens": max_chunks * chunk_len}
        for rname, mode in (("corpus_16384", "corpus"), ("hybrid_16384", "hybrid")):
            tp = eval_scaling_split(model, test_d, test_top, keys_mm, vals_mm, chunk_len,
                                    mode, 16384, device)
            grid = evaluate_joint_ppl(tp["b_lp"], tp["m_lp"], lambdas=FULL_LAMBDAS)
            g = eval_gate(gate, tp["feats"], tp["b_lp"], tp["m_lp"], device)
            res["sweep"][tag][rname] = _metric_block(grid, g)
        print(
            f"  [d_store {tag}] corpus gate={res['sweep'][tag]['corpus_16384']['gate_nll']:.4f} "
            f"({res['sweep'][tag]['corpus_16384']['gate_ppl']:.3f}) | "
            f"hybrid gate={res['sweep'][tag]['hybrid_16384']['gate_nll']:.4f}",
            flush=True,
        )

    out_path = out_dir / "sweep_d_store.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[d_store] complete -> {out_path}", flush=True)


@torch.no_grad()
def run_sweep_context_M(args):
    device = torch.device(f"cuda:{args.gpu}")
    store_dir = _store_dir(args)
    out_dir = _out_dir(args)

    ds = _load_store(store_dir)
    meta = ds["meta"]
    chunk_len = ds["chunk_len"]
    keys_mm, vals_mm = ds["keys_mm"], ds["vals_mm"]
    test_d = ds["test_split"]
    test_top = np.load(store_dir / "test_top64.npy")
    model, gate = _load_reader_and_gate(Path(args.ckpt), store_dir / "base_weights.pt", device)

    res = {"ckpt": args.ckpt, "base_model": meta["model_name"], "corpus": {}, "episodic": {}}
    for m_size in CORPUS_M_GRID:
        mode = "zero" if m_size == 0 else "corpus"
        tp = eval_scaling_split(model, test_d, test_top, keys_mm, vals_mm, chunk_len,
                                mode, m_size, device)
        grid = evaluate_joint_ppl(tp["b_lp"], tp["m_lp"], lambdas=FULL_LAMBDAS)
        g = eval_gate(gate, tp["feats"], tp["b_lp"], tp["m_lp"], device)
        res["corpus"][str(m_size)] = _metric_block(grid, g)
        print(
            f"  [context corpus   M={m_size:5d}] gate_nll={g['gate_test_nll']:.4f} "
            f"({g['gate_test_ppl']:.3f})",
            flush=True,
        )

    for m_size in EPISODIC_M_GRID:
        tp = eval_scaling_split(model, test_d, test_top, keys_mm, vals_mm, chunk_len,
                                "episodic", m_size, device)
        grid = evaluate_joint_ppl(tp["b_lp"], tp["m_lp"], lambdas=FULL_LAMBDAS)
        g = eval_gate(gate, tp["feats"], tp["b_lp"], tp["m_lp"], device)
        res["episodic"][str(m_size)] = _metric_block(grid, g)
        print(
            f"  [context episodic M={m_size:5d}] gate_nll={g['gate_test_nll']:.4f} "
            f"({g['gate_test_ppl']:.3f})",
            flush=True,
        )

    out_path = out_dir / "sweep_context_m.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[context_M] complete -> {out_path}", flush=True)


def main():
    args = parse_args()
    if args.mode == "train_point":
        run_train_point(args)
    elif args.mode == "sweep_d_store":
        run_sweep_d_store(args)
    elif args.mode == "sweep_context_M":
        run_sweep_context_M(args)


if __name__ == "__main__":
    main()
