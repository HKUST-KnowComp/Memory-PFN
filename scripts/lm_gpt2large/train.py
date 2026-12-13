"""
Train Memory-PFN on GPT2-large over WikiText-103 (paper Section 5.1).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from memory_pfn.config import parse_args_with_config
from memory_pfn.datasets import BlockDataset, collate_blocks
from memory_pfn.gate import eval_gate, fit_gate
from memory_pfn.losses import FULL_LAMBDAS, compute_incontext_knn_kl_and_ce, evaluate_joint_ppl
from memory_pfn.model import MemoryPFN
from memory_pfn.paths import data_dir, ensure_dir, runs_dir
from memory_pfn.regimes import GATE_FIT_REGIMES, REGIMES, _memmap_chunk_cache, evaluate_regime
from memory_pfn.rotation import sample_haar_orthogonal


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--name", type=str, default="memory_pfn_gpt2_large")
    p.add_argument("--data", type=str, default=None, help="datastore directory (default: $PFN_DATA_DIR/gpt2large_wt103)")
    p.add_argument("--out", type=str, default=None, help="output directory (default: $PFN_RUNS_DIR/<name>)")
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--n_cross_layers", type=int, default=6)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--ptr_topk", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--cos_init", type=float, default=12.0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_blocks", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--eval_every_blocks", type=int, default=38400)
    p.add_argument("--max_blocks", type=int, default=0, help="limit blocks per epoch for a quick run")
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--kl_alpha", type=float, default=0.4)
    p.add_argument("--joint_nll_weight", type=float, default=0.55)
    p.add_argument("--joint_nll_lambda", type=float, default=0.35)
    p.add_argument("--max_context", type=int, default=16384)
    p.add_argument("--ortho_prob", type=float, default=0.5)
    p.add_argument("--ortho_episodic_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--config", type=str, default=None, help="optional YAML config; flags override it")
    return parse_args_with_config(p)


def load_datastore(nvme_dir: Path):
    meta = json.loads((nvme_dir / "meta.json").read_text(encoding="utf-8"))
    D = int(meta["d_model"])
    V = int(meta["vocab_size"])
    block_tokens = int(meta["block_size"]) - 1
    n_contig = int(meta["contig_tokens"])

    idx = torch.load(nvme_dir / "hybrid_256_index.pt", map_location="cpu", weights_only=False)
    keys_mm = np.memmap(nvme_dir / "contig_keys.f16.mmap", mode="r", dtype=np.float16, shape=(n_contig, D))
    vals_mm = np.memmap(nvme_dir / "contig_vals.i32.mmap", mode="r", dtype=np.int32, shape=(n_contig,))
    return {
        "meta": meta,
        "D": D,
        "V": V,
        "block_tokens": block_tokens,
        "n_contig": n_contig,
        "chunk_len": int(idx["chunk_len"]),
        "n_tr_blocks": int(idx["n_tr_blocks"]),
        "knn_temp": float(idx["best_knn_temp"]),
        "train_top": idx["train_top"].numpy(),
        "valid_top": idx["valid_top"].numpy(),
        "test_top": idx["test_top"].numpy(),
        "keys_mm": keys_mm,
        "vals_mm": vals_mm,
        "valid_split": torch.load(nvme_dir / "valid_split.pt", map_location="cpu", weights_only=True),
        "test_split": torch.load(nvme_dir / "test_split.pt", map_location="cpu", weights_only=True),
        "base_weights": torch.load(nvme_dir / "base_weights.pt", map_location="cpu", weights_only=True),
    }


def build_optimizer(model: MemoryPFN, lr: float, weight_decay: float):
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


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    nvme_dir = Path(args.data) if args.data else data_dir("gpt2large_wt103")
    out_dir = ensure_dir(Path(args.out) if args.out else runs_dir(args.name))

    ds = load_datastore(nvme_dir)
    D, V, block_tokens = ds["D"], ds["V"], ds["block_tokens"]
    chunk_len, knn_temp = ds["chunk_len"], ds["knn_temp"]

    valid_split, test_split = ds["valid_split"], ds["test_split"]
    nb_val = valid_split["keys"].shape[0] // block_tokens
    nb_tst = test_split["keys"].shape[0] // block_tokens
    max_ev = 8 if args.max_blocks > 0 else 0
    if max_ev > 0:
        nb_val, nb_tst = min(nb_val, max_ev), min(nb_tst, max_ev)
    b_val_lp = valid_split["base_target_logp"][: nb_val * block_tokens].float()
    b_tst_lp = test_split["base_target_logp"][: nb_tst * block_tokens].float()

    base_w = ds["base_weights"]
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

    has_surp = (nvme_dir / "contig_surp.f16.mmap").exists()
    print(
        f"[{args.name}] D={D} d={args.d_model} L={args.n_cross_layers} "
        f"trainable={model.num_trainable_parameters/1e6:.2f}M | "
        f"blocks={ds['n_tr_blocks']:,} x {args.epochs}ep | surp={has_surp}",
        flush=True,
    )

    opt = build_optimizer(model, args.lr, args.weight_decay)
    eff_blocks = min(ds["n_tr_blocks"], args.max_blocks) if args.max_blocks > 0 else ds["n_tr_blocks"]
    total_steps = max(1, (eff_blocks * args.epochs) // (args.batch_blocks * args.grad_accum))
    warmup_steps = max(1, int(0.03 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_with_floor(total_steps, warmup_steps))
    rng = np.random.default_rng(args.seed)

    best_score = float("inf")
    history: List[Dict[str, float]] = []
    global_blocks = 0

    def run_mid_eval(tag: str, seg_loss: float, seg_ce: float, seg_dt: float):
        nonlocal best_score
        v_corp, _ = evaluate_regime(
            model, valid_split, ds["keys_mm"], ds["vals_mm"], ds["valid_top"],
            chunk_len, block_tokens, "corpus", 16384, device, max_blocks=max_ev,
        )
        v_hyb, _ = evaluate_regime(
            model, valid_split, ds["keys_mm"], ds["vals_mm"], ds["valid_top"],
            chunk_len, block_tokens, "hybrid", 16384, device, max_blocks=max_ev,
        )
        gc = evaluate_joint_ppl(b_val_lp, v_corp, lambdas=FULL_LAMBDAS)
        gh = evaluate_joint_ppl(b_val_lp, v_hyb, lambdas=FULL_LAMBDAS)
        score = 0.6 * gc["best_joint_ppl"] + 0.4 * gh["best_joint_ppl"]
        rec = {
            "tag": tag,
            "blocks_seen": global_blocks,
            "tokens_seen_m": round(global_blocks * block_tokens / 1e6, 2),
            "train_loss": round(seg_loss, 4),
            "train_ce": round(seg_ce, 4),
            "val_corp16k_ppl": gc["best_joint_ppl"],
            "val_corp16k_solo": gc["standalone_ppl"],
            "val_hyb16k_ppl": gh["best_joint_ppl"],
            "val_hyb16k_solo": gh["standalone_ppl"],
            "val_score": round(score, 4),
            "cos_scale": round(float(model.ptr_cos_scale.item()), 3),
            "lr": round(sched.get_last_lr()[0], 7),
            "seg_min": round(seg_dt / 60.0, 2),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        history.append(rec)
        star = ""
        if score < best_score:
            best_score = score
            star = " *BEST*"
            torch.save(
                {"model_state_dict": model.state_dict(), "config": model.get_config(), "val_rec": rec},
                out_dir / "best.pt",
            )
        (out_dir / "progress.json").write_text(
            json.dumps({"history": history, "best_score": best_score}, indent=2)
        )
        print(
            f"  [{tag}] blk={global_blocks:,} ({rec['tokens_seen_m']:.1f}M) | "
            f"loss={seg_loss:.4f} ce={seg_ce:.4f} | "
            f"val_corp16k={gc['best_joint_ppl']:.3f} (solo {gc['standalone_ppl']:.2f}) | "
            f"val_hyb16k={gh['best_joint_ppl']:.3f} (solo {gh['standalone_ppl']:.2f}) | "
            f"{rec['elapsed_min']}m{star}",
            flush=True,
        )
        model.train()

    for ep in range(1, args.epochs + 1):
        perm = rng.permutation(ds["n_tr_blocks"])[:eff_blocks]
        block_ds = BlockDataset(
            nvme_dir, ds["n_contig"], D, block_tokens, chunk_len, ds["train_top"], perm,
            max_context=args.max_context, seed=args.seed + ep * 10000,
        )
        loader = DataLoader(
            block_ds,
            batch_size=args.batch_blocks,
            shuffle=False,
            num_workers=0 if args.max_blocks > 0 else args.num_workers,
            pin_memory=True,
            prefetch_factor=None if args.max_blocks > 0 else 4,
            collate_fn=collate_blocks,
        )

        model.train()
        opt.zero_grad(set_to_none=True)
        seg_loss = seg_ce = 0.0
        seg_cnt = accum_cnt = blocks_since_eval = seg_idx = 0
        t_seg = time.time()

        for pack in loader:
            if pack[0] == "batched":
                _, q_cpu, y_cpu, blp_cpu, ck_cpu, cw_cpu, cm_cpu, all_ep = pack
                B = q_cpu.shape[0]
                use_ortho = (
                    args.ortho_prob > 0.0
                    and ((not args.ortho_episodic_only) or all_ep)
                    and rng.random() < args.ortho_prob
                )
                ortho_R = sample_haar_orthogonal(D, device) if use_ortho else None
                q_g = q_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                y_g = y_cpu.to(device=device, dtype=torch.long, non_blocking=True)
                blp_g = blp_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
                ck_g = ck_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                cw_g = cw_cpu.to(device=device, dtype=torch.long, non_blocking=True)
                cm_g = cm_cpu.to(device=device, dtype=torch.float32, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lp_all = model(q_g, ck_g, cw_g, cm_g, ortho_R=ortho_R)
                    loss_sum = 0.0
                    for bi in range(B):
                        l_i, ce_i, _ = compute_incontext_knn_kl_and_ce(
                            lp_all[bi], q_g[bi], y_g[bi], ck_g[bi], cw_g[bi], knn_temp, args.kl_alpha
                        )
                        if has_surp and args.joint_nll_weight > 0.0:
                            pfn_tgt = lp_all[bi].float().gather(1, y_g[bi].unsqueeze(1)).squeeze(1)
                            lj = args.joint_nll_lambda
                            jnll = -torch.logaddexp(
                                blp_g[bi] + math.log(1.0 - lj), pfn_tgt + math.log(lj)
                            ).mean()
                            l_i = (1.0 - args.joint_nll_weight) * l_i + args.joint_nll_weight * jnll
                        loss_sum = loss_sum + l_i
                        seg_ce += ce_i
                    loss = loss_sum / B
                (loss / args.grad_accum).backward()
                seg_loss += float(loss.item()) * B
                seg_cnt += B
                global_blocks += B
                blocks_since_eval += B
            else:
                items = pack[1]
                B = len(items)
                for q_c, y_c, blp_c, ck_c, cw_c, cm_c, has_ctx, is_ep in items:
                    use_ortho = (
                        args.ortho_prob > 0.0
                        and ((not args.ortho_episodic_only) or (is_ep == 1))
                        and rng.random() < args.ortho_prob
                    )
                    ortho_R = sample_haar_orthogonal(D, device) if use_ortho else None
                    q_g = q_c.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                    y_g = y_c.to(device=device, dtype=torch.long, non_blocking=True)
                    blp_g = blp_c.to(device=device, dtype=torch.float32, non_blocking=True)
                    if has_ctx == 1:
                        ck_g = ck_c.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                        cw_g = cw_c.to(device=device, dtype=torch.long, non_blocking=True)
                        cm_g = cm_c.to(device=device, dtype=torch.float32, non_blocking=True)
                    else:
                        ck_g, cw_g, cm_g = None, None, None
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lp = model(
                            q_g.unsqueeze(0),
                            ck_g.unsqueeze(0) if ck_g is not None else None,
                            cw_g.unsqueeze(0) if cw_g is not None else None,
                            cm_g.unsqueeze(0) if cm_g is not None else None,
                            ortho_R=ortho_R,
                        ).squeeze(0)
                        l_i, ce_i, _ = compute_incontext_knn_kl_and_ce(
                            lp, q_g, y_g, ck_g, cw_g, knn_temp, args.kl_alpha
                        )
                        if has_surp and args.joint_nll_weight > 0.0:
                            pfn_tgt = lp.float().gather(1, y_g.unsqueeze(1)).squeeze(1)
                            lj = args.joint_nll_lambda
                            jnll = -torch.logaddexp(
                                blp_g + math.log(1.0 - lj), pfn_tgt + math.log(lj)
                            ).mean()
                            l_i = (1.0 - args.joint_nll_weight) * l_i + args.joint_nll_weight * jnll
                    (l_i / (B * args.grad_accum)).backward()
                    seg_loss += float(l_i.item())
                    seg_ce += ce_i
                    seg_cnt += 1
                    global_blocks += 1
                    blocks_since_eval += 1

            accum_cnt += 1
            if accum_cnt >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                accum_cnt = 0

            if blocks_since_eval >= args.eval_every_blocks:
                seg_idx += 1
                run_mid_eval(
                    f"Ep{ep}.{seg_idx}",
                    seg_loss / max(1, seg_cnt),
                    seg_ce / max(1, seg_cnt),
                    time.time() - t_seg,
                )
                seg_loss, seg_ce, seg_cnt, blocks_since_eval = 0.0, 0.0, 0, 0
                t_seg = time.time()

        if blocks_since_eval > 0:
            run_mid_eval(
                f"Ep{ep}.end",
                seg_loss / max(1, seg_cnt),
                seg_ce / max(1, seg_cnt),
                time.time() - t_seg,
            )

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_cache, test_cache = {}, {}
    for rname, mode, m_size in REGIMES:
        n_c_need = (m_size + chunk_len - 1) // chunk_len if m_size > 0 else 0
        val_cc = test_cc = None
        if mode in ("corpus", "hybrid") and m_size > 0:
            val_cc = _memmap_chunk_cache(ds["keys_mm"], ds["vals_mm"], ds["valid_top"], nb_val, n_c_need, chunk_len, D)
            test_cc = _memmap_chunk_cache(ds["keys_mm"], ds["vals_mm"], ds["test_top"], nb_tst, n_c_need, chunk_len, D)
        if rname in GATE_FIT_REGIMES:
            val_cache[rname] = evaluate_regime(
                model, valid_split, ds["keys_mm"], ds["vals_mm"], ds["valid_top"],
                chunk_len, block_tokens, mode, m_size, device, max_blocks=max_ev, cache=val_cc,
            )
        test_cache[rname] = evaluate_regime(
            model, test_split, ds["keys_mm"], ds["vals_mm"], ds["test_top"],
            chunk_len, block_tokens, mode, m_size, device, max_blocks=max_ev, cache=test_cc,
        )

    u_feats = torch.cat([val_cache[r][1] for r in GATE_FIT_REGIMES], dim=0)
    u_blp = torch.cat([b_val_lp for _ in GATE_FIT_REGIMES], dim=0)
    u_plp = torch.cat([val_cache[r][0] for r in GATE_FIT_REGIMES], dim=0)
    gate, u_val_ppl = fit_gate(u_feats, u_blp, u_plp, device=device)
    print(f"  [unified gate] joint val PPL={u_val_ppl:.4f}", flush=True)

    eval_results = {}
    for rname, mode, m_size in REGIMES:
        t_lp, t_feats = test_cache[rname]
        grid = evaluate_joint_ppl(b_tst_lp, t_lp, lambdas=FULL_LAMBDAS)
        g = eval_gate(gate, t_feats, b_tst_lp, t_lp, device=device)
        entry = {
            "base_ppl": round(grid["base_ppl"], 4),
            "standalone_ppl": round(grid["standalone_ppl"], 4),
            "grid_best_test_ppl": round(grid["best_joint_ppl"], 4),
            "grid_best_lambda": grid["best_lambda"],
            "gate_test_ppl": round(g["gate_test_ppl"], 4),
            "gate_test_nll": round(g["gate_test_nll"], 6),
            "gate_lam_mean": round(g["gate_lam_mean"], 4),
        }
        if rname in val_cache:
            gv = evaluate_joint_ppl(b_val_lp, val_cache[rname][0], lambdas=FULL_LAMBDAS)
            vlam = gv["best_lambda"]
            fixed_nll = (
                -torch.logaddexp(
                    b_tst_lp + math.log(max(1e-6, 1.0 - vlam)), t_lp + math.log(max(1e-6, vlam))
                ).mean()
            ).item()
            entry["val_selected_lambda"] = vlam
            entry["fixed_test_ppl"] = round(math.exp(fixed_nll), 4)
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
        "config": model.get_config(),
        "trainable_params": model.num_trainable_parameters,
        "total_params": model.num_total_parameters,
        "learned_cos_scale": round(float(model.ptr_cos_scale.item()), 4),
        "knn_temp": knn_temp,
        "gate_val_ppl": round(u_val_ppl, 4),
        "history": history,
        "test_eval": eval_results,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[{args.name}] complete in {results['elapsed_min']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
