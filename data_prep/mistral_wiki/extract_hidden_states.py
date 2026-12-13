"""
Build the Wikipedia datastore for Memory-PFN on Mistral-7B (paper Section 5.2).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from data_prep.gpt2large_wt103.build_retrieval_index import build_sparse_tfidf
from memory_pfn.paths import data_dir, ensure_dir

W_DENSE = 0.45
W_SPARSE = 0.55

DIST_NORM = 1000.0

CANDIDATE_TEMPS: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--raw_dir", type=str, default=None,
                   help="raw corpus shards from download_and_index_wiki (default: $PFN_DATA_DIR/enwiki_raw)")
    p.add_argument("--base_model", type=str, default="mistralai/Mistral-7B-v0.3",
                   help="HuggingFace id or local path of the frozen backbone")
    p.add_argument("--out", type=str, default=None,
                   help="datastore directory (default: $PFN_DATA_DIR/mistral7b_wiki)")
    p.add_argument("--layer_idx", type=int, default=-1,
                   help="block whose MLP input is hooked; -1 is the final block")
    p.add_argument("--block_len", type=int, default=1024, help="active tokens kept per corpus row")
    p.add_argument("--chunk_len", type=int, default=256, help="retrieval chunk length")
    p.add_argument("--n_train_blocks", type=int, default=50_000, help="50,000 x 1,024 = 51.2M tokens")
    p.add_argument("--n_val_blocks", type=int, default=1500)
    p.add_argument("--n_test_blocks", type=int, default=2000)
    p.add_argument("--val_test_shards", type=int, default=24,
                   help="first N test shards form validation; the rest form test")
    p.add_argument("--top_chunks", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world_size", type=int, default=1)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--val_test_only", action="store_true", help="skip the training store (rank 0 only)")
    p.add_argument("--build_index", action="store_true", help="run the retrieval-index stage instead")
    return p.parse_args()


def _resolve_layer(lm, layer_idx: int):
    layers = lm.model.layers
    resolved = layer_idx if layer_idx >= 0 else len(layers) + layer_idx
    return resolved, layers[resolved]


@torch.no_grad()
def extract_store(args) -> None:
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    raw_dir = Path(args.raw_dir) if args.raw_dir else data_dir("enwiki_raw")
    out_dir = ensure_dir(Path(args.out) if args.out else data_dir("mistral7b_wiki"))
    block_len = args.block_len

    train_shards = sorted((raw_dir / "train").glob("*.arrow"))
    test_shards = sorted((raw_dir / "test").glob("*.arrow"))
    assert train_shards and test_shards, f"no corpus shards under {raw_dir}"

    my_train_shards = train_shards[args.rank :: args.world_size]
    my_target = args.n_train_blocks // args.world_size
    if args.rank == 0:
        my_target += args.n_train_blocks - my_target * args.world_size

    print(
        f"[rank {args.rank}] loading {args.base_model} on {device} "
        f"(target={my_target:,} blocks from {len(my_train_shards)} shards)",
        flush=True,
    )
    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16).to(device).eval()
    D = int(base.config.hidden_size)
    V = int(base.config.vocab_size)
    resolved_layer, layer = _resolve_layer(base, args.layer_idx)

    if args.rank == 0:
        torch.save(
            {
                "wte": base.model.embed_tokens.weight.detach().float().cpu(),
                "lm_head": base.lm_head.weight.detach().float().cpu(),
            },
            out_dir / "base_weights.pt",
        )
        print("[rank 0] wrote base_weights.pt", flush=True)

    captured: Dict[str, torch.Tensor] = {}

    def _hook(mod, inp, out):
        captured["h"] = inp[0]

    handle = layer.mlp.register_forward_hook(_hook)
    total_tok = args.n_train_blocks * block_len

    if not args.val_test_only:
        ready_flag = out_dir / ".mmap_ready"
        if args.rank == 0:
            np.memmap(out_dir / "contig_keys.f16.mmap", mode="w+", dtype=np.float16, shape=(total_tok, D)).flush()
            np.memmap(out_dir / "contig_vals.i32.mmap", mode="w+", dtype=np.int32, shape=(total_tok,)).flush()
            np.memmap(out_dir / "contig_surp.f16.mmap", mode="w+", dtype=np.float16, shape=(total_tok,)).flush()
            ready_flag.write_text("ok", encoding="utf-8")
        else:
            while not ready_flag.exists():
                time.sleep(0.5)

        keys_mm = np.memmap(out_dir / "contig_keys.f16.mmap", mode="r+", dtype=np.float16, shape=(total_tok, D))
        vals_mm = np.memmap(out_dir / "contig_vals.i32.mmap", mode="r+", dtype=np.int32, shape=(total_tok,))
        surp_mm = np.memmap(out_dir / "contig_surp.f16.mmap", mode="r+", dtype=np.float16, shape=(total_tok,))

        offset_blocks = 0 if args.rank == 0 else (args.n_train_blocks - my_target)
        quota_base = my_target // len(my_train_shards)
        rem = my_target - quota_base * len(my_train_shards)
        written = 0
        buf_ids: List[List[int]] = []
        buf_lbl: List[List[int]] = []

        def flush_batch() -> None:
            nonlocal written
            if not buf_ids:
                return
            ids_t = torch.tensor(np.asarray(buf_ids), dtype=torch.long, device=device)
            lbl_t = torch.tensor(np.asarray(buf_lbl), dtype=torch.long, device=device)
            out = base(input_ids=ids_t, use_cache=False)
            h_all = captured["h"]
            logits = out.logits
            for bi in range(ids_t.shape[0]):
                mask = lbl_t[bi, 1:] != -100
                h_act = h_all[bi, :-1][mask]
                y_act = lbl_t[bi, 1:][mask]
                lg_act = logits[bi, :-1][mask]
                n_act = y_act.shape[0]
                if n_act < block_len:
                    pad_n = block_len - n_act
                    h_act = torch.cat([h_act, h_act[-1:].expand(pad_n, -1)], dim=0)
                    y_act = torch.cat([y_act, y_act[-1:].expand(pad_n)], dim=0)
                    lg_act = torch.cat([lg_act, lg_act[-1:].expand(pad_n, -1)], dim=0)
                else:
                    h_act, y_act, lg_act = h_act[:block_len], y_act[:block_len], lg_act[:block_len]

                lsm = F.log_softmax(lg_act.float(), dim=-1)
                surp = (-lsm.gather(1, y_act.unsqueeze(1)).squeeze(1)).clamp(0.0, 30.0)

                st = (offset_blocks + written) * block_len
                keys_mm[st : st + block_len] = h_act.to(torch.float16).cpu().numpy()
                vals_mm[st : st + block_len] = y_act.to(torch.int32).cpu().numpy()
                surp_mm[st : st + block_len] = surp.to(torch.float16).cpu().numpy()
                written += 1
            buf_ids.clear()
            buf_lbl.clear()

        t_ext = time.time()
        for si, sp in enumerate(my_train_shards):
            q = quota_base + (1 if si < rem else 0)
            if q <= 0 or written >= my_target:
                continue
            ds = datasets.Dataset.from_file(str(sp))
            n_rows = len(ds)
            if n_rows == 0:
                continue
            start_r = 1 if n_rows > q else 0
            picks = np.linspace(start_r, n_rows - 1, min(q, n_rows - start_r)).astype(int)
            for r in picks:
                ex = ds[int(r)]
                buf_ids.append(ex["input_ids"])
                buf_lbl.append(ex["labels"])
                if len(buf_ids) >= args.batch_size:
                    flush_batch()
                    if written % 2000 < args.batch_size:
                        dt = max(1e-6, time.time() - t_ext)
                        print(
                            f"[rank {args.rank}] {written:,}/{my_target:,} blocks "
                            f"({written * block_len / 1e6:.2f}M tok) | "
                            f"{written * block_len / dt:,.0f} tok/s ({dt:.1f}s)",
                            flush=True,
                        )
        flush_batch()
        keys_mm.flush()
        vals_mm.flush()
        surp_mm.flush()
        print(f"[rank {args.rank}] train extraction done: {written:,} blocks in {time.time() - t_ext:.1f}s", flush=True)

    if args.rank == 0:
        def extract_eval_split(shards: List[Path], max_blocks: int, split_name: str) -> Dict[str, float]:
            all_h, all_y, all_blp, all_bent, all_bpmax = [], [], [], [], []
            cnt = 0
            for sp in shards:
                ds = datasets.Dataset.from_file(str(sp))
                for r in range(len(ds)):
                    if cnt >= max_blocks:
                        break
                    ex = ds[r]
                    ids_t = torch.tensor(ex["input_ids"], dtype=torch.long, device=device).unsqueeze(0)
                    lbl_t = torch.tensor(ex["labels"], dtype=torch.long, device=device)
                    out = base(input_ids=ids_t, use_cache=False)
                    mask = lbl_t[1:] != -100
                    h_act = captured["h"][0, :-1][mask]
                    y_act = lbl_t[1:][mask]
                    lg_act = out.logits[0, :-1][mask].float()
                    if y_act.shape[0] < block_len:
                        continue
                    h_act, y_act, lg_act = h_act[:block_len], y_act[:block_len], lg_act[:block_len]
                    lsm = F.log_softmax(lg_act, dim=-1)
                    probs = torch.exp(lsm)
                    all_h.append(h_act.to(torch.float16).cpu())
                    all_y.append(y_act.to(torch.int32).cpu())
                    all_blp.append(lsm.gather(1, y_act.unsqueeze(1)).squeeze(1).cpu())
                    all_bent.append((-(probs * lsm).sum(dim=-1)).cpu())
                    all_bpmax.append(probs.max(dim=-1).values.cpu())
                    cnt += 1
                if cnt >= max_blocks:
                    break

            blp = torch.stack(all_blp, dim=0)
            base_ppl = math.exp(-blp.mean().item())
            print(f"[{split_name}] {cnt} blocks ({cnt * block_len / 1e6:.2f}M tok) | base PPL={base_ppl:.3f}", flush=True)
            torch.save(
                {
                    "h": torch.stack(all_h, dim=0),
                    "y": torch.stack(all_y, dim=0),
                    "base_lp": blp,
                    "base_ent": torch.stack(all_bent, dim=0),
                    "base_pmax": torch.stack(all_bpmax, dim=0),
                    "base_ppl": base_ppl,
                },
                out_dir / f"{split_name}_split.pt",
            )
            return {"base_ppl": base_ppl, "n_blocks": cnt}

        n_vt = args.val_test_shards
        val_stats = extract_eval_split(test_shards[:n_vt], args.n_val_blocks, "val")
        test_stats = extract_eval_split(test_shards[n_vt:], args.n_test_blocks, "test")
        (out_dir / "meta.json").write_text(
            json.dumps(
                {
                    "model_name": args.base_model,
                    "layer_idx": resolved_layer,
                    "d_model": D,
                    "vocab_size": V,
                    "block_tokens": block_len,
                    "n_train_blocks": args.n_train_blocks,
                    "contig_tokens": total_tok,
                    "chunk_len": args.chunk_len,
                    "n_chunks": total_tok // args.chunk_len,
                    "dist_norm_factor": DIST_NORM,
                    "val_stats": val_stats,
                    "test_stats": test_stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    handle.remove()
    print(f"[rank {args.rank}] stage complete in {(time.time() - t0) / 60:.1f} min", flush=True)


@torch.no_grad()
def build_hybrid_index(args) -> None:
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    out_dir = Path(args.out) if args.out else data_dir("mistral7b_wiki")
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    D = int(meta["d_model"])
    V = int(meta["vocab_size"])
    n_contig = int(meta["contig_tokens"])
    chunk_len = int(meta["chunk_len"])
    n_chunks = int(meta["n_chunks"])
    block_len = int(meta["block_tokens"])
    n_train_blocks = int(meta["n_train_blocks"])
    top_k = args.top_chunks
    chunks_per_blk = block_len // chunk_len

    keys_mm = np.memmap(out_dir / "contig_keys.f16.mmap", mode="r", dtype=np.float16, shape=(n_contig, D))
    vals_mm = np.memmap(out_dir / "contig_vals.i32.mmap", mode="r", dtype=np.int32, shape=(n_contig,))
    vals_cpu = torch.from_numpy(np.array(vals_mm[: n_chunks * chunk_len], copy=True)).long()

    freq = torch.bincount(vals_cpu.clamp(0, V - 1), minlength=V).float()
    idf = torch.log((vals_cpu.numel() + 1.0) / (freq + 10.0)).clamp(min=0.0)
    idf[torch.topk(freq, k=80).indices] = 0.0
    idf[:3] = 0.0
    idf_gpu = idf.to(device)

    print(f"[index] IDF-weighted dense centroids for {n_chunks:,} x {chunk_len}-token chunks", flush=True)
    centroids = torch.empty((n_chunks, D), dtype=torch.float16, device=device)
    for s in range(0, n_chunks, 4096):
        e = min(n_chunks, s + 4096)
        kh = torch.from_numpy(
            np.array(keys_mm[s * chunk_len : e * chunk_len], copy=True)
        ).to(device, dtype=torch.float32).view(e - s, chunk_len, D)
        kw = vals_cpu[s * chunk_len : e * chunk_len].to(device).view(e - s, chunk_len)
        w = idf_gpu[kw.clamp(0, V - 1)].unsqueeze(-1) + 0.05
        c = (kh * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-4)
        centroids[s:e] = F.normalize(c, p=2, dim=-1).to(torch.float16)

    print(f"[index] sparse TF-IDF matrix ({n_chunks:,} x {V})", flush=True)
    sp_chunks = build_sparse_tfidf(vals_cpu.view(n_chunks, chunk_len), V, idf, device)

    def fuse(sim_b: torch.Tensor, sim_d: torch.Tensor) -> torch.Tensor:
        zb = (sim_b - sim_b.mean(dim=-1, keepdim=True)) / sim_b.std(dim=-1, keepdim=True).clamp(min=1e-4)
        zd = (sim_d - sim_d.mean(dim=-1, keepdim=True)) / sim_d.std(dim=-1, keepdim=True).clamp(min=1e-4)
        return W_SPARSE * zb + W_DENSE * zd

    print(f"[index] hybrid top-{top_k} for {n_train_blocks:,} train blocks", flush=True)
    train_top = np.empty((n_train_blocks, top_k), dtype=np.int32)
    qb = 512
    for s in range(0, n_train_blocks, qb):
        e = min(n_train_blocks, s + qb)
        q_tok = vals_cpu[s * block_len : e * block_len].view(e - s, block_len)
        sp_q = build_sparse_tfidf(q_tok, V, idf, device)
        sim_b = torch.sparse.mm(sp_chunks, sp_q.to_dense().t()).t().float()

        q_c = centroids[s * chunks_per_blk : e * chunks_per_blk].float().view(e - s, chunks_per_blk, D).mean(dim=1)
        q_c = F.normalize(q_c, p=2, dim=-1).to(torch.float16)
        sim_d = torch.matmul(q_c, centroids.t()).float()
        sim = fuse(sim_b, sim_d)

        for bi in range(e - s):
            b_idx = s + bi
            lo = max(0, b_idx * chunks_per_blk - 4)
            hi = min(n_chunks, (b_idx + 1) * chunks_per_blk + 4)
            sim[bi, lo:hi] = -1e9
        train_top[s:e] = torch.topk(sim, k=top_k, dim=-1).indices.to(torch.int32).cpu().numpy()
        if (e % 10000 == 0) or e == n_train_blocks:
            print(f"  train_top {e:,}/{n_train_blocks:,} ({time.time() - t0:.1f}s)", flush=True)

    def query_eval_split(split_name: str) -> np.ndarray:
        sp_data = torch.load(out_dir / f"{split_name}_split.pt", map_location="cpu", weights_only=True)
        H = sp_data["h"]
        Y = sp_data["y"].long()
        N = H.shape[0]
        prev_y = torch.cat([Y[:1], Y[:-1]], dim=0)
        prev_h = torch.cat([H[:1], H[:-1]], dim=0)
        out_top = np.empty((N, top_k), dtype=np.int32)
        for s in range(0, N, 256):
            e = min(N, s + 256)
            sp_q = build_sparse_tfidf(prev_y[s:e], V, idf, device)
            sim_b = torch.sparse.mm(sp_chunks, sp_q.to_dense().t()).t().float()
            kh = prev_h[s:e].to(device, dtype=torch.float32)
            w = idf_gpu[prev_y[s:e].to(device).clamp(0, V - 1)].unsqueeze(-1) + 0.05
            q_c = F.normalize((kh * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-4), p=2, dim=-1).to(torch.float16)
            sim_d = torch.matmul(q_c, centroids.t()).float()
            out_top[s:e] = torch.topk(fuse(sim_b, sim_d), k=top_k, dim=-1).indices.to(torch.int32).cpu().numpy()
        return out_top

    val_top = query_eval_split("val")
    test_top = query_eval_split("test")

    val_data = torch.load(out_dir / "val_split.pt", map_location="cpu", weights_only=True)
    t_nlls = {tp: 0.0 for tp in CANDIDATE_TEMPS}
    n_tok = 0
    for bi in range(min(128, val_top.shape[0])):
        q = val_data["h"][bi].to(device, dtype=torch.float32)
        y = val_data["y"][bi].to(device, dtype=torch.long)
        blp = val_data["base_lp"][bi].to(device, dtype=torch.float32)
        cids = val_top[bi][:top_k]
        ch = torch.stack(
            [torch.from_numpy(np.array(keys_mm[c * chunk_len : (c + 1) * chunk_len], copy=True)) for c in cids]
        ).reshape(-1, D).to(device, dtype=torch.float32)
        cw = torch.stack(
            [torch.from_numpy(np.array(vals_mm[c * chunk_len : (c + 1) * chunk_len], copy=True)) for c in cids]
        ).reshape(-1).to(device, dtype=torch.long)
        d2 = (
            q.pow(2).sum(-1, keepdim=True) + ch.pow(2).sum(-1).unsqueeze(0) - 2.0 * (q @ ch.t())
        ).clamp(min=0.0) / DIST_NORM
        top_d, top_i = torch.topk(d2, k=128, dim=-1, largest=False)
        hit = (cw[top_i] == y.unsqueeze(1)).float()
        for tp in CANDIDATE_TEMPS:
            p_y = (F.softmax(-top_d / tp, dim=-1) * hit).sum(dim=-1).clamp(min=1e-12)
            j_lp = torch.logaddexp(blp + math.log(0.75), torch.log(p_y) + math.log(0.25))
            t_nlls[tp] += (-j_lp).sum().item()
        n_tok += y.numel()
    best_tp = min(CANDIDATE_TEMPS, key=lambda tp: t_nlls[tp])
    print(
        f"[index] knn_temp_norm={best_tp} | "
        + " ".join(f"T={tp}:{math.exp(t_nlls[tp] / n_tok):.3f}" for tp in CANDIDATE_TEMPS),
        flush=True,
    )

    np.save(out_dir / f"train_top{top_k}.npy", train_top)
    np.save(out_dir / f"val_top{top_k}.npy", val_top)
    np.save(out_dir / f"test_top{top_k}.npy", test_top)
    meta["knn_temp_norm"] = float(best_tp)
    meta["top_chunks"] = top_k
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[index] done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


def main():
    args = parse_args()
    if args.build_index:
        build_hybrid_index(args)
    else:
        extract_store(args)


if __name__ == "__main__":
    main()
