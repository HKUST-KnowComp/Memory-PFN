"""
Build the 256-token hybrid retrieval index over the WikiText-103 datastore
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

from memory_pfn.losses import FULL_LAMBDAS, evaluate_joint_ppl
from memory_pfn.paths import data_dir

W_DENSE = 0.45
W_SPARSE = 0.55

CANDIDATE_TEMPS: Tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--data", type=str, default=None, help="datastore directory (default: $PFN_DATA_DIR/gpt2large_wt103)")
    p.add_argument("--mmap_dir", type=str, default=None,
                   help="optional faster local mirror holding the two contig memmaps")
    p.add_argument("--chunk_len", type=int, default=256)
    p.add_argument("--top_chunks", type=int, default=64, help="64 x 256 = 16,384 support rows per block")
    p.add_argument("--exclude_chunk_radius", type=int, default=20,
                   help="chunks masked around a train block (20 chunks = +-5,120 tokens)")
    p.add_argument("--query_batch", type=int, default=128)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def build_sparse_tfidf(
    token_blocks: torch.Tensor,
    vocab_size: int,
    idf: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    n_docs, L = token_blocks.shape
    rows = torch.arange(n_docs, dtype=torch.long).unsqueeze(1).expand(n_docs, L).reshape(-1)
    cols = token_blocks.reshape(-1).long().clamp(0, vocab_size - 1)
    vals = torch.ones_like(rows, dtype=torch.float32)
    sp = torch.sparse_coo_tensor(torch.stack([rows, cols], dim=0), vals, size=(n_docs, vocab_size)).coalesce()
    idx = sp.indices()
    tf = torch.log1p(sp.values()) * idf[idx[1]]
    row_norm2 = torch.zeros((n_docs,), dtype=torch.float32)
    row_norm2.scatter_add_(0, idx[0], tf * tf)
    tf = tf / row_norm2.sqrt().clamp(min=1e-6)[idx[0]]
    return torch.sparse_coo_tensor(idx, tf, size=(n_docs, vocab_size)).coalesce().to(device)


@torch.no_grad()
def compute_token_idf(vals_cpu: torch.Tensor, vocab_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    freq = torch.bincount(vals_cpu.clamp(0, vocab_size - 1), minlength=vocab_size).float()
    idf = torch.log((vals_cpu.numel() + 1.0) / (freq + 10.0)).clamp(min=0.0)
    idf[torch.topk(freq, k=100).indices] = 0.0
    return idf, idf.to(device)


@torch.no_grad()
def idf_centroids(
    keys_mm: np.memmap,
    token_ids: torch.Tensor,
    n_rows: int,
    row_len: int,
    d_model: int,
    idf_gpu: torch.Tensor,
    device: torch.device,
    batch: int = 4096,
) -> torch.Tensor:
    out = torch.empty((n_rows, d_model), device=device, dtype=torch.float16)
    for s in range(0, n_rows, batch):
        e = min(n_rows, s + batch)
        tk_s, tk_e = s * row_len, e * row_len
        k_sub = torch.from_numpy(np.array(keys_mm[tk_s:tk_e], copy=True)).to(device=device, dtype=torch.float32)
        v_sub = token_ids[tk_s:tk_e].to(device=device)
        k_sub = k_sub.view(e - s, row_len, d_model)
        w_sub = idf_gpu[v_sub].view(e - s, row_len, 1)
        out[s:e] = F.normalize((k_sub * w_sub).sum(dim=1), p=2, dim=-1).to(torch.float16)
    return out


@torch.no_grad()
def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    ds_dir = Path(args.data) if args.data else data_dir("gpt2large_wt103")
    mmap_dir = Path(args.mmap_dir) if args.mmap_dir else ds_dir

    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    D = int(meta["d_model"])
    V = int(meta["vocab_size"])
    block_tokens = int(meta["block_size"]) - 1
    n_contig = int(meta["contig_tokens"])
    chunk_len = args.chunk_len
    n_chunks = n_contig // chunk_len
    n_tr_blocks = (n_chunks * chunk_len) // block_tokens

    print(
        f"[index] {ds_dir.name} | D={D} | contig={n_contig:,} | chunks={n_chunks:,} (len={chunk_len}) | "
        f"train blocks={n_tr_blocks:,}",
        flush=True,
    )

    keys_mm = np.memmap(mmap_dir / "contig_keys.f16.mmap", mode="r", dtype=np.float16, shape=(n_contig, D))
    vals_mm = np.memmap(mmap_dir / "contig_vals.i32.mmap", mode="r", dtype=np.int32, shape=(n_contig,))
    vals_cpu = torch.from_numpy(np.array(vals_mm[: n_chunks * chunk_len], copy=True)).long()

    idf_cpu, idf_gpu = compute_token_idf(vals_cpu, V, device)

    t_c = time.time()
    c_dense = idf_centroids(keys_mm, vals_cpu, n_chunks, chunk_len, D, idf_gpu, device)
    tr_block_dense = idf_centroids(keys_mm, vals_cpu, n_tr_blocks, block_tokens, D, idf_gpu, device, batch=2048)
    print(f"[index] dense IDF centroids in {time.time() - t_c:.1f}s", flush=True)

    t_s = time.time()
    sp_chunks = build_sparse_tfidf(vals_cpu.view(n_chunks, chunk_len), V, idf_cpu, device)
    c_dense_t = c_dense.t().contiguous()
    print(f"[index] sparse TF-IDF chunk index ({sp_chunks._nnz():,} nnz) in {time.time() - t_s:.1f}s", flush=True)

    def retrieve_hybrid(
        q_dense: torch.Tensor,
        q_tokens: torch.Tensor,
        mask_self_blocks: bool,
    ) -> torch.Tensor:
        nb = q_dense.shape[0]
        out = torch.empty((nb, args.top_chunks), dtype=torch.int32)
        for s in range(0, nb, args.query_batch):
            e = min(nb, s + args.query_batch)
            sim_d = torch.matmul(q_dense[s:e], c_dense_t).float()
            sp_q = build_sparse_tfidf(q_tokens[s:e], V, idf_cpu, device)
            sim_b = torch.sparse.mm(sp_chunks, sp_q.to_dense().t()).t().float()

            zd = (sim_d - sim_d.mean(dim=-1, keepdim=True)) / sim_d.std(dim=-1, keepdim=True).clamp(min=1e-5)
            zb = (sim_b - sim_b.mean(dim=-1, keepdim=True)) / sim_b.std(dim=-1, keepdim=True).clamp(min=1e-5)
            score = W_DENSE * zd + W_SPARSE * zb

            if mask_self_blocks:
                for bi in range(s, e):
                    center_c = int((bi * block_tokens + block_tokens // 2) // chunk_len)
                    lo = max(0, center_c - args.exclude_chunk_radius)
                    hi = min(n_chunks, center_c + args.exclude_chunk_radius + 1)
                    score[bi - s, lo:hi] = -1e9

            out[s:e] = torch.topk(score, k=args.top_chunks, dim=-1).indices.to(torch.int32).cpu()
            if (s // args.query_batch) % 200 == 0 and nb > 1000:
                print(f"    [retrieve] {e:,}/{nb:,} blocks", flush=True)
        return out

    tr_prev_dense = torch.empty_like(tr_block_dense)
    tr_prev_dense[1:] = tr_block_dense[:-1]
    tr_prev_dense[0] = tr_block_dense[-1]
    tr_v_blk = vals_cpu[: n_tr_blocks * block_tokens].view(n_tr_blocks, block_tokens)
    tr_prev_v = torch.empty_like(tr_v_blk)
    tr_prev_v[1:] = tr_v_blk[:-1]
    tr_prev_v[0] = tr_v_blk[-1]

    t_rt = time.time()
    train_top = retrieve_hybrid(tr_prev_dense, tr_prev_v, mask_self_blocks=True)
    print(f"[index] retrieved {n_tr_blocks:,} train blocks x {args.top_chunks} chunks in {time.time() - t_rt:.1f}s", flush=True)

    def process_eval_split(split_path: Path):
        sp = torch.load(split_path, map_location="cpu", weights_only=True)
        ks, vs = sp["keys"], sp["vals"].long()
        blp = sp["base_target_logp"].float()
        nb = ks.shape[0] // block_tokens
        k_blk = ks[: nb * block_tokens].view(nb, block_tokens, D)
        v_blk = vs[: nb * block_tokens].view(nb, block_tokens)
        pk = torch.empty_like(k_blk)
        pv = torch.empty_like(v_blk)
        pk[1:] = k_blk[:-1]
        pv[1:] = v_blk[:-1]
        pk[0] = torch.from_numpy(np.array(keys_mm[:block_tokens], copy=True))
        pv[0] = vals_cpu[:block_tokens]

        q_dense = torch.empty((nb, D), device=device, dtype=torch.float16)
        for s in range(0, nb, args.query_batch):
            e = min(nb, s + args.query_batch)
            kd = pk[s:e].to(device=device, dtype=torch.float32)
            wd = idf_gpu[pv[s:e].to(device)].unsqueeze(-1)
            q_dense[s:e] = F.normalize((kd * wd).sum(dim=1), p=2, dim=-1).to(torch.float16)
        top_idx = retrieve_hybrid(q_dense, pv, mask_self_blocks=False)
        return top_idx, ks[: nb * block_tokens], vs[: nb * block_tokens], blp[: nb * block_tokens], nb

    valid_top, k_val, v_val, blp_val, nb_val = process_eval_split(ds_dir / "valid_split.pt")
    test_top, k_tst, v_tst, blp_tst, nb_tst = process_eval_split(ds_dir / "test_split.pt")

    def eval_knn(
        top_idx: torch.Tensor,
        k_sp: torch.Tensor,
        v_sp: torch.Tensor,
        blp_sp: torch.Tensor,
        nb: int,
        temps: Tuple[float, ...],
    ):
        uniq_c = torch.unique(top_idx).numpy()
        c_map = {int(c): i for i, c in enumerate(uniq_c)}
        k_buf = np.empty((len(uniq_c), chunk_len, D), dtype=np.float16)
        v_buf = np.empty((len(uniq_c), chunk_len), dtype=np.int32)
        for i, c in enumerate(uniq_c):
            st = int(c) * chunk_len
            k_buf[i] = keys_mm[st : st + chunk_len]
            v_buf[i] = vals_mm[st : st + chunk_len]
        k_buf_t = torch.from_numpy(k_buf)
        v_buf_t = torch.from_numpy(v_buf)

        k_blk = k_sp.view(nb, block_tokens, D)
        v_blk = v_sp.view(nb, block_tokens)
        best_res, best_temp, grid = None, temps[0], {}
        for temp in temps:
            knn_lp = torch.empty((nb, block_tokens), dtype=torch.float32)
            for b in range(nb):
                q = k_blk[b].to(device=device, dtype=torch.float16)
                y = v_blk[b].to(device=device, dtype=torch.long)
                lids = [c_map[int(c)] for c in top_idx[b].tolist()]
                ch = k_buf_t[lids].reshape(-1, D).to(device=device, dtype=torch.float16)
                cw = v_buf_t[lids].reshape(-1).to(device=device, dtype=torch.long)
                d2 = (
                    (q.float() ** 2).sum(-1, keepdim=True)
                    + (ch.float() ** 2).sum(-1).unsqueeze(0)
                    - 2.0 * torch.matmul(q, ch.t()).float()
                ).clamp(min=0.0)
                probs = F.softmax(-d2 / temp, dim=-1)
                knn_lp[b] = torch.log(
                    (probs * (cw.unsqueeze(0) == y.unsqueeze(1)).float()).sum(-1).clamp(min=1e-12)
                ).cpu()
            res = evaluate_joint_ppl(blp_sp, knn_lp.view(-1), lambdas=FULL_LAMBDAS)
            grid[str(temp)] = res["best_joint_ppl"]
            if best_res is None or res["best_joint_ppl"] < best_res["best_joint_ppl"]:
                best_res, best_temp = res, temp
        return best_temp, best_res, grid

    best_temp, val_knn_res, val_grid = eval_knn(valid_top, k_val, v_val, blp_val, nb_val, CANDIDATE_TEMPS)
    _, tst_knn_res, _ = eval_knn(test_top, k_tst, v_tst, blp_tst, nb_tst, (best_temp,))
    print(
        f"[index] knn_temp={best_temp} (valid grid={val_grid})\n"
        f"  corpus-16k kNN joint PPL: valid={val_knn_res['best_joint_ppl']:.3f} "
        f"(base {val_knn_res['base_ppl']:.3f}), test={tst_knn_res['best_joint_ppl']:.3f} "
        f"(base {tst_knn_res['base_ppl']:.3f}, lambda={tst_knn_res['best_lambda']})",
        flush=True,
    )

    out_path = ds_dir / "hybrid_256_index.pt"
    torch.save(
        {
            "chunk_len": chunk_len,
            "top_chunks": args.top_chunks,
            "n_chunks": n_chunks,
            "n_tr_blocks": n_tr_blocks,
            "block_tokens": block_tokens,
            "best_knn_temp": float(best_temp),
            "valid_knn_16k": val_knn_res,
            "test_knn_16k": tst_knn_res,
            "train_top": train_top,
            "valid_top": valid_top,
            "test_top": test_top,
        },
        out_path,
    )

    meta.update(
        {
            "chunk_len": chunk_len,
            "n_chunks": n_chunks,
            "best_knn_temp": float(best_temp),
            "test_knn_16k_ppl": float(tst_knn_res["best_joint_ppl"]),
        }
    )
    (ds_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[index] wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
