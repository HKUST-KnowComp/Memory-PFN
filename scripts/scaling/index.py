"""
Sub-datastore retrieval index for the scaling-law experiments (paper Section 5.5, Figure 6).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SPARSE_WEIGHT = 0.55
DENSE_WEIGHT = 0.45
TOP_CHUNKS = 64
N_STOPWORD_IDS = 100
EXCLUDE_CHUNK_RADIUS = 4
CENTROID_WEIGHT_FLOOR = 0.05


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
    sp = torch.sparse_coo_tensor(
        torch.stack([rows, cols], dim=0), vals, size=(n_docs, vocab_size)
    ).coalesce()
    idx = sp.indices()
    tf = torch.log1p(sp.values()) * idf[idx[1]]
    row_norm2 = torch.zeros((n_docs,), dtype=torch.float32)
    row_norm2.scatter_add_(0, idx[0], tf * tf)
    tf = tf / row_norm2.sqrt().clamp(min=1e-6)[idx[0]]
    return torch.sparse_coo_tensor(idx, tf, size=(n_docs, vocab_size)).coalesce().to(device)


def _znorm_rows(sim: torch.Tensor) -> torch.Tensor:
    return (sim - sim.mean(dim=-1, keepdim=True)) / sim.std(dim=-1, keepdim=True).clamp(min=1e-4)


def _pad_to_top_chunks(idx_k: np.ndarray, top_k: int) -> np.ndarray:
    if top_k >= TOP_CHUNKS:
        return idx_k
    return np.pad(idx_k, ((0, 0), (0, TOP_CHUNKS - top_k)), mode="wrap")


@torch.no_grad()
def build_substore_index(
    store_dir: Path,
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    meta: Dict,
    max_chunks: int,
    device: torch.device,
    need_train_top: bool = True,
) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
    D, V = int(meta["d_model"]), int(meta["vocab_size"])
    chunk_len = int(meta["chunk_len"])
    block_len = int(meta["block_tokens"])
    n_chunks_full = int(meta["n_chunks"])

    if max_chunks >= n_chunks_full:
        tr = np.load(store_dir / "train_top64.npy") if need_train_top else None
        va = np.load(store_dir / "val_top64.npy")
        te = np.load(store_dir / "test_top64.npy")
        return tr, va, te

    t0 = time.time()
    n_tok = max_chunks * chunk_len
    vals_cpu = torch.from_numpy(np.array(vals_mm[:n_tok], copy=True)).long()

    freq = torch.bincount(vals_cpu.clamp(0, V - 1), minlength=V).float()
    idf = torch.log((vals_cpu.numel() + 1.0) / (freq + 10.0)).clamp(min=0.0)
    idf[torch.topk(freq, k=N_STOPWORD_IDS).indices] = 0.0
    idf_gpu = idf.to(device)

    centroids = torch.empty((max_chunks, D), device=device, dtype=torch.float16)
    for s in range(0, max_chunks, 8192):
        e = min(max_chunks, s + 8192)
        kh = (
            torch.from_numpy(np.array(keys_mm[s * chunk_len : e * chunk_len], copy=True))
            .to(device, dtype=torch.float32)
            .view(e - s, chunk_len, D)
        )
        kw = vals_cpu[s * chunk_len : e * chunk_len].to(device).view(e - s, chunk_len)
        w = idf_gpu[kw.clamp(0, V - 1)].unsqueeze(-1) + CENTROID_WEIGHT_FLOOR
        centroids[s:e] = F.normalize(
            (kh * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-4), p=2, dim=-1
        ).to(torch.float16)

    sp_chunks = build_sparse_tfidf(vals_cpu.view(max_chunks, chunk_len), V, idf, device)
    top_k = min(TOP_CHUNKS, max(1, max_chunks - 10))

    train_top = None
    if need_train_top:
        n_tr_blk = max_chunks // 2
        train_top = np.empty((n_tr_blk, TOP_CHUNKS), dtype=np.int32)
        for s in range(0, n_tr_blk, 512):
            e = min(n_tr_blk, s + 512)
            q_tok = vals_cpu[s * block_len : e * block_len].view(e - s, block_len)
            sp_q = build_sparse_tfidf(q_tok, V, idf, device)
            sim_b = torch.sparse.mm(sp_chunks, sp_q.to_dense().t()).t().float()
            q_c = F.normalize(
                centroids[s * 2 : e * 2].float().view(e - s, 2, D).mean(dim=1), p=2, dim=-1
            ).to(torch.float16)
            sim_d = torch.matmul(q_c, centroids.t()).float()
            sim = SPARSE_WEIGHT * _znorm_rows(sim_b) + DENSE_WEIGHT * _znorm_rows(sim_d)
            for bi in range(e - s):
                lo = max(0, (s + bi) * 2 - EXCLUDE_CHUNK_RADIUS)
                hi = min(max_chunks, (s + bi + 1) * 2 + EXCLUDE_CHUNK_RADIUS)
                sim[bi, lo:hi] = -1e9
            idx_k = torch.topk(sim, k=top_k, dim=-1).indices.to(torch.int32).cpu().numpy()
            train_top[s:e] = _pad_to_top_chunks(idx_k, top_k)

    def _query_split(split_name: str) -> np.ndarray:
        sd = torch.load(store_dir / f"{split_name}_split.pt", map_location="cpu", weights_only=False)
        H, Y = sd["h"], sd["y"].long()
        N = H.shape[0]
        prev_y = torch.cat([Y[:1], Y[:-1]], dim=0)
        prev_h = torch.cat([H[:1], H[:-1]], dim=0)
        out_t = np.empty((N, TOP_CHUNKS), dtype=np.int32)
        for s in range(0, N, 256):
            e = min(N, s + 256)
            sp_q = build_sparse_tfidf(prev_y[s:e], V, idf, device)
            sim_b = torch.sparse.mm(sp_chunks, sp_q.to_dense().t()).t().float()
            kh = prev_h[s:e].to(device, dtype=torch.float32)
            w = idf_gpu[prev_y[s:e].to(device).clamp(0, V - 1)].unsqueeze(-1) + CENTROID_WEIGHT_FLOOR
            q_c = F.normalize(
                (kh * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-4), p=2, dim=-1
            ).to(torch.float16)
            sim_d = torch.matmul(q_c, centroids.t()).float()
            sim = SPARSE_WEIGHT * _znorm_rows(sim_b) + DENSE_WEIGHT * _znorm_rows(sim_d)
            idx_k = torch.topk(sim, k=top_k, dim=-1).indices.to(torch.int32).cpu().numpy()
            out_t[s:e] = _pad_to_top_chunks(idx_k, top_k)
        return out_t

    va = _query_split("val")
    te = _query_split("test")
    print(
        f"  [substore index] max_chunks={max_chunks:,} ({n_tok/1e6:.2f}M tokens) "
        f"built in {time.time() - t0:.1f}s",
        flush=True,
    )
    return train_top, va, te
