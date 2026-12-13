"""
Support-set construction for Memory-PFN (paper Section 3.1).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch

RECENCY_SCALE = 32768.0
MIN_EPISODIC_TOKENS = 256
MIN_HYBRID_EPISODIC_TOKENS = 128


def gather_chunks_mmap(
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    chunk_ids: np.ndarray,
    chunk_len: int,
    n_rows: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read the first `n_rows` rows of the retrieved chunks out of the memory-mapped datastore."""
    n_use = (n_rows + chunk_len - 1) // chunk_len
    cids = chunk_ids[:n_use]
    D = keys_mm.shape[1]
    k_out = np.empty((n_use, chunk_len, D), dtype=np.float16)
    v_out = np.empty((n_use, chunk_len), dtype=np.int32)
    for i, cid in enumerate(cids):
        st = int(cid) * chunk_len
        k_out[i] = keys_mm[st : st + chunk_len]
        v_out[i] = vals_mm[st : st + chunk_len]
    return (
        torch.from_numpy(k_out.reshape(-1, D)[:n_rows]),
        torch.from_numpy(v_out.reshape(-1)[:n_rows]),
    )


def corpus_meta(n_rows: int) -> torch.Tensor:
    """Metadata for retrieved corpus rows: not episodic, tagged by normalized retrieval rank."""
    cm = torch.zeros((n_rows, 2), dtype=torch.float32)
    cm[:, 1] = torch.linspace(1.0, 0.0, n_rows)
    return cm


def episodic_meta(n_rows: int) -> torch.Tensor:
    """Metadata for local-history rows: episodic, tagged by log-scaled recency."""
    cm = torch.zeros((n_rows, 2), dtype=torch.float32)
    cm[:, 0] = 1.0
    dist = torch.arange(n_rows, 0, -1, dtype=torch.float32)
    cm[:, 1] = 1.0 - (torch.log1p(dist) / math.log1p(RECENCY_SCALE)).clamp(0.0, 1.0)
    return cm


def build_block_support(
    b: int,
    mode: str,
    target_m: int,
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    top_chunks: np.ndarray,
    chunk_len: int,
    block_tokens: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Build the support set for block `b` under one of the four regimes."""
    if mode == "zero":
        return None, None, None

    if mode == "corpus":
        ck, cw = gather_chunks_mmap(keys_mm, vals_mm, top_chunks[b], chunk_len, target_m)
        return ck, cw, corpus_meta(ck.shape[0])

    ep_end = b * block_tokens
    if mode == "episodic" and ep_end >= MIN_EPISODIC_TOKENS:
        ep_len = min(target_m, ep_end)
        ep_start = ep_end - ep_len
        ck = torch.from_numpy(np.array(keys_mm[ep_start:ep_end], copy=True))
        cw = torch.from_numpy(np.array(vals_mm[ep_start:ep_end], copy=True))
        return ck, cw, episodic_meta(ep_len)

    ep_budget = min(target_m // 2, ep_end)
    corp_budget = target_m - ep_budget
    ck_c, cw_c = gather_chunks_mmap(keys_mm, vals_mm, top_chunks[b], chunk_len, corp_budget)
    cm_c = corpus_meta(ck_c.shape[0])
    if ep_budget < MIN_HYBRID_EPISODIC_TOKENS:
        return ck_c, cw_c, cm_c

    ep_start = ep_end - ep_budget
    ck_e = torch.from_numpy(np.array(keys_mm[ep_start:ep_end], copy=True))
    cw_e = torch.from_numpy(np.array(vals_mm[ep_start:ep_end], copy=True))
    cm_e = episodic_meta(ep_budget)
    return (
        torch.cat([ck_e, ck_c], dim=0),
        torch.cat([cw_e, cw_c], dim=0),
        torch.cat([cm_e, cm_c], dim=0),
    )
