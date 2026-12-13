"""
Support-regime evaluation for Memory-PFN (paper Section 5.1).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .gate import build_gate_features
from .model import MemoryPFN
from .support import corpus_meta, episodic_meta

REGIMES = (
    ("zero_M0", "zero", 0),
    ("corpus_4096", "corpus", 4096),
    ("corpus_10240", "corpus", 10240),
    ("corpus_16384", "corpus", 16384),
    ("episodic_4096", "episodic", 4096),
    ("episodic_10240", "episodic", 10240),
    ("episodic_16384", "episodic", 16384),
    ("episodic_32768", "episodic", 32768),
    ("hybrid_16384", "hybrid", 16384),
)

GATE_FIT_REGIMES = ("zero_M0", "corpus_16384", "episodic_16384", "hybrid_16384")


def _memmap_chunk_cache(
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    top_chunks: np.ndarray,
    n_blocks: int,
    n_chunks: int,
    chunk_len: int,
    d_model: int,
) -> Tuple[Dict[int, int], torch.Tensor, torch.Tensor]:
    uniq = np.unique(top_chunks[:n_blocks, :n_chunks])
    c_map = {int(c): i for i, c in enumerate(uniq)}
    k_buf = np.empty((len(uniq), chunk_len, d_model), dtype=np.float16)
    v_buf = np.empty((len(uniq), chunk_len), dtype=np.int32)
    for i, c in enumerate(uniq):
        st = int(c) * chunk_len
        k_buf[i] = keys_mm[st : st + chunk_len]
        v_buf[i] = vals_mm[st : st + chunk_len]
    return c_map, torch.from_numpy(k_buf), torch.from_numpy(v_buf)


@torch.no_grad()
def evaluate_regime(
    model: MemoryPFN,
    split: Dict[str, torch.Tensor],
    keys_mm: np.memmap,
    vals_mm: np.memmap,
    top_chunks: np.ndarray,
    chunk_len: int,
    block_tokens: int,
    mode: str,
    m_size: int,
    device: torch.device,
    max_blocks: int = 0,
    cache: Optional[Tuple[Dict[int, int], torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate one split under one support regime."""
    model.eval()
    ks = split["keys"]
    vs = split["vals"].long()
    b_ent = split["base_entropy"].float()
    b_pmax = split["base_pmax"].float()
    D = ks.shape[1]
    nb = ks.shape[0] // block_tokens
    if max_blocks > 0:
        nb = min(nb, max_blocks)
    n_tok = nb * block_tokens
    k_blk = ks[:n_tok].view(nb, block_tokens, D)
    v_blk = vs[:n_tok].view(nb, block_tokens)

    if cache is None and mode in ("corpus", "hybrid") and m_size > 0:
        n_c_need = (m_size + chunk_len - 1) // chunk_len
        cache = _memmap_chunk_cache(keys_mm, vals_mm, top_chunks, nb, n_c_need, chunk_len, D)

    mem_lp = torch.empty((nb, block_tokens), dtype=torch.float32)
    pfn_ent = torch.empty((nb, block_tokens), dtype=torch.float32)
    pfn_pmax = torch.empty((nb, block_tokens), dtype=torch.float32)
    ptr_g = torch.empty((nb, block_tokens), dtype=torch.float32)
    s_match_all = torch.zeros((nb, block_tokens), dtype=torch.float32)
    has_ctx = mode != "zero" and m_size > 0

    for bi in range(nb):
        q_h = k_blk[bi].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
        y_t = v_blk[bi].to(device=device, dtype=torch.long)

        if not has_ctx:
            ch = cw = cm = None
        elif mode == "corpus":
            c_map, k_buf, v_buf = cache
            n_c = (m_size + chunk_len - 1) // chunk_len
            cids = [c_map[int(c)] for c in top_chunks[bi, :n_c]]
            ch = k_buf[cids].reshape(-1, D)[:m_size].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            cw = v_buf[cids].reshape(-1)[:m_size].to(device=device, dtype=torch.long).unsqueeze(0)
            cm = corpus_meta(ch.shape[1]).to(device).unsqueeze(0)
        elif mode == "episodic":
            ep_end = bi * block_tokens
            ep_len = min(m_size, ep_end)
            if ep_len == 0:
                ch = cw = cm = None
                has_ctx = False
            else:
                ch = ks[ep_end - ep_len : ep_end].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                cw = vs[ep_end - ep_len : ep_end].to(device=device, dtype=torch.long).unsqueeze(0)
                cm = episodic_meta(ep_len).to(device).unsqueeze(0)
        elif mode == "hybrid":
            c_map, k_buf, v_buf = cache
            ep_end = bi * block_tokens
            ep_len = min(m_size // 2, ep_end)
            rem = m_size - ep_len
            n_c = (rem + chunk_len - 1) // chunk_len
            cids = [c_map[int(c)] for c in top_chunks[bi, :n_c]]
            ch_c = k_buf[cids].reshape(-1, D)[:rem].to(device=device, dtype=torch.bfloat16)
            cw_c = v_buf[cids].reshape(-1)[:rem].to(device=device, dtype=torch.long)
            cm_c = corpus_meta(ch_c.shape[0]).to(device)
            if ep_len > 0:
                ch_e = ks[ep_end - ep_len : ep_end].to(device=device, dtype=torch.bfloat16)
                cw_e = vs[ep_end - ep_len : ep_end].to(device=device, dtype=torch.long)
                cm_e = episodic_meta(ep_len).to(device)
                ch = torch.cat([ch_e, ch_c], dim=0).unsqueeze(0)
                cw = torch.cat([cw_e, cw_c], dim=0).unsqueeze(0)
                cm = torch.cat([cm_e, cm_c], dim=0).unsqueeze(0)
            else:
                ch, cw, cm = ch_c.unsqueeze(0), cw_c.unsqueeze(0), cm_c.unsqueeze(0)
        else:
            raise ValueError(f"unknown regime mode: {mode}")

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, aux = model(q_h, ch, cw, cm, return_aux=True)
        lp_f = lp.squeeze(0).float()
        p_f = torch.exp(lp_f)
        mem_lp[bi] = lp_f.gather(1, y_t.unsqueeze(1)).squeeze(1).cpu()
        pfn_ent[bi] = (-(p_f * lp_f).sum(dim=-1)).cpu()
        pfn_pmax[bi] = p_f.max(dim=-1).values.cpu()
        ptr_g[bi] = aux["ptr_gate"].squeeze(0).float().cpu()
        if has_ctx and "s_match" in aux:
            s_match_all[bi] = aux["s_match"].squeeze(0).float().cpu()

    feats = build_gate_features(
        b_ent[:n_tok], b_pmax[:n_tok], pfn_ent, pfn_pmax, ptr_g,
        has_ctx=has_ctx,
        s_match=s_match_all,
    )
    return mem_lp.reshape(-1), feats
