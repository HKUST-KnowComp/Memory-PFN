"""
Block stores for the multi-backbone Memory-PFN-Universe experiments (paper Sections 5.4, 5.5).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..layers import rms_normalize_last
from ..universe import build_isometric_pad

READER_INPUT_DIM = 4096

BACKBONE_REGISTRY: Dict[str, Dict[str, object]] = {
    "mistral": {"hf_id": "mistralai/Mistral-7B-v0.3", "dim": 4096, "vocab": 32768},
    "llama2": {"hf_id": "meta-llama/Llama-2-7b-hf", "dim": 4096, "vocab": 32000},
    "yi15": {"hf_id": "01-ai/Yi-1.5-6B", "dim": 4096, "vocab": 64000},
    "llama3": {"hf_id": "meta-llama/Meta-Llama-3-8B", "dim": 4096, "vocab": 128256},
    "qwen25": {"hf_id": "Qwen/Qwen2.5-7B", "dim": 3584, "vocab": 152064},
}

TRAIN_BACKBONES: Tuple[str, ...] = ("mistral", "llama2", "yi15")
TRANSFER_BACKBONES: Tuple[str, ...] = ("mistral", "llama2", "yi15", "llama3", "qwen25")


def episodic_block_meta(n_rows: int) -> np.ndarray:
    """Metadata for the local prefix of the current block: episodic flag plus linear position."""
    cm = np.zeros((n_rows, 2), dtype=np.float32)
    cm[:, 0] = 1.0
    cm[:, 1] = np.linspace(0.0, 1.0, n_rows, dtype=np.float32)
    return cm


def neighbor_block_meta(n_rows: int, rank: int, n_ranks: int) -> np.ndarray:
    """Metadata for one retrieved neighbor block: not episodic, one constant tag per rank."""
    cm = np.zeros((n_rows, 2), dtype=np.float32)
    cm[:, 1] = 1.0 - rank / max(1, n_ranks)
    return cm


@dataclass
class HostSpace:
    """Everything a reader needs about the host backbone to run on it."""

    emb_normed: torch.Tensor
    lm_head_normed: torch.Tensor
    pad: Optional[torch.Tensor]
    src_dim: int
    dst_dim: int
    seed: int

    def lift(self, h: torch.Tensor) -> torch.Tensor:
        """Map host hidden states `[..., src_dim]` into the reader space `[..., dst_dim]`."""
        if self.pad is None:
            return h
        return torch.matmul(h.float(), self.pad.float().t()).to(h.dtype)


def _load_host_weights(
    store_dir: Path,
    src_dim: int,
    device: torch.device,
    dst_dim: int = READER_INPUT_DIM,
    seed: int = 42,
) -> HostSpace:
    w = torch.load(store_dir / "weights.pt", map_location="cpu", weights_only=True)
    emb = w["emb_normed"].to(device=device, dtype=torch.bfloat16)
    lm_head = w["lm_normed"].to(device=device, dtype=torch.bfloat16)
    pad = build_isometric_pad(src_dim, dst_dim, seed=seed, device=device) if src_dim != dst_dim else None
    space = HostSpace(
        emb_normed=emb,
        lm_head_normed=lm_head,
        pad=pad,
        src_dim=src_dim,
        dst_dim=dst_dim,
        seed=seed,
    )
    space.emb_normed = space.lift(emb)
    space.lm_head_normed = space.lift(lm_head)
    return space


class TrainBlockStore:
    """One backbone's training blocks, held in RAM, with mixed-regime support sampling."""

    def __init__(
        self,
        store_dir: Path,
        device: torch.device,
        max_ram_blocks: int = 4096,
        n_neighbors: int = 16,
        neighbor_exclusion: int = 2,
    ):
        meta = json.loads((store_dir / "DONE.json").read_text(encoding="utf-8"))
        self.backbone: str = meta["model_key"]
        self.hf_id: str = meta.get("hf_id", "")
        self.block_size = int(meta["block_size"])
        self.dim = int(meta["dim"])
        self.vocab = int(meta["vocab"])
        total_blocks = int(meta["n_blocks"])
        self.n_blocks = min(total_blocks, max_ram_blocks)

        h_mm = np.memmap(
            store_dir / "h.fp16", dtype=np.float16, mode="r", shape=(total_blocks, self.block_size, self.dim)
        )
        id_mm = np.memmap(
            store_dir / "ids.int32", dtype=np.int32, mode="r", shape=(total_blocks, self.block_size)
        )
        lp_mm = np.memmap(
            store_dir / "base_lp.fp16", dtype=np.float16, mode="r", shape=(total_blocks, self.block_size)
        )
        self.h = np.array(h_mm[: self.n_blocks], copy=True)
        self.ids = np.array(id_mm[: self.n_blocks], copy=True)
        self.lp = np.array(lp_mm[: self.n_blocks], copy=True)
        del h_mm, id_mm, lp_mm

        self.nbrs = self._build_neighbor_index(device, n_neighbors, neighbor_exclusion)
        self.host = _load_host_weights(store_dir, self.dim, device)
        self.emb_normed = self.host.emb_normed
        self.lm_head_normed = self.host.lm_head_normed

    @torch.no_grad()
    def _build_neighbor_index(self, device: torch.device, n_neighbors: int, exclusion: int) -> np.ndarray:
        means = np.zeros((self.n_blocks, self.dim), dtype=np.float16)
        for s in range(0, self.n_blocks, 256):
            e = min(self.n_blocks, s + 256)
            h_t = torch.from_numpy(self.h[s:e]).to(device=device, dtype=torch.float32)
            h_u = F.normalize(rms_normalize_last(h_t).mean(dim=1), p=2, dim=-1)
            means[s:e] = h_u.to(torch.float16).cpu().numpy()
        m_gpu = torch.from_numpy(means).to(device=device, dtype=torch.float16)
        sims = torch.matmul(m_gpu, m_gpu.t()).float()
        rows = torch.arange(self.n_blocks, device=device)
        for off in range(-exclusion, exclusion + 1):
            cols = (rows + off).clamp(0, self.n_blocks - 1)
            sims[rows, cols] = -1e9
        nbrs = torch.topk(sims, k=n_neighbors, dim=-1).indices.cpu().numpy().astype(np.int32)
        del m_gpu, sims
        return nbrs

    def sample_batch(
        self,
        batch_size: int,
        max_ctx_blocks: int,
        rng: random.Random,
        device: torch.device,
    ):
        """Sample one mixed-regime batch of query blocks together with their support sets."""
        p_regime = rng.random()
        if p_regime < 0.10:
            n_ret, use_prefix = 0, False
        elif p_regime < 0.40:
            n_ret, use_prefix = min(max_ctx_blocks, 2), True
        elif p_regime < 0.80:
            n_ret, use_prefix = min(max_ctx_blocks, 4), True
        else:
            n_ret, use_prefix = min(max_ctx_blocks, 8), True

        half = self.block_size // 2
        q_hs, q_ws, q_lps = [], [], []
        c_hs, c_ws, c_ms = [], [], []

        for _ in range(batch_size):
            bi = rng.randint(2, self.n_blocks - 2)
            q_hs.append(np.array(self.h[bi, half : self.block_size - 1], dtype=np.float16))
            q_ws.append(np.array(self.ids[bi, half + 1 : self.block_size], dtype=np.int64))
            q_lps.append(np.array(self.lp[bi, half : self.block_size - 1], dtype=np.float32))

            if not use_prefix and n_ret == 0:
                continue

            h_parts, w_parts, m_parts = [], [], []
            if use_prefix:
                h_parts.append(np.array(self.h[bi, 0 : half - 1], dtype=np.float16))
                w_parts.append(np.array(self.ids[bi, 1:half], dtype=np.int64))
                m_parts.append(episodic_block_meta(half - 1))
            for rank, nb in enumerate(self.nbrs[bi, :n_ret]):
                h_parts.append(np.array(self.h[nb, 0 : self.block_size - 1], dtype=np.float16))
                w_parts.append(np.array(self.ids[nb, 1 : self.block_size], dtype=np.int64))
                m_parts.append(neighbor_block_meta(self.block_size - 1, rank, n_ret))

            c_hs.append(np.concatenate(h_parts, axis=0))
            c_ws.append(np.concatenate(w_parts, axis=0))
            c_ms.append(np.concatenate(m_parts, axis=0))

        q_h = torch.from_numpy(np.stack(q_hs)).to(device=device, dtype=torch.bfloat16)
        q_w = torch.from_numpy(np.stack(q_ws)).to(device=device, dtype=torch.long)
        q_lp = torch.from_numpy(np.stack(q_lps)).to(device=device, dtype=torch.float32)
        if not c_hs:
            return q_h, q_w, q_lp, None, None, None

        c_h = torch.from_numpy(np.stack(c_hs)).to(device=device, dtype=torch.bfloat16)
        c_w = torch.from_numpy(np.stack(c_ws)).to(device=device, dtype=torch.long)
        c_m = torch.from_numpy(np.stack(c_ms)).to(device=device, dtype=torch.float32)
        return q_h, q_w, q_lp, c_h, c_w, c_m


class TransferEvalStore:
    """One backbone's WikiText-103 evaluation split (paper Table 4)."""

    def __init__(
        self,
        store_dir: Path,
        device: torch.device,
        dst_dim: int = READER_INPUT_DIM,
        max_blocks: int = 0,
    ):
        meta = json.loads((store_dir / "DONE.json").read_text(encoding="utf-8"))
        self.backbone: str = meta["model_key"]
        self.hf_id: str = meta["hf_id"]
        self.src_dim = int(meta["dim"])
        self.vocab = int(meta["vocab"])
        self.dst_dim = dst_dim
        self.device = device
        self.store_dir = store_dir

        self.store_h = np.load(store_dir / "wt_store_H.npy", mmap_mode="r")
        self.store_ids = np.load(store_dir / "wt_store_ids.npy", mmap_mode="r")
        self.test_h = np.load(store_dir / "wt_test_H.npy", mmap_mode="r")
        self.test_ids = np.load(store_dir / "wt_test_ids.npy", mmap_mode="r")
        self.test_lp = np.load(store_dir / "wt_test_lp.npy", mmap_mode="r")
        self.test_nbrs = np.load(store_dir / "wt_test_nbrs.npy", mmap_mode="r")

        self.block_size = int(self.test_ids.shape[1])
        self.n_test = int(self.test_h.shape[0])
        if max_blocks > 0:
            self.n_test = min(self.n_test, max_blocks)

    @property
    def seen_in_training(self) -> bool:
        """Whether this backbone is one of the three the 3-LLM reader was trained on."""
        return self.backbone in TRAIN_BACKBONES

    def host_space(self, seed: int = 42) -> HostSpace:
        """Host embeddings lifted into the reader space."""
        return _load_host_weights(self.store_dir, self.src_dim, self.device, self.dst_dim, seed)

    def query(self, i: int, space: HostSpace):
        """Query block `i` as `(q_h [1, T, dst_dim], q_w [1, T], q_base_logp [1, T])`."""
        q_h = torch.from_numpy(np.array(self.test_h[i, :-1], copy=True))
        q_h = space.lift(q_h.to(device=self.device, dtype=torch.bfloat16))
        q_w = torch.from_numpy(np.array(self.test_ids[i, 1:], copy=True).astype(np.int64))
        q_lp = torch.from_numpy(np.array(self.test_lp[i, :-1], copy=True).astype(np.float32))
        return (
            q_h.unsqueeze(0),
            q_w.unsqueeze(0).to(self.device),
            q_lp.unsqueeze(0).to(self.device),
        )

    def support(self, i: int, space: HostSpace, n_neighbors: int = 8):
        """Support set for query block `i`: the previous test block plus `n_neighbors` retrieved"""
        rows = self.block_size - 1
        h_parts, w_parts, m_parts = [], [], []
        if i > 0:
            h_parts.append(np.array(self.test_h[i - 1, :-1], copy=True))
            w_parts.append(np.array(self.test_ids[i - 1, 1:], copy=True))
            m_parts.append(episodic_block_meta(rows))
        for rank, nb in enumerate(self.test_nbrs[i, :n_neighbors]):
            h_parts.append(np.array(self.store_h[int(nb), :-1], copy=True))
            w_parts.append(np.array(self.store_ids[int(nb), 1:], copy=True))
            m_parts.append(neighbor_block_meta(rows, rank, n_neighbors))

        c_h = torch.from_numpy(np.concatenate(h_parts, axis=0))
        c_h = space.lift(c_h.to(device=self.device, dtype=torch.bfloat16)).unsqueeze(0)
        c_w = torch.from_numpy(np.concatenate(w_parts, axis=0).astype(np.int64)).unsqueeze(0).to(self.device)
        c_m = torch.from_numpy(np.concatenate(m_parts, axis=0)).unsqueeze(0).to(self.device)
        return c_h, c_w, c_m
