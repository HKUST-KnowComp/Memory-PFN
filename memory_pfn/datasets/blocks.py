"""
Block dataset over a WikiText-103 datastore for Memory-PFN on GPT2-large
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ..support import build_block_support

P_EMPTY = 0.05
P_CORPUS = 0.50
P_HYBRID = 0.25
P_LOCAL = 0.20


class BlockDataset(Dataset):
    """Memory-mapped block dataset returning `(q_h, y_t, base_lp, ctx_h, ctx_w, ctx_meta, has_ctx, is_episodic)`."""

    def __init__(
        self,
        nvme_dir: Path,
        n_contig: int,
        d_model: int,
        block_tokens: int,
        chunk_len: int,
        train_top: np.ndarray,
        block_order: np.ndarray,
        max_context: int = 16384,
        seed: int = 42,
    ):
        self.nvme_dir = Path(nvme_dir)
        self.n_contig = n_contig
        self.d_model = d_model
        self.block_tokens = block_tokens
        self.chunk_len = chunk_len
        self.train_top = train_top
        self.block_order = block_order
        self.max_context = max_context
        self.seed = seed
        self._keys_mm = None
        self._vals_mm = None
        self._surp_mm = None
        self.has_surp = (self.nvme_dir / "contig_surp.f16.mmap").exists()

    def _ensure_mmap(self):
        if self._keys_mm is None:
            self._keys_mm = np.memmap(
                self.nvme_dir / "contig_keys.f16.mmap",
                mode="r",
                dtype=np.float16,
                shape=(self.n_contig, self.d_model),
            )
            self._vals_mm = np.memmap(
                self.nvme_dir / "contig_vals.i32.mmap",
                mode="r",
                dtype=np.int32,
                shape=(self.n_contig,),
            )
            if self.has_surp:
                self._surp_mm = np.memmap(
                    self.nvme_dir / "contig_surp.f16.mmap",
                    mode="r",
                    dtype=np.float16,
                    shape=(self.n_contig,),
                )

    def __len__(self) -> int:
        return len(self.block_order)

    def __getitem__(self, idx: int):
        self._ensure_mmap()
        b = int(self.block_order[idx])
        rng = np.random.default_rng(self.seed + idx * 1000003 + b)
        u = rng.random()

        st_tok = b * self.block_tokens
        q_h = torch.from_numpy(np.array(self._keys_mm[st_tok : st_tok + self.block_tokens], copy=True))
        y_t = torch.from_numpy(np.array(self._vals_mm[st_tok : st_tok + self.block_tokens], copy=True))
        b_lp = (
            -torch.from_numpy(np.array(self._surp_mm[st_tok : st_tok + self.block_tokens], copy=True)).float()
            if self._surp_mm is not None
            else torch.zeros((self.block_tokens,), dtype=torch.float32)
        )

        if u < P_EMPTY:
            return (
                q_h, y_t, b_lp,
                torch.empty((0, self.d_model), dtype=torch.float16),
                torch.empty((0,), dtype=torch.int32),
                torch.empty((0, 2), dtype=torch.float32),
                0, 0,
            )
        if u < P_EMPTY + P_CORPUS:
            mode, is_episodic = "corpus", 0
        elif u < P_EMPTY + P_CORPUS + P_HYBRID:
            mode, is_episodic = "hybrid", 0
        else:
            mode, is_episodic = "episodic", 1
            if b * self.block_tokens < self.max_context:
                mode, is_episodic = "hybrid", 0

        ck, cw, cm = build_block_support(
            b, mode, self.max_context, self._keys_mm, self._vals_mm,
            self.train_top, self.chunk_len, self.block_tokens,
        )
        return q_h, y_t, b_lp, ck, cw, cm, 1, is_episodic


def collate_blocks(batch):
    """Stack a batch when every item has the same support length, otherwise return a list."""
    non_zero = [item for item in batch if item[6] == 1 and item[3].shape[0] == batch[0][3].shape[0]]
    if len(non_zero) == len(batch) and len(batch) > 0:
        q = torch.stack([x[0] for x in batch], dim=0)
        y = torch.stack([x[1] for x in batch], dim=0)
        blp = torch.stack([x[2] for x in batch], dim=0)
        ck = torch.stack([x[3] for x in batch], dim=0)
        cw = torch.stack([x[4] for x in batch], dim=0)
        cm = torch.stack([x[5] for x in batch], dim=0)
        all_ep = all(x[7] == 1 for x in batch)
        return ("batched", q, y, blp, ck, cw, cm, all_ep)
    return ("list", batch)
