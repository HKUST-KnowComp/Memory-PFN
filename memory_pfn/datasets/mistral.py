"""
Wikipedia block dataset for Memory-PFN on Mistral-7B (paper Sections 5.2 and 5.3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ..support import corpus_meta, episodic_meta, gather_chunks_mmap

P_EMPTY = 0.05
P_CORPUS = 0.65
P_SHORT_QUERY = 0.20
P_HYBRID = 0.20
P_LOCAL = 0.10

QUERY_TOKENS = 512
SHORT_QUERY_TOKENS = 64

HYBRID_EPISODIC_TOKENS = 8192
MIN_LOCAL_TOKENS = 4096

MistralItem = Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int
]


class MistralWikiDataset(Dataset):
    """Memory-mapped Wikipedia dataset over Mistral-7B hidden states."""

    def __init__(
        self,
        data_dir: Path,
        n_contig: int,
        d_model: int,
        block_tokens: int,
        chunk_len: int,
        train_top: np.ndarray,
        max_context: int = 16384,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.n_contig = n_contig
        self.d_model = d_model
        self.block_tokens = block_tokens
        self.chunk_len = chunk_len
        self.train_top = train_top
        self.n_blocks = int(train_top.shape[0])
        self.max_context = max_context
        self.seed = seed
        self.epoch = 0
        self._keys_mm = None
        self._vals_mm = None
        self._surp_mm = None

    def set_epoch(self, epoch: int) -> None:
        """Advance the curriculum RNG so the next epoch resamples every support set."""
        self.epoch = int(epoch)

    def _ensure_mmap(self) -> None:
        if self._keys_mm is None:
            self._keys_mm = np.memmap(
                self.data_dir / "contig_keys.f16.mmap",
                mode="r",
                dtype=np.float16,
                shape=(self.n_contig, self.d_model),
            )
            self._vals_mm = np.memmap(
                self.data_dir / "contig_vals.i32.mmap",
                mode="r",
                dtype=np.int32,
                shape=(self.n_contig,),
            )
            self._surp_mm = np.memmap(
                self.data_dir / "contig_surp.f16.mmap",
                mode="r",
                dtype=np.float16,
                shape=(self.n_contig,),
            )

    def __len__(self) -> int:
        return self.n_blocks

    def _corpus_support(self, b: int, n_rows: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ck, cw = gather_chunks_mmap(self._keys_mm, self._vals_mm, self.train_top[b], self.chunk_len, n_rows)
        return ck, cw, corpus_meta(ck.shape[0])

    def _local_support(self, end_tok: int, n_rows: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ck = torch.from_numpy(np.array(self._keys_mm[end_tok - n_rows : end_tok], copy=True))
        cw = torch.from_numpy(np.array(self._vals_mm[end_tok - n_rows : end_tok], copy=True))
        return ck, cw, episodic_meta(n_rows)

    def __getitem__(self, b: int) -> MistralItem:
        self._ensure_mmap()
        rng = np.random.default_rng(self.seed + self.epoch * 999983 + b * 1009)
        u = rng.random()

        sub_off = QUERY_TOKENS if rng.random() < 0.5 else 0
        st_tok = b * self.block_tokens + sub_off
        q_h = torch.from_numpy(np.array(self._keys_mm[st_tok : st_tok + QUERY_TOKENS], copy=True))
        y_t = torch.from_numpy(np.array(self._vals_mm[st_tok : st_tok + QUERY_TOKENS], copy=True))
        b_lp = -torch.from_numpy(
            np.array(self._surp_mm[st_tok : st_tok + QUERY_TOKENS], copy=True)
        ).float()

        if u < P_EMPTY:
            return (
                q_h,
                y_t,
                b_lp,
                torch.empty((0, self.d_model), dtype=torch.float16),
                torch.empty((0,), dtype=torch.int32),
                torch.empty((0, 2), dtype=torch.float32),
                0,
                0,
            )

        if u < P_EMPTY + P_CORPUS:
            ck, cw, cm = self._corpus_support(b, self.max_context)
            is_short = 1 if u >= P_EMPTY + P_CORPUS - P_SHORT_QUERY else 0
            return q_h, y_t, b_lp, ck, cw, cm, 0, is_short

        if u < P_EMPTY + P_CORPUS + P_HYBRID:
            ep_len = (min(HYBRID_EPISODIC_TOKENS, st_tok) // self.chunk_len) * self.chunk_len
            ck_c, cw_c, cm_c = self._corpus_support(b, self.max_context - ep_len)
            if ep_len == 0:
                return q_h, y_t, b_lp, ck_c, cw_c, cm_c, 0, 0
            ck_e, cw_e, cm_e = self._local_support(st_tok, ep_len)
            return (
                q_h,
                y_t,
                b_lp,
                torch.cat([ck_e, ck_c], dim=0),
                torch.cat([cw_e, cw_c], dim=0),
                torch.cat([cm_e, cm_c], dim=0),
                0,
                0,
            )

        ep_len = min(self.max_context, st_tok)
        if ep_len >= MIN_LOCAL_TOKENS:
            ck, cw, cm = self._local_support(st_tok, ep_len)
        else:
            ck, cw, cm = self._corpus_support(b, self.max_context)
        return q_h, y_t, b_lp, ck, cw, cm, 1, 0


def collate_items(batch):
    """Return the batch unchanged."""
    return batch
