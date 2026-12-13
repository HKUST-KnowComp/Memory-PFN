"""
Store definitions shared by the Memory-PFN-Universe extraction CLI
"""

from __future__ import annotations

from typing import Dict, List

import torch

from memory_pfn.datasets.multi_llm import (
    BACKBONE_REGISTRY,
    TRAIN_BACKBONES,
    TRANSFER_BACKBONES,
    TrainBlockStore,
)
from memory_pfn.layers import rms_normalize_last

MODEL_REGISTRY: Dict[str, Dict[str, object]] = BACKBONE_REGISTRY
SingleModelMemmapStore = TrainBlockStore

SELF_MASK_RADIUS = 2

NEIGHBORS_PER_BLOCK = 16

__all__ = [
    "MODEL_REGISTRY",
    "NEIGHBORS_PER_BLOCK",
    "SELF_MASK_RADIUS",
    "SingleModelMemmapStore",
    "TRAIN_BACKBONES",
    "TRANSFER_BACKBONES",
    "known_model_keys",
    "normalized_backbone_weights",
]


def normalized_backbone_weights(
    emb_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> Dict[str, object]:
    emb_normed = rms_normalize_last(emb_weight).to(torch.float16)
    lm_rms = float(torch.sqrt(lm_head_weight.pow(2).mean()).item())
    lm_normed = (lm_head_weight / max(lm_rms, 1e-6)).to(torch.float16)
    return {
        "emb_normed": emb_normed,
        "lm_normed": lm_normed,
        "lm_rms": lm_rms,
        "dim": int(lm_head_weight.shape[1]),
        "vocab": int(lm_head_weight.shape[0]),
    }


def known_model_keys() -> List[str]:
    return list(MODEL_REGISTRY)
