"""
Memory-PFN: learning to read neural memory in context for large language models.
"""

from .gate import AdaptiveGate, build_gate_features, eval_gate, fit_downstream_gate, fit_gate
from .layers import (
    CrossAttnBlock,
    RMSNorm,
    SwiGLUFFN,
    exact_log_mixture,
    rms_normalize_last,
    scatter_logsumexp,
    softcap_logits,
)
from .losses import (
    FULL_LAMBDAS,
    LAMBDAS,
    compute_incontext_knn_kl_and_ce,
    evaluate_joint_ppl,
)
from .model import MemoryPFN
from .rotation import sample_haar_orthogonal
from .support import build_block_support, corpus_meta, episodic_meta, gather_chunks_mmap
from .universe import MemoryPFNUniverse, build_isometric_pad

__version__ = "1.0.0"

__all__ = [
    "AdaptiveGate",
    "CrossAttnBlock",
    "FULL_LAMBDAS",
    "LAMBDAS",
    "MemoryPFN",
    "MemoryPFNUniverse",
    "RMSNorm",
    "SwiGLUFFN",
    "build_block_support",
    "build_gate_features",
    "build_isometric_pad",
    "compute_incontext_knn_kl_and_ce",
    "corpus_meta",
    "episodic_meta",
    "eval_gate",
    "evaluate_joint_ppl",
    "exact_log_mixture",
    "fit_downstream_gate",
    "fit_gate",
    "gather_chunks_mmap",
    "rms_normalize_last",
    "sample_haar_orthogonal",
    "scatter_logsumexp",
    "softcap_logits",
]
