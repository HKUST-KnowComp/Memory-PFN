"""
Shared building blocks for Memory-PFN (paper Section 3).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization with a learned per-channel gain."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight.to(x.dtype)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block; hidden width is rounded to a multiple of 64."""

    def __init__(self, d_model: int, mult: float = 2.667, dropout: float = 0.1):
        super().__init__()
        hidden = int(round(d_model * mult / 64.0) * 64)
        self.w12 = nn.Linear(d_model, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CrossAttnBlock(nn.Module):
    """Query-to-support cross-attention block (paper Section 3.2)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        dropout: float = 0.1,
        layerscale_init: float = 0.5,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = dropout

        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.ls_attn = nn.Parameter(torch.full((d_model,), layerscale_init))

        self.norm_ffn = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, mult=2.667, dropout=dropout)
        self.ls_ffn = nn.Parameter(torch.full((d_model,), layerscale_init))

    def project_kv(self, kv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Lkv, _ = kv.shape
        kvn = self.norm_kv(kv)
        kh = self.k_norm(self.wk(kvn).view(B, Lkv, self.n_heads, self.d_head)).transpose(1, 2)
        vh = self.wv(kvn).view(B, Lkv, self.n_heads, self.d_head).transpose(1, 2)
        return kh, vh

    def forward_cached(
        self,
        q: torch.Tensor,
        kh: torch.Tensor,
        vh: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Lq, D = q.shape
        qn = self.norm_q(q)
        qh = self.q_norm(self.wq(qn).view(B, Lq, self.n_heads, self.d_head)).transpose(1, 2)
        dp = self.dropout if self.training else 0.0
        attn_mask = None if valid is None else valid[:, None, None, :]
        attn = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask, dropout_p=dp)
        attn = attn.transpose(1, 2).contiguous().view(B, Lq, D)
        x = q + self.ls_attn.to(q.dtype) * self.wo(attn)
        x = x + self.ls_ffn.to(q.dtype) * self.ffn(self.norm_ffn(x))
        return x

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        kh, vh = self.project_kv(kv)
        return self.forward_cached(q, kh, vh)


def softcap_logits(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    """Smooth logit soft-capping, `cap * tanh(x / cap)`, to prevent logit explosion."""
    return cap * torch.tanh(logits.float() / cap)


def scatter_logsumexp(
    src_logw: torch.Tensor,
    index: torch.Tensor,
    vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Numerically exact scatter-logsumexp along dim=1 in float32."""
    N = src_logw.shape[0]
    device = src_logw.device
    src_f = src_logw.float()
    idx_l = index.long()

    neg_inf = -1e9
    max_per_tok = torch.full((N, vocab_size), neg_inf, device=device, dtype=torch.float32)
    max_per_tok.scatter_reduce_(1, idx_l, src_f, reduce="amax", include_self=True)

    gathered_max = max_per_tok.gather(1, idx_l)
    shifted_exp = torch.exp((src_f - gathered_max).clamp(min=-80.0, max=0.0))
    shifted_exp = shifted_exp.masked_fill(src_f.isneginf(), 0.0)

    sum_exp = torch.zeros((N, vocab_size), device=device, dtype=torch.float32)
    sum_exp.scatter_add_(1, idx_l, shifted_exp)

    has_copy = sum_exp > 0.0
    log_p_copy = torch.where(
        has_copy,
        max_per_tok + torch.log(sum_exp.clamp(min=1e-38)),
        torch.full_like(max_per_tok, neg_inf),
    )
    return log_p_copy, has_copy


def exact_log_mixture(
    log_p_vocab: torch.Tensor,
    ptr_log_weights: torch.Tensor,
    ctx_w: torch.Tensor,
    gate_logit: torch.Tensor,
) -> torch.Tensor:
    """Exact log-space mixture of the parametric vocabulary head and the pointer head:"""
    log_g = F.logsigmoid(gate_logit.float())
    log_1mg = F.logsigmoid(-gate_logit.float())

    term_vocab = log_1mg + log_p_vocab.float()
    log_p_copy, has_copy = scatter_logsumexp(ptr_log_weights, ctx_w, log_p_vocab.shape[-1])
    term_copy = log_g + log_p_copy

    log_p_mix = torch.where(has_copy, torch.logaddexp(term_vocab, term_copy), term_vocab)
    return log_p_mix - torch.logsumexp(log_p_mix, dim=-1, keepdim=True)


def rms_normalize_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS normalization of the last dimension (scale-invariant input prep)."""
    xf = x.float()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf / rms).to(x.dtype)
