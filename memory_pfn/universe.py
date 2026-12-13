"""
`MemoryPFNUniverse`: the vocabulary-agnostic cross-model reader (paper Sections 3.4, 5.4, 5.5).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    CrossAttnBlock,
    RMSNorm,
    SwiGLUFFN,
    exact_log_mixture,
    rms_normalize_last,
    softcap_logits,
)


def build_isometric_pad(
    src_dim: int,
    dst_dim: int,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Deterministic, parameter-free column-orthonormal lift `P` in `R^{dst_dim x src_dim}`"""
    if src_dim == dst_dim:
        return torch.eye(dst_dim, device=device, dtype=torch.float32)
    assert src_dim < dst_dim, f"Expected src_dim ({src_dim}) < dst_dim ({dst_dim})"
    gen = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((dst_dim, src_dim), generator=gen, dtype=torch.float32)
    Q, _ = torch.linalg.qr(A, mode="reduced")
    return Q.to(device)


class MemoryPFNUniverse(nn.Module):
    """Basis-invariant, vocabulary-agnostic cross-model memory reader."""

    def __init__(
        self,
        input_dim: int = 4096,
        d_model: int = 512,
        n_cross_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.05,
        ptr_topk: int = 512,
        cos_scale_init: float = 12.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.n_cross_layers = n_cross_layers
        self.n_heads = n_heads
        self.ptr_topk = ptr_topk

        self.znorm_proj_q = nn.Linear(input_dim, d_model, bias=False)
        self.znorm_proj_c = nn.Linear(input_dim, d_model, bias=False)
        self.znorm_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        self.query_in = nn.Sequential(
            RMSNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.query_zero_norm = RMSNorm(d_model)
        self.query_zero_ffn = SwiGLUFFN(d_model, mult=3.0, dropout=dropout)

        self.ctx_h_proj = nn.Linear(input_dim, d_model)
        self.ctx_w_proj = nn.Linear(input_dim, d_model)
        self.ctx_meta_proj = nn.Sequential(
            nn.Linear(2, d_model // 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model // 4, d_model),
        )
        self.episodic_ptr_bias = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))

        self.intra_row_norm = RMSNorm(d_model)
        self.intra_row_ffn = SwiGLUFFN(d_model, mult=2.667, dropout=dropout)

        ls_cross = 0.5 / math.sqrt(max(1, n_cross_layers))
        self.cross_layers = nn.ModuleList(
            [
                CrossAttnBlock(d_model, n_heads, dropout=dropout, layerscale_init=ls_cross)
                for _ in range(n_cross_layers)
            ]
        )

        self.ptr_q = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_model, bias=False), RMSNorm(d_model))
        self.ptr_k = nn.Sequential(RMSNorm(d_model), nn.Linear(d_model, d_model, bias=False), RMSNorm(d_model))
        self.ptr_logit_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.ptr_cos_scale = nn.Parameter(torch.tensor(float(cos_scale_init), dtype=torch.float32))

        self.gate_net = nn.Sequential(
            RMSNorm(d_model * 2 + 3),
            nn.Linear(d_model * 2 + 3, d_model // 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model // 2, 1),
        )

        self.out_proj = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, input_dim),
            nn.GELU(approximate="tanh"),
            RMSNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            RMSNorm(input_dim),
        )
        self.vocab_logit_scale = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self._init_weights()

    @classmethod
    def from_config(cls, config: Dict[str, Any], **overrides: Any) -> "MemoryPFNUniverse":
        """Build a model from a checkpoint's `config` dict (the `arch` key is ignored)."""
        kwargs = {k: v for k, v in config.items() if k != "arch"}
        kwargs.update(overrides)
        return cls(**kwargs)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_config(self) -> Dict[str, object]:
        return {
            "arch": "universal_minimal",
            "input_dim": self.input_dim,
            "d_model": self.d_model,
            "n_cross_layers": self.n_cross_layers,
            "n_heads": self.n_heads,
            "ptr_topk": self.ptr_topk,
        }

    def _vocab_logits(self, h_out: torch.Tensor, lm_head_normed: torch.Tensor) -> torch.Tensor:
        scale = self.vocab_logit_scale.clamp(0.5, 30.0) / math.sqrt(self.input_dim)
        raw = F.linear(h_out.to(lm_head_normed.dtype), lm_head_normed) * scale.to(lm_head_normed.dtype)
        return softcap_logits(raw.float(), cap=30.0)

    def forward(
        self,
        query_h: torch.Tensor,
        ctx_h: Optional[torch.Tensor],
        ctx_w: Optional[torch.Tensor],
        emb_weight_normed: torch.Tensor,
        lm_head_normed: torch.Tensor,
        ctx_meta: Optional[torch.Tensor] = None,
        ortho_R: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        B, Q, D = query_h.shape
        V = lm_head_normed.shape[0]
        q_u = rms_normalize_last(query_h)
        c_u = rms_normalize_last(ctx_h) if (ctx_h is not None and ctx_h.shape[1] > 0) else None

        if ortho_R is not None:
            R_dt = ortho_R.to(q_u.dtype)
            q_in = torch.matmul(q_u, R_dt.t())
            c_in = torch.matmul(c_u, R_dt.t()) if c_u is not None else None
        else:
            R_dt = None
            q_in = q_u
            c_in = c_u

        z_q = self.query_in(q_in)
        z_q = z_q + self.query_zero_ffn(self.query_zero_norm(z_q))

        if c_in is None or ctx_w is None or c_in.shape[1] == 0:
            h_out = self.out_proj(z_q)
            if R_dt is not None:
                h_out = torch.matmul(h_out, R_dt)
            v_logits = self._vocab_logits(h_out, lm_head_normed)
            log_p = F.log_softmax(v_logits, dim=-1)
            if return_aux:
                return log_p, {
                    "gate_mean": torch.tensor(0.0, device=query_h.device),
                    "ptr_gate": torch.zeros((B, Q), device=query_h.device),
                    "s_match": torch.zeros((B, Q), device=query_h.device),
                }
            return log_p

        M = c_in.shape[1]
        cf = c_in.float()
        mu = cf.mean(dim=1, keepdim=True)
        sd = cf.std(dim=1, keepdim=True).clamp(min=1e-3)
        c_zn = ((cf - mu) / sd).clamp(-6.0, 6.0).to(c_in.dtype)
        q_zn = ((q_in.float() - mu) / sd).clamp(-6.0, 6.0).to(q_in.dtype)
        z_q = z_q + self.znorm_scale.clamp(-2.0, 2.0).to(z_q.dtype) * self.znorm_proj_q(q_zn)

        w_emb = F.embedding(ctx_w.long().clamp(0, V - 1), emb_weight_normed).to(c_in.dtype)
        if R_dt is not None:
            w_emb = torch.matmul(w_emb, R_dt.t())

        x = self.ctx_h_proj(c_in) + self.ctx_w_proj(w_emb)
        x = x + self.znorm_scale.clamp(-2.0, 2.0).to(c_in.dtype) * self.znorm_proj_c(c_zn)
        if ctx_meta is not None:
            x = x + self.ctx_meta_proj(ctx_meta.to(c_in.dtype))
        z_ctx = x + self.intra_row_ffn(self.intra_row_norm(x))

        for layer in self.cross_layers:
            z_q = layer(z_q, z_ctx)

        q_p = self.ptr_q(z_q)
        k_p = self.ptr_k(z_ctx)
        attn_scores = self.ptr_logit_scale.clamp(-5.0, 5.0) * (
            torch.bmm(q_p, k_p.transpose(1, 2)).float() / math.sqrt(self.d_model)
        )
        q_unit = F.normalize(q_in.float(), p=2, dim=-1, eps=1e-6).to(q_in.dtype)
        c_unit = F.normalize(c_in.float(), p=2, dim=-1, eps=1e-6).to(c_in.dtype)
        cos_sim = torch.bmm(q_unit, c_unit.transpose(1, 2)).float()
        attn_scores = attn_scores + self.ptr_cos_scale.clamp(0.0, 60.0) * cos_sim

        if ctx_meta is not None:
            is_ep = ctx_meta[:, :, 0].float().unsqueeze(1)
            attn_scores = attn_scores + self.episodic_ptr_bias.clamp(-3.0, 3.0) * is_ep

        if self.ptr_topk > 0 and M > self.ptr_topk:
            top_scores, top_pos = torch.topk(attn_scores, k=self.ptr_topk, dim=-1, largest=True)
            ptr_log_w = F.log_softmax(top_scores, dim=-1)
            top_w = torch.gather(ctx_w.long().clamp(0, V - 1).unsqueeze(1).expand(B, Q, M), 2, top_pos)
            full_ptr_w = F.softmax(attn_scores, dim=-1).to(z_ctx.dtype)
            ctx_summary = torch.bmm(full_ptr_w, z_ctx)
        else:
            ptr_log_w = F.log_softmax(attn_scores, dim=-1)
            top_w = ctx_w.long().clamp(0, V - 1).unsqueeze(1).expand(B, Q, M)
            ctx_summary = torch.bmm(torch.exp(ptr_log_w).to(z_ctx.dtype), z_ctx)

        c_max = cos_sim.max(dim=-1, keepdim=True).values
        c_mean = cos_sim.mean(dim=-1, keepdim=True)
        c_std = cos_sim.std(dim=-1, keepdim=True, unbiased=False)
        cos_stats = torch.cat([c_max, c_mean, c_std], dim=-1).to(z_q.dtype)

        h_out = self.out_proj(z_q)
        if R_dt is not None:
            h_out = torch.matmul(h_out, R_dt)
        v_logits = self._vocab_logits(h_out, lm_head_normed)
        log_p_vocab = F.log_softmax(v_logits, dim=-1)

        gate_logit = self.gate_net(torch.cat([z_q, ctx_summary, cos_stats], dim=-1)).clamp(-8.0, 8.0)
        log_p_mix = exact_log_mixture(
            log_p_vocab.reshape(B * Q, V),
            ptr_log_w.reshape(B * Q, -1),
            top_w.reshape(B * Q, -1),
            gate_logit.reshape(B * Q, 1),
        ).view(B, Q, V)

        if return_aux:
            ptr_gate = torch.sigmoid(gate_logit.float()).squeeze(-1).detach()
            return log_p_mix, {
                "gate_mean": ptr_gate.mean(),
                "ptr_gate": ptr_gate,
                "s_match": c_max.squeeze(-1).detach(),
            }
        return log_p_mix
