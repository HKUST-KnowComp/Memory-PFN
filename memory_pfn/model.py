"""
`MemoryPFN`: the single-model in-context memory reader (paper Sections 3, 5.1 to 5.3).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    CrossAttnBlock,
    RMSNorm,
    SwiGLUFFN,
    exact_log_mixture,
    softcap_logits,
)


class MemoryPFN(nn.Module):
    """In-context memory reader over a frozen backbone's hidden states."""

    def __init__(
        self,
        input_dim: int = 768,
        d_model: int = 384,
        vocab_size: int = 50257,
        n_cross_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.1,
        use_ctx_meta: bool = True,
        use_ctx_znorm: bool = True,
        ptr_topk: int = 512,
        token_emb_weight: Optional[torch.Tensor] = None,
        lm_head_weight: Optional[torch.Tensor] = None,
        freeze_lm_head: bool = True,
        norm_ctx_inputs: bool = False,
        use_cosine_prior: bool = False,
        cos_scale_init: float = 12.0,
        use_cos_stats: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.n_cross_layers = n_cross_layers
        self.n_heads = n_heads
        self.use_ctx_meta = use_ctx_meta
        self.use_ctx_znorm = use_ctx_znorm
        self.ptr_topk = ptr_topk
        self.norm_ctx_inputs = norm_ctx_inputs
        self.use_cosine_prior = use_cosine_prior
        self.use_cos_stats = use_cos_stats

        self.token_emb = nn.Embedding(vocab_size, input_dim)
        if token_emb_weight is not None:
            with torch.no_grad():
                self.token_emb.weight.copy_(token_emb_weight.detach().float())
        else:
            nn.init.normal_(self.token_emb.weight, 0.0, 0.02)
        self.token_emb.weight.requires_grad_(False)

        if use_ctx_znorm:
            self.znorm_proj_q = nn.Linear(input_dim, d_model, bias=False)
            self.znorm_proj_c = nn.Linear(input_dim, d_model, bias=False)
            self.znorm_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        else:
            self.znorm_proj_q = None
            self.znorm_proj_c = None
            self.znorm_scale = None

        self.query_in = nn.Sequential(
            RMSNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.query_zero_norm = RMSNorm(d_model)
        self.query_zero_ffn = SwiGLUFFN(d_model, mult=3.0, dropout=dropout)

        self.ctx_h_in_norm = RMSNorm(input_dim) if norm_ctx_inputs else nn.Identity()
        self.ctx_w_in_norm = RMSNorm(input_dim) if norm_ctx_inputs else nn.Identity()
        self.ctx_h_proj = nn.Linear(input_dim, d_model)
        self.ctx_w_proj = nn.Linear(input_dim, d_model)
        if use_ctx_meta:
            self.ctx_meta_proj = nn.Sequential(
                nn.Linear(2, d_model // 4),
                nn.GELU(approximate="tanh"),
                nn.Linear(d_model // 4, d_model),
            )
            self.episodic_ptr_bias = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        else:
            self.ctx_meta_proj = None
            self.episodic_ptr_bias = None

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
        if use_cosine_prior:
            self.ptr_cos_scale = nn.Parameter(torch.tensor(float(cos_scale_init), dtype=torch.float32))
        else:
            self.ptr_cos_scale = None

        self.out_proj = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, input_dim),
            nn.GELU(approximate="tanh"),
            RMSNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            RMSNorm(input_dim),
        )
        self.lm_head = nn.Linear(input_dim, vocab_size, bias=True)
        if lm_head_weight is not None:
            with torch.no_grad():
                self.lm_head.weight.copy_(lm_head_weight.detach().float())
                self.lm_head.bias.zero_()
        else:
            nn.init.normal_(self.lm_head.weight, 0.0, 0.02)
            nn.init.zeros_(self.lm_head.bias)
        if freeze_lm_head:
            self.lm_head.weight.requires_grad_(False)

        self.gate_net = nn.Sequential(
            RMSNorm(d_model * 2 + 3),
            nn.Linear(d_model * 2 + 3, d_model // 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model // 2, 1),
        )
        self._init_weights()

    @classmethod
    def from_config(cls, config: Dict[str, Any], **overrides: Any) -> "MemoryPFN":
        """Build a model from a checkpoint's `config` dict (the `arch` key is ignored)."""
        kwargs = {k: v for k, v in config.items() if k != "arch"}
        kwargs.update(overrides)
        return cls(**kwargs)

    def _init_weights(self):
        for name, m in self.named_modules():
            if name in ("token_emb", "lm_head"):
                continue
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
            "arch": "minimal",
            "input_dim": self.input_dim,
            "d_model": self.d_model,
            "vocab_size": self.vocab_size,
            "n_cross_layers": self.n_cross_layers,
            "n_heads": self.n_heads,
            "use_ctx_meta": self.use_ctx_meta,
            "use_ctx_znorm": self.use_ctx_znorm,
            "ptr_topk": self.ptr_topk,
            "norm_ctx_inputs": self.norm_ctx_inputs,
            "use_cosine_prior": self.use_cosine_prior,
            "use_cos_stats": self.use_cos_stats,
        }

    def _compute_ctx_znorm(
        self, query_h: torch.Tensor, ctx_h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c_f = ctx_h.float()
        mu = c_f.mean(dim=1, keepdim=True)
        sd = c_f.std(dim=1, keepdim=True).clamp(min=1e-3)
        c_zn = ((c_f - mu) / sd).clamp(-6.0, 6.0).to(ctx_h.dtype)
        q_zn = ((query_h.float() - mu) / sd).clamp(-6.0, 6.0).to(query_h.dtype)
        return q_zn, c_zn

    def encode_context(
        self,
        ctx_h: torch.Tensor,
        ctx_w: torch.Tensor,
        ctx_meta: Optional[torch.Tensor] = None,
        ctx_h_zn: Optional[torch.Tensor] = None,
        ortho_R: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w_emb = self.token_emb(ctx_w.long()).to(ctx_h.dtype)
        if ortho_R is not None:
            w_emb = torch.matmul(w_emb, ortho_R.to(ctx_h.dtype).t())
        x = self.ctx_h_proj(self.ctx_h_in_norm(ctx_h)) + self.ctx_w_proj(self.ctx_w_in_norm(w_emb))
        if self.znorm_proj_c is not None and ctx_h_zn is not None:
            x = x + self.znorm_scale.clamp(-2.0, 2.0).to(ctx_h.dtype) * self.znorm_proj_c(ctx_h_zn)
        if self.ctx_meta_proj is not None and ctx_meta is not None:
            x = x + self.ctx_meta_proj(ctx_meta.to(ctx_h.dtype))
        x = x + self.intra_row_ffn(self.intra_row_norm(x))
        return x

    def _ptr_stats(self, top_scores: torch.Tensor, ptr_log_w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        s_max = top_scores.max(dim=-1, keepdim=True).values * 0.1
        s_mean = top_scores.mean(dim=-1, keepdim=True) * 0.1
        p = torch.exp(ptr_log_w)
        p_ent = -(p * ptr_log_w).sum(dim=-1, keepdim=True) * 0.2
        return torch.cat([s_max, s_mean, p_ent], dim=-1).to(dtype)

    def _cos_stats(self, cos_sim: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        c_max = cos_sim.max(dim=-1, keepdim=True).values
        c_mean = cos_sim.mean(dim=-1, keepdim=True)
        c_std = cos_sim.std(dim=-1, keepdim=True, unbiased=False)
        return torch.cat([c_max, c_mean, c_std], dim=-1).to(dtype)

    def forward(
        self,
        query_h: torch.Tensor,
        ctx_h: Optional[torch.Tensor] = None,
        ctx_w: Optional[torch.Tensor] = None,
        ctx_meta: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        ortho_R: Optional[torch.Tensor] = None,
    ):
        B, Q, D = query_h.shape
        if ortho_R is not None:
            R_dt = ortho_R.to(query_h.dtype)
            query_in_h = torch.matmul(query_h, R_dt.t())
            ctx_in_h = torch.matmul(ctx_h, R_dt.t()) if ctx_h is not None else None
        else:
            R_dt = None
            query_in_h = query_h
            ctx_in_h = ctx_h

        z_q = self.query_in(query_in_h)
        z_q = z_q + self.query_zero_ffn(self.query_zero_norm(z_q))

        if ctx_in_h is None or ctx_w is None or ctx_in_h.shape[1] == 0:
            h_out = self.out_proj(z_q)
            if R_dt is not None:
                h_out = torch.matmul(h_out, R_dt)
            v_logits = softcap_logits(self.lm_head(h_out))
            log_p = F.log_softmax(v_logits, dim=-1)
            if return_aux:
                return log_p, {
                    "gate_mean": torch.tensor(0.0, device=query_h.device),
                    "ptr_gate": torch.zeros((B, Q), device=query_h.device, dtype=torch.float32),
                    "s_match": torch.zeros((B, Q), device=query_h.device, dtype=torch.float32),
                }
            return log_p

        M = ctx_in_h.shape[1]
        if self.use_ctx_znorm:
            q_zn, c_zn = self._compute_ctx_znorm(query_in_h, ctx_in_h)
            z_q = z_q + self.znorm_scale.clamp(-2.0, 2.0).to(z_q.dtype) * self.znorm_proj_q(q_zn)
        else:
            c_zn = None

        z_ctx = self.encode_context(ctx_in_h, ctx_w, ctx_meta, ctx_h_zn=c_zn, ortho_R=ortho_R)

        for layer in self.cross_layers:
            z_q = layer(z_q, z_ctx)

        q_p = self.ptr_q(z_q)
        k_p = self.ptr_k(z_ctx)
        attn_scores = self.ptr_logit_scale.clamp(-5.0, 5.0) * (
            torch.bmm(q_p, k_p.transpose(1, 2)).float() / math.sqrt(self.d_model)
        )
        cos_sim = None
        cos_max = None
        if self.use_cosine_prior and self.ptr_cos_scale is not None:
            q_unit = F.normalize(query_in_h.float(), p=2, dim=-1, eps=1e-6).to(query_in_h.dtype)
            c_unit = F.normalize(ctx_in_h.float(), p=2, dim=-1, eps=1e-6).to(ctx_in_h.dtype)
            cos_sim = torch.bmm(q_unit, c_unit.transpose(1, 2)).float()
            attn_scores = attn_scores + self.ptr_cos_scale.clamp(0.0, 60.0) * cos_sim
            if return_aux:
                cos_max = cos_sim.max(dim=-1).values.detach()
        if self.episodic_ptr_bias is not None and ctx_meta is not None:
            is_ep = ctx_meta[:, :, 0].float().unsqueeze(1)
            attn_scores = attn_scores + self.episodic_ptr_bias.clamp(-3.0, 3.0) * is_ep

        if self.ptr_topk > 0 and M > self.ptr_topk:
            top_scores, top_pos = torch.topk(attn_scores, k=self.ptr_topk, dim=-1, largest=True)
            ptr_log_w = F.log_softmax(top_scores, dim=-1)
            top_w = torch.gather(ctx_w.long().unsqueeze(1).expand(B, Q, M), 2, top_pos)
            full_ptr_w = F.softmax(attn_scores, dim=-1).to(z_ctx.dtype)
            ctx_summary = torch.bmm(full_ptr_w, z_ctx)
        else:
            top_scores = attn_scores
            ptr_log_w = F.log_softmax(attn_scores, dim=-1)
            top_w = ctx_w.long().unsqueeze(1).expand(B, Q, M)
            ctx_summary = torch.bmm(torch.exp(ptr_log_w).to(z_ctx.dtype), z_ctx)

        if self.use_cos_stats and cos_sim is not None:
            ptr_stats = self._cos_stats(cos_sim, z_q.dtype)
        else:
            ptr_stats = self._ptr_stats(top_scores, ptr_log_w, z_q.dtype)

        h_out = self.out_proj(z_q)
        if R_dt is not None:
            h_out = torch.matmul(h_out, R_dt)
        v_logits = softcap_logits(self.lm_head(h_out))
        log_p_vocab = F.log_softmax(v_logits, dim=-1)

        gate_logit = self.gate_net(torch.cat([z_q, ctx_summary, ptr_stats], dim=-1)).clamp(-8.0, 8.0)
        log_p_mix = exact_log_mixture(
            log_p_vocab.reshape(B * Q, self.vocab_size),
            ptr_log_w.reshape(B * Q, -1),
            top_w.reshape(B * Q, -1),
            gate_logit.reshape(B * Q, 1),
        ).view(B, Q, self.vocab_size)

        if return_aux:
            ptr_gate = torch.sigmoid(gate_logit.float()).squeeze(-1).detach()
            aux = {
                "gate_mean": ptr_gate.mean(),
                "ptr_gate": ptr_gate,
            }
            if cos_max is not None:
                aux["s_match"] = cos_max
            return log_p_mix, aux
        return log_p_mix

    @torch.no_grad()
    def prepare_context_cache(
        self,
        ctx_h: Optional[torch.Tensor],
        ctx_w: Optional[torch.Tensor],
        ctx_meta: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
    ) -> Optional[Dict[str, object]]:
        """Encode the support set once so decoding can reuse it across query positions."""
        if ctx_h is None or ctx_w is None or ctx_h.shape[1] == 0:
            return None
        if valid is not None:
            if valid.dtype != torch.bool or valid.shape != ctx_w.shape:
                raise ValueError("valid must be a boolean tensor of shape [B, M]")
            if not valid.any():
                return None
            if not valid.any(dim=-1).all():
                raise ValueError("split empty retrievals into a zero-memory batch")
            ctx_h = ctx_h.masked_fill(~valid[..., None], 0.0)
            ctx_w = ctx_w.masked_fill(~valid, 0)
        c_f = ctx_h.float()
        if self.use_ctx_znorm:
            if valid is None:
                mu = c_f.mean(dim=1, keepdim=True)
                sd = c_f.std(dim=1, keepdim=True, unbiased=c_f.shape[1] > 1).clamp(min=1e-3)
            else:
                n = valid.sum(dim=1)[:, None, None]
                mu = c_f.sum(dim=1, keepdim=True) / n
                ss = (c_f - mu).masked_fill(~valid[..., None], 0.0).square().sum(dim=1, keepdim=True)
                sd = (ss / (n - 1).clamp_min(1)).sqrt().clamp(min=1e-3)
            c_zn = ((c_f - mu) / sd).clamp(-6.0, 6.0).to(ctx_h.dtype)
        else:
            mu, sd, c_zn = None, None, None

        z_ctx = self.encode_context(ctx_h, ctx_w, ctx_meta, ctx_h_zn=c_zn)
        cross_kvs = [layer.project_kv(z_ctx) for layer in self.cross_layers]
        k_p = self.ptr_k(z_ctx)
        c_unit = (
            F.normalize(ctx_h.float(), p=2, dim=-1, eps=1e-6).to(ctx_h.dtype)
            if self.use_cosine_prior
            else None
        )
        is_ep = (
            ctx_meta[:, :, 0].float().unsqueeze(1)
            if (self.episodic_ptr_bias is not None and ctx_meta is not None)
            else None
        )
        return {
            "z_ctx": z_ctx,
            "cross_kvs": cross_kvs,
            "k_p": k_p,
            "c_unit": c_unit,
            "ctx_w": ctx_w.long(),
            "mu": mu,
            "sd": sd,
            "is_ep": is_ep,
            "valid": valid,
            "M": int(ctx_h.shape[1]),
        }

    @torch.no_grad()
    def forward_with_cache(
        self,
        query_h: torch.Tensor,
        cache: Optional[Dict[str, object]],
        return_aux: bool = False,
    ):
        """Query against a support set already encoded by `prepare_context_cache`."""
        if cache is None:
            return self.forward(query_h, None, None, None, return_aux=return_aux)

        B, Q, D = query_h.shape
        M = cache["M"]
        valid = cache.get("valid")
        z_q = self.query_in(query_h)
        z_q = z_q + self.query_zero_ffn(self.query_zero_norm(z_q))

        if self.use_ctx_znorm and cache["mu"] is not None:
            q_zn = ((query_h.float() - cache["mu"]) / cache["sd"]).clamp(-6.0, 6.0).to(query_h.dtype)
            z_q = z_q + self.znorm_scale.clamp(-2.0, 2.0).to(z_q.dtype) * self.znorm_proj_q(q_zn)

        for layer, (kh, vh) in zip(self.cross_layers, cache["cross_kvs"]):
            z_q = layer.forward_cached(z_q, kh, vh, valid)

        z_ctx = cache["z_ctx"]
        ctx_w = cache["ctx_w"]
        q_p = self.ptr_q(z_q)
        attn_scores = self.ptr_logit_scale.clamp(-5.0, 5.0) * (
            torch.bmm(q_p, cache["k_p"].transpose(1, 2)).float() / math.sqrt(self.d_model)
        )
        cos_sim = None
        cos_max = None
        if self.use_cosine_prior and self.ptr_cos_scale is not None and cache.get("c_unit") is not None:
            q_unit = F.normalize(query_h.float(), p=2, dim=-1, eps=1e-6).to(query_h.dtype)
            cos_sim = torch.bmm(q_unit, cache["c_unit"].transpose(1, 2)).float()
            attn_scores = attn_scores + self.ptr_cos_scale.clamp(0.0, 60.0) * cos_sim
            if valid is not None:
                cos_sim = cos_sim.masked_fill(~valid[:, None], -torch.inf)
            if return_aux:
                cos_max = cos_sim.max(dim=-1).values.detach()
        if cache["is_ep"] is not None:
            attn_scores = attn_scores + self.episodic_ptr_bias.clamp(-3.0, 3.0) * cache["is_ep"]

        if valid is not None:
            attn_scores.masked_fill_(~valid[:, None], -torch.inf)
        if self.ptr_topk > 0 and M > self.ptr_topk:
            top_scores, top_pos = torch.topk(attn_scores, k=self.ptr_topk, dim=-1, largest=True)
            ptr_log_w = F.log_softmax(top_scores, dim=-1)
            top_w = torch.gather(ctx_w.unsqueeze(1).expand(B, Q, M), 2, top_pos)
            full_ptr_w = F.softmax(attn_scores, dim=-1).to(z_ctx.dtype)
            ctx_summary = torch.bmm(full_ptr_w, z_ctx)
        else:
            top_scores = attn_scores
            ptr_log_w = F.log_softmax(attn_scores, dim=-1)
            top_w = ctx_w.unsqueeze(1).expand(B, Q, M)
            ctx_summary = torch.bmm(torch.exp(ptr_log_w).to(z_ctx.dtype), z_ctx)

        if self.use_cos_stats and cos_sim is not None:
            if valid is None:
                ptr_stats = self._cos_stats(cos_sim, z_q.dtype)
            else:
                n = valid.sum(dim=-1)[:, None, None]
                mean = cos_sim.masked_fill(~valid[:, None], 0.0).sum(dim=-1, keepdim=True) / n
                std = ((cos_sim - mean).masked_fill(~valid[:, None], 0.0).square().sum(dim=-1, keepdim=True) / n).sqrt()
                ptr_stats = torch.cat((cos_sim.amax(dim=-1, keepdim=True), mean, std), dim=-1).to(z_q.dtype)
        elif valid is not None:
            finite = top_scores.isfinite()
            mean = top_scores.masked_fill(~finite, 0.0).sum(dim=-1) / finite.sum(dim=-1)
            ent = -(ptr_log_w.exp() * ptr_log_w.masked_fill(~finite, 0.0)).sum(dim=-1)
            ptr_stats = torch.stack((top_scores.amax(dim=-1) * 0.1, mean * 0.1, ent * 0.2), dim=-1).to(z_q.dtype)
        else:
            ptr_stats = self._ptr_stats(top_scores, ptr_log_w, z_q.dtype)

        h_out = self.out_proj(z_q)
        v_logits = softcap_logits(self.lm_head(h_out))
        log_p_vocab = F.log_softmax(v_logits, dim=-1)

        gate_logit = self.gate_net(torch.cat([z_q, ctx_summary, ptr_stats], dim=-1)).clamp(-8.0, 8.0)
        log_p_mix = exact_log_mixture(
            log_p_vocab.reshape(B * Q, self.vocab_size),
            ptr_log_w.reshape(B * Q, -1),
            top_w.reshape(B * Q, -1),
            gate_logit.reshape(B * Q, 1),
        ).view(B, Q, self.vocab_size)

        if return_aux:
            ptr_gate = torch.sigmoid(gate_logit.float()).squeeze(-1).detach()
            aux = {
                "gate_mean": ptr_gate.mean(),
                "ptr_gate": ptr_gate,
            }
            if cos_max is not None:
                aux["s_match"] = cos_max
            return log_p_mix, aux
        return log_p_mix
