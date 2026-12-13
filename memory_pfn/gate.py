"""
`AdaptiveGate`: the causal 7-feature interpolation gate (paper Section 3.3).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class AdaptiveGate(nn.Module):
    """Predicts the per-token interpolation weight `lambda_t` in `[lam_min, lam_max]`."""

    def __init__(self, in_dim: int = 7, hidden_dim: int = 32, lam_min: float = 0.005, lam_max: float = 0.95):
        super().__init__()
        self.in_dim = in_dim
        self.lam_min = float(lam_min)
        self.lam_max = float(lam_max)
        self.register_buffer("feat_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(in_dim, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -1.0)

    def set_norm_stats(self, feats: torch.Tensor):
        f = feats.float()
        self.feat_mean.copy_(f.mean(dim=0))
        self.feat_std.copy_(f.std(dim=0, unbiased=False).clamp(min=1e-3))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = ((feats.float() - self.feat_mean) / self.feat_std).clamp(-8.0, 8.0)
        logit = self.net(x).squeeze(-1).clamp(-10.0, 10.0)
        return self.lam_min + (self.lam_max - self.lam_min) * torch.sigmoid(logit)


def build_gate_features(
    base_ent: torch.Tensor,
    base_pmax: torch.Tensor,
    pfn_ent: torch.Tensor,
    pfn_pmax: torch.Tensor,
    ptr_gate: torch.Tensor,
    has_ctx: bool,
    s_match: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Assemble the `[N, 7]` causal feature matrix consumed by `AdaptiveGate`."""
    b_ent = base_ent.reshape(-1).float() * 0.1
    b_pm = base_pmax.reshape(-1).float()
    p_ent = pfn_ent.reshape(-1).float() * 0.1
    p_pm = pfn_pmax.reshape(-1).float()
    pg = ptr_gate.reshape(-1).float()
    r_ctx = torch.full_like(pg, 1.0 if has_ctx else 0.0)
    if has_ctx and s_match is not None:
        sm = s_match.reshape(-1).float().clamp(-1.0, 1.0)
    else:
        sm = torch.zeros_like(pg)
    return torch.stack([b_ent, b_pm, p_ent, p_pm, pg, r_ctx, sm], dim=-1)


def fit_gate(
    val_feats: torch.Tensor,
    val_base_lp: torch.Tensor,
    val_pfn_lp: torch.Tensor,
    device: torch.device,
    steps: int = 350,
    lr: float = 0.03,
    weight_decay: float = 1e-3,
    max_samples: int = 200_000,
) -> Tuple[AdaptiveGate, float]:
    """Fit the gate on a held-out validation split by minimizing the joint NLL."""
    N = val_feats.shape[0]
    if N > max_samples:
        idx = torch.linspace(0, N - 1, max_samples).long()
        xf = val_feats[idx].to(device, dtype=torch.float32)
        blp = val_base_lp[idx].to(device, dtype=torch.float32)
        plp = val_pfn_lp[idx].to(device, dtype=torch.float32)
    else:
        xf = val_feats.to(device, dtype=torch.float32)
        blp = val_base_lp.to(device, dtype=torch.float32)
        plp = val_pfn_lp.to(device, dtype=torch.float32)

    gate = AdaptiveGate(in_dim=xf.shape[-1]).to(device)
    gate.set_norm_stats(xf)
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    gate.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        lam = gate(xf).clamp(1e-4, 1.0 - 1e-4)
        jlp = torch.logaddexp(blp + torch.log(1.0 - lam), plp + torch.log(lam))
        loss = -jlp.mean()
        loss.backward()
        opt.step()
        sched.step()

    gate.eval()
    with torch.no_grad():
        lam = gate(xf).clamp(1e-4, 1.0 - 1e-4)
        val_nll = (-torch.logaddexp(blp + torch.log(1.0 - lam), plp + torch.log(lam)).mean()).item()
    return gate, float(math.exp(val_nll))


def fit_downstream_gate(
    empty_feats: torch.Tensor,
    empty_base_lp: torch.Tensor,
    empty_pfn_lp: torch.Tensor,
    ret_feats: torch.Tensor,
    ret_base_lp: torch.Tensor,
    ret_pfn_lp: torch.Tensor,
    device: torch.device,
    steps: int = 500,
    lr: float = 3e-3,
    weight_decay: float = 2e-3,
    m0_prior: float = 0.15,
) -> Tuple[AdaptiveGate, Dict[str, float]]:
    """Fit the unified downstream `AdaptiveGate` (Section 5.2, Mistral-7B)."""
    x0 = empty_feats.to(device, dtype=torch.float32)
    b0 = empty_base_lp.to(device, dtype=torch.float32)
    p0 = empty_pfn_lp.to(device, dtype=torch.float32)
    x1 = ret_feats.to(device, dtype=torch.float32)
    b1 = ret_base_lp.to(device, dtype=torch.float32)
    p1 = ret_pfn_lp.to(device, dtype=torch.float32)

    gate = AdaptiveGate(in_dim=x0.shape[-1]).to(device)
    gate.set_norm_stats(torch.cat([x0, x1], dim=0))
    opt = torch.optim.AdamW(gate.parameters(), lr=lr, weight_decay=weight_decay)

    gate.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        lam0 = gate(x0).clamp(1e-6, 1.0 - 1e-6)
        lam1 = gate(x1).clamp(1e-6, 1.0 - 1e-6)
        mix0 = torch.logaddexp(b0 + torch.log1p(-lam0), p0 + torch.log(lam0))
        mix1 = torch.logaddexp(b1 + torch.log1p(-lam1), p1 + torch.log(lam1))
        loss = 0.5 * (-mix0.mean() + m0_prior * (lam0 ** 2).mean()) + 0.5 * (-mix1.mean())
        loss.backward()
        opt.step()

    gate.eval()
    with torch.no_grad():
        lam0 = gate(x0).clamp(1e-6, 1.0 - 1e-6)
        lam1 = gate(x1).clamp(1e-6, 1.0 - 1e-6)
        mix1 = torch.logaddexp(b1 + torch.log1p(-lam1), p1 + torch.log(lam1))
        stats = {
            "m0_lambda_mean": round(float(lam0.mean().item()), 4),
            "ret_lambda_mean": round(float(lam1.mean().item()), 4),
            "ret_lambda_p90": round(float(torch.quantile(lam1, 0.90).item()), 4),
            "ret_gate_nll": round(float(-mix1.mean().item()), 4),
        }
    return gate, stats


@torch.no_grad()
def eval_gate(
    gate: AdaptiveGate,
    test_feats: torch.Tensor,
    test_base_lp: torch.Tensor,
    test_pfn_lp: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate a fitted gate on a test split; returns joint NLL, perplexity and lambda stats."""
    gate.eval()
    xf = test_feats.to(device, dtype=torch.float32)
    blp = test_base_lp.to(device, dtype=torch.float32)
    plp = test_pfn_lp.to(device, dtype=torch.float32)
    lam = gate(xf).clamp(1e-4, 1.0 - 1e-4)
    nll = (-torch.logaddexp(blp + torch.log(1.0 - lam), plp + torch.log(lam)).mean()).item()
    return {
        "gate_test_nll": float(nll),
        "gate_test_ppl": float(math.exp(nll)),
        "gate_lam_mean": float(lam.mean().item()),
        "gate_lam_std": float(lam.std().item()),
    }
