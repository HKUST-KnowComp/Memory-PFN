"""
Training objective and joint-perplexity evaluation (paper Sections 3.3, 4).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

LAMBDAS: List[float] = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0]
FULL_LAMBDAS: List[float] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def compute_incontext_knn_kl_and_ce(
    log_p: torch.Tensor,
    q_h: torch.Tensor,
    y: torch.Tensor,
    c_h: Optional[torch.Tensor],
    c_w: Optional[torch.Tensor],
    knn_temp: float,
    kl_alpha: float,
    teacher_topk: int = 64,
) -> Tuple[torch.Tensor, float, float]:
    """In-context kNN distillation plus next-token cross-entropy."""
    ce = F.nll_loss(log_p.float(), y.long())
    if c_h is None or c_w is None or kl_alpha <= 0.0:
        return ce, float(ce.item()), 0.0

    with torch.no_grad():
        q_f = q_h.float()
        c_f = c_h.float()
        d2 = (
            (q_f ** 2).sum(dim=-1, keepdim=True)
            + (c_f ** 2).sum(dim=-1).unsqueeze(0)
            - 2.0 * torch.matmul(q_h.to(torch.float16), c_h.to(torch.float16).t()).float()
        ).clamp(min=0.0)
        k_use = min(teacher_topk, c_h.shape[0])
        top_d, top_i = torch.topk(d2, k=k_use, dim=-1, largest=False)
        t_logw = F.log_softmax(-top_d / knn_temp, dim=-1)
        t_probs = torch.exp(t_logw)
        t_tok = c_w.long()[top_i]

    pred_lp = log_p.float().gather(1, t_tok)
    kl = -(t_probs * pred_lp).sum(dim=-1).mean()
    kl_val = float((kl + (t_probs * t_logw).sum(dim=-1).mean()).item())
    loss = (1.0 - kl_alpha) * ce + kl_alpha * kl
    return loss, float(ce.item()), kl_val


def evaluate_joint_ppl(
    base_target_logp: torch.Tensor,
    mem_target_logp: torch.Tensor,
    lambdas: List[float] = LAMBDAS,
) -> Dict[str, float]:
    """Exact joint perplexity of `P_joint(w_t) = (1 - lambda) P_base(w_t) + lambda P_PFN(w_t)`"""
    b = base_target_logp.float().cpu()
    m = mem_target_logp.float().cpu()
    out: Dict[str, float] = {}
    best_ppl = float("inf")
    best_lmbda = 0.0
    for lam in lambdas:
        if lam <= 0.0:
            nll = -b.mean().item()
        elif lam >= 1.0:
            nll = -m.mean().item()
        else:
            joint = torch.logaddexp(b + math.log(1.0 - lam), m + math.log(lam))
            nll = -joint.mean().item()
        ppl = math.exp(min(nll, 50.0))
        out[f"lambda_{lam:.2f}"] = round(ppl, 4)
        if 0.0 < lam < 1.0 and ppl < best_ppl:
            best_ppl = ppl
            best_lmbda = lam
    out["best_joint_ppl"] = round(best_ppl, 4)
    out["best_lambda"] = best_lmbda
    if "lambda_1.00" in out:
        out["standalone_ppl"] = out["lambda_1.00"]
    if "lambda_0.00" in out:
        out["base_ppl"] = out["lambda_0.00"]
    return out
