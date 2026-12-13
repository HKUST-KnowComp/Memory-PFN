"""
Random orthogonal rotations used as a training augmentation (paper Sections 3.4, 4).
"""

from __future__ import annotations

import torch


def sample_haar_orthogonal(dim: int, device: torch.device) -> torch.Tensor:
    """Sample a Haar-uniform orthogonal matrix `R` in `O(dim)` via QR decomposition."""
    a = torch.randn((dim, dim), device=device, dtype=torch.float32)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d = torch.where(d == 0, torch.ones_like(d), d)
    return q * d.unsqueeze(0)
