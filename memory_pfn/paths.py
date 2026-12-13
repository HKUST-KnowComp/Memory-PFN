"""
Path configuration via environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path


def _resolve(env_var: str, default: str) -> Path:
    return Path(os.environ.get(env_var, default)).expanduser().resolve()


def data_dir(*parts: str) -> Path:
    """Root for datastores and caches; defaults to `./data` when `PFN_DATA_DIR` is unset."""
    return _resolve("PFN_DATA_DIR", "./data").joinpath(*parts)


def runs_dir(*parts: str) -> Path:
    """Root for checkpoints and results; defaults to `./runs` when `PFN_RUNS_DIR` is unset."""
    return _resolve("PFN_RUNS_DIR", "./runs").joinpath(*parts)


def ensure_dir(path: Path) -> Path:
    """Create `path` (including parents) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
