"""
YAML config loading for the training scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

DEFAULT_ALIASES: Dict[str, str] = {
    "cos_scale_init": "cos_init",
    "batch_size": "batch_blocks",
    "steps": "max_steps",
}


def flatten_config(path: Path, known_keys: set, aliases: Optional[Dict[str, str]] = None) -> Dict[str, object]:
    """Read a YAML config and flatten its sections into a `{flag: value}` dict."""
    import yaml

    alias_map = {**DEFAULT_ALIASES, **(aliases or {})}
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    flat: Dict[str, object] = {}
    for key, value in raw.items():
        items = value.items() if isinstance(value, dict) else [(key, value)]
        for k, v in items:
            k = alias_map.get(k, k)
            if k in known_keys and not isinstance(v, (dict, list)):
                flat[k] = v
    return flat


def parse_args_with_config(
    parser: argparse.ArgumentParser,
    aliases: Optional[Dict[str, str]] = None,
) -> argparse.Namespace:
    """Parse arguments, letting `--config` supply defaults for anything not passed explicitly."""
    args = parser.parse_args()
    if not getattr(args, "config", None):
        return args
    flat = flatten_config(Path(args.config), set(vars(args).keys()), aliases)
    parser.set_defaults(**flat)
    return parser.parse_args()
