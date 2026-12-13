"""
Equivalence tests for the cleaned-up Memory-PFN release (paper Sections 5.1 to 5.5).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_PARAMS = {
    "memory-pfn-gpt2-large": 29_867_737,
    "memory-pfn-mistral-7b": 53_662_088,
    "memory-pfn-universe-1llm": 47_389_833,
    "memory-pfn-universe-3llm": 47_389_833,
    "memory-pfn-universe-1llm-norot": 47_389_833,
    "memory-pfn-mistral-7b-gate": 289,
}

CHECKPOINTS = {
    "memory-pfn-gpt2-large": ("memory_pfn", "model_state_dict"),
    "memory-pfn-mistral-7b": ("memory_pfn", "model"),
    "memory-pfn-universe-1llm": ("universe", "model"),
    "memory-pfn-universe-3llm": ("universe", "model"),
    "memory-pfn-universe-1llm-norot": ("universe", "model"),
    "memory-pfn-mistral-7b-gate": ("gate", "gate"),
}

FORBIDDEN_PATTERNS = (
    r"/lustre" + r"-data",
    r"/tmp/pfn" + r"_",
    r"/Users" + r"/",
    r"\bwoa" + r"\.com\b",
    r"\bhf" + r"_[A-Za-z]{30,}",
    r"\bsk-" + r"[A-Za-z0-9]{20,}",
)


def load_reference(ref_code: Path):
    sys.path.insert(0, str(ref_code))
    spec = importlib.util.spec_from_file_location(
        "ref_models_minimal", ref_code / "models_minimal.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_reader(kind: str, config: Dict):
    from memory_pfn.model import MemoryPFN
    from memory_pfn.universe import MemoryPFNUniverse

    return MemoryPFN.from_config(config) if kind == "memory_pfn" else MemoryPFNUniverse.from_config(config)


def check_weight_loading(ckpt_dir: Path) -> List[str]:
    from memory_pfn.gate import AdaptiveGate

    lines = []
    for name, (kind, sd_key) in CHECKPOINTS.items():
        path = ckpt_dir / f"{name}.pt"
        if not path.exists():
            lines.append(f"[SKIP] {name}: {path} not found")
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if kind == "gate":
            gate = AdaptiveGate(in_dim=int(ckpt[sd_key]["feat_mean"].shape[-1]))
            gate.load_state_dict(ckpt[sd_key], strict=True)
            n = sum(p.numel() for p in gate.parameters())
            total = sum(v.numel() for v in ckpt[sd_key].values())
        else:
            model = build_reader(kind, ckpt["config"])
            model.load_state_dict(ckpt[sd_key], strict=True)
            n = model.num_trainable_parameters
            total = model.num_total_parameters
        expected = EXPECTED_PARAMS[name]
        status = "PASS" if n == expected else f"FAIL (got {n:,}, expected {expected:,})"
        lines.append(
            f"[{status}] {name}: {len(ckpt[sd_key])} tensors, "
            f"{n:,} trainable / {total:,} total parameters"
        )
    return lines


def _random_inputs(D: int, V: int, M: int, Q: int, seed: int, device, dtype):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((1, Q, D), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    if M == 0:
        return q, None, None, None
    ck = torch.randn((1, M, D), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    cw = torch.randint(0, V, (1, M), generator=g, dtype=torch.long).to(device)
    cm = torch.zeros((1, M, 2), device=device, dtype=torch.float32)
    if M > 0:
        cm[0, : M // 2, 0] = 1.0
    return q, ck, cw, cm


def check_forward_equivalence(ref_code: Path, ckpt_dir: Path, device: torch.device) -> List[str]:
    ref = load_reference(ref_code)
    from memory_pfn.model import MemoryPFN
    from memory_pfn.universe import MemoryPFNUniverse

    lines = []
    torch.manual_seed(0)

    cfg = {
        "arch": "minimal", "input_dim": 1280, "d_model": 256, "vocab_size": 4096,
        "n_cross_layers": 2, "n_heads": 8, "use_ctx_meta": True, "use_ctx_znorm": True,
        "ptr_topk": 128, "norm_ctx_inputs": False, "use_cosine_prior": True,
        "use_cos_stats": True,
    }
    new = MemoryPFN.from_config(cfg, dropout=0.0).to(device).eval()
    old = ref.MemoryPFNMinimal(dropout=0.0, **{k: v for k, v in cfg.items() if k != "arch"})
    old = old.to(device).eval()
    old.load_state_dict(new.state_dict(), strict=True)

    for regime, M in (("empty", 0), ("corpus", 256), ("hybrid", 512)):
        q, ck, cw, cm = _random_inputs(cfg["input_dim"], cfg["vocab_size"], M, 16, seed=7, device=device, dtype=torch.float32)
        with torch.no_grad():
            lp_new, aux_new = new(q, ck, cw, cm, return_aux=True)
            lp_old, aux_old = old(q, ck, cw, cm, return_aux=True)
        dlp = (lp_new - lp_old).abs().max().item()
        dgate = (aux_new["ptr_gate"] - aux_old["ptr_gate"]).abs().max().item()
        ok = dlp < 1e-6 and dgate < 1e-6
        lines.append(
            f"[{'PASS' if ok else 'FAIL'}] MemoryPFN/{regime}: M={M} max|dlogp|={dlp:.3e} max|dgate|={dgate:.3e}"
        )

    q, ck, cw, cm = _random_inputs(cfg["input_dim"], cfg["vocab_size"], 256, 16, seed=11, device=device, dtype=torch.float32)
    with torch.no_grad():
        lp_direct = new(q, ck, cw, cm)
        cache = new.prepare_context_cache(ck, cw, cm)
        lp_cached = new.forward_with_cache(q, cache)
    dcache = (lp_direct - lp_cached).abs().max().item()
    lines.append(f"[{'PASS' if dcache < 1e-6 else 'FAIL'}] MemoryPFN/cached-vs-direct: max|dlogp|={dcache:.3e}")

    ucfg = {
        "arch": "universal_minimal", "input_dim": 512, "d_model": 128,
        "n_cross_layers": 2, "n_heads": 4, "ptr_topk": 64,
    }
    u_new = MemoryPFNUniverse.from_config(ucfg, dropout=0.0).to(device).eval()
    u_old = ref.UniversalPFNMinimal(dropout=0.0, **{k: v for k, v in ucfg.items() if k != "arch"})
    u_old = u_old.to(device).eval()
    u_old.load_state_dict(u_new.state_dict(), strict=True)

    V = 1024
    g = torch.Generator(device="cpu").manual_seed(3)
    emb = torch.randn((V, ucfg["input_dim"]), generator=g).to(device)
    lm_head = torch.randn((V, ucfg["input_dim"]), generator=g).to(device)
    emb_n = torch.nn.functional.normalize(emb, dim=-1) * emb.pow(2).mean(dim=-1, keepdim=True).sqrt()
    lm_n = torch.nn.functional.normalize(lm_head, dim=-1) * lm_head.pow(2).mean(dim=-1, keepdim=True).sqrt()

    for regime, M in (("empty", 0), ("corpus", 192), ("hybrid", 384)):
        q, ck, cw, cm = _random_inputs(ucfg["input_dim"], V, M, 8, seed=5, device=device, dtype=torch.float32)
        with torch.no_grad():
            lp_new, aux_new = u_new(q, ck, cw, emb_n, lm_n, cm, return_aux=True)
            lp_old, aux_old = u_old(q, ck, cw, emb_n, lm_n, cm, return_aux=True)
        dlp = (lp_new - lp_old).abs().max().item()
        dgate = (aux_new["ptr_gate"] - aux_old["ptr_gate"]).abs().max().item()
        ok = dlp < 1e-6 and dgate < 1e-6
        lines.append(
            f"[{'PASS' if ok else 'FAIL'}] MemoryPFNUniverse/{regime}: M={M} max|dlogp|={dlp:.3e} max|dgate|={dgate:.3e}"
        )

    q, ck, cw, cm = _random_inputs(cfg["input_dim"], cfg["vocab_size"], 64, 8, seed=11, device=device, dtype=torch.float32)
    pad_h = torch.randn((1, 16, cfg["input_dim"]), device=device, dtype=torch.float32) * 1e3
    pad_w = torch.randint(0, cfg["vocab_size"], (1, 16), device=device, dtype=torch.long)
    pad_m = torch.ones((1, 16, 2), device=device, dtype=torch.float32)
    v_all = torch.ones((1, 64), dtype=torch.bool, device=device)
    valid = torch.tensor([[True] * 64 + [False] * 16], device=device)
    with torch.no_grad():
        c_unpad = new.prepare_context_cache(ck, cw, cm, valid=v_all)
        lp_unpad, aux_unpad = new.forward_with_cache(q, c_unpad, return_aux=True)
        c_pad = new.prepare_context_cache(
            torch.cat([ck, pad_h], dim=1), torch.cat([cw, pad_w], dim=1), torch.cat([cm, pad_m], dim=1), valid=valid
        )
        lp_pad, aux_pad = new.forward_with_cache(q, c_pad, return_aux=True)
    dlp = (lp_unpad - lp_pad).abs().max().item()
    dgate = (aux_unpad["ptr_gate"] - aux_pad["ptr_gate"]).abs().max().item()
    ok = dlp < 1e-6 and dgate < 1e-6
    lines.append(
        f"[{'PASS' if ok else 'FAIL'}] MemoryPFN/valid-mask-invariance: max|dlogp|={dlp:.3e} max|dgate|={dgate:.3e}"
    )

    return lines


def check_static(root: Path) -> List[str]:
    import py_compile

    lines = []
    bad = []
    for path in sorted(root.rglob("*.py")):
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            bad.append(f"{path}: {exc}")
    lines.append(f"[{'PASS' if not bad else 'FAIL'}] py_compile: {len(bad)} failures")
    lines.extend(bad)

    leaks = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in {".py", ".md", ".yaml", ".txt", ".sh", ""}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pat in FORBIDDEN_PATTERNS:
            hit = re.search(pat, text)
            if hit:
                line_no = text[: hit.start()].count("\n") + 1
                leaks.append(f"{path.relative_to(root)}:{line_no}: matches {pat!r}")
    lines.append(f"[{'PASS' if not leaks else 'FAIL'}] path/token scan: {len(leaks)} hits")
    lines.extend(leaks)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    ap.add_argument("--ckpt-dir", type=str, default=None, help="directory holding the released .pt files")
    ap.add_argument("--ref-code", type=str, default=None, help="directory holding the reference implementation")
    ap.add_argument("--root", type=str, default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--report", type=str, default=None, help="write the pass/fail report here")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    lines: List[str] = [f"# Memory-PFN equivalence report ({torch.__version__}, device={device})", ""]

    lines.append("## A. Weight loading")
    if args.ckpt_dir:
        lines.extend(check_weight_loading(Path(args.ckpt_dir)))
    else:
        lines.append("[SKIP] --ckpt-dir not given")
    lines.append("")

    lines.append("## B. Forward equivalence")
    if args.ref_code:
        lines.extend(check_forward_equivalence(Path(args.ref_code), Path(args.ckpt_dir or "."), device))
    else:
        lines.append("[SKIP] --ref-code not given")
    lines.append("")

    lines.append("## C. Static checks")
    lines.extend(check_static(Path(args.root)))
    lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.report:
        Path(args.report).write_text(report, encoding="utf-8")

    if any(line.startswith("[FAIL]") for line in lines):
        sys.exit(1)


if __name__ == "__main__":
    main()
