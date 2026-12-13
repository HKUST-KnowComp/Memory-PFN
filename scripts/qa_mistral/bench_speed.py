"""
Serving benchmark for Memory-PFN on Mistral-7B (paper Section 5.3, appendix Table 9).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from memory_pfn.paths import runs_dir
from scripts.qa_mistral.common import DEFAULT_BACKBONE, MistralPFNWrapper, load_backbone, load_reader

BenchFn = Callable[[], Tuple[float, float]]


@torch.no_grad()
def _timed_decode(
    wrapper: MistralPFNWrapper,
    prompt_ids: torch.Tensor,
    gen_len: int,
    cache: Optional[Dict[str, object]],
    use_reader: bool,
    lmbda: float,
    prepare: Optional[Callable[[], Optional[Dict[str, object]]]] = None,
) -> Tuple[float, float]:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if prepare is not None:
        cache = prepare()
    out = wrapper.base_lm(input_ids=prompt_ids, use_cache=True)
    past = out.past_key_values
    if use_reader:
        log_p = wrapper.combine_logp(out.logits[:, -1:, :], wrapper.last_hidden[:, -1:, :], cache, lmbda=lmbda)
        next_tok = log_p[:, -1:, :].argmax(-1)
    else:
        next_tok = out.logits[:, -1:, :].argmax(-1)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for _ in range(gen_len - 1):
        out = wrapper.base_lm(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        if use_reader:
            log_p = wrapper.combine_logp(out.logits[:, -1:, :], wrapper.last_hidden, cache, lmbda=lmbda)
            next_tok = log_p[:, -1:, :].argmax(-1)
        else:
            next_tok = out.logits[:, -1:, :].argmax(-1)
    torch.cuda.synchronize()
    return ttft_ms, (time.perf_counter() - t1) * 1000.0


def _bench(name: str, fn: BenchFn, batch: int, gen_len: int, repeats: int, device: torch.device) -> Dict[str, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    ttfts, decodes = [], []
    for _ in range(repeats):
        ttft_ms, decode_ms = fn()
        ttfts.append(ttft_ms)
        decodes.append(decode_ms)
    ttft = float(np.median(ttfts))
    decode = float(np.median(decodes))
    total = ttft + decode
    res = {
        "ttft_ms": round(ttft, 2),
        "decode_ms": round(decode, 2),
        "total_ms": round(total, 2),
        "end2end_tps": round((batch * gen_len) / (total / 1000.0), 1),
        "decode_tps": round((batch * (gen_len - 1)) / (decode / 1000.0), 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
    }
    print(
        f"  [B={batch} | {name:16s}] TTFT={res['ttft_ms']:8.2f}ms  decode={res['decode_ms']:8.2f}ms  "
        f"TPS={res['end2end_tps']:7.1f}  VRAM={res['peak_vram_gb']:.2f}GB",
        flush=True,
    )
    return res


@torch.no_grad()
def run_benchmark(
    wrapper: MistralPFNWrapper,
    device: torch.device,
    batch_sizes: List[int],
    prompt_len: int = 32,
    gen_len: int = 32,
    support_rows: int = 4096,
    n_passages: int = 16,
    passage_len: int = 256,
    lmbda: float = 0.5,
    repeats: int = 5,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    reader = wrapper.reader
    hidden_dim = reader.input_dim
    max_token_id = min(30000, reader.vocab_size - 1)
    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for batch in batch_sizes:
        key = f"B={batch}"
        results[key] = {}
        prompt_ids = torch.randint(10, max_token_id, (batch, prompt_len), device=device)
        passage_ids = torch.randint(10, max_token_id, (batch * n_passages, passage_len), device=device)
        ctx_h = torch.randn(batch, support_rows, hidden_dim, device=device, dtype=torch.bfloat16)
        ctx_w = torch.randint(10, max_token_id, (batch, support_rows), device=device)
        ctx_meta = torch.zeros(batch, support_rows, 2, device=device, dtype=torch.float32)

        def _prepare_pre_encoded() -> Optional[Dict[str, object]]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return reader.prepare_context_cache(ctx_h, ctx_w, ctx_meta)

        def _prepare_on_the_fly() -> Optional[Dict[str, object]]:
            rows = n_passages * (passage_len - 1)
            parts = []
            for start in range(0, passage_ids.shape[0], 64):
                wrapper.base_lm(input_ids=passage_ids[start : start + 64], use_cache=False)
                parts.append(wrapper.last_hidden[:, :-1, :].detach())
            h = torch.cat(parts, dim=0).reshape(batch, rows, hidden_dim)
            w = passage_ids[:, 1:].reshape(batch, rows)
            m = torch.zeros(batch, rows, 2, device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return reader.prepare_context_cache(h, w, m)

        results[key]["base"] = _bench(
            "base",
            lambda: _timed_decode(wrapper, prompt_ids, gen_len, None, use_reader=False, lmbda=0.0),
            batch,
            gen_len,
            repeats,
            device,
        )
        results[key]["pfn_m0"] = _bench(
            "pfn_m0",
            lambda: _timed_decode(wrapper, prompt_ids, gen_len, None, use_reader=True, lmbda=lmbda),
            batch,
            gen_len,
            repeats,
            device,
        )
        results[key]["pfn_m4k_pre"] = _bench(
            "pfn_m4k_pre",
            lambda: _timed_decode(
                wrapper, prompt_ids, gen_len, None, use_reader=True, lmbda=lmbda, prepare=_prepare_pre_encoded
            ),
            batch,
            gen_len,
            repeats,
            device,
        )
        results[key]["pfn_m4k_onfly"] = _bench(
            "pfn_m4k_onfly",
            lambda: _timed_decode(
                wrapper, prompt_ids, gen_len, None, use_reader=True, lmbda=lmbda, prepare=_prepare_on_the_fly
            ),
            batch,
            gen_len,
            repeats,
            device,
        )
    return results


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Decode latency, throughput and VRAM for Memory-PFN and the backbone.")
    ap.add_argument("--ckpt", type=str, required=True, help="Memory-PFN reader checkpoint")
    ap.add_argument("--base_model", type=str, default=DEFAULT_BACKBONE)
    ap.add_argument("--batch_sizes", type=str, default="1,8")
    ap.add_argument("--prompt_len", type=int, default=32)
    ap.add_argument("--gen_len", type=int, default=32)
    ap.add_argument("--support_rows", type=int, default=4096, help="support-set size of the M = 4k configurations")
    ap.add_argument("--n_passages", type=int, default=16, help="passages encoded on the fly")
    ap.add_argument("--passage_len", type=int, default=256)
    ap.add_argument("--lmbda", type=float, default=0.5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    out_path = Path(args.out) if args.out else runs_dir("results", "mistral7b_speed.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tok, base_lm = load_backbone(args.base_model, device)
    reader = load_reader(Path(args.ckpt), base_lm, device)
    wrapper = MistralPFNWrapper(base_lm, reader, tok, device)

    results = run_benchmark(
        wrapper,
        device,
        batch_sizes=[int(b) for b in args.batch_sizes.split(",") if b.strip()],
        prompt_len=args.prompt_len,
        gen_len=args.gen_len,
        support_rows=args.support_rows,
        n_passages=args.n_passages,
        passage_len=args.passage_len,
        lmbda=args.lmbda,
        repeats=args.repeats,
    )

    wrapper.close()
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
