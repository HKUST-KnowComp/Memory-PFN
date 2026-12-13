"""
Extract the base model's per-token surprisal over the WikiText-103 datastore
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_prep.gpt2large_wt103.extract_hidden_states import load_wikitext103_texts, tokenize_into_blocks
from memory_pfn.paths import data_dir


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--out", type=str, default=None, help="datastore directory (default: $PFN_DATA_DIR/gpt2large_wt103)")
    p.add_argument("--raw_dir", type=str, default=None,
                   help="raw WikiText-103 text cache (default: $PFN_DATA_DIR/wikitext103_raw)")
    p.add_argument("--model_name", type=str, default=None,
                   help="backbone id; defaults to `model_name` recorded in the datastore meta.json")
    p.add_argument("--block_size", type=int, default=None,
                   help="block size; defaults to `block_size` recorded in the datastore meta.json")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out) if args.out else data_dir("gpt2large_wt103")
    raw_dir = Path(args.raw_dir) if args.raw_dir else data_dir("wikitext103_raw")

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    model_name = args.model_name or str(meta["model_name"])
    block_size = args.block_size or int(meta["block_size"])

    tok = AutoTokenizer.from_pretrained(model_name)
    lm = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
    texts = load_wikitext103_texts(raw_dir)
    train_blocks = tokenize_into_blocks(tok, texts["train"], block_size=block_size)

    n_b, T = train_blocks.shape
    total = n_b * (T - 1)
    expected = int(meta["contig_tokens"])
    assert total == expected, f"token count {total:,} does not match meta.json contig_tokens {expected:,}"
    print(f"[surprisal] {total:,} tokens over {n_b:,} blocks on {device}", flush=True)

    surp_mm = np.memmap(out_dir / "contig_surp.f16.mmap", mode="w+", dtype=np.float16, shape=(total,))
    off = 0
    for s in range(0, n_b, args.batch_size):
        b = train_blocks[s : s + args.batch_size].to(device, non_blocking=True)
        y = b[:, 1:].reshape(-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = lm(input_ids=b, use_cache=False).logits[:, :-1, :]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y, reduction="none")
        take = y.shape[0]
        surp_mm[off : off + take] = nll.to(torch.float16).cpu().numpy()
        off += take
        if (s // args.batch_size) % 400 == 0 or off >= total:
            dt = max(1e-3, time.time() - t0)
            print(
                f"  [surprisal] {off:,}/{total:,} ({100.0 * off / total:.1f}%) | "
                f"{off / dt / 1e3:.1f}k tok/s | {dt / 60:.1f} min",
                flush=True,
            )

    surp_mm.flush()
    print(f"[surprisal] done in {(time.time() - t0) / 60:.1f} min -> {out_dir / 'contig_surp.f16.mmap'}", flush=True)


if __name__ == "__main__":
    main()
