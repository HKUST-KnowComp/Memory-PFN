"""
Build the WikiText-103 datastore for Memory-PFN on GPT2-large (paper Section 5.1).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from memory_pfn.hooks import MLPInputCapturer
from memory_pfn.paths import data_dir, ensure_dir

COMPACT_ARTIFACTS = ("meta.json", "base_weights.pt", "valid_split.pt", "test_split.pt")

SPLIT_FILES = {"train": "train.txt", "validation": "valid.txt", "test": "test.txt"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--model_name", type=str, default="Rubin-Wei/gpt2-large-finetuned-wikitext103",
                   help="HuggingFace id (or local path) of the WikiText-103-finetuned GPT2-large")
    p.add_argument("--layer_idx", type=int, default=35, help="0-indexed block whose MLP input is hooked")
    p.add_argument("--block_size", type=int, default=512)
    p.add_argument("--chunk_len", type=int, default=256, help="retrieval chunk length recorded in meta.json")
    p.add_argument("--out", type=str, default=None, help="datastore directory (default: $PFN_DATA_DIR/gpt2large_wt103)")
    p.add_argument("--raw_dir", type=str, default=None,
                   help="raw WikiText-103 text cache (default: $PFN_DATA_DIR/wikitext103_raw)")
    p.add_argument("--mirror", type=str, default=None,
                   help="optional durable directory the compact artifacts are copied to")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def load_wikitext103_texts(raw_cache_dir: Path) -> Dict[str, List[str]]:
    ensure_dir(raw_cache_dir)
    split_paths = {k: raw_cache_dir / v for k, v in SPLIT_FILES.items()}
    if all(p.exists() and p.stat().st_size > 100_000 for p in split_paths.values()):
        print(f"[data] reusing cached raw WikiText-103 in {raw_cache_dir}", flush=True)
        return {k: [p.read_text(encoding="utf-8")] for k, p in split_paths.items()}

    try:
        from datasets import load_dataset

        print("[data] loading Salesforce/wikitext (wikitext-103-raw-v1) via datasets...", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
        out: Dict[str, List[str]] = {}
        for split in SPLIT_FILES:
            full_text = "".join(t for t in ds[split]["text"] if t)
            split_paths[split].write_text(full_text, encoding="utf-8")
            out[split] = [full_text]
            print(f"  cached {split}: {len(full_text):,} chars", flush=True)
        return out
    except Exception as e:  # noqa: BLE001 - fall back to a plain HTTPS download
        print(f"[data] datasets failed ({type(e).__name__}: {e}); falling back to parquet download", flush=True)

    import urllib.request

    import pyarrow.parquet as pq

    base_url = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1"
    parquet_map = {
        "train": ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
        "validation": ["validation-00000-of-00001.parquet"],
        "test": ["test-00000-of-00001.parquet"],
    }
    out = {}
    for split, fnames in parquet_map.items():
        texts: List[str] = []
        for fn in fnames:
            local_pq = raw_cache_dir / fn
            if not local_pq.exists() or local_pq.stat().st_size < 10_000:
                urllib.request.urlretrieve(f"{base_url}/{fn}", local_pq)
            table = pq.read_table(local_pq, columns=["text"])
            texts.extend(t for t in table["text"].to_pylist() if t)
        full_text = "".join(texts)
        split_paths[split].write_text(full_text, encoding="utf-8")
        out[split] = [full_text]
        print(f"  cached {split}: {len(full_text):,} chars", flush=True)
    return out


def tokenize_into_blocks(tokenizer, texts: List[str], block_size: int = 512) -> torch.Tensor:
    full_text = "".join(texts)
    all_ids: List[int] = []
    for start in range(0, len(full_text), 200_000):
        all_ids.extend(tokenizer.encode(full_text[start : start + 200_000], add_special_tokens=False))

    n_blocks = len(all_ids) // block_size
    return torch.tensor(all_ids[: n_blocks * block_size], dtype=torch.long).view(n_blocks, block_size)


@torch.no_grad()
def extract_eval_split(
    base_lm: nn.Module,
    capturer: MLPInputCapturer,
    blocks: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, torch.Tensor]:
    base_lm.eval()
    n_blocks, T = blocks.shape
    total_tokens = n_blocks * (T - 1)
    d_model = int(base_lm.config.n_embd)

    keys = torch.empty((total_tokens, d_model), dtype=torch.float16)
    vals = torch.empty((total_tokens,), dtype=torch.int32)
    tgt_lp = torch.empty((total_tokens,), dtype=torch.float32)
    entropy = torch.empty((total_tokens,), dtype=torch.float16)
    pmax = torch.empty((total_tokens,), dtype=torch.float16)

    offset = 0
    for s in range(0, n_blocks, batch_size):
        batch = blocks[s : s + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = base_lm(input_ids=batch, use_cache=False)

        assert capturer.captured is not None
        h = capturer.captured[:, :-1, :].reshape(-1, d_model)
        y = batch[:, 1:].reshape(-1)
        logp = F.log_softmax(out.logits[:, :-1, :].reshape(-1, out.logits.size(-1)).float(), dim=-1)
        probs = torch.exp(logp)

        take = h.shape[0]
        keys[offset : offset + take] = h.to(torch.float16).cpu()
        vals[offset : offset + take] = y.to(torch.int32).cpu()
        tgt_lp[offset : offset + take] = logp.gather(1, y.unsqueeze(1)).squeeze(1).cpu()
        entropy[offset : offset + take] = (-(probs * logp).sum(dim=-1)).to(torch.float16).cpu()
        pmax[offset : offset + take] = probs.max(dim=-1).values.to(torch.float16).cpu()
        offset += take

    return {
        "keys": keys,
        "vals": vals,
        "base_target_logp": tgt_lp,
        "base_entropy": entropy,
        "base_pmax": pmax,
        "base_ppl": math.exp(-tgt_lp.mean().item()),
    }


@torch.no_grad()
def main():
    args = parse_args()
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_dir = ensure_dir(Path(args.out) if args.out else data_dir("gpt2large_wt103"))
    raw_dir = Path(args.raw_dir) if args.raw_dir else data_dir("wikitext103_raw")

    print(f"[store] loading {args.model_name} on {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_name)
    base_lm = AutoModelForCausalLM.from_pretrained(args.model_name).to(device).eval()
    D = int(base_lm.config.n_embd)
    V = int(base_lm.config.vocab_size)
    capturer = MLPInputCapturer(base_lm, layer_idx=args.layer_idx)
    print(f"[store] hooked block {capturer.resolved_layer_idx} MLP input (D={D}, V={V})", flush=True)

    texts = load_wikitext103_texts(raw_dir)
    train_blocks = tokenize_into_blocks(tok, texts["train"], block_size=args.block_size)
    valid_blocks = tokenize_into_blocks(tok, texts["validation"], block_size=args.block_size)
    test_blocks = tokenize_into_blocks(tok, texts["test"], block_size=args.block_size)

    block_tokens = args.block_size - 1
    n_tr_blocks = int(train_blocks.shape[0])
    total_tr_tok = n_tr_blocks * block_tokens
    n_chunks = total_tr_tok // args.chunk_len
    print(
        f"[store] train={n_tr_blocks:,} blocks ({total_tr_tok:,} tokens, {n_chunks:,} chunks of "
        f"{args.chunk_len}) | valid={valid_blocks.shape[0]} | test={test_blocks.shape[0]}",
        flush=True,
    )

    wte = base_lm.get_input_embeddings().weight.detach().float().cpu()
    lm_head = base_lm.get_output_embeddings().weight.detach().float().cpu()
    torch.save({"wte": wte, "lm_head": lm_head}, out_dir / "base_weights.pt")

    val_out = extract_eval_split(base_lm, capturer, valid_blocks, device, batch_size=args.eval_batch_size)
    tst_out = extract_eval_split(base_lm, capturer, test_blocks, device, batch_size=args.eval_batch_size)
    print(f"[store] base PPL: valid={val_out['base_ppl']:.3f} test={tst_out['base_ppl']:.3f}", flush=True)
    torch.save(val_out, out_dir / "valid_split.pt")
    torch.save(tst_out, out_dir / "test_split.pt")

    keys_mm = np.memmap(out_dir / "contig_keys.f16.mmap", mode="w+", dtype=np.float16, shape=(total_tr_tok, D))
    vals_mm = np.memmap(out_dir / "contig_vals.i32.mmap", mode="w+", dtype=np.int32, shape=(total_tr_tok,))

    t_ext = time.time()
    off = 0
    for s in range(0, n_tr_blocks, args.batch_size):
        batch = train_blocks[s : s + args.batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = base_lm(input_ids=batch, use_cache=False)
        assert capturer.captured is not None
        h = capturer.captured[:, :-1, :].reshape(-1, D).to(torch.float16).cpu().numpy()
        y = batch[:, 1:].reshape(-1).to(torch.int32).cpu().numpy()
        take = y.shape[0]
        keys_mm[off : off + take] = h
        vals_mm[off : off + take] = y
        off += take
        if (s // args.batch_size) % 300 == 0 or off >= total_tr_tok:
            dt = max(1e-3, time.time() - t_ext)
            print(
                f"  [extract] {off:,}/{total_tr_tok:,} ({100.0 * off / total_tr_tok:.1f}%) | "
                f"{off / dt / 1e3:.1f}k tok/s | {dt / 60:.1f} min",
                flush=True,
            )
    keys_mm.flush()
    vals_mm.flush()
    capturer.close()

    meta = {
        "tag": f"wt103_gpt2large_L{capturer.resolved_layer_idx}",
        "model_name": args.model_name,
        "layer_idx": capturer.resolved_layer_idx,
        "d_model": D,
        "vocab_size": V,
        "block_size": args.block_size,
        "contig_tokens": total_tr_tok,
        "n_tr_blocks": n_tr_blocks,
        "n_chunks": n_chunks,
        "chunk_len": args.chunk_len,
        "base_valid_ppl": float(val_out["base_ppl"]),
        "base_test_ppl": float(tst_out["base_ppl"]),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.mirror:
        mirror = ensure_dir(Path(args.mirror))
        for fname in COMPACT_ARTIFACTS:
            src = out_dir / fname
            if src.exists():
                shutil.copy2(src, mirror / fname)
        print(f"[store] mirrored compact artifacts to {mirror}", flush=True)

    print(f"[store] done in {(time.time() - t0) / 60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
