"""
Download the pre-tokenized English Wikipedia corpus and build its BM25 index
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import datasets
import numpy as np
from huggingface_hub import HfApi, snapshot_download

from memory_pfn.paths import data_dir, ensure_dir

HF_CORPUS_ID = "Rubin-Wei/enwiki-dec2021-preprocessed-mistral"

VOCAB_SIZE = 32768

BM25_K1 = 1.2
BM25_B = 0.75


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--raw_dir", type=str, default=None,
                   help="download target for the raw arrow shards (default: $PFN_DATA_DIR/enwiki_raw)")
    p.add_argument("--out", type=str, default=None,
                   help="index output directory (default: $PFN_DATA_DIR/enwiki_index)")
    p.add_argument("--chunk_len", type=int, default=512)
    p.add_argument("--train_stride", type=int, default=1,
                   help="1 keeps every train shard (full corpus); 2 keeps half, and so on")
    p.add_argument("--dl_workers", type=int, default=16)
    p.add_argument("--cpu_workers", type=int, default=64)
    p.add_argument("--df_sample_chunks", type=int, default=200_000,
                   help="chunks sampled to estimate document frequency")
    p.add_argument("--n_stopwords", type=int, default=80,
                   help="most frequent token ids whose IDF is zeroed")
    return p.parse_args()


def _extract_shard_chunks(task: Tuple[str, int]) -> Tuple[np.ndarray, int]:
    fpath, chunk_len = task
    ds = datasets.Dataset.from_file(fpath)
    tbl = ds.data
    chunks: List[List[int]] = []
    buf: List[int] = []
    for row_ids, row_lbl in zip(tbl["input_ids"].to_pylist(), tbl["labels"].to_pylist()):
        act = [t for t, l in zip(row_ids, row_lbl) if l != -100]
        if not act:
            continue
        buf.extend(act)
        while len(buf) >= chunk_len:
            chunks.append(buf[:chunk_len])
            buf = buf[chunk_len:]
    if not chunks:
        return np.empty((0, chunk_len), dtype=np.uint16), 0
    arr = np.asarray(chunks, dtype=np.uint16)
    return arr, int(arr.shape[0])


def _build_bm25_block(task: Tuple[np.ndarray, np.ndarray, float, float]):
    tok_slice, idf, k1, b = task
    n, _ = tok_slice.shape
    lens = np.empty(n, dtype=np.int32)
    idx_list: List[np.ndarray] = []
    val_list: List[np.ndarray] = []
    norm_denom = k1 * (1.0 - b + b * 1.0)
    for i in range(n):
        uniq, cnts = np.unique(tok_slice[i], return_counts=True)
        w = idf[uniq]
        keep = w > 0.0
        uniq, cnts, w = uniq[keep], cnts[keep].astype(np.float32), w[keep]
        bm25 = w * (cnts * (k1 + 1.0)) / (cnts + norm_denom)
        lens[i] = len(uniq)
        idx_list.append(uniq.astype(np.int32))
        val_list.append(bm25.astype(np.float16))
    return (
        lens,
        np.concatenate(idx_list) if idx_list else np.empty(0, dtype=np.int32),
        np.concatenate(val_list) if val_list else np.empty(0, dtype=np.float16),
    )


def main():
    args = parse_args()
    t0 = time.time()
    raw_dir = ensure_dir(Path(args.raw_dir) if args.raw_dir else data_dir("enwiki_raw"))
    out_dir = ensure_dir(Path(args.out) if args.out else data_dir("enwiki_index"))

    api = HfApi()
    info = api.repo_info(HF_CORPUS_ID, repo_type="dataset")
    all_train = sorted(
        s.rfilename for s in info.siblings
        if s.rfilename.startswith("train/") and s.rfilename.endswith(".arrow")
    )
    all_test = sorted(
        s.rfilename for s in info.siblings
        if s.rfilename.startswith("test/") and s.rfilename.endswith(".arrow")
    )
    sel_train = all_train[:: args.train_stride]
    print(
        f"[wiki] downloading {len(all_test)} test shards + {len(sel_train)}/{len(all_train)} train shards "
        f"(stride={args.train_stride})",
        flush=True,
    )
    snapshot_download(
        HF_CORPUS_ID,
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=list(all_test) + list(sel_train) + ["dstore_summary.json"],
        max_workers=args.dl_workers,
    )
    print(f"[wiki] download complete in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    train_paths = [str(raw_dir / f) for f in sel_train]
    print(f"[wiki] packing {args.chunk_len}-token chunks from {len(train_paths)} shards", flush=True)
    chunk_arrays: List[np.ndarray] = []
    total_chunks = 0
    with ProcessPoolExecutor(max_workers=args.cpu_workers) as ex:
        tasks = [(p, args.chunk_len) for p in train_paths]
        for i, (arr, cnt) in enumerate(ex.map(_extract_shard_chunks, tasks, chunksize=8)):
            if cnt > 0:
                chunk_arrays.append(arr)
                total_chunks += cnt
            if (i + 1) % 500 == 0 or (i + 1) == len(train_paths):
                print(
                    f"  parsed {i + 1}/{len(train_paths)} shards -> {total_chunks:,} chunks "
                    f"({total_chunks * args.chunk_len / 1e9:.2f}B tokens) [{time.time() - t1:.1f}s]",
                    flush=True,
                )

    tok_mm_path = out_dir / "chunks_u16.mmap"
    mm = np.memmap(tok_mm_path, mode="w+", dtype=np.uint16, shape=(total_chunks, args.chunk_len))
    pos = 0
    for arr in chunk_arrays:
        mm[pos : pos + arr.shape[0]] = arr
        pos += arr.shape[0]
    mm.flush()
    del chunk_arrays
    print(
        f"[wiki] wrote {tok_mm_path} ({total_chunks:,} x {args.chunk_len} = "
        f"{total_chunks * args.chunk_len / 1e9:.3f}B tokens) in {time.time() - t1:.1f}s",
        flush=True,
    )

    t2 = time.time()
    sample_step = max(1, total_chunks // max(1, args.df_sample_chunks))
    sub = np.array(mm[::sample_step], copy=True)
    df = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for row in sub:
        df[np.unique(row)] += 1
    n_sub = sub.shape[0]
    idf = np.log((n_sub - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
    idf[np.argsort(df)[-args.n_stopwords :]] = 0.0
    idf[:3] = 0.0
    np.save(out_dir / "idf_f32.npy", idf)
    print(f"[wiki] BM25 IDF ready in {time.time() - t2:.1f}s", flush=True)

    t3 = time.time()
    block_sz = 100_000
    tasks = [
        (np.array(mm[s : min(total_chunks, s + block_sz)], copy=True), idf, BM25_K1, BM25_B)
        for s in range(0, total_chunks, block_sz)
    ]
    lens_all, idx_all, val_all = [], [], []
    with ProcessPoolExecutor(max_workers=min(args.cpu_workers, len(tasks))) as ex:
        for i, (ln, ix, vl) in enumerate(ex.map(_build_bm25_block, tasks)):
            lens_all.append(ln)
            idx_all.append(ix)
            val_all.append(vl)
            if (i + 1) % 20 == 0 or (i + 1) == len(tasks):
                print(f"  indexed {i + 1}/{len(tasks)} blocks [{time.time() - t3:.1f}s]", flush=True)

    indptr = np.zeros(total_chunks + 1, dtype=np.int64)
    np.cumsum(np.concatenate(lens_all), out=indptr[1:])
    indices = np.concatenate(idx_all)
    data = np.concatenate(val_all)

    np.save(out_dir / "bm25_indptr.npy", indptr)
    np.save(out_dir / "bm25_indices.npy", indices)
    np.save(out_dir / "bm25_data_f16.npy", data)
    meta = {
        "corpus": HF_CORPUS_ID,
        "n_chunks": total_chunks,
        "chunk_len": args.chunk_len,
        "total_tokens": total_chunks * args.chunk_len,
        "nnz": int(indices.size),
        "vocab_size": VOCAB_SIZE,
        "train_shards": len(sel_train),
        "train_stride": args.train_stride,
        "test_shards": len(all_test),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[wiki] done: {meta}", flush=True)


if __name__ == "__main__":
    main()
