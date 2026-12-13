"""
Extract per-backbone hidden-state stores for Memory-PFN-Universe
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_prep.multi_llm.store import MODEL_REGISTRY, NEIGHBORS_PER_BLOCK, SELF_MASK_RADIUS, normalized_backbone_weights
from memory_pfn.layers import rms_normalize_last
from memory_pfn.paths import data_dir, ensure_dir

OOD_SPECS: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("pg19", "deepmind/pg19", "", "test", "text"),
    ("arxiv", "ccdv/arxiv-summarization", "document", "test", "article"),
    ("pubmed", "ccdv/pubmed-summarization", "document", "test", "article"),
)

OOD_CTX_TOKENS = 2048
OOD_QUERY_TOKENS = 512
OOD_DOCS_PER_DOMAIN = 48
OOD_MIN_DOCS = 8

WT_BLOCK = 512
WT_STORE_BLOCKS = 2048


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--kind", type=str, default="train", choices=("train", "eval"))
    p.add_argument("--models", type=str, default="mistral,llama2,yi15",
                   help=f"comma-separated keys from MODEL_REGISTRY ({','.join(MODEL_REGISTRY)})")
    p.add_argument("--out", type=str, default=None,
                   help="store root (default: $PFN_DATA_DIR/multi_llm)")
    p.add_argument("--wiki_dir", type=str, default=None,
                   help="Wikipedia parquet directory for the train stores "
                        "(default: $PFN_DATA_DIR/wikipedia_en)")
    p.add_argument("--n_blocks", type=int, default=16000, help="train blocks per backbone")
    p.add_argument("--block_size", type=int, default=1024)
    p.add_argument("--max_articles", type=int, default=90000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def load_wiki_texts(wiki_dir: Path, max_articles: int) -> List[str]:
    pq_files = sorted(wiki_dir.rglob("*.parquet"))
    texts: List[str] = []
    if pq_files:
        import pyarrow.parquet as pq

        for pf in pq_files:
            tbl = pq.read_table(pf, columns=["title", "text"])
            for t, b in zip(tbl["title"].to_pylist(), tbl["text"].to_pylist()):
                if b and len(b) > 400:
                    texts.append(f"{t}\n\n{b}")
                if len(texts) >= max_articles:
                    return texts
        return texts

    print(f"[wiki] no parquet shards under {wiki_dir}; falling back to WikiText-103", flush=True)
    ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    buf: List[str] = []
    for ex in ds:
        if ex["text"].strip():
            buf.append(ex["text"])
        if len(buf) >= 20:
            texts.append("\n".join(buf))
            buf = []
        if len(texts) >= max_articles:
            break
    return texts


def load_backbone(model_key: str, device: torch.device):
    info = MODEL_REGISTRY[model_key]
    hf_id = str(info["hf_id"])
    print(f"[{model_key}] loading {hf_id} on {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16).to(device).eval()

    captured = {}

    def _hook(mod, inp, out):
        captured["h"] = inp[0]

    handle = lm.model.layers[-1].mlp.register_forward_hook(_hook)
    return tok, lm, captured, handle, hf_id, int(info["dim"])


def save_backbone_weights(lm, out_dir: Path) -> Tuple[int, float]:
    emb_w = lm.model.embed_tokens.weight.detach().float().cpu()
    lm_w = lm.lm_head.weight.detach().float().cpu()
    payload = normalized_backbone_weights(emb_w, lm_w)
    torch.save(payload, out_dir / "weights.pt")
    return int(payload["vocab"]), float(payload["lm_rms"])


@torch.no_grad()
def build_train_store(args, model_key: str, out_root: Path, device: torch.device) -> None:
    out_dir = out_root / f"train_{model_key}"
    done_flag = out_dir / "DONE.json"
    if done_flag.exists():
        print(f"[{model_key}] train store already complete at {out_dir}", flush=True)
        return
    ensure_dir(out_dir)

    tok, lm, captured, handle, hf_id, D = load_backbone(model_key, device)
    vocab, lm_rms = save_backbone_weights(lm, out_dir)
    print(f"[{model_key}] wrote weights.pt (V={vocab}, D={D}, lm_rms={lm_rms:.5f})", flush=True)

    n_blocks, block_size = args.n_blocks, args.block_size
    wiki_dir = Path(args.wiki_dir) if args.wiki_dir else data_dir("wikipedia_en")
    print(f"[{model_key}] tokenizing Wikipedia into {n_blocks} blocks of {block_size}", flush=True)
    texts = load_wiki_texts(wiki_dir, args.max_articles)
    need_toks = n_blocks * block_size
    buf_ids: List[int] = []
    eos = tok.eos_token_id
    for t in texts:
        buf_ids.extend(tok.encode(t, add_special_tokens=False))
        buf_ids.append(eos)
        if len(buf_ids) >= need_toks:
            break
    assert len(buf_ids) >= need_toks, f"only {len(buf_ids):,} tokens available, need {need_toks:,}"
    all_ids = np.asarray(buf_ids[:need_toks], dtype=np.int32).reshape(n_blocks, block_size)
    del buf_ids, texts

    h_mm = np.memmap(out_dir / "h.fp16", dtype=np.float16, mode="w+", shape=(n_blocks, block_size, D))
    id_mm = np.memmap(out_dir / "ids.int32", dtype=np.int32, mode="w+", shape=(n_blocks, block_size))
    lp_mm = np.memmap(out_dir / "base_lp.fp16", dtype=np.float16, mode="w+", shape=(n_blocks, block_size))
    id_mm[:] = all_ids
    block_means = np.zeros((n_blocks, D), dtype=np.float32)

    t0 = time.perf_counter()
    h_rms_acc: List[float] = []
    for s in range(0, n_blocks, args.batch_size):
        e = min(n_blocks, s + args.batch_size)
        x = torch.from_numpy(all_ids[s:e].astype(np.int64)).to(device)
        out = lm(input_ids=x, use_cache=False)
        h = captured["h"]
        lp_true = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1).gather(
            -1, x[:, 1:].unsqueeze(-1)
        ).squeeze(-1)
        lp_pad = torch.cat([lp_true, torch.zeros((e - s, 1), device=device)], dim=1)

        h_mm[s:e] = h.to(torch.float16).cpu().numpy()
        lp_mm[s:e] = lp_pad.to(torch.float16).cpu().numpy()
        block_means[s:e] = F.normalize(rms_normalize_last(h).float().mean(dim=1), p=2, dim=-1).cpu().numpy()
        if s < 200:
            h_rms_acc.append(float(torch.sqrt(h.float().pow(2).mean()).item()))
        if (s // args.batch_size + 1) % 100 == 0 or e == n_blocks:
            dt = time.perf_counter() - t0
            print(
                f"  [{model_key}] {e}/{n_blocks} blocks ({e * block_size / 1e6:.2f}M tok) | "
                f"{e * block_size / max(dt, 1e-6):,.0f} tok/s ({dt / 60:.1f}m)",
                flush=True,
            )

    handle.remove()
    h_mm.flush()
    id_mm.flush()
    lp_mm.flush()

    print(f"[{model_key}] building exact top-{NEIGHBORS_PER_BLOCK} block neighbour index", flush=True)
    m_gpu = torch.from_numpy(block_means).to(device=device, dtype=torch.float16)
    nbrs = np.zeros((n_blocks, NEIGHBORS_PER_BLOCK), dtype=np.int32)
    for s in range(0, n_blocks, 1024):
        e = min(n_blocks, s + 1024)
        sims = torch.matmul(m_gpu[s:e], m_gpu.t()).float()
        for i in range(s, e):
            lo, hi = max(0, i - SELF_MASK_RADIUS), min(n_blocks, i + SELF_MASK_RADIUS + 1)
            sims[i - s, lo:hi] = -1e9
        nbrs[s:e] = torch.topk(sims, k=NEIGHBORS_PER_BLOCK, dim=-1).indices.cpu().numpy().astype(np.int32)
    np.save(out_dir / "nbrs_top16.npy", nbrs)

    meta = {
        "model_key": model_key,
        "hf_id": hf_id,
        "n_blocks": n_blocks,
        "block_size": block_size,
        "dim": D,
        "vocab": vocab,
        "h_rms": round(float(np.mean(h_rms_acc)), 4) if h_rms_acc else None,
        "lm_rms": round(lm_rms, 6),
    }
    done_flag.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{model_key}] train store done: {meta}", flush=True)


@torch.no_grad()
def build_eval_store(args, model_key: str, out_root: Path, device: torch.device) -> None:
    out_dir = out_root / f"eval_{model_key}"
    done_flag = out_dir / "DONE.json"
    if done_flag.exists():
        print(f"[{model_key}] eval store already complete at {out_dir}", flush=True)
        return
    ensure_dir(out_dir)

    tok, lm, captured, handle, hf_id, D = load_backbone(model_key, device)
    vocab, _ = save_backbone_weights(lm, out_dir)

    def run_blocks(ids_2d: np.ndarray, bs: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N, L = ids_2d.shape
        H = np.zeros((N, L, D), dtype=np.float16)
        LP = np.zeros((N, L), dtype=np.float16)
        BM = np.zeros((N, D), dtype=np.float32)
        for s in range(0, N, bs):
            e = min(N, s + bs)
            x = torch.from_numpy(ids_2d[s:e].astype(np.int64)).to(device)
            out = lm(input_ids=x, use_cache=False)
            h = captured["h"]
            lp_true = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1).gather(
                -1, x[:, 1:].unsqueeze(-1)
            ).squeeze(-1)
            LP[s:e] = torch.cat([lp_true, torch.zeros((e - s, 1), device=device)], dim=1).to(
                torch.float16
            ).cpu().numpy()
            H[s:e] = h.to(torch.float16).cpu().numpy()
            BM[s:e] = F.normalize(rms_normalize_last(h).float().mean(dim=1), p=2, dim=-1).cpu().numpy()
        return H, LP, BM

    wt_tr = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    wt_te = datasets.load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    tr_ids: List[int] = []
    for ex in wt_tr:
        if ex["text"].strip():
            tr_ids.extend(tok.encode(ex["text"] + "\n", add_special_tokens=False))
        if len(tr_ids) >= WT_STORE_BLOCKS * WT_BLOCK:
            break
    te_ids: List[int] = []
    for ex in wt_te:
        if ex["text"].strip():
            te_ids.extend(tok.encode(ex["text"] + "\n", add_special_tokens=False))

    n_te = len(te_ids) // WT_BLOCK
    tr_arr = np.asarray(tr_ids[: WT_STORE_BLOCKS * WT_BLOCK], dtype=np.int32).reshape(WT_STORE_BLOCKS, WT_BLOCK)
    te_arr = np.asarray(te_ids[: n_te * WT_BLOCK], dtype=np.int32).reshape(n_te, WT_BLOCK)
    print(f"  [{model_key}] WikiText-103 store {tr_arr.shape} and test {te_arr.shape}", flush=True)
    tr_H, _, tr_BM = run_blocks(tr_arr, bs=args.batch_size)
    te_H, te_LP, te_BM = run_blocks(te_arr, bs=args.batch_size)

    tr_gpu = torch.from_numpy(tr_BM).to(device=device, dtype=torch.float16)
    te_gpu = torch.from_numpy(te_BM).to(device=device, dtype=torch.float16)
    q_gpu = torch.cat([te_gpu[:1], te_gpu[:-1]], dim=0)
    wt_nbrs = (
        torch.topk(torch.matmul(q_gpu, tr_gpu.t()).float(), k=NEIGHBORS_PER_BLOCK, dim=-1)
        .indices.cpu().numpy().astype(np.int32)
    )
    np.save(out_dir / "wt_store_H.npy", tr_H)
    np.save(out_dir / "wt_store_ids.npy", tr_arr)
    np.save(out_dir / "wt_test_H.npy", te_H)
    np.save(out_dir / "wt_test_ids.npy", te_arr)
    np.save(out_dir / "wt_test_lp.npy", te_LP)
    np.save(out_dir / "wt_test_nbrs.npy", wt_nbrs)
    del tr_H, tr_BM, te_H, te_LP, te_BM

    doc_len = OOD_CTX_TOKENS + OOD_QUERY_TOKENS
    for oname, ds_id, cfg, split, col in OOD_SPECS:
        try:
            ds = (
                datasets.load_dataset(ds_id, cfg, split=split, streaming=True)
                if cfg
                else datasets.load_dataset(ds_id, split=split, streaming=True)
            )
            docs: List[List[int]] = []
            for ex in ds:
                txt = str(ex.get(col, ""))
                if len(txt) < 12000:
                    continue
                ids = tok.encode(txt[:24000], add_special_tokens=False)
                if len(ids) >= doc_len:
                    docs.append(ids[:doc_len])
                if len(docs) >= OOD_DOCS_PER_DOMAIN:
                    break
            if len(docs) >= OOD_MIN_DOCS:
                arr = np.asarray(docs, dtype=np.int32)
                H_o, LP_o, _ = run_blocks(arr, bs=4)
                np.save(out_dir / f"ood_{oname}_H.npy", H_o)
                np.save(out_dir / f"ood_{oname}_ids.npy", arr)
                np.save(out_dir / f"ood_{oname}_lp.npy", LP_o)
                print(f"  [{model_key}] OOD {oname}: {arr.shape}", flush=True)
            else:
                print(f"  [{model_key}] OOD {oname} skipped (only {len(docs)} long documents)", flush=True)
        except Exception as e:  # noqa: BLE001 - a missing OOD corpus must not abort the store
            print(f"  [{model_key}] OOD {oname} skipped ({type(e).__name__}: {e})", flush=True)

    handle.remove()
    done_flag.write_text(
        json.dumps(
            {"model_key": model_key, "hf_id": hf_id, "dim": D, "vocab": vocab, "wt_test_blocks": int(n_te)},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[{model_key}] eval store done", flush=True)


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_root = ensure_dir(Path(args.out) if args.out else data_dir("multi_llm"))
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    for k in keys:
        if k not in MODEL_REGISTRY:
            raise ValueError(f"unknown model key {k!r}; known keys: {', '.join(MODEL_REGISTRY)}")
    for k in keys:
        if args.kind == "train":
            build_train_store(args, k, out_root, device)
        else:
            build_eval_store(args, k, out_root, device)


if __name__ == "__main__":
    main()
