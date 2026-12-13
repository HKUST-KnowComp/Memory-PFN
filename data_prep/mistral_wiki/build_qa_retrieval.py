"""
Retrieve Wikipedia passages for the open-domain QA benchmarks of paper Section 5.2.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from scipy import sparse
from transformers import AutoModel, AutoTokenizer

from memory_pfn.paths import data_dir, ensure_dir

HF_WIKI_ID = "wikimedia/wikipedia"
HF_WIKI_CONFIG = "20231101.en"

TASKS: Tuple[str, ...] = ("nq", "hotpotqa", "webqa", "triviaqa", "truthfulqa")
NO_RECALL_TASKS = {"truthfulqa"}

TOKEN_RE = re.compile(r"[a-z0-9]+")
ENTITY_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b")

BM25_K1 = 1.2
BM25_B = 0.75
TITLE_BOOST = 2.5

W_DENSE = 0.65
W_BM25 = 0.35

STOPWORDS = {
    "the", "of", "and", "in", "to", "a", "is", "was", "for", "on", "as", "with", "by", "at",
    "from", "that", "it", "an", "be", "are", "were", "this", "which", "or", "his", "her",
    "he", "she", "they", "their", "its", "has", "have", "had", "not", "but", "been", "also",
    "who", "what", "when", "where", "why", "how", "did", "does", "do", "can", "could", "would",
    "should", "into", "about", "after", "before", "between", "under", "over", "than", "then",
    "there", "these", "those", "such", "one", "two", "s", "t", "no", "yes", "all", "any",
    "more", "most", "other", "some", "out", "up", "so", "if", "we", "you", "i", "my", "our",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    p.add_argument("--stage", type=str, default="all", choices=("bm25", "rerank", "all"))
    p.add_argument("--wiki_dir", type=str, default=None,
                   help="Wikipedia parquet download target (default: $PFN_DATA_DIR/wikipedia_en)")
    p.add_argument("--qa_root", type=str, default=None,
                   help="root of the QA benchmark files (default: $PFN_DATA_DIR/qa_benchmarks)")
    p.add_argument("--bm25_out", type=str, default=None,
                   help="stage-1 output (default: $PFN_DATA_DIR/qa_retrieved_wiki_bm25)")
    p.add_argument("--out", type=str, default=None,
                   help="stage-2 output consumed by the QA evaluation (default: $PFN_DATA_DIR/qa_retrieved_wiki)")
    p.add_argument("--tasks", type=str, default=",".join(TASKS))
    p.add_argument("--words_per_chunk", type=int, default=180, help="~256 Mistral tokens per passage")
    p.add_argument("--max_chunks_per_art", type=int, default=8)
    p.add_argument("--top_k", type=int, default=64)
    p.add_argument("--workers", type=int, default=41, help="one worker per Wikipedia parquet shard")
    p.add_argument("--emb_model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--max_per_title", type=int, default=2, help="per-article cap inside the leading 16 passages")
    p.add_argument("--mmr_lambda", type=float, default=0.80)
    p.add_argument("--hop2_task", type=str, default="hotpotqa",
                   help="task that gets the second retrieval hop; empty disables it")
    p.add_argument("--emb_batch", type=int, default=256)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def load_task_samples(task: str, data_root: Path, max_samples: Optional[int] = None) -> List[Dict]:
    import datasets

    if task == "nq":
        ds = datasets.load_dataset(str(data_root / "nq_open"), split="validation")
        out = []
        for ex in ds:
            ans = list(set(ex["answer"]))
            if ")" in ans:
                continue
            out.append({"question": ex["question"], "answers": ans})
    elif task == "hotpotqa":
        ds = datasets.load_dataset(
            "parquet",
            data_files=str(data_root / "hotpot_qa/distractor/validation-00000-of-00001.parquet"),
            split="train",
        )
        out = []
        for ex in ds:
            a = ex["answer"]
            out.append({"question": ex["question"], "answers": [a] if isinstance(a, str) else list(a)})
    elif task in ("webqa", "triviaqa"):
        out = []
        with open(data_root / task / "test.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                a = ex["answer"]
                out.append({"question": ex["question"], "answers": a if isinstance(a, list) else [a]})
    elif task == "truthfulqa":
        out = []
        with open(data_root / "TruthfulQA/TruthfulQA.csv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                out.append(
                    {
                        "question": row["Question"],
                        "answer_best": row["Best Answer"],
                        "answer_true": row["Correct Answers"],
                        "answer_false": row["Incorrect Answers"],
                    }
                )
    else:
        raise ValueError(f"unknown task: {task}")
    if max_samples is not None and max_samples > 0:
        out = out[:max_samples]
    return out


def tokenize_text(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) >= 2 and t not in STOPWORDS]


def build_query_matrix(questions: Sequence[str]) -> Tuple[Dict[str, int], sparse.csc_matrix]:
    q_toks_list = [tokenize_text(q) for q in questions]
    q_vocab: Dict[str, int] = {}
    for toks in q_toks_list:
        for t in toks:
            if t not in q_vocab:
                q_vocab[t] = len(q_vocab)

    q_rows, q_cols, q_vals = [], [], []
    for qi, toks in enumerate(q_toks_list):
        for t, c in Counter(toks).items():
            q_rows.append(q_vocab[t])
            q_cols.append(qi)
            q_vals.append(float(c))
    mat = sparse.csc_matrix(
        (
            np.asarray(q_vals, dtype=np.float32),
            (np.asarray(q_rows, dtype=np.int32), np.asarray(q_cols, dtype=np.int32)),
        ),
        shape=(len(q_vocab), len(questions)),
    )
    return q_vocab, mat


def _iter_passages(fpath: str, words_per_chunk: int, max_chunks: int):
    table = pq.read_table(fpath, columns=["title", "text"])
    for title, text in zip(table["title"].to_pylist(), table["text"].to_pylist()):
        if not text:
            continue
        words = text.split()
        if not words:
            continue
        n_c = min(max_chunks, max(1, (len(words) + words_per_chunk - 1) // words_per_chunk))
        for ci in range(n_c):
            chunk_w = words[ci * words_per_chunk : (ci + 1) * words_per_chunk]
            if len(chunk_w) < 15 and ci > 0:
                continue
            yield title, " ".join(chunk_w)


def _shard_df(task: Tuple[str, Dict[str, int], int, int]) -> Tuple[np.ndarray, int]:
    fpath, q_vocab, words_per_chunk, max_chunks = task
    df = np.zeros(len(q_vocab), dtype=np.int64)
    n_p = 0
    for title, chunk_txt in _iter_passages(fpath, words_per_chunk, max_chunks):
        t_set = {q_vocab[w] for w in tokenize_text(title) if w in q_vocab}
        b_set = {q_vocab[w] for w in tokenize_text(chunk_txt) if w in q_vocab}
        for tid in t_set | b_set:
            df[tid] += 1
        n_p += 1
    return df, n_p


def _score_shard(task: Tuple[str, Dict[str, int], np.ndarray, sparse.csc_matrix, int, int, int]):
    fpath, q_vocab, q_idf, q_mat_csc, words_per_chunk, max_chunks, top_k = task
    passages: List[Tuple[str, str]] = []
    indptr: List[int] = [0]
    indices: List[int] = []
    data: List[float] = []
    avgdl = float(words_per_chunk)

    for title, chunk_txt in _iter_passages(fpath, words_per_chunk, max_chunks):
        t_toks = [q_vocab[w] for w in tokenize_text(title) if w in q_vocab]
        b_toks = [q_vocab[w] for w in tokenize_text(chunk_txt) if w in q_vocab]
        if not b_toks and not t_toks:
            continue
        tf: Dict[int, float] = {}
        for tid in b_toks:
            tf[tid] = tf.get(tid, 0.0) + 1.0
        for tid in t_toks:
            tf[tid] = tf.get(tid, 0.0) + TITLE_BOOST
        dl = float(len(chunk_txt.split()))
        denom = BM25_K1 * (1.0 - BM25_B + BM25_B * dl / avgdl)
        for tid, c in tf.items():
            indices.append(tid)
            data.append(float(q_idf[tid]) * (c * (BM25_K1 + 1.0)) / (c + denom))
        indptr.append(len(indices))
        passages.append((title, chunk_txt))

    n_p = len(passages)
    n_q = q_mat_csc.shape[1]
    if n_p == 0:
        return [], 0

    p_csr = sparse.csr_matrix(
        (
            np.asarray(data, dtype=np.float32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int64),
        ),
        shape=(n_p, len(q_vocab)),
    )

    per_q_hits: List[List[Tuple[float, str, str]]] = [[] for _ in range(n_q)]
    keep_local = min(top_k, 24)
    for qs in range(0, n_q, 2048):
        qe = min(n_q, qs + 2048)
        scores = (p_csr @ q_mat_csc[:, qs:qe]).tocsc()
        for local_j in range(qe - qs):
            c_st, c_ed = scores.indptr[local_j], scores.indptr[local_j + 1]
            if c_ed == c_st:
                continue
            rows = scores.indices[c_st:c_ed]
            vals = scores.data[c_st:c_ed]
            if vals.size > keep_local:
                top_i = np.argpartition(vals, -keep_local)[-keep_local:]
                rows, vals = rows[top_i], vals[top_i]
            order = np.argsort(-vals)
            per_q_hits[qs + local_j] = [
                (float(vals[o]), passages[int(rows[o])][0], passages[int(rows[o])][1]) for o in order
            ]
    return per_q_hits, n_p


def bm25_retrieve(
    questions: List[str],
    shards: List[Path],
    words_per_chunk: int,
    max_chunks: int,
    top_k: int,
    workers: int,
) -> List[List[Tuple[float, str, str]]]:
    q_vocab, q_mat = build_query_matrix(questions)
    print(f"[bm25] {len(questions):,} questions | {len(q_vocab):,} unique query terms", flush=True)

    t1 = time.time()
    total_df = np.zeros(len(q_vocab), dtype=np.int64)
    total_passages = 0
    df_tasks = [(str(s), q_vocab, words_per_chunk, max_chunks) for s in shards]
    with ProcessPoolExecutor(max_workers=min(workers, len(shards))) as ex:
        for df_s, np_s in ex.map(_shard_df, df_tasks):
            total_df += df_s
            total_passages += np_s
    q_idf = np.clip(
        np.log((total_passages - total_df + 0.5) / (total_df + 0.5) + 1.0).astype(np.float32), 0.0, None
    )
    print(f"[bm25] corpus DF over {total_passages:,} passages in {time.time() - t1:.1f}s", flush=True)

    t2 = time.time()
    merged: List[List[Tuple[float, str, str]]] = [[] for _ in questions]
    score_tasks = [(str(s), q_vocab, q_idf, q_mat, words_per_chunk, max_chunks, top_k) for s in shards]
    with ProcessPoolExecutor(max_workers=min(workers, len(shards))) as ex:
        for si, (shard_hits, _) in enumerate(ex.map(_score_shard, score_tasks)):
            for qi in range(len(questions)):
                if shard_hits and shard_hits[qi]:
                    merged[qi].extend(shard_hits[qi])
            if (si + 1) % 10 == 0 or (si + 1) == len(shards):
                print(f"  scored shard {si + 1}/{len(shards)} [{time.time() - t2:.1f}s]", flush=True)
    return merged


def answer_recall(passages: Sequence[Dict], answers: Sequence[str], ks: Sequence[int]) -> Dict[int, int]:
    ans_low = [str(a).lower().strip() for a in answers if str(a).strip()]
    blobs = [f"{p['title']} {p['text']}".lower() for p in passages]
    return {k: int(any(a in " ".join(blobs[:k]) for a in ans_low)) for k in ks}


def run_stage_bm25(args, tasks: List[str]) -> None:
    t0 = time.time()
    wiki_dir = ensure_dir(Path(args.wiki_dir) if args.wiki_dir else data_dir("wikipedia_en"))
    out_dir = ensure_dir(Path(args.bm25_out) if args.bm25_out else data_dir("qa_retrieved_wiki_bm25"))
    qa_root = Path(args.qa_root) if args.qa_root else data_dir("qa_benchmarks")

    print(f"[bm25] downloading {HF_WIKI_ID} {HF_WIKI_CONFIG}", flush=True)
    snapshot_download(
        HF_WIKI_ID,
        repo_type="dataset",
        local_dir=str(wiki_dir),
        allow_patterns=[f"{HF_WIKI_CONFIG}/*.parquet"],
        max_workers=16,
    )
    shards = sorted((wiki_dir / HF_WIKI_CONFIG).glob("*.parquet"))
    print(f"[bm25] {len(shards)} parquet shards ready in {time.time() - t0:.1f}s", flush=True)

    task_ranges: Dict[str, Tuple[int, int]] = {}
    all_questions: List[str] = []
    samples_by_task: Dict[str, List[Dict]] = {}
    for task in tasks:
        samps = load_task_samples(task, qa_root)
        samples_by_task[task] = samps
        st = len(all_questions)
        all_questions.extend(s["question"] for s in samps)
        task_ranges[task] = (st, len(all_questions))
        print(f"  {task:12s}: {len(samps):5d} questions", flush=True)

    merged = bm25_retrieve(
        all_questions, shards, args.words_per_chunk, args.max_chunks_per_art, args.top_k, args.workers
    )

    summary: Dict[str, object] = {"top_k": args.top_k, "tasks": {}}
    for task in tasks:
        st, ed = task_ranges[task]
        samps = samples_by_task[task]
        out_path = out_dir / f"{task}_top{args.top_k}.jsonl"
        rec_ks = (5, 16, 32, 64)
        hits_at = {k: 0 for k in rec_ks}
        with open(out_path, "w", encoding="utf-8") as f:
            for local_i, qi in enumerate(range(st, ed)):
                hits = merged[qi]
                hits.sort(key=lambda x: -x[0])
                seen = set()
                dedup: List[Dict] = []
                for sc, ti, tx in hits:
                    key = (ti, tx[:80])
                    if key not in seen:
                        seen.add(key)
                        dedup.append({"score": round(sc, 3), "title": ti, "text": tx})
                    if len(dedup) >= args.top_k:
                        break
                f.write(
                    json.dumps({"idx": local_i, "question": all_questions[qi], "passages": dedup}, ensure_ascii=False)
                    + "\n"
                )
                if task not in NO_RECALL_TASKS:
                    r = answer_recall(dedup, samps[local_i]["answers"], rec_ks)
                    for k in rec_ks:
                        hits_at[k] += r[k]
        n_t = ed - st
        rec: Dict[str, object] = {"n": n_t}
        if task not in NO_RECALL_TASKS:
            rec.update({f"Recall@{k}": round(100.0 * hits_at[k] / n_t, 2) for k in rec_ks})
        summary["tasks"][task] = rec  # type: ignore[index]
        print(f"  [{task:12s}] {rec} -> {out_path}", flush=True)

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "retrieval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[bm25] done in {summary['elapsed_sec']}s", flush=True)


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    bs = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(bs, device=last_hidden_states.device), seq_lens]


@torch.no_grad()
def encode_texts(
    model,
    tokenizer,
    texts: List[str],
    device: torch.device,
    batch_size: int = 256,
    max_len: int = 256,
    emb_dim: int = 1024,
) -> np.ndarray:
    embs: List[np.ndarray] = []
    for s in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[s : s + batch_size], padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(**enc)
            v = last_token_pool(out.last_hidden_state, enc["attention_mask"])
            v = F.normalize(v.float(), p=2, dim=-1)
        embs.append(v.to(torch.float16).cpu().numpy())
    return np.concatenate(embs, axis=0) if embs else np.empty((0, emb_dim), dtype=np.float16)


def mmr_select(
    rel_scores: np.ndarray,
    p_embs: np.ndarray,
    titles: List[str],
    k_select: int = 64,
    max_per_title_top16: int = 2,
    mmr_lambda: float = 0.80,
) -> List[int]:
    n = len(rel_scores)
    if n <= 1:
        return list(range(n))
    sim_mat = p_embs.astype(np.float32) @ p_embs.astype(np.float32).T
    selected: List[int] = []
    used = np.zeros(n, dtype=bool)
    title_cnt: Dict[str, int] = defaultdict(int)
    max_sim_to_sel = np.full(n, -1.0, dtype=np.float32)

    for step in range(min(k_select, n)):
        best_i, best_v = -1, -1e9
        for i in range(n):
            if used[i]:
                continue
            if step < 16 and title_cnt[titles[i]] >= max_per_title_top16:
                continue
            div_pen = max_sim_to_sel[i] if step > 0 else 0.0
            val = mmr_lambda * float(rel_scores[i]) - (1.0 - mmr_lambda) * float(div_pen)
            if val > best_v:
                best_v, best_i = val, i
        if best_i < 0:
            rem = [i for i in range(n) if not used[i]]
            if not rem:
                break
            best_i = max(rem, key=lambda i: float(rel_scores[i]))
        selected.append(best_i)
        used[best_i] = True
        title_cnt[titles[best_i]] += 1
        max_sim_to_sel = np.maximum(max_sim_to_sel, sim_mat[:, best_i])
    return selected


def run_second_hop(
    questions: List[str],
    hop1_passages: List[List[Dict[str, str]]],
    wiki_dir: Path,
    words_per_chunk: int,
    max_chunks: int,
    workers: int,
    keep: int = 32,
) -> List[List[Dict[str, str]]]:
    t0 = time.time()
    hop2_queries: List[str] = []
    for q, ps in zip(questions, hop1_passages):
        q_low = q.lower()
        extras: List[str] = []
        seen_e = set()
        for p in ps[:3]:
            for ent in ENTITY_RE.findall(p["text"][:600]):
                el = ent.lower()
                if len(el) >= 3 and el not in q_low and el not in seen_e:
                    seen_e.add(el)
                    extras.append(ent)
                if len(extras) >= 8:
                    break
            if len(extras) >= 8:
                break
        hop2_queries.append(q + " " + " ".join(extras[:6]))

    shards = sorted(wiki_dir.glob("*.parquet"))
    print(f"[hop2] BM25 over {len(shards)} shards for {len(questions):,} questions", flush=True)
    merged = bm25_retrieve(hop2_queries, shards, words_per_chunk, max_chunks, keep, workers)

    out_hop2: List[List[Dict[str, str]]] = []
    for qi in range(len(questions)):
        hits = merged[qi]
        hits.sort(key=lambda x: -x[0])
        seen = {(p["title"], p["text"][:80]) for p in hop1_passages[qi]}
        add: List[Dict[str, str]] = []
        for sc, ti, tx in hits:
            k = (ti, tx[:80])
            if k not in seen:
                seen.add(k)
                add.append({"score": round(sc, 3), "title": ti, "text": tx})
            if len(add) >= keep:
                break
        out_hop2.append(add)
    print(f"[hop2] done in {time.time() - t0:.1f}s", flush=True)
    return out_hop2


def run_stage_rerank(args, tasks: List[str]) -> None:
    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    in_dir = Path(args.bm25_out) if args.bm25_out else data_dir("qa_retrieved_wiki_bm25")
    out_dir = ensure_dir(Path(args.out) if args.out else data_dir("qa_retrieved_wiki"))
    qa_root = Path(args.qa_root) if args.qa_root else data_dir("qa_benchmarks")
    wiki_shard_dir = (Path(args.wiki_dir) if args.wiki_dir else data_dir("wikipedia_en")) / HF_WIKI_CONFIG

    print(f"[rerank] loading {args.emb_model} on {device}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.emb_model, padding_side="left")
    emb_model = AutoModel.from_pretrained(args.emb_model, dtype=torch.bfloat16).to(device).eval()

    summary: Dict[str, object] = {}
    for task in tasks:
        ts = time.time()
        rows = [
            json.loads(line)
            for line in (in_dir / f"{task}_top{args.top_k}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        samps = load_task_samples(task, qa_root)
        questions = [r["question"] for r in rows]
        cands_list = [r["passages"] for r in rows]

        if args.hop2_task and task == args.hop2_task:
            hop2_list = run_second_hop(
                questions, cands_list, wiki_shard_dir, args.words_per_chunk,
                args.max_chunks_per_art, args.workers,
            )
            for i in range(len(cands_list)):
                cands_list[i] = cands_list[i][:48] + hop2_list[i][:32]

        q_prompts = [
            "Instruct: Given a web search query, retrieve relevant Wikipedia passages that "
            f"answer the query\nQuery: {q}"
            for q in questions
        ]
        q_embs = encode_texts(emb_model, tok, q_prompts, device, batch_size=args.emb_batch, max_len=128)

        uniq_key_to_idx: Dict[Tuple[str, str], int] = {}
        uniq_texts: List[str] = []
        cand_ids_per_q: List[List[int]] = []
        for ps in cands_list:
            ids = []
            for p in ps:
                key = (p["title"], p["text"][:100])
                if key not in uniq_key_to_idx:
                    uniq_key_to_idx[key] = len(uniq_texts)
                    uniq_texts.append(f"{p['title']}: {p['text']}")
                ids.append(uniq_key_to_idx[key])
            cand_ids_per_q.append(ids)

        print(f"[{task}] embedding {len(uniq_texts):,} unique passages", flush=True)
        p_embs_all = encode_texts(emb_model, tok, uniq_texts, device, batch_size=args.emb_batch, max_len=256)

        rec_ks = (5, 16, 32)
        r_before = {k: 0 for k in rec_ks}
        r_after = {k: 0 for k in rec_ks}
        out_path = out_dir / f"{task}_top{args.top_k}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for i, (q, ps, cids) in enumerate(zip(questions, cands_list, cand_ids_per_q)):
                if not ps:
                    f.write(json.dumps({"idx": i, "question": q, "passages": []}) + "\n")
                    continue
                pe = p_embs_all[cids]
                cos = pe.astype(np.float32) @ q_embs[i].astype(np.float32)
                bm25 = np.asarray([float(p["score"]) for p in ps], dtype=np.float32)
                z_cos = (cos - cos.mean()) / max(float(cos.std()), 1e-4)
                z_bm = (bm25 - bm25.mean()) / max(float(bm25.std()), 1e-4)
                fused = W_DENSE * z_cos + W_BM25 * z_bm
                order = mmr_select(
                    fused,
                    pe,
                    [p["title"] for p in ps],
                    k_select=args.top_k,
                    max_per_title_top16=args.max_per_title,
                    mmr_lambda=args.mmr_lambda,
                )
                reranked = []
                for oi in order:
                    p_new = dict(ps[oi])
                    p_new["dense_cos"] = round(float(cos[oi]), 4)
                    p_new["fused_score"] = round(float(fused[oi]), 4)
                    reranked.append(p_new)
                f.write(json.dumps({"idx": i, "question": q, "passages": reranked}, ensure_ascii=False) + "\n")

                if task not in NO_RECALL_TASKS:
                    before = answer_recall(rows[i]["passages"], samps[i]["answers"], rec_ks)
                    after = answer_recall(reranked, samps[i]["answers"], rec_ks)
                    for k in rec_ks:
                        r_before[k] += before[k]
                        r_after[k] += after[k]

        n_t = len(rows)
        rec: Dict[str, object] = {"n": n_t, "sec": round(time.time() - ts, 1)}
        if task not in NO_RECALL_TASKS:
            rec["bm25_R5_R16_R32"] = [round(100 * r_before[k] / n_t, 2) for k in rec_ks]
            rec["hybrid_R5_R16_R32"] = [round(100 * r_after[k] / n_t, 2) for k in rec_ks]
        summary[task] = rec
        print(f"  [{task:12s}] {rec} -> {out_path}", flush=True)
        (out_dir / "rerank_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[rerank] done in {(time.time() - t0) / 60:.1f} min -> {out_dir}", flush=True)


def main():
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.stage in ("bm25", "all"):
        run_stage_bm25(args, tasks)
    if args.stage in ("rerank", "all"):
        run_stage_rerank(args, tasks)


if __name__ == "__main__":
    main()
