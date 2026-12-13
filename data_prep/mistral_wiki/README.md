# Wikipedia datastore and QA retrieval for Mistral-7B (paper Sections 5.2 and 5.3)

Builds everything the Mistral-7B experiments read: a 51.2M-token Wikipedia
hidden-state datastore, its hybrid retrieval index, and the retrieved passage sets for
the five open-domain QA benchmarks. The backbone is frozen `Mistral-7B-v0.3`
(`D = 4096`, `V = 32768`) and the hook is the input of the final block's MLP sublayer.

## Pipeline

```bash
export PFN_DATA_DIR=/path/to/pfn-data

# 1. Download the pre-tokenized Wikipedia corpus and build its chunk-level BM25 index.
python -m data_prep.mistral_wiki.download_and_index_wiki

# 2. Extract hidden states (optionally sharded over GPUs; rank 0 also does val/test).
python -m data_prep.mistral_wiki.extract_hidden_states --rank 0 --world_size 2 --gpu 0 &
python -m data_prep.mistral_wiki.extract_hidden_states --rank 1 --world_size 2 --gpu 1 &
wait

# 3. Hybrid top-64 chunk index over the extracted store + kNN temperature.
python -m data_prep.mistral_wiki.extract_hidden_states --build_index --gpu 0

# 4. QA passage retrieval: exact BM25 over all of Wikipedia, then hybrid rerank + MMR.
python -m data_prep.mistral_wiki.build_qa_retrieval --stage all
```

Multi-GPU extraction needs no locking: rank 0 pre-allocates the three memmaps and
raises a `.mmap_ready` flag, then each rank writes only its own pre-computed token
range.

## Artifacts: datastore (`$PFN_DATA_DIR/mistral7b_wiki`)

`N = 51,200,000` tokens (`n_train_blocks = 50,000` x `block_tokens = 1024`),
`D = 4096`, `chunk_len = 256`.

| File | Shape / dtype | Consumed by |
| :--- | :--- | :--- |
| `contig_keys.f16.mmap` | `[N, D]` float16 | `memory_pfn.datasets` Wikipedia dataset, index stage |
| `contig_vals.i32.mmap` | `[N]` int32 | same |
| `contig_surp.f16.mmap` | `[N]` float16, clamped to `[0, 30]` | joint-NLL term (negated on read) |
| `val_split.pt` | dict: `h [Nb, 1024, D]` f16, `y [Nb, 1024]` i32, `base_lp` f32, `base_ent` f32, `base_pmax` f32, `base_ppl` float | gate fitting, index stage |
| `test_split.pt` | same schema | Wikipedia test perplexity |
| `base_weights.pt` | dict: `wte [V, D]` f32, `lm_head [V, D]` f32 | reader initialization |
| `train_top64.npy` | `[n_train_blocks, 64]` int32 | training support sets |
| `val_top64.npy` / `test_top64.npy` | `[Nb, 64]` int32 | evaluation support sets |
| `meta.json` | `model_name`, `layer_idx`, `d_model`, `vocab_size`, `block_tokens`, `n_train_blocks`, `contig_tokens`, `chunk_len`, `n_chunks`, `dist_norm_factor`, `knn_temp_norm`, `top_chunks`, `val_stats`, `test_stats` | everything |

Validation and test blocks are never padded (short corpus rows are dropped); training
rows one token short of a full block repeat their last position so the 256-token chunk
grid stays aligned.

Two differences from the GPT2-large store are deliberate. Squared distances are divided
by `dist_norm_factor = 1000` before the kNN softmax, because Mistral hidden states have
much larger norms; and the IDF weight used for dense centroids carries a `+0.05` floor,
so a chunk made only of stopwords still has a defined centroid.

## Artifacts: corpus index (`$PFN_DATA_DIR/enwiki_index`)

| File | Shape / dtype |
| :--- | :--- |
| `chunks_u16.mmap` | `[n_chunks, 512]` uint16 (the Mistral vocabulary fits in 16 bits) |
| `idf_f32.npy` | `[32768]` float32, frequency head and special ids zeroed |
| `bm25_indptr.npy` / `bm25_indices.npy` / `bm25_data_f16.npy` | CSR BM25 matrix over the chunks |
| `meta.json` | `n_chunks`, `chunk_len`, `total_tokens`, `nnz`, `vocab_size`, shard counts |

Every chunk has the same length, so BM25's length normalization is a constant and folds
into `k1`.

## Artifacts: QA retrieval

Stage 1 writes `$PFN_DATA_DIR/qa_retrieved_wiki_bm25/<task>_top64.jsonl`; stage 2 writes
`$PFN_DATA_DIR/qa_retrieved_wiki/<task>_top64.jsonl`, which is the set the QA
evaluation consumes. One line per question:

```json
{"idx": 0, "question": "...",
 "passages": [{"score": 31.2, "title": "...", "text": "...",
               "dense_cos": 0.71, "fused_score": 1.84}]}
```

`score` is BM25; `dense_cos` and `fused_score` are added by stage 2 and the list is
ordered by the MMR selection. Each directory also gets a summary JSON reporting answer
recall at 5 / 16 / 32 (and 64 for stage 1); stage 2's summary reports BM25 and hybrid
recall side by side.

Retrieval details:

* Passages are ~180 words (~256 Mistral tokens) with a `{title}: {chunk}` header, at
  most 8 per article; title terms get a 2.5x BM25 boost.
* Stage 1 is exact, not approximate: each worker restricts its vocabulary to terms that
  occur in the question set, and terms absent from every query contribute zero to every
  score.
* Stage 2 fuses `0.65 * znorm(Qwen3-Embedding-0.6B cosine) + 0.35 * znorm(BM25)`, then
  orders by MMR (`lambda = 0.80`) with at most 2 passages per article among the leading
  16 positions.
* The multi-hop benchmark gets a second BM25 hop over capitalized bridge entities mined
  from its hop-1 passages, merged as 48 hop-1 plus 32 hop-2 candidates before reranking.

The QA benchmark files themselves are expected under `$PFN_DATA_DIR/qa_benchmarks`
(`--qa_root`), laid out as `nq_open/`, `hotpot_qa/distractor/`, `webqa/test.jsonl`,
`triviaqa/test.jsonl`, `TruthfulQA/TruthfulQA.csv`.
