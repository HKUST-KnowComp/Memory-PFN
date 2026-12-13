# WikiText-103 datastore for GPT2-large (paper Section 5.1)

Builds the datastore that `scripts/lm_gpt2large/{train,eval_stride_ood,lambda_sweep}.py`
read. The backbone is the publicly released WikiText-103-finetuned GPT2-large, frozen
throughout; the hook is the input of the final block's MLP sublayer
(`transformer.h[35].mlp`, i.e. the output of that block's second layer norm).

## Pipeline

```bash
export PFN_DATA_DIR=/path/to/pfn-data

# 1. Hidden states, evaluation splits, frozen backbone weights (~300 GB for the memmap).
python -m data_prep.gpt2large_wt103.extract_hidden_states

# 2. Base-model surprisal for the joint-NLL term of Section 4 (~235 MB).
python -m data_prep.gpt2large_wt103.extract_surprisal

# 3. Hybrid BM25 + IDF-dense chunk index, and the kNN teacher temperature.
python -m data_prep.gpt2large_wt103.build_retrieval_index
```

All three default to `$PFN_DATA_DIR/gpt2large_wt103`; pass `--out` / `--data` to
override. Place the datastore on fast local storage: training reads randomly scattered
256-token chunks out of the key memmap on every step. `--mmap_dir` on step 3 lets the
index be built from a mirror of the two big memmaps while the compact artifacts stay in
the datastore directory, and `--mirror` on step 1 copies the compact artifacts to
durable storage.

## Artifacts

All of these live in the datastore directory. `N = 117,692,498` tokens,
`D = 1280`, `V = 50257`, `block_tokens = 511`, `chunk_len = 256`.

| File | Shape / dtype | Produced by | Consumed by |
| :--- | :--- | :--- | :--- |
| `contig_keys.f16.mmap` | `[N, D]` float16 | `extract_hidden_states` | `memory_pfn.datasets.BlockDataset`, `build_retrieval_index` |
| `contig_vals.i32.mmap` | `[N]` int32 | `extract_hidden_states` | same |
| `contig_surp.f16.mmap` | `[N]` float16, non-negative | `extract_surprisal` | `BlockDataset` (negated on read, joint-NLL term) |
| `valid_split.pt` | dict: `keys [Nv, D]` f16, `vals [Nv]` i32, `base_target_logp [Nv]` f32, `base_entropy [Nv]` f16, `base_pmax [Nv]` f16, `base_ppl` float | `extract_hidden_states` | training (gate fitting), `build_retrieval_index` |
| `test_split.pt` | same schema | `extract_hidden_states` | block-512 evaluation |
| `base_weights.pt` | dict: `wte [V, D_gpt2]` f32, `lm_head [V, D_gpt2]` f32 | `extract_hidden_states` | reader initialization (`lm_head` stays frozen) |
| `hybrid_256_index.pt` | dict: `train_top [n_tr_blocks, 64]` i32, `valid_top`, `test_top`, `chunk_len`, `top_chunks`, `n_chunks`, `n_tr_blocks`, `block_tokens`, `best_knn_temp`, `valid_knn_16k`, `test_knn_16k` | `build_retrieval_index` | training and all evaluation (support-set construction, kNN teacher temperature) |
| `meta.json` | `d_model`, `vocab_size`, `block_size`, `contig_tokens`, `n_tr_blocks`, `n_chunks`, `chunk_len`, `model_name`, `layer_idx`, `base_valid_ppl`, `base_test_ppl`, `best_knn_temp`, `test_knn_16k_ppl` | steps 1 and 3 | everything |

`extract_hidden_states` also caches the raw corpus as
`$PFN_DATA_DIR/wikitext103_raw/{train,valid,test}.txt`. The evaluation scripts re-read
`test.txt` for the stride-512 protocol, so the exact same character stream is tokenized
everywhere.

## Retrieval details

* Chunks are 256 contiguous training tokens; 64 chunks give the 16,384-row corpus
  support set of Table 1.
* Score: `0.45 * znorm(dense IDF-centroid cosine) + 0.55 * znorm(sparse TF-IDF cosine)`.
  Both components are z-normalized per query so neither scale dominates.
* IDF comes from the training split only, with the 100 most frequent token ids zeroed.
* Leak-freeness: the query for block `b` is built only from block `b - 1`, and for
  training blocks all chunks within 20 chunks (+-5,120 tokens) of `b` are masked out.
* `best_knn_temp` is calibrated on validation by sweeping the kNN softmax temperature
  over `{2, 4, ..., 512}` and taking the one with the best joint perplexity. It is the
  teacher temperature of the in-context kNN KL term in Section 4, which is why it ships
  with the index rather than being re-tuned during training.

## Out of scope here

The out-of-domain payloads the Table 1 OOD columns read
(`$PFN_DATA_DIR/ood_benchmarks/{pg19,arxiv,pubmed}_<model>_L<layer>_T180000.pt` and the
matching `_unc.pt`) are produced by the evaluation side, not by this directory.
