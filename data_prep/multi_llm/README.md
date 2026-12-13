# Multi-backbone stores for Memory-PFN-Universe (paper Sections 5.4 and 5.5)

The Universe reader holds no model-specific or vocabulary-specific parameters, so each
backbone contributes its own store with its own width, vocabulary and frozen embedding
matrices. This directory extracts those stores and serves them as training batches.

`store.py` is the write-side counterpart of `memory_pfn.datasets.multi_llm`. It
re-exports the reader-side definitions under the names used here, so there is exactly
one copy of each:

* `MODEL_REGISTRY` (alias of `BACKBONE_REGISTRY`): the backbones used in the paper, with
  hidden width and vocabulary size. `mistral`, `llama2`, `yi15` are the training
  backbones; `llama3` and `qwen25` are the held-out zero-shot transfer targets of
  Table 4 and Table 5. Qwen2.5-7B is 3584-wide and is lifted to the reader's 4096 by the
  parameter-free isometry in `memory_pfn.universe.build_isometric_pad`.
* `SingleModelMemmapStore` (alias of `TrainBlockStore`): loads one store into RAM and
  samples mixed-context training batches.
* `normalized_backbone_weights`: the embedding / output-head normalization applied when
  a store is written. This is the one piece that only exists on the write side.

## Pipeline

```bash
export PFN_DATA_DIR=/path/to/pfn-data

# Training stores for the three training backbones.
python -m data_prep.multi_llm.build_stores --kind train --models mistral,llama2,yi15

# Transfer-evaluation stores, including backbones never trained on.
python -m data_prep.multi_llm.build_stores --kind eval --models mistral,llama2,yi15,llama3,qwen25
```

Both write under `$PFN_DATA_DIR/multi_llm` (`--out`). A store whose `DONE.json`
already exists is skipped, so an interrupted run can simply be repeated.

## Artifacts: training store (`multi_llm/train_<key>/`)

`n_blocks = 16,000`, `block_size = 1024`, `D` from the registry.

| File | Shape / dtype | Consumed by |
| :--- | :--- | :--- |
| `h.fp16` | `[n_blocks, block_size, D]` float16 | `SingleModelMemmapStore` |
| `ids.int32` | `[n_blocks, block_size]` int32 | same |
| `base_lp.fp16` | `[n_blocks, block_size]` float16, last column 0 | same (joint-NLL term) |
| `nbrs_top16.npy` | `[n_blocks, 16]` int32 | reference copy of the neighbour index |
| `weights.pt` | dict: `emb_normed [V, D]` f16, `lm_normed [V, D]` f16, `lm_rms` float, `dim`, `vocab` | the reader, which plugs them in at forward time |
| `DONE.json` | `model_key`, `hf_id`, `n_blocks`, `block_size`, `dim`, `vocab`, `h_rms`, `lm_rms` | `SingleModelMemmapStore` |

The last column of `base_lp.fp16` is zero padding: the final position of a block has no
target, and query slices stop one position short of the block end, so it is never read.

The store class rebuilds its neighbour index at construction time rather than reading
`nbrs_top16.npy`, because the stored index indexes the full block range while the store
may be truncated by `max_ram_blocks`. The `.npy` file is kept as a reference copy of the
full-range index.

## Artifacts: evaluation store (`multi_llm/eval_<key>/`)

| File | Shape / dtype |
| :--- | :--- |
| `wt_store_H.npy` | `[2048, 512, D]` float16 (WikiText-103 memory) |
| `wt_store_ids.npy` | `[2048, 512]` int32 |
| `wt_test_H.npy` | `[n_test, 512, D]` float16 |
| `wt_test_ids.npy` | `[n_test, 512]` int32 |
| `wt_test_lp.npy` | `[n_test, 512]` float16, last column 0 |
| `wt_test_nbrs.npy` | `[n_test, 16]` int32, strictly causal (block `i` queries with block `i - 1`) |
| `ood_{pg19,arxiv,pubmed}_H.npy` | `[n_docs, 2560, D]` float16 |
| `ood_{pg19,arxiv,pubmed}_ids.npy` | `[n_docs, 2560]` int32 |
| `ood_{pg19,arxiv,pubmed}_lp.npy` | `[n_docs, 2560]` float16 |
| `weights.pt`, `DONE.json` | as above (`DONE.json` adds `wt_test_blocks`) |

One out-of-domain item is a 2,048-token local-history prefix followed by a 512-token
query, up to 48 documents per corpus. Nothing crosses a document boundary, which is the
document isolation the OOD numbers rely on. An out-of-domain corpus that cannot be
downloaded is skipped with a message rather than aborting the store.

## Cross-backbone normalization

Two normalizations make stores from different backbones mutually comparable, which is
what lets one reader serve all of them:

* hidden states and embedding rows are RMS-normalized per vector
  (`memory_pfn.layers.rms_normalize_last`), so squared distances and feature scales do
  not depend on the backbone that produced them;
* the output head is divided by one global RMS instead of per row, because
  row-wise normalization would change the relative logits it produces.

Block neighbours are retrieved by cosine over unit-RMS mean block embeddings, with the
query block and its two neighbours on each side masked out, so a retrieved block is
never just the continuation of the query.

## Mixed-context curriculum

`sample_batch` draws one uniform value per batch: 10% empty memory, 30% local prefix
plus 2 retrieved blocks, 40% local prefix plus 4, 20% local prefix plus up to 8 (the
last two buckets saturate at the released `max_ctx_blocks = 4`). The query is the second half of a 1024-token block so its first
half is available as a strictly causal local prefix. Support metadata is the
`(is_local, recency)` column pair of `memory_pfn.support`; for retrieved blocks the
recency column carries the retrieval rank.
