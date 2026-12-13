# Memory-PFN equivalence report

Run on 2026-12-13 against PyTorch 2.11.0+cu130, a single H200, fp32 for the forward checks.
Reproduce with:

```bash
python tests/test_equivalence.py --ckpt-dir /path/to/checkpoints --ref-code /path/to/reference
```

## A. Weight loading

Every released checkpoint loads into the refactored classes with `strict=True`, and the
trainable parameter counts match Table 7 of the appendix exactly.

| Checkpoint | Tensors | Trainable | Total | Paper | Status |
|---|---:|---:|---:|---:|---|
| `memory-pfn-gpt2-large.pt` | 124 | 29,867,737 | 158,525,657 | 29.9M | PASS |
| `memory-pfn-mistral-7b.pt` | 126 | 53,662,088 | 322,097,544 | 53.7M | PASS |
| `memory-pfn-universe-1llm.pt` | 96 | 47,389,833 | 47,389,833 | 47.4M | PASS |
| `memory-pfn-universe-3llm.pt` | 96 | 47,389,833 | 47,389,833 | 47.4M | PASS |
| `memory-pfn-universe-1llm-norot.pt` | 96 | 47,389,833 | 47,389,833 | 47.4M | PASS |
| `memory-pfn-mistral-7b-gate.pt` | 6 | 289 | 303 | 2-layer SiLU | PASS |

The gap between trainable and total for the single-backbone readers is exactly `2 * V * D`:
the frozen token embedding and `lm_head` copied from the backbone so that a checkpoint is
self-contained. The Universe readers store no vocabulary weights at all, so the two counts
coincide.

## B. Forward equivalence

Fixed seeds, identical inputs, refactored modules against the reference implementation, plus
cached-vs-direct and `valid`-mask padding invariance checks. All differences are exactly zero.

| Case | M | max abs. delta log-prob | max abs. delta gate |
|---|---:|---:|---:|
| `MemoryPFN`, empty memory | 0 | 0.000e+00 | 0.000e+00 |
| `MemoryPFN`, corpus | 256 | 0.000e+00 | 0.000e+00 |
| `MemoryPFN`, hybrid | 512 | 0.000e+00 | 0.000e+00 |
| `MemoryPFN`, cached vs direct | 256 | 0.000e+00 | n/a |
| `MemoryPFNUniverse`, empty memory | 0 | 0.000e+00 | 0.000e+00 |
| `MemoryPFNUniverse`, corpus | 192 | 0.000e+00 | 0.000e+00 |
| `MemoryPFNUniverse`, hybrid | 384 | 0.000e+00 | 0.000e+00 |
| `MemoryPFN`, `valid`-mask padding invariance | 64 + 16 pad | 0.000e+00 | 0.000e+00 |

## C. Static checks

- `py_compile` over all Python files: 0 failures.
- Import check (every package/script module imported in a real PyTorch environment): 40/40.
- Scan for internal filesystem roots, internal hostnames, and access tokens: 0 hits.

## D. End-to-end reproduction

The released `scripts/lm_gpt2large/eval_stride_ood.py` was run against `memory-pfn-gpt2-large.pt`
and reproduces Table 1 and Appendix Table 8 to the reported precision.

| Benchmark | Paper | Reproduced | Status |
|---|---:|---:|---|
| WikiText-103 Stride-512, hybrid-16k, standalone | 11.35 | 11.3493 | PASS |
| WikiText-103 Stride-512, hybrid-16k, gate | 9.15 | 9.1523 | PASS |
| WikiText-103 Stride-512, corpus-16k, gate | 9.43 | 9.4269 | PASS |
| PG-19 books, gate | 48.12 | 48.1224 | PASS |
| ArXiv papers, gate | 16.06 | 16.0564 | PASS |
| PubMed papers, gate | 14.72 | 14.7183 | PASS |
