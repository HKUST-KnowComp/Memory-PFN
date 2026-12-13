# Memory-PFN

This is the official repository of **"Memory-PFN: Learning to Read Neural Memory In Context for Large Language Models"**.

- **Code**: https://github.com/HKUST-KnowComp/Memory-PFN
- **Checkpoints**: https://huggingface.co/Eason-nuo/Memory-PFN

Memory-PFN replaces a trained MLP memory with a prior-data fitted network that reads an external datastore in context. A frozen backbone LLM supplies the query hidden state; the reader retrieves over a support set of stored hidden states and mixes a parametric vocabulary head with a learned pointer into the support set, entirely in log space. A small causal gate learns at inference time how much to trust the reader over the base model on a per-token basis.

Two readers are released:

- **Memory-PFN**, trained on a single backbone (GPT2-large or Mistral-7B).
- **Memory-PFN-Universe**, a vocabulary-agnostic reader trained across several backbones that transfers zero-shot to backbones it never saw.

## Repository Structure

```text
.
├── memory_pfn/                 # core package
│   ├── layers.py               # RMSNorm, SwiGLU, cross-attention, exact log-space mixture
│   ├── model.py                # MemoryPFN reader (Sections 5.1 to 5.3)
│   ├── universe.py             # MemoryPFNUniverse reader and isometric lift (Sections 5.4, 5.5)
│   ├── gate.py                 # causal 7-feature interpolation gate (Section 3.3)
│   ├── losses.py               # in-context kNN distillation, joint perplexity
│   ├── rotation.py             # Haar-random orthogonal augmentation
│   ├── support.py              # support-set construction (corpus, local history, hybrid)
│   ├── regimes.py              # the nine block-512 evaluation regimes
│   ├── datasets/               # block datasets over the memmap datastores
│   └── paths.py                # environment-variable path configuration
├── data_prep/
│   ├── gpt2large_wt103/        # WikiText-103 datastore, surprisal, retrieval index
│   ├── mistral_wiki/           # Wikipedia datastore and passage retrieval
│   └── multi_llm/              # per-backbone datastores for Memory-PFN-Universe
├── scripts/
│   ├── lm_gpt2large/           # train, stride/OOD eval, lambda sweep          (5.1)
│   ├── qa_mistral/             # train, QA eval, HaluEval, editing, K-scaling  (5.2, 5.3)
│   ├── universe/               # train, LM transfer, QA transfer               (5.4)
│   └── scaling/                # scaling in model size, data, context           (5.5)
├── configs/                    # hyperparameters, matching the paper appendix
├── tests/                      # weight-loading and forward-equivalence tests
├── requirements.txt
└── LICENSE
```

## Installation

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The released checkpoints were trained with PyTorch 2.11 on H200 GPUs in bf16. Inference also runs in fp32 on a single GPU; the equivalence tests use fp32 so that differences are not masked by bf16 rounding.

## Path Configuration

No path is hard-coded. Every script reads its locations from environment variables, and an explicit command-line flag always takes precedence:

| Variable       | Meaning                                                        | Default                      |
| -------------- | -------------------------------------------------------------- | ---------------------------- |
| `PFN_DATA_DIR` | datastores, extracted hidden states, retrieval indices, caches | `./data`                     |
| `PFN_RUNS_DIR` | checkpoints, fitted gates, evaluation results                  | `./runs`                     |
| `HF_HOME`      | HuggingFace cache                                              | standard HuggingFace default |

```bash
export PFN_DATA_DIR=/path/to/pfn-data
export PFN_RUNS_DIR=/path/to/pfn-runs
```

## Quickstart

### 1. Prepare a datastore

Extract the backbone's hidden states, the base-model surprisal and the retrieval index before training. The produced on-disk layout is described in [`data_prep/gpt2large_wt103/README.md`](data_prep/gpt2large_wt103/README.md); the Mistral and multi-backbone variants follow the same pattern.

```bash
python -m data_prep.gpt2large_wt103.extract_hidden_states --out "$PFN_DATA_DIR/gpt2large_wt103"
python -m data_prep.gpt2large_wt103.extract_surprisal     --data "$PFN_DATA_DIR/gpt2large_wt103"
python -m data_prep.gpt2large_wt103.build_retrieval_index --data "$PFN_DATA_DIR/gpt2large_wt103"
```

### 2. Train a reader

```bash
python -m scripts.lm_gpt2large.train --config configs/gpt2large_wt103.yaml
```

Training ends by fitting the causal gate on held-out validation blocks and writing `results.json` next to the checkpoint.

### 3. Evaluate

```bash
# Stride-512 and three out-of-domain corpora (GPT2-large, Table 1)
python -m scripts.lm_gpt2large.eval_stride_ood --ckpt "$PFN_RUNS_DIR/memory-pfn-gpt2-large.pt"

# Lambda sensitivity curves (Figure 3)
python -m scripts.lm_gpt2large.lambda_sweep --ckpt "$PFN_RUNS_DIR/memory-pfn-gpt2-large.pt"

# Open-domain QA on Mistral-7B (Table 2)
python -m scripts.qa_mistral.eval_qa \
    --ckpt "$PFN_RUNS_DIR/memory-pfn-mistral-7b.pt" \
    --gate_ckpt "$PFN_RUNS_DIR/memory-pfn-mistral-7b-gate.pt" \
    --tasks nq,webqa,triviaqa,hotpotqa --methods fixed,gate
```

### 4. Check a checkpoint loads cleanly

```bash
python tests/test_equivalence.py --ckpt-dir /path/to/checkpoints
```

## Pretrained Checkpoints

Pretrained checkpoints for GPT2-large (`memory-pfn-gpt2-large.pt`), Mistral-7B (`memory-pfn-mistral-7b.pt` and `memory-pfn-mistral-7b-gate.pt`), and Memory-PFN-Universe (`memory-pfn-universe-1llm.pt`, `memory-pfn-universe-3llm.pt`) are hosted at [huggingface.co/Eason-nuo/Memory-PFN](https://huggingface.co/Eason-nuo/Memory-PFN). Exact file sizes, SHA-256 hashes, and architecture configs are listed in [`checkpoints_manifest.json`](checkpoints_manifest.json).

```python
import torch
from memory_pfn import AdaptiveGate, MemoryPFN

ckpt = torch.load("memory-pfn-gpt2-large.pt", map_location="cuda", weights_only=False)
model = MemoryPFN.from_config(ckpt["config"]).eval().cuda()
model.load_state_dict(ckpt["model_state_dict"], strict=True)

gate = AdaptiveGate(in_dim=7).eval().cuda()
gate.load_state_dict(ckpt["unified_gate_7d"], strict=True)
```

## Baselines

This repository contains only Memory-PFN. The baselines reported in the paper are not shipped here.

## License

Apache-2.0. See [LICENSE](LICENSE).

## Citation

```bibtex
@article{gao2026memorypfn,
  title   = {Memory-PFN: Learning to Read Neural Memory In Context for Large Language Models},
  author  = {Yisen Gao and Jiaxin Bai and Haoyu Huang and Yufei Li and Zhongwei Xie and
             Hong Ting Tsang and Qiao Xiao and Boyi Zhang and Yangqiu Song},
  year    = {2026}
}
```
