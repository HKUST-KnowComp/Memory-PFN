"""
Shared components for the Mistral-7B experiments (paper Sections 5.2 and 5.3).
"""

from __future__ import annotations

import json
import math
import re
import string
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from memory_pfn.gate import AdaptiveGate, build_gate_features
from memory_pfn.hooks import MLPInputCapturer
from memory_pfn.model import MemoryPFN
from memory_pfn.support import corpus_meta

try:
    import regex as _regex_mod
except ImportError:  # pragma: no cover - fallback keeps the script runnable
    _regex_mod = None


DEFAULT_BACKBONE = "mistralai/Mistral-7B-v0.3"

GENERATIVE_TASKS = ("nq", "hotpotqa", "webqa", "triviaqa")

TASK_DECODING = {
    "nq": (15, ("\n",)),
    "hotpotqa": (15, ("\n",)),
    "webqa": (100, ("\n", ".", ",")),
    "triviaqa": (100, ("\n", ".", ",")),
}


def load_backbone(model_id: str, device: torch.device) -> Tuple[object, nn.Module]:
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()
    base_lm.config.pad_token_id = tok.pad_token_id
    return tok, base_lm


def load_reader(ckpt_path: Path, base_lm: nn.Module, device: torch.device) -> MemoryPFN:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reader = MemoryPFN.from_config(
        ckpt["config"],
        dropout=0.0,
        token_emb_weight=base_lm.model.embed_tokens.weight.detach().float().cpu(),
        lm_head_weight=base_lm.lm_head.weight.detach().float().cpu(),
        freeze_lm_head=True,
    )
    sd_key = "model" if "model" in ckpt else "model_state_dict"
    reader.load_state_dict(ckpt[sd_key], strict=True)
    return reader.to(device).eval()


def load_gate(path: Path, device: torch.device) -> AdaptiveGate:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("gate", blob.get("unified_gate_7d", blob))
    if "feat_mean" not in state:
        raise KeyError(f"{path} holds no AdaptiveGate state dict (missing feat_mean)")
    gate = AdaptiveGate(in_dim=int(state["feat_mean"].shape[-1]))
    gate.load_state_dict(state, strict=True)
    return gate.to(device).eval()


def gate_log_weights(
    gate: AdaptiveGate,
    log_p_base: torch.Tensor,
    log_p_mem: torch.Tensor,
    aux: Dict[str, torch.Tensor],
    has_ctx: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p_base = torch.exp(log_p_base)
    p_mem = torch.exp(log_p_mem)
    base_ent = -(p_base * log_p_base).sum(dim=-1)
    base_pmax = p_base.max(dim=-1).values
    mem_ent = -(p_mem * log_p_mem).sum(dim=-1)
    mem_pmax = p_mem.max(dim=-1).values
    ptr_gate = aux["ptr_gate"].float()
    s_match = aux.get("s_match")

    feats = build_gate_features(base_ent, base_pmax, mem_ent, mem_pmax, ptr_gate, has_ctx, s_match)
    feats = feats.view(*ptr_gate.shape, -1)
    lam = gate(feats).clamp(1e-4, 1.0 - 1e-4)
    return torch.log1p(-lam), torch.log(lam), lam


class MistralPFNWrapper:
    """Frozen backbone plus `MemoryPFN` reader, sharing one hidden-state hook."""

    def __init__(
        self,
        base_lm: nn.Module,
        reader: MemoryPFN,
        tokenizer,
        device: torch.device,
        hook_layer: int = -1,
    ):
        self.base_lm = base_lm
        self.reader = reader
        self.tok = tokenizer
        self.device = device
        self.lambda_sum = 0.0
        self.lambda_count = 0
        self._capturer = MLPInputCapturer(base_lm, layer_idx=hook_layer)

    @property
    def last_hidden(self) -> torch.Tensor:
        assert self._capturer.captured is not None, "no backbone forward pass has run yet"
        return self._capturer.captured

    def close(self) -> None:
        self._capturer.close()

    def reset_lambda_stats(self) -> None:
        self.lambda_sum = 0.0
        self.lambda_count = 0

    @property
    def mean_lambda(self) -> float:
        return self.lambda_sum / max(1, self.lambda_count)

    @torch.no_grad()
    def encode_passages(
        self,
        batch_passages: List[List[Dict[str, str]]],
        top_k: int = 16,
        chunk_tokens: int = 256,
        sub_batch: int = 64,
        mask_padding: bool = True,
    ) -> Tuple[Optional[Dict[str, object]], float]:
        if top_k <= 0:
            return None, 0.0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch = len(batch_passages)
        flat_texts: List[str] = []
        for passages in batch_passages:
            chosen = list(passages[:top_k])
            while len(chosen) < top_k:
                chosen.append({"title": "", "text": "Wikipedia."})
            flat_texts.extend(f"{p['title']}: {p['text']}" for p in chosen)

        prev_side = self.tok.padding_side
        self.tok.padding_side = "right"
        enc = self.tok(
            flat_texts,
            padding="max_length",
            truncation=True,
            max_length=chunk_tokens,
            return_tensors="pt",
        )
        self.tok.padding_side = prev_side
        ids = enc.input_ids.to(self.device)
        attn_mask = enc.attention_mask.to(self.device)

        real = torch.tensor([len(p) for p in batch_passages], device=self.device)[:, None] > torch.arange(
            top_k, device=self.device
        )
        valid = (attn_mask[:, :-1].bool() & attn_mask[:, 1:].bool() & real.reshape(-1, 1)).reshape(batch, -1)

        n_passages, length = ids.shape
        parts = []
        for start in range(0, n_passages, sub_batch):
            end = min(n_passages, start + sub_batch)
            self.base_lm.model(input_ids=ids[start:end], attention_mask=attn_mask[start:end], use_cache=False)
            parts.append(self.last_hidden[:, :-1, :].detach())
        hidden = torch.cat(parts, dim=0)

        n_rows = top_k * (length - 1)
        ctx_h = hidden.reshape(batch, n_rows, -1)
        ctx_w = ids[:, 1:].reshape(batch, n_rows)
        ctx_meta = corpus_meta(n_rows).to(self.device).unsqueeze(0).repeat(batch, 1, 1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cache = self.reader.prepare_context_cache(ctx_h, ctx_w, ctx_meta, valid if mask_padding else None)
        torch.cuda.synchronize()
        return cache, (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def encode_document(
        self,
        document: str,
        chunk_tokens: int = 512,
    ) -> Tuple[Optional[Dict[str, object]], float]:
        return self.encode_passages([[{"title": "Reference", "text": document}]], top_k=1, chunk_tokens=chunk_tokens)

    @torch.no_grad()
    def combine_logp(
        self,
        logits_base: torch.Tensor,
        h_query: torch.Tensor,
        cache: Optional[Dict[str, object]],
        lmbda: float = 0.5,
        gate: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        log_p_base = F.log_softmax(logits_base.float(), dim=-1)
        if gate is None and lmbda <= 0.0:
            return log_p_base

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            log_p_mem, aux = self.reader.forward_with_cache(h_query, cache, return_aux=True)
        log_p_mem = log_p_mem.float()

        if gate is not None:
            log_w_base, log_w_mem, lam = gate_log_weights(gate, log_p_base, log_p_mem, aux, cache is not None)
            self.lambda_sum += float(lam.sum().item())
            self.lambda_count += int(lam.numel())
            return torch.logaddexp(log_p_base + log_w_base.unsqueeze(-1), log_p_mem + log_w_mem.unsqueeze(-1))

        if lmbda >= 1.0:
            return log_p_mem
        return torch.logaddexp(log_p_base + math.log(1.0 - lmbda), log_p_mem + math.log(lmbda))


def normalize_question(question: str) -> str:
    if not question.endswith("?"):
        question = question + "?"
    return question[0].lower() + question[1:]


def build_prompt_nq_hotpot(question: str) -> str:
    return f"Answer these questions:\nQuestion: {normalize_question(question)}\nAnswer:"


def build_prompt_webqa_triviaqa(question: str) -> str:
    return f"Answer the questions:\n\nQuestion: {question}? The answer is:"


def build_prompt(task: str, question: str) -> str:
    if task in ("nq", "hotpotqa"):
        return build_prompt_nq_hotpot(question)
    if task in ("webqa", "triviaqa"):
        return build_prompt_webqa_triviaqa(question)
    raise ValueError(f"unknown task: {task}")


def normalize_answer(s: str) -> str:
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(ch for ch in s if ch not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def token_f1(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    if norm_gt in ("yes", "no", "noanswer"):
        return (1.0, 1.0, 1.0) if norm_gt in norm_pred else (0.0, 0.0, 0.0)
    pred_toks = norm_pred.split()
    gt_toks = norm_gt.split()
    common = Counter(pred_toks) & Counter(gt_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return (0.0, 0.0, 0.0)
    prec = num_same / len(pred_toks)
    rec = num_same / len(gt_toks)
    return (2.0 * prec * rec / (prec + rec), prec, rec)


def has_answer_normalized(answers: Sequence[str], text: str) -> bool:
    norm_text = normalize_answer(text)
    return any(normalize_answer(a) in norm_text for a in answers)


class SimpleTokenizer:
    """Word tokenizer of the official WebQA/TriviaQA scorer."""

    def __init__(self):
        if _regex_mod is not None:
            self.pattern = _regex_mod.compile(
                r"([\p{L}\p{N}\p{M}]+)|([^\p{Z}\p{C}])",
                flags=_regex_mod.IGNORECASE | _regex_mod.UNICODE | _regex_mod.MULTILINE,
            )
        else:
            self.pattern = re.compile(r"([A-Za-z0-9]+)|([^\s])", flags=re.IGNORECASE | re.UNICODE)

    def tokenize(self, text: str, uncased: bool = False) -> List[str]:
        toks = [m.group() for m in self.pattern.finditer(text)]
        return [t.lower() for t in toks] if uncased else toks


_SIMPLE_TOK = SimpleTokenizer()


def has_answer_tokenized(answers: Sequence[str], text: str) -> bool:
    text_toks = _SIMPLE_TOK.tokenize(unicodedata.normalize("NFD", text), uncased=True)
    for ans in answers:
        ans_toks = _SIMPLE_TOK.tokenize(unicodedata.normalize("NFD", str(ans)), uncased=True)
        if not ans_toks:
            continue
        for start in range(len(text_toks) - len(ans_toks) + 1):
            if ans_toks == text_toks[start : start + len(ans_toks)]:
                return True
    return False


def score_official(task: str, samples: List[Dict], preds: List[str]) -> Dict[str, float]:
    if task in ("nq", "hotpotqa"):
        ems, f1s, subs = [], [], []
        for sample, raw_pred in zip(samples, preds):
            answer_line = raw_pred.split("\n")[0]
            ems.append(max(float(exact_match(answer_line, a)) for a in sample["answers"]))
            f1s.append(max(token_f1(answer_line, a)[0] for a in sample["answers"]))
            subs.append(float(has_answer_normalized(sample["answers"], answer_line)))
        return {
            "n": len(samples),
            "EM": round(100.0 * float(np.mean(ems)), 2),
            "F1": round(100.0 * float(np.mean(f1s)), 2),
            "SubMatch": round(100.0 * float(np.mean(subs)), 2),
        }
    if task in ("webqa", "triviaqa"):
        hits = [float(has_answer_tokenized(s["answers"], p.strip())) for s, p in zip(samples, preds)]
        return {"n": len(samples), "Acc": round(100.0 * float(np.mean(hits)), 2)}
    raise ValueError(f"unknown task: {task}")


HUB_DATASETS = {
    "nq": ("google-research-datasets/nq_open", None, "validation"),
    "hotpotqa": ("hotpotqa/hotpot_qa", "distractor", "validation"),
}


def load_task_samples(task: str, data_root: Path, max_samples: Optional[int] = None) -> List[Dict]:
    import datasets

    if task == "nq":
        local = data_root / "nq_open"
        if local.exists():
            ds = datasets.load_dataset(str(local), split="validation")
        else:
            repo, config, split = HUB_DATASETS["nq"]
            ds = datasets.load_dataset(repo, config, split=split)
        out = []
        for ex in ds:
            answers = list(dict.fromkeys(ex["answer"]))
            if ")" in answers:
                continue
            out.append({"question": ex["question"], "answers": answers})
    elif task == "hotpotqa":
        local = data_root / "hotpot_qa" / "distractor" / "validation-00000-of-00001.parquet"
        if local.exists():
            ds = datasets.load_dataset("parquet", data_files=str(local), split="train")
        else:
            repo, config, split = HUB_DATASETS["hotpotqa"]
            ds = datasets.load_dataset(repo, config, split=split)
        out = []
        for ex in ds:
            answer = ex["answer"]
            out.append({"question": ex["question"], "answers": [answer] if isinstance(answer, str) else list(answer)})
    elif task in ("webqa", "triviaqa"):
        path = data_root / task / "test.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{task} test split not found at {path}")
        out = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                answer = ex["answer"]
                out.append({"question": ex["question"], "answers": answer if isinstance(answer, list) else [answer]})
    else:
        raise ValueError(f"unknown task: {task}")

    if max_samples is not None and max_samples > 0:
        out = out[:max_samples]
    return out


def load_retrieved_passages(path: Path, max_samples: Optional[int] = None) -> List[List[Dict[str, str]]]:
    out: List[List[Dict[str, str]]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.append(json.loads(line)["passages"])
            if max_samples and len(out) >= max_samples:
                break
    return out


@torch.no_grad()
def run_qa_task(
    task: str,
    samples: List[Dict],
    passages_list: List[List[Dict[str, str]]],
    wrapper: MistralPFNWrapper,
    top_k: int = 16,
    chunk_tokens: int = 256,
    lmbda: float = 0.5,
    gate: Optional[nn.Module] = None,
    batch_size: int = 8,
    log_every: int = 50,
) -> Dict[str, float]:
    max_new, stops = TASK_DECODING[task]
    prompts = [build_prompt(task, s["question"]) for s in samples]

    tokenizer = wrapper.tok
    tokenizer.padding_side = "left"
    eos_id = tokenizer.eos_token_id
    device = wrapper.device

    preds: List[str] = []
    ctx_ms, prefill_ms, decode_ms = [], [], []
    total_gen_tokens = 0
    t_all = time.perf_counter()

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch = len(batch_prompts)
        cache, enc_ms = wrapper.encode_passages(
            passages_list[start : start + batch], top_k=top_k, chunk_tokens=chunk_tokens
        )
        ctx_ms.append(enc_ms)

        enc = tokenizer(batch_prompts, padding="longest", return_tensors="pt", truncation=True, max_length=16384)
        input_ids = enc.input_ids.to(device)
        attn_mask = enc.attention_mask.to(device)

        torch.cuda.synchronize()
        t_prefill = time.perf_counter()
        out = wrapper.base_lm(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
        past = out.past_key_values
        logp = wrapper.combine_logp(out.logits[:, -1:, :], wrapper.last_hidden[:, -1:, :], cache, lmbda=lmbda, gate=gate)
        next_tok = logp[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        prefill_ms.append((time.perf_counter() - t_prefill) * 1000.0)

        gen_ids = [next_tok]
        done = [False] * batch
        cur_mask = torch.cat([attn_mask, torch.ones((batch, 1), dtype=attn_mask.dtype, device=device)], dim=1)

        t_decode = time.perf_counter()
        for _ in range(1, max_new):
            so_far = torch.cat(gen_ids, dim=1)
            for i in range(batch):
                if done[i]:
                    continue
                if int(so_far[i, -1].item()) == eos_id:
                    done[i] = True
                elif stops:
                    text = tokenizer.decode(so_far[i].tolist(), skip_special_tokens=False)
                    if any(s in text for s in stops):
                        done[i] = True
            if all(done):
                break

            out = wrapper.base_lm(input_ids=next_tok, attention_mask=cur_mask, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logp = wrapper.combine_logp(
                out.logits[:, -1:, :], wrapper.last_hidden[:, -1:, :], cache, lmbda=lmbda, gate=gate
            )
            next_tok = logp[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_ids.append(next_tok)
            cur_mask = torch.cat([cur_mask, torch.ones((batch, 1), dtype=attn_mask.dtype, device=device)], dim=1)
        torch.cuda.synchronize()
        decode_ms.append((time.perf_counter() - t_decode) * 1000.0)

        cat_ids = torch.cat(gen_ids, dim=1).cpu()
        total_gen_tokens += int(cat_ids.numel())
        preds.extend(tokenizer.decode(cat_ids[i].tolist(), skip_special_tokens=True) for i in range(batch))

        if log_every and (start // batch_size + 1) % log_every == 0:
            print(
                f"  [{task}] {min(len(prompts), start + batch)}/{len(prompts)} "
                f"({time.perf_counter() - t_all:.1f}s)",
                flush=True,
            )

    total_sec = time.perf_counter() - t_all
    res = score_official(task, samples, preds)
    res.update(
        {
            "total_sec": round(total_sec, 2),
            "mean_ctx_enc_ms": round(float(np.mean(ctx_ms)), 2) if ctx_ms else 0.0,
            "mean_prefill_ms": round(float(np.mean(prefill_ms)), 2) if prefill_ms else 0.0,
            "mean_decode_ms": round(float(np.mean(decode_ms)), 2) if decode_ms else 0.0,
            "gen_tokens": total_gen_tokens,
            "tps": round(total_gen_tokens / max(total_sec, 1e-6), 1),
        }
    )
    if gate is not None:
        res["mean_lambda"] = round(wrapper.mean_lambda, 4)
    return res
