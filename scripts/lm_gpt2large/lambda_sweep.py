"""
Lambda sensitivity curves for Memory-PFN on GPT2-large (paper Figure 3).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from memory_pfn.losses import FULL_LAMBDAS
from memory_pfn.paths import data_dir
from memory_pfn.support import corpus_meta, episodic_meta
from memory_pfn.hooks import MLPInputCapturer
from scripts.lm_gpt2large.eval_stride_ood import load_reader, resolve_wikitext_test

SWEEP_LAMBDAS: List[float] = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
                              0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85,
                              0.90, 0.95, 1.0]

OOD_DOMAINS = ("pg19_books", "arxiv_papers", "pubmed_papers")


def compute_lambda_curve(
    base_lp: torch.Tensor,
    mem_lp: torch.Tensor,
    lambdas: List[float] = SWEEP_LAMBDAS,
) -> Dict[str, object]:
    b = base_lp.float()
    m = mem_lp.float()
    ppls: Dict[str, float] = {}
    nlls: Dict[str, float] = {}
    for lam in lambdas:
        key = f"{lam:.2f}"
        if lam <= 0.0:
            nll = float(-b.mean().item())
        elif lam >= 1.0:
            nll = float(-m.mean().item())
        else:
            nll = float(-torch.logaddexp(b + math.log(1.0 - lam), m + math.log(lam)).mean().item())
        nlls[key] = round(nll, 6)
        ppls[key] = round(math.exp(nll), 4)
    return {"n_tokens": int(b.numel()), "ppl_by_lambda": ppls, "nll_by_lambda": nlls}


@torch.no_grad()
def _chunk_rows(keys_mm, vals_mm, cids, n_rows: int, chunk_len: int, device):
    k = np.concatenate(
        [np.array(keys_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in cids], axis=0
    )[:n_rows]
    v = np.concatenate(
        [np.array(vals_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in cids], axis=0
    )[:n_rows]
    return (
        torch.from_numpy(k).to(device=device, dtype=torch.bfloat16),
        torch.from_numpy(v).to(device=device, dtype=torch.long),
    )


@torch.no_grad()
def _hybrid_support(keys_mm, vals_mm, H, Y, top_row, cursor, m_size, chunk_len, D, device):
    ep_len = min(m_size // 2, cursor)
    rem = m_size - ep_len
    n_c = (rem + chunk_len - 1) // chunk_len
    ch_c, cw_c = _chunk_rows(keys_mm, vals_mm, top_row[:n_c], rem, chunk_len, device)
    cm_c = corpus_meta(ch_c.shape[0]).to(device)
    if ep_len <= 0:
        return ch_c.unsqueeze(0), cw_c.unsqueeze(0), cm_c.unsqueeze(0)
    ch_e = H[cursor - ep_len : cursor].to(device=device, dtype=torch.bfloat16)
    cw_e = Y[cursor - ep_len : cursor].to(device=device, dtype=torch.long)
    cm_e = episodic_meta(ep_len).to(device)
    return (
        torch.cat([ch_e, ch_c], dim=0).unsqueeze(0),
        torch.cat([cw_e, cw_c], dim=0).unsqueeze(0),
        torch.cat([cm_e, cm_c], dim=0).unsqueeze(0),
    )


@torch.no_grad()
def run_lm_block512(model, nvme_dir: Path, keys_mm, vals_mm, meta: dict, device, dry_run: bool):
    test_split = torch.load(nvme_dir / "test_split.pt", map_location="cpu", weights_only=True)
    test_top = torch.load(nvme_dir / "hybrid_256_index.pt", map_location="cpu", weights_only=False)["test_top"].numpy()
    ks, vs = test_split["keys"], test_split["vals"].long()
    blp = test_split["base_target_logp"].float()

    block_tokens = int(meta["block_size"]) - 1
    chunk_len = int(meta["chunk_len"])
    D = int(meta["d_model"])
    nb = min(ks.shape[0] // block_tokens, test_top.shape[0])
    if dry_run:
        nb = min(nb, 2)

    mem_lp = []
    for bi in range(nb):
        s_tok = bi * block_tokens
        e_tok = s_tok + block_tokens
        q_h = ks[s_tok:e_tok].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
        y_t = vs[s_tok:e_tok].to(device=device, dtype=torch.long)
        ch, cw, cm = _hybrid_support(keys_mm, vals_mm, ks, vs, test_top[bi], s_tok, 16384, chunk_len, D, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp = model(q_h, ch, cw, cm)
        mem_lp.append(lp.squeeze(0).float().gather(1, y_t.unsqueeze(1)).squeeze(1).cpu())
    return compute_lambda_curve(blp[: nb * block_tokens], torch.cat(mem_lp))


@torch.no_grad()
def run_stride512(model, nvme_dir: Path, keys_mm, vals_mm, meta: dict, device, dry_run: bool,
                  wt103_test: Optional[str] = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch.nn.functional as F

    base_name, layer_idx = meta["model_name"], int(meta["layer_idx"])
    chunk_len, D = int(meta["chunk_len"]), int(meta["d_model"])
    test_top = torch.load(nvme_dir / "hybrid_256_index.pt", map_location="cpu", weights_only=False)["test_top"].numpy()

    tok = AutoTokenizer.from_pretrained(base_name)
    base_lm = AutoModelForCausalLM.from_pretrained(base_name).to(device).eval()
    cap = MLPInputCapturer(base_lm, layer_idx=layer_idx)
    text = resolve_wikitext_test(wt103_test).read_text(encoding="utf-8")
    ids: List[int] = []
    for s in range(0, len(text), 200_000):
        ids.extend(tok.encode(text[s : s + 200_000], add_special_tokens=False))
    ids_t = torch.tensor(ids, dtype=torch.long)

    win_q, win_y, win_blp = [], [], []
    prev_end = 0
    for begin in range(0, ids_t.numel(), 512):
        end = min(begin + 1024, ids_t.numel())
        n_win = end - begin
        if n_win < 2:
            break
        use_len = min(end - prev_end, n_win - 1)
        inp = ids_t[begin:end].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = base_lm(input_ids=inp, use_cache=False).logits
        logits = logits[0, n_win - 1 - use_len : n_win - 1, :].float()
        y = inp[0, n_win - use_len : n_win]
        win_q.append(cap.captured[0, n_win - 1 - use_len : n_win - 1, :].detach().to(torch.float16).cpu())
        win_y.append(y.cpu())
        win_blp.append(F.log_softmax(logits, dim=-1).gather(1, y.unsqueeze(1)).squeeze(1).cpu())
        prev_end = end
        if end == ids_t.numel():
            break
    cap.close()
    del base_lm
    torch.cuda.empty_cache()

    past_h, past_y = torch.cat(win_q), torch.cat(win_y)
    n_win_use = 2 if dry_run else len(win_q)
    mem_lp, cursor = [], 0
    for wi in range(n_win_use):
        q_h = win_q[wi].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
        y_t = win_y[wi].to(device=device, dtype=torch.long)
        top_i = min((cursor + 1) // 512, len(test_top) - 1)
        assert top_i * 512 <= cursor + 1
        ch, cw, cm = _hybrid_support(
            keys_mm, vals_mm, past_h, past_y, test_top[top_i], cursor, 16384, chunk_len, D, device
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp = model(q_h, ch, cw, cm)
        mem_lp.append(lp.squeeze(0).float().gather(1, y_t.unsqueeze(1)).squeeze(1).cpu())
        cursor += len(y_t)
    return compute_lambda_curve(torch.cat(win_blp[:n_win_use]), torch.cat(mem_lp))


@torch.no_grad()
def run_ood(model, dom: str, ood_dir: Path, meta: dict, device, dry_run: bool, ep_m: int = 32768):
    tag = meta["model_name"].replace("/", "_")
    layer_idx = int(meta["layer_idx"])
    payload = torch.load(ood_dir / f"{dom}_{tag}_L{layer_idx}_T180000.pt", map_location="cpu", weights_only=False)
    ks, vs = payload["keys"], payload["vals"].long()
    blp = payload["base_target_logp"].float()
    bt = int(payload.get("block_tokens", 511))

    mem_lp, base_lp = [], []
    n_done = 0
    for st_b, ed_b in payload["doc_block_ranges"]:
        for bi in range(st_b, ed_b):
            s_tok, e_tok = bi * bt, (bi + 1) * bt
            q_h = ks[s_tok:e_tok].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            y_t = vs[s_tok:e_tok].to(device=device, dtype=torch.long)
            ep_len = min(ep_m, s_tok - st_b * bt)
            if ep_len == 0:
                ch = cw = cm = None
            else:
                ch = ks[s_tok - ep_len : s_tok].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                cw = vs[s_tok - ep_len : s_tok].to(device=device, dtype=torch.long).unsqueeze(0)
                cm = episodic_meta(ep_len).to(device).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp = model(q_h, ch, cw, cm)
            mem_lp.append(lp.squeeze(0).float().gather(1, y_t.unsqueeze(1)).squeeze(1).cpu())
            base_lp.append(blp[s_tok:e_tok])
            n_done += 1
            if dry_run and n_done >= 2:
                break
        if dry_run and n_done >= 2:
            break
    return compute_lambda_curve(torch.cat(base_lp), torch.cat(mem_lp))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument("--ood", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--wt103_test", type=str, default=None, help="raw WikiText-103 test split")
    ap.add_argument("--dry_run", action="store_true", help="evaluate two blocks per benchmark")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    nvme_dir = Path(args.data) if args.data else data_dir("gpt2large_wt103")
    ood_dir = Path(args.ood) if args.ood else data_dir("ood_benchmarks")
    meta = json.loads((nvme_dir / "meta.json").read_text(encoding="utf-8"))
    keys_mm = np.memmap(
        nvme_dir / "contig_keys.f16.mmap", mode="r", dtype=np.float16,
        shape=(int(meta["contig_tokens"]), int(meta["d_model"])),
    )
    vals_mm = np.memmap(
        nvme_dir / "contig_vals.i32.mmap", mode="r", dtype=np.int32, shape=(int(meta["contig_tokens"]),)
    )

    model, _, _ = load_reader(Path(args.ckpt), device)
    results = {}
    results["wt103_block512"] = run_lm_block512(model, nvme_dir, keys_mm, vals_mm, meta, device, args.dry_run)
    results["wt103_stride512"] = run_stride512(
        model, nvme_dir, keys_mm, vals_mm, meta, device, args.dry_run, args.wt103_test
    )
    for dom in OOD_DOMAINS:
        results[dom] = run_ood(model, dom, ood_dir, meta, device, args.dry_run)
        print(f"[{dom}] {results[dom]['ppl_by_lambda']}", flush=True)

    out = Path(args.out) if args.out else Path(args.ckpt).parent / "lambda_sweep.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
