"""
Stride-512 and out-of-domain evaluation for Memory-PFN on GPT2-large (paper Table 1).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from memory_pfn.gate import AdaptiveGate, build_gate_features, eval_gate
from memory_pfn.hooks import MLPInputCapturer
from memory_pfn.losses import FULL_LAMBDAS, evaluate_joint_ppl
from memory_pfn.model import MemoryPFN
from memory_pfn.paths import data_dir
from memory_pfn.support import corpus_meta, episodic_meta


@torch.no_grad()
def load_reader(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd_key = "model_state_dict" if "model_state_dict" in ckpt else "model"
    model = MemoryPFN.from_config(ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt[sd_key], strict=True)

    gate = None
    if "unified_gate_7d" in ckpt:
        gate = AdaptiveGate(in_dim=7).to(device).eval()
        gate.load_state_dict(ckpt["unified_gate_7d"], strict=True)
    return model, gate, ckpt["config"]


def resolve_wikitext_test(explicit: Optional[str], data_root: Optional[Path] = None) -> Path:
    if explicit:
        return Path(explicit)
    root = data_root if data_root is not None else data_dir("wikitext103_raw")
    for name in ("wiki.test.raw", "test.txt", "wiki.test.tokens"):
        cand = root / name
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"no raw WikiText-103 test split under {root}; pass --wt103_test explicitly"
    )


@torch.no_grad()
def _summarize(
    mem_lp: torch.Tensor,
    base_lp: torch.Tensor,
    base_ent: torch.Tensor,
    base_pmax: torch.Tensor,
    pfn_ent: torch.Tensor,
    pfn_pmax: torch.Tensor,
    ptr_gate: torch.Tensor,
    s_match: torch.Tensor,
    gate: Optional[AdaptiveGate],
    device: torch.device,
    per_token_rctx: bool = False,
) -> Dict[str, float]:
    grid = evaluate_joint_ppl(base_lp, mem_lp, lambdas=FULL_LAMBDAS)
    res = {
        "base_ppl": round(grid["base_ppl"], 4),
        "standalone_ppl": round(grid["standalone_ppl"], 4),
        "fixed_best_ppl": round(grid["best_joint_ppl"], 4),
        "fixed_best_lambda": grid["best_lambda"],
    }
    if gate is not None:
        feats = build_gate_features(
            base_ent, base_pmax, pfn_ent, pfn_pmax, ptr_gate, has_ctx=True, s_match=s_match
        )
        if per_token_rctx:
            feats[:, 5] = (s_match.abs() > 1e-8).float()
        g = eval_gate(gate, feats, base_lp, mem_lp, device)
        res["gate_ppl"] = round(g["gate_test_ppl"], 4)
        res["gate_lam_mean"] = round(g["gate_lam_mean"], 4)
    return res


@torch.no_grad()
def eval_stride512(
    model: MemoryPFN,
    gate: Optional[AdaptiveGate],
    nvme_dir: Path,
    meta: dict,
    device: torch.device,
    wt103_test: Optional[str] = None,
):
    base_name = meta["model_name"]
    layer_idx = int(meta["layer_idx"])
    D = int(meta["d_model"])
    n_contig = int(meta["contig_tokens"])
    chunk_len = int(meta["chunk_len"])

    tok = AutoTokenizer.from_pretrained(base_name)
    base_lm = AutoModelForCausalLM.from_pretrained(base_name).to(device).eval()
    capturer = MLPInputCapturer(base_lm, layer_idx=layer_idx)

    test_text = resolve_wikitext_test(wt103_test).read_text(encoding="utf-8")
    all_ids: List[int] = []
    for s in range(0, len(test_text), 200_000):
        all_ids.extend(tok.encode(test_text[s : s + 200_000], add_special_tokens=False))
    ids_t = torch.tensor(all_ids, dtype=torch.long)
    seq_len = ids_t.numel()
    max_len, stride = 1024, 512

    win_q, win_y, win_blp, win_ent, win_pmax = [], [], [], [], []
    prev_end = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_len, seq_len)
        trg_len = end - prev_end
        n_win = end - begin
        if n_win < 2:
            break
        use_len = min(trg_len, n_win - 1)
        inp = ids_t[begin:end].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = base_lm(input_ids=inp, use_cache=False).logits
        logits = logits[0, n_win - 1 - use_len : n_win - 1, :].float()
        y = inp[0, n_win - use_len : n_win]
        h = capturer.captured[0, n_win - 1 - use_len : n_win - 1, :].detach().to(torch.float16).cpu()
        lsm = F.log_softmax(logits, dim=-1)
        probs = torch.exp(lsm)
        win_q.append(h)
        win_y.append(y.cpu())
        win_blp.append(lsm.gather(1, y.unsqueeze(1)).squeeze(1).cpu())
        win_ent.append((-(probs * lsm).sum(dim=-1)).cpu())
        win_pmax.append(probs.max(dim=-1).values.cpu())
        prev_end = end
        if end == seq_len:
            break

    capturer.close()
    del base_lm
    torch.cuda.empty_cache()

    b_lp_all = torch.cat(win_blp)
    b_ent_all = torch.cat(win_ent)
    b_pmax_all = torch.cat(win_pmax)
    print(
        f"[stride-512] {len(win_q)} windows ({b_lp_all.numel():,} tokens), "
        f"base PPL={math.exp(-b_lp_all.mean().item()):.3f}",
        flush=True,
    )

    idx = torch.load(nvme_dir / "hybrid_256_index.pt", map_location="cpu", weights_only=False)
    test_top = idx["test_top"].numpy()
    keys_mm = np.memmap(nvme_dir / "contig_keys.f16.mmap", mode="r", dtype=np.float16, shape=(n_contig, D))
    vals_mm = np.memmap(nvme_dir / "contig_vals.i32.mmap", mode="r", dtype=np.int32, shape=(n_contig,))

    past_h = torch.cat(win_q, dim=0)
    past_y = torch.cat(win_y, dim=0)

    def _chunks(cids, n_rows):
        k = np.concatenate(
            [np.array(keys_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in cids], axis=0
        )[:n_rows]
        v = np.concatenate(
            [np.array(vals_mm[int(c) * chunk_len : (int(c) + 1) * chunk_len], copy=True) for c in cids], axis=0
        )[:n_rows]
        return torch.from_numpy(k), torch.from_numpy(v)

    out: Dict[str, dict] = {}
    for mode in ("corpus_16384", "hybrid_16384"):
        mem_lp, p_ent, p_pmax, p_g, sm = [], [], [], [], []
        cursor = 0
        for wi in range(len(win_q)):
            q_h = win_q[wi].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            y_t = win_y[wi].to(device=device, dtype=torch.long)
            top_i = min((cursor + 1) // 512, len(test_top) - 1)
            assert top_i * 512 <= cursor + 1

            if mode == "corpus_16384":
                ch, cw = _chunks(test_top[top_i, :64], 16384)
                ch = ch.to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                cw = cw.to(device=device, dtype=torch.long).unsqueeze(0)
                cm = corpus_meta(ch.shape[1]).to(device).unsqueeze(0)
            else:
                ep_len = min(8192, cursor)
                rem = 16384 - ep_len
                n_c = (rem + chunk_len - 1) // chunk_len
                ch_c, cw_c = _chunks(test_top[top_i, :n_c], rem)
                cm_c = corpus_meta(ch_c.shape[0]).to(device)
                if ep_len > 0:
                    ch_e = past_h[cursor - ep_len : cursor].to(device=device, dtype=torch.bfloat16)
                    cw_e = past_y[cursor - ep_len : cursor].to(device=device, dtype=torch.long)
                    cm_e = episodic_meta(ep_len).to(device)
                    ch = torch.cat([ch_e, ch_c.to(device)], dim=0).unsqueeze(0)
                    cw = torch.cat([cw_e, cw_c.to(device)], dim=0).unsqueeze(0)
                    cm = torch.cat([cm_e, cm_c], dim=0).unsqueeze(0)
                else:
                    ch = ch_c.to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                    cw = cw_c.to(device=device, dtype=torch.long).unsqueeze(0)
                    cm = cm_c.unsqueeze(0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp, aux = model(q_h, ch, cw, cm, return_aux=True)
            lp_f = lp.squeeze(0).float()
            pf = torch.exp(lp_f)
            mem_lp.append(lp_f.gather(1, y_t.unsqueeze(1)).squeeze(1).cpu())
            p_ent.append((-(pf * lp_f).sum(dim=-1)).cpu())
            p_pmax.append(pf.max(dim=-1).values.cpu())
            p_g.append(aux["ptr_gate"].squeeze(0).float().cpu())
            sm.append(aux["s_match"].squeeze(0).float().cpu())
            cursor += len(y_t)

        ml = torch.cat(mem_lp)
        res = _summarize(
            ml, b_lp_all, b_ent_all, b_pmax_all,
            torch.cat(p_ent), torch.cat(p_pmax), torch.cat(p_g), torch.cat(sm),
            gate, device,
        )
        out[mode] = res
        print(f"  [stride-512:{mode}] {res}", flush=True)
    return out


@torch.no_grad()
def eval_ood_domain(model: MemoryPFN, gate, dom: str, ood_dir: Path, meta: dict, device: torch.device, ep_m: int = 32768):
    tag = meta["model_name"].replace("/", "_")
    layer_idx = int(meta["layer_idx"])
    payload = torch.load(ood_dir / f"{dom}_{tag}_L{layer_idx}_T180000.pt", map_location="cpu", weights_only=False)
    unc = torch.load(ood_dir / f"{dom}_{tag}_L{layer_idx}_unc.pt", map_location="cpu", weights_only=False)

    ks = payload["keys"]
    vs = payload["vals"].long()
    blp = payload["base_target_logp"].float()
    b_ent = unc.get("base_entropy", unc["ent"]).float()
    b_pmax = unc.get("base_pmax", unc["pmax"]).float()
    block_tokens = int(payload.get("block_tokens", 511))

    mem_lp, b_lps, b_ents, b_pmaxs, p_ent, p_pmax, p_g, sm_all = [], [], [], [], [], [], [], []
    for st_b, ed_b in payload["doc_block_ranges"]:
        for bi in range(st_b, ed_b):
            s_tok = bi * block_tokens
            e_tok = s_tok + block_tokens
            q_h = ks[s_tok:e_tok].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
            y_t = vs[s_tok:e_tok].to(device=device, dtype=torch.long)

            ep_avail = s_tok - st_b * block_tokens
            ep_len = min(ep_m, ep_avail)
            if ep_len == 0:
                ch = cw = cm = None
                has_ctx = False
            else:
                ch = ks[s_tok - ep_len : s_tok].to(device=device, dtype=torch.bfloat16).unsqueeze(0)
                cw = vs[s_tok - ep_len : s_tok].to(device=device, dtype=torch.long).unsqueeze(0)
                cm = episodic_meta(ep_len).to(device).unsqueeze(0)
                has_ctx = True

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp, aux = model(q_h, ch, cw, cm, return_aux=True)
            lp_f = lp.squeeze(0).float()
            pf = torch.exp(lp_f)
            mem_lp.append(lp_f.gather(1, y_t.unsqueeze(1)).squeeze(1).cpu())
            b_lps.append(blp[s_tok:e_tok])
            b_ents.append(b_ent[s_tok:e_tok])
            b_pmaxs.append(b_pmax[s_tok:e_tok])
            p_ent.append((-(pf * lp_f).sum(dim=-1)).cpu())
            p_pmax.append(pf.max(dim=-1).values.cpu())
            p_g.append(aux["ptr_gate"].squeeze(0).float().cpu())
            sm_all.append(aux["s_match"].squeeze(0).float().cpu() if has_ctx and "s_match" in aux
                          else torch.zeros(block_tokens, dtype=torch.float32))

    bl, ml = torch.cat(b_lps), torch.cat(mem_lp)
    sm_cat = torch.cat(sm_all)
    res = _summarize(
        ml, bl, torch.cat(b_ents), torch.cat(b_pmaxs),
        torch.cat(p_ent), torch.cat(p_pmax), torch.cat(p_g), sm_cat,
        gate, device, per_token_rctx=True,
    )
    print(f"  [ood:{dom:14s}] {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument("--ood", type=str, default=None, help="precomputed OOD caches (default: $PFN_DATA_DIR/ood_benchmarks)")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--domains", type=str, default="pg19_books,arxiv_papers,pubmed_papers")
    ap.add_argument("--wt103_test", type=str, default=None, help="raw WikiText-103 test split")
    ap.add_argument("--skip_stride", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    nvme_dir = Path(args.data) if args.data else data_dir("gpt2large_wt103")
    ood_dir = Path(args.ood) if args.ood else data_dir("ood_benchmarks")
    meta = __import__("json").loads((nvme_dir / "meta.json").read_text(encoding="utf-8"))

    model, gate, _ = load_reader(Path(args.ckpt), device)
    results: Dict[str, dict] = {}
    if not args.skip_stride:
        results["stride512"] = eval_stride512(model, gate, nvme_dir, meta, device, args.wt103_test)
    for dom in args.domains.split(","):
        results[dom.strip()] = eval_ood_domain(model, gate, dom.strip(), ood_dir, meta, device)

    out = Path(args.out) if args.out else Path(args.ckpt).parent / "stride_and_ood.json"
    out.write_text(__import__("json").dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
