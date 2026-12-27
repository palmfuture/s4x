#!/usr/bin/env python3
# Copyright 2026 palmfuture labs / S4X Authors
# SPDX-License-Identifier: Apache-2.0
"""
S4X-KV Decisive 5-Way Quality Showdown (`s4x_kv_decisive_showdown.py`)

Eliminates single-document 511-token sampling noise by evaluating >= 8,192 scored
positions across 16 diverse non-repeating documents (8 EN + 4 Python Code + 4 Thai):
  - Contenders (exact 5 vs BF16 oracle):
      1. FP8_E4M3          (8.125 bpw pure / 8.16 bpw hybrid) — target baseline
      2. S4X_KV_v1         (4.3125 bpw pure, K4V4, normative RHT-64 K + RHT-128 V)
      3. S4X_KV_v1_Refit   (4.3125 bpw pure, K4V4 + empirical IP scale refit, +0 B)
      4. S4X_KV_v1p1_K5V4  (4.8125 bpw pure, 5-bit symmetric LM5 K + 4-bit LM4 V)
      5. S4X_KV_v1p1_K4V5  (4.8125 bpw pure, 4-bit LM4 K + 5-bit symmetric LM5 V)
  - Reports:
      * Per-document & 64-token-block paired bootstrap 95% CI of Delta KL vs FP8_E4M3
      * Paired KL ratio vs FP8_E4M3 (95% CI)
      * Paired Top-1 agreement vs BF16 and exact McNemar p vs FP8_E4M3 over all 8,192 tokens
      * Per-domain breakdown (EN 4,096 / Code 2,048 / TH 2,048) + K_SQNR / V_SQNR (dB)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

DEVICE = torch.device("cuda")

# Normative S4X-KV v1 constants (exact match to kernels/s4x_kv_v1_common.h)
SIGN_K64 = 0x44A5A749A05FE493
SIGN_V64 = 0x036DF10C74A991E2
SIGN_V128_LO = 0x561361169951AF8B
SIGN_V128_HI = 0xDAC3B5633BC507E7

LM4_CENTROIDS = [
    -2.7359414, -2.0729091, -1.6221353, -1.2602135,
    -0.9459190, -0.6596904, -0.3900546, -0.1291219,
    +0.1291219, +0.3900546, +0.6596904, +0.9459190,
    +1.2602135, +1.6221353, +2.0729091, +2.7359414,
]

# 5-bit symmetric Gaussian Lloyd-Max (32 levels = 1 Sign bit + 16 positive magnitudes -> single 16-lane __shfl_sync LUT!)
LM5_POS_MAG = [
    0.0659029, 0.1981239, 0.3315916, 0.4671989,
    0.6059586, 0.7490597, 0.8979516, 1.0544634,
    1.2209876, 1.4007978, 1.5985869, 1.8214451,
    2.0809093, 2.3976357, 2.8152354, 3.4590903,
]
LM5_CENTROIDS = [-x for x in reversed(LM5_POS_MAG)] + LM5_POS_MAG

METHODS = [
    "BF16",
    "FP8_E4M3",
    "S4X_KV_v1",
    "S4X_KV_v1_Refit",
    "S4X_KV_v1p1_K5V4",
    "S4X_KV_v1p1_K4V5",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _hadamard(n: int, device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(float(n))).to(device)


def _rht_from_mask(n: int, lo: int, hi: int, device: torch.device) -> torch.Tensor:
    signs = [1.0 if (((lo >> i) & 1) if i < 64 else ((hi >> (i - 64)) & 1)) else -1.0 for i in range(n)]
    return torch.tensor(signs, dtype=torch.float32, device=device)[:, None] * _hadamard(n, device)


def clone_cache(cache: DynamicCache) -> DynamicCache:
    out = DynamicCache()
    if hasattr(cache, "layers") and len(cache.layers) > 0:
        for i, lyr in enumerate(cache.layers):
            if lyr.keys is not None and lyr.values is not None:
                out.update(lyr.keys.clone(), lyr.values.clone(), i)
    else:
        for i, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
            out.update(k.clone(), v.clone(), i)
    return out


def get_cache_layers(cache: DynamicCache):
    if hasattr(cache, "layers") and len(cache.layers) > 0:
        return len(cache.layers), (lambda i: (cache.layers[i].keys, cache.layers[i].values)), (
            lambda i, k, v: (setattr(cache.layers[i], "keys", k), setattr(cache.layers[i], "values", v))
        )
    return len(cache.key_cache), (lambda i: (cache.key_cache[i], cache.value_cache[i])), (
        lambda i, k, v: (cache.key_cache.__setitem__(i, k), cache.value_cache.__setitem__(i, v))
    )


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact two-sided binomial p-value for Bin(n, 0.5)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        return float(min(1.0, 2.0 * tail))
    # Continuity-corrected normal approximation for very large n
    z = (abs(b - c) - 1.0) / math.sqrt(n)
    return float(math.erfc(z / math.sqrt(2.0)))


def paired_bootstrap_ci(
    vals_a: np.ndarray, vals_b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """Paired bootstrap of (A - B) and (A / B) over identical blocks/documents."""
    rng = np.random.default_rng(seed)
    n = len(vals_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    ma = vals_a[idx].mean(axis=1)
    mb = vals_b[idx].mean(axis=1)
    diff = ma - mb
    ratio = ma / np.maximum(mb, 1e-12)
    return {
        "mean_a": round(float(vals_a.mean()), 6),
        "ci95_a": [round(float(np.percentile(ma, 2.5)), 6), round(float(np.percentile(ma, 97.5)), 6)],
        "delta_vs_fp8": round(float(vals_a.mean() - vals_b.mean()), 6),
        "delta_ci95": [round(float(np.percentile(diff, 2.5)), 6), round(float(np.percentile(diff, 97.5)), 6)],
        "ratio_vs_fp8": round(float(vals_a.mean() / max(float(vals_b.mean()), 1e-12)), 4),
        "ratio_ci95": [round(float(np.percentile(ratio, 2.5)), 4), round(float(np.percentile(ratio, 97.5)), 4)],
    }


class KVQuantOpsShowdown:
    def __init__(self, head_dim: int, device: torch.device):
        self.head_dim = head_dim
        self.rot_v = 128 if (head_dim % 128 == 0) else 64
        self.RK64 = _rht_from_mask(64, SIGN_K64, 0, device)
        self.RK64_T = self.RK64.t().contiguous()
        self.RV = _rht_from_mask(128, SIGN_V128_LO, SIGN_V128_HI, device) if self.rot_v == 128 else _rht_from_mask(64, SIGN_V64, 0, device)
        self.RV_T = self.RV.t().contiguous()
        self.lm4 = torch.tensor(LM4_CENTROIDS, dtype=torch.float32, device=device)
        self.lm4_mid = 0.5 * (self.lm4[:-1] + self.lm4[1:])
        self.lm5 = torch.tensor(LM5_CENTROIDS, dtype=torch.float32, device=device)
        self.lm5_mid = 0.5 * (self.lm5[:-1] + self.lm5[1:])

    def _refit_scale(self, x: torch.Tensor, c: torch.Tensor, rms_raw: torch.Tensor) -> torch.Tensor:
        dot_xc = (x * c).sum(dim=-1, keepdim=True)
        norm_x2 = x.pow(2).sum(dim=-1, keepdim=True)
        s_ip = norm_x2 / dot_xc.clamp(min=1e-8)
        s_clamped = torch.clamp(s_ip, min=rms_raw * 0.95, max=rms_raw * 1.08)
        return s_clamped.to(torch.float16).to(torch.float32)

    def quant_fp8(self, x: torch.Tensor) -> torch.Tensor:
        s0, dt = x.shape, x.dtype
        xf = x.to(torch.float32).reshape(-1, 128)
        sc = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8)
        q = (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
        return (q * sc).reshape(s0).to(dt)

    def quant_s4x_v_tok(self, x: torch.Tensor, bits: int = 4, refit: bool = False) -> torch.Tensor:
        s0, dt = x.shape, x.dtype
        xr = x.to(torch.float32).reshape(-1, self.rot_v) @ self.RV
        rms_raw = xr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        rms = rms_raw.to(torch.float16).to(torch.float32)
        if bits == 5:
            c = self.lm5[torch.searchsorted(self.lm5_mid, (xr / rms).contiguous())]
        else:
            c = self.lm4[torch.searchsorted(self.lm4_mid, (xr / rms).contiguous())]
        scale = self._refit_scale(xr, c, rms_raw) if refit else rms
        q = (c * scale) @ self.RV_T
        return q.reshape(s0).to(dt)

    def quant_s4x_k_page64(self, x: torch.Tensor, bits: int = 4, refit: bool = False) -> torch.Tensor:
        B, H, T, D = x.shape
        dt = x.dtype
        n_pages = T // 64
        if n_pages == 0:
            return x
        xp = x[:, :, : n_pages * 64, :].to(torch.float32).view(B, H, n_pages, 64, D).permute(0, 1, 2, 4, 3).contiguous()
        mu = xp.mean(dim=-1, keepdim=True).to(torch.float16).to(torch.float32)
        xc = xp - mu
        xrot = xc.reshape(-1, 64) @ self.RK64
        rms_raw = xrot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        rms = rms_raw.to(torch.float16).to(torch.float32)
        if bits == 5:
            c = self.lm5[torch.searchsorted(self.lm5_mid, (xrot / rms).contiguous())]
        else:
            c = self.lm4[torch.searchsorted(self.lm4_mid, (xrot / rms).contiguous())]
        scale = self._refit_scale(xrot, c, rms_raw) if refit else rms
        q = (c * scale) @ self.RK64_T
        q = q.view_as(xc) + mu
        return q.permute(0, 1, 2, 4, 3).reshape(B, H, n_pages * 64, D).to(dt)

    def quant_kv_pair(
        self, k: torch.Tensor, v: torch.Tensor, method: str, sink: int, win: int
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float, float, float]:
        if method == "BF16":
            return k, v, 0.0, 1.0, 0.0, 1.0
        T = k.shape[2]
        q_start = sink
        q_end = max(q_start, T - win)
        n_q = ((q_end - q_start) // 64) * 64
        if n_q <= 0:
            return k, v, 0.0, 1.0, 0.0, 1.0
        q_hi = q_start + n_q
        ks = k[:, :, q_start:q_hi, :]
        vs = v[:, :, q_start:q_hi, :]

        if method == "FP8_E4M3":
            kq, vq = self.quant_fp8(ks), self.quant_fp8(vs)
        elif method == "S4X_KV_v1":
            kq = self.quant_s4x_k_page64(ks, bits=4, refit=False)
            vq = self.quant_s4x_v_tok(vs, bits=4, refit=False)
        elif method == "S4X_KV_v1_Refit":
            kq = self.quant_s4x_k_page64(ks, bits=4, refit=True)
            vq = self.quant_s4x_v_tok(vs, bits=4, refit=True)
        elif method == "S4X_KV_v1p1_K5V4":
            kq = self.quant_s4x_k_page64(ks, bits=5, refit=False)
            vq = self.quant_s4x_v_tok(vs, bits=4, refit=False)
        elif method == "S4X_KV_v1p1_K4V5":
            kq = self.quant_s4x_k_page64(ks, bits=4, refit=False)
            vq = self.quant_s4x_v_tok(vs, bits=5, refit=False)
        else:
            raise ValueError(f"Unknown method: {method}")

        kf, kqf = ks.float(), kq.float()
        vf, vqf = vs.float(), vq.float()
        k_err = (kf - kqf).pow(2).sum().item()
        k_sig = kf.pow(2).sum().item()
        v_err = (vf - vqf).pow(2).sum().item()
        v_sig = vf.pow(2).sum().item()

        k_out = k.clone()
        v_out = v.clone()
        k_out[:, :, q_start:q_hi, :] = kq
        v_out[:, :, q_start:q_hi, :] = vq
        return k_out, v_out, k_err, k_sig, v_err, v_sig


def effective_kv_bpw(method: str, T: int, sink: int, win: int) -> float:
    core = {
        "BF16": 16.0,
        "FP8_E4M3": 8.125,
        "S4X_KV_v1": 4.3125,
        "S4X_KV_v1_Refit": 4.3125,
        "S4X_KV_v1p1_K5V4": 4.8125,
        "S4X_KV_v1p1_K4V5": 4.8125,
    }[method]
    n_q = ((max(0, T - sink - win)) // 64) * 64
    frac = n_q / max(T, 1)
    return round(frac * core + (1.0 - frac) * 16.0, 3)


def build_multidomain_long_docs(
    tokenizer, target_len: int, n_en: int = 8, n_code: int = 4, n_th: int = 4
) -> List[Tuple[str, List[int]]]:
    """
    Build `n_en + n_code + n_th` strictly non-repeating independent documents of exact length `target_len`.
    Returns list of `(domain, token_ids)`.
    """
    from datasets import load_dataset

    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    docs: List[Tuple[str, List[int]]] = []

    def pack_n_docs(text_iter, domain: str, count: int) -> None:
        buf: List[int] = []
        made = 0
        for txt in text_iter:
            if not txt or len(txt.strip()) < 100:
                continue
            buf.extend(tokenizer.encode(txt, add_special_tokens=False))
            buf.append(eos)
            while len(buf) >= target_len and made < count:
                docs.append((domain, buf[:target_len]))
                buf = buf[target_len:]
                made += 1
            if made >= count:
                break
        assert made == count, f"Only packed {made}/{count} docs of len {target_len} for {domain}!"

    # 1. English: wikimedia/wikipedia 20231101.en (long non-repeating EN articles, namespace/name safe)
    def en_iter():
        ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
        for i, row in enumerate(ds):
            if i < 2000:
                continue
            yield row["text"]

    pack_n_docs(en_iter(), "en", n_en)

    # 2. Python Code: flytech/python-codes-25k (MIT, non-repeating code)
    def code_iter():
        ds = load_dataset("flytech/python-codes-25k", split="train", streaming=True)
        for i, row in enumerate(ds):
            if i < 500:  # skip first 500 used in short md64k
                continue
            yield f"# {row.get('instruction', '')}\n{row.get('output', '')}\n"

    pack_n_docs(code_iter(), "code", n_code)

    # 3. Thai: wikimedia/wikipedia 20231101.th indices >= 6000 (non-repeating Thai articles)
    def th_iter():
        ds = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
        for i, row in enumerate(ds):
            if i < 6000:
                continue
            yield row["text"]

    pack_n_docs(th_iter(), "th", n_th)
    return docs


@torch.no_grad()
def run_showdown(
    model,
    tokenizer,
    ops: KVQuantOpsShowdown,
    contexts: List[int],
    n_en: int,
    n_code: int,
    n_th: int,
    tail_len: int = 512,
    prefill_chunk: int = 2048,
) -> Dict[str, Any]:
    out: Dict[str, Any] = OrderedDict()
    panels = [("pure_0s_0w", 0, 0), ("hybrid_16s_128w", 16, 128)]

    for T in contexts:
        prefix_len = T - tail_len
        log(f"Building {n_en+n_code+n_th} non-repeating docs (EN={n_en}, Code={n_code}, TH={n_th}) at T={T} ({(n_en+n_code+n_th)*(tail_len-1)} scored tokens)...")
        docs = build_multidomain_long_docs(tokenizer, T, n_en=n_en, n_code=n_code, n_th=n_th)

        # Store per-doc & per-64-tok-block KL, per-token top1 match, and SQNR accumulators
        panel_store: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for pname, _, _ in panels:
            panel_store[pname] = {
                m: {
                    "doc_kl": [],
                    "doc_dom": [],
                    "block_kl": [],
                    "top1_match_bf16": [],
                    "top5_match_bf16": [],
                    "nll_sum": 0.0,
                    "n_tok": 0,
                    "k_err": 0.0,
                    "k_sig": 0.0,
                    "v_err": 0.0,
                    "v_sig": 0.0,
                }
                for m in METHODS
            }

        for di, (dom, ids) in enumerate(docs):
            prefix = torch.tensor([ids[:prefix_len]], dtype=torch.long, device=DEVICE)
            tail = torch.tensor([ids[prefix_len:]], dtype=torch.long, device=DEVICE)
            targets = tail[0, 1:]  # [tail_len - 1]

            # 1. Chunked BF16 prefill of prefix ONCE per document
            base_cache = DynamicCache()
            for p0 in range(0, prefix_len, prefill_chunk):
                p1 = min(p0 + prefill_chunk, prefix_len)
                out_p = model(input_ids=prefix[:, p0:p1], past_key_values=base_cache, use_cache=True)
                base_cache = out_p.past_key_values
                del out_p

            # 2. BF16 reference logits on tail ONCE per document
            ref_cache = clone_cache(base_cache)
            ref_logits = model(input_ids=tail, past_key_values=ref_cache, use_cache=True).logits[0, :-1].float()
            del ref_cache
            ref_logp = F.log_softmax(ref_logits, dim=-1)
            ref_p = ref_logp.exp()
            ref_top1 = ref_logits.argmax(dim=-1)
            del ref_logits

            n_layers, get_kv, set_kv = get_cache_layers(base_cache)

            for pname, sink, win in panels:
                for m in METHODS:
                    st = panel_store[pname][m]
                    if m == "BF16":
                        cand_logp = ref_logp
                        cand_top1 = ref_top1
                        top5_hit = torch.ones_like(ref_top1, dtype=torch.bool)
                    else:
                        q_cache = clone_cache(base_cache)
                        _, q_get, q_set = get_cache_layers(q_cache)
                        for li in range(n_layers):
                            k_l, v_l = q_get(li)
                            kq, vq, ke, ks, ve, vs = ops.quant_kv_pair(k_l, v_l, m, sink, win)
                            q_set(li, kq, vq)
                            st["k_err"] += ke
                            st["k_sig"] += ks
                            st["v_err"] += ve
                            st["v_sig"] += vs
                        cand_logits = model(input_ids=tail, past_key_values=q_cache, use_cache=True).logits[0, :-1].float()
                        del q_cache
                        cand_logp = F.log_softmax(cand_logits, dim=-1)
                        cand_top1 = cand_logits.argmax(dim=-1)
                        top5_idx = cand_logits.topk(5, dim=-1).indices
                        top5_hit = (top5_idx == ref_top1.unsqueeze(-1)).any(dim=-1)
                        del cand_logits

                    tok_kl = (ref_p * (ref_logp - cand_logp)).sum(dim=-1).clamp(min=0.0)  # [511]
                    tok_nll = -cand_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

                    st["doc_kl"].append(float(tok_kl.mean().item()))
                    st["doc_dom"].append(dom)
                    # 8 blocks of ~64 tokens per doc (511 -> 7*64 + 63)
                    for b0 in range(0, len(tok_kl), 64):
                        st["block_kl"].append(float(tok_kl[b0 : b0 + 64].mean().item()))
                    st["top1_match_bf16"].extend((cand_top1 == ref_top1).cpu().tolist())
                    st["top5_match_bf16"].extend(top5_hit.cpu().tolist())
                    st["nll_sum"] += float(tok_nll.sum().item())
                    st["n_tok"] += int(len(targets))
                    if m != "BF16":
                        del cand_logp, cand_top1, top5_hit

            del base_cache, ref_logp, ref_p, ref_top1, prefix, tail, targets
            torch.cuda.empty_cache()
            if (di + 1) % 4 == 0 or (di + 1) == len(docs):
                log(f"  [T={T}] completed doc {di+1}/{len(docs)} ({dom})")

        # Aggregate paired stats vs FP8_E4M3
        ctx_rep: Dict[str, Any] = OrderedDict()
        ctx_rep["n_docs"] = len(docs)
        ctx_rep["scored_positions"] = len(docs) * (tail_len - 1)
        ctx_rep["panels"] = OrderedDict()

        for pname, sink, win in panels:
            fp8_st = panel_store[pname]["FP8_E4M3"]
            fp8_doc = np.array(fp8_st["doc_kl"], dtype=np.float64)
            fp8_blk = np.array(fp8_st["block_kl"], dtype=np.float64)
            fp8_t1 = np.array(fp8_st["top1_match_bf16"], dtype=np.int32)

            p_out: Dict[str, Any] = OrderedDict()
            log(f"=== SUMMARY T={T} [{pname}] ({ctx_rep['scored_positions']} scored tokens, {len(docs)} docs) ===")
            for m in METHODS:
                st = panel_store[pname][m]
                m_doc = np.array(st["doc_kl"], dtype=np.float64)
                m_blk = np.array(st["block_kl"], dtype=np.float64)
                m_t1 = np.array(st["top1_match_bf16"], dtype=np.int32)
                m_t5 = np.array(st["top5_match_bf16"], dtype=np.int32)

                doc_ci = paired_bootstrap_ci(m_doc, fp8_doc, n_boot=10000, seed=42)
                blk_ci = paired_bootstrap_ci(m_blk, fp8_blk, n_boot=10000, seed=42)

                # McNemar vs FP8 on Top-1 agreement with BF16
                b_reg = int(((fp8_t1 == 1) & (m_t1 == 0)).sum())  # FP8 right, method wrong
                c_imp = int(((fp8_t1 == 0) & (m_t1 == 1)).sum())  # FP8 wrong, method right
                mcn_p = exact_mcnemar_p(b_reg, c_imp)

                # Per-domain KL
                dom_kl: Dict[str, float] = {}
                for dom_name in ("en", "code", "th"):
                    vals = [kl for kl, d in zip(st["doc_kl"], st["doc_dom"]) if d == dom_name]
                    if vals:
                        dom_kl[dom_name] = round(float(np.mean(vals)), 6)

                k_sqnr = 99.0 if m == "BF16" else round(10.0 * math.log10(max(st["k_sig"], 1e-12) / max(st["k_err"], 1e-12)), 2)
                v_sqnr = 99.0 if m == "BF16" else round(10.0 * math.log10(max(st["v_sig"], 1e-12) / max(st["v_err"], 1e-12)), 2)
                eff_b = effective_kv_bpw(m, prefix_len, sink, win)
                ppl = round(math.exp(st["nll_sum"] / max(st["n_tok"], 1)), 4)
                t1_pct = round(100.0 * float(m_t1.mean()), 2)
                t5_pct = round(100.0 * float(m_t5.mean()), 2)

                p_out[m] = {
                    "eff_bpw": eff_b,
                    "compression_vs_bf16": round(16.0 / eff_b, 2),
                    "kl_mean": doc_ci["mean_a"],
                    "kl_ci95_doc": doc_ci["ci95_a"],
                    "delta_kl_vs_fp8": doc_ci["delta_vs_fp8"],
                    "delta_kl_ci95_doc": doc_ci["delta_ci95"],
                    "delta_kl_ci95_blk64": blk_ci["delta_ci95"],
                    "ratio_vs_fp8": doc_ci["ratio_vs_fp8"],
                    "ratio_ci95_doc": doc_ci["ratio_ci95"],
                    "domain_kl": dom_kl,
                    "ppl": ppl,
                    "top1_pct": t1_pct,
                    "top5_pct": t5_pct,
                    "top1_vs_fp8_delta_pp": round(t1_pct - round(100.0 * float(fp8_t1.mean()), 2), 2),
                    "top1_vs_fp8_mcnemar": {"b_fp8_only": b_reg, "c_method_only": c_imp, "p_value": round(mcn_p, 6)},
                    "k_sqnr_db": k_sqnr,
                    "v_sqnr_db": v_sqnr,
                }
                log(
                    f"  {m:18s} | {eff_b:5.2f}b ({16.0/eff_b:4.2f}x) | KL={doc_ci['mean_a']:.6f} "
                    f"dFP8={doc_ci['delta_vs_fp8']:+.6f} {doc_ci['delta_ci95']} (x{doc_ci['ratio_vs_fp8']:.3f}) | "
                    f"Top1={t1_pct:6.2f}% (p={mcn_p:.4f}) | K={k_sqnr:5.2f}dB V={v_sqnr:5.2f}dB"
                )
            ctx_rep["panels"][pname] = p_out
        out[str(T)] = ctx_rep
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="S4X-KV Decisive 5-Way Showdown (>=8K scored positions, paired CI vs FP8)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--contexts", default="4096,16384")
    ap.add_argument("--n-en", type=int, default=8)
    ap.add_argument("--n-code", type=int, default=4)
    ap.add_argument("--n-th", type=int, default=4)
    ap.add_argument("--tail-len", type=int, default=512)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    log(f"Loading model {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForMultimodalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(DEVICE)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(DEVICE)
    model.eval()

    cfg = getattr(model.config, "text_config", model.config)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    ops = KVQuantOpsShowdown(head_dim=head_dim, device=DEVICE)

    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    results = run_showdown(
        model, tokenizer, ops, contexts,
        n_en=args.n_en, n_code=args.n_code, n_th=args.n_th, tail_len=args.tail_len,
    )
    payload = {
        "suite": "s4x_kv_decisive_showdown_v1",
        "model": args.model,
        "head_dim": head_dim,
        "doc_mix": {"en": args.n_en, "code": args.n_code, "th": args.n_th},
        "tail_len": args.tail_len,
        "scored_positions_per_ctx": (args.n_en + args.n_code + args.n_th) * (args.tail_len - 1),
        "contexts": results,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(payload, indent=2) + "\n")
    log(f"Saved decisive showdown -> {args.output}")
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
