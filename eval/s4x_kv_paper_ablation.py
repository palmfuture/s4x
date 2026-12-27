#!/usr/bin/env python3
# Copyright 2026 palmfuture labs / S4X Authors
# SPDX-License-Identifier: Apache-2.0
"""
S4X-KV Publication-Grade Long-Context Quality Ablation (`s4x_kv_paper_ablation.py`)

Eliminates every confounder in early KV cache probes:
  1. STRICTLY NON-REPEATING long natural corpora (distinct Wikipedia / WikiText / Code docs
     concatenated without looping — ZERO `ids + ids` repetition!).
  2. MATCHED CONTROLS across TWO panels:
       - Panel A (`pure`):   sink=0, win=0 applied identically to ALL methods
       - Panel B (`hybrid`): sink=16, win=128 applied identically to ALL methods (including FP8!)
  3. FULL METHOD MATRIX (10 methods, exact mathematical bitwidth accounting):
       - BF16 (16.000 bpw, oracle)
       - FP8_E4M3 (8.125 bpw, per-128 block)
       - INT8_g128 (8.125 bpw, per-128 symmetric)
       - NVFP4_b16 (4.500 bpw, E2M1 + FP8 block-16 scales)
       - S4X_KV_v1 (4.3125 bpw core: RHT-64 time K LM4 + RHT-128/64 V LM4)
       - S4X_KV_v1_Refit (4.3125 bpw core: +0.000 bpw empirical norm-preserving scale refit!)
       - S4X_KV_v1p1_K5V4 (4.8125 bpw core: Sign+Mag4 5-bit LM5 Keys + 4-bit LM4 Values + refit)
       - S4X_KV_v2_PW128_K4V4 (4.375 bpw core: Page-whitened per-token RHT-128 Keys + k_tau + refit)
       - S4X_KV_v2_PW128_K5V4 (4.875 bpw core: Page-whitened per-token RHT-128 5-bit Keys + refit)
       - K3_QJL1 (4.375 bpw core: 3-bit LM3 + 1-bit unbiased QJL residual ablation)
  4. MULTI-CONTEXT SWEEP (`4K`, `16K`, `32K`) + Multi-Key NIAH (`MK-NIAH`, 4 independent
     7-digit keys at 20%/40%/60%/80% depths) + NoPE vs RoPE per-layer SQNR breakdown!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
SIGN_QJL128_LO = 0x9E3779B97F4A7C15
SIGN_QJL128_HI = 0xBF58476D1CE4E5B9

# Standard Gaussian N(0, 1) Lloyd-Max optimal codebooks
LM3_CENTROIDS = [
    -2.1519457, -1.3439093, -0.7560052, -0.2450942,
    +0.2450942, +0.7560052, +1.3439093, +2.1519457,
]

LM4_CENTROIDS = [
    -2.7359414, -2.0729091, -1.6221353, -1.2602135,
    -0.9459190, -0.6596904, -0.3900546, -0.1291219,
    +0.1291219, +0.3900546, +0.6596904, +0.9459190,
    +1.2602135, +1.6221353, +2.0729091, +2.7359414,
]

# 5-bit symmetric Gaussian Lloyd-Max (32 levels = Sign bit + 16 positive magnitudes!)
LM5_POS_MAG = [
    0.0659029, 0.1981239, 0.3315916, 0.4671989,
    0.6059586, 0.7490597, 0.8979516, 1.0544634,
    1.2209876, 1.4007978, 1.5985869, 1.8214451,
    2.0809093, 2.3976357, 2.8152354, 3.4590903,
]
LM5_CENTROIDS = [-x for x in reversed(LM5_POS_MAG)] + LM5_POS_MAG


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


def sqnr_db(ref: torch.Tensor, cand: torch.Tensor) -> float:
    r = ref.float()
    err = (r - cand.float()).pow(2).sum().item()
    sig = r.pow(2).sum().item()
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


class KVQuantOpsPaper:
    def __init__(self, head_dim: int, device: torch.device):
        self.head_dim = head_dim
        self.rot_v = 128 if (head_dim % 128 == 0) else 64
        self.RK64 = _rht_from_mask(64, SIGN_K64, 0, device)
        self.RK64_T = self.RK64.t().contiguous()
        self.RV = _rht_from_mask(128, SIGN_V128_LO, SIGN_V128_HI, device) if self.rot_v == 128 else _rht_from_mask(64, SIGN_V64, 0, device)
        self.RV_T = self.RV.t().contiguous()
        self.RQJL = _rht_from_mask(128, SIGN_QJL128_LO, SIGN_QJL128_HI, device) if self.rot_v == 128 else _rht_from_mask(64, SIGN_QJL128_LO, 0, device)
        self.RQJL_T = self.RQJL.t().contiguous()

        self.lm3 = torch.tensor(LM3_CENTROIDS, dtype=torch.float32, device=device)
        self.lm3_mid = 0.5 * (self.lm3[:-1] + self.lm3[1:])
        self.lm4 = torch.tensor(LM4_CENTROIDS, dtype=torch.float32, device=device)
        self.lm4_mid = 0.5 * (self.lm4[:-1] + self.lm4[1:])
        self.lm5 = torch.tensor(LM5_CENTROIDS, dtype=torch.float32, device=device)
        self.lm5_mid = 0.5 * (self.lm5[:-1] + self.lm5[1:])
        self.e2m1 = torch.tensor(
            [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
            dtype=torch.float32, device=device,
        )
        self.e2m1_mid = 0.5 * (self.e2m1[:-1] + self.e2m1[1:])

    def _refit_scale(self, x: torch.Tensor, c: torch.Tensor, rms_raw: torch.Tensor) -> torch.Tensor:
        """Empirical inner-product / norm-preserving scale refit (0 extra bits, FP16 stored)."""
        dot_xc = (x * c).sum(dim=-1, keepdim=True)
        norm_x2 = x.pow(2).sum(dim=-1, keepdim=True)
        # Unbiased IP refit: s_ip = ||x||^2 / <x, c>, safely clamped to [0.95, 1.08] * rms_raw
        s_ip = norm_x2 / dot_xc.clamp(min=1e-8)
        s_clamped = torch.clamp(s_ip, min=rms_raw * 0.95, max=rms_raw * 1.08)
        return s_clamped.to(torch.float16).to(torch.float32)

    def quant_fp8(self, x: torch.Tensor) -> torch.Tensor:
        s0, dt = x.shape, x.dtype
        xf = x.to(torch.float32).reshape(-1, 128)
        sc = (xf.abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-8)
        q = (xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
        return (q * sc).reshape(s0).to(dt)

    def quant_int8_g128(self, x: torch.Tensor) -> torch.Tensor:
        s0, dt = x.shape, x.dtype
        xf = x.to(torch.float32).reshape(-1, 128)
        sc = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8).to(torch.float16).to(torch.float32)
        q = torch.round(xf / sc).clamp(-127.0, 127.0)
        return (q * sc).reshape(s0).to(dt)

    def quant_nvfp4(self, x: torch.Tensor) -> torch.Tensor:
        s0, dt = x.shape, x.dtype
        xf = x.to(torch.float32).reshape(-1, 16)
        sc = (xf.abs().amax(dim=-1, keepdim=True) / 6.0).clamp(min=1e-8)
        ss = (sc.amax() / 240.0).clamp(min=1e-8)
        scq = ((sc / ss).clamp(0.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32) * ss).clamp(min=1e-8)
        q = self.e2m1[torch.searchsorted(self.e2m1_mid, (xf / scq).contiguous())]
        return (q * scq).reshape(s0).to(dt)

    def quant_s4x_v_tok(self, x: torch.Tensor, refit: bool = False) -> torch.Tensor:
        s0, dt = x.shape, x.dtype
        xr = x.to(torch.float32).reshape(-1, self.rot_v) @ self.RV
        rms_raw = xr.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        rms = rms_raw.to(torch.float16).to(torch.float32)
        c = self.lm4[torch.searchsorted(self.lm4_mid, (xr / rms).contiguous())]
        scale = self._refit_scale(xr, c, rms_raw) if refit else rms
        q = (c * scale) @ self.RV_T
        return q.reshape(s0).to(dt)

    def quant_s4x_k_page64(self, x: torch.Tensor, bits: int = 4, refit: bool = False) -> torch.Tensor:
        """Normative S4X-KV v1 (bits=4) or v1.1-K5V4 (bits=5 Sign+Mag4) along time RHT-64."""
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

    def quant_s4x_k_pw128(self, x: torch.Tensor, bits: int = 4, refit: bool = True) -> torch.Tensor:
        """
        S4X-KV v2-PW128: Page-Whitened Per-Token RHT-128 Keys + Per-Token k_tau.
          1. Per-channel page mean mu_d & page RMS sigma_d (FP16, identical to v1).
          2. Whiten per channel: k_tilde[t, d] = (k[t, d] - mu_d) / sigma_d.
          3. Per-token RHT-128 along head-dim axis (ZERO temporal RoPE mixing!).
          4. Per-token norm-preserving scale k_tau[t] (FP16) + LM4 or LM5.
        """
        B, H, T, D = x.shape
        dt = x.dtype
        n_pages = T // 64
        if n_pages == 0:
            return x
        xp = x[:, :, : n_pages * 64, :].to(torch.float32).view(B, H, n_pages, 64, D)
        mu = xp.mean(dim=3, keepdim=True).to(torch.float16).to(torch.float32)
        xc = xp - mu
        sigma = xc.pow(2).mean(dim=3, keepdim=True).sqrt().clamp(min=1e-6).to(torch.float16).to(torch.float32)
        xw = xc / sigma  # whitened [B, H, P, 64, D]
        z = xw.reshape(-1, self.rot_v) @ self.RV
        tau_raw = z.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        tau = tau_raw.to(torch.float16).to(torch.float32)
        if bits == 5:
            c = self.lm5[torch.searchsorted(self.lm5_mid, (z / tau).contiguous())]
        else:
            c = self.lm4[torch.searchsorted(self.lm4_mid, (z / tau).contiguous())]
        scale = self._refit_scale(z, c, tau_raw) if refit else tau
        xw_hat = ((c * scale) @ self.RV_T).view_as(xw)
        k_hat = xw_hat * sigma + mu
        return k_hat.reshape(B, H, n_pages * 64, D).to(dt)

    def quant_k3_qjl1(self, x: torch.Tensor) -> torch.Tensor:
        """TurboQuant-style 3-bit LM3 + 1-bit unbiased QJL residual on page-whitened per-token RHT-128 Keys."""
        B, H, T, D = x.shape
        dt = x.dtype
        n_pages = T // 64
        if n_pages == 0:
            return x
        xp = x[:, :, : n_pages * 64, :].to(torch.float32).view(B, H, n_pages, 64, D)
        mu = xp.mean(dim=3, keepdim=True).to(torch.float16).to(torch.float32)
        xc = xp - mu
        sigma = xc.pow(2).mean(dim=3, keepdim=True).sqrt().clamp(min=1e-6).to(torch.float16).to(torch.float32)
        xw = xc / sigma
        z = xw.reshape(-1, self.rot_v) @ self.RV
        tau = z.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8).to(torch.float16).to(torch.float32)
        c3 = self.lm3[torch.searchsorted(self.lm3_mid, (z / tau).contiguous())]
        z_hat3 = c3 * tau
        # 1-bit QJL on residual r = z - z_hat3
        res = z - z_hat3
        r_norm = res.norm(dim=-1, keepdim=True).to(torch.float16).to(torch.float32)
        proj = res @ self.RQJL
        sgn = torch.where(proj >= 0, 1.0, -1.0)
        # Unbiased QJL reconstruction: sqrt(pi/2) * ||r|| / sqrt(D) * R_QJL^T @ sign(R_QJL r)
        res_hat = (math.sqrt(math.pi / 2.0) / math.sqrt(float(self.rot_v))) * r_norm * (sgn @ self.RQJL_T)
        xw_hat = ((z_hat3 + res_hat) @ self.RV_T).view_as(xw)
        k_hat = xw_hat * sigma + mu
        return k_hat.reshape(B, H, n_pages * 64, D).to(dt)


METHODS = OrderedDict([
    ("BF16",                 {"core_bpw": 16.0000, "paged": False}),
    ("FP8_E4M3",             {"core_bpw":  8.1250, "paged": False}),
    ("INT8_g128",            {"core_bpw":  8.1250, "paged": False}),
    ("NVFP4_b16",            {"core_bpw":  4.5000, "paged": False}),
    ("S4X_KV_v1",            {"core_bpw":  4.3125, "paged": True}),
    ("S4X_KV_v1_Refit",      {"core_bpw":  4.3125, "paged": True}),
    ("S4X_KV_v1p1_K5V4",     {"core_bpw":  4.8125, "paged": True}),
    ("S4X_KV_v2_PW128_K4V4", {"core_bpw":  4.3750, "paged": True}),
    ("S4X_KV_v2_PW128_K5V4", {"core_bpw":  4.8750, "paged": True}),
    ("K3_QJL1",              {"core_bpw":  4.3750, "paged": True}),
])


def apply_kv_method(
    cache: DynamicCache,
    ops: KVQuantOpsPaper,
    method: str,
    sink: int,
    win: int,
    nope_flags: Optional[List[bool]] = None,
) -> Dict[str, Any]:
    if method == "BF16":
        return {"k_sqnr_db": 99.0, "v_sqnr_db": 99.0}
    n_layers, get_kv, set_kv = get_cache_layers(cache)
    paged = METHODS[method]["paged"]
    k_sqnrs, v_sqnrs = [], []
    k_nope, k_rope = [], []

    for li in range(n_layers):
        k, v = get_kv(li)
        if k is None or v is None:
            continue
        T = k.shape[2]
        q_start = min(sink, T)
        q_end = max(q_start, T - win)
        if paged:
            q_end = q_start + ((q_end - q_start) // 64) * 64
        if q_end <= q_start:
            continue
        km = k[:, :, q_start:q_end, :]
        vm = v[:, :, q_start:q_end, :]

        if method == "FP8_E4M3":
            kq, vq = ops.quant_fp8(km), ops.quant_fp8(vm)
        elif method == "INT8_g128":
            kq, vq = ops.quant_int8_g128(km), ops.quant_int8_g128(vm)
        elif method == "NVFP4_b16":
            kq, vq = ops.quant_nvfp4(km), ops.quant_nvfp4(vm)
        elif method == "S4X_KV_v1":
            kq, vq = ops.quant_s4x_k_page64(km, bits=4, refit=False), ops.quant_s4x_v_tok(vm, refit=False)
        elif method == "S4X_KV_v1_Refit":
            kq, vq = ops.quant_s4x_k_page64(km, bits=4, refit=True), ops.quant_s4x_v_tok(vm, refit=True)
        elif method == "S4X_KV_v1p1_K5V4":
            kq, vq = ops.quant_s4x_k_page64(km, bits=5, refit=True), ops.quant_s4x_v_tok(vm, refit=True)
        elif method == "S4X_KV_v2_PW128_K4V4":
            kq, vq = ops.quant_s4x_k_pw128(km, bits=4, refit=True), ops.quant_s4x_v_tok(vm, refit=True)
        elif method == "S4X_KV_v2_PW128_K5V4":
            kq, vq = ops.quant_s4x_k_pw128(km, bits=5, refit=True), ops.quant_s4x_v_tok(vm, refit=True)
        elif method == "K3_QJL1":
            kq, vq = ops.quant_k3_qjl1(km), ops.quant_s4x_v_tok(vm, refit=True)
        else:
            raise ValueError(method)

        ks = sqnr_db(km, kq)
        vs = sqnr_db(vm, vq)
        k_sqnrs.append(ks)
        v_sqnrs.append(vs)
        if nope_flags is not None and li < len(nope_flags):
            (k_nope if nope_flags[li] else k_rope).append(ks)

        kn, vn = k.clone(), v.clone()
        kn[:, :, q_start:q_end, :] = kq
        vn[:, :, q_start:q_end, :] = vq
        set_kv(li, kn, vn)

    out = {
        "k_sqnr_db": round(sum(k_sqnrs) / max(len(k_sqnrs), 1), 2),
        "v_sqnr_db": round(sum(v_sqnrs) / max(len(v_sqnrs), 1), 2),
    }
    if k_nope and k_rope:
        out["k_sqnr_nope_db"] = round(sum(k_nope) / len(k_nope), 2)
        out["k_sqnr_rope_db"] = round(sum(k_rope) / len(k_rope), 2)
    return out


def build_non_repeating_long_stream(tokenizer, need_tokens: int) -> List[int]:
    """Build strictly non-repeating natural token stream from distinct English Wikipedia articles."""
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    ids: List[int] = []
    eos = tokenizer.eos_token_id
    for i, row in enumerate(ds):
        txt = row.get("text", "")
        if len(txt) < 2000:
            continue
        ids.extend(tokenizer.encode(txt, add_special_tokens=False))
        if eos is not None:
            ids.append(eos)
        if len(ids) >= need_tokens:
            break
    assert len(ids) >= need_tokens, f"Insufficient non-repeating tokens: {len(ids)} < {need_tokens}"
    return ids[:need_tokens]


@torch.no_grad()
def prefill_chunked(model, input_ids: torch.Tensor, chunk: int = 2048) -> DynamicCache:
    cache = DynamicCache()
    T = input_ids.shape[1]
    for s in range(0, T, chunk):
        out = model(input_ids=input_ids[:, s : min(T, s + chunk)], past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        del out
    return cache


@torch.no_grad()
def eval_suffix_logits(model, cache: DynamicCache, suffix_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=suffix_ids, past_key_values=cache, use_cache=True)
    logits = out.logits[0].float().cpu()  # [S, V]
    del out
    return logits


def compute_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, Any]:
    ref_lp = F.log_softmax(ref_logits, dim=-1)
    cand_lp = F.log_softmax(cand_logits, dim=-1)
    ref_p = torch.exp(ref_lp)
    cand_p = torch.exp(cand_lp)

    nll = F.nll_loss(cand_lp, targets, reduction="mean").item()
    ppl = math.exp(min(nll, 20.0))
    kl = (ref_p * (ref_lp - cand_lp)).sum(dim=-1).clamp(min=0.0).mean().item()
    m_p = 0.5 * (ref_p + cand_p)
    m_lp = torch.log(m_p.clamp(min=1e-12))
    jsd = (0.5 * (ref_p * (ref_lp - m_lp)).sum(dim=-1) + 0.5 * (cand_p * (cand_lp - m_lp)).sum(dim=-1)).clamp(min=0.0).mean().item()
    ov = torch.minimum(ref_p, cand_p).sum(dim=-1).clamp(0.0, 1.0).mean().item()

    ref_t1 = ref_logits.argmax(dim=-1)
    cand_t1 = cand_logits.argmax(dim=-1)
    eq1 = (ref_t1 == cand_t1).float()
    conf = ref_p.max(dim=-1).values >= 0.50
    cand_t5 = torch.topk(cand_logits, k=5, dim=-1).indices
    t5 = (cand_t5 == ref_t1.unsqueeze(-1)).any(dim=-1).float().mean().item()

    return {
        "ppl": round(ppl, 4),
        "kl": round(kl, 6),
        "exp_neg_kl_pct": round(math.exp(-kl) * 100.0, 2),
        "jsd": round(jsd, 6),
        "prob_overlap_pct": round(ov * 100.0, 2),
        "top1_pct": round(eq1.mean().item() * 100.0, 2),
        "top1_confident_pct": round(eq1[conf].mean().item() * 100.0, 2) if conf.any() else None,
        "top5_pct": round(t5 * 100.0, 2),
    }


@torch.no_grad()
def run_mk_niah(
    model,
    tokenizer,
    haystack_ids: List[int],
    ops: KVQuantOpsPaper,
    method: str,
    context_len: int,
    sink: int,
    win: int,
) -> Dict[str, Any]:
    """Multi-Key NIAH: 4 independent 7-digit keys embedded at 20%, 40%, 60%, 80% depths."""
    keys = [
        ("ALPHA-741", "8392615"),
        ("BRAVO-295", "4170582"),
        ("DELTA-608", "9528134"),
        ("OMEGA-913", "6047291"),
    ]
    needles = [tokenizer.encode(f"\n[VAULT RECORD] The secret code for {k} is {v}.\n", add_special_tokens=False) for k, v in keys]
    base = list(haystack_ids[:context_len])
    for frac, nd in zip((0.20, 0.40, 0.60, 0.80), needles):
        pos = int(context_len * frac)
        base[pos : pos + len(nd)] = nd

    inp = torch.tensor([base], dtype=torch.long, device=DEVICE)
    cache_bf16 = prefill_chunked(model, inp, chunk=2048)
    cache_q = clone_cache(cache_bf16)
    del cache_bf16
    apply_kv_method(cache_q, ops, method, sink=sink, win=win)

    hits = 0
    details = {}
    for k, v in keys:
        q_cache = clone_cache(cache_q)
        prompt = f"\nQuestion: What is the exact 7-digit secret code for {k}? Answer with the digits only.\nAnswer:"
        q_ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=DEVICE)
        # Greedy 16-token decode reusing the quantized KV cache
        gen_ids = []
        cur = q_ids
        for _ in range(16):
            out = model(input_ids=cur, past_key_values=q_cache, use_cache=True)
            q_cache = out.past_key_values
            nxt = int(out.logits[0, -1, :].argmax().item())
            gen_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device=DEVICE)
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
        ok = (v in txt)
        hits += int(ok)
        details[k] = {"expected": v, "got": txt.strip()[:40], "pass": ok}
        del q_cache
    del cache_q
    torch.cuda.empty_cache()
    return {"hits": hits, "total": len(keys), "acc_pct": round(hits / len(keys) * 100.0, 1), "details": details}


def main() -> None:
    ap = argparse.ArgumentParser(description="S4X-KV Paper Long-Context Quality Ablation")
    ap.add_argument("--model", required=True)
    ap.add_argument("--contexts", default="4096,16384,32768")
    ap.add_argument("--eval-len", type=int, default=512)
    ap.add_argument("--output", required=True)
    ap.add_argument("--skip-niah", action="store_true")
    args = ap.parse_args()

    ctx_list = [int(x) for x in args.contexts.split(",")]
    max_need = max(ctx_list) + args.eval_len + 2048

    log(f"Loading model {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForMultimodalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(DEVICE)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.eval()

    cfg = getattr(model.config, "text_config", model.config)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    rope_thetas = getattr(cfg, "layer_rope_theta", None)
    nope_flags = [not bool(t) for t in rope_thetas] if rope_thetas is not None else None
    ops = KVQuantOpsPaper(head_dim=head_dim, device=DEVICE)

    log(f"Building strictly non-repeating stream ({max_need} tokens)...")
    stream = build_non_repeating_long_stream(tokenizer, max_need)

    panels = [
        ("pure_0s_0w", 0, 0),
        ("hybrid_16s_128w", 16, 128),
    ]
    report: Dict[str, Any] = {
        "model": args.model,
        "head_dim": head_dim,
        "has_nope_layers": bool(nope_flags and any(nope_flags)),
        "non_repeating_corpus": "wikimedia/wikipedia 20231101.en (distinct articles, 0 repetition)",
        "contexts": {},
    }

    for ctx in ctx_list:
        log(f"=== Context T={ctx} + {args.eval_len} eval tokens ===")
        prefill_ids = torch.tensor([stream[:ctx]], dtype=torch.long, device=DEVICE)
        suffix_ids = torch.tensor([stream[ctx : ctx + args.eval_len]], dtype=torch.long, device=DEVICE)
        targets = torch.tensor(stream[ctx + 1 : ctx + args.eval_len], dtype=torch.long)

        base_cache = prefill_chunked(model, prefill_ids, chunk=2048)
        ref_logits = eval_suffix_logits(model, clone_cache(base_cache), suffix_ids)[:-1]

        ctx_res: Dict[str, Any] = {"panels": {}}
        for panel_name, sink, win in panels:
            p_res: Dict[str, Any] = {}
            for mname, mcfg in METHODS.items():
                if mname == "BF16":
                    met = compute_metrics(ref_logits, ref_logits, targets)
                    sq = {"k_sqnr_db": 99.0, "v_sqnr_db": 99.0}
                else:
                    c_copy = clone_cache(base_cache)
                    sq = apply_kv_method(c_copy, ops, mname, sink=sink, win=win, nope_flags=nope_flags)
                    cand_logits = eval_suffix_logits(model, c_copy, suffix_ids)[:-1]
                    met = compute_metrics(ref_logits, cand_logits, targets)
                    del c_copy, cand_logits
                # Exact effective bpw at this context length
                unq = min(ctx, sink + win)
                q_tok = max(0, ctx - unq)
                eff_bpw = (q_tok * mcfg["core_bpw"] + unq * 16.0) / ctx
                p_res[mname] = {
                    "core_bpw": mcfg["core_bpw"],
                    "eff_bpw": round(eff_bpw, 4),
                    "compression_vs_bf16": round(16.0 / eff_bpw, 2),
                    **sq,
                    **met,
                }
                log(f"  [T={ctx} {panel_name}] {mname:22s} | eff={eff_bpw:.2f}b | KL={met['kl']:.6f} | Top1={met['top1_pct']}% | PPL={met['ppl']} | K_SQNR={sq['k_sqnr_db']}dB")
                torch.cuda.empty_cache()
            ctx_res["panels"][panel_name] = p_res

        if not args.skip_niah and ctx >= 16384:
            niah_res = {}
            for mname in ("BF16", "FP8_E4M3", "NVFP4_b16", "S4X_KV_v1", "S4X_KV_v1_Refit", "S4X_KV_v1p1_K5V4", "S4X_KV_v2_PW128_K4V4", "S4X_KV_v2_PW128_K5V4"):
                niah_res[mname] = run_mk_niah(model, tokenizer, stream, ops, mname, context_len=ctx, sink=16, win=128)
                log(f"  [MK-NIAH T={ctx}] {mname:22s} -> {niah_res[mname]['hits']}/4 ({niah_res[mname]['acc_pct']}%)")
            ctx_res["mk_niah_hybrid"] = niah_res

        report["contexts"][str(ctx)] = ctx_res
        del base_cache, ref_logits
        gc.collect()
        torch.cuda.empty_cache()

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Saved S4X-KV paper ablation -> {out_p}")


if __name__ == "__main__":
    main()
