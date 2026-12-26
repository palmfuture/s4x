# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2026 S4X Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
S4X-RPQ v1.1 Checkpoint Utilities (256 B-aligned safetensors writer/validator + reference math).
Clean-Room 100%, Zero Spec Change vs FORMAT_v1p1.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

S4X_V1P1_C0 = 0x6A09E667
S4X_V1P1_C2 = 0x3C6EF373
S4X_V1P1_C3 = 0xA54FF53B

DTYPE_TO_ST = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int32: "I32",
    torch.int64: "I64",
}

PROFILES_SPEC = {
    "rpq_2p5": {"bpw": 2.5, "v_dim": 4, "k_c": 2, "f_bits": 2, "n_bins": 256, "strip_bytes": 320, "rate_id": 0},
    "rpq_3p0": {"bpw": 3.0, "v_dim": 4, "k_c": 4, "f_bits": 2, "n_bins": 256, "strip_bytes": 384, "rate_id": 1},
    "rpq_3p5": {"bpw": 3.5, "v_dim": 4, "k_c": 2, "f_bits": 3, "n_bins": 256, "strip_bytes": 448, "rate_id": 2},
    "rpq_4p0": {"bpw": 4.0, "v_dim": 4, "k_c": 4, "f_bits": 3, "n_bins": 1024, "strip_bytes": 512, "rate_id": 3},
}


def save_safetensors_aligned256(
    tensors: dict[str, torch.Tensor],
    path: str | Path,
    metadata: dict[str, str] | None = None,
    alignment: int = 256,
) -> dict[str, tuple[int, int]]:
    """
    Write a standard Rust-valid .safetensors file with ZERO inter-tensor gaps where:
      - The JSON header is space-padded so (8 + len(header_bytes)) % alignment == 0.
      - All tensors whose byte length is a multiple of `alignment` (all q_data, s_row_eff,
        weight_i8, scale_f32, and standard norms) are placed FIRST so BOTH their relative
        data_offset and absolute file offset are exact multiples of `alignment` (256 B).
      - Any smaller non-multiple metadata/scalar tensors follow contiguously at the tail.
    """
    path = Path(path)
    aligned_items: list[tuple[str, torch.Tensor, bytes]] = []
    tail_items: list[tuple[str, torch.Tensor, bytes]] = []
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        if t.dtype not in DTYPE_TO_ST:
            raise ValueError(f"Unsupported safetensors dtype {t.dtype} for {name}")
        raw = b"" if t.numel() == 0 else t.reshape(-1).view(torch.uint8).numpy().tobytes()
        if len(raw) % alignment == 0:
            aligned_items.append((name, t, raw))
        else:
            tail_items.append((name, t, raw))

    ordered_items = aligned_items + tail_items

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offsets: dict[str, tuple[int, int]] = {}
    cur = 0
    for name, t, raw in ordered_items:
        end = cur + len(raw)
        header[name] = {
            "dtype": DTYPE_TO_ST[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [cur, end],
        }
        offsets[name] = (cur, end)
        cur = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with trailing spaces so (8 + len(header_bytes)) % alignment == 0
    rem = (8 + len(header_bytes)) % alignment
    if rem != 0:
        header_bytes += b" " * (alignment - rem)
    assert (8 + len(header_bytes)) % alignment == 0

    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, _, raw in ordered_items:
            f.write(raw)

    return offsets


def verify_safetensors_alignment(path: str | Path, alignment: int = 256) -> dict[str, Any]:
    """
    Verify Rust safetensors validity (zero gaps, exact EOF) AND 256 B alignment for
    the data section base and every S4X/aligned tensor (q_data, s_row_eff, weight_i8, scale_f32).
    """
    from safetensors import safe_open

    path = Path(path)
    with safe_open(str(path), framework="pt") as sf:
        _ = list(sf.keys())

    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    base_off = 8 + hdr_len
    assert base_off % alignment == 0, f"Data base offset {base_off} not {alignment}-B aligned"

    entries = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        start, end = v["data_offsets"]
        entries.append((start, end, k))
    entries.sort()

    aligned_count = 0
    prev_end = 0
    s4x_suffixes = (".q_data", ".s_row_eff", ".weight_i8", ".scale_f32")
    for start, end, k in entries:
        assert start == prev_end, f"Gap before tensor {k}: expected {prev_end}, got {start}"
        prev_end = end
        nbytes = end - start
        must_align = any(k.endswith(s) for s in s4x_suffixes) or (nbytes % alignment == 0)
        if must_align:
            assert start % alignment == 0, f"Tensor {k} data_offset {start} not {alignment}-B aligned"
            assert (base_off + start) % alignment == 0, f"Tensor {k} file offset not {alignment}-B aligned"
            aligned_count += 1

    assert base_off + prev_end == path.stat().st_size, "Trailing bytes after last safetensors tensor"
    return {
        "base_offset": base_off,
        "tensor_count": len(entries),
        "aligned_count": aligned_count,
        "alignment": alignment,
    }


def norm_ppf_f64(p: float) -> float:
    a = (
        -3.969683028665376e01, 2.209460984245205e02,
        -2.759285104469687e02, 1.383577518672690e02,
        -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02,
        -1.556989798598866e02, 6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e00, -2.549732539343734e00,
        4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= 1.0 - p_low:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )


def build_s8_table_np(n_bins: int) -> np.ndarray:
    half = n_bins // 2
    tbl = np.zeros(n_bins, dtype=np.int8)
    for j in range(half):
        u = (half + j + 0.5) / float(n_bins)
        z = norm_ppf_f64(u)
        q = max(0, min(127, int(round(z * 28.0))))
        tbl[half + j] = q
        tbl[half - 1 - j] = -q
    return tbl


def decode_q_data_reference(q_data: torch.Tensor, profile: str) -> torch.Tensor:
    """
    Vectorized exact FORMAT_v1p1.md reference decoder: uint8[N/16, K/64, SB] -> int8[N, K].
    """
    spec = PROFILES_SPEC[profile]
    k_c = spec["k_c"]
    f_bits = spec["f_bits"]
    n_bins = spec["n_bins"]
    t_bytes = (256 * k_c) // 8
    n_t_words = t_bytes // 4
    t_bits = n_t_words * 32
    f_mask = (1 << f_bits) - 1

    arr = q_data.detach().cpu().contiguous().numpy()
    nt, kt, sb = arr.shape
    assert sb == spec["strip_bytes"]
    flat = arr.reshape(-1, sb)
    n_strips = flat.shape[0]

    t_words = np.frombuffer(np.ascontiguousarray(flat[:, :t_bytes]).tobytes(), dtype="<u4").reshape(n_strips, n_t_words)
    f_bytes_arr = np.ascontiguousarray(flat[:, t_bytes:])
    f_words = np.frombuffer(f_bytes_arr.tobytes(), dtype="<u4").reshape(n_strips, -1)

    t_idx = np.arange(256, dtype=np.int64)
    bp = (t_idx + 1) * k_c - 14
    bp = np.where(bp < 0, bp + t_bits, bp)
    wi = (bp >> 5).astype(np.int64)
    bo = (bp & 31).astype(np.uint64)
    wi_next = (wi + 1) % n_t_words

    w_lo = t_words[:, wi].astype(np.uint64)
    w_hi = t_words[:, wi_next].astype(np.uint64)
    st = (((w_hi << np.uint64(32)) | w_lo) >> bo) & np.uint64(0x3FFF)
    st = st.astype(np.uint32)

    salt = (np.uint32(S4X_V1P1_C2) ^ ((t_idx.astype(np.uint32) & np.uint32(63)) * np.uint32(S4X_V1P1_C3)))
    x = (st ^ salt[None, :]) * np.uint32(S4X_V1P1_C0)
    h = x ^ (x >> np.uint32(16))

    # Extract 1,024 fine strata
    i_idx = np.arange(1024, dtype=np.int64)
    fbp = i_idx * f_bits
    fwi = fbp >> 5
    fbo = (fbp & 31).astype(np.uint64)
    fwi_hi = np.minimum(fwi + 1, f_words.shape[1] - 1)
    fw_lo = f_words[:, fwi].astype(np.uint64)
    fw_hi = f_words[:, fwi_hi].astype(np.uint64)
    f_all = ((((fw_hi << np.uint64(32)) | fw_lo) >> fbo) & np.uint64(f_mask)).astype(np.int32)
    f_all = f_all.reshape(n_strips, 256, 4)

    if n_bins == 256 and f_bits == 2:
        shift = 6
        u = np.stack([(h >> 4) & 0x3F, (h >> 10) & 0x3F, (h >> 20) & 0x3F, (h >> 26) & 0x3F], axis=-1).astype(np.int32)
    elif n_bins == 256 and f_bits == 3:
        shift = 5
        u = np.stack([(h >> 6) & 0x1F, (h >> 11) & 0x1F, (h >> 22) & 0x1F, (h >> 27) & 0x1F], axis=-1).astype(np.int32)
    else:
        shift = 7
        u = np.stack([(h >> 4) & 0x7F, (h >> 11) & 0x7F, (h >> 18) & 0x7F, (h >> 25) & 0x7F], axis=-1).astype(np.int32)

    bins = (f_all << shift) | u
    tbl = build_s8_table_np(n_bins)
    q_s8 = tbl[bins].reshape(nt, kt, 16, 64).transpose(0, 2, 1, 3).reshape(nt * 16, kt * 64)
    return torch.from_numpy(np.ascontiguousarray(q_s8))


def fwht_128_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized block-128 Walsh-Hadamard transform along last dimension."""
    orig_shape = x.shape
    y = x.to(torch.float32).reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, 128)
        h *= 2
    y = y * (1.0 / math.sqrt(128.0))
    return y.reshape(orig_shape)


def reference_s4x_linear(
    x: torch.Tensor,
    q_data: torch.Tensor,
    s_row_eff: torch.Tensor,
    sign_u128: torch.Tensor,
    sign_v128: torch.Tensor | None,
    profile: str,
    bias: torch.Tensor | None = None,
    act_mode: str = "a8_tok",
) -> torch.Tensor:
    """Exact PyTorch FP32 reference matching S4X-RPQ v1.1 RHT-128 + dynamic INT8 + GEMM."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = s_row_eff.numel()
    x2 = x.to(torch.float32).reshape(-1, K)
    su = sign_u128.to(x2.device, dtype=torch.float32)

    # Input RHT-128: X_rot = (X * sign_u) @ H_128
    x_blk = x2.reshape(-1, K // 128, 128) * su
    x_rot = fwht_128_torch(x_blk).reshape(-1, K)

    if act_mode == "a8_tok":
        amax = x_rot.abs().amax(dim=-1, keepdim=True)
        s_act = (amax / 127.0).clamp(min=1e-8)
        inv_s = torch.where(amax > 1e-8, 127.0 / amax, torch.zeros_like(amax))
        a_s8 = torch.round(x_rot * inv_s).clamp(-127, 127)
        a_deq = a_s8 * s_act
    else:
        xr_b = x_rot.reshape(-1, K // 128, 128)
        amax = xr_b.abs().amax(dim=-1, keepdim=True)
        s_act = (amax / 127.0).clamp(min=1e-8)
        inv_s = torch.where(amax > 1e-8, 127.0 / amax, torch.zeros_like(amax))
        a_s8 = torch.round(xr_b * inv_s).clamp(-127, 127)
        a_deq = (a_s8 * s_act).reshape(-1, K)

    q_s8 = decode_q_data_reference(q_data, profile).to(x2.device, dtype=torch.float32)
    w_rot = q_s8 * s_row_eff.to(x2.device, dtype=torch.float32).unsqueeze(1)
    y_rot = a_deq @ w_rot.T

    if sign_v128 is not None:
        sv = sign_v128.to(x2.device, dtype=torch.float32)
        y_out = (fwht_128_torch(y_rot.reshape(-1, N // 128, 128)) * sv).reshape(-1, N)
    else:
        y_out = y_rot

    if bias is not None:
        y_out = y_out + bias.to(x2.device, dtype=torch.float32)

    return y_out.to(x.dtype).reshape(*orig_shape[:-1], N)


def quantize_embed_int8_per_row(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization for embed_tokens / lm_head."""
    w = weight.to(torch.float32)
    amax = w.abs().amax(dim=-1)
    scale = (amax / 127.0).clamp(min=1e-8)
    w_i8 = torch.round(w / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return w_i8, scale.to(torch.float32)


def table_sha256(n_bins: int) -> str:
    return hashlib.sha256(build_s8_table_np(n_bins).tobytes()).hexdigest()
