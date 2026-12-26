"""
S4X-KV 4-Bit (RHT-128 + 16-Level Gaussian Lloyd-Max) for Mistral 5 SparseMQA (sm_86)
+ INT8 Per-Token Lightning Indexer Cache (132 B/tok) + 3-Tier Offload Compatibility.

Row layout in vLLM's paged KV cache (kv_cache_dtype="fp8_ds_mla" with S4X_KV_SPARSE_MQA=1):
  Total = 272 bytes / token / layer (4.25 bpw, 3.76x smaller than BF16 1,024 B/tok,
  1.94x smaller than FP8 528 B/tok, 100% native sm_86 Ampere with zero FP8 hardware):
    - Bytes [  0 .. 127]: K rotated (RHT-128), 256 x 4-bit packed into 128 bytes
                          byte j holds lo = K_rot[j] (0..127), hi = K_rot[128+j] (128..255)
    - Bytes [128 .. 255]: V rotated (RHT-128), 256 x 4-bit packed into 128 bytes
                          byte j holds lo = V_rot[j] (0..127), hi = V_rot[128+j] (128..255)
    - Bytes [256 .. 263]: 4 x FP16 RMS scales for K_rot groups [0..63, 64..127, 128..191, 192..255]
    - Bytes [264 .. 271]: 4 x FP16 RMS scales for V_rot groups [0..63, 64..127, 128..191, 192..255]

Mathematical properties:
  - RHT-128 is orthogonal: dot(RHT(q), RHT(k)) == dot(q, k) exactly -> rotate q ONCE,
    never unrotate K in the attention loop.
  - Linearity of RHT-128: RHT^T(sum_t p_t * RHT(v_t)) == sum_t p_t * v_t -> accumulate
    softmax-weighted V in the rotated basis, unrotate output O ONCE at the end.
  - Self-contained per-token rows (no unsealed tail buffer!) -> 100% bit-exact Prefix Caching,
    Chunked Prefill, CUDA Graphs, MTP, and TieringOffloadingSpec + S4XBoundedNVMeTierManager
    3-Tier Offload (transferring 3.76x fewer bytes across PCIe and NVMe).
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import LOG2E, tl, triton

S4X_KV_ROW_BYTES = 272
_HEAD_DIM = 256
_HALF_DIM = 128
_GROUP = 64

# Exact 16-level Gaussian Lloyd-Max centroids for N(0, 1) (SQNR = 20.22 dB, MSE = 0.009497)
_LLOYD_MAX_16: tuple[float, ...] = (
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326,
)
# 15 exact decision thresholds (midpoints between adjacent centroids)
_LLOYD_BOUNDS_15: tuple[float, ...] = tuple(
    0.5 * (_LLOYD_MAX_16[i] + _LLOYD_MAX_16[i + 1]) for i in range(15)
)

_RHT128_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_LUT16_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_SCRATCH_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}
_S4X_KV_HOOKED = False


def _get_kv_scratch(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    """Fixed-address per-device scratch (~11 MiB total) shared across all layers & CUDA graphs."""
    if device not in _SCRATCH_CACHE:
        _SCRATCH_CACHE[device] = {
            "k_rot": torch.empty((2048, _HEAD_DIM), dtype=dtype, device=device),
            "v_rot": torch.empty((2048, _HEAD_DIM), dtype=dtype, device=device),
            "q_rot": torch.empty((2048, 8, _HEAD_DIM), dtype=dtype, device=device),
            "out_rot": torch.empty((2048, 8, _HEAD_DIM), dtype=dtype, device=device),
            "partial_out": torch.empty((32, 8, 8, _HEAD_DIM), dtype=torch.float32, device=device),
            "partial_lse": torch.empty((32, 8, 8), dtype=torch.float32, device=device),
        }
    return _SCRATCH_CACHE[device]


def _make_rht128_matrix(device: torch.device, dtype: torch.dtype, seed: int = 20261226) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (H, H_T) where H = (1/sqrt(128)) * diag(sign) @ H_128 is orthogonal."""
    key = (device, dtype)
    if key in _RHT128_CACHE:
        return _RHT128_CACHE[key]
    # Sylvester Hadamard H_128
    h = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(128.0)
    # Deterministic xorshift32 signs matching S4X v1.1
    st = (seed & 0xFFFFFFFF) or 1
    signs = []
    for _ in range(128):
        st ^= (st << 13) & 0xFFFFFFFF
        st ^= (st >> 17) & 0xFFFFFFFF
        st ^= (st << 5) & 0xFFFFFFFF
        signs.append(1.0 if (st & 1) == 0 else -1.0)
    s_vec = torch.tensor(signs, dtype=torch.float32).unsqueeze(1)
    mat = (s_vec * h).to(device=device, dtype=dtype).contiguous()
    mat_t = mat.t().contiguous()
    _RHT128_CACHE[key] = (mat, mat_t)
    return mat, mat_t


def _get_lut16(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device not in _LUT16_CACHE:
        lut = torch.tensor(_LLOYD_MAX_16, dtype=torch.float32, device=device)
        bounds = torch.tensor(_LLOYD_BOUNDS_15, dtype=torch.float32, device=device)
        _LUT16_CACHE[device] = (lut, bounds)
    return _LUT16_CACHE[device]


def rht128_forward(x: torch.Tensor) -> torch.Tensor:
    """Apply orthogonal RHT-128 to each 128-element half of x[..., 256]."""
    h, _ = _make_rht128_matrix(x.device, x.dtype)
    orig_shape = x.shape
    return torch.matmul(x.reshape(-1, 128), h).reshape(orig_shape)


def rht128_inverse(x: torch.Tensor) -> torch.Tensor:
    """Apply inverse orthogonal RHT-128^T to each 128-element half of x[..., 256]."""
    _, h_t = _make_rht128_matrix(x.device, x.dtype)
    orig_shape = x.shape
    return torch.matmul(x.reshape(-1, 128), h_t).reshape(orig_shape)


# ---------------------------------------------------------------------------
# 1. Triton Writer: Quantize RHT-128 rotated K & V -> 272 B packed S4X-KV rows
# ---------------------------------------------------------------------------

@triton.jit
def _quantize_lloyd16(z: tl.tensor) -> tl.tensor:
    """Branchless binary-tree 16-level Gaussian Lloyd-Max quantization -> uint8 [0..15]."""
    # Midpoints of _LLOYD_MAX_16:
    # b0=-2.4008, b1=-1.8435, b2=-1.4371, b3=-1.0993, b4=-0.7996, b5=-0.52245, b6=-0.25825,
    # b7=0.0, b8=0.25825, b9=0.52245, b10=0.7996, b11=1.0993, b12=1.4371, b13=1.8435, b14=2.4008
    q = (z >= -2.4008).to(tl.int32)
    q += (z >= -1.8435).to(tl.int32)
    q += (z >= -1.4371).to(tl.int32)
    q += (z >= -1.0993).to(tl.int32)
    q += (z >= -0.7996).to(tl.int32)
    q += (z >= -0.52245).to(tl.int32)
    q += (z >= -0.25825).to(tl.int32)
    q += (z >= 0.0).to(tl.int32)
    q += (z >= 0.25825).to(tl.int32)
    q += (z >= 0.52245).to(tl.int32)
    q += (z >= 0.7996).to(tl.int32)
    q += (z >= 1.0993).to(tl.int32)
    q += (z >= 1.4371).to(tl.int32)
    q += (z >= 1.8435).to(tl.int32)
    q += (z >= 2.4008).to(tl.int32)
    return q.to(tl.uint8)


@triton.jit
def _write_s4x_kv4_rows_kernel(
    k_rot_ptr,
    v_rot_ptr,
    k_stride,
    v_stride,
    cache_ptr,
    block_stride,
    slot_mapping_ptr,
    block_size,
    ROW_BYTES: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + tok).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * ROW_BYTES
    )
    scales_f16 = (row + 256).to(tl.pointer_type(tl.float16))
    offs64 = tl.arange(0, 64)

    for part in tl.static_range(2):
        src = (k_rot_ptr + tok * k_stride) if part == 0 else (v_rot_ptr + tok * v_stride)
        dst_bytes = row + part * 128

        # Pair (group 0, group 2) -> bytes 0..63; Pair (group 1, group 3) -> bytes 64..127
        for pair in tl.static_range(2):
            x_lo = tl.load(src + pair * 64 + offs64).to(tl.float32)
            x_hi = tl.load(src + (pair + 2) * 64 + offs64).to(tl.float32)

            rms_lo = tl.sqrt(tl.sum(x_lo * x_lo, axis=0) / 64.0 + 1e-12)
            rms_hi = tl.sqrt(tl.sum(x_hi * x_hi, axis=0) / 64.0 + 1e-12)

            q_lo = _quantize_lloyd16(x_lo / rms_lo)
            q_hi = _quantize_lloyd16(x_hi / rms_hi)
            packed = q_lo | (q_hi << 4)
            tl.store(dst_bytes + pair * 64 + offs64, packed)

            tl.store(scales_f16 + part * 4 + pair, rms_lo.to(tl.float16))
            tl.store(scales_f16 + part * 4 + pair + 2, rms_hi.to(tl.float16))


def write_s4x_kv4_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Rotate (RHT-128) and quantize K, V ([T, 256] BF16) into 272-byte S4X-KV 4-bit rows."""
    del scale_floor
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens == 0:
        return
    h, _ = _make_rht128_matrix(key.device, key.dtype)
    k_in = key.reshape(-1, _HEAD_DIM)[:num_tokens].reshape(-1, 128)
    v_in = value.reshape(-1, _HEAD_DIM)[:num_tokens].reshape(-1, 128)
    if num_tokens <= 2048 and key.dtype == torch.bfloat16:
        sc = _get_kv_scratch(key.device, key.dtype)
        k_rot = sc["k_rot"][:num_tokens]
        v_rot = sc["v_rot"][:num_tokens]
        torch.matmul(k_in, h, out=k_rot.reshape(-1, 128))
        torch.matmul(v_in, h, out=v_rot.reshape(-1, 128))
    else:
        k_rot = torch.matmul(k_in, h).reshape(num_tokens, _HEAD_DIM)
        v_rot = torch.matmul(v_in, h).reshape(num_tokens, _HEAD_DIM)
    _write_s4x_kv4_rows_kernel[(num_tokens,)](
        k_rot,
        v_rot,
        k_rot.stride(0),
        v_rot.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        ROW_BYTES=S4X_KV_ROW_BYTES,
        num_warps=2,
    )


# ---------------------------------------------------------------------------
# 2. Triton Prefill Dequantizer: 272-byte S4X-KV rows -> BF16 [K_rot | V_rot]
# ---------------------------------------------------------------------------

@triton.jit
def _s4x_kv4_gather_bf16_kernel(
    kv_ptr,
    rows_ptr,
    out_ptr,
    lut_ptr,
    stride_kv_row,
    stride_out_row,
    num_rows,
    ROW_BYTES: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64)
    if idx >= num_rows:
        return
    src_row = tl.load(rows_ptr + idx).to(tl.int64)
    row_base = kv_ptr + src_row * stride_kv_row
    scales_f16 = (row_base + 256).to(tl.pointer_type(tl.float16))
    dst_base = out_ptr + idx * stride_out_row
    offs64 = tl.arange(0, 64)

    for part in tl.static_range(2):
        src_bytes = row_base + part * 128
        dst_part = dst_base + part * 256
        for pair in tl.static_range(2):
            packed = tl.load(src_bytes + pair * 64 + offs64)
            q_lo = (packed & 0x0F).to(tl.int32)
            q_hi = ((packed >> 4) & 0x0F).to(tl.int32)
            s_lo = tl.load(scales_f16 + part * 4 + pair).to(tl.float32)
            s_hi = tl.load(scales_f16 + part * 4 + pair + 2).to(tl.float32)
            v_lo = tl.load(lut_ptr + q_lo) * s_lo
            v_hi = tl.load(lut_ptr + q_hi) * s_hi
            tl.store(dst_part + pair * 64 + offs64, v_lo.to(tl.bfloat16))
            tl.store(dst_part + (pair + 2) * 64 + offs64, v_hi.to(tl.bfloat16))


def triton_sparse_mqa_s4x4_gather_bf16(
    kv: torch.Tensor,
    rows: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Dequantize selected 272-byte S4X-KV rows into BF16 [N, 1, 512] workspace (rotated basis)."""
    num_rows = int(rows.shape[0])
    if num_rows == 0:
        return out
    lut, _ = _get_lut16(kv.device)
    kv_2d = kv.squeeze(1)
    out_2d = out.squeeze(1)
    _s4x_kv4_gather_bf16_kernel[(num_rows,)](
        kv_2d,
        rows,
        out_2d,
        lut,
        kv_2d.stride(0),
        out_2d.stride(0),
        num_rows,
        ROW_BYTES=S4X_KV_ROW_BYTES,
        num_warps=2,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Triton Decode Sparse MQA Kernel directly over 272-byte S4X-KV 4-bit rows
# ---------------------------------------------------------------------------

@triton.jit
def _s4x_kv4_sparse_mqa_decode_kernel(
    q_rot_ptr,
    kv_ptr,
    indices_ptr,
    valid_counts_ptr,
    lut_ptr,
    out_rot_ptr,
    stride_q_tok,
    stride_q_head,
    stride_kv_row,
    stride_idx_tok,
    stride_out_tok,
    stride_out_head,
    sm_scale_log2,
    seq_kv_max,
    NUM_HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cur_q = tl.program_id(0).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < NUM_HEADS

    offs_64 = tl.arange(0, 64)
    q_base = q_rot_ptr + cur_q * stride_q_tok + offs_h[:, None] * stride_q_head

    # Load Q in four [BLOCK_H, 64] BF16 tiles (fast Ampere BF16 Tensor Cores + tiny SMEM!)
    q0 = tl.load(q_base + offs_64[None, :], mask=mask_h[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + 64 + offs_64[None, :], mask=mask_h[:, None], other=0.0).to(tl.bfloat16)
    q2 = tl.load(q_base + 128 + offs_64[None, :], mask=mask_h[:, None], other=0.0).to(tl.bfloat16)
    q3 = tl.load(q_base + 192 + offs_64[None, :], mask=mask_h[:, None], other=0.0).to(tl.bfloat16)

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)

    loop_end = tl.load(valid_counts_ptr + cur_q)
    idx_base = indices_ptr + cur_q * stride_idx_tok

    for start in range(0, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        row_ids = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
        mask_kv = mask_n & (row_ids >= 0) & (row_ids < seq_kv_max)
        safe_rows = tl.where(mask_kv, row_ids, 0)
        row_ptrs = kv_ptr + safe_rows * stride_kv_row
        sc_ptrs = (row_ptrs + 256).to(tl.pointer_type(tl.float16))

        # Load K scales [BLOCK_N] for 4 groups
        sk0 = tl.load(sc_ptrs + 0, mask=mask_kv, other=0.0).to(tl.float32)
        sk1 = tl.load(sc_ptrs + 1, mask=mask_kv, other=0.0).to(tl.float32)
        sk2 = tl.load(sc_ptrs + 2, mask=mask_kv, other=0.0).to(tl.float32)
        sk3 = tl.load(sc_ptrs + 3, mask=mask_kv, other=0.0).to(tl.float32)

        # Load K packed bytes [BLOCK_N, 64] x 2
        kb0 = tl.load(row_ptrs[:, None] + offs_64[None, :], mask=mask_kv[:, None], other=0)
        kb1 = tl.load(row_ptrs[:, None] + 64 + offs_64[None, :], mask=mask_kv[:, None], other=0)

        k0 = (tl.load(lut_ptr + (kb0 & 0x0F).to(tl.int32)) * sk0[:, None]).to(tl.bfloat16)
        k2 = (tl.load(lut_ptr + ((kb0 >> 4) & 0x0F).to(tl.int32)) * sk2[:, None]).to(tl.bfloat16)
        k1 = (tl.load(lut_ptr + (kb1 & 0x0F).to(tl.int32)) * sk1[:, None]).to(tl.bfloat16)
        k3 = (tl.load(lut_ptr + ((kb1 >> 4) & 0x0F).to(tl.int32)) * sk3[:, None]).to(tl.bfloat16)

        # QK^T [BLOCK_H, BLOCK_N] on BF16 Tensor Cores -> FP32 accumulator
        qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        qk += tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
        qk += tl.dot(q2, tl.trans(k2), out_dtype=tl.float32)
        qk += tl.dot(q3, tl.trans(k3), out_dtype=tl.float32)
        qk = qk * sm_scale_log2

        # Exact base-2 online softmax
        qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
        tile_max = tl.max(qk, axis=1)
        n_e_max = tl.maximum(tile_max, e_max)
        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        re_scale = tl.exp2(e_max - safe_max)
        p = tl.where(mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        e_max = n_e_max
        p_bf16 = p.to(tl.bfloat16)

        # Load V scales + packed bytes [BLOCK_N, 64] x 2
        sv0 = tl.load(sc_ptrs + 4, mask=mask_kv, other=0.0).to(tl.float32)
        sv1 = tl.load(sc_ptrs + 5, mask=mask_kv, other=0.0).to(tl.float32)
        sv2 = tl.load(sc_ptrs + 6, mask=mask_kv, other=0.0).to(tl.float32)
        sv3 = tl.load(sc_ptrs + 7, mask=mask_kv, other=0.0).to(tl.float32)

        vb0 = tl.load(row_ptrs[:, None] + 128 + offs_64[None, :], mask=mask_kv[:, None], other=0)
        vb1 = tl.load(row_ptrs[:, None] + 192 + offs_64[None, :], mask=mask_kv[:, None], other=0)

        v0 = (tl.load(lut_ptr + (vb0 & 0x0F).to(tl.int32)) * sv0[:, None]).to(tl.bfloat16)
        v2 = (tl.load(lut_ptr + ((vb0 >> 4) & 0x0F).to(tl.int32)) * sv2[:, None]).to(tl.bfloat16)
        v1 = (tl.load(lut_ptr + (vb1 & 0x0F).to(tl.int32)) * sv1[:, None]).to(tl.bfloat16)
        v3 = (tl.load(lut_ptr + ((vb1 >> 4) & 0x0F).to(tl.int32)) * sv3[:, None]).to(tl.bfloat16)

        acc0 = acc0 * re_scale[:, None] + tl.dot(p_bf16, v0, out_dtype=tl.float32)
        acc1 = acc1 * re_scale[:, None] + tl.dot(p_bf16, v1, out_dtype=tl.float32)
        acc2 = acc2 * re_scale[:, None] + tl.dot(p_bf16, v2, out_dtype=tl.float32)
        acc3 = acc3 * re_scale[:, None] + tl.dot(p_bf16, v3, out_dtype=tl.float32)

    inv_sum = tl.where(e_sum > 0.0, 1.0 / e_sum, 0.0)
    out_base = out_rot_ptr + cur_q * stride_out_tok + offs_h[:, None] * stride_out_head
    tl.store(out_base + offs_64[None, :], (acc0 * inv_sum[:, None]).to(tl.bfloat16), mask=mask_h[:, None])
    tl.store(out_base + 64 + offs_64[None, :], (acc1 * inv_sum[:, None]).to(tl.bfloat16), mask=mask_h[:, None])
    tl.store(out_base + 128 + offs_64[None, :], (acc2 * inv_sum[:, None]).to(tl.bfloat16), mask=mask_h[:, None])
    tl.store(out_base + 192 + offs_64[None, :], (acc3 * inv_sum[:, None]).to(tl.bfloat16), mask=mask_h[:, None])


@triton.jit
def _s4x_kv4_sparse_mqa_decode_split_kernel(
    q_rot_ptr,
    kv_ptr,
    indices_ptr,
    valid_counts_ptr,
    lut_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_q_tok,
    stride_q_head,
    stride_kv_row,
    stride_idx_tok,
    stride_po_tok,
    stride_po_split,
    stride_po_head,
    stride_lse_tok,
    stride_lse_split,
    sm_scale_log2,
    seq_kv_max,
    NUM_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cur_q = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < NUM_HEADS

    loop_total = tl.load(valid_counts_ptr + cur_q)
    per_split = tl.cdiv(loop_total, NUM_SPLITS)
    split_start = split_id * per_split
    split_end = tl.minimum(split_start + per_split, loop_total)

    if split_start >= split_end:
        lse_base = partial_lse_ptr + cur_q * stride_lse_tok + split_id * stride_lse_split
        tl.store(lse_base + offs_h, tl.full([BLOCK_H], -float("inf"), dtype=tl.float32), mask=mask_h)
        return

    offs_64 = tl.arange(0, 64)
    q_base = q_rot_ptr + cur_q * stride_q_tok + offs_h[:, None] * stride_q_head

    q0 = tl.load(q_base + offs_64[None, :], mask=mask_h[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_base + 64 + offs_64[None, :], mask=mask_h[:, None], other=0.0).to(tl.bfloat16)
    q2 = tl.load(q_base + 128 + offs_64[None, :], mask=mask_h[:, None], other=0.0).to(tl.bfloat16)
    q3 = tl.load(q_base + 192 + offs_64[None, :], mask=mask_h[:, None], other=0.0).to(tl.bfloat16)

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_idx_tok

    for start in range(split_start, split_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < split_end
        row_ids = tl.load(idx_base + offs_n, mask=mask_n, other=-1).to(tl.int64)
        mask_kv = mask_n & (row_ids >= 0) & (row_ids < seq_kv_max)
        safe_rows = tl.where(mask_kv, row_ids, 0)
        row_ptrs = kv_ptr + safe_rows * stride_kv_row
        sc_ptrs = (row_ptrs + 256).to(tl.pointer_type(tl.float16))

        sk0 = tl.load(sc_ptrs + 0, mask=mask_kv, other=0.0).to(tl.float32)
        sk1 = tl.load(sc_ptrs + 1, mask=mask_kv, other=0.0).to(tl.float32)
        sk2 = tl.load(sc_ptrs + 2, mask=mask_kv, other=0.0).to(tl.float32)
        sk3 = tl.load(sc_ptrs + 3, mask=mask_kv, other=0.0).to(tl.float32)

        kb0 = tl.load(row_ptrs[:, None] + offs_64[None, :], mask=mask_kv[:, None], other=0)
        kb1 = tl.load(row_ptrs[:, None] + 64 + offs_64[None, :], mask=mask_kv[:, None], other=0)

        k0 = (tl.load(lut_ptr + (kb0 & 0x0F).to(tl.int32)) * sk0[:, None]).to(tl.bfloat16)
        k2 = (tl.load(lut_ptr + ((kb0 >> 4) & 0x0F).to(tl.int32)) * sk2[:, None]).to(tl.bfloat16)
        k1 = (tl.load(lut_ptr + (kb1 & 0x0F).to(tl.int32)) * sk1[:, None]).to(tl.bfloat16)
        k3 = (tl.load(lut_ptr + ((kb1 >> 4) & 0x0F).to(tl.int32)) * sk3[:, None]).to(tl.bfloat16)

        qk = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        qk += tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
        qk += tl.dot(q2, tl.trans(k2), out_dtype=tl.float32)
        qk += tl.dot(q3, tl.trans(k3), out_dtype=tl.float32)
        qk = qk * sm_scale_log2

        qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
        tile_max = tl.max(qk, axis=1)
        n_e_max = tl.maximum(tile_max, e_max)
        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        re_scale = tl.exp2(e_max - safe_max)
        p = tl.where(mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        e_max = n_e_max
        p_bf16 = p.to(tl.bfloat16)

        sv0 = tl.load(sc_ptrs + 4, mask=mask_kv, other=0.0).to(tl.float32)
        sv1 = tl.load(sc_ptrs + 5, mask=mask_kv, other=0.0).to(tl.float32)
        sv2 = tl.load(sc_ptrs + 6, mask=mask_kv, other=0.0).to(tl.float32)
        sv3 = tl.load(sc_ptrs + 7, mask=mask_kv, other=0.0).to(tl.float32)

        vb0 = tl.load(row_ptrs[:, None] + 128 + offs_64[None, :], mask=mask_kv[:, None], other=0)
        vb1 = tl.load(row_ptrs[:, None] + 192 + offs_64[None, :], mask=mask_kv[:, None], other=0)

        v0 = (tl.load(lut_ptr + (vb0 & 0x0F).to(tl.int32)) * sv0[:, None]).to(tl.bfloat16)
        v2 = (tl.load(lut_ptr + ((vb0 >> 4) & 0x0F).to(tl.int32)) * sv2[:, None]).to(tl.bfloat16)
        v1 = (tl.load(lut_ptr + (vb1 & 0x0F).to(tl.int32)) * sv1[:, None]).to(tl.bfloat16)
        v3 = (tl.load(lut_ptr + ((vb1 >> 4) & 0x0F).to(tl.int32)) * sv3[:, None]).to(tl.bfloat16)

        acc0 = acc0 * re_scale[:, None] + tl.dot(p_bf16, v0, out_dtype=tl.float32)
        acc1 = acc1 * re_scale[:, None] + tl.dot(p_bf16, v1, out_dtype=tl.float32)
        acc2 = acc2 * re_scale[:, None] + tl.dot(p_bf16, v2, out_dtype=tl.float32)
        acc3 = acc3 * re_scale[:, None] + tl.dot(p_bf16, v3, out_dtype=tl.float32)

    inv_sum = tl.where(e_sum > 0.0, 1.0 / e_sum, 0.0)
    lse_val = tl.where(e_sum > 0.0, e_max + tl.log2(e_sum), -float("inf"))

    po_base = partial_out_ptr + cur_q * stride_po_tok + split_id * stride_po_split + offs_h[:, None] * stride_po_head
    tl.store(po_base + offs_64[None, :], acc0 * inv_sum[:, None], mask=mask_h[:, None])
    tl.store(po_base + 64 + offs_64[None, :], acc1 * inv_sum[:, None], mask=mask_h[:, None])
    tl.store(po_base + 128 + offs_64[None, :], acc2 * inv_sum[:, None], mask=mask_h[:, None])
    tl.store(po_base + 192 + offs_64[None, :], acc3 * inv_sum[:, None], mask=mask_h[:, None])

    lse_base = partial_lse_ptr + cur_q * stride_lse_tok + split_id * stride_lse_split
    tl.store(lse_base + offs_h, lse_val, mask=mask_h)


@triton.jit
def _s4x_kv4_merge_splits_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    out_rot_ptr,
    stride_po_tok,
    stride_po_split,
    stride_po_head,
    stride_lse_tok,
    stride_lse_split,
    stride_out_tok,
    stride_out_head,
    NUM_SPLITS: tl.constexpr,
):
    cur_q = tl.program_id(0).to(tl.int64)
    cur_h = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, 256)

    m = -float("inf")
    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(partial_lse_ptr + cur_q * stride_lse_tok + s * stride_lse_split + cur_h)
        m = tl.maximum(m, lse_s)
    safe_m = tl.where(m == -float("inf"), 0.0, m)

    denom = 0.0
    acc = tl.zeros([256], dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(partial_lse_ptr + cur_q * stride_lse_tok + s * stride_lse_split + cur_h)
        w = tl.where(lse_s == -float("inf"), 0.0, tl.exp2(lse_s - safe_m))
        denom += w
        v_s = tl.load(partial_out_ptr + cur_q * stride_po_tok + s * stride_po_split + cur_h * stride_po_head + offs_d)
        acc += w * v_s

    inv = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    tl.store(out_rot_ptr + cur_q * stride_out_tok + cur_h * stride_out_head + offs_d, (acc * inv).to(tl.bfloat16))


def triton_sparse_mqa_s4x4_fwd(
    query_rot: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    lse_out: torch.Tensor | None,
    valid_counts: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Sparse MQA forward directly on 272-byte S4X-KV 4-bit rows with adaptive Split-KV."""
    del lse_out
    num_tokens, num_heads, _ = query_rot.shape
    if num_tokens == 0:
        return output
    lut, _ = _get_lut16(query_rot.device)
    kv_2d = kv.squeeze(1)
    idx_2d = indices.squeeze(1)
    block_h = max(16, triton.next_power_of_2(num_heads))
    use_sc = (num_tokens <= 2048 and num_heads <= 8 and output.dtype == torch.bfloat16)
    sc = _get_kv_scratch(query_rot.device, output.dtype) if use_sc else None
    out_rot = sc["out_rot"][:num_tokens, :num_heads] if sc is not None else torch.empty_like(output)

    # Adaptive Split-KV across 28 SMs on sm_86 (pure Python static branch -> 100% CUDAGraph-safe!)
    # B<=4 -> 8 splits (up to 32 blocks on 28 SMs); B<=8 -> 4 splits (32 blocks); B<=16 -> 2 splits.
    num_splits = 8 if num_tokens <= 4 else (4 if num_tokens <= 8 else (2 if num_tokens <= 16 else 1))
    if num_splits == 1:
        _s4x_kv4_sparse_mqa_decode_kernel[(num_tokens,)](
            query_rot,
            kv_2d,
            idx_2d,
            valid_counts,
            lut,
            out_rot,
            query_rot.stride(0),
            query_rot.stride(1),
            kv_2d.stride(0),
            idx_2d.stride(0),
            out_rot.stride(0),
            out_rot.stride(1),
            float(sm_scale) * float(LOG2E),
            int(kv_2d.shape[0]),
            NUM_HEADS=num_heads,
            BLOCK_H=block_h,
            BLOCK_N=32,
            num_warps=4,
            num_stages=2,
        )
    else:
        if sc is not None and num_tokens <= 32:
            partial_out = sc["partial_out"][:num_tokens, :num_splits, :num_heads]
            partial_lse = sc["partial_lse"][:num_tokens, :num_splits, :num_heads]
        else:
            partial_out = torch.empty(
                (num_tokens, num_splits, num_heads, _HEAD_DIM),
                dtype=torch.float32,
                device=query_rot.device,
            )
            partial_lse = torch.empty(
                (num_tokens, num_splits, num_heads),
                dtype=torch.float32,
                device=query_rot.device,
            )
        _s4x_kv4_sparse_mqa_decode_split_kernel[(num_tokens, num_splits)](
            query_rot,
            kv_2d,
            idx_2d,
            valid_counts,
            lut,
            partial_out,
            partial_lse,
            query_rot.stride(0),
            query_rot.stride(1),
            kv_2d.stride(0),
            idx_2d.stride(0),
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_lse.stride(0),
            partial_lse.stride(1),
            float(sm_scale) * float(LOG2E),
            int(kv_2d.shape[0]),
            NUM_HEADS=num_heads,
            NUM_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=32,
            num_warps=4,
            num_stages=2,
        )
        _s4x_kv4_merge_splits_kernel[(num_tokens, num_heads)](
            partial_out,
            partial_lse,
            out_rot,
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_lse.stride(0),
            partial_lse.stride(1),
            out_rot.stride(0),
            out_rot.stride(1),
            NUM_SPLITS=num_splits,
            num_warps=4,
        )
    _, h_t = _make_rht128_matrix(output.device, output.dtype)
    torch.matmul(out_rot.reshape(-1, 128), h_t, out=output.reshape(-1, 128))
    return output


# ---------------------------------------------------------------------------
# 4. Non-Invasive Hook into MistralSparseMQABackend (when S4X_KV_SPARSE_MQA=1)
# ---------------------------------------------------------------------------

def install_s4x_kv_sparse_mqa_hooks() -> None:
    """
    When env S4X_KV_SPARSE_MQA=1 is set on CUDA (sm_86), hijack the fp8_ds_mla
    uint8 row slot of MistralSparseMQABackend to store 272-byte S4X-KV 4-bit rows
    (3.76x smaller than BF16, 1.94x smaller than FP8, 100% sm_86-native & 3-Tier
    Offload compatible!).
    """
    global _S4X_KV_HOOKED
    if _S4X_KV_HOOKED:
        return
    if os.environ.get("S4X_KV_SPARSE_MQA", "0") != "1":
        return
    if not current_platform.is_cuda():
        return
    _S4X_KV_HOOKED = True

    from vllm.models.mistral.mistral5.nvidia import sparse_mqa as smqa
    from vllm.models.mistral.mistral5.nvidia import sparse_mqa_fp8_cache as smf
    from vllm.models.mistral.mistral5.nvidia.sparse_mqa_triton import triton_sparse_mqa_fwd

    # 1. Patch row byte size (528 B -> 272 B) in BOTH modules
    smf.FP8_ROW_BYTES = S4X_KV_ROW_BYTES
    smqa.FP8_ROW_BYTES = S4X_KV_ROW_BYTES

    # 2. Patch writer
    smf.write_fp8_rows = write_s4x_kv4_rows
    smqa.write_fp8_rows = write_s4x_kv4_rows

    # 3. Wrap prefill BF16 kernel so query is RHT-128 rotated in and output unrotated out
    def _s4x_prefill_bf16_wrapper(q, kv_rot, indices, scale, lse, valid_counts, out):
        q_rot = rht128_forward(q)
        out_rot = torch.empty_like(out)
        triton_sparse_mqa_fwd(q_rot, kv_rot, indices, scale, lse, valid_counts, out_rot)
        out.copy_(rht128_inverse(out_rot))
        return out

    def _s4x_decode_wrapper(q, kv, indices, scale, lse, valid_counts, out):
        nt, nh, _ = q.shape
        if nt <= 2048 and nh <= 8 and q.dtype == torch.bfloat16:
            h, _ = _make_rht128_matrix(q.device, q.dtype)
            q_rot = _get_kv_scratch(q.device, q.dtype)["q_rot"][:nt, :nh]
            torch.matmul(q.reshape(-1, 128), h, out=q_rot.reshape(-1, 128))
        else:
            q_rot = rht128_forward(q)
        return triton_sparse_mqa_s4x4_fwd(q_rot, kv, indices, scale, lse, valid_counts, out)

    # 4. Patch SparseMQAImpl.__init__ so is_fp8 (uint8 272-byte S4X-KV4) uses our kernels
    orig_impl_init = smqa.SparseMQAImpl.__init__

    def _s4x_impl_init(self, *args, **kwargs):
        orig_impl_init(self, *args, **kwargs)
        if self.is_fp8:
            self.kernel = _s4x_decode_wrapper
            self.dequantize_rows = triton_sparse_mqa_s4x4_gather_bf16
            self.prefill_kernel = _s4x_prefill_bf16_wrapper
            # Pre-allocate fixed-address 11 MiB scratch & RHT-128/LUT16 on active CUDA
            # device OUTSIDE any CUDA Graph capture / throwaway profiling pool.
            try:
                dev = torch.device("cuda", torch.cuda.current_device())
                _get_kv_scratch(dev, torch.bfloat16)
                _make_rht128_matrix(dev, torch.bfloat16)
                _get_lut16(dev)
            except Exception:
                pass

    smqa.SparseMQAImpl.__init__ = _s4x_impl_init  # type: ignore[method-assign]

    # 5. Patch customize_spec explicitly to guarantee state_content_bytes = 272
    @classmethod  # type: ignore[misc]
    def _s4x_customize_spec(cls, spec):
        if spec.dtype == torch.uint8:
            spec = replace(spec, state_content_bytes=S4X_KV_ROW_BYTES)
        return smqa.align_blocks_to_rows(spec)

    smqa.MistralSparseMQABackend.customize_spec = _s4x_customize_spec  # type: ignore[method-assign]

    # 6. Cap prefill BF16 dequant workspace to min(max_model_len, 65536) (64 MiB max
    #    instead of 384 MiB at 384K) so 12 GB GPUs unlock ~450K L1 S4X-KV4 tokens
    #    (full 384K single-request context!). Requests exceeding the workspace cap
    #    automatically route to the direct S4X-KV4 kernel (zero workspace needed).
    _ws_cap = int(os.environ.get("S4X_KV_PREFILL_WS_CAP", "65536"))

    def _s4x_prefill_ws_rows(vllm_config):
        return min(int(vllm_config.model_config.max_model_len), _ws_cap)

    smqa._prefill_workspace_rows = _s4x_prefill_ws_rows  # type: ignore[assignment]

    orig_num_fp8_prefills = smqa.num_fp8_prefills

    def _s4x_num_fp8_prefills(query_lens, seq_lens, rows_per_prefill_query=smqa._ROWS_PER_PREFILL_QUERY):
        if len(seq_lens) > 0 and int(seq_lens.max()) > _ws_cap:
            return len(seq_lens)
        return orig_num_fp8_prefills(query_lens, seq_lens, rows_per_prefill_query)

    smqa.num_fp8_prefills = _s4x_num_fp8_prefills  # type: ignore[assignment]
