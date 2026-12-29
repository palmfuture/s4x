#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
S4X Standard (A+) Damped Routed-Expert Per-Expert Hessian LDLQ for MoE Models.

Clean-room implementation of the verified Routed-H LDLQ recipe for packed 3D MoE
expert tensors ``[E, N, K]`` (``gate_up_proj`` and ``down_proj``):
  1. Shrinkage blending for low-token experts (``n_e < tau``, recommended ``tau >= 4 * K``):
       ``lam = max(0, 1 - n_e / tau)``
       ``H_final = (1 - lam) * H_expert + lam * H_shared``
  2. Exact FP64 block-diagonal RHT rotation ``H_rot = U^T H_final U`` and symmetrization.
  3. Damped Cholesky inverse upper factor:
       ``eps = max(trace(H_rot) / K * damp, 1e-6)``  (default ``damp = 0.3``)
       with automatic escalation to ``fallback_damp = 1.0`` (and 10x steps) on singularity.
  4. Vectorized batched Block-64 LDLQ across experts using ``preinvert_block64_diag``
     and ``encode_strips`` (0-bit parity with ``reference/s4x_ref_decoder_v1p1.py``).
  5. Optional per-tensor SQNR guardrail: if ``dSQNR < sqnr_drop_limit_db`` (default ``-1.0 dB``)
     against a no-H baseline SQNR, automatically re-quantizes at ``fallback_damp`` (``1.0``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

try:
    from .s4x_trellis_encoder import (
        ProfileSpec,
        STRIP_COLS,
        STRIP_ROWS,
        STRIP_W,
        TwoSidedRHT,
        encode_strips,
        get_profile,
        preinvert_block64_diag,
    )
except ImportError:
    from s4x_trellis_encoder import (  # type: ignore
        ProfileSpec,
        STRIP_COLS,
        STRIP_ROWS,
        STRIP_W,
        TwoSidedRHT,
        encode_strips,
        get_profile,
        preinvert_block64_diag,
    )


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("quantizer.routed_hessian requires PyTorch")


def rotate_3d_batch(w_3d_f32: Any, rht: TwoSidedRHT) -> Any:
    """Apply exact two-sided RHT ``W_rot[e] = V^T W[e] U`` to a 3D batch ``[E, N, K]``."""
    _require_torch()
    if w_3d_f32.dim() != 3:
        raise ValueError(f"Expected 3D tensor [E, N, K], got shape {tuple(w_3d_f32.shape)}")
    ce, N, K = int(w_3d_f32.shape[0]), int(w_3d_f32.shape[1]), int(w_3d_f32.shape[2])
    dev = w_3d_f32.device
    w_f32 = w_3d_f32.to(torch.float32)

    bs_in = rht._select_block_size(K)
    bs_out = rht._select_block_size(N)
    U = rht._get_torch_mat("u128" if bs_in == 128 else "u64", dev)
    V = rht._get_torch_mat("v128" if bs_out == 128 else "v64", dev)

    w_u = (w_f32.reshape(-1, bs_in) @ U).reshape(ce, N, K)
    return (
        (w_u.transpose(1, 2).contiguous().reshape(-1, bs_out) @ V)
        .reshape(ce, K, N)
        .transpose(1, 2)
        .contiguous()
    )


def rotate_hessian_f64(h_in_f64: Any, rht: TwoSidedRHT, device: Any = None) -> Any:
    """Compute symmetrized ``H_rot = U^T H U`` in FP64 for a ``[K, K]`` Hessian."""
    _require_torch()
    dev = device if device is not None else h_in_f64.device
    H = h_in_f64.to(device=dev, dtype=torch.float64)
    if H.dim() != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square 2D Hessian [K, K], got {tuple(H.shape)}")
    K = int(H.shape[0])
    bs = rht._select_block_size(K)
    U = rht._get_torch_mat("u128" if bs == 128 else "u64", dev).to(torch.float64)
    nb = K // bs
    H_u = (H.reshape(K, nb, bs) @ U).reshape(K, K)
    H_rot = (H_u.t().contiguous().reshape(K, nb, bs) @ U).reshape(K, K).t().contiguous()
    return 0.5 * (H_rot + H_rot.t())


def blend_routed_expert_hessian(
    h_expert: Optional[Any],
    h_shared: Any,
    routed_tokens: int,
    min_tokens: Optional[int] = None,
) -> Tuple[Any, float]:
    """
    Blend a per-expert routed Hessian with a shared fallback Hessian when ``routed_tokens < tau``.

    Default ``tau = 4 * K`` (matching S4X Standard A+: ``>= 4 * K`` tokens/expert).
    Returns ``(H_final_f64, blend_lambda)`` where ``blend_lambda in [0.0, 1.0]``.
    """
    _require_torch()
    H_sh = h_shared.to(torch.float64)
    K = int(H_sh.shape[0])
    tau = int(min_tokens) if min_tokens is not None else (4 * K)
    n_e = max(0, int(routed_tokens))
    if h_expert is None or n_e == 0:
        return H_sh.clone(), 1.0
    H_ex = h_expert.to(device=H_sh.device, dtype=torch.float64)
    if tau <= 0 or n_e >= tau:
        return H_ex, 0.0
    lam = 1.0 - (float(n_e) / float(tau))
    return (1.0 - lam) * H_ex + lam * H_sh, float(lam)


def build_damped_hinv_upper(
    h_norm_f64: Any,
    rht: TwoSidedRHT,
    device: Any = None,
    damp: float = 0.3,
    fallback_damp: float = 1.0,
) -> Tuple[Any, Any, Any, float, float, bool]:
    """
    Compute ``(H_rot_f32, Hinv_u_f32, dead_cols, actual_damp, eps, chol_fallback)``.

    Uses ``H_damped = H_rot + eps * I`` where ``eps = max(mean(diag(H_rot)) * damp, 1e-6)``
    and ``Hinv_u = upper_chol(H_damped^{-1})`` in FP64 -> FP32.
    """
    _require_torch()
    dev = device if device is not None else h_norm_f64.device
    H_rot = rotate_hessian_f64(h_norm_f64, rht, dev)
    diag = torch.diagonal(H_rot)
    dead = diag <= 0.0
    if bool(dead.any()):
        H_rot = H_rot.clone()
        H_rot[dead, dead] = 1.0
    mean_diag = float(torch.diagonal(H_rot).mean().item())

    fb = float(fallback_damp)
    if fb <= float(damp):
        fb = float(damp) * 10.0
    attempt_damps = [float(damp), fb, fb * 10.0, fb * 100.0, fb * 1000.0]

    last_err: Optional[Exception] = None
    for idx, ad in enumerate(attempt_damps):
        eps = max(mean_diag * float(ad), 1e-6)
        H_d = H_rot.clone()
        H_d.diagonal().add_(eps)
        try:
            L = torch.linalg.cholesky(H_d)
            H_inv = torch.cholesky_inverse(L)
            Hinv_u = torch.linalg.cholesky(H_inv, upper=True).to(torch.float32).contiguous()
            return (
                H_rot.to(torch.float32).contiguous(),
                Hinv_u,
                dead.contiguous(),
                float(ad),
                float(eps),
                idx > 0,
            )
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Cholesky failed at all damping levels {attempt_damps}: {last_err}")


def _quantize_experts_batch_ldlq(
    w_3d: Any,
    hinv_u_3d: Any,
    dead_2d: Any,
    prof: ProfileSpec,
    rht: TwoSidedRHT,
    unit: float,
    n_starts: int,
    chunk_experts: int,
) -> Tuple[Any, Any, Any, float]:
    """Run vectorized Block-64 LDLQ on ``[E, N, K]`` in expert chunks of size ``chunk_experts``."""
    _require_torch()
    E, N, K = int(w_3d.shape[0]), int(w_3d.shape[1]), int(w_3d.shape[2])
    if N % STRIP_ROWS != 0 or K % STRIP_COLS != 0:
        raise ValueError(f"Expert weight shape {(E, N, K)} must be multiple of (*, {STRIP_ROWS}, {STRIP_COLS})")
    nt, kt = N // STRIP_ROWS, K // STRIP_COLS
    dev = w_3d.device

    q_data_all = torch.empty((E, nt, kt, prof.strip_bytes), device="cpu", dtype=torch.uint8)
    s_row_eff_all = torch.empty((E, N), device="cpu", dtype=torch.float32)
    q_s8_all = torch.empty((E, N, K), device="cpu", dtype=torch.int8)

    sig_sum = 0.0
    mse_sum = 0.0

    for e0 in range(0, E, chunk_experts):
        e1 = min(e0 + chunk_experts, E)
        ce = e1 - e0

        w_rot = rotate_3d_batch(w_3d[e0:e1].to(dev, dtype=torch.float32), rht)
        w_work = w_rot.clone()
        dead_c = dead_2d[e0:e1].to(dev)
        if bool(dead_c.any()):
            w_work = w_work.masked_fill(dead_c.unsqueeze(1), 0.0)

        s_row = w_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        w_norm = w_work / s_row

        hinv_c = hinv_u_3d[e0:e1].to(dev, dtype=torch.float32)
        hinv1_inv = preinvert_block64_diag(hinv_c)  # [ce, kt, 64, 64]

        for j in range(kt):
            i1, i2 = j * STRIP_COLS, (j + 1) * STRIP_COLS
            w_blk = w_norm[:, :, i1:i2].contiguous()
            strips = w_blk.view(ce * nt, STRIP_W).contiguous()
            q_f32_s, q_s8_s, p_s = encode_strips(
                strips, prof, unit=unit, n_starts=n_starts, return_packed=True
            )
            q_blk = q_f32_s.view(ce, N, STRIP_COLS)
            q_s8_all[e0:e1, :, i1:i2] = q_s8_s.cpu().view(ce, N, STRIP_COLS)
            q_data_all[e0:e1, :, j, :] = p_s.cpu().view(ce, nt, prof.strip_bytes)

            if i2 < K:
                err1 = torch.bmm(w_blk - q_blk, hinv1_inv[:, j, :, :])
                w_norm[:, :, i2:] -= torch.bmm(err1, hinv_c[:, i1:i2, i2:])

        sr_eff = (s_row.squeeze(-1).cpu().to(torch.float32) * float(unit)).contiguous()
        s_row_eff_all[e0:e1] = sr_eff
        q_rot_c = q_s8_all[e0:e1].to(torch.float32) * sr_eff.unsqueeze(-1)
        w_rot_cpu = w_rot.cpu()
        sig_sum += float(w_rot_cpu.pow(2).sum().item())
        mse_sum += float((w_rot_cpu - q_rot_c).pow(2).sum().item())

    sqnr_db = 10.0 * math.log10(max(sig_sum, 1e-12) / max(mse_sum, 1e-12))
    return q_data_all, s_row_eff_all, q_s8_all, float(sqnr_db)


def quantize_routed_experts_ldlq(
    w_3d: Any,
    hessians: Sequence[Any],
    rht: Optional[TwoSidedRHT] = None,
    profile: Union[str, ProfileSpec] = "rpq_3p0",
    unit: Optional[float] = None,
    damp: float = 0.3,
    fallback_damp: float = 1.0,
    n_starts: int = 2,
    chunk_experts: int = 32,
    baseline_sqnr_db: Optional[float] = None,
    sqnr_drop_limit_db: float = -1.0,
) -> Dict[str, Any]:
    """
    Quantize a packed 3D MoE expert weight tensor ``[E, N, K]`` with damped per-expert Routed-H LDLQ.

    If ``baseline_sqnr_db`` is provided and ``(sqnr_db - baseline_sqnr_db) < sqnr_drop_limit_db``,
    automatically re-quantizes using ``fallback_damp`` (default ``1.0``) as the S4X A+ SQNR guardrail.
    """
    _require_torch()
    prof = get_profile(profile)
    if w_3d.dim() != 3:
        raise ValueError(f"Expected 3D expert tensor [E, N, K], got {tuple(w_3d.shape)}")
    E, N, K = int(w_3d.shape[0]), int(w_3d.shape[1]), int(w_3d.shape[2])
    if len(hessians) != E:
        raise ValueError(f"Expected {E} per-expert Hessians, got {len(hessians)}")

    dev = w_3d.device
    rot = rht if rht is not None else TwoSidedRHT(device=dev)
    u = prof.default_unit if unit is None else float(unit)

    def _build_all(req_damp: float) -> Tuple[Any, Any, int]:
        hinv_list: List[Any] = []
        dead_list: List[Any] = []
        n_chol_fb = 0
        for e in range(E):
            _, hinv_u, dead, _, _, chol_fb = build_damped_hinv_upper(
                hessians[e], rot, device=dev, damp=req_damp, fallback_damp=fallback_damp
            )
            hinv_list.append(hinv_u.cpu())
            dead_list.append(dead.cpu())
            if chol_fb:
                n_chol_fb += 1
        return torch.stack(hinv_list, dim=0), torch.stack(dead_list, dim=0), n_chol_fb

    hinv_3d, dead_2d, n_chol_fb = _build_all(damp)
    q_data, s_row_eff, q_s8, sqnr_db = _quantize_experts_batch_ldlq(
        w_3d, hinv_3d, dead_2d, prof, rot, u, n_starts, max(1, int(chunk_experts))
    )

    guardrail_triggered = False
    used_damp = float(damp)
    if baseline_sqnr_db is not None and (sqnr_db - float(baseline_sqnr_db)) < float(sqnr_drop_limit_db):
        guardrail_triggered = True
        used_damp = float(fallback_damp)
        hinv_fb, dead_fb, n_chol_fb = _build_all(fallback_damp)
        q_data, s_row_eff, q_s8, sqnr_db = _quantize_experts_batch_ldlq(
            w_3d, hinv_fb, dead_fb, prof, rot, u, n_starts, max(1, int(chunk_experts))
        )

    return {
        "q_data": q_data,
        "s_row_eff": s_row_eff,
        "q_s8": q_s8,
        "unit": float(u),
        "sqnr_db": float(sqnr_db),
        "profile": prof,
        "shape": (E, N, K),
        "damp": used_damp,
        "chol_fallbacks": int(n_chol_fb),
        "guardrail_triggered": guardrail_triggered,
    }
