#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
S4X Dense ASR Standard: Layer-by-Layer Sequential X_q PTQ & Optional QEP.

Implements exact sequential error propagation for dense encoder/ASR/Transformer models
in pure S4X-RPQ v1.1 wire format (0x rht_i8):
  1. Accumulates rotated input Hessian ``H = (1/N) sum (X_q U)^T (X_q U)`` in FP64
     using actual quantized activations ``X_q`` propagated from preceding quantized layers
     (with non-quantized weights simulated in BF16 when desired).
  2. Optionally accumulates cross-covariance ``G = (1/N) sum ((X_fp - X_q) U)^T (X_q U)``
     for QEP target correction (default ``qep_alpha = 0.0``, pure Sequential ``X_q``).
  3. Computes FP64 damped Cholesky inverse upper factor ``Hinv_u`` (default ``damp_pct = 0.05``
     locked for Dense ASR).
  4. Quantizes each ``nn.Linear`` via ``quantize_linear_weight(..., n_starts=4, calibrate=True)``,
     dequantizes back to ``W_deq = V Q_rot U^T`` in-place so all downstream layers observe
     real quantized activations ``X_q``, and reports exact rotated-space ``rel_H_err`` and SQNR.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore

try:
    from .s4x_trellis_encoder import (
        ProfileSpec,
        TwoSidedRHT,
        get_profile,
        quantize_linear_weight,
    )
except ImportError:
    from s4x_trellis_encoder import (  # type: ignore
        ProfileSpec,
        TwoSidedRHT,
        get_profile,
        quantize_linear_weight,
    )


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("quantizer.sequential_ptq requires PyTorch")


def _rht_in(x: Any, rht: TwoSidedRHT, inverse: bool = False) -> Any:
    """Apply input-side block RHT ``x U`` (or ``x U^T`` when ``inverse=True``) along last dim."""
    K = int(x.shape[-1])
    bs = rht._select_block_size(K)
    U = rht._get_torch_mat("u128" if bs == 128 else "u64", x.device)
    mat = U.t() if inverse else U
    return (x.reshape(-1, bs) @ mat).reshape_as(x)


def _rht_out(w: Any, rht: TwoSidedRHT, inverse: bool = False) -> Any:
    """Apply output-side block RHT ``V^T w`` (or ``V w`` when ``inverse=True``) along dim 0 of 2D ``[N, K]``."""
    N, K = int(w.shape[0]), int(w.shape[1])
    bs = rht._select_block_size(N)
    V = rht._get_torch_mat("v128" if bs == 128 else "v64", w.device)
    mat = V.t() if inverse else V
    return (w.t().contiguous().reshape(-1, bs) @ mat).reshape(K, N).t().contiguous()


def dequantize_rotated_weight(q_rot: Any, rht: TwoSidedRHT) -> Any:
    """Invert two-sided RHT: ``W_deq = V Q_rot U^T`` for 2D ``[N, K]``."""
    _require_torch()
    return _rht_in(_rht_out(q_rot.to(torch.float32), rht, inverse=True), rht, inverse=True).contiguous()


def accumulate_rotated_hessian(
    xs_q: Sequence[Any],
    rht: TwoSidedRHT,
    xs_fp: Optional[Sequence[Any]] = None,
    device: Any = None,
) -> Tuple[Any, Optional[Any]]:
    """
    Accumulate normalized FP64 rotated Hessian ``H_rot`` (and optional QEP cross-term ``G_rot``)
    across a sequence of calibration activation tensors ``[..., K]``.
    """
    _require_torch()
    if not xs_q:
        raise ValueError("xs_q must contain at least one activation tensor")
    dev = device if device is not None else xs_q[0].device
    K = int(xs_q[0].shape[-1])
    H_acc = torch.zeros((K, K), device=dev, dtype=torch.float64)
    G_acc = torch.zeros((K, K), device=dev, dtype=torch.float64) if xs_fp is not None else None
    n_tok = 0

    for i, xq_raw in enumerate(xs_q):
        xq = xq_raw.to(device=dev, dtype=torch.float32).reshape(-1, K)
        if xq.shape[0] == 0:
            continue
        xqr = _rht_in(xq, rht, inverse=False)
        H_acc.add_((xqr.t() @ xqr).to(torch.float64))
        if xs_fp is not None and G_acc is not None:
            xfp = xs_fp[i].to(device=dev, dtype=torch.float32).reshape(-1, K)
            if xfp.shape == xq.shape:
                dxr = _rht_in(xfp - xq, rht, inverse=False)
                G_acc.add_((dxr.t() @ xqr).to(torch.float64))
        n_tok += int(xq.shape[0])

    denom = max(1, n_tok)
    H = (H_acc / float(denom)).to(torch.float32)
    G = (G_acc / float(denom)).to(torch.float64) if G_acc is not None else None
    return H, G


def compute_damped_hinv_upper_f64(
    h_rot: Any,
    damp_pct: float = 0.05,
) -> Tuple[Any, Any]:
    """
    Compute upper-triangular Cholesky factor ``Hinv_u`` of ``(H_rot + lam * I)^{-1}`` in FP64.

    Returns ``(Hinv_u_f32, dead_cols_bool)``.
    """
    _require_torch()
    K = int(h_rot.shape[0])
    H64 = 0.5 * (h_rot.to(torch.float64) + h_rot.to(torch.float64).t())
    diag = torch.diagonal(H64)
    dead = diag <= 0.0
    if bool(dead.any()):
        H64 = H64.clone()
        H64[dead, dead] = 1.0
    mean_diag = float(torch.diagonal(H64).mean().clamp(min=1e-6).item())

    damp = max(float(damp_pct), 1e-4)
    for mult in (1.0, 4.0, 16.0, 64.0, 256.0):
        H_d = H64.clone()
        H_d.diagonal().add_(damp * mult * mean_diag)
        try:
            L = torch.linalg.cholesky(H_d)
            del H_d
            H_inv = torch.cholesky_inverse(L)
            del L
            Hinv_u = torch.linalg.cholesky(H_inv, upper=True).to(torch.float32).contiguous()
            del H_inv
            return Hinv_u, dead.contiguous()
        except Exception:
            continue
    raise RuntimeError(f"FP64 Cholesky failed for K={K} starting at damp_pct={damp_pct}")


def compute_damped_hinv_upper_f64_cpu_lowmem(
    h_rot_f64_cpu: Any,
    damp_pct: float = 0.05,
    consume_input: bool = False,
) -> Tuple[Any, Any]:
    """
    Exact FP64 Cholesky inverse upper factor computed strictly on CPU (0 B GPU VRAM) with
    minimal peak RAM by freeing intermediate FP64 buffers between steps.

    Produces mathematically identical FP64 results to ``compute_damped_hinv_upper_f64``
    while keeping GPU VRAM at 0 B even for K=28,672..53,248.
    """
    _require_torch()
    import gc

    K = int(h_rot_f64_cpu.shape[0])
    H_base = h_rot_f64_cpu.detach().to(device="cpu", dtype=torch.float64)
    if consume_input and H_base.is_contiguous():
        # Block-tiled in-place symmetrization (<= 32 MiB temp buffer instead of full KxK FP64 copy)
        blk = 2048
        for r0 in range(0, K, blk):
            r1 = min(r0 + blk, K)
            db = H_base[r0:r1, r0:r1]
            db.copy_(0.5 * (db + db.t()))
            for c0 in range(r1, K, blk):
                c1 = min(c0 + blk, K)
                avg = 0.5 * (H_base[r0:r1, c0:c1] + H_base[c0:c1, r0:r1].t())
                H_base[r0:r1, c0:c1].copy_(avg)
                H_base[c0:c1, r0:r1].copy_(avg.t())
        H64 = H_base
    else:
        H64 = 0.5 * (H_base + H_base.t())

    diag = torch.diagonal(H64)
    dead = (diag <= 0.0).clone().contiguous()
    if bool(dead.any()):
        H64[dead, dead] = 1.0
    mean_diag = float(torch.diagonal(H64).mean().clamp(min=1e-6).item())
    damp = max(float(damp_pct), 1e-4)

    for mult_idx, mult in enumerate((1.0, 4.0, 16.0, 64.0, 256.0)):
        add_val = damp * mult * mean_diag
        # On first try with consume_input=True we still clone only if we need retries;
        # save original diagonal (1D vector, negligible RAM) to restore in-place on retry!
        orig_diag = torch.diagonal(H64).clone()
        H64.diagonal().add_(add_val)
        L = None
        H_inv = None
        try:
            L = torch.linalg.cholesky(H64)
            # If consume_input and successful, we can free H64 before allocating H_inv
            if consume_input:
                H64.resize_(0)
                gc.collect()
            H_inv = torch.cholesky_inverse(L)
            del L
            L = None
            gc.collect()
            Hinv_u_f64 = torch.linalg.cholesky(H_inv, upper=True)
            del H_inv
            H_inv = None
            Hinv_u = Hinv_u_f64.to(torch.float32).contiguous()
            del Hinv_u_f64
            gc.collect()
            return Hinv_u, dead
        except Exception:
            if L is not None:
                del L
            if H_inv is not None:
                del H_inv
            if H64.numel() == K * K:
                H64.diagonal().copy_(orig_diag)
            else:
                raise RuntimeError(f"CPU FP64 Cholesky failed mid-step for K={K}")
            gc.collect()
            continue
    raise RuntimeError(f"CPU FP64 Cholesky failed for K={K} starting at damp_pct={damp_pct}")


def compute_damped_hinv_upper_f32_gpu_lowmem(
    h_rot_f64_cpu: Any,
    damp_pct: float = 0.05,
    device: Any = "cuda",
    consume_input: bool = False,
) -> Tuple[Any, Any, bool]:
    """
    Fast GPU FP32 Cholesky for ``--low-memory --cholesky-precision fp32`` with automatic
    CPU FP64 fallback whenever VRAM is insufficient or FP32 Cholesky fails / produces non-finite values.

    Accepts either a CPU FP64/FP32 Hessian or a GPU-resident Hessian directly (zero CPU round-trip).
    Downstream LDLQ always consumes ``Hinv_u`` in FP32; on consumer/Blackwell GPUs with slow FP64
    and multi-core CPUs, GPU FP32 Cholesky is ~50-100x faster (e.g. ~4.8s vs ~300s for K=19,968)
    while keeping Peak VRAM ~7.7 GiB (< 12 GB).

    Returns ``(Hinv_u_f32_cpu, dead_cpu, fell_back_to_f64)``.
    """
    _require_torch()
    import gc

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    K = int(h_rot_f64_cpu.shape[0])
    already_on_dev = (h_rot_f64_cpu.device == dev)
    # Peak additional VRAM needed beyond input: ~2.5x K^2*4 B (sym/chol/inv) + 0.8 GiB solver scratch
    mult_need = 2.2 if already_on_dev else 3.0
    need_bytes = int(mult_need * K * K * 4) + int(0.8 * (1024 ** 3))
    can_use_gpu = False
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.set_device(dev)
            torch.cuda.empty_cache()
            free_b, _tot_b = torch.cuda.mem_get_info(dev)
            can_use_gpu = free_b >= need_bytes
        except Exception:
            can_use_gpu = False

    if not can_use_gpu:
        h_cpu_fb = h_rot_f64_cpu.detach().to(device="cpu", dtype=torch.float64)
        hinv_u, dead = compute_damped_hinv_upper_f64_cpu_lowmem(
            h_cpu_fb, damp_pct=damp_pct, consume_input=True
        )
        return hinv_u, dead, True

    H32 = None
    L = None
    H_inv = None
    orig_diag = None
    try:
        torch.cuda.set_device(dev)
        if already_on_dev and h_rot_f64_cpu.dtype == torch.float32:
            H_src = h_rot_f64_cpu.detach()
        else:
            H_src = h_rot_f64_cpu.detach().to(device=dev, dtype=torch.float32)
        # Out-of-place symmetrization (in-place add_ with .t() raises RuntimeError in PyTorch!)
        H32 = (H_src + H_src.t()).mul_(0.5)
        if H_src is not h_rot_f64_cpu:
            del H_src
        elif consume_input and already_on_dev and h_rot_f64_cpu.is_contiguous():
            h_rot_f64_cpu.resize_(0)

        diag = torch.diagonal(H32)
        dead_dev = (diag <= 0.0).clone()
        if bool(dead_dev.any()):
            H32[dead_dev, dead_dev] = 1.0
        mean_diag = float(torch.diagonal(H32).mean().clamp(min=1e-6).item())
        damp = max(float(damp_pct), 1e-4)
        orig_diag = torch.diagonal(H32).clone()

        for mult in (1.0, 4.0, 16.0):
            H32.diagonal().copy_(orig_diag)
            H32.diagonal().add_(damp * mult * mean_diag)
            try:
                L = torch.linalg.cholesky(H32)
                del H32
                H32 = None
                H_inv = torch.cholesky_inverse(L)
                del L
                L = None
                Hinv_u_dev = torch.linalg.cholesky(H_inv, upper=True)
                del H_inv
                H_inv = None
                if not bool(torch.isfinite(Hinv_u_dev).all().item()):
                    del Hinv_u_dev
                    raise RuntimeError("Non-finite GPU FP32 Hinv_u")
                Hinv_u_cpu = Hinv_u_dev.detach().to(device="cpu", dtype=torch.float32).contiguous()
                dead_cpu = dead_dev.detach().to(device="cpu").contiguous()
                del Hinv_u_dev, dead_dev, orig_diag
                orig_diag = None
                torch.cuda.empty_cache()
                if consume_input and (not already_on_dev) and h_rot_f64_cpu.is_contiguous():
                    h_rot_f64_cpu.resize_(0)
                    gc.collect()
                return Hinv_u_cpu, dead_cpu, False
            except Exception:
                if L is not None:
                    del L
                    L = None
                if H_inv is not None:
                    del H_inv
                    H_inv = None
                if H32 is None:
                    break
                continue
    except Exception:
        pass
    finally:
        for obj in (H32, L, H_inv, orig_diag):
            if obj is not None:
                del obj
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Automatic exact CPU FP64 fallback (never loses accuracy or crashes on ill-conditioned layers)
    H_cpu = h_rot_f64_cpu.detach().to(device="cpu", dtype=torch.float64)
    hinv_u, dead = compute_damped_hinv_upper_f64_cpu_lowmem(
        H_cpu, damp_pct=damp_pct, consume_input=consume_input
    )
    return hinv_u, dead, True


def apply_qep_correction(
    w: Any,
    h_rot: Any,
    g_rot: Any,
    rht: TwoSidedRHT,
    alpha: float = 0.5,
    qep_damp: float = 0.15,
    max_rel_delta: float = 0.15,
) -> Tuple[Any, float]:
    """Compute QEP target weight ``W* = W + alpha * ((W U) G (H + lam I)^{-1}) U^T`` with norm clamp."""
    _require_torch()
    H64 = 0.5 * (h_rot.to(torch.float64) + h_rot.to(torch.float64).t())
    mean_diag = float(torch.diagonal(H64).mean().clamp(min=1e-6).item())
    H64 = H64.clone()
    H64.diagonal().add_(float(qep_damp) * mean_diag)
    L = torch.linalg.cholesky(H64)
    M = torch.cholesky_solve(g_rot.to(torch.float64).t(), L).t()
    w_rot_in = _rht_in(w.to(torch.float32), rht, inverse=False).to(torch.float64)
    delta = _rht_in((w_rot_in @ M).to(torch.float32), rht, inverse=True)
    rel_delta = float((delta.norm() / w.to(torch.float32).norm().clamp(min=1e-8)).item())
    eff_alpha = float(alpha)
    if rel_delta * eff_alpha > float(max_rel_delta):
        eff_alpha = float(max_rel_delta) / max(rel_delta, 1e-8)
    return (w.to(torch.float32) + eff_alpha * delta).contiguous(), float(rel_delta * eff_alpha)


def quantize_linear_sequential_xq(
    mod: Any,
    xs_q: Sequence[Any],
    rht: Optional[TwoSidedRHT] = None,
    profile: Union[str, ProfileSpec] = "rpq_4p0",
    damp_pct: float = 0.05,
    n_starts: int = 4,
    calibrate: bool = True,
    unit: Optional[float] = None,
    xs_fp: Optional[Sequence[Any]] = None,
    qep_alpha: float = 0.0,
    qep_damp: float = 0.15,
    inplace_dequant: bool = True,
) -> Dict[str, Any]:
    """
    Quantize a single ``nn.Linear`` layer in-place using Sequential ``X_q`` PTQ.

    Defaults match the locked S4X Dense ASR Standard (``seq_fleurs_xq``):
      - ``profile="rpq_4p0"``
      - ``damp_pct=0.05``
      - ``n_starts=4``
      - ``calibrate=True`` (per-layer optimal unit)
      - ``qep_alpha=0.0`` (pure Sequential ``X_q``)
    """
    _require_torch()
    prof = get_profile(profile)
    dev = mod.weight.device
    rot = rht if rht is not None else TwoSidedRHT(device=dev)

    w_orig = mod.weight.data.to(device=dev, dtype=torch.float32).clone()
    H_rot, G_rot = accumulate_rotated_hessian(
        xs_q, rot, xs_fp=(xs_fp if qep_alpha > 0.0 else None), device=dev
    )
    Hinv_u, dead = compute_damped_hinv_upper_f64(H_rot, damp_pct=damp_pct)

    w_target = w_orig
    qep_rel = 0.0
    if qep_alpha > 0.0 and G_rot is not None:
        w_target, qep_rel = apply_qep_correction(
            w_orig, H_rot, G_rot, rot, alpha=qep_alpha, qep_damp=qep_damp
        )

    res = quantize_linear_weight(
        w_target,
        profile=prof,
        rht=rot,
        unit=unit,
        n_starts=n_starts,
        apply_rht=True,
        hinv_u=Hinv_u,
        dead_cols=dead,
        calibrate=calibrate,
    )

    q_rot_dev = res["q_rot"].to(device=dev, dtype=torch.float32)
    w_rot_orig = rot.rotate_weight(w_orig)
    dW = w_rot_orig - q_rot_dev
    num = float(((dW @ H_rot) * dW).sum().item())
    den = float(((w_rot_orig @ H_rot) * w_rot_orig).sum().item()) + 1e-12
    rel_h_err = num / den

    if inplace_dequant:
        w_deq = dequantize_rotated_weight(q_rot_dev, rot)
        mod.weight.data.copy_(w_deq.to(dtype=mod.weight.dtype))

    res["rel_h_err"] = float(rel_h_err)
    res["qep_rel_delta"] = float(qep_rel)
    return res
