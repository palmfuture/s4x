#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
Universal Layer-by-Layer Sequential X_q + Routed-H PTQ Engine for HuggingFace Models.

Supports ANY standard HuggingFace Transformer architecture (Dense LLMs, MoE with 2D
or packed 3D experts, VLMs, and Encoder/Decoder models) — including Llama, Qwen2/2.5/3/4,
Mistral, Mixtral, DeepSeek, Gemma, Phi, OLMo, GPT-2, GPT-NeoX, OPT, and custom models:

  1. Captures Layer 0 input activations (X_q) via an architecture-agnostic Catcher hook
     (with optional INT8 per-row embedding quantization applied first so X_q reflects
     real runtime embeddings).
  2. Streams one transformer layer at a time onto the compute device:
       - Pass 1: Accumulates streaming FP64 rotated Hessians H = (1/N) sum (X_q U)^T (X_q U)
         plus MoE shared/per-expert routed Hessians with shrinkage blending (tau = 4*K).
       - Quantize: Applies S4X Standard (A+) allocation — preserving critical tensors
         (dense trunk / attention / shared experts / MTP / embeddings / lm_head) at
         per-row symmetric INT8 (weight_i8 + scale_f32) when enabled, and quantizing
         eligible layers/experts to S4X-RPQ v1.1 (rpq_2p5..rpq_4p0) with damped LDLQ.
       - In-place dequantization: W_deq = V Q_rot U^T (or INT8 deq) replaces layer weights
         before Pass 2.
       - Pass 2: Propagates real quantized activations X_q to the next layer.
  3. Always persists a crash-safe rolling X_q checkpoint (1 latest layer on disk) +
     256 B-aligned per-layer staging shards with SHA-256 verification for instant --resume.
  4. Exports final 256 B-aligned .safetensors shards, s4x_manifest.json, updated config.json,
     quant summary JSON, and cleans up X_q checkpoints on completion unless --keep-xq is set.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore

try:
    from safetensors import safe_open  # type: ignore
except ImportError:  # pragma: no cover
    safe_open = None  # type: ignore

try:
    from .s4x_trellis_encoder import (
        PROFILES,
        STRIP_COLS,
        STRIP_ROWS,
        TwoSidedRHT,
        get_profile,
        quantize_linear_weight,
    )
    from .s4x_exporter import (
        RawTensor,
        build_layer_manifest_entry,
        build_manifest,
        quantize_per_row_symmetric_int8,
        read_safetensors_file,
        update_config_json,
        verify_aligned_safetensors,
        write_aligned_safetensors,
        write_manifest,
        write_sharded_aligned_safetensors,
    )
    from .auto_alloc import (
        INT8_PER_ROW_RATE,
        NORMATIVE_RATES,
        TensorAllocationItem,
        build_aplus_allocation,
        build_simple_allocation,
        classify_tensor_role,
        load_allocation_plan,
        parse_target_size,
        validate_allocation_rate,
    )
    from .routed_hessian import (
        blend_routed_expert_hessian,
        build_damped_hinv_upper,
        quantize_routed_experts_ldlq,
        rotate_hessian_f64,
    )
    from .sequential_ptq import (
        compute_damped_hinv_upper_f32_gpu_lowmem,
        compute_damped_hinv_upper_f64,
        compute_damped_hinv_upper_f64_cpu_lowmem,
        dequantize_rotated_weight,
    )
    from .nvme_xq import (
        DiskStreamingHFModel,
        NVMeXQStore,
        get_process_mem_gib,
        release_host_and_cuda_mem,
    )
    from .xq_checkpoint import (
        DEFAULT_CKPT_SUBDIR,
        XQCheckpointManager,
        compute_config_fingerprint,
        sha256_file,
    )
except ImportError:
    from s4x_trellis_encoder import (  # type: ignore
        PROFILES,
        STRIP_COLS,
        STRIP_ROWS,
        TwoSidedRHT,
        get_profile,
        quantize_linear_weight,
    )
    from s4x_exporter import (  # type: ignore
        RawTensor,
        build_layer_manifest_entry,
        build_manifest,
        quantize_per_row_symmetric_int8,
        read_safetensors_file,
        update_config_json,
        verify_aligned_safetensors,
        write_aligned_safetensors,
        write_manifest,
        write_sharded_aligned_safetensors,
    )
    from auto_alloc import (  # type: ignore
        INT8_PER_ROW_RATE,
        NORMATIVE_RATES,
        TensorAllocationItem,
        build_aplus_allocation,
        build_simple_allocation,
        classify_tensor_role,
        load_allocation_plan,
        parse_target_size,
        validate_allocation_rate,
    )
    from routed_hessian import (  # type: ignore
        blend_routed_expert_hessian,
        build_damped_hinv_upper,
        quantize_routed_experts_ldlq,
        rotate_hessian_f64,
    )
    from sequential_ptq import (  # type: ignore
        compute_damped_hinv_upper_f32_gpu_lowmem,
        compute_damped_hinv_upper_f64,
        compute_damped_hinv_upper_f64_cpu_lowmem,
        dequantize_rotated_weight,
    )
    from nvme_xq import (  # type: ignore
        DiskStreamingHFModel,
        NVMeXQStore,
        get_process_mem_gib,
        release_host_and_cuda_mem,
    )
    from xq_checkpoint import (  # type: ignore
        DEFAULT_CKPT_SUBDIR,
        XQCheckpointManager,
        compute_config_fingerprint,
        sha256_file,
    )


EMBED_PATTERNS = (
    "embed_tokens",
    "word_embeddings",
    "wte",
    "embed_in",
    "embed_out",
    "lm_head",
    "per_layer_model_projection",
    "embed_tokens_per_layer",
)

NORM_PATTERNS = (
    "layernorm",
    "layer_norm",
    "rmsnorm",
    "rms_norm",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "q_norm",
    "k_norm",
    "ln_f",
    "ln_1",
    "ln_2",
    "norm",
)

ROUTER_LEAF_NAMES = ("gate", "router", "router_gate", "moe_gate")

AUX_CONFIG_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "LICENSE",
    "USAGE_POLICY.md",
)

CANDIDATE_LAYERS_PATHS = (
    "model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
    "decoder.layers",
    "encoder.layers",
    "model.encoder.layers",
    "layers",
)

_SYNTHETIC_CORPUS = [
    (
        "The S4X-RPQ vector trellis quantizer applies a deterministic two-sided Randomized "
        "Hadamard Transform before encoding 16x64 weight strips with zero SFU instructions. "
        "Layer-by-layer Sequential X_q propagation ensures downstream Hessians match the true "
        "quantized activation distribution across dense attention and routed MoE experts."
    ),
    (
        "def solve_ldlq(H_rot, W_rot, damp=0.05):\n"
        "    # Compute upper-triangular Cholesky inverse factor in FP64 for numerical stability\n"
        "    diag_mean = H_rot.diagonal().mean().clamp(min=1e-6)\n"
        "    L = torch.linalg.cholesky(H_rot + damp * diag_mean * torch.eye(H_rot.shape[0]))\n"
        "    return torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)\n"
    ),
    (
        "In distributed inference across heterogeneous accelerators, memory bandwidth dominates "
        "single-token decode latency while tensor-core throughput governs long-context prefill. "
        "Preserving critical dense projections and embeddings in per-row symmetric INT8 bounds "
        "KL divergence while sub-4-bit routed experts cut checkpoint footprint by over 5x."
    ),
    (
        "การควอนไทซ์โมเดลภาษาขนาดใหญ่แบบส่งต่อค่าสัญญาณจริงทีละชั้น (Sequential X_q) "
        "ช่วยลดความคลาดเคลื่อนสะสมและทำให้สามารถหยุดแล้วเริ่มต่อได้ทันทีโดยไม่ต้องคำนวณชั้นเดิมซ้ำ "
        "รองรับทั้งโมเดลแบบ Dense และ Mixture-of-Experts บนการ์ดจอหลายสถาปัตยกรรม"
    ),
]


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError(
            "Sequential X_q PTQ mode requires PyTorch (`pip install torch transformers safetensors`)."
        )


def _is_embed_name(name: str) -> bool:
    prefix = name[:-7] if name.endswith(".weight") else name
    parts = prefix.split(".")
    return any(
        p in EMBED_PATTERNS or any(pat in p for pat in ("embed_tokens", "lm_head", "word_embeddings"))
        for p in parts
    )


def _is_norm_name(name: str) -> bool:
    low = name.lower()
    base = low.rsplit(".", 1)[0] if low.endswith((".weight", ".bias")) else low
    parts = base.split(".")
    return any(p in NORM_PATTERNS or p.endswith("_norm") or p.endswith("layernorm") for p in parts)


def _is_router_module(full_name: str, shape: Tuple[int, ...]) -> bool:
    """Detect MoE router/gate linear projections (keep verbatim in FP16/BF16)."""
    parts = full_name.lower().split(".")
    leaf = parts[-1]
    if leaf in ROUTER_LEAF_NAMES:
        # Router maps hidden_size -> num_experts (typically N <= 512 and parent is mlp/moe/ffn)
        parent_str = ".".join(parts[:-1])
        if any(tok in parent_str for tok in ("moe", "mlp", "ffn", "block_sparse", "feed_forward")):
            if len(shape) == 2 and shape[0] <= 1024:
                return True
    return False


KV_PROJ_LEAF_NAMES = (
    "k_proj",
    "v_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "k_b_proj",
    "key_proj",
    "value_proj",
)


def _is_kv_proj_name(name: str) -> bool:
    """Detect decoder KV attention projections preserved at int8_per_row under 2.5 bpw Ultra-Compact."""
    prefix = name[:-7] if name.endswith(".weight") else name
    leaf = prefix.lower().rsplit(".", 1)[-1]
    return leaf in KV_PROJ_LEAF_NAMES


def resolve_ultra_compact_defaults(
    profile: str,
    *,
    ultra_compact: str = "auto",
    lm_head_dtype: str = "auto",
    vision_dtype: str = "auto",
    embed_dtype: str = "int8_per_row",
) -> Tuple[bool, str, str]:
    """
    Resolve effective ``(is_ultra_compact, eff_lm_head_dtype, eff_vision_dtype)``.

    S4X Standard 2.5 bpw Default (Ultra-Compact):
      When ``profile == 'rpq_2p5'`` and ``ultra_compact == 'auto'`` (or when ``ultra_compact == 'on'``):
        - Decoder ``k_proj, v_proj`` (and MLA KV projections) -> ``int8_per_row`` (protects KV4 / 1M context)
        - ``lm_head`` (when ``auto``) -> ``rpq_3p0`` (falls back to ``int8_per_row`` if shape not div64)
        - ``vision_tower`` (when ``auto``) -> ``rpq_2p5`` (falls back to ``int8_per_row`` if shape not div64)
        - ``embed_tokens`` -> ``int8_per_row`` (zero wired GPU VRAM under CPU mmap)
        - MoE dense trunk (attn / shared_expert / dense early layers) stays ``int8_per_row`` via ``dense_dtype='auto'``
          while routed experts use ``rpq_2p5``.
    """
    uc = str(ultra_compact).lower()
    if uc not in ("auto", "on", "off"):
        raise ValueError(f"Invalid ultra_compact={ultra_compact!r}; choose from 'auto', 'on', 'off'")
    enabled = (profile == "rpq_2p5") if uc == "auto" else (uc == "on")
    if enabled:
        eff_lm = "rpq_3p0" if lm_head_dtype == "auto" else lm_head_dtype
        eff_vis = "rpq_2p5" if vision_dtype == "auto" else vision_dtype
    else:
        eff_lm = embed_dtype if lm_head_dtype == "auto" else lm_head_dtype
        eff_vis = "keep" if vision_dtype == "auto" else vision_dtype
    return enabled, eff_lm, eff_vis


def _is_vision_linear_name(name: str) -> bool:
    if not name.endswith(".weight"):
        return False
    low = name.lower()
    if not any(tok in low for tok in ("vision_tower", "vision_model", "visual.", "multi_modal_projector", "vision_encoder")):
        return False
    if _is_embed_name(name) or _is_norm_name(name):
        return False
    if any(tok in low for tok in ("patch_embed", "position_embedding", "pos_embed", "class_embedding", "cls_token")):
        return False
    return True


def _compute_damped_hinv_upper(
    h_rot: Any,
    damp_pct: float = 0.05,
    cholesky_precision: str = "fp64",
) -> Tuple[Any, Any, bool]:
    """
    Compute upper-triangular Cholesky inverse factor ``Hinv_u_f32`` with optional FP32 fast path
    (automatic FP64 fallback on singularity) for Blackwell / consumer GPUs with low FP64 throughput.
    Returns ``(Hinv_u_f32, dead_cols, fell_back_to_fp64)``.
    """
    if cholesky_precision == "fp32":
        H32 = 0.5 * (h_rot.to(torch.float32) + h_rot.to(torch.float32).t())
        diag = torch.diagonal(H32)
        dead = diag <= 0.0
        if bool(dead.any()):
            H32 = H32.clone()
            H32[dead, dead] = 1.0
        mean_diag = float(torch.diagonal(H32).mean().clamp(min=1e-6).item())
        damp = max(float(damp_pct), 1e-4)
        for mult in (1.0, 4.0, 16.0):
            H_d = H32.clone()
            H_d.diagonal().add_(damp * mult * mean_diag)
            try:
                L = torch.linalg.cholesky(H_d)
                H_inv = torch.cholesky_inverse(L)
                Hinv_u = torch.linalg.cholesky(H_inv, upper=True).to(torch.float32).contiguous()
                if torch.isfinite(Hinv_u).all():
                    return Hinv_u, dead.contiguous(), False
            except Exception:
                continue
        # Automatic FP64 fallback if FP32 Cholesky failed or hit non-finite values
        Hinv_u, dead = compute_damped_hinv_upper_f64(h_rot, damp_pct=damp_pct)
        return Hinv_u, dead, True
    Hinv_u, dead = compute_damped_hinv_upper_f64(h_rot, damp_pct=damp_pct)
    return Hinv_u, dead, False


def _matches_any_pattern(name: str, patterns: Sequence[str]) -> bool:
    return any(p and (p in name) for p in patterns)


def _is_trellis_shape_eligible(shape: Tuple[int, ...], apply_rht: bool) -> bool:
    if len(shape) not in (2, 3):
        return False
    n, k = int(shape[-2]), int(shape[-1])
    if n % STRIP_ROWS != 0 or k % STRIP_COLS != 0:
        return False
    if apply_rht and (n % 64 != 0 or k % 64 != 0):
        return False
    return True


def _get_attr_by_path(root: Any, dotted_path: str) -> Optional[Any]:
    cur = root
    for part in dotted_path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def find_transformer_layers(
    model: Any,
    layers_path: Optional[str] = None,
) -> Tuple[str, Any]:
    """
    Auto-discover the primary transformer block ``nn.ModuleList`` in any HuggingFace model.
    Returns ``(dotted_prefix, module_list)``.
    """
    _require_torch()
    if layers_path:
        mod = _get_attr_by_path(model, layers_path)
        if mod is None or not isinstance(mod, nn.ModuleList) or len(mod) == 0:
            raise ValueError(f"--layers-path {layers_path!r} did not resolve to a non-empty nn.ModuleList")
        return layers_path, mod

    for cand in CANDIDATE_LAYERS_PATHS:
        mod = _get_attr_by_path(model, cand)
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            return cand, mod

    # Fallback: largest nn.ModuleList whose children contain at least one nn.Linear
    best: Optional[Tuple[int, str, Any]] = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            has_lin = any(isinstance(sub, nn.Linear) for sub in mod[0].modules())
            if has_lin and (best is None or len(mod) > best[0]):
                best = (len(mod), name, mod)
    if best is not None:
        return best[1], best[2]
    raise RuntimeError(
        "Could not locate transformer layer ModuleList automatically. "
        "Pass --layers-path (e.g. --layers-path model.layers)."
    )


def _move_to_device(obj: Any, device: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


def _extract_hidden(layer_out: Any) -> Any:
    if isinstance(layer_out, (tuple, list)):
        return layer_out[0]
    return layer_out


def _filter_layer_kwargs(layer: Any, raw_kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Filter captured kwargs to those accepted by ``layer.forward`` and disable KV caching."""
    try:
        sig = inspect.signature(layer.forward)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    out: Dict[str, Any] = {}
    for k, v in raw_kwargs.items():
        if k in ("past_key_value", "past_key_values", "use_cache", "output_attentions", "output_hidden_states"):
            continue
        if has_var_kw or k in params:
            out[k] = v
    if "use_cache" in params:
        out["use_cache"] = False
    return out


def _rht_in(x: Any, rht: TwoSidedRHT) -> Any:
    K = int(x.shape[-1])
    bs = rht._select_block_size(K)
    U = rht._get_torch_mat("u128" if bs == 128 else "u64", x.device)
    return (x.reshape(-1, bs) @ U).reshape_as(x)


def _dequant_3d_rotated(q_s8_3d: Any, s_row_eff_2d: Any, rht: TwoSidedRHT, device: Any) -> Any:
    """Invert two-sided RHT for a 3D expert tensor: W_deq[e] = V (q_s8[e] * s_row_eff[e]) U^T."""
    E, N, K = int(q_s8_3d.shape[0]), int(q_s8_3d.shape[1]), int(q_s8_3d.shape[2])
    bs_in = rht._select_block_size(K)
    bs_out = rht._select_block_size(N)
    U_t = rht._get_torch_mat("u128" if bs_in == 128 else "u64", device).t().contiguous()
    V_t = rht._get_torch_mat("v128" if bs_out == 128 else "v64", device).t().contiguous()

    out = torch.empty((E, N, K), device="cpu", dtype=torch.float32)
    for e in range(E):
        qr = q_s8_3d[e].to(device=device, dtype=torch.float32) * s_row_eff_2d[e].to(device=device).unsqueeze(-1)
        # V @ Q_rot @ U^T
        tmp = (qr.t().contiguous().reshape(-1, bs_out) @ V_t).reshape(K, N).t().contiguous()
        w_deq = (tmp.reshape(-1, bs_in) @ U_t).reshape(N, K)
        out[e] = w_deq.cpu()
    return out


def _release_mem(device: Any) -> None:
    release_host_and_cuda_mem(device)


def _accum_gram_to_cpu_f64(xr: Any, h_cpu: Any, tile_rows: int = 4096) -> None:
    """
    Compute ``(xr^T @ xr)`` on GPU in FP32 and accumulate into CPU FP64 ``h_cpu`` with
    bounded GPU VRAM (< 1 GiB even for K=53,248) via row-tiling when K is large.
    """
    K = int(xr.shape[1])
    if K * K * 4 <= 768 * 1024 * 1024:
        gram = xr.t() @ xr
        h_cpu.add_(gram.to(device="cpu", dtype=torch.float64))
        del gram
        return
    xr_t = xr.t().contiguous()
    for r0 in range(0, K, tile_rows):
        r1 = min(r0 + tile_rows, K)
        g_blk = xr_t[r0:r1] @ xr
        h_cpu[r0:r1].add_(g_blk.to(device="cpu", dtype=torch.float64))
        del g_blk
    del xr_t


def _dequant_q_s8_inplace_low_vram(
    q_s8_cpu: Any,
    s_row_eff_cpu: Any,
    dst_weight: Any,
    rht: TwoSidedRHT,
    apply_rht: bool,
    compute_device: Any,
    row_chunk: int = 1024,
) -> None:
    """
    Exact row-chunked in-place dequantization ``dst_weight = V (q_s8 * s_row_eff) U^T``
    without allocating full ``[N, K]`` FP32 buffers on GPU or CPU.
    """
    N, K = int(q_s8_cpu.shape[0]), int(q_s8_cpu.shape[1])
    bs_in = rht._select_block_size(K) if apply_rht else STRIP_COLS
    bs_out = rht._select_block_size(N) if apply_rht else STRIP_ROWS
    row_align = bs_out if (bs_out % STRIP_ROWS == 0) else (bs_out * STRIP_ROWS)
    rc_eff = max(row_align, (int(row_chunk) // row_align) * row_align)
    if apply_rht:
        U_t = rht._get_torch_mat("u128" if bs_in == 128 else "u64", compute_device).t().contiguous()
        V_t = rht._get_torch_mat("v128" if bs_out == 128 else "v64", compute_device).t().contiguous()
    with torch.no_grad():
        for r0 in range(0, N, rc_eff):
            r1 = min(r0 + rc_eff, N)
            rc = r1 - r0
            qr = (
                q_s8_cpu[r0:r1].to(device=compute_device, dtype=torch.float32)
                * s_row_eff_cpu[r0:r1].to(device=compute_device, dtype=torch.float32).unsqueeze(-1)
            )
            if apply_rht:
                tmp = (qr.t().contiguous().reshape(-1, bs_out) @ V_t).reshape(K, rc).t().contiguous()
                w_deq = (tmp.reshape(-1, bs_in) @ U_t).reshape(rc, K)
                del tmp
            else:
                w_deq = qr
            dst_weight[r0:r1].copy_(w_deq.to(device=dst_weight.device, dtype=dst_weight.dtype))
            del qr, w_deq


# ==============================================================================
# 1. Calibration Token Builder
# ==============================================================================

def _extract_texts_from_json(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        docs: List[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                docs.append(obj)
            elif isinstance(obj, dict):
                for key in ("text", "content", "prompt", "input"):
                    if key in obj and isinstance(obj[key], str):
                        docs.append(obj[key])
                        break
        return docs
    obj = json.loads(text)
    if isinstance(obj, list):
        out: List[str] = []
        for it in obj:
            if isinstance(it, str):
                out.append(it)
            elif isinstance(it, dict):
                for key in ("text", "content", "prompt", "input"):
                    if key in it and isinstance(it[key], str):
                        out.append(it[key])
                        break
        return out
    if isinstance(obj, dict):
        for key in ("texts", "samples", "data"):
            if key in obj and isinstance(obj[key], list):
                return [str(x) for x in obj[key]]
    raise ValueError(f"Unsupported JSON calibration format in {path}")


def _pack_texts_to_tokens(
    texts: Iterable[str],
    tokenizer: Any,
    n_seqs: int,
    seq_len: int,
) -> Any:
    needed = n_seqs * seq_len
    buf: List[int] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for doc in texts:
        if not doc or not doc.strip():
            continue
        ids = tokenizer.encode(doc, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(int(eos_id))
        if len(buf) >= needed:
            break
    if not buf:
        raise ValueError("Calibration data produced 0 tokens")
    # Repeat deterministically if a small local file had fewer tokens than n_seqs * seq_len
    if len(buf) < needed:
        reps = (needed + len(buf) - 1) // len(buf)
        buf = (buf * reps)[:needed]
    else:
        buf = buf[:needed]
    return torch.tensor(buf, dtype=torch.long).view(n_seqs, seq_len).contiguous()


def build_calibration_tokens(
    model_dir_or_id: str,
    calib_data: Optional[str] = "wikitext",
    n_seqs: int = 128,
    seq_len: int = 2048,
    seed: int = 42,
    vocab_size_fallback: Optional[int] = None,
    trust_remote_code: bool = False,
) -> Tuple[Any, str]:
    """
    Build calibration input_ids ``LongTensor[n_seqs, seq_len]`` and its SHA-256 digest.

    Supported ``calib_data`` values:
      - ``"synthetic"``: deterministic built-in multilingual/code corpus (works offline)
      - ``"wikitext"``: shortcut for ``wikitext:wikitext-2-raw-v1:train``
      - Path to ``.pt`` (pre-tokenized LongTensor), ``.txt``, ``.json``, or ``.jsonl``
      - HF dataset spec ``dataset_name[:config[:split]]`` (streamed via ``datasets``)
    """
    _require_torch()
    spec = (calib_data or "wikitext").strip()

    # 1. Direct pre-tokenized .pt file
    p = Path(spec)
    if p.exists() and p.is_file() and p.suffix.lower() == ".pt":
        raw = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            raw = raw.get("input_ids", raw.get("tokens", next(iter(raw.values()))))
        ids = raw.to(dtype=torch.long).contiguous()
        if ids.dim() == 1:
            needed = n_seqs * seq_len
            if ids.numel() < needed:
                reps = (needed + ids.numel() - 1) // ids.numel()
                ids = ids.repeat(reps)[:needed]
            else:
                ids = ids[:needed]
            ids = ids.view(n_seqs, seq_len)
        else:
            ids = ids[:n_seqs, :seq_len].contiguous()
        digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        return ids, digest

    # Load tokenizer when available
    tokenizer = None
    try:
        from transformers import AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(
            model_dir_or_id, trust_remote_code=trust_remote_code
        )
    except Exception:
        tokenizer = None

    if spec.lower() == "synthetic":
        ids = None
        if tokenizer is not None:
            try:
                ids = _pack_texts_to_tokens(_SYNTHETIC_CORPUS, tokenizer, n_seqs=n_seqs, seq_len=seq_len)
            except ValueError:
                ids = None
        if ids is None:
            vsz = max(32, int(vocab_size_fallback or 1024))
            gen = torch.Generator().manual_seed(int(seed))
            ids = torch.randint(1, vsz, (n_seqs, seq_len), generator=gen, dtype=torch.long)
        digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        return ids, digest

    if tokenizer is None:
        raise RuntimeError(
            f"AutoTokenizer could not be loaded for {model_dir_or_id!r}. "
            "Pass a pre-tokenized .pt file or --calib-data synthetic."
        )

    if p.exists() and p.is_file():
        if p.suffix.lower() in (".json", ".jsonl"):
            texts = _extract_texts_from_json(p)
        else:
            texts = [p.read_text(encoding="utf-8")]
        ids = _pack_texts_to_tokens(texts, tokenizer, n_seqs=n_seqs, seq_len=seq_len)
        digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
        return ids, digest

    # HuggingFace datasets streaming spec: "name[:config[:split]]"
    if spec.lower() == "wikitext":
        ds_name, ds_cfg, ds_split = "Salesforce/wikitext", "wikitext-2-raw-v1", "train"
    else:
        parts = spec.split(":")
        ds_name = parts[0]
        ds_cfg = parts[1] if len(parts) > 1 and parts[1] else None
        ds_split = parts[2] if len(parts) > 2 and parts[2] else "train"

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"Loading HF dataset {spec!r} requires `pip install datasets`. "
            "Alternatively pass a local .txt/.jsonl/.pt file or --calib-data synthetic."
        ) from exc

    ds = load_dataset(ds_name, ds_cfg, split=ds_split, streaming=True)

    def _text_iter() -> Iterable[str]:
        for row in ds:
            if isinstance(row, dict):
                for key in ("text", "content", "prompt", "code"):
                    val = row.get(key)
                    if isinstance(val, str) and val.strip():
                        yield val
                        break

    ids = _pack_texts_to_tokens(_text_iter(), tokenizer, n_seqs=n_seqs, seq_len=seq_len)
    digest = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    return ids, digest


# ==============================================================================
# 2. Layer-0 X_q Catcher & Per-Layer Discovery
# ==============================================================================

class _CatcherStop(Exception):
    pass


def _iter_capture_layer0_xq(
    model: Any,
    layers: Any,
    calib_ids: Any,
    calib_batch_size: int,
    device: Any,
    xq_dtype: Any,
) -> Iterable[Tuple[Any, Dict[str, Any]]]:
    """
    Streaming Layer-0 Catcher yielding one ``(hidden_states_cpu, kwargs_cpu)`` batch at a time
    so peak RAM during capture stays bounded to 1 micro-batch (~26 MiB for 30B models).
    """
    orig_layer0 = layers[0]
    box: Dict[str, Any] = {}

    class _Layer0Catcher(nn.Module):
        def __init__(self, wrapped: Any) -> None:
            super().__init__()
            self._wrapped = wrapped
            for attr in ("attention_type", "layer_idx", "layer_type"):
                if hasattr(wrapped, attr):
                    setattr(self, attr, getattr(wrapped, attr))

        def forward(self, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
            box["h"] = hidden_states.detach().to(device="cpu", dtype=xq_dtype).contiguous()
            kw_cpu: Dict[str, Any] = {}
            for k, v in kwargs.items():
                if k in ("past_key_value", "past_key_values", "use_cache", "output_attentions", "output_hidden_states"):
                    continue
                kw_cpu[k] = _move_to_device(v, "cpu")
            box["kw"] = kw_cpu
            raise _CatcherStop()

    embed_dev = torch.device("cpu")
    layers[0] = _Layer0Catcher(orig_layer0)
    yielded = 0
    try:
        n_seqs = int(calib_ids.shape[0])
        bs = max(1, int(calib_batch_size))
        with torch.no_grad():
            for s0 in range(0, n_seqs, bs):
                box.clear()
                batch = calib_ids[s0 : min(s0 + bs, n_seqs)].to(embed_dev)
                try:
                    model(input_ids=batch, use_cache=False)
                except _CatcherStop:
                    pass
                if "h" not in box:
                    raise RuntimeError("Layer-0 Catcher failed to capture hidden_states for a micro-batch.")
                yielded += 1
                yield box["h"], box["kw"]
    finally:
        layers[0] = orig_layer0
    if yielded == 0:
        raise RuntimeError("Layer-0 Catcher failed to capture any hidden_states during forward pass.")


def _capture_layer0_xq(
    model: Any,
    layers: Any,
    calib_ids: Any,
    calib_batch_size: int,
    device: Any,
    xq_dtype: Any,
) -> Tuple[List[Any], List[Dict[str, Any]]]:
    """
    Run only embeddings + Layer-0 input hook to capture initial X_q activations and
    exact per-batch kwargs (position_embeddings, attention_mask, position_ids, etc.).
    """
    captured_h: List[Any] = []
    captured_kw: List[Dict[str, Any]] = []
    for hb, kwb in _iter_capture_layer0_xq(model, layers, calib_ids, calib_batch_size, device, xq_dtype):
        captured_h.append(hb)
        captured_kw.append(kwb)
    return captured_h, captured_kw


def _discover_quantizable_layer_targets(
    layer: Any,
    layer_prefix: str,
    apply_rht: bool,
    skip_patterns: Sequence[str],
) -> Tuple[List[Tuple[str, str, Any]], List[Tuple[str, str, Any, str]]]:
    """
    Discover quantizable targets inside one transformer layer:
      - 2D nn.Linear modules: ``[(rel_name, full_name, module), ...]``
      - 3D packed MoE expert parameters ``[E, N, K]``: ``[(rel_param_name, full_param_name, parent_mod, param_attr), ...]``
    """
    lin_2d: List[Tuple[str, str, Any]] = []
    exp_3d: List[Tuple[str, str, Any, str]] = []

    for rel_name, mod in layer.named_modules():
        if not rel_name:
            continue
        full_name = f"{layer_prefix}.{rel_name}"
        if _matches_any_pattern(full_name, skip_patterns) or _is_norm_name(full_name) or _is_embed_name(full_name):
            continue

        if isinstance(mod, nn.Linear):
            shape = tuple(int(d) for d in mod.weight.shape)
            if _is_router_module(full_name, shape):
                continue
            if _is_trellis_shape_eligible(shape, apply_rht=apply_rht):
                lin_2d.append((rel_name, full_name, mod))
            continue

        # Check direct 3D parameters on non-Linear modules (packed MoE experts [E, N, K])
        for pname, param in mod.named_parameters(recurse=False):
            if param.dim() == 3:
                full_p = f"{full_name}.{pname}"
                rel_p = f"{rel_name}.{pname}"
                if _matches_any_pattern(full_p, skip_patterns):
                    continue
                shape = tuple(int(d) for d in param.shape)
                if _is_trellis_shape_eligible(shape, apply_rht=apply_rht):
                    exp_3d.append((rel_p, full_p, mod, pname))

    return lin_2d, exp_3d


def _find_moe_block_modules(layer: Any) -> List[Tuple[str, Any]]:
    """Find MoE container submodules (containing experts + router) for shared Hessian capture."""
    moe_mods: List[Tuple[str, Any]] = []
    for rel_name, mod in layer.named_modules():
        if not rel_name:
            continue
        has_experts = hasattr(mod, "experts")
        has_gate = hasattr(mod, "gate") or hasattr(mod, "router")
        if has_experts and has_gate:
            moe_mods.append((rel_name, mod))
    return moe_mods


def _resolve_model_allocation(
    model: Any,
    layers_prefix: str,
    layers: Any,
    *,
    profile: str,
    dense_dtype: str,
    apply_rht: bool,
    skip_patterns: Sequence[str],
    int8_patterns: Sequence[str],
    target_size: Optional[str],
    allocation_plan: Optional[str],
    alloc_strategy: str,
    protect_boundary_layers: bool,
    embed_dtype: str,
    ultra_compact_enabled: bool = False,
) -> Tuple[Dict[str, str], Optional[Dict[str, Any]], bool]:
    """
    Build per-tensor rate map (mapping canonical tensor prefix -> rate in
    ``{rpq_2p5, rpq_3p0, rpq_3p5, rpq_4p0, int8_per_row}``).
    Returns ``(per_tensor_rates, alloc_meta, has_moe_experts)``.
    """
    items: List[TensorAllocationItem] = []
    has_moe = False
    num_layers = len(layers)

    for lid in range(num_layers):
        lpref = f"{layers_prefix}.{lid}"
        lin_2d, exp_3d = _discover_quantizable_layer_targets(
            layers[lid], lpref, apply_rht=apply_rht, skip_patterns=skip_patterns
        )
        for _, full_name, mod in lin_2d:
            shape = tuple(int(d) for d in mod.weight.shape)
            role = classify_tensor_role(full_name)
            if role == "routed_expert":
                has_moe = True
            protect_kv = ultra_compact_enabled and _is_kv_proj_name(full_name)
            locked = INT8_PER_ROW_RATE if (_matches_any_pattern(full_name, int8_patterns) or protect_kv) else None
            items.append(TensorAllocationItem(name=full_name, shape=shape, role=role, layer_idx=lid, locked_profile=locked))
        for _, full_p, mod, pname in exp_3d:
            shape = tuple(int(d) for d in getattr(mod, pname).shape)
            has_moe = True
            locked = INT8_PER_ROW_RATE if _matches_any_pattern(full_p, int8_patterns) else None
            items.append(TensorAllocationItem(name=full_p, shape=shape, role="routed_expert", layer_idx=lid, locked_profile=locked))

    if allocation_plan is not None:
        rates, meta = load_allocation_plan(allocation_plan)
        for it in items:
            if _matches_any_pattern(it.name, int8_patterns):
                rates[it.name] = INT8_PER_ROW_RATE
        return rates, meta, has_moe

    if target_size is not None:
        target_bytes = parse_target_size(target_size)
        # Estimate fixed bytes (embeddings, lm_head, norms, biases, routers)
        quant_names = {it.name for it in items}
        fixed_bytes = 0
        for pname, param in model.named_parameters():
            pref = pname[:-7] if pname.endswith(".weight") else pname
            if pref in quant_names or pname in quant_names:
                continue
            if _is_embed_name(pname) and embed_dtype == "int8_per_row" and param.dim() == 2:
                fixed_bytes += int(param.shape[0]) * int(param.shape[1]) + int(param.shape[0]) * 4
            else:
                fixed_bytes += int(param.numel() * param.element_size())

        quant_budget = max(0, target_bytes - fixed_bytes)
        eff_dense = INT8_PER_ROW_RATE if dense_dtype == "auto" else dense_dtype
        if alloc_strategy == "simple":
            rates, meta = build_simple_allocation(
                items,
                quant_budget,
                dense_profile=("rpq_4p0" if eff_dense == INT8_PER_ROW_RATE else eff_dense),
            )
        else:
            rates, meta = build_aplus_allocation(
                items,
                quant_budget,
                dense_profile=eff_dense,
                protect_boundary_layers=protect_boundary_layers,
            )
        meta["target_total_bytes"] = int(target_bytes)
        meta["fixed_non_quant_bytes"] = int(fixed_bytes)
        return rates, meta, has_moe

    # Fixed profile mode (with S4X Standard A+ critical tensor preservation!)
    rates = {}
    for it in items:
        if it.locked_profile is not None:
            rates[it.name] = it.locked_profile
        elif has_moe and it.role != "routed_expert":
            # S4X Standard A+ (updated): protect MoE dense trunk / attention / shared_expert / MTP
            if dense_dtype in ("auto", INT8_PER_ROW_RATE):
                rates[it.name] = INT8_PER_ROW_RATE
            elif dense_dtype == "profile":
                rates[it.name] = profile
            else:
                rates[it.name] = validate_allocation_rate(dense_dtype)
        elif (
            not has_moe
            and protect_boundary_layers
            and num_layers >= 3
            and it.layer_idx in (0, num_layers - 1)
        ):
            rates[it.name] = INT8_PER_ROW_RATE
        else:
            rates[it.name] = profile

    rate_counts: Dict[str, int] = {}
    for r in rates.values():
        rate_counts[r] = rate_counts.get(r, 0) + 1
    meta = {
        "strategy": (
            "ultra_compact_2p5"
            if ultra_compact_enabled
            else ("aplus_fixed_profile" if (has_moe and dense_dtype in ("auto", INT8_PER_ROW_RATE)) else "fixed_profile")
        ),
        "default_profile": profile,
        "ultra_compact": bool(ultra_compact_enabled),
        "dense_dtype": (INT8_PER_ROW_RATE if (has_moe and dense_dtype == "auto") else dense_dtype),
        "protect_boundary_layers": bool(protect_boundary_layers),
        "rate_counts": rate_counts,
    }
    return rates, meta, has_moe


def _run_pre_export_0bit_spot_check(
    q_data_u8: Any,
    q_s8: Any,
    profile_name: str,
) -> Optional[bool]:
    """Verify exact 0-bit parity against reference/s4x_ref_decoder_v1p1.py when available."""
    ref_dir = Path(__file__).resolve().parent.parent / "reference"
    if not (ref_dir / "s4x_ref_decoder_v1p1.py").is_file():
        return None
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    import s4x_ref_decoder_v1p1 as ref_dec  # type: ignore

    ref_prof = ref_dec.PROFILES_V1P1[profile_name]
    ref_tbl = ref_dec.build_s8_table(ref_prof.n_bins)

    if q_data_u8.dim() == 4:
        strip_b = q_data_u8[0, 0, 0].detach().cpu().numpy().tobytes()
        exp = q_s8[0, :STRIP_ROWS, :STRIP_COLS].detach().cpu().reshape(-1).tolist()
    else:
        strip_b = q_data_u8[0, 0].detach().cpu().numpy().tobytes()
        exp = q_s8[:STRIP_ROWS, :STRIP_COLS].detach().cpu().reshape(-1).tolist()
    dec = ref_dec.decode_strip_v1p1_s8(strip_b, ref_prof, ref_tbl)
    if dec != exp:
        raise AssertionError(
            f"Pre-Export 0-Bit Gate FAILED on profile={profile_name}! "
            "Refusing to export corrupted strips."
        )
    return True


# ==============================================================================
# 3. Main General-Purpose Sequential X_q + Routed-H Quantization Pipeline
# ==============================================================================

def quantize_hf_sequential_xq(
    model_arg: str,
    output_dir: str,
    *,
    model_obj: Optional[Any] = None,
    calib_ids: Optional[Any] = None,
    profile: str = "rpq_3p0",
    dense_dtype: str = "auto",
    act_mode: str = "a8_b128",
    embed_dtype: str = "int8_per_row",
    lm_head_dtype: str = "auto",
    vision_dtype: str = "auto",
    ultra_compact: str = "auto",
    device: str = "auto",
    n_starts: int = 2,
    calibrate_unit: bool = False,
    apply_rht: bool = True,
    ddfse_taps: int = 0,
    dense_damp: float = 0.05,
    expert_damp: float = 0.3,
    fallback_damp: float = 1.0,
    cholesky_precision: str = "fp64",
    chunk_experts: int = 32,
    low_memory: bool = False,
    row_chunk: int = 1024,
    disk_streaming: bool = False,
    nvme_xq: bool = False,
    calib_data: Optional[str] = "wikitext",
    n_seqs: int = 128,
    seq_len: int = 2048,
    calib_batch_size: int = 1,
    xq_dtype: str = "bf16",
    xq_dir: Optional[str] = None,
    resume: bool = True,
    force_resume: bool = False,
    keep_xq: bool = False,
    keep_all_xq: bool = False,
    max_shard_gb: float = 4.5,
    skip_modules: Optional[Sequence[str]] = None,
    int8_modules: Optional[Sequence[str]] = None,
    protect_boundary_layers: bool = False,
    target_size: Optional[str] = None,
    allocation_plan: Optional[str] = None,
    alloc_strategy: str = "aplus",
    layers_path: Optional[str] = None,
    torch_dtype: str = "auto",
    trust_remote_code: bool = False,
    push_to_hub: Optional[str] = None,
    private_hub: bool = False,
    hf_token: Optional[str] = None,
    stop_after_layer: Optional[int] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Quantize any HuggingFace Transformer (Dense or MoE) layer-by-layer using Sequential X_q
    propagation, Routed-H LDLQ, S4X Standard (A+) int8_per_row critical-weight preservation,
    and always-on rolling X_q checkpointing for instant crash recovery / resume.
    """
    _require_torch()
    t_start = time.perf_counter()

    def _log(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    prof = get_profile(profile)
    if device == "auto":
        dev = torch.device(f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
        if dev.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(f"Requested --device {device}, but CUDA PyTorch is not available")
            if dev.index is None:
                dev = torch.device(f"cuda:{torch.cuda.current_device()}")

    xq_dt_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if xq_dtype not in xq_dt_map:
        raise ValueError(f"Unsupported --xq-dtype {xq_dtype!r}; choose from bf16, fp16, fp32")
    xq_torch_dtype = xq_dt_map[xq_dtype]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(xq_dir) if xq_dir else (out_path / DEFAULT_CKPT_SUBDIR)
    staging_dir = ckpt_dir / "staging_shards"
    staging_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr = XQCheckpointManager(ckpt_dir=ckpt_dir, keep_all=keep_all_xq)

    skip_list = [s.strip() for s in (skip_modules or []) if s.strip()]
    int8_list = [s.strip() for s in (int8_modules or []) if s.strip()]

    use_low_vram = bool(low_memory)
    use_nvme_xq = bool(nvme_xq or low_memory)
    use_disk_streaming = bool((disk_streaming or low_memory) and model_obj is None)

    compute_devices: List[Any] = [dev]
    if (
        use_low_vram
        and dev.type == "cuda"
        and device in ("auto", "cuda")
        and torch.cuda.is_available()
        and torch.cuda.device_count() > 1
    ):
        compute_devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]

    if use_low_vram and torch.cuda.is_available() and dev.type == "cuda":
        for cd in compute_devices:
            try:
                torch.cuda.reset_peak_memory_stats(cd)
            except Exception:
                pass

    # 1. Load model on CPU (or meta-device DiskStreamingHFModel in --low-memory / --disk-streaming mode)
    model_dir: Optional[Path] = None
    stream_loader: Optional[DiskStreamingHFModel] = None
    if model_obj is not None:
        model = model_obj
        p_maybe = Path(model_arg)
        if p_maybe.exists() and p_maybe.is_dir():
            model_dir = p_maybe
    elif use_disk_streaming:
        _log(f"[LOAD] Initializing Disk-Streaming meta skeleton for {model_arg} (torch_dtype={torch_dtype}, 0 B weights in RAM)...")
        stream_loader = DiskStreamingHFModel(
            model_arg,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            hf_token=hf_token,
        )
        model = stream_loader.model
        model_dir = stream_loader.model_dir
    else:
        from transformers import AutoModel, AutoModelForCausalLM  # type: ignore

        try:
            from transformers import AutoModelForImageTextToText  # type: ignore
        except ImportError:
            AutoModelForImageTextToText = None  # type: ignore

        p_local = Path(model_arg)
        if p_local.exists() and p_local.is_dir():
            model_dir = p_local
        dt_arg: Any = "auto"
        if torch_dtype == "bf16":
            dt_arg = torch.bfloat16
        elif torch_dtype == "fp16":
            dt_arg = torch.float16
        elif torch_dtype == "fp32":
            dt_arg = torch.float32
        _log(f"[LOAD] Loading {model_arg} onto CPU (torch_dtype={torch_dtype})...")
        load_kw = dict(
            torch_dtype=dt_arg,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
        if hf_token:
            load_kw["token"] = hf_token
        try:
            model = AutoModelForCausalLM.from_pretrained(model_arg, **load_kw)
        except ValueError:
            if AutoModelForImageTextToText is not None:
                try:
                    model = AutoModelForImageTextToText.from_pretrained(model_arg, **load_kw)
                except ValueError:
                    model = AutoModel.from_pretrained(model_arg, **load_kw)
            else:
                model = AutoModel.from_pretrained(model_arg, **load_kw)
        # Try to locate local snapshot dir for copying tokenizer/config files
        if model_dir is None:
            try:
                from huggingface_hub import snapshot_download  # type: ignore

                model_dir = Path(
                    snapshot_download(
                        repo_id=model_arg,
                        allow_patterns=["*.json", "*.jinja", "tokenizer*", "vocab*", "merges*", "LICENSE", "USAGE_POLICY.md"],
                        token=hf_token,
                    )
                )
            except Exception:
                model_dir = None

    model.eval()
    layers_prefix, layers = find_transformer_layers(model, layers_path=layers_path)
    num_layers = len(layers)
    mode_tag = (
        f"low_memory(row_chunk={row_chunk}, disk_stream={use_disk_streaming}, nvme_xq={use_nvme_xq}, gpus={len(compute_devices)})"
        if (use_low_vram or use_disk_streaming or use_nvme_xq)
        else "standard"
    )
    _log(
        f"[MODEL] Discovered {num_layers} transformer layers at `{layers_prefix}` | "
        f"device={dev} | compute_devices={[str(d) for d in compute_devices]} | mode={mode_tag}"
    )

    # 2. Build calibration tokens & fingerprint
    m_cfg = getattr(model, "config", None)
    t_cfg = getattr(m_cfg, "text_config", m_cfg) if m_cfg is not None else None
    vocab_fb = getattr(t_cfg, "vocab_size", 1024) if t_cfg is not None else 1024
    if calib_ids is not None:
        c_ids = calib_ids.to(dtype=torch.long, device="cpu").contiguous()
        calib_sha = hashlib.sha256(c_ids.numpy().tobytes()).hexdigest()
    else:
        c_ids, calib_sha = build_calibration_tokens(
            str(model_dir or model_arg),
            calib_data=calib_data,
            n_seqs=n_seqs,
            seq_len=seq_len,
            vocab_size_fallback=vocab_fb,
            trust_remote_code=trust_remote_code,
        )
    _log(f"[CALIB] Token matrix shape={tuple(c_ids.shape)} ({c_ids.numel():,} tokens, sha256={calib_sha[:12]}...)")

    # 3. Resolve per-tensor allocation (S4X Standard A+ & 2.5 bpw Ultra-Compact Default)
    ultra_compact_enabled, eff_lm_head_dtype, eff_vision_dtype = resolve_ultra_compact_defaults(
        prof.name,
        ultra_compact=ultra_compact,
        lm_head_dtype=lm_head_dtype,
        vision_dtype=vision_dtype,
        embed_dtype=embed_dtype,
    )
    per_tensor_rates, alloc_meta, has_moe = _resolve_model_allocation(
        model,
        layers_prefix,
        layers,
        profile=prof.name,
        dense_dtype=dense_dtype,
        apply_rht=apply_rht,
        skip_patterns=skip_list,
        int8_patterns=int8_list,
        target_size=target_size,
        allocation_plan=allocation_plan,
        alloc_strategy=alloc_strategy,
        protect_boundary_layers=protect_boundary_layers,
        embed_dtype=embed_dtype,
        ultra_compact_enabled=ultra_compact_enabled,
    )
    eff_dense_dtype = (
        INT8_PER_ROW_RATE
        if (has_moe and dense_dtype == "auto")
        else (prof.name if dense_dtype in ("auto", "profile") else dense_dtype)
    )
    _log(
        f"[ALLOC] moe={has_moe} | ultra_compact={ultra_compact_enabled} | dense_dtype={eff_dense_dtype} | "
        f"lm_head={eff_lm_head_dtype} | vision={eff_vision_dtype} | "
        f"rates={alloc_meta.get('rate_counts') if alloc_meta else {}}"
    )

    cfg_fingerprint = compute_config_fingerprint(
        {
            "model": str(model_arg),
            "layers_prefix": layers_prefix,
            "num_layers": num_layers,
            "calib_sha256": calib_sha,
            "profile": prof.name,
            "dense_dtype": eff_dense_dtype,
            "embed_dtype": embed_dtype,
            "lm_head_dtype": eff_lm_head_dtype,
            "vision_dtype": eff_vision_dtype,
            "apply_rht": bool(apply_rht),
            "n_starts": int(n_starts),
            "calibrate_unit": bool(calibrate_unit),
            "ddfse_taps": int(ddfse_taps),
            "dense_damp": float(dense_damp),
            "expert_damp": float(expert_damp),
            "per_tensor_rates": sorted(per_tensor_rates.items()),
        }
    )

    # 4. Check for existing rolling X_q checkpoint to resume from (before materializing front embeddings!)
    embed_export_tensors: Dict[str, Any] = {}
    embed_meta: Dict[str, Dict[str, Any]] = {}
    quantized_embed_param_names: set = set()
    embed_staging_file = staging_dir / "non_layer_embed.safetensors"

    loaded = None
    if resume and ckpt_mgr.exists():
        loaded = ckpt_mgr.load_for_resume(
            expected_fingerprint=cfg_fingerprint,
            force=force_resume,
            shards_dir=staging_dir,
            verify_sha256=True,
        )

    nvme_store: Optional[NVMeXQStore] = None
    xq_batches: List[Any] = []
    kw_batches: List[Dict[str, Any]] = []

    if loaded is not None:
        start_lid = int(loaded["next_layer_idx"])
        completed_layers: Dict[str, Any] = dict(loaded["completed_layers"])
        layers_meta: "OrderedDict[str, Dict[str, Any]]" = OrderedDict(loaded["layers_meta"])
        layer_reports: List[Dict[str, Any]] = list(loaded["layer_reports"])
        if loaded.get("embed_meta"):
            embed_meta.update(loaded["embed_meta"])
        extra_loaded = loaded.get("extra_meta") or {}
        if extra_loaded.get("quantized_embed_param_names"):
            quantized_embed_param_names.update(extra_loaded["quantized_embed_param_names"])

        if loaded.get("xq_format") == "nvme_bin":
            nvme_store = NVMeXQStore.load_existing(
                store_dir=ckpt_dir,
                bin_file=loaded["xq_path"],
                kw_meta_file=loaded["kw_meta_path"],
            )
            use_nvme_xq = True
            kw_batches = nvme_store.kw_batches
        else:
            xq_batches = list(loaded["xq_state"]["xq_batches"])
            kw_batches = list(loaded["xq_state"]["kw_batches"])
            if use_nvme_xq:
                nvme_store = NVMeXQStore(store_dir=ckpt_dir, dtype=xq_torch_dtype)
                nvme_store.write_initial_from_iterator(
                    zip(xq_batches, kw_batches),
                    dst_path=ckpt_dir / f"xq_L{start_lid:04d}.bin",
                )
                nvme_store.save_kw_meta()
                xq_batches = []
                kw_batches = nvme_store.kw_batches
                _release_mem(dev)

        # If not disk-streaming, ensure embed_export_tensors is populated for finalize
        if stream_loader is None and not embed_staging_file.exists() and embed_dtype == "int8_per_row":
            for pname, param in model.named_parameters():
                if not pname.startswith(f"{layers_prefix}.") and _is_embed_name(pname) and param.dim() == 2:
                    if _matches_any_pattern(pname, skip_list):
                        continue
                    if "lm_head" not in pname and "embed_out" not in pname:
                        pref = pname[:-7] if pname.endswith(".weight") else pname
                        q_i8, sc_f32, _ = quantize_per_row_symmetric_int8(param.data)
                        embed_export_tensors[f"{pref}.weight_i8"] = q_i8
                        embed_export_tensors[f"{pref}.scale_f32"] = sc_f32
                        embed_meta[pref] = {"dtype": "int8_per_row", "shape": [int(param.shape[0]), int(param.shape[1])]}
                        quantized_embed_param_names.add(pname)

        _log(
            f"[RESUME] Verified rolling X_q checkpoint at L{start_lid:04d}/{num_layers:04d} "
            f"({len(completed_layers)} completed layers SHA-256 verified, nvme_xq={nvme_store is not None}) — jumping straight to L{start_lid}!"
        )
    else:
        if not resume and ckpt_mgr.exists():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            staging_dir.mkdir(parents=True, exist_ok=True)
        start_lid = 0
        completed_layers = {}
        layers_meta = OrderedDict()
        layer_reports = []

        # Materialize only front non-layer modules (embeddings, etc.) when disk-streaming
        front_materialized: List[str] = []
        if stream_loader is not None:
            lpref_dot = f"{layers_prefix}."
            def _is_front_param(pn: str, _p: Any) -> bool:
                if pn.startswith(lpref_dot):
                    return False
                low = pn.lower()
                if any(tok in low for tok in ("vision_tower", "vision_model", "visual.", "vision_encoder", "lm_head", "embed_out")):
                    return False
                return True
            front_materialized = stream_loader.materialize_matching_params(
                _is_front_param, device="cpu", dtype=stream_loader.default_dtype
            )

        # Quantize input embeddings first (if embed_dtype == int8_per_row) so X_q reflects them
        if embed_dtype == "int8_per_row":
            for pname, param in model.named_parameters():
                if not pname.startswith(f"{layers_prefix}.") and _is_embed_name(pname) and param.dim() == 2:
                    if param.device.type == "meta" or _matches_any_pattern(pname, skip_list):
                        continue
                    if "lm_head" not in pname and "embed_out" not in pname:
                        pref = pname[:-7] if pname.endswith(".weight") else pname
                        q_i8, sc_f32, deq = quantize_per_row_symmetric_int8(param.data)
                        embed_export_tensors[f"{pref}.weight_i8"] = q_i8
                        embed_export_tensors[f"{pref}.scale_f32"] = sc_f32
                        embed_meta[pref] = {"dtype": "int8_per_row", "shape": [int(param.shape[0]), int(param.shape[1])]}
                        quantized_embed_param_names.add(pname)
                        with torch.no_grad():
                            param.data.copy_(deq.to(device=param.device, dtype=param.dtype))
                        del deq

        if stream_loader is not None and embed_export_tensors:
            write_aligned_safetensors(
                embed_export_tensors,
                embed_staging_file,
                metadata={"format": "s4x-rpq-v1.1", "part": "embed_inputs"},
                align_bytes=256,
            )
            embed_export_tensors.clear()
            _release_mem(dev)

        t_cap0 = time.perf_counter()
        if use_nvme_xq:
            nvme_store = NVMeXQStore(store_dir=ckpt_dir, dtype=xq_torch_dtype)
            bin_p = nvme_store.write_initial_from_iterator(
                _iter_capture_layer0_xq(
                    model, layers, c_ids,
                    calib_batch_size=calib_batch_size, device=dev, xq_dtype=xq_torch_dtype,
                ),
                dst_path=ckpt_dir / "xq_L0000.bin",
            )
            kw_p = nvme_store.save_kw_meta()
            kw_batches = nvme_store.kw_batches
            t_cap = time.perf_counter() - t_cap0
            bin_sha = sha256_file(bin_p)
            ckpt_info = ckpt_mgr.save_external_xq_state(
                model_id=str(model_arg),
                num_layers=num_layers,
                next_layer_idx=0,
                config_fingerprint=cfg_fingerprint,
                xq_file=bin_p.name,
                xq_bytes=int(nvme_store.total_bytes),
                xq_sha256=bin_sha,
                kw_meta_file=kw_p.name,
                completed_layers=completed_layers,
                layers_meta=layers_meta,
                embed_meta=embed_meta,
                extra_meta={"quantized_embed_param_names": sorted(quantized_embed_param_names)},
                layer_reports=layer_reports,
            )
            n_cap_b = len(nvme_store)
        else:
            xq_batches, kw_batches = _capture_layer0_xq(
                model,
                layers,
                c_ids,
                calib_batch_size=calib_batch_size,
                device=dev,
                xq_dtype=xq_torch_dtype,
            )
            t_cap = time.perf_counter() - t_cap0
            ckpt_info = ckpt_mgr.save_layer_state(
                model_id=str(model_arg),
                num_layers=num_layers,
                next_layer_idx=0,
                config_fingerprint=cfg_fingerprint,
                xq_state={"xq_batches": xq_batches, "kw_batches": kw_batches},
                completed_layers=completed_layers,
                layers_meta=layers_meta,
                embed_meta=embed_meta,
                extra_meta={"quantized_embed_param_names": sorted(quantized_embed_param_names)},
                layer_reports=layer_reports,
            )
            n_cap_b = len(xq_batches)

        # Immediately free front embedding weights back to meta when disk-streaming
        if stream_loader is not None and front_materialized:
            stream_loader.offload_param_names_to_meta(front_materialized)

        rss_g, avail_g, _ = get_process_mem_gib()
        _log(
            f"[XQ L0000] Captured initial X_q ({n_cap_b} batches, {t_cap:.2f}s) -> "
            f"saved {ckpt_info['xq_file']} ({ckpt_info['xq_bytes']/(1024**2):.1f} MiB) | "
            f"rss={rss_g:.1f}G avail={avail_g:.1f}G"
        )

    # 6. Layer-by-Layer Sequential X_q + Routed-H Quantization Loop
    rht = TwoSidedRHT(device=dev)
    gate_verified_profiles: set = set()
    interrupted_early = False
    n_xq_batches = len(nvme_store) if nvme_store is not None else len(xq_batches)
    bg_ckpt_pool = ThreadPoolExecutor(max_workers=1)
    pending_ckpt_fut: Optional[Any] = None

    def _flush_pending_ckpt() -> None:
        nonlocal pending_ckpt_fut
        if pending_ckpt_fut is not None:
            pending_ckpt_fut.result()
            pending_ckpt_fut = None

    try:
      for lid in range(start_lid, num_layers):
        t_l0 = time.perf_counter()
        lpref = f"{layers_prefix}.{lid}"
        layer = layers[lid]

        if stream_loader is not None:
            stream_loader.materialize_submodule(layer, lpref, device="cpu", dtype=stream_loader.default_dtype)
        layer.to(dev)
        layer_param_dtype = next(layer.parameters()).dtype

        lin_2d, exp_3d = _discover_quantizable_layer_targets(
            layer, lpref, apply_rht=apply_rht, skip_patterns=skip_list
        )
        moe_blocks = _find_moe_block_modules(layer)

        # ---- Pass 1: Streaming FP64 Rotated Hessian Accumulation on current X_q ----
        h_acc: Dict[str, Any] = {}
        n_tok: Dict[str, int] = {}
        # Low-memory shared Hessian grouping (e.g. q/k/v share 1 H; gate/up share 1 H on CPU FP64)
        # Keep input tensor references alive during batch 0 so allocator cannot reuse data_ptr()
        # across distinct norms (e.g. ln1 -> ln2), guaranteeing exact identity-based sharing!
        mod_to_group: Dict[str, str] = {}
        batch_ptr_to_leader: Dict[Tuple[int, int, int], str] = {}
        batch0_in_refs: List[Any] = []
        cur_batch_idx_box = [0]

        # Shared MoE input Hessian (raw unrotated FP64 [K, K]) for low-token expert blending
        h_moe_shared: Dict[int, Any] = {}
        n_moe_shared: Dict[int, int] = {}
        # 3D packed expert per-expert raw Hessians (when 3D packed experts exist)
        h_3d_exp: Dict[str, List[Optional[Any]]] = {}
        n_3d_exp: Dict[str, List[int]] = {}
        h_3d_shared: Dict[str, Any] = {}
        n_3d_shared: Dict[str, int] = {}

        handles = []

        # Hook 2D linear modules that will be trellis-quantized (skip H for int8_per_row modules!)
        h_on_gpu: Dict[str, bool] = {}
        lowmem_gram_dtype = torch.float32 if (cholesky_precision == "fp32" and dev.type == "cuda") else torch.float64
        lowmem_gram_elem_b = 4 if lowmem_gram_dtype == torch.float32 else 8

        def _alloc_lowmem_h(fname: str, k_dim: int) -> None:
            """Allocate H on GPU when VRAM permits (zero per-batch PCIe D2H!), else CPU FP64."""
            use_gpu_h = False
            if dev.type == "cuda" and torch.cuda.is_available():
                try:
                    free_b, _ = torch.cuda.mem_get_info(dev)
                    need_b = int(k_dim * k_dim * lowmem_gram_elem_b) + int(1.6 * (1024 ** 3))
                    use_gpu_h = free_b >= need_b
                except Exception:
                    use_gpu_h = False
            if use_gpu_h:
                h_acc[fname] = torch.zeros((k_dim, k_dim), device=dev, dtype=lowmem_gram_dtype)
                h_on_gpu[fname] = True
            else:
                h_acc[fname] = torch.zeros((k_dim, k_dim), device="cpu", dtype=torch.float64)
                h_on_gpu[fname] = False
            n_tok[fname] = 0

        for rel_name, full_name, mod in lin_2d:
            target_rate = per_tensor_rates.get(full_name, prof.name)
            if target_rate == INT8_PER_ROW_RATE:
                continue
            K = int(mod.weight.shape[1])
            if not use_low_vram:
                h_acc[full_name] = torch.zeros((K, K), device=dev, dtype=torch.float64)
                n_tok[full_name] = 0
                mod_to_group[full_name] = full_name

                def _make_lin_hook(fname: str, k_dim: int) -> Callable:
                    def _hook(_mod: Any, inp: Tuple[Any, ...]) -> None:
                        if not inp or inp[0] is None:
                            return
                        x = inp[0].detach().to(device=dev, dtype=torch.float32).reshape(-1, k_dim)
                        if x.shape[0] == 0:
                            return
                        xr = _rht_in(x, rht) if apply_rht else x
                        h_acc[fname].add_((xr.t() @ xr).to(torch.float64))
                        n_tok[fname] += int(x.shape[0])
                    return _hook

                handles.append(mod.register_forward_pre_hook(_make_lin_hook(full_name, K)))
            else:
                def _make_lowmem_lin_hook(fname: str, k_dim: int) -> Callable:
                    def _hook(_mod: Any, inp: Tuple[Any, ...]) -> None:
                        if not inp or inp[0] is None:
                            return
                        raw_in = inp[0]
                        if cur_batch_idx_box[0] == 0:
                            ptr_key = (id(raw_in), int(raw_in.data_ptr()), k_dim)
                            if ptr_key in batch_ptr_to_leader:
                                mod_to_group[fname] = batch_ptr_to_leader[ptr_key]
                                return
                            batch0_in_refs.append(raw_in)
                            batch_ptr_to_leader[ptr_key] = fname
                            mod_to_group[fname] = fname
                            _alloc_lowmem_h(fname, k_dim)
                        else:
                            leader = mod_to_group.get(fname)
                            if leader is None:
                                # Routed expert or module not triggered in batch 0: allocate lazily
                                mod_to_group[fname] = fname
                                _alloc_lowmem_h(fname, k_dim)
                            elif leader != fname:
                                return

                        x = raw_in.detach().to(device=dev, dtype=torch.float32).reshape(-1, k_dim)
                        if x.shape[0] == 0:
                            return
                        xr = _rht_in(x, rht) if apply_rht else x
                        if h_on_gpu.get(fname, False):
                            if lowmem_gram_dtype == torch.float32:
                                h_acc[fname].addmm_(xr.t(), xr)
                            else:
                                h_acc[fname].add_((xr.t() @ xr).to(torch.float64))
                        else:
                            _accum_gram_to_cpu_f64(xr, h_acc[fname])
                        n_tok[fname] += int(x.shape[0])
                        del xr, x
                    return _hook

                handles.append(mod.register_forward_pre_hook(_make_lowmem_lin_hook(full_name, K)))

        # Hook MoE block input for shared fallback Hessian & 3D per-expert routed Hessians
        moe_h_dev = torch.device("cpu") if use_low_vram else dev
        for _moe_rel, moe_mod in moe_blocks:
            gate_mod = getattr(moe_mod, "gate", None) or getattr(moe_mod, "router", None)
            top_k_val = int(
                getattr(moe_mod, "top_k", getattr(moe_mod, "num_experts_per_tok", 2))
            )

            def _make_moe_hook(gmod: Any, tk: int) -> Callable:
                def _hook(_mod: Any, inp: Tuple[Any, ...]) -> None:
                    if not inp or inp[0] is None:
                        return
                    x = inp[0].detach().to(device=dev, dtype=torch.float32)
                    K = int(x.shape[-1])
                    xf = x.reshape(-1, K)
                    if xf.shape[0] == 0:
                        return
                    if K not in h_moe_shared:
                        h_moe_shared[K] = torch.zeros((K, K), device=moe_h_dev, dtype=torch.float64)
                        n_moe_shared[K] = 0
                    if use_low_vram:
                        _accum_gram_to_cpu_f64(xf, h_moe_shared[K])
                    else:
                        h_moe_shared[K].add_((xf.t() @ xf).to(torch.float64))
                    n_moe_shared[K] += int(xf.shape[0])

                    # If 3D packed experts with input dim K share this MoE router, accumulate per-expert H_e
                    if exp_3d and isinstance(gmod, nn.Linear) and int(gmod.weight.shape[1]) == K:
                        E_gate = int(gmod.weight.shape[0])
                        gw = gmod.weight.detach().to(device=dev, dtype=torch.float32)
                        gb = gmod.bias.detach().to(device=dev, dtype=torch.float32) if gmod.bias is not None else None
                        logits = F.linear(xf, gw, gb)
                        k_eff = max(1, min(tk, E_gate))
                        _, topk_idx = torch.topk(logits, k=k_eff, dim=-1)
                        for _rp, fp, pmod, pn in exp_3d:
                            p_shape = getattr(pmod, pn).shape
                            if int(p_shape[0]) == E_gate and int(p_shape[2]) == K:
                                for e_id in range(E_gate):
                                    mask = (topk_idx == e_id).any(dim=-1)
                                    cnt = int(mask.sum().item())
                                    if cnt == 0:
                                        continue
                                    xe = xf[mask]
                                    if h_3d_exp[fp][e_id] is None:
                                        h_3d_exp[fp][e_id] = torch.zeros((K, K), device=moe_h_dev, dtype=torch.float64)
                                    if use_low_vram:
                                        _accum_gram_to_cpu_f64(xe, h_3d_exp[fp][e_id])
                                    else:
                                        h_3d_exp[fp][e_id].add_((xe.t() @ xe).to(torch.float64))
                                    n_3d_exp[fp][e_id] += cnt
                return _hook

            handles.append(moe_mod.register_forward_pre_hook(_make_moe_hook(gate_mod, top_k_val)))

        # Hook 3D packed expert parent modules if present (captures raw input for shared/routed H)
        if exp_3d:
            for rel_p, full_p, parent_mod, pname in exp_3d:
                param = getattr(parent_mod, pname)
                E, _N, K = int(param.shape[0]), int(param.shape[1]), int(param.shape[2])
                h_3d_exp[full_p] = [None] * E
                n_3d_exp[full_p] = [0] * E
                h_3d_shared[full_p] = torch.zeros((K, K), device=moe_h_dev, dtype=torch.float64)
                n_3d_shared[full_p] = 0

                def _make_3d_hook(fp: str, k_dim: int) -> Callable:
                    def _hook(_mod: Any, inp: Tuple[Any, ...]) -> None:
                        if not inp or inp[0] is None:
                            return
                        x = inp[0].detach().to(device=dev, dtype=torch.float32)
                        if x.shape[-1] != k_dim:
                            return
                        xf = x.reshape(-1, k_dim)
                        if xf.shape[0] == 0:
                            return
                        if use_low_vram:
                            _accum_gram_to_cpu_f64(xf, h_3d_shared[fp])
                        else:
                            h_3d_shared[fp].add_((xf.t() @ xf).to(torch.float64))
                        n_3d_shared[fp] += int(xf.shape[0])
                    return _hook

                handles.append(parent_mod.register_forward_pre_hook(_make_3d_hook(full_p, K)))

        t_p1_start = time.perf_counter()
        # Execute Pass 1 forward over all calibration micro-batches
        # Run batch 0 on primary dev to discover shared Hessian leaders first
        with torch.no_grad():
            if n_xq_batches > 0:
                cur_batch_idx_box[0] = 0
                batch_ptr_to_leader.clear()
                h_in_cpu = nvme_store.get_batch(0) if nvme_store is not None else xq_batches[0]
                hb = h_in_cpu.to(device=dev, dtype=layer_param_dtype)
                kwb = _move_to_device(_filter_layer_kwargs(layer, kw_batches[0]), dev)
                _ = layer(hb, **kwb)
                batch0_in_refs.clear()
                del hb, kwb, h_in_cpu

        # Check if Multi-GPU Data-Parallel Pass 1 (GPU-resident FP32 Gram + GPU-to-GPU reduce) can run!
        dp_p1_devs: List[Any] = []
        can_dp_pass1 = (
            use_low_vram
            and cholesky_precision == "fp32"
            and dev.type == "cuda"
            and len(compute_devices) > 1
            and n_xq_batches > 1
            and len(h_acc) > 0
            and all(h_on_gpu.get(fn, False) for fn in h_acc.keys())
            and not moe_blocks
            and not exp_3d
        )
        if can_dp_pass1:
            # Select ALL secondary GPUs with sufficient free VRAM (resilient if 1 GPU is busy!)
            layer_b = sum(p.numel() * p.element_size() for p in layer.parameters())
            gram_b = sum(int(t.numel() * t.element_size()) for t in h_acc.values())
            need_sec = layer_b + gram_b + int(1.4 * (1024 ** 3))
            dp_p1_devs = [dev]
            for cd in compute_devices[1:]:
                try:
                    if torch.cuda.mem_get_info(cd)[0] >= need_sec:
                        dp_p1_devs.append(cd)
                except Exception:
                    pass
            can_dp_pass1 = len(dp_p1_devs) > 1

        if can_dp_pass1:
            # Remove batch-0 hooks from primary layer before deepcopying clean replicas!
            for h in handles:
                h.remove()
            handles.clear()

            n_dp = len(dp_p1_devs)
            leader_info: List[Tuple[str, str, int]] = []
            for rel_name, full_name, mod in lin_2d:
                if full_name in h_acc:
                    leader_info.append((rel_name, full_name, int(mod.weight.shape[1])))

            replicas: List[Any] = [layer] + [None] * (n_dp - 1)
            layer_cpu_snap = copy.deepcopy(layer).to("cpu")

            def _make_rep(wi: int) -> None:
                cd = dp_p1_devs[wi]
                torch.cuda.set_device(cd)
                replicas[wi] = copy.deepcopy(layer_cpu_snap).to(cd)

            with ThreadPoolExecutor(max_workers=n_dp - 1) as rpool:
                for fut in [rpool.submit(_make_rep, wi) for wi in range(1, n_dp)]:
                    fut.result()
            del layer_cpu_snap

            dp_h_partials: List[Dict[str, Any]] = [h_acc]
            dp_ntok_partials: List[Dict[str, int]] = [n_tok]
            dp_rhts: List[TwoSidedRHT] = [rht] + [TwoSidedRHT(device=cd) for cd in dp_p1_devs[1:]]
            dp_handles: List[Any] = []
            for wi in range(1, n_dp):
                cd = dp_p1_devs[wi]
                dp_h_partials.append({fn: torch.zeros((kd, kd), device=cd, dtype=torch.float32) for _, fn, kd in leader_info})
                dp_ntok_partials.append({fn: 0 for _, fn, _ in leader_info})

            for wi in range(n_dp):
                cd = dp_p1_devs[wi]
                rep_w = replicas[wi]
                rht_w = dp_rhts[wi]
                for rel_name, full_name, k_dim in leader_info:
                    mod_w = rep_w.get_submodule(rel_name)
                    def _mk_dp_hook(widx: int, fn: str, kd: int, r_obj: TwoSidedRHT, wdev: Any) -> Callable:
                        def _h(_m: Any, inp: Tuple[Any, ...]) -> None:
                            if not inp or inp[0] is None:
                                return
                            x = inp[0].detach().to(device=wdev, dtype=torch.float32).reshape(-1, kd)
                            if x.shape[0] == 0:
                                return
                            xr = _rht_in(x, r_obj) if apply_rht else x
                            dp_h_partials[widx][fn].addmm_(xr.t(), xr)
                            dp_ntok_partials[widx][fn] += int(x.shape[0])
                        return _h
                    dp_handles.append(mod_w.register_forward_pre_hook(_mk_dp_hook(wi, full_name, k_dim, rht_w, cd)))

            fd_p1 = nvme_store.open_read_fd() if nvme_store is not None else -1
            prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
            # In fp32 Cholesky mode, Ampere/Hopper/Blackwell TF32 Tensor Cores double Gram throughput
            # (~10-bit mantissa << damp=0.05) with identical SQNR.
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                def _dp_p1_worker(wi: int) -> None:
                    cd = dp_p1_devs[wi]
                    torch.cuda.set_device(cd)
                    rep_w = replicas[wi]
                    pin_buf = None
                    with torch.no_grad():
                        for b_idx in range(1 + wi, n_xq_batches, n_dp):
                            if nvme_store is not None:
                                h_in_cpu = nvme_store.pread_batch(fd_p1, b_idx, pin_memory=True, out_buf=pin_buf)
                                pin_buf = h_in_cpu
                            else:
                                h_in_cpu = xq_batches[b_idx]
                            hb = h_in_cpu.to(device=cd, dtype=layer_param_dtype, non_blocking=True)
                            kwb = _move_to_device(_filter_layer_kwargs(rep_w, kw_batches[b_idx]), cd)
                            _ = rep_w(hb, **kwb)
                            del hb, kwb
                    del pin_buf
                    torch.cuda.synchronize(cd)

                with ThreadPoolExecutor(max_workers=n_dp) as pool:
                    futs = [pool.submit(_dp_p1_worker, wi) for wi in range(n_dp)]
                    for fut in futs:
                        fut.result()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                if fd_p1 >= 0:
                    os.close(fd_p1)
                for h in dp_handles:
                    h.remove()
                for wi in range(1, n_dp):
                    replicas[wi] = None
                del replicas
                layer.to("cpu")
                for cd in dp_p1_devs:
                    torch.cuda.set_device(cd)
                    torch.cuda.empty_cache()
                torch.cuda.set_device(dev)

            # Parallel GPU-to-GPU reduction: assign each leader to its own owner GPU (zero CPU round-trip!)
            # Sort leaders descending by K so largest K (down_proj) gets cuda:0 (cleanest free VRAM)
            leaders_desc = sorted(leader_info, key=lambda x: -x[2])
            h_owner_dev: Dict[str, Any] = {}

            def _reduce_leader(g_idx: int, fn: str) -> Tuple[str, Any, Any, int]:
                owner_d = dp_p1_devs[g_idx % n_dp]
                torch.cuda.set_device(owner_d)
                owner_wi = g_idx % n_dp
                acc_g = dp_h_partials[owner_wi][fn]
                tot_nt = dp_ntok_partials[owner_wi][fn]
                for wi in range(n_dp):
                    if wi == owner_wi:
                        continue
                    part = dp_h_partials[wi][fn]
                    acc_g.add_(part.to(device=owner_d))
                    tot_nt += dp_ntok_partials[wi][fn]
                    dp_h_partials[wi][fn] = None
                    del part
                torch.cuda.synchronize(owner_d)
                return fn, acc_g, owner_d, tot_nt

            h_acc = {}
            n_tok = {}
            with ThreadPoolExecutor(max_workers=min(n_dp, len(leaders_desc))) as pool:
                futs = [pool.submit(_reduce_leader, gi, fn) for gi, (_, fn, _) in enumerate(leaders_desc)]
                for fut in futs:
                    fn, acc_g, owner_d, tot_nt = fut.result()
                    h_acc[fn] = acc_g
                    h_owner_dev[fn] = owner_d
                    n_tok[fn] = tot_nt
            del dp_h_partials, dp_ntok_partials
            for cd in dp_p1_devs:
                torch.cuda.set_device(cd)
                torch.cuda.empty_cache()
            torch.cuda.set_device(dev)
        else:
            h_owner_dev = {fn: dev for fn in h_acc.keys() if h_on_gpu.get(fn, False)}
            with torch.no_grad():
                for b_idx in range(1, n_xq_batches):
                    cur_batch_idx_box[0] = b_idx
                    h_in_cpu = nvme_store.get_batch(b_idx) if nvme_store is not None else xq_batches[b_idx]
                    hb = h_in_cpu.to(device=dev, dtype=layer_param_dtype)
                    kwb = _move_to_device(_filter_layer_kwargs(layer, kw_batches[b_idx]), dev)
                    _ = layer(hb, **kwb)
                    del hb, kwb, h_in_cpu

            for h in handles:
                h.remove()

            # In low-memory mode, park layer on CPU during quantization so GPU VRAM stays free
            if use_low_vram:
                layer.to("cpu")
                _release_mem(dev)

        t_pass1 = time.perf_counter() - t_p1_start
        t_chol_acc = 0.0
        t_quant_acc = 0.0

        # ---- Quantize all eligible targets & dequantize in-place ----
        layer_export: Dict[str, Any] = {}
        handled_param_names: set = set()
        layer_sqnrs: List[float] = []
        layer_rel_hs: List[float] = []
        n_lin_q = 0
        n_int8_q = 0

        # Pre-rotate shared MoE Hessians for 2D sparse expert shrinkage blending
        h_moe_shared_rot: Dict[int, Any] = {}
        for K_dim, H_raw in h_moe_shared.items():
            if n_moe_shared.get(K_dim, 0) > 0:
                H_n = H_raw / float(n_moe_shared[K_dim])
                if apply_rht:
                    h_moe_shared_rot[K_dim] = rotate_hessian_f64(H_n, rht, device=moe_h_dev)
                else:
                    h_moe_shared_rot[K_dim] = 0.5 * (H_n + H_n.t())

        if use_low_vram:
            # Group trellis targets by shared Hessian leader and process smallest K first
            # so small Hessians are freed BEFORE running the large down_proj CPU FP64 Cholesky!
            grouped_trellis: Dict[str, List[Tuple[str, str, Any]]] = {}
            int8_targets: List[Tuple[str, str, Any]] = []
            for rel_name, full_name, mod in lin_2d:
                target_rate = per_tensor_rates.get(full_name, prof.name)
                handled_param_names.add(f"{rel_name}.weight")
                if target_rate == INT8_PER_ROW_RATE:
                    int8_targets.append((rel_name, full_name, mod))
                else:
                    grp = mod_to_group.get(full_name, full_name)
                    grouped_trellis.setdefault(grp, []).append((rel_name, full_name, mod))

            # 1) INT8 per-row modules first (zero Hessian / zero VRAM)
            for rel_name, full_name, mod in int8_targets:
                shape = tuple(int(d) for d in mod.weight.shape)
                q_i8, sc_f32, deq = quantize_per_row_symmetric_int8(mod.weight.data)
                layer_export[f"{full_name}.weight_i8"] = q_i8
                layer_export[f"{full_name}.scale_f32"] = sc_f32
                layers_meta[full_name] = build_layer_manifest_entry(full_name, shape, INT8_PER_ROW_RATE)
                with torch.no_grad():
                    mod.weight.data.copy_(deq.to(device=mod.weight.device, dtype=mod.weight.dtype))
                del deq
                n_int8_q += 1

            # 2) Trellis groups ordered by ascending K_dim (so down_proj runs last with peak RAM free)
            ordered_groups = sorted(
                grouped_trellis.items(),
                key=lambda kv: int(kv[1][0][2].weight.shape[1]),
            )
            chol_use_f32 = (cholesky_precision == "fp32" and dev.type == "cuda")

            # Fast path: run GPU FP32 Cholesky across ALL Hessian groups in parallel on compute_devices!
            precomputed_chol: Dict[str, Tuple[Any, Any]] = {}
            if (
                chol_use_f32
                and len(compute_devices) > 1
                and len(ordered_groups) > 1
                and all(
                    (grp_leader in h_acc and h_acc[grp_leader] is not None and h_acc[grp_leader].device.type == "cuda"
                     and classify_tensor_role(members[0][1]) != "routed_expert")
                    for grp_leader, members in ordered_groups
                )
            ):
                # Bucket groups by owner GPU so at most one Cholesky runs per GPU at a time (0 VRAM contention)
                by_cdev: Dict[str, List[Tuple[str, List[Tuple[str, str, Any]]]]] = {}
                for gl, mb in ordered_groups:
                    cdev_k = str(h_owner_dev.get(gl, h_acc[gl].device))
                    by_cdev.setdefault(cdev_k, []).append((gl, mb))

                def _par_chol_dev(dev_groups: List[Tuple[str, List[Tuple[str, str, Any]]]]) -> List[Tuple[str, Any, Any]]:
                    out_list: List[Tuple[str, Any, Any]] = []
                    # Run smallest K first on each GPU so peak VRAM stays minimal
                    for grp_leader, members in dev_groups:
                        K_dim = int(members[0][2].weight.shape[1])
                        nt_m = int(n_tok.get(grp_leader, 0))
                        H_in = h_acc.pop(grp_leader, None)
                        cdev = h_owner_dev.get(grp_leader, H_in.device if H_in is not None else dev)
                        if nt_m > 0 and H_in is not None:
                            H_in.div_(float(nt_m))
                            hu, dd, fb = compute_damped_hinv_upper_f32_gpu_lowmem(
                                H_in, damp_pct=dense_damp, device=cdev, consume_input=True
                            )
                            del H_in
                            if fb:
                                _log(f"    [CHOL] L{lid:02d} K={K_dim}: GPU FP32 fell back to exact CPU FP64")
                            out_list.append((grp_leader, hu, dd))
                        else:
                            out_list.append((grp_leader, None, None))
                    return out_list

                t_c0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=len(by_cdev)) as pool:
                    futs = [pool.submit(_par_chol_dev, dgs) for dgs in by_cdev.values()]
                    for fut in futs:
                        for gl, hu, dd in fut.result():
                            precomputed_chol[gl] = (hu, dd)
                for cd in compute_devices:
                    torch.cuda.set_device(cd)
                    torch.cuda.empty_cache()
                torch.cuda.set_device(dev)
                t_chol_acc += time.perf_counter() - t_c0

            for grp_leader, members in ordered_groups:
                K_dim = int(members[0][2].weight.shape[1])
                role0 = classify_tensor_role(members[0][1])
                use_damp = expert_damp if role0 == "routed_expert" else dense_damp
                nt_m = int(n_tok.get(grp_leader, 0))

                if grp_leader in precomputed_chol:
                    Hinv_u_cpu, dead_cpu = precomputed_chol.pop(grp_leader)
                else:
                    t_c0 = time.perf_counter()
                    H_raw_any = h_acc.pop(grp_leader, None)
                    Hinv_u_cpu = None
                    dead_cpu = None
                    cdev = h_owner_dev.get(grp_leader, dev)

                    def _run_lowmem_chol(H_in: Any, consume: bool) -> Tuple[Any, Any]:
                        if chol_use_f32:
                            hu, dd, fb = compute_damped_hinv_upper_f32_gpu_lowmem(
                                H_in, damp_pct=use_damp, device=cdev, consume_input=consume
                            )
                            if fb:
                                _log(f"    [CHOL] L{lid:02d} K={K_dim}: GPU FP32 fell back to exact CPU FP64")
                            return hu, dd
                        H_c64 = H_in.detach().to(device="cpu", dtype=torch.float64)
                        return compute_damped_hinv_upper_f64_cpu_lowmem(
                            H_c64, damp_pct=use_damp, consume_input=True
                        )

                    if nt_m > 0 and H_raw_any is not None:
                        H_raw_any.div_(float(nt_m))
                        if role0 == "routed_expert" and K_dim in h_moe_shared_rot:
                            H_raw_cpu = H_raw_any.detach().to(device="cpu", dtype=torch.float64)
                            del H_raw_any
                            H_blended, _lam = blend_routed_expert_hessian(
                                H_raw_cpu, h_moe_shared_rot[K_dim], routed_tokens=nt_m, min_tokens=4 * K_dim
                            )
                            del H_raw_cpu
                            Hinv_u_cpu, dead_cpu = _run_lowmem_chol(H_blended, consume=True)
                            del H_blended
                        else:
                            Hinv_u_cpu, dead_cpu = _run_lowmem_chol(H_raw_any, consume=True)
                            del H_raw_any
                    elif role0 == "routed_expert" and K_dim in h_moe_shared_rot:
                        Hinv_u_cpu, dead_cpu = _run_lowmem_chol(h_moe_shared_rot[K_dim], consume=False)
                    t_chol_acc += time.perf_counter() - t_c0

                # Pre-invert 64x64 diagonal blocks ONCE per shared Hessian group (reused across q/gate/up!)
                t_q0 = time.perf_counter()
                grp_hinv1 = None
                if Hinv_u_cpu is not None:
                    from s4x_trellis_encoder import preinvert_block64_diag as _preinv64
                    grp_hinv1 = _preinv64(Hinv_u_cpu)

                for rel_name, full_name, mod in members:
                    target_rate = per_tensor_rates.get(full_name, prof.name)
                    shape = tuple(int(d) for d in mod.weight.shape)
                    layer_prof = get_profile(target_rate)

                    res = quantize_linear_weight(
                        mod.weight.data,
                        profile=layer_prof,
                        rht=rht,
                        n_starts=n_starts,
                        apply_rht=apply_rht,
                        hinv_u=Hinv_u_cpu,
                        dead_cols=dead_cpu,
                        calibrate=calibrate_unit,
                        ddfse_taps=ddfse_taps,
                        low_vram=True,
                        row_chunk=row_chunk,
                        compute_device=dev,
                        compute_devices=compute_devices,
                        return_w_rot=False,
                        dequant_dst=mod.weight.data,
                        preinverted_hinv1=grp_hinv1,
                    )

                    if layer_prof.name not in gate_verified_profiles:
                        _run_pre_export_0bit_spot_check(res["q_data"], res["q_s8"], layer_prof.name)
                        gate_verified_profiles.add(layer_prof.name)

                    layer_export[f"{full_name}.q_data"] = res["q_data"].detach().cpu().contiguous()
                    layer_export[f"{full_name}.s_row_eff"] = res["s_row_eff"].detach().cpu().contiguous()
                    layers_meta[full_name] = build_layer_manifest_entry(full_name, shape, layer_prof)
                    layer_sqnrs.append(float(res["sqnr_db"]))
                    n_lin_q += 1
                    del res

                t_quant_acc += time.perf_counter() - t_q0
                del Hinv_u_cpu, dead_cpu, grp_hinv1
                if K_dim >= 12288:
                    _release_mem(dev)
        else:
            for rel_name, full_name, mod in lin_2d:
                target_rate = per_tensor_rates.get(full_name, prof.name)
                shape = tuple(int(d) for d in mod.weight.shape)
                handled_param_names.add(f"{rel_name}.weight")

                if target_rate == INT8_PER_ROW_RATE:
                    q_i8, sc_f32, deq = quantize_per_row_symmetric_int8(mod.weight.data)
                    layer_export[f"{full_name}.weight_i8"] = q_i8
                    layer_export[f"{full_name}.scale_f32"] = sc_f32
                    layers_meta[full_name] = build_layer_manifest_entry(full_name, shape, INT8_PER_ROW_RATE)
                    with torch.no_grad():
                        mod.weight.data.copy_(deq.to(device=dev, dtype=mod.weight.dtype))
                    n_int8_q += 1
                    continue

                layer_prof = get_profile(target_rate)
                w_f32 = mod.weight.data.detach().to(device=dev, dtype=torch.float32)
                nt_m = int(n_tok.get(full_name, 0))
                role = classify_tensor_role(full_name)
                use_damp = expert_damp if role == "routed_expert" else dense_damp
                K_dim = int(shape[1])

                H_rot_f32 = None
                Hinv_u = None
                dead = None
                if nt_m > 0:
                    H_ex = h_acc[full_name] / float(nt_m)
                    if role == "routed_expert" and K_dim in h_moe_shared_rot:
                        H_blended, _lam = blend_routed_expert_hessian(
                            H_ex, h_moe_shared_rot[K_dim], routed_tokens=nt_m, min_tokens=4 * K_dim
                        )
                        H_chol_in = H_blended
                    else:
                        H_chol_in = H_ex
                    H_rot_f32 = H_chol_in.to(torch.float32)
                    Hinv_u, dead, _fb = _compute_damped_hinv_upper(
                        H_chol_in, damp_pct=use_damp, cholesky_precision=cholesky_precision
                    )
                elif role == "routed_expert" and K_dim in h_moe_shared_rot:
                    H_chol_in = h_moe_shared_rot[K_dim]
                    H_rot_f32 = H_chol_in.to(torch.float32)
                    Hinv_u, dead, _fb = _compute_damped_hinv_upper(
                        H_chol_in, damp_pct=use_damp, cholesky_precision=cholesky_precision
                    )

                res = quantize_linear_weight(
                    w_f32,
                    profile=layer_prof,
                    rht=rht,
                    n_starts=n_starts,
                    apply_rht=apply_rht,
                    hinv_u=Hinv_u,
                    dead_cols=dead,
                    calibrate=calibrate_unit,
                    ddfse_taps=ddfse_taps,
                )

                if layer_prof.name not in gate_verified_profiles:
                    _run_pre_export_0bit_spot_check(res["q_data"], res["q_s8"], layer_prof.name)
                    gate_verified_profiles.add(layer_prof.name)

                layer_export[f"{full_name}.q_data"] = res["q_data"].detach().cpu().contiguous()
                layer_export[f"{full_name}.s_row_eff"] = res["s_row_eff"].detach().cpu().contiguous()
                layers_meta[full_name] = build_layer_manifest_entry(full_name, shape, layer_prof)
                layer_sqnrs.append(float(res["sqnr_db"]))
                n_lin_q += 1

                q_rot_dev = res["q_rot"].to(device=dev, dtype=torch.float32)
                if H_rot_f32 is not None:
                    w_rot = rht.rotate_weight(w_f32) if apply_rht else w_f32
                    dW = w_rot - q_rot_dev
                    num = float(((dW @ H_rot_f32) * dW).sum().item())
                    den = float(((w_rot @ H_rot_f32) * w_rot).sum().item()) + 1e-12
                    layer_rel_hs.append(num / den)

                # In-place dequantization so Pass 2 propagates real quantized X_q
                w_deq = dequantize_rotated_weight(q_rot_dev, rht) if apply_rht else q_rot_dev
                with torch.no_grad():
                    mod.weight.data.copy_(w_deq.to(device=dev, dtype=mod.weight.dtype))

        # Quantize 3D packed MoE expert tensors [E, N, K]
        for rel_p, full_p, parent_mod, pname in exp_3d:
            param = getattr(parent_mod, pname)
            shape = tuple(int(d) for d in param.shape)
            E, N, K = shape
            target_rate = per_tensor_rates.get(full_p, prof.name)
            handled_param_names.add(rel_p)

            if target_rate == INT8_PER_ROW_RATE:
                w2d = param.data.detach().reshape(E * N, K)
                q_i8, sc_f32, deq = quantize_per_row_symmetric_int8(w2d)
                layer_export[f"{full_p}.weight_i8"] = q_i8.view(E, N, K)
                layer_export[f"{full_p}.scale_f32"] = sc_f32.view(E, N)
                layers_meta[full_p] = build_layer_manifest_entry(full_p, shape, INT8_PER_ROW_RATE)
                with torch.no_grad():
                    param.data.copy_(deq.view(E, N, K).to(device=dev, dtype=param.dtype))
                n_int8_q += 1
                continue

            layer_prof = get_profile(target_rate)
            # Build per-expert Hessians blended with shared fallback Hessian
            if n_3d_shared.get(full_p, 0) > 0:
                H_sh = h_3d_shared[full_p] / float(n_3d_shared[full_p])
            elif K in h_moe_shared and n_moe_shared.get(K, 0) > 0:
                H_sh = h_moe_shared[K] / float(n_moe_shared[K])
            else:
                H_sh = torch.eye(K, device=dev, dtype=torch.float64)

            H_list = []
            for e in range(E):
                he_raw = h_3d_exp[full_p][e]
                ne = n_3d_exp[full_p][e]
                he = (he_raw / float(ne)) if (he_raw is not None and ne > 0) else None
                H_b, _ = blend_routed_expert_hessian(he, H_sh, routed_tokens=ne, min_tokens=4 * K)
                H_list.append(H_b)

            res3 = quantize_routed_experts_ldlq(
                param.data.detach().to(device=dev, dtype=torch.float32),
                H_list,
                rht=rht,
                profile=layer_prof,
                damp=expert_damp,
                fallback_damp=fallback_damp,
                n_starts=n_starts,
                chunk_experts=chunk_experts,
            )
            if layer_prof.name not in gate_verified_profiles:
                _run_pre_export_0bit_spot_check(res3["q_data"], res3["q_s8"], layer_prof.name)
                gate_verified_profiles.add(layer_prof.name)

            layer_export[f"{full_p}.q_data"] = res3["q_data"].detach().cpu().contiguous()
            layer_export[f"{full_p}.s_row_eff"] = res3["s_row_eff"].detach().cpu().contiguous()
            layers_meta[full_p] = build_layer_manifest_entry(full_p, shape, layer_prof)
            layer_sqnrs.append(float(res3["sqnr_db"]))
            n_lin_q += 1

            w_deq_3d = _dequant_3d_rotated(res3["q_s8"], res3["s_row_eff"], rht, device=dev)
            with torch.no_grad():
                param.data.copy_(w_deq_3d.to(device=dev, dtype=param.dtype))

        # Preserve all remaining layer parameters & persistent buffers verbatim (norms, biases, routers)
        for rel_p, param in layer.named_parameters():
            if rel_p in handled_param_names:
                continue
            layer_export[f"{lpref}.{rel_p}"] = param.detach().cpu().clone()
        for rel_b, buf in layer.named_buffers():
            if buf is None:
                continue
            # Skip non-persistent buffers (e.g., rotary inv_freq/cos/sin caches)
            parts = rel_b.rsplit(".", 1)
            owner = layer.get_submodule(parts[0]) if len(parts) == 2 else layer
            bname = parts[-1]
            if bname in getattr(owner, "_non_persistent_buffers_set", ()):
                continue
            layer_export[f"{lpref}.{rel_b}"] = buf.detach().cpu().clone()

        # Release Hessians before Pass 2 to minimize peak VRAM
        del h_acc, h_moe_shared, h_moe_shared_rot, h_3d_exp, h_3d_shared
        _release_mem(dev)

        # ---- Pass 2: True Sequential X_q Propagation through quantized layer ----
        # Ensure any previous layer's async SHA-256 + latest.json commit finished BEFORE rotating NVMe X_q!
        _flush_pending_ckpt()
        t_p2 = time.perf_counter()
        use_dp_pass2 = (
            use_low_vram
            and dev.type == "cuda"
            and len(compute_devices) > 1
            and n_xq_batches > 1
        )
        defer_nvme_hash = False
        if use_dp_pass2:
            n_dp2 = len(compute_devices)
            p2_reps: List[Any] = [None] * n_dp2

            def _mk_p2_rep(wi: int) -> None:
                cd = compute_devices[wi]
                torch.cuda.set_device(cd)
                p2_reps[wi] = copy.deepcopy(layer).to(cd)

            with ThreadPoolExecutor(max_workers=n_dp2) as rpool:
                for fut in [rpool.submit(_mk_p2_rep, wi) for wi in range(n_dp2)]:
                    fut.result()

            if nvme_store is not None:
                fd_in2 = nvme_store.open_read_fd()
                _, fd_out2 = nvme_store.begin_next_layer_parallel(lid + 1)
                try:
                    def _p2_nvme_w(wi: int) -> None:
                        cd = compute_devices[wi]
                        torch.cuda.set_device(cd)
                        rep_w = p2_reps[wi]
                        pin_buf = None
                        with torch.no_grad():
                            for b_idx in range(wi, n_xq_batches, n_dp2):
                                h_in_cpu = nvme_store.pread_batch(fd_in2, b_idx, pin_memory=True, out_buf=pin_buf)
                                pin_buf = h_in_cpu
                                hb = h_in_cpu.to(device=cd, dtype=layer_param_dtype, non_blocking=True)
                                kwb = _move_to_device(_filter_layer_kwargs(rep_w, kw_batches[b_idx]), cd)
                                out_h = _extract_hidden(rep_w(hb, **kwb))
                                nvme_store.pwrite_next_batch(fd_out2, b_idx, out_h)
                                del hb, kwb, out_h
                        del pin_buf
                        torch.cuda.synchronize(cd)

                    with ThreadPoolExecutor(max_workers=n_dp2) as pool:
                        futs = [pool.submit(_p2_nvme_w, wi) for wi in range(n_dp2)]
                        for fut in futs:
                            fut.result()
                finally:
                    os.close(fd_in2)
                    del p2_reps
                    for cd in compute_devices:
                        torch.cuda.set_device(cd)
                        torch.cuda.empty_cache()
                    torch.cuda.set_device(dev)
                # Overlap 3.3 GiB SHA-256 + latest.json write with next layer's Pass 1!
                will_continue = (lid + 1 < num_layers) and not (stop_after_layer is not None and lid >= int(stop_after_layer))
                defer_nvme_hash = bool(will_continue)
                nvme_dst, nvme_sha, nvme_bytes = nvme_store.commit_next_layer_parallel(
                    fd_out2, keep_all=keep_all_xq, compute_sha256=(not defer_nvme_hash)
                )
            else:
                try:
                    def _p2_mem_w(wi: int) -> None:
                        cd = compute_devices[wi]
                        torch.cuda.set_device(cd)
                        rep_w = p2_reps[wi]
                        with torch.no_grad():
                            for b_idx in range(wi, n_xq_batches, n_dp2):
                                hb = xq_batches[b_idx].to(device=cd, dtype=layer_param_dtype, non_blocking=True)
                                kwb = _move_to_device(_filter_layer_kwargs(rep_w, kw_batches[b_idx]), cd)
                                out_h = _extract_hidden(rep_w(hb, **kwb))
                                xq_batches[b_idx] = out_h.detach().to(device="cpu", dtype=xq_torch_dtype).contiguous()
                                del hb, kwb, out_h
                        torch.cuda.synchronize(cd)

                    with ThreadPoolExecutor(max_workers=n_dp2) as pool:
                        futs = [pool.submit(_p2_mem_w, wi) for wi in range(n_dp2)]
                        for fut in futs:
                            fut.result()
                finally:
                    del p2_reps
                    for cd in compute_devices:
                        torch.cuda.set_device(cd)
                        torch.cuda.empty_cache()
                    torch.cuda.set_device(dev)
        else:
            if use_low_vram:
                layer.to(dev)
            if nvme_store is not None:
                nvme_store.begin_next_layer(lid + 1)
                with torch.no_grad():
                    for b_idx in range(n_xq_batches):
                        h_in_cpu = nvme_store.get_batch(b_idx)
                        hb = h_in_cpu.to(device=dev, dtype=layer_param_dtype)
                        kwb = _move_to_device(_filter_layer_kwargs(layer, kw_batches[b_idx]), dev)
                        out_h = _extract_hidden(layer(hb, **kwb))
                        nvme_store.put_next_batch(b_idx, out_h)
                        del h_in_cpu, hb, kwb, out_h
                nvme_dst, nvme_sha, nvme_bytes = nvme_store.commit_next_layer(keep_all=keep_all_xq)
            else:
                with torch.no_grad():
                    for b_idx in range(n_xq_batches):
                        hb = xq_batches[b_idx].to(device=dev, dtype=layer_param_dtype)
                        kwb = _move_to_device(_filter_layer_kwargs(layer, kw_batches[b_idx]), dev)
                        out_h = _extract_hidden(layer(hb, **kwb))
                        xq_batches[b_idx] = out_h.detach().to(device="cpu", dtype=xq_torch_dtype).contiguous()
        t_pass2 = time.perf_counter() - t_p2

        # Move layer back to CPU or meta immediately
        if stream_loader is not None:
            stream_loader.offload_submodule_to_meta(layer)
        else:
            layer.to("cpu")
            _release_mem(dev)

        # ---- Write per-layer 256 B-aligned staging shard + commit rolling X_q checkpoint ----
        shard_fname = f"layer_{lid:04d}.safetensors"
        shard_path = staging_dir / shard_fname
        sh_info = write_aligned_safetensors(
            layer_export,
            shard_path,
            metadata={"format": "s4x-rpq-v1.1", "layer": str(lid)},
            align_bytes=256,
        )
        sh_sha = sha256_file(shard_path)
        del layer_export

        t_layer = time.perf_counter() - t_l0
        mean_sqnr = (sum(layer_sqnrs) / len(layer_sqnrs)) if layer_sqnrs else 0.0
        mean_rel_h = (sum(layer_rel_hs) / len(layer_rel_hs)) if layer_rel_hs else 0.0
        rss_g, avail_g, vram_pk_g = get_process_mem_gib()
        rep = {
            "layer": lid,
            "shard_file": shard_fname,
            "sha256": sh_sha,
            "bytes": int(sh_info["size_bytes"]),
            "n_trellis": n_lin_q,
            "n_int8_per_row": n_int8_q,
            "mean_sqnr_db": round(mean_sqnr, 3),
            "mean_rel_h_err": round(mean_rel_h, 6),
            "elapsed_sec": round(t_layer, 2),
            "pass2_sec": round(t_pass2, 2),
            "rss_gib": round(rss_g, 2),
            "vram_peak_gib": round(vram_pk_g, 2),
        }
        completed_layers[str(lid)] = rep
        layer_reports.append(rep)

        if nvme_store is not None:
            if defer_nvme_hash:
                # Snapshot mutable dicts and overlap 3.3 GiB SHA-256 + latest.json write with next layer's Pass 1!
                snap_completed = dict(completed_layers)
                snap_layers_meta = OrderedDict(layers_meta)
                snap_embed_meta = dict(embed_meta)
                snap_q_embeds = sorted(quantized_embed_param_names)
                snap_reports = list(layer_reports)
                snap_dst = nvme_dst
                snap_bytes = nvme_bytes
                snap_next_lid = lid + 1

                def _bg_hash_and_commit() -> Dict[str, Any]:
                    sha_hex = NVMeXQStore.hash_file_and_drop_cache(snap_dst)
                    return ckpt_mgr.save_external_xq_state(
                        model_id=str(model_arg),
                        num_layers=num_layers,
                        next_layer_idx=snap_next_lid,
                        config_fingerprint=cfg_fingerprint,
                        xq_file=snap_dst.name,
                        xq_bytes=snap_bytes,
                        xq_sha256=sha_hex,
                        kw_meta_file="xq_kw_meta.pt",
                        completed_layers=snap_completed,
                        layers_meta=snap_layers_meta,
                        embed_meta=snap_embed_meta,
                        extra_meta={"quantized_embed_param_names": snap_q_embeds},
                        layer_reports=snap_reports,
                    )

                pending_ckpt_fut = bg_ckpt_pool.submit(_bg_hash_and_commit)
                ckpt_info = {"elapsed_sec": 0.0, "xq_bytes": int(nvme_bytes)}
            else:
                ckpt_info = ckpt_mgr.save_external_xq_state(
                    model_id=str(model_arg),
                    num_layers=num_layers,
                    next_layer_idx=lid + 1,
                    config_fingerprint=cfg_fingerprint,
                    xq_file=nvme_dst.name,
                    xq_bytes=nvme_bytes,
                    xq_sha256=nvme_sha,
                    kw_meta_file="xq_kw_meta.pt",
                    completed_layers=completed_layers,
                    layers_meta=layers_meta,
                    embed_meta=embed_meta,
                    extra_meta={"quantized_embed_param_names": sorted(quantized_embed_param_names)},
                    layer_reports=layer_reports,
                )
        else:
            ckpt_info = ckpt_mgr.save_layer_state(
                model_id=str(model_arg),
                num_layers=num_layers,
                next_layer_idx=lid + 1,
                config_fingerprint=cfg_fingerprint,
                xq_state={"xq_batches": xq_batches, "kw_batches": kw_batches},
                completed_layers=completed_layers,
                layers_meta=layers_meta,
                embed_meta=embed_meta,
                extra_meta={"quantized_embed_param_names": sorted(quantized_embed_param_names)},
                layer_reports=layer_reports,
            )
        mem_tag = f" | vram_pk={vram_pk_g:.2f}G rss={rss_g:.1f}G avail={avail_g:.1f}G"
        prof_tag = (
            f" [p1={t_pass1:.1f}s chol={t_chol_acc:.1f}s q={t_quant_acc:.1f}s p2={t_pass2:.1f}s]"
            if use_low_vram
            else ""
        )
        _log(
            f"  [L{lid:02d}/{num_layers-1:02d}] trellis={n_lin_q} int8={n_int8_q} | "
            f"SQNR={mean_sqnr:.2f} dB rel_H={mean_rel_h:.5f} | "
            f"{t_layer:.1f}s{prof_tag} (ckpt {ckpt_info['elapsed_sec']:.1f}s, {ckpt_info['xq_bytes']/(1024**2):.1f} MiB){mem_tag}"
        )

        if stop_after_layer is not None and lid >= int(stop_after_layer):
            interrupted_early = True
            _log(
                f"[STOP] Stopped after layer {lid} as requested (--stop-after-layer={stop_after_layer}). "
                f"Rolling X_q checkpoint saved at {ckpt_dir} (next_layer={lid + 1})."
            )
            break
    finally:
        _flush_pending_ckpt()
        bg_ckpt_pool.shutdown(wait=True)

    if interrupted_early:
        return {
            "status": "paused",
            "output_dir": str(out_path),
            "ckpt_dir": str(ckpt_dir),
            "completed_layers": len(completed_layers),
            "num_layers": num_layers,
            "next_layer_idx": len(completed_layers),
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
        }

    # 7. Finalize: stream-merge non-layer tensors + staging shards into final 256 B-aligned checkpoint
    max_shard_bytes = int(max_shard_gb * (1024 ** 3))
    shard_meta = {
        "format": "s4x-rpq-v1.1",
        "profile": prof.name,
        "mode": "sequential_xq",
        "dense_dtype": eff_dense_dtype,
        "alignment_bytes": "256",
    }

    def _tensor_nbytes(t: Any) -> int:
        if isinstance(t, RawTensor):
            return t.nbytes
        return int(t.numel() * t.element_size())

    pending_shards_tmp: List[Tuple[Path, List[str], int]] = []
    cur_buf: Dict[str, Any] = {}
    cur_bytes = 0
    total_bytes = 0

    def _flush_cur_buf() -> None:
        nonlocal cur_buf, cur_bytes
        if not cur_buf:
            return
        tmp_idx = len(pending_shards_tmp) + 1
        tmp_p = out_path / f".tmp_shard_{tmp_idx:05d}.safetensors"
        keys = list(cur_buf.keys())
        b_sum = cur_bytes
        write_aligned_safetensors(cur_buf, tmp_p, metadata=shard_meta, align_bytes=256)
        pending_shards_tmp.append((tmp_p, keys, b_sum))
        cur_buf = {}
        cur_bytes = 0
        _release_mem(dev)

    def _add_tensor_streaming(k: str, t: Any) -> None:
        nonlocal cur_bytes, total_bytes
        nb = _tensor_nbytes(t)
        if cur_buf and (cur_bytes + nb) > max_shard_bytes:
            _flush_cur_buf()
        cur_buf[k] = t
        cur_bytes += nb
        total_bytes += nb

    def _quantize_non_layer_trellis(pref: str, t_2d: Any, rate_name: str) -> None:
        shape = tuple(int(d) for d in t_2d.shape)
        t_prof = get_profile(rate_name)
        res_nl = quantize_linear_weight(
            t_2d.detach().to(device="cpu", dtype=torch.float32) if use_low_vram else t_2d.detach().to(device=dev, dtype=torch.float32),
            profile=t_prof,
            rht=rht,
            n_starts=n_starts,
            apply_rht=apply_rht,
            hinv_u=None,
            calibrate=calibrate_unit,
            low_vram=use_low_vram,
            row_chunk=row_chunk,
            compute_device=dev,
            compute_devices=compute_devices,
            return_w_rot=False,
        )
        if t_prof.name not in gate_verified_profiles:
            _run_pre_export_0bit_spot_check(res_nl["q_data"], res_nl["q_s8"], t_prof.name)
            gate_verified_profiles.add(t_prof.name)
        _add_tensor_streaming(f"{pref}.q_data", res_nl["q_data"].detach().cpu().contiguous())
        _add_tensor_streaming(f"{pref}.s_row_eff", res_nl["s_row_eff"].detach().cpu().contiguous())
        layers_meta[pref] = build_layer_manifest_entry(pref, shape, t_prof)

    def _handle_non_layer_tensor(pname: str, t_val: Any) -> None:
        is_lm = ("lm_head" in pname or "embed_out" in pname) and t_val.dim() == 2
        is_emb = _is_embed_name(pname) and not is_lm and t_val.dim() == 2
        is_vis = _is_vision_linear_name(pname) and t_val.dim() == 2
        skipped = _matches_any_pattern(pname, skip_list)
        if is_lm and not skipped:
            pref = pname[:-7] if pname.endswith(".weight") else pname
            if eff_lm_head_dtype in PROFILES and (int(t_val.shape[0]) % 64 == 0 and int(t_val.shape[1]) % 64 == 0):
                _log(f"[FINALIZE] Quantizing {pref} {tuple(int(d) for d in t_val.shape)} -> {eff_lm_head_dtype}...")
                _quantize_non_layer_trellis(pref, t_val, eff_lm_head_dtype)
                return
            if eff_lm_head_dtype == INT8_PER_ROW_RATE or (eff_lm_head_dtype in PROFILES):
                q_i8, sc_f32, _ = quantize_per_row_symmetric_int8(t_val)
                _add_tensor_streaming(f"{pref}.weight_i8", q_i8)
                _add_tensor_streaming(f"{pref}.scale_f32", sc_f32)
                embed_meta[pref] = {"dtype": "int8_per_row", "shape": [int(t_val.shape[0]), int(t_val.shape[1])]}
                return
        elif is_emb and not skipped and embed_dtype == INT8_PER_ROW_RATE:
            pref = pname[:-7] if pname.endswith(".weight") else pname
            q_i8, sc_f32, _ = quantize_per_row_symmetric_int8(t_val)
            _add_tensor_streaming(f"{pref}.weight_i8", q_i8)
            _add_tensor_streaming(f"{pref}.scale_f32", sc_f32)
            embed_meta[pref] = {"dtype": "int8_per_row", "shape": [int(t_val.shape[0]), int(t_val.shape[1])]}
            return
        elif is_vis and not skipped and eff_vision_dtype != "keep":
            pref = pname[:-7]
            if eff_vision_dtype in PROFILES and (int(t_val.shape[0]) % 64 == 0 and int(t_val.shape[1]) % 64 == 0):
                _quantize_non_layer_trellis(pref, t_val, eff_vision_dtype)
                return
            # Fallback to int8_per_row for non-div64 vision weights (e.g. patch_embedding) or when vision_dtype=int8_per_row
            q_i8, sc_f32, _ = quantize_per_row_symmetric_int8(t_val)
            _add_tensor_streaming(f"{pref}.weight_i8", q_i8)
            _add_tensor_streaming(f"{pref}.scale_f32", sc_f32)
            layers_meta[pref] = build_layer_manifest_entry(pref, tuple(int(d) for d in t_val.shape), INT8_PER_ROW_RATE)
            return
        _add_tensor_streaming(pname, t_val)

    if stream_loader is not None:
        # Stream pre-quantized input embeddings from staging shard first
        if embed_staging_file.exists():
            with safe_open(str(embed_staging_file), framework="pt", device="cpu") as sf:
                for k in sorted(sf.keys()):
                    if k.startswith("__s4x_align_pad_"):
                        continue
                    _add_tensor_streaming(k, sf.get_tensor(k).clone())
        # Stream all remaining non-layer tensors (lm_head, norm, vision_tower) shard-by-shard from disk
        for pname, t_val in stream_loader.iter_non_layer_disk_tensors(
            layers_prefix,
            skip_names=quantized_embed_param_names,
            dtype=stream_loader.default_dtype,
        ):
            _handle_non_layer_tensor(pname, t_val)
            del t_val
    else:
        for k, t in sorted(embed_export_tensors.items()):
            _add_tensor_streaming(k, t)
        seen_data_ptrs: Dict[int, str] = {}

        for pname, param in model.named_parameters():
            if pname.startswith(f"{layers_prefix}."):
                continue
            if pname in quantized_embed_param_names:
                seen_data_ptrs[param.data_ptr()] = pname
                continue
            # Handle tied lm_head <-> embed_tokens cleanly
            if param.data_ptr() in seen_data_ptrs and _is_embed_name(pname):
                continue
            _handle_non_layer_tensor(pname, param.data.detach().cpu().clone())
            seen_data_ptrs[param.data_ptr()] = pname

        for bname, buf in model.named_buffers():
            if bname.startswith(f"{layers_prefix}.") or buf is None:
                continue
            parts = bname.rsplit(".", 1)
            owner = model.get_submodule(parts[0]) if len(parts) == 2 else model
            leaf = parts[-1]
            if leaf in getattr(owner, "_non_persistent_buffers_set", ()):
                continue
            _add_tensor_streaming(bname, buf.detach().cpu().clone())

    for lid in range(num_layers):
        rec = completed_layers[str(lid)]
        sp = staging_dir / str(rec["shard_file"])
        if safe_open is not None:
            with safe_open(str(sp), framework="pt", device="cpu") as sf:
                for k in sorted(sf.keys()):
                    if k.startswith("__s4x_align_pad_"):
                        continue
                    _add_tensor_streaming(k, sf.get_tensor(k).clone())
        else:
            ts, _ = read_safetensors_file(sp, include_pads=False)
            for k in sorted(ts.keys()):
                _add_tensor_streaming(k, ts[k])
    _flush_cur_buf()

    shard_infos: List[Dict[str, Any]] = []
    weight_map: Dict[str, str] = {}
    n_out_shards = len(pending_shards_tmp)
    if n_out_shards <= 1:
        dst_p = out_path / "model.safetensors"
        if n_out_shards == 1:
            tmp_p, keys, _ = pending_shards_tmp[0]
            tmp_p.replace(dst_p)
            shard_infos.append(verify_aligned_safetensors(dst_p, align_bytes=256))
            for k in keys:
                weight_map[k] = dst_p.name
        else:
            shard_infos.append(write_aligned_safetensors({}, dst_p, metadata=shard_meta, align_bytes=256))
    else:
        for idx, (tmp_p, keys, _) in enumerate(pending_shards_tmp, 1):
            fname = f"model-{idx:05d}-of-{n_out_shards:05d}.safetensors"
            dst_p = out_path / fname
            tmp_p.replace(dst_p)
            shard_infos.append(verify_aligned_safetensors(dst_p, align_bytes=256))
            for k in keys:
                weight_map[k] = fname
        idx_json = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (out_path / "model.safetensors.index.json").write_text(
            json.dumps(idx_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    _release_mem(dev)

    extra_manifest: Dict[str, Any] = {
        "quantization_mode": "sequential_xq",
        "calibration": {
            "n_seqs": int(c_ids.shape[0]),
            "seq_len": int(c_ids.shape[1]),
            "total_tokens": int(c_ids.numel()),
            "sha256": calib_sha,
            "dense_damp": float(dense_damp),
            "expert_damp": float(expert_damp),
        },
    }
    if embed_meta:
        extra_manifest["embeddings"] = embed_meta
    if alloc_meta:
        extra_manifest["allocation"] = alloc_meta

    manifest = build_manifest(
        layers=layers_meta,
        profile=prof,
        source_model=str(model_arg),
        act_mode=act_mode,
        embed_dtype=embed_dtype,
        dense_dtype=eff_dense_dtype,
        alignment_bytes=256,
        extra=extra_manifest,
    )
    write_manifest(manifest, out_path / "s4x_manifest.json")

    if model_dir is not None and model_dir.is_dir():
        for fname in AUX_CONFIG_FILES:
            src_f = model_dir / fname
            if src_f.exists():
                shutil.copy2(src_f, out_path / fname)
        src_cfg = model_dir / "config.json"
    else:
        src_cfg = out_path / "config.json"
        if hasattr(model, "config") and hasattr(model.config, "to_dict"):
            src_cfg.write_text(json.dumps(model.config.to_dict(), indent=2) + "\n", encoding="utf-8")

    update_config_json(
        src_config_path=src_cfg,
        dst_config_path=out_path / "config.json",
        profile=prof,
        act_mode=act_mode,
        embed_dtype=embed_dtype,
        dense_dtype=eff_dense_dtype,
        manifest_file="s4x_manifest.json",
    )

    # Clean up staging shards and rolling X_q checkpoint (unless --keep-xq)
    shutil.rmtree(staging_dir, ignore_errors=True)
    xq_removed = ckpt_mgr.cleanup(keep_xq=keep_xq)
    if not xq_removed and keep_xq:
        _log(f"[XQ CKPT] Kept final rolling X_q checkpoint at {ckpt_dir} (--keep-xq)")

    elapsed = time.perf_counter() - t_start
    all_sqnrs = [r["mean_sqnr_db"] for r in layer_reports if r.get("n_trellis", 0) > 0]
    mean_sqnr_all = (sum(all_sqnrs) / len(all_sqnrs)) if all_sqnrs else 0.0
    summary = {
        "status": "completed",
        "mode": "sequential_xq",
        "model": str(model_arg),
        "output_dir": str(out_path),
        "profile": prof.name,
        "ultra_compact": bool(ultra_compact_enabled),
        "dense_dtype": eff_dense_dtype,
        "embed_dtype": embed_dtype,
        "lm_head_dtype": eff_lm_head_dtype,
        "vision_dtype": eff_vision_dtype,
        "device": str(dev),
        "num_layers": num_layers,
        "n_shards": len(shard_infos),
        "total_weight_bytes": int(total_bytes),
        "mean_sqnr_db": round(mean_sqnr_all, 3),
        "pre_export_0bit_verified": sorted(gate_verified_profiles),
        "xq_checkpoint_kept": bool(keep_xq),
        "elapsed_sec": round(elapsed, 3),
        "layers": layer_reports,
    }
    (out_path / "s4x_quant_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if push_to_hub:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi(token=hf_token)
        api.create_repo(repo_id=push_to_hub, repo_type="model", private=private_hub, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_path),
            repo_id=push_to_hub,
            repo_type="model",
            ignore_patterns=[f"{DEFAULT_CKPT_SUBDIR}/*", f"{DEFAULT_CKPT_SUBDIR}/**"],
            commit_message=f"Upload S4X-RPQ v1.1 ({prof.name}, sequential_xq)",
        )
        summary["pushed_to_hub"] = push_to_hub
        _log(f"[HUB] Uploaded quantized checkpoint to https://huggingface.co/{push_to_hub}")

    _log(
        f"[DONE] Sequential X_q quantized {num_layers} layers -> {out_path} "
        f"({total_bytes/(1024**3):.3f} GiB, {len(shard_infos)} shard(s), "
        f"mean SQNR={mean_sqnr_all:.2f} dB, elapsed={elapsed:.1f}s)"
    )
    return summary
