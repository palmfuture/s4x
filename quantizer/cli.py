#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
s4x-quant: Unified Public CLI for S4X-RPQ v1.1 Quantization, Resumable Sequential X_q PTQ,
S4X Standard (A+) Allocation (with int8_per_row critical-weight preservation), and Verification.

Subcommands:
  s4x-quant quantize  Quantize any HuggingFace Dense or MoE model (Sequential X_q + Routed-H
                      with always-on rolling X_q checkpointing & auto-resume, or weight-only).
  s4x-quant plan      Generate an S4X Standard (A+) or simple mixed-rate allocation plan JSON.
  s4x-quant status    Inspect a rolling X_q checkpoint (progress, disk footprint, resume readiness).
  s4x-quant verify    Verify 256 B .safetensors alignment, s4x_manifest.json, and optional 0-bit decode.

Backward compatibility:
  Direct flag invocation without a subcommand (e.g. `python3 quantizer/cli.py --model ... --output ...`)
  continues to work identically (defaults to weight-only unless `--mode sequential` or `--calib-data`
  is specified).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore

try:
    from safetensors import safe_open  # type: ignore
except ImportError:
    safe_open = None  # type: ignore

from s4x_trellis_encoder import (  # noqa: E402
    PROFILES,
    STRIP_COLS,
    STRIP_ROWS,
    TwoSidedRHT,
    get_profile,
    quantize_linear_weight,
)
from s4x_exporter import (  # noqa: E402
    RawTensor,
    build_layer_manifest_entry,
    build_manifest,
    quantize_per_row_symmetric_int8,
    raw_tensor_to_f32_2d,
    read_safetensors_file,
    update_config_json,
    verify_aligned_safetensors,
    write_manifest,
    write_sharded_aligned_safetensors,
)
from auto_alloc import (  # noqa: E402
    INT8_PER_ROW_RATE,
    NORMATIVE_RATES,
    TensorAllocationItem,
    build_aplus_allocation,
    build_simple_allocation,
    classify_tensor_role,
    format_gib,
    load_allocation_plan,
    parse_target_size,
    save_allocation_plan,
    validate_allocation_rate,
)
from xq_checkpoint import (  # noqa: E402
    DEFAULT_CKPT_SUBDIR,
    XQCheckpointManager,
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
)

_SUBCOMMANDS = {"quantize", "plan", "status", "verify"}


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device_arg.startswith("cuda"):
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError(f"Requested --device {device_arg}, but CUDA PyTorch is not available")
    return device_arg


def _resolve_model_dir(model_arg: str) -> Path:
    p = Path(model_arg)
    if p.exists() and p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"Model path {model_arg!r} does not exist locally and huggingface_hub is not installed. "
            "Pass a local checkpoint directory or install huggingface_hub."
        ) from exc
    local_dir = snapshot_download(repo_id=model_arg)
    return Path(local_dir)


def _discover_safetensors_files(model_dir: Path) -> List[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        seen: List[Path] = []
        for fname in idx.get("weight_map", {}).values():
            fp = model_dir / fname
            if fp not in seen:
                seen.append(fp)
        return seen
    single = model_dir / "model.safetensors"
    if single.exists():
        return [single]
    return sorted(model_dir.glob("*.safetensors"))


def _read_safetensors_headers_only(model_dir: Path) -> List[Tuple[str, str, Tuple[int, ...], int]]:
    """Read (key, dtype, shape, nbytes) from safetensors headers without loading any weights."""
    import struct

    st_files = _discover_safetensors_files(model_dir)
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    out: List[Tuple[str, str, Tuple[int, ...], int]] = []
    for fp in st_files:
        with fp.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for k in sorted(hdr.keys()):
            if k == "__metadata__" or k.startswith("__s4x_align_pad_"):
                continue
            info = hdr[k]
            s_off, e_off = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            out.append((k, str(info["dtype"]), tuple(int(d) for d in info["shape"]), e_off - s_off))
    return out


def _is_embed_weight(name: str) -> bool:
    if not name.endswith(".weight"):
        return False
    prefix = name[:-7]
    parts = prefix.split(".")
    return any(p in EMBED_PATTERNS or any(pat in p for pat in ("embed_tokens", "lm_head", "word_embeddings")) for p in parts)


def _is_norm_weight(name: str) -> bool:
    lower = name.lower()
    parts = lower.rsplit(".", 1)[0].split(".")
    return any(p in NORM_PATTERNS or p.endswith("_norm") or p.endswith("layernorm") for p in parts)


def _is_skipped(name: str, skip_patterns: Sequence[str]) -> bool:
    return any(pat and (pat in name) for pat in skip_patterns)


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
    prefix = name[:-7] if name.endswith(".weight") else name
    leaf = prefix.lower().rsplit(".", 1)[-1]
    return leaf in KV_PROJ_LEAF_NAMES


def _is_vision_linear_name(name: str) -> bool:
    if not name.endswith(".weight"):
        return False
    low = name.lower()
    if not any(tok in low for tok in ("vision_tower", "vision_model", "visual.", "multi_modal_projector", "vision_encoder")):
        return False
    if _is_embed_weight(name) or _is_norm_weight(name):
        return False
    if any(tok in low for tok in ("patch_embed", "position_embedding", "pos_embed", "class_embedding", "cls_token")):
        return False
    return True


def _resolve_ultra_compact_defaults(
    profile: str,
    *,
    ultra_compact: str = "auto",
    lm_head_dtype: str = "auto",
    vision_dtype: str = "auto",
    embed_dtype: str = "int8_per_row",
) -> Tuple[bool, str, str]:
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


def _is_eligible_linear_weight(name: str, shape: Tuple[int, ...], apply_rht: bool, skip_patterns: Sequence[str]) -> bool:
    if not name.endswith(".weight"):
        return False
    if len(shape) != 2:
        return False
    if _is_embed_weight(name) or _is_norm_weight(name) or _is_skipped(name, skip_patterns):
        return False
    n, k = int(shape[0]), int(shape[1])
    if n % STRIP_ROWS != 0 or k % STRIP_COLS != 0:
        return False
    if apply_rht and (n % 64 != 0 or k % 64 != 0):
        return False
    return True


def _iter_checkpoint_tensors(model_dir: Path, use_torch: bool) -> List[Tuple[str, Any]]:
    """Load checkpoint tensors in deterministic order from safetensors (or transformers fallback)."""
    st_files = _discover_safetensors_files(model_dir)
    items: List[Tuple[str, Any]] = []
    if st_files:
        for fp in st_files:
            if use_torch and safe_open is not None and torch is not None:
                with safe_open(str(fp), framework="pt", device="cpu") as sf:
                    for key in sorted(sf.keys()):
                        if key.startswith("__s4x_align_pad_"):
                            continue
                        items.append((key, sf.get_tensor(key)))
            else:
                tensors, _ = read_safetensors_file(fp, include_pads=False)
                for key in sorted(tensors.keys()):
                    items.append((key, tensors[key]))
        return items

    if torch is not None:
        from transformers import AutoModelForCausalLM  # type: ignore

        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype="auto")
        for key, param in model.state_dict().items():
            items.append((key, param.detach().cpu()))
        return items

    raise FileNotFoundError(f"No .safetensors files found in {model_dir}")


# ==============================================================================
# 1. Weight-Only Quantizer (Zero-Dependency CPU/GPU, 100% Backward Compatible)
# ==============================================================================

def quantize_checkpoint(
    model_arg: str,
    output_dir: str,
    profile: str = "rpq_3p0",
    act_mode: str = "a8_b128",
    embed_dtype: str = "int8_per_row",
    lm_head_dtype: str = "auto",
    vision_dtype: str = "auto",
    ultra_compact: str = "auto",
    dense_dtype: str = "auto",
    device: str = "auto",
    n_starts: int = 2,
    calibrate_unit: bool = False,
    apply_rht: bool = True,
    max_shard_gb: float = 4.5,
    skip_modules: Optional[List[str]] = None,
    int8_modules: Optional[List[str]] = None,
    protect_boundary_layers: bool = False,
    target_size: Optional[str] = None,
    allocation_plan: Optional[str] = None,
    alloc_strategy: str = "simple",
    quiet: bool = False,
) -> Dict[str, Any]:
    """Quantize a HuggingFace Transformer checkpoint layer-by-layer into 256 B-aligned S4X-RPQ v1.1 (weight-only)."""
    t0 = time.time()
    prof = get_profile(profile)
    ultra_compact_enabled, eff_lm_head_dtype, eff_vision_dtype = _resolve_ultra_compact_defaults(
        prof.name,
        ultra_compact=ultra_compact,
        lm_head_dtype=lm_head_dtype,
        vision_dtype=vision_dtype,
        embed_dtype=embed_dtype,
    )
    resolved_device = _resolve_device(device)
    model_dir = _resolve_model_dir(model_arg)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    skip_list = [s.strip() for s in (skip_modules or []) if s.strip()]
    int8_list = [s.strip() for s in (int8_modules or []) if s.strip()]

    use_torch = torch is not None
    rht = TwoSidedRHT(device=resolved_device)

    all_items = _iter_checkpoint_tensors(model_dir, use_torch=use_torch)
    has_moe = any(
        classify_tensor_role(n[:-7] if n.endswith(".weight") else n) == "routed_expert"
        for n, _ in all_items
    )

    per_tensor_profiles: Dict[str, str] = {}
    alloc_meta: Optional[Dict[str, Any]] = None
    if allocation_plan is not None:
        per_tensor_profiles, alloc_meta = load_allocation_plan(allocation_plan)
    elif target_size is not None:
        target_bytes = parse_target_size(target_size)
        alloc_items: List[TensorAllocationItem] = []
        fixed_bytes = 0
        for name, tensor in all_items:
            shape = tuple(int(d) for d in tensor.shape)
            if _is_eligible_linear_weight(name, shape, apply_rht=apply_rht, skip_patterns=skip_list):
                pref = name[:-7]
                locked = INT8_PER_ROW_RATE if _is_skipped(pref, int8_list) else None
                alloc_items.append(TensorAllocationItem(name=pref, shape=shape, locked_profile=locked))
            elif _is_embed_weight(name) and embed_dtype == "int8_per_row" and len(shape) == 2 and not _is_skipped(name, skip_list):
                fixed_bytes += shape[0] * shape[1] + shape[0] * 4
            else:
                if use_torch and isinstance(tensor, torch.Tensor):
                    fixed_bytes += tensor.numel() * tensor.element_size()
                elif isinstance(tensor, RawTensor):
                    fixed_bytes += tensor.nbytes
                else:
                    fixed_bytes += int(getattr(tensor, "nbytes", 0))
        quant_budget = max(0, target_bytes - fixed_bytes)
        if alloc_strategy == "aplus":
            eff_dense = INT8_PER_ROW_RATE if dense_dtype == "auto" else dense_dtype
            per_tensor_profiles, alloc_meta = build_aplus_allocation(
                alloc_items,
                quant_budget,
                dense_profile=eff_dense,
                protect_boundary_layers=protect_boundary_layers,
            )
        else:
            per_tensor_profiles, alloc_meta = build_simple_allocation(alloc_items, quant_budget)
        alloc_meta["target_total_bytes"] = int(target_bytes)
        alloc_meta["fixed_non_quant_bytes"] = int(fixed_bytes)

    export_tensors: Dict[str, Any] = {}
    layers_meta: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    embed_meta: Dict[str, Dict[str, Any]] = {}
    sqnr_values: List[float] = []
    n_linear = 0
    n_int8_linear = 0
    n_embed = 0
    n_kept = 0

    def _encode_trellis_tensor(prefix: str, tensor: Any, shape: Tuple[int, ...], layer_prof: Any) -> None:
        nonlocal n_linear
        if use_torch and isinstance(tensor, torch.Tensor):
            w_dev = tensor.to(device=resolved_device, dtype=torch.float32)
            res = quantize_linear_weight(
                w_dev,
                profile=layer_prof,
                rht=rht,
                n_starts=n_starts,
                apply_rht=apply_rht,
                calibrate=calibrate_unit,
            )
            export_tensors[f"{prefix}.q_data"] = res["q_data"]
            export_tensors[f"{prefix}.s_row_eff"] = res["s_row_eff"]
        else:
            mat = raw_tensor_to_f32_2d(tensor) if isinstance(tensor, RawTensor) else tensor
            res = quantize_linear_weight(
                mat,
                profile=layer_prof,
                rht=rht,
                n_starts=n_starts,
                apply_rht=apply_rht,
                calibrate=calibrate_unit,
            )
            export_tensors[f"{prefix}.q_data"] = RawTensor.from_u8_bytes(res["q_data"], res["q_data_shape"])
            export_tensors[f"{prefix}.s_row_eff"] = RawTensor.from_f32_list(res["s_row_eff"], (shape[0],))
        layers_meta[prefix] = build_layer_manifest_entry(prefix, shape, layer_prof)
        sqnr_values.append(res["sqnr_db"])
        n_linear += 1
        if not quiet:
            print(
                f"  [linear] {prefix:48s} shape={str(list(shape)):14s} "
                f"profile={layer_prof.name} sqnr={res['sqnr_db']:.2f} dB"
            )

    for name, tensor in all_items:
        if use_torch and isinstance(tensor, torch.Tensor):
            shape = tuple(int(d) for d in tensor.shape)
        elif isinstance(tensor, RawTensor):
            shape = tensor.shape
        else:
            shape = tuple(int(d) for d in tensor.shape)

        is_vis = _is_vision_linear_name(name) and len(shape) == 2 and not _is_skipped(name, skip_list)
        is_lm = _is_embed_weight(name) and ("lm_head" in name or "embed_out" in name) and len(shape) == 2 and not _is_skipped(name, skip_list)

        if is_vis and allocation_plan is None:
            prefix = name[:-7]
            if eff_vision_dtype == "keep":
                export_tensors[name] = tensor
                n_kept += 1
                continue
            if eff_vision_dtype in PROFILES and (shape[0] % 64 == 0 and shape[1] % 64 == 0):
                _encode_trellis_tensor(prefix, tensor, shape, get_profile(eff_vision_dtype))
                continue
            q_i8, scale_f32, _ = quantize_per_row_symmetric_int8(tensor)
            export_tensors[f"{prefix}.weight_i8"] = q_i8
            export_tensors[f"{prefix}.scale_f32"] = scale_f32
            layers_meta[prefix] = build_layer_manifest_entry(prefix, shape, INT8_PER_ROW_RATE)
            n_int8_linear += 1
            if not quiet:
                print(f"  [vis-i8] {prefix:48s} shape={str(list(shape)):14s} dtype=int8_per_row")
            continue

        if is_lm:
            prefix = name[:-7]
            if eff_lm_head_dtype in PROFILES and (shape[0] % 64 == 0 and shape[1] % 64 == 0):
                _encode_trellis_tensor(prefix, tensor, shape, get_profile(eff_lm_head_dtype))
                continue
            if eff_lm_head_dtype == INT8_PER_ROW_RATE or (eff_lm_head_dtype in PROFILES):
                q_i8, scale_f32, _ = quantize_per_row_symmetric_int8(tensor)
                export_tensors[f"{prefix}.weight_i8"] = q_i8
                export_tensors[f"{prefix}.scale_f32"] = scale_f32
                embed_meta[prefix] = {"dtype": "int8_per_row", "shape": list(shape)}
                n_embed += 1
                if not quiet:
                    print(f"  [lmhead] {prefix:48s} shape={str(list(shape)):14s} dtype=int8_per_row")
                continue
            export_tensors[name] = tensor
            n_kept += 1
            continue

        if _is_eligible_linear_weight(name, shape, apply_rht=apply_rht, skip_patterns=skip_list):
            prefix = name[:-7]
            role = classify_tensor_role(prefix)
            if _is_skipped(prefix, int8_list) or _is_skipped(name, int8_list):
                rate_str = INT8_PER_ROW_RATE
            elif allocation_plan is not None or target_size is not None:
                rate_str = per_tensor_profiles.get(prefix, per_tensor_profiles.get(name, prof.name))
            elif has_moe and role != "routed_expert" and dense_dtype in ("auto", INT8_PER_ROW_RATE):
                rate_str = INT8_PER_ROW_RATE
            elif ultra_compact_enabled and _is_kv_proj_name(prefix):
                rate_str = INT8_PER_ROW_RATE
            else:
                rate_str = per_tensor_profiles.get(prefix, per_tensor_profiles.get(name, prof.name))

            if rate_str == INT8_PER_ROW_RATE:
                q_i8, scale_f32, _ = quantize_per_row_symmetric_int8(tensor)
                export_tensors[f"{prefix}.weight_i8"] = q_i8
                export_tensors[f"{prefix}.scale_f32"] = scale_f32
                layers_meta[prefix] = build_layer_manifest_entry(prefix, shape, INT8_PER_ROW_RATE)
                n_int8_linear += 1
                if not quiet:
                    print(f"  [int8  ] {prefix:48s} shape={str(list(shape)):14s} dtype=int8_per_row")
                continue

            _encode_trellis_tensor(prefix, tensor, shape, get_profile(rate_str))
        elif _is_embed_weight(name) and embed_dtype == "int8_per_row" and len(shape) == 2 and not _is_skipped(name, skip_list):
            prefix = name[:-7]
            q_i8, scale_f32, _ = quantize_per_row_symmetric_int8(tensor)
            export_tensors[f"{prefix}.weight_i8"] = q_i8
            export_tensors[f"{prefix}.scale_f32"] = scale_f32
            embed_meta[prefix] = {"dtype": "int8_per_row", "shape": list(shape)}
            n_embed += 1
            if not quiet:
                print(f"  [embed ] {prefix:48s} shape={str(list(shape)):14s} dtype=int8_per_row")
        else:
            export_tensors[name] = tensor
            n_kept += 1

    max_shard_bytes = int(max_shard_gb * (1024 ** 3))
    shard_infos, total_bytes = write_sharded_aligned_safetensors(
        export_tensors,
        out_path,
        metadata={
            "format": "s4x-rpq-v1.1",
            "profile": prof.name,
            "alignment_bytes": "256",
        },
        max_shard_bytes=max_shard_bytes,
        align_bytes=256,
    )

    extra_manifest: Dict[str, Any] = {}
    if embed_meta:
        extra_manifest["embeddings"] = embed_meta
    if alloc_meta:
        extra_manifest["allocation"] = alloc_meta
    rec_dense = INT8_PER_ROW_RATE if n_int8_linear > 0 else None
    manifest = build_manifest(
        layers=layers_meta,
        profile=prof,
        source_model=str(model_arg),
        act_mode=act_mode,
        embed_dtype=embed_dtype,
        dense_dtype=rec_dense,
        alignment_bytes=256,
        extra=extra_manifest,
    )
    write_manifest(manifest, out_path / "s4x_manifest.json")

    for fname in AUX_CONFIG_FILES:
        src_f = model_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_path / fname)

    update_config_json(
        src_config_path=model_dir / "config.json",
        dst_config_path=out_path / "config.json",
        profile=prof,
        act_mode=act_mode,
        embed_dtype=embed_dtype,
        dense_dtype=rec_dense,
        manifest_file="s4x_manifest.json",
    )

    elapsed = time.time() - t0
    mean_sqnr = (sum(sqnr_values) / len(sqnr_values)) if sqnr_values else 0.0
    summary = {
        "output_dir": str(out_path),
        "profile": prof.name,
        "device": resolved_device,
        "n_linear_quantized": n_linear,
        "n_int8_linear_quantized": n_int8_linear,
        "n_embed_quantized": n_embed,
        "n_tensors_kept": n_kept,
        "mean_sqnr_db": round(mean_sqnr, 3),
        "total_weight_bytes": total_bytes,
        "n_shards": len(shard_infos),
        "elapsed_sec": round(elapsed, 3),
    }
    if not quiet:
        print(
            f"[DONE] Exported {n_linear} trellis + {n_int8_linear} INT8 linear layers + {n_embed} INT8 embeddings "
            f"({n_kept} verbatim tensors) to {out_path} in {elapsed:.2f}s "
            f"(mean SQNR={mean_sqnr:.2f} dB, shards={len(shard_infos)})"
        )
    return summary


# ==============================================================================
# 2. Subcommand Implementations (plan / status / verify)
# ==============================================================================

def run_plan_command(args: argparse.Namespace) -> int:
    model_dir = _resolve_model_dir(args.model)
    skip_list = [s.strip() for s in args.skip_modules.split(",") if s.strip()]
    int8_list = [s.strip() for s in args.int8_modules.split(",") if s.strip()]
    apply_rht = not args.no_rht

    headers = _read_safetensors_headers_only(model_dir)
    alloc_items: List[TensorAllocationItem] = []
    fixed_bytes = 0
    for name, _dtype, shape, nb in headers:
        is_3d_exp = len(shape) == 3 and (
            int(shape[1]) % STRIP_ROWS == 0
            and int(shape[2]) % STRIP_COLS == 0
            and (not apply_rht or (int(shape[1]) % 64 == 0 and int(shape[2]) % 64 == 0))
            and not _is_skipped(name, skip_list)
        )
        if _is_eligible_linear_weight(name, shape, apply_rht=apply_rht, skip_patterns=skip_list):
            pref = name[:-7]
            locked = INT8_PER_ROW_RATE if _is_skipped(pref, int8_list) else None
            alloc_items.append(TensorAllocationItem(name=pref, shape=shape, locked_profile=locked))
        elif is_3d_exp:
            pref = name[:-7] if name.endswith(".weight") else name
            locked = INT8_PER_ROW_RATE if _is_skipped(pref, int8_list) else None
            alloc_items.append(TensorAllocationItem(name=pref, shape=shape, role="routed_expert", locked_profile=locked))
        elif _is_embed_weight(name) and args.embed_dtype == "int8_per_row" and len(shape) == 2 and not _is_skipped(name, skip_list):
            fixed_bytes += shape[0] * shape[1] + shape[0] * 4
        else:
            fixed_bytes += nb

    target_bytes = parse_target_size(args.target_size)
    quant_budget = max(0, target_bytes - fixed_bytes)
    if args.strategy == "simple":
        alloc, meta = build_simple_allocation(alloc_items, quant_budget)
    else:
        eff_dense = INT8_PER_ROW_RATE if args.dense_dtype == "auto" else args.dense_dtype
        alloc, meta = build_aplus_allocation(
            alloc_items,
            quant_budget,
            dense_profile=eff_dense,
            protect_boundary_layers=args.protect_boundary_layers,
        )
    meta["target_total_bytes"] = int(target_bytes)
    meta["fixed_non_quant_bytes"] = int(fixed_bytes)
    meta["projected_total_bytes"] = int(fixed_bytes + meta["allocated_quant_bytes"])

    out_p = save_allocation_plan(args.output, alloc, metadata=meta)
    print(
        f"[PLAN] Saved {args.strategy} allocation plan -> {out_p}\n"
        f"  Target total : {format_gib(target_bytes)} (fixed non-quant: {format_gib(fixed_bytes)})\n"
        f"  Projected    : {format_gib(meta['projected_total_bytes'])} (quant: {format_gib(meta['allocated_quant_bytes'])})\n"
        f"  Dense dtype  : {meta.get('dense_profile', 'n/a')}\n"
        f"  Rate counts  : {meta['rate_counts']}"
    )
    return 0


def run_status_command(args: argparse.Namespace) -> int:
    target = Path(args.path)
    ckpt_dir = target if (target / "latest.json").exists() else (target / DEFAULT_CKPT_SUBDIR)
    mgr = XQCheckpointManager(ckpt_dir)
    info = mgr.inspect()
    if info is None:
        print(f"[STATUS] No active rolling X_q checkpoint found under {target}")
        return 1
    if not info.get("valid", False):
        print(f"[STATUS] Invalid X_q checkpoint at {ckpt_dir}: {info.get('error', 'missing payload')}")
        return 1

    done = int(info.get("next_layer_idx", 0))
    total = int(info.get("num_layers", 0))
    xq_mb = int(info.get("xq_disk_bytes", info.get("xq_bytes", 0))) / (1024 ** 2)
    reports = info.get("layer_reports", [])
    sqnrs = [r["mean_sqnr_db"] for r in reports if r.get("n_trellis", 0) > 0]
    sqnr_str = f"{sum(sqnrs)/len(sqnrs):.2f} dB" if sqnrs else "n/a"

    print(
        f"[STATUS] Rolling X_q Checkpoint: {ckpt_dir}\n"
        f"  Model        : {info.get('model_id')}\n"
        f"  Progress     : {done}/{total} layers completed (next_layer_idx={done})\n"
        f"  X_q payload  : {info.get('xq_file')} ({xq_mb:.2f} MiB, sha256={str(info.get('xq_sha256', ''))[:16]}...)\n"
        f"  Mean SQNR    : {sqnr_str}\n"
        f"  Updated UTC  : {info.get('updated_at_utc')}\n"
        f"  Resume cmd   : s4x-quant quantize --model {info.get('model_id')} --output {target}"
    )
    return 0


def run_verify_command(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    st_files = _discover_safetensors_files(ckpt_dir)
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")

    total_tensors = 0
    total_bytes = 0
    for fp in st_files:
        info = verify_aligned_safetensors(fp, align_bytes=256)
        total_tensors += int(info["n_tensors"])
        total_bytes += int(info["size_bytes"])
        print(
            f"  [OK] {fp.name:36s} | {info['size_bytes']/(1024**2):8.2f} MiB | "
            f"tensors={info['n_tensors']:4d} | base_off={info['base_offset']} (256 B aligned)"
        )

    manifest_p = ckpt_dir / "s4x_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing s4x_manifest.json in {ckpt_dir}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert manifest.get("format") == "s4x-rpq-v1.1", f"Unexpected manifest format: {manifest.get('format')}"

    layers = manifest.get("layers", {})
    counts: Dict[str, int] = {}
    for meta in layers.values():
        p = str(meta.get("profile", meta.get("dtype", "unknown")))
        counts[p] = counts.get(p, 0) + 1

    cfg_p = ckpt_dir / "config.json"
    qmethod = "n/a"
    if cfg_p.is_file():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        qmethod = cfg.get("quantization_config", {}).get("quant_method", "missing")
        assert qmethod == "s4x_rpq", f"config.json quant_method={qmethod!r} != 's4x_rpq'"

    print(
        f"[VERIFY PASS] {ckpt_dir}\n"
        f"  Shards       : {len(st_files)} ({total_bytes/(1024**3):.3f} GiB, {total_tensors} tensors, all 256 B aligned)\n"
        f"  Manifest     : s4x-rpq-v1.1 | quant_method={qmethod} | dense_dtype={manifest.get('dense_dtype', 'n/a')}\n"
        f"  Layer counts : {counts}"
    )
    return 0


# ==============================================================================
# 3. Argument Parser & Entrypoint
# ==============================================================================

def _add_quantize_arguments(parser: argparse.ArgumentParser, default_mode: str = "sequential") -> None:
    parser.add_argument("--model", required=True, help="Local checkpoint directory or HuggingFace model ID.")
    parser.add_argument("--output", required=True, help="Output directory for quantized checkpoint.")
    parser.add_argument(
        "--mode",
        default=default_mode,
        choices=["sequential", "weight-only"],
        help=(
            "Quantization mode: 'sequential' runs layer-by-layer Sequential X_q + Routed-H PTQ with "
            "always-on rolling X_q checkpointing & auto-resume; 'weight-only' quantizes weights directly "
            "without calibration (default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--profile",
        default="rpq_3p0",
        choices=sorted(PROFILES.keys()),
        help="Normative S4X-RPQ v1.1 bitrate profile (default: rpq_3p0).",
    )
    parser.add_argument(
        "--dense-dtype",
        default="auto",
        choices=["auto", INT8_PER_ROW_RATE, "rpq_4p0", "rpq_3p5", "rpq_3p0", "rpq_2p5", "profile"],
        help=(
            "Precision for critical dense trunk (attention / shared_expert / MTP in MoE models). "
            "'auto' follows updated S4X Standard (A+): int8_per_row on MoE dense trunk, --profile on dense-only models "
            "(default: auto)."
        ),
    )
    parser.add_argument(
        "--int8-modules",
        default="",
        help="Comma-separated substring patterns of linear modules to preserve at per-row symmetric INT8 (weight_i8 + scale_f32).",
    )
    parser.add_argument(
        "--protect-boundary-layers",
        action="store_true",
        help="For dense-only models, preserve first and last transformer layers at int8_per_row.",
    )
    parser.add_argument(
        "--act-mode",
        default="a8_b128",
        choices=["a8_b128", "a8_tok"],
        help="Runtime activation quantization mode recorded in manifest/config (default: a8_b128).",
    )
    parser.add_argument(
        "--embed-dtype",
        default="int8_per_row",
        choices=["int8_per_row", "keep"],
        help="Input embedding storage mode (default: int8_per_row).",
    )
    parser.add_argument(
        "--lm-head-dtype",
        default="auto",
        choices=["auto", "keep", INT8_PER_ROW_RATE, *sorted(PROFILES.keys())],
        help=(
            "Output lm_head storage mode: 'auto' uses 'rpq_3p0' when 2.5 bpw Ultra-Compact is active "
            "(fallback int8_per_row if shape not div64) and follows --embed-dtype otherwise; "
            "or explicitly set 'keep', 'int8_per_row', or any S4X trellis profile."
        ),
    )
    parser.add_argument(
        "--vision-dtype",
        default="auto",
        choices=["auto", "keep", INT8_PER_ROW_RATE, *sorted(PROFILES.keys())],
        help=(
            "Vision tower linear weight storage mode for VLMs: 'auto' uses 'rpq_2p5' when 2.5 bpw Ultra-Compact "
            "is active (non-div64 weights fall back to int8_per_row) and 'keep' otherwise."
        ),
    )
    parser.add_argument(
        "--ultra-compact",
        default="auto",
        choices=["auto", "on", "off"],
        help=(
            "S4X 2.5 bpw Ultra-Compact preset (decoder k/v_proj=int8_per_row, lm_head=rpq_3p0, "
            "vision_tower=rpq_2p5, embed_tokens=int8_per_row, MoE trunk=int8_per_row). "
            "'auto' enables automatically when --profile rpq_2p5 (default: auto)."
        ),
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Execution device: auto, cpu, cuda, cuda:0, etc. (default: auto).",
    )
    parser.add_argument(
        "--n-starts",
        type=int,
        default=2,
        help="Number of tail-biting Viterbi seed starts in [1, 4] (default: 2).",
    )
    parser.add_argument(
        "--calibrate-unit",
        action="store_true",
        help="Run per-layer unit grid search instead of profile default unit.",
    )
    parser.add_argument(
        "--no-rht",
        action="store_true",
        help="Disable two-sided RHT-128 rotation (not recommended for production checkpoints).",
    )
    parser.add_argument(
        "--ddfse-taps",
        type=int,
        default=0,
        choices=[0, 16, 32, 60],
        help="Optional DDFSE causal intra-strip feedback taps (default: 0, legacy bit-exact).",
    )
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        default=4.5,
        help="Maximum safetensors shard size in GiB (default: 4.5).",
    )
    parser.add_argument(
        "--skip-modules",
        default="",
        help="Comma-separated substring patterns of module names to keep unquantized.",
    )
    parser.add_argument(
        "--target-size",
        default=None,
        help="Optional target checkpoint weight size (e.g. '12.77GiB', '14GB') for mixed-rate allocation.",
    )
    parser.add_argument(
        "--alloc-strategy",
        default="aplus",
        choices=["aplus", "simple"],
        help="Allocation strategy used with --target-size (default: aplus).",
    )
    parser.add_argument(
        "--allocation-plan",
        default=None,
        help="Optional JSON allocation plan mapping tensor prefixes to normative profiles or int8_per_row.",
    )

    # Sequential X_q + Routed-H + Resume options
    seq_grp = parser.add_argument_group("Sequential X_q PTQ & Rolling Resume Options")
    seq_grp.add_argument(
        "--calib-data",
        default=None,
        help=(
            "Calibration data source for sequential mode: 'wikitext', 'synthetic', "
            "path to .txt/.jsonl/.json/.pt, or HF dataset spec 'name[:config[:split]]' "
            "(default: wikitext in sequential mode)."
        ),
    )
    seq_grp.add_argument("--n-seqs", type=int, default=128, help="Number of calibration sequences (default: 128).")
    seq_grp.add_argument("--seq-len", type=int, default=2048, help="Calibration sequence length (default: 2048).")
    seq_grp.add_argument("--calib-batch-size", type=int, default=1, help="Forward micro-batch size (default: 1).")
    seq_grp.add_argument("--dense-damp", type=float, default=0.05, help="Cholesky damping for dense layers (default: 0.05).")
    seq_grp.add_argument("--expert-damp", type=float, default=0.3, help="Cholesky damping for routed MoE experts (default: 0.3).")
    seq_grp.add_argument("--fallback-damp", type=float, default=1.0, help="Fallback damping on singularity/guardrail (default: 1.0).")
    seq_grp.add_argument(
        "--cholesky-precision",
        default="fp64",
        choices=["fp64", "fp32"],
        help="Cholesky precision ('fp32' uses GPU FP32 with automatic FP64 fallback for Blackwell/consumer GPUs; default: fp64).",
    )
    seq_grp.add_argument("--chunk-experts", type=int, default=32, help="Expert batch chunk size for 3D MoE LDLQ (default: 32).")
    seq_grp.add_argument(
        "--low-memory",
        action="store_true",
        help=(
            "Enable exact 0-bit-parity low-memory mode (VRAM < 12 GB, RAM < 32 GB for 30B-70B+): "
            "Disk-Streaming meta loader + NVMe-backed X_q + shared CPU FP64 Hessian + CPU FP64 Cholesky + "
            "row-chunked/column-strip streaming LDLQ."
        ),
    )
    seq_grp.add_argument(
        "--row-chunk",
        type=int,
        default=1024,
        help="Output rows per GPU chunk in --low-memory LDLQ/Viterbi mode (multiple of 128; default: 1024).",
    )
    seq_grp.add_argument(
        "--disk-streaming",
        action="store_true",
        help="Load model skeleton on meta device and stream 1 layer at a time from .safetensors (auto-enabled by --low-memory).",
    )
    seq_grp.add_argument(
        "--nvme-xq",
        action="store_true",
        help="Store Sequential X_q activations in double-buffered NVMe binary files instead of RAM (auto-enabled by --low-memory).",
    )
    seq_grp.add_argument(
        "--xq-dir",
        default=None,
        help=f"Directory for rolling X_q checkpoints (default: <output>/{DEFAULT_CKPT_SUBDIR}).",
    )
    seq_grp.add_argument(
        "--xq-dtype",
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Dtype for stored X_q activations on disk (default: bf16).",
    )
    seq_grp.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore and overwrite any existing rolling X_q checkpoint instead of auto-resuming.",
    )
    seq_grp.add_argument(
        "--force-resume",
        action="store_true",
        help="Resume from existing rolling X_q checkpoint even if config fingerprint differs.",
    )
    seq_grp.add_argument(
        "--keep-xq",
        action="store_true",
        help="Keep the final rolling X_q checkpoint directory on disk after completion (default: clean up on finish).",
    )
    seq_grp.add_argument(
        "--keep-all-xq",
        action="store_true",
        help="Retain every layer's X_q snapshot instead of rolling 1 latest layer (uses N_layers x X_q disk).",
    )
    seq_grp.add_argument(
        "--stop-after-layer",
        type=int,
        default=None,
        help="Pause cleanly after quantizing layer index N (with rolling X_q saved for later resume).",
    )
    seq_grp.add_argument(
        "--layers-path",
        default=None,
        help="Explicit dotted path to transformer ModuleList (e.g. 'model.layers' or 'transformer.h').",
    )
    seq_grp.add_argument(
        "--torch-dtype",
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
        help="Model loading dtype for transformers.AutoModelForCausalLM (default: auto).",
    )
    seq_grp.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to HuggingFace loaders.")
    seq_grp.add_argument("--push-to-hub", default=None, help="Optional HuggingFace Hub repo ID to upload the finished checkpoint.")
    seq_grp.add_argument("--private", action="store_true", help="Create private Hub repo when using --push-to-hub.")
    seq_grp.add_argument("--hf-token", default=None, help="Optional HuggingFace token (defaults to HF_TOKEN / cached login).")


def build_arg_parser(legacy_flat: bool = False) -> argparse.ArgumentParser:
    if legacy_flat:
        parser = argparse.ArgumentParser(
            prog="s4x-quant",
            description="Quantize a HuggingFace Transformer checkpoint to 256 B-aligned S4X-RPQ v1.1.",
        )
        _add_quantize_arguments(parser, default_mode="weight-only")
        return parser

    parser = argparse.ArgumentParser(
        prog="s4x-quant",
        description="S4X-RPQ v1.1 Unified Quantizer CLI (Sequential X_q + Routed-H + A+ int8_per_row + Rolling Resume).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_q = sub.add_parser(
        "quantize",
        help="Quantize a HuggingFace Dense or MoE model (default: Sequential X_q + rolling X_q resume).",
    )
    _add_quantize_arguments(p_q, default_mode="sequential")

    p_plan = sub.add_parser(
        "plan",
        help="Generate an S4X Standard (A+) or simple mixed-rate allocation plan JSON without loading weights.",
    )
    p_plan.add_argument("--model", required=True, help="Local checkpoint directory or HuggingFace model ID.")
    p_plan.add_argument("--target-size", required=True, help="Target checkpoint size (e.g. '12.77GiB', '14GB').")
    p_plan.add_argument("--output", required=True, help="Output path for allocation plan JSON.")
    p_plan.add_argument("--strategy", default="aplus", choices=["aplus", "simple"], help="Allocation strategy (default: aplus).")
    p_plan.add_argument(
        "--dense-dtype",
        default="auto",
        choices=["auto", INT8_PER_ROW_RATE, "rpq_4p0"],
        help="Critical dense trunk rate in A+ strategy (default: auto -> int8_per_row).",
    )
    p_plan.add_argument("--embed-dtype", default="int8_per_row", choices=["int8_per_row", "keep"])
    p_plan.add_argument("--skip-modules", default="")
    p_plan.add_argument("--int8-modules", default="")
    p_plan.add_argument("--protect-boundary-layers", action="store_true")
    p_plan.add_argument("--no-rht", action="store_true")

    p_st = sub.add_parser("status", help="Inspect an active or retained rolling X_q checkpoint.")
    p_st.add_argument("path", help="Quantization output directory or X_q checkpoint directory.")

    p_ver = sub.add_parser("verify", help="Verify 256 B safetensors alignment, manifest, and config.json.")
    p_ver.add_argument("checkpoint", help="Quantized S4X checkpoint directory.")

    return parser


def _dispatch_quantize(args: argparse.Namespace) -> int:
    skip_list = [s for s in args.skip_modules.split(",") if s.strip()]
    int8_list = [s for s in args.int8_modules.split(",") if s.strip()]

    eff_mode = args.mode
    if eff_mode == "weight-only" and args.calib_data is not None:
        eff_mode = "sequential"

    if eff_mode == "sequential":
        from hf_sequential import quantize_hf_sequential_xq  # noqa: E402

        quantize_hf_sequential_xq(
            model_arg=args.model,
            output_dir=args.output,
            profile=args.profile,
            dense_dtype=args.dense_dtype,
            act_mode=args.act_mode,
            embed_dtype=args.embed_dtype,
            lm_head_dtype=args.lm_head_dtype,
            vision_dtype=args.vision_dtype,
            ultra_compact=args.ultra_compact,
            device=args.device,
            n_starts=args.n_starts,
            calibrate_unit=args.calibrate_unit,
            apply_rht=not args.no_rht,
            ddfse_taps=args.ddfse_taps,
            dense_damp=args.dense_damp,
            expert_damp=args.expert_damp,
            fallback_damp=args.fallback_damp,
            cholesky_precision=args.cholesky_precision,
            chunk_experts=args.chunk_experts,
            low_memory=args.low_memory,
            row_chunk=args.row_chunk,
            disk_streaming=args.disk_streaming,
            nvme_xq=args.nvme_xq,
            calib_data=(args.calib_data or "wikitext"),
            n_seqs=args.n_seqs,
            seq_len=args.seq_len,
            calib_batch_size=args.calib_batch_size,
            xq_dtype=args.xq_dtype,
            xq_dir=args.xq_dir,
            resume=not args.no_resume,
            force_resume=args.force_resume,
            keep_xq=args.keep_xq,
            keep_all_xq=args.keep_all_xq,
            max_shard_gb=args.max_shard_gb,
            skip_modules=skip_list,
            int8_modules=int8_list,
            protect_boundary_layers=args.protect_boundary_layers,
            target_size=args.target_size,
            allocation_plan=args.allocation_plan,
            alloc_strategy=args.alloc_strategy,
            layers_path=args.layers_path,
            torch_dtype=args.torch_dtype,
            trust_remote_code=args.trust_remote_code,
            push_to_hub=args.push_to_hub,
            private_hub=args.private,
            hf_token=args.hf_token,
            stop_after_layer=args.stop_after_layer,
        )
        return 0

    quantize_checkpoint(
        model_arg=args.model,
        output_dir=args.output,
        profile=args.profile,
        act_mode=args.act_mode,
        embed_dtype=args.embed_dtype,
        lm_head_dtype=args.lm_head_dtype,
        vision_dtype=args.vision_dtype,
        ultra_compact=args.ultra_compact,
        dense_dtype=args.dense_dtype,
        device=args.device,
        n_starts=args.n_starts,
        calibrate_unit=args.calibrate_unit,
        apply_rht=not args.no_rht,
        max_shard_gb=args.max_shard_gb,
        skip_modules=skip_list,
        int8_modules=int8_list,
        protect_boundary_layers=args.protect_boundary_layers,
        target_size=args.target_size,
        allocation_plan=args.allocation_plan,
        alloc_strategy=args.alloc_strategy,
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Support backward-compatible direct flags (e.g. `s4x-quant --model ... --output ...`)
    if raw_argv and raw_argv[0] not in _SUBCOMMANDS and raw_argv[0] not in ("-h", "--help"):
        parser = build_arg_parser(legacy_flat=True)
        args = parser.parse_args(raw_argv)
        return _dispatch_quantize(args)

    parser = build_arg_parser(legacy_flat=False)
    args = parser.parse_args(raw_argv)
    if args.command == "quantize":
        return _dispatch_quantize(args)
    if args.command == "plan":
        return run_plan_command(args)
    if args.command == "status":
        return run_status_command(args)
    if args.command == "verify":
        return run_verify_command(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
