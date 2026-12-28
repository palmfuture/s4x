#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
S4X-RPQ v1.1 Checkpoint Quantizer CLI.

Example:
  python3 quantizer/cli.py \
      --model /path/to/hf-checkpoint \
      --output /path/to/output-s4x \
      --profile rpq_3p0 \
      --act-mode a8_b128 \
      --embed-dtype int8_per_row \
      --device auto
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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
    write_manifest,
    write_sharded_aligned_safetensors,
)
from auto_alloc import (  # noqa: E402
    TensorAllocationItem,
    build_simple_allocation,
    load_allocation_plan,
    parse_target_size,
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
    found = sorted(model_dir.glob("*.safetensors"))
    return found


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


def _is_skipped(name: str, skip_patterns: List[str]) -> bool:
    return any(pat and (pat in name) for pat in skip_patterns)


def _is_eligible_linear_weight(name: str, shape: Tuple[int, ...], apply_rht: bool, skip_patterns: List[str]) -> bool:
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

    # Fallback: PyTorch / HuggingFace transformers loader for non-safetensors (.bin) checkpoints
    if torch is not None:
        from transformers import AutoModelForCausalLM  # type: ignore

        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype="auto")
        for key, param in model.state_dict().items():
            items.append((key, param.detach().cpu()))
        return items

    raise FileNotFoundError(f"No .safetensors files found in {model_dir}")


def quantize_checkpoint(
    model_arg: str,
    output_dir: str,
    profile: str = "rpq_3p0",
    act_mode: str = "a8_b128",
    embed_dtype: str = "int8_per_row",
    device: str = "auto",
    n_starts: int = 2,
    calibrate_unit: bool = False,
    apply_rht: bool = True,
    max_shard_gb: float = 4.5,
    skip_modules: Optional[List[str]] = None,
    target_size: Optional[str] = None,
    allocation_plan: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Quantize a HuggingFace Transformer checkpoint layer-by-layer into 256 B-aligned S4X-RPQ v1.1."""
    t0 = time.time()
    prof = get_profile(profile)
    resolved_device = _resolve_device(device)
    model_dir = _resolve_model_dir(model_arg)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    skip_list = [s.strip() for s in (skip_modules or []) if s.strip()]

    use_torch = torch is not None
    rht = TwoSidedRHT(device=resolved_device)

    all_items = _iter_checkpoint_tensors(model_dir, use_torch=use_torch)

    # Optional per-tensor mixed-rate allocation across the 4 normative profiles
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
                alloc_items.append(TensorAllocationItem(name=name[:-7], shape=shape))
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
        per_tensor_profiles, alloc_meta = build_simple_allocation(alloc_items, quant_budget)
        alloc_meta["target_total_bytes"] = int(target_bytes)
        alloc_meta["fixed_non_quant_bytes"] = int(fixed_bytes)

    export_tensors: Dict[str, Any] = {}
    layers_meta: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    embed_meta: Dict[str, Dict[str, Any]] = {}
    sqnr_values: List[float] = []
    n_linear = 0
    n_embed = 0
    n_kept = 0

    for name, tensor in all_items:
        if use_torch and isinstance(tensor, torch.Tensor):
            shape = tuple(int(d) for d in tensor.shape)
        elif isinstance(tensor, RawTensor):
            shape = tensor.shape
        else:
            shape = tuple(int(d) for d in tensor.shape)

        if _is_eligible_linear_weight(name, shape, apply_rht=apply_rht, skip_patterns=skip_list):
            prefix = name[:-7]
            layer_prof = get_profile(per_tensor_profiles.get(prefix, per_tensor_profiles.get(name, prof.name)))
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
    manifest = build_manifest(
        layers=layers_meta,
        profile=prof,
        source_model=str(model_arg),
        act_mode=act_mode,
        embed_dtype=embed_dtype,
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
        manifest_file="s4x_manifest.json",
    )

    elapsed = time.time() - t0
    mean_sqnr = (sum(sqnr_values) / len(sqnr_values)) if sqnr_values else 0.0
    summary = {
        "output_dir": str(out_path),
        "profile": prof.name,
        "device": resolved_device,
        "n_linear_quantized": n_linear,
        "n_embed_quantized": n_embed,
        "n_tensors_kept": n_kept,
        "mean_sqnr_db": round(mean_sqnr, 3),
        "total_weight_bytes": total_bytes,
        "n_shards": len(shard_infos),
        "elapsed_sec": round(elapsed, 3),
    }
    if not quiet:
        print(
            f"[DONE] Exported {n_linear} linear layers + {n_embed} INT8 embeddings "
            f"({n_kept} verbatim tensors) to {out_path} in {elapsed:.2f}s "
            f"(mean SQNR={mean_sqnr:.2f} dB, shards={len(shard_infos)})"
        )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quantize a HuggingFace Transformer checkpoint to 256 B-aligned S4X-RPQ v1.1.",
    )
    parser.add_argument("--model", required=True, help="Local checkpoint directory or HuggingFace model ID.")
    parser.add_argument("--output", required=True, help="Output directory for quantized checkpoint.")
    parser.add_argument(
        "--profile",
        default="rpq_3p0",
        choices=sorted(PROFILES.keys()),
        help="Normative S4X-RPQ v1.1 bitrate profile (default: rpq_3p0).",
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
        help="Embedding/lm_head storage mode (default: int8_per_row).",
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
        help="Optional target checkpoint weight size (e.g. '12.77GiB', '14GB') for mixed-rate allocation across the 4 normative profiles.",
    )
    parser.add_argument(
        "--allocation-plan",
        default=None,
        help="Optional JSON allocation plan mapping tensor prefixes to normative profiles (rpq_2p5..rpq_4p0).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    skip_list = [s for s in args.skip_modules.split(",") if s.strip()]
    quantize_checkpoint(
        model_arg=args.model,
        output_dir=args.output,
        profile=args.profile,
        act_mode=args.act_mode,
        embed_dtype=args.embed_dtype,
        device=args.device,
        n_starts=args.n_starts,
        calibrate_unit=args.calibrate_unit,
        apply_rht=not args.no_rht,
        max_shard_gb=args.max_shard_gb,
        skip_modules=skip_list,
        target_size=args.target_size,
        allocation_plan=args.allocation_plan,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
