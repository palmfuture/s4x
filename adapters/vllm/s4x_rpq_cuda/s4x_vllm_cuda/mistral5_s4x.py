"""
S4X-RPQ v1.1 Mistral 5 (NemoChonk-Nano-95B-A7B) support for vLLM CUDA (sm_86).

Provides:
  1. S4XRPQMoEMethod(FusedMoEMethodBase):
       Calls torch.ops.s4x.fused_moe_v1p1 (6-stage zero-alloc CUDAGraph-safe
       sm_86 fused MoE kernel, CLAMPED_RELU2, 4D E_NT_KT_STRIP weights) with
       clean TP-sharded weight loaders for w1/w2 q_data & s_row_eff.
  2. Mistral 5 weight-mapping & quant-config injection hooks:
       - Injects S4XRPQConfig into Mistral5 linears constructed with
         quant_config=None (wqkv_gate, GDP o_proj, routed_expert_{down,up}_proj)
         ONLY when the resolved layer is present in s4x_manifest.json.
       - Maps consolidated S4X checkpoint names:
           tok_embeddings.{weight_i8,scale_f32} -> model.embed_tokens.*
           output.{weight_i8,scale_f32}         -> lm_head.*
           layers.N.experts.{w1,w2}.{q_data,s_row_eff}
             -> model.layers.{block}.mlp.experts.{w1,w2}_{q_data,s_row_eff}
           mtp_layers.N.experts.{w1,w2}.{q_data,s_row_eff}
             -> model.layers.{offset+N}.mlp.experts.{w1,w2}_{q_data,s_row_eff}
       - Guards prepare_mistral5_weights against S4X layers (no .weight attr).
  3. Ampere (sm_86) BF16 SparseAttnIndexer fallback (active ONLY when CUDA
     lacks DeepGEMM, i.e. capability < 90):
       - Forces BF16 indexer cache (head_dim=128, torch.bfloat16) and
         dsa_fp8_indexer=False on Mistral5Indexer.
       - Zero-sync Triton BF16 k_cache scatter (CUDAGraph-safe).
       - Zero-FLOP exact fast path when seq_len <= topk_tokens (2048).
       - Exact batched GPU ReLU-MQA scoring + top-k when seq_len > topk_tokens
         for both prefill chunks and decode (plain + MTP).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from . import init_s4x_cuda_tables, load_s4x_cuda_ops

_SUBLAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")

_M5_HOOKS_INSTALLED = False


# ---------------------------------------------------------------------------
# 1. S4X-RPQ v1.1 Fused MoE Method (sm_86)
# ---------------------------------------------------------------------------

class S4XRPQMoEMethod(FusedMoEMethodBase):
    """S4X-RPQ v1.1 Fused MoE Method calling torch.ops.s4x.fused_moe_v1p1 on sm_86."""

    def __init__(
        self,
        quant_config: Any,
        moe_config: FusedMoEConfig,
        profile_w1: str,
        profile_w2: str,
        use_output_rht: bool = True,
    ) -> None:
        super().__init__(moe_config)
        from .quant_config import PROFILE_META, make_rht_signs

        load_s4x_cuda_ops()
        init_s4x_cuda_tables()
        self.quant_config = quant_config
        self.profile_w1 = profile_w1
        self.profile_w2 = profile_w2
        m1 = PROFILE_META[profile_w1]
        m2 = PROFILE_META[profile_w2]
        self.rate_w1 = int(m1["rate_id"])
        self.rate_w2 = int(m2["rate_id"])
        self.strip_bytes_w1 = int(m1["strip_bytes"])
        self.strip_bytes_w2 = int(m2["strip_bytes"])
        self.act_mode_id = 0 if quant_config.act_mode == "a8_tok" else 1
        self.use_output_rht = bool(use_output_rht)
        self._make_rht_signs = make_rht_signs

        # Determine activation enum (0 = CLAMPED_RELU2, 1 = SWIGLU)
        act_name = str(getattr(moe_config.activation, "value", moe_config.activation)).lower()
        if "relu2" in act_name:
            self.moe_act_id = 0
        else:
            self.moe_act_id = 1
        self.clamp_scale = float(
            getattr(moe_config, "activation_clamped_relu2_limit", None) or 16.0
        )

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return FusedMoEQuantConfig.make()

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del params_dtype
        tp_rank = int(self.moe.tp_rank)
        tp_size = int(self.moe.tp_size)

        e_local = int(num_experts)
        k1 = int(hidden_size)
        n1_part = (
            int(intermediate_size_per_partition)
            if self.moe_act_id == 0
            else int(intermediate_size_per_partition) * 2
        )
        n2 = int(hidden_size)
        k2_part = int(intermediate_size_per_partition)

        if n1_part % 16 != 0 or k1 % 128 != 0 or n2 % 16 != 0 or k2_part % 128 != 0:
            raise ValueError(
                f"S4X-RPQ v1.1 MoE requires N%16==0 & K%128==0, got "
                f"W1=({n1_part},{k1}), W2=({n2},{k2_part})"
            )

        n1_tiles = n1_part // 16
        k1_tiles = k1 // 64
        n2_tiles = n2 // 16
        k2_tiles = k2_part // 64

        w1_q_data = Parameter(
            torch.empty((e_local, n1_tiles, k1_tiles, self.strip_bytes_w1), dtype=torch.uint8),
            requires_grad=False,
        )
        w1_s_row_eff = Parameter(
            torch.empty((e_local, n1_part), dtype=torch.float32),
            requires_grad=False,
        )
        w2_q_data = Parameter(
            torch.empty((e_local, n2_tiles, k2_tiles, self.strip_bytes_w2), dtype=torch.uint8),
            requires_grad=False,
        )
        w2_s_row_eff = Parameter(
            torch.empty((e_local, n2), dtype=torch.float32),
            requires_grad=False,
        )

        # Clean TP-sharded weight loaders (no EP assumed; EP slice supported if ep_size > 1)
        ep_rank = int(getattr(self.moe, "ep_rank", 0))
        e_start = ep_rank * e_local
        e_end = e_start + e_local

        def _load_w1_q(param: Parameter, loaded: torch.Tensor, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            sl = loaded[e_start:e_end, tp_rank * n1_tiles : (tp_rank + 1) * n1_tiles, :, :]
            param.data.copy_(sl)

        def _load_w1_s(param: Parameter, loaded: torch.Tensor, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            sl = loaded[e_start:e_end, tp_rank * n1_part : (tp_rank + 1) * n1_part]
            param.data.copy_(sl)

        def _load_w2_q(param: Parameter, loaded: torch.Tensor, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            sl = loaded[e_start:e_end, :, tp_rank * k2_tiles : (tp_rank + 1) * k2_tiles, :]
            param.data.copy_(sl)

        def _load_w2_s(param: Parameter, loaded: torch.Tensor, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            sl = loaded[e_start:e_end, :]
            param.data.copy_(sl)

        # Preserve any non-conflicting extra_weight_attrs except default weight_loader
        base_attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}
        set_weight_attrs(w1_q_data, {**base_attrs, "weight_loader": _load_w1_q})
        set_weight_attrs(w1_s_row_eff, {**base_attrs, "weight_loader": _load_w1_s})
        set_weight_attrs(w2_q_data, {**base_attrs, "weight_loader": _load_w2_q})
        set_weight_attrs(w2_s_row_eff, {**base_attrs, "weight_loader": _load_w2_s})

        layer.register_parameter("w1_q_data", w1_q_data)
        layer.register_parameter("w1_s_row_eff", w1_s_row_eff)
        layer.register_parameter("w2_q_data", w2_q_data)
        layer.register_parameter("w2_s_row_eff", w2_s_row_eff)

        layer.register_buffer(
            "sign_u128",
            self._make_rht_signs(self.quant_config.seed_u128, 128),
            persistent=False,
        )
        layer.register_buffer(
            "sign_v128",
            self._make_rht_signs(self.quant_config.seed_v128, 128),
            persistent=False,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        # Sanitize CUDA-graph / padding tokens (where router emits topk_ids == -1)
        valid = topk_ids >= 0
        safe_ids = torch.where(valid, topk_ids, 0).to(torch.int32)
        safe_weights = torch.where(valid, topk_weights, 0.0).to(torch.float32)

        sv_w2 = layer.sign_v128 if self.use_output_rht else None
        return torch.ops.s4x.fused_moe_v1p1(
            x,
            safe_ids,
            safe_weights,
            layer.w1_q_data,
            layer.w1_s_row_eff,
            layer.w2_q_data,
            layer.w2_s_row_eff,
            layer.sign_u128,
            layer.sign_v128,
            layer.sign_u128,
            sv_w2,
            self.rate_w1,
            self.rate_w2,
            self.act_mode_id,
            self.moe_act_id,
            self.clamp_scale,
        )


# ---------------------------------------------------------------------------
# 2. Mistral 5 Manifest Alias Resolution & Weight Mapping Helpers
# ---------------------------------------------------------------------------

def build_mistral5_manifest_aliases(
    manifest_layers: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    """
    Map consolidated Mistral 5 manifest layer keys (layers.N.* / mtp_layers.N.*)
    to vLLM block-indexed prefixes (model.layers.{block}.*), including fused
    projection aliases (wqkv_gate, qkv_proj) and routed experts (w1, w2).
    """
    linear_aliases: dict[str, dict[str, Any]] = {}
    moe_aliases: dict[str, dict[str, dict[str, Any]]] = {}

    if not any(k.startswith(("layers.", "mtp_layers.")) for k in manifest_layers):
        return linear_aliases, moe_aliases

    pattern: str | None = None
    try:
        cfg = get_current_vllm_config()
        if cfg is not None and cfg.model_config is not None:
            hf_tc = getattr(cfg.model_config, "hf_text_config", None) or getattr(
                cfg.model_config, "hf_config", None
            )
            pattern = getattr(hf_tc, "hybrid_layer_pattern", None)
            if not pattern:
                model_path = getattr(cfg.model_config, "model", None)
                if model_path:
                    pjson = Path(str(model_path)) / "params.json"
                    if pjson.is_file():
                        pattern = json.loads(pjson.read_text()).get("hybrid_layer_pattern")
    except Exception:
        pass

    if not pattern:
        return linear_aliases, moe_aliases

    try:
        from vllm.models.mistral.mistral5.nvidia.model import (
            _map_mistral5_layer_subname,
            blocks_of_sublayers,
        )
    except Exception:
        return linear_aliases, moe_aliases

    sublayer_blocks = blocks_of_sublayers(pattern)
    layer_offset = (max(sublayer_blocks) + 1) if sublayer_blocks else 0

    def _register_mapped(vllm_prefix: str, info: dict[str, Any]) -> None:
        linear_aliases[vllm_prefix] = info
        # Also register fused projection aliases (wqkv_gate / qkv_proj)
        for suf in (".self_attn.wq", ".self_attn.wk", ".self_attn.wv", ".self_attn.wo_gate"):
            if vllm_prefix.endswith(suf):
                attn = vllm_prefix[: -len(suf)] + ".self_attn"
                linear_aliases.setdefault(f"{attn}.wqkv_gate", info)
                linear_aliases.setdefault(f"{attn}.qkv_proj", info)
                break
        # Register routed experts (w1 / w2)
        if vllm_prefix.endswith(".experts.w1"):
            exp_prefix = vllm_prefix[: -len(".w1")]
            moe_aliases.setdefault(exp_prefix, {})["w1"] = info
        elif vllm_prefix.endswith(".experts.w2"):
            exp_prefix = vllm_prefix[: -len(".w2")]
            moe_aliases.setdefault(exp_prefix, {})["w2"] = info

    for raw_key, info in manifest_layers.items():
        if not isinstance(info, dict):
            continue
        m = _SUBLAYER_RE.match(raw_key)
        if m is not None:
            sub_idx = int(m.group(1))
            if sub_idx < len(sublayer_blocks):
                blk = sublayer_blocks[sub_idx]
                mapped_rest = _map_mistral5_layer_subname(m.group(2) + ".weight").removesuffix(".weight")
                _register_mapped(f"model.layers.{blk}.{mapped_rest}", info)
            continue
        m_mtp = _MTP_LAYER_RE.match(raw_key)
        if m_mtp is not None:
            mtp_idx = int(m_mtp.group(1))
            mapped_rest = _map_mistral5_layer_subname(m_mtp.group(2) + ".weight").removesuffix(".weight")
            _register_mapped(f"model.layers.{layer_offset + mtp_idx}.{mapped_rest}", info)

    return linear_aliases, moe_aliases


# ---------------------------------------------------------------------------
# 3. Ampere (sm_86) BF16 SparseAttnIndexer (Zero-Sync, CUDAGraph-Safe)
# ---------------------------------------------------------------------------

@triton.jit
def _s4x_bf16_k_cache_scatter_kernel(
    k_ptr,
    cache_ptr,
    slot_ptr,
    k_stride_t,
    cache_stride_b,
    cache_stride_n,
    num_tokens,
    num_blocks,
    block_size,
    HEAD_DIM: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= num_tokens:
        return
    slot = tl.load(slot_ptr + tid).to(tl.int64)
    if slot < 0:
        return
    blk = slot // block_size
    off = slot % block_size
    if blk >= num_blocks:
        return
    offs = tl.arange(0, HEAD_DIM)
    vals = tl.load(k_ptr + tid * k_stride_t + offs)
    tl.store(cache_ptr + blk * cache_stride_b + off * cache_stride_n + offs, vals)


@triton.jit
def _s4x_bf16_k_cache_gather_kernel(
    cache_ptr,
    blk_ids_ptr,
    out_ptr,
    cache_stride_b,
    cache_stride_n,
    out_stride_t,
    num_blocks,
    block_size,
    seq_len,
    HEAD_DIM: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= seq_len:
        return
    page_idx = tid // block_size
    off = tid % block_size
    blk = tl.load(blk_ids_ptr + page_idx).to(tl.int64)
    offs = tl.arange(0, HEAD_DIM)
    if blk < 0 or blk >= num_blocks:
        vals = tl.zeros([HEAD_DIM], dtype=tl.float32)
    else:
        vals = tl.load(cache_ptr + blk * cache_stride_b + off * cache_stride_n + offs).to(tl.float32)
    tl.store(out_ptr + tid * out_stride_t + offs, vals)


@triton.jit
def _s4x_int8_k_cache_scatter_kernel(
    k_ptr,
    cache_ptr,
    slot_ptr,
    k_stride_t,
    cache_stride_b,
    cache_stride_n,
    num_tokens,
    num_blocks,
    block_size,
    HEAD_DIM: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= num_tokens:
        return
    slot = tl.load(slot_ptr + tid).to(tl.int64)
    if slot < 0:
        return
    blk = slot // block_size
    off = slot % block_size
    if blk >= num_blocks:
        return
    offs = tl.arange(0, HEAD_DIM)
    vals = tl.load(k_ptr + tid * k_stride_t + offs).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=0)
    scale = tl.maximum(amax / 127.0, 1e-8)
    q = tl.extra.cuda.libdevice.rint(vals / scale)
    q_i8 = tl.clamp(q, -127.0, 127.0).to(tl.int8)
    row_base = cache_ptr + blk * cache_stride_b + off * cache_stride_n
    tl.store(row_base + offs, q_i8.to(tl.uint8, bitcast=True))
    scale_ptr = (row_base + HEAD_DIM).to(tl.pointer_type(tl.float32))
    tl.store(scale_ptr, scale)


@triton.jit
def _s4x_int8_k_cache_gather_kernel(
    cache_ptr,
    blk_ids_ptr,
    out_ptr,
    cache_stride_b,
    cache_stride_n,
    out_stride_t,
    num_blocks,
    block_size,
    seq_len,
    HEAD_DIM: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= seq_len:
        return
    page_idx = tid // block_size
    off = tid % block_size
    blk = tl.load(blk_ids_ptr + page_idx).to(tl.int64)
    offs = tl.arange(0, HEAD_DIM)
    if blk < 0 or blk >= num_blocks:
        vals = tl.zeros([HEAD_DIM], dtype=tl.float32)
    else:
        row_base = cache_ptr + blk * cache_stride_b + off * cache_stride_n
        q_u8 = tl.load(row_base + offs)
        q_i8 = q_u8.to(tl.int8, bitcast=True).to(tl.float32)
        sc = tl.load((row_base + HEAD_DIM).to(tl.pointer_type(tl.float32)))
        vals = q_i8 * sc
    tl.store(out_ptr + tid * out_stride_t + offs, vals)


@triton.jit
def _s4x_indexer_decode_scores_kernel(
    q_ptr,
    w_ptr,
    cache_ptr,
    bt_ptr,
    seq_lens_ptr,
    scores_ptr,
    q_stride_t,
    q_stride_h,
    w_stride_t,
    w_stride_h,
    cache_stride_b,
    cache_stride_n,
    bt_stride_b,
    scores_stride_t,
    num_blocks,
    block_size,
    seq_cap,
    next_n,
    N_HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    IS_INT8: tl.constexpr,
):
    row_id = tl.program_id(0)
    tile_s = tl.program_id(1)
    b = row_id // next_n
    sl = tl.load(seq_lens_ptr + row_id).to(tl.int32)

    offs_s = tile_s * BLOCK_S + tl.arange(0, BLOCK_S)
    in_cap = offs_s < seq_cap

    if tile_s * BLOCK_S >= sl:
        tl.store(
            scores_ptr + row_id * scores_stride_t + offs_s,
            tl.full([BLOCK_S], -float("inf"), dtype=tl.float32),
            mask=in_cap,
        )
        return

    valid_s = (offs_s < sl) & in_cap
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < N_HEADS
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        q_ptr + row_id * q_stride_t + offs_h[:, None] * q_stride_h + offs_d[None, :],
        mask=mask_h[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    w = tl.load(
        w_ptr + row_id * w_stride_t + offs_h * w_stride_h,
        mask=mask_h,
        other=0.0,
    ).to(tl.float32)

    page_idx = offs_s // block_size
    off_in_blk = offs_s % block_size
    safe_page = tl.where(valid_s, page_idx, 0)
    blk = tl.load(bt_ptr + b * bt_stride_b + safe_page).to(tl.int64)
    in_bounds = valid_s & (blk >= 0) & (blk < num_blocks)
    safe_blk = tl.where(in_bounds, blk, 0)
    safe_off = tl.where(in_bounds, off_in_blk, 0)

    row_bases = cache_ptr + safe_blk * cache_stride_b + safe_off * cache_stride_n
    if IS_INT8:
        k_u8 = tl.load(row_bases[:, None] + offs_d[None, :], mask=in_bounds[:, None], other=0)
        k_i8 = k_u8.to(tl.int8, bitcast=True).to(tl.float32)
        sc = tl.load(
            (row_bases + HEAD_DIM).to(tl.pointer_type(tl.float32)),
            mask=in_bounds,
            other=0.0,
        )
        k_bf16 = (k_i8 * sc[:, None]).to(tl.bfloat16)
    else:
        k_bf16 = tl.load(
            row_bases[:, None] + offs_d[None, :], mask=in_bounds[:, None], other=0.0
        ).to(tl.bfloat16)

    logits = tl.dot(q, tl.trans(k_bf16), out_dtype=tl.float32)
    logits = tl.maximum(logits, 0.0)
    scores = tl.sum(logits * w[:, None], axis=0)
    scores = tl.where(in_bounds, scores, -float("inf"))
    tl.store(scores_ptr + row_id * scores_stride_t + offs_s, scores, mask=in_cap)


_IDX_SCORES_SCRATCH: dict[torch.device, torch.Tensor] = {}


def _get_idx_scores_scratch(device: torch.device, rows: int, cols: int) -> torch.Tensor:
    buf = _IDX_SCORES_SCRATCH.get(device)
    if buf is not None and buf.shape[0] >= rows and buf.shape[1] >= cols:
        return buf[:rows, :cols]
    if not torch.cuda.is_current_stream_capturing():
        alloc_rows = max(rows, 4)
        alloc_cols = max(cols, 395264)
        buf = torch.empty((alloc_rows, alloc_cols), dtype=torch.float32, device=device)
        _IDX_SCORES_SCRATCH[device] = buf
        return buf[:rows, :cols]
    return torch.empty((rows, cols), dtype=torch.float32, device=device)


def _scatter_bf16_k_cache(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Zero-host-sync, CUDAGraph-safe, BLHNC-strided BF16 or INT8 (132 B) k_cache scatter."""
    num_tokens = int(slot_mapping.shape[0])
    if num_tokens == 0 or kv_cache.numel() == 0:
        return
    num_blocks = int(kv_cache.shape[0])
    block_size = int(kv_cache.shape[1])
    head_dim = int(k.shape[-1])
    if kv_cache.dtype == torch.uint8:
        k_c = k[:num_tokens].contiguous()
        _s4x_int8_k_cache_scatter_kernel[(num_tokens,)](
            k_c,
            kv_cache,
            slot_mapping,
            k_c.stride(0),
            kv_cache.stride(0),
            kv_cache.stride(1),
            num_tokens,
            num_blocks,
            block_size,
            HEAD_DIM=head_dim,
        )
        return
    k_c = k[:num_tokens].to(kv_cache.dtype).contiguous()
    _s4x_bf16_k_cache_scatter_kernel[(num_tokens,)](
        k_c,
        kv_cache,
        slot_mapping,
        k_c.stride(0),
        kv_cache.stride(0),
        kv_cache.stride(1),
        num_tokens,
        num_blocks,
        block_size,
        HEAD_DIM=head_dim,
    )


def _gather_bf16_k_seq(
    kv_cache: torch.Tensor,
    blk_ids_1d: torch.Tensor,
    seq_len: int,
    head_dim: int,
) -> torch.Tensor:
    """BLHNC-strided safe gather of [seq_len, head_dim] FP32 keys from BF16 or INT8 kv_cache."""
    out = torch.empty((seq_len, head_dim), dtype=torch.float32, device=kv_cache.device)
    if seq_len <= 0:
        return out
    num_blocks = int(kv_cache.shape[0])
    block_size = int(kv_cache.shape[1])
    blk_c = blk_ids_1d.to(torch.int32).contiguous()
    if kv_cache.dtype == torch.uint8:
        _s4x_int8_k_cache_gather_kernel[(seq_len,)](
            kv_cache,
            blk_c,
            out,
            kv_cache.stride(0),
            kv_cache.stride(1),
            out.stride(0),
            num_blocks,
            block_size,
            seq_len,
            HEAD_DIM=head_dim,
        )
        return out
    _s4x_bf16_k_cache_gather_kernel[(seq_len,)](
        kv_cache,
        blk_c,
        out,
        kv_cache.stride(0),
        kv_cache.stride(1),
        out.stride(0),
        num_blocks,
        block_size,
        seq_len,
        HEAD_DIM=head_dim,
    )
    return out


def _s4x_bf16_sparse_attn_indexer_cuda(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    topk_indices_buffer: torch.Tensor,
) -> torch.Tensor:
    """
    Exact BF16 Lightning Indexer for Ampere (sm_86) without DeepGEMM.

    - Dummy/profiling run (attn_metadata is not dict): no-op, returns buffer.
    - Writes k into BLHNC-strided BF16 kv_cache via CUDAGraph-safe Triton scatter.
    - When max_seq_len <= topk_tokens (2048): exact zero-FLOP arange fill.
    - When max_seq_len > topk_tokens: exact GPU ReLU-MQA scoring + top-k.
    """
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if not isinstance(attn_metadata, dict):
        return topk_indices_buffer

    meta = attn_metadata[k_cache_prefix]
    slot_mapping = meta.slot_mapping
    num_tokens = int(slot_mapping.shape[0])
    device = hidden_states.device

    if k is not None and num_tokens > 0:
        _scatter_bf16_k_cache(k, kv_cache, slot_mapping)

    # Clear active rows with -1 sentinel
    n_clear = int(hidden_states.shape[0])
    topk_indices_buffer[:n_clear, :topk_tokens].fill_(-1)
    if num_tokens == 0:
        return topk_indices_buffer

    num_blocks = int(kv_cache.shape[0])
    block_size = int(kv_cache.shape[1])
    n_heads = int(q.shape[1])

    # ---- Prefill chunks ----
    prefill_meta = meta.prefill
    if prefill_meta is not None and prefill_meta.chunks:
        ar_topk = torch.arange(topk_tokens, device=device, dtype=torch.int32)
        for chunk in prefill_meta.chunks:
            row_start = int(chunk.token_start)
            row_end = int(chunk.token_end)
            n_q = row_end - row_start
            if n_q <= 0:
                continue
            lengths = (chunk.cu_seqlen_ke[:n_q] - chunk.cu_seqlen_ks[:n_q]).to(torch.int32)
            out_slice = topk_indices_buffer[row_start:row_end, :topk_tokens]

            if int(chunk.max_seqlen_k) <= topk_tokens:
                # Zero-FLOP exact fast path: every causal token fits in topk
                out_slice.copy_(
                    torch.where(
                        ar_topk.unsqueeze(0) < lengths.unsqueeze(1),
                        ar_topk.unsqueeze(0),
                        -1,
                    )
                )
            else:
                # Exact long-context ReLU-MQA top-k per request in chunk
                cu_lens = chunk.cu_seq_lens.tolist()
                token_to_seq = chunk.token_to_seq[:n_q]
                q_chunk = q[row_start:row_end]
                w_chunk = weights[row_start:row_end]
                q_tile = 64
                n_reqs = min(int(chunk.num_reqs), len(cu_lens) - 1, int(chunk.block_table.shape[0]))
                for r in range(n_reqs):
                    seq_len_r = int(cu_lens[r + 1] - cu_lens[r])
                    if seq_len_r <= 0:
                        continue
                    req_pos = torch.nonzero(token_to_seq == r, as_tuple=False).reshape(-1)
                    if req_pos.numel() == 0:
                        continue
                    L_r = lengths[req_pos]
                    if seq_len_r <= topk_tokens:
                        out_slice[req_pos] = torch.where(
                            ar_topk.unsqueeze(0) < L_r.unsqueeze(1),
                            ar_topk.unsqueeze(0),
                            -1,
                        )
                        continue
                    max_bt_cols = int(chunk.block_table.shape[1])
                    n_blks = min(max_bt_cols, (seq_len_r + block_size - 1) // block_size)
                    eff_seq_len = min(seq_len_r, n_blks * block_size)
                    K_r = _gather_bf16_k_seq(kv_cache, chunk.block_table[r, :n_blks], eff_seq_len, head_dim)
                    pos_s = torch.arange(eff_seq_len, device=device, dtype=torch.int32).unsqueeze(0)
                    k_sel = min(topk_tokens, eff_seq_len)
                    n_req_tok = int(req_pos.numel())
                    for qs in range(0, n_req_tok, q_tile):
                        qe = min(qs + q_tile, n_req_tok)
                        sub_idx = req_pos[qs:qe]
                        q_sub = q_chunk[sub_idx].float()  # [C, H, D]
                        w_sub = w_chunk[sub_idx].float()  # [C, H]
                        L_sub = L_r[qs:qe]                # [C]
                        logits = torch.einsum("chd,sd->chs", q_sub, K_r).relu_()
                        scores = (logits * w_sub.unsqueeze(-1)).sum(dim=1)
                        scores.masked_fill_(pos_s >= L_sub.unsqueeze(1), float("-inf"))
                        top_idx = torch.topk(scores, k=k_sel, dim=-1).indices.to(torch.int32)
                        top_idx = torch.where(top_idx < L_sub.unsqueeze(1), top_idx, -1)
                        out_slice[sub_idx, :k_sel] = top_idx

    # ---- Decode batch (plain or MTP) ----
    if meta.num_decodes > 0 and meta.decode is not None:
        decode = meta.decode
        num_dec_tok = int(meta.num_decode_tokens)
        seq_lens = decode.seq_lens
        ar_topk = torch.arange(topk_tokens, device=device, dtype=torch.int32)

        if int(meta.max_seq_len) <= topk_tokens:
            # 100% CUDAGraph-safe, zero-sync, zero-FLOP fast path
            sl_flat = seq_lens.reshape(-1)[:num_dec_tok].to(torch.int32)
            topk_indices_buffer[:num_dec_tok, :topk_tokens].copy_(
                torch.where(
                    ar_topk.unsqueeze(0) < sl_flat.unsqueeze(1),
                    ar_topk.unsqueeze(0),
                    -1,
                )
            )
        else:
            # Zero-copy fused Triton long-context decode scoring (BLHNC-safe, CUDAGraph-safe,
            # zero ~644 MiB K_dec/logits materialization -> unlocks ~0.6 GiB L1 KV VRAM!).
            B = int(decode.block_table.shape[0])
            next_n = int(seq_lens.shape[1]) if seq_lens.dim() == 2 else 1
            n_blks = min(
                int(decode.block_table.shape[1]),
                (int(meta.max_seq_len) + block_size - 1) // block_size,
            )
            S = n_blks * block_size
            total_rows = B * next_n
            if total_rows > 0 and S > 0:
                scores = _get_idx_scores_scratch(device, total_rows, S)
                q_dec = q[:total_rows]
                w_dec = weights[:total_rows]
                sl_flat = seq_lens.reshape(-1)[:total_rows]
                block_h = max(16, triton.next_power_of_2(n_heads))
                block_s = 64
                grid = (total_rows, triton.cdiv(S, block_s))
                _s4x_indexer_decode_scores_kernel[grid](
                    q_dec,
                    w_dec,
                    kv_cache,
                    decode.block_table,
                    sl_flat,
                    scores,
                    q_dec.stride(0),
                    q_dec.stride(1),
                    w_dec.stride(0),
                    w_dec.stride(1),
                    kv_cache.stride(0),
                    kv_cache.stride(1),
                    decode.block_table.stride(0),
                    scores.stride(0),
                    num_blocks,
                    block_size,
                    S,
                    next_n,
                    N_HEADS=n_heads,
                    BLOCK_H=block_h,
                    HEAD_DIM=head_dim,
                    BLOCK_S=block_s,
                    IS_INT8=(kv_cache.dtype == torch.uint8),
                    num_warps=4,
                    num_stages=1,
                )
                k_sel = min(topk_tokens, S)
                top_idx = torch.topk(scores, k=k_sel, dim=-1).indices.to(torch.int32)
                top_idx = torch.where(
                    top_idx < sl_flat.to(torch.int32).unsqueeze(-1), top_idx, -1
                )
                topk_indices_buffer[:num_dec_tok, :k_sel].copy_(top_idx[:num_dec_tok])

    return topk_indices_buffer


# ---------------------------------------------------------------------------
# 4. Install Non-Invasive Mistral 5 + sm_86 Hooks
# ---------------------------------------------------------------------------

def install_mistral5_s4x_hooks() -> None:
    """Install all Mistral 5 S4X & sm_86 BF16 indexer hooks (idempotent)."""
    global _M5_HOOKS_INSTALLED
    if _M5_HOOKS_INSTALLED:
        return
    _M5_HOOKS_INSTALLED = True

    _install_linear_quant_injection_hooks()
    _install_mistral5_weight_hooks()
    _install_routed_experts_loader_hook()
    _install_logits_head_dtype_hook()
    _install_sm86_bf16_indexer_hooks()


def _install_logits_head_dtype_hook() -> None:
    """
    Allow Mistral 5's unemb_logits_in_fp32 (head_dtype=torch.float32) with
    S4XRPQEmbeddingMethod (whose fused W8A16 CUDA kernel already accumulates
    in FP32 internally, then outputs logits cast to head_dtype).
    """
    try:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from .quant_config import S4XRPQEmbeddingMethod
    except Exception:
        return
    if getattr(LogitsProcessor._apply_head, "_s4x_patched", False):
        return
    orig_apply_head = LogitsProcessor._apply_head

    def _s4x_apply_head(self, lm_head, hidden_states, embedding_bias):
        if isinstance(getattr(lm_head, "quant_method", None), S4XRPQEmbeddingMethod):
            logits = lm_head.quant_method.apply(lm_head, hidden_states, embedding_bias)
            head_dtype = getattr(self, "head_dtype", None)
            if head_dtype is not None and logits.dtype != head_dtype:
                logits = logits.to(head_dtype)
            return logits
        return orig_apply_head(self, lm_head, hidden_states, embedding_bias)

    _s4x_apply_head._s4x_patched = True  # type: ignore[attr-defined]
    LogitsProcessor._apply_head = _s4x_apply_head  # type: ignore[method-assign]


def _install_routed_experts_loader_hook() -> None:
    """Direct loader for S4XRPQMoEMethod 4D weights (w1/w2 q_data & s_row_eff)."""
    if getattr(RoutedExperts.load_weights, "_s4x_patched", False):
        return
    orig_load = RoutedExperts.load_weights

    def _s4x_routed_load(self, weights):
        if not isinstance(self.quant_method, S4XRPQMoEMethod):
            return orig_load(self, weights)
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, loaded_weight in weights:
            if name in params_dict:
                param = params_dict[name]
                param.weight_loader(param, loaded_weight)
                loaded.add(name)
            else:
                raise AttributeError(
                    f"S4XRPQMoEMethod unexpected expert weight {name!r}; "
                    f"available: {sorted(params_dict)}"
                )
        return loaded

    _s4x_routed_load._s4x_patched = True  # type: ignore[attr-defined]
    RoutedExperts.load_weights = _s4x_routed_load  # type: ignore[method-assign]


def _install_linear_quant_injection_hooks() -> None:
    """
    Inject S4XRPQConfig into linears that Mistral5 constructs with quant_config=None
    (wqkv_gate, GDP o_proj, routed_expert_down_proj, routed_expert_up_proj), ONLY
    when the layer's prefix resolves to a quantized entry in s4x_manifest.json.
    """
    from .quant_config import S4XRPQConfig

    for cls in (MergedColumnParallelLinear, RowParallelLinear, ReplicatedLinear):
        if getattr(cls.__init__, "_s4x_m5_qinject", False):
            continue
        orig_init = cls.__init__

        def _make_wrapper(fn):
            def _wrapped_init(self, *args, **kwargs):
                if kwargs.get("quant_config", None) is None and kwargs.get("prefix"):
                    try:
                        cur_cfg = get_current_vllm_config()
                        if cur_cfg is not None and isinstance(cur_cfg.quant_config, S4XRPQConfig):
                            prof, _ = cur_cfg.quant_config._resolve_layer_spec(kwargs["prefix"])
                            if prof is not None:
                                kwargs["quant_config"] = cur_cfg.quant_config
                    except Exception:
                        pass
                return fn(self, *args, **kwargs)

            _wrapped_init._s4x_m5_qinject = True  # type: ignore[attr-defined]
            return _wrapped_init

        cls.__init__ = _make_wrapper(orig_init)  # type: ignore[method-assign]


def _install_mistral5_weight_hooks() -> None:
    """Patch Mistral5 weight name mapping and prepare_mistral5_weights for S4X checkpoints."""
    try:
        from vllm.models.mistral.mistral5.nvidia import model as m5_model
    except Exception:
        return

    # 1. map_mistral5_weight_name
    if not getattr(m5_model.map_mistral5_weight_name, "_s4x_patched", False):
        orig_map = m5_model.map_mistral5_weight_name

        def _s4x_map_mistral5_weight_name(name: str, sublayer_blocks: Any) -> str | None:
            if name.startswith("__s4x_align_pad_"):
                return None
            if name in ("tok_embeddings.weight_i8", "mm_embeddings.tok_embeddings.weight_i8"):
                return "model.embed_tokens.weight_i8"
            if name in ("tok_embeddings.scale_f32", "mm_embeddings.tok_embeddings.scale_f32"):
                return "model.embed_tokens.scale_f32"
            if name == "output.weight_i8":
                return "lm_head.weight_i8"
            if name == "output.scale_f32":
                return "lm_head.scale_f32"
            mapped = orig_map(name, sublayer_blocks)
            if mapped is not None:
                for ew in ("w1", "w2"):
                    for leaf in ("q_data", "s_row_eff"):
                        old_suf = f".experts.{ew}.{leaf}"
                        if mapped.endswith(old_suf):
                            return mapped[: -len(old_suf)] + f".experts.{ew}_{leaf}"
            return mapped

        _s4x_map_mistral5_weight_name._s4x_patched = True  # type: ignore[attr-defined]
        m5_model.map_mistral5_weight_name = _s4x_map_mistral5_weight_name  # type: ignore[assignment]

    # 2. prepare_mistral5_weights (guard module.weight for S4X layers without .weight)
    if not getattr(m5_model.prepare_mistral5_weights, "_s4x_patched", False):
        from vllm.model_executor.layers.linear import LinearBase

        orig_prep = m5_model.prepare_mistral5_weights

        def _s4x_prepare_mistral5_weights(root, packed_modules_mapping, weights, map_name):
            # Check if any S4X linear is present; if so, skip MXFP8 conversion cleanly
            has_s4x = any(
                isinstance(m, LinearBase) and not hasattr(m, "weight") and hasattr(m, "q_data")
                for _, m in root.named_modules()
            )
            if not has_s4x:
                yield from orig_prep(root, packed_modules_mapping, weights, map_name)
                return
            for raw_name, tensor in weights:
                mapped_name = map_name(raw_name)
                if mapped_name is None:
                    continue
                yield mapped_name, tensor

        _s4x_prepare_mistral5_weights._s4x_patched = True  # type: ignore[attr-defined]
        m5_model.prepare_mistral5_weights = _s4x_prepare_mistral5_weights  # type: ignore[assignment]

    # 3. Also patch MTP weight mapping + prepare_mistral5_weights reference in mtp.py
    try:
        from vllm.models.mistral.mistral5.nvidia import mtp as m5_mtp

        m5_mtp.prepare_mistral5_weights = m5_model.prepare_mistral5_weights  # type: ignore[assignment]
        if not getattr(m5_mtp.map_mistral5_mtp_weight_name, "_s4x_patched", False):
            orig_mtp_map = m5_mtp.map_mistral5_mtp_weight_name

            def _s4x_map_mtp(raw_name: str, layer_offset: int, *, latent_moe_shortcut: bool) -> str | None:
                if raw_name.startswith("__s4x_align_pad_"):
                    return None
                mapped = orig_mtp_map(
                    raw_name, layer_offset, latent_moe_shortcut=latent_moe_shortcut
                )
                if mapped is not None:
                    for ew in ("w1", "w2"):
                        for leaf in ("q_data", "s_row_eff"):
                            old_suf = f".experts.{ew}.{leaf}"
                            if mapped.endswith(old_suf):
                                return mapped[: -len(old_suf)] + f".experts.{ew}_{leaf}"
                return mapped

            _s4x_map_mtp._s4x_patched = True  # type: ignore[attr-defined]
            m5_mtp.map_mistral5_mtp_weight_name = _s4x_map_mtp  # type: ignore[assignment]

        # Also mark shared S4X embed_tokens/lm_head params as loaded in Mistral5MTP.load_weights
        if not getattr(m5_mtp.Mistral5MTP.load_weights, "_s4x_patched", False):
            orig_mtp_load = m5_mtp.Mistral5MTP.load_weights

            def _s4x_mtp_load_weights(self, weights):
                loaded = set(orig_mtp_load(self, weights))
                existing = {n for n, _ in self.named_parameters()}
                for extra in (
                    "model.embed_tokens.weight_i8",
                    "model.embed_tokens.scale_f32",
                    "lm_head.weight_i8",
                    "lm_head.scale_f32",
                ):
                    if extra in existing:
                        loaded.add(extra)
                return loaded

            _s4x_mtp_load_weights._s4x_patched = True  # type: ignore[attr-defined]
            m5_mtp.Mistral5MTP.load_weights = _s4x_mtp_load_weights  # type: ignore[method-assign]
    except Exception:
        pass


def _install_sm86_bf16_indexer_hooks() -> None:
    """
    Enable Mistral 5 DSA Lightning Indexer on Ampere (sm_86, capability < 9.0)
    GPUs without Hopper/Blackwell DeepGEMM/FP8 by running the indexer in exact
    BF16 mode. Does nothing on SM90/SM100+ GPUs.
    """
    if not current_platform.is_cuda():
        return
    try:
        cap = current_platform.get_device_capability()
        if cap is not None and (int(cap[0]), int(cap[1])) >= (9, 0):
            return
    except Exception:
        pass

    # 0. Prevent DeepseekV32IndexerMetadataBuilder from calling SM90+ DeepGEMM
    #    get_paged_mqa_logits_metadata on Ampere (sm_86) when deep_gemm wheel is installed.
    try:
        from vllm.v1.attention.backends.mla import indexer as v1_idx

        v1_idx.has_deep_gemm = lambda: False  # type: ignore[assignment]
    except Exception:
        pass

    # 1. Patch indexer_cache_row & Mistral5Indexer.__init__ -> force BF16 indexer
    try:
        from vllm.models.mistral.mistral5.nvidia import indexer as m5_idx

        if not getattr(m5_idx.indexer_cache_row, "_s4x_sm86_patched", False):
            def _sm86_indexer_cache_row(config: Any) -> tuple[int, torch.dtype]:
                if os.environ.get("S4X_KV_INDEXER_INT8", "0") == "1":
                    return config.index_head_dim + 4, torch.uint8
                return config.index_head_dim, torch.bfloat16

            _sm86_indexer_cache_row._s4x_sm86_patched = True  # type: ignore[attr-defined]
            m5_idx.indexer_cache_row = _sm86_indexer_cache_row  # type: ignore[assignment]

        if not getattr(m5_idx.Mistral5Indexer.__init__, "_s4x_sm86_patched", False):
            orig_m5_idx_init = m5_idx.Mistral5Indexer.__init__

            def _sm86_m5_idx_init(self, *args, **kwargs):
                cfg = kwargs.get("config")
                if cfg is not None:
                    cfg.dsa_fp8_indexer = False
                    cfg.index_kv_dtype = "bf16"
                return orig_m5_idx_init(self, *args, **kwargs)

            _sm86_m5_idx_init._s4x_sm86_patched = True  # type: ignore[attr-defined]
            m5_idx.Mistral5Indexer.__init__ = _sm86_m5_idx_init  # type: ignore[method-assign]
    except Exception:
        pass

    # 2. Patch SparseAttnIndexer.__init__ & forward_cuda
    try:
        from vllm.model_executor.layers import sparse_attn_indexer as sai_mod

        SparseAttnIndexer = sai_mod.SparseAttnIndexer
        if not getattr(SparseAttnIndexer.__init__, "_s4x_sm86_patched", False):
            orig_sai_init = SparseAttnIndexer.__init__

            def _sm86_sai_init(self, *args, **kwargs):
                orig_hdg = sai_mod.has_deep_gemm
                sai_mod.has_deep_gemm = lambda: True  # type: ignore[assignment]
                # Skip FP8 _PACK_SEQ_TRITON_KERNEL warmup registration on sm_86
                # (sm_86 does not support fp8e4nv in Triton, and we use our BF16 indexer)
                kc = None
                orig_warmup = None
                try:
                    cur_cfg = get_current_vllm_config()
                    if cur_cfg is not None and getattr(cur_cfg, "kernel_config", None) is not None:
                        kc = cur_cfg.kernel_config
                        orig_warmup = kc.enable_jit_warmup
                        kc.enable_jit_warmup = False
                except Exception:
                    kc = None
                try:
                    res = orig_sai_init(self, *args, **kwargs)
                    try:
                        dev = torch.device("cuda", torch.cuda.current_device())
                        _get_idx_scores_scratch(dev, 4, 395264)
                    except Exception:
                        pass
                    return res
                finally:
                    sai_mod.has_deep_gemm = orig_hdg  # type: ignore[assignment]
                    if kc is not None and orig_warmup is not None:
                        kc.enable_jit_warmup = orig_warmup

            _sm86_sai_init._s4x_sm86_patched = True  # type: ignore[attr-defined]
            SparseAttnIndexer.__init__ = _sm86_sai_init  # type: ignore[method-assign]

        if not getattr(SparseAttnIndexer.forward_cuda, "_s4x_sm86_patched", False):
            orig_fwd_cuda = SparseAttnIndexer.forward_cuda

            def _sm86_sai_forward_cuda(
                self,
                hidden_states: torch.Tensor,
                q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
                k: torch.Tensor | None,
                weights: torch.Tensor,
            ):
                if (
                    not isinstance(q_quant, tuple)
                    and q_quant.dtype in (torch.bfloat16, torch.float16)
                ):
                    return _s4x_bf16_sparse_attn_indexer_cuda(
                        hidden_states=hidden_states,
                        k_cache_prefix=self.k_cache.prefix,
                        kv_cache=self.k_cache.kv_cache,
                        q=q_quant,
                        k=k,
                        weights=weights,
                        topk_tokens=self.topk_tokens,
                        head_dim=self.head_dim,
                        topk_indices_buffer=self.topk_indices_buffer,
                    )
                return orig_fwd_cuda(self, hidden_states, q_quant, k, weights)

            _sm86_sai_forward_cuda._s4x_sm86_patched = True  # type: ignore[attr-defined]
            SparseAttnIndexer.forward_cuda = _sm86_sai_forward_cuda  # type: ignore[method-assign]
    except Exception:
        pass
