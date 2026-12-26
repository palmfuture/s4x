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
S4X-RPQ v1.1 QuantizationConfig, LinearMethod, and INT8 Per-Row EmbeddingMethod for vLLM.
Clean-Room 100%, Zero Spec Change vs FORMAT_v1p1.md.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import set_weight_attrs

from . import load_s4x_ops
from .ckpt_utils import reference_s4x_linear

_USE_PYTORCH_REF = os.environ.get("S4X_USE_PYTORCH_REF", "0") == "1"


def _install_vocab_embed_hook() -> None:
    """
    Some vLLM model definitions construct VocabParallelEmbedding without forwarding
    quant_config=vllm_config.quant_config. Attach a minimal non-invasive wrapper that
    only activates when the active vLLM quantization config is S4XRPQConfig.
    """
    if getattr(VocabParallelEmbedding.__init__, "_s4x_patched", False):
        return
    orig_init = VocabParallelEmbedding.__init__

    def _wrapped_init(self, *args, **kwargs):
        if kwargs.get("quant_config", None) is None and len(args) < 5:
            try:
                cur_cfg = get_current_vllm_config()
                if (
                    cur_cfg is not None
                    and isinstance(cur_cfg.quant_config, S4XRPQConfig)
                    and getattr(cur_cfg.model_config, "quantization", None) == "s4x_rpq"
                ):
                    kwargs["quant_config"] = cur_cfg.quant_config
                    if not kwargs.get("prefix"):
                        kwargs["prefix"] = "model.embed_tokens"
            except Exception:
                pass
        return orig_init(self, *args, **kwargs)

    _wrapped_init._s4x_patched = True  # type: ignore[attr-defined]
    VocabParallelEmbedding.__init__ = _wrapped_init  # type: ignore[method-assign]


PROFILE_META: dict[str, dict[str, int]] = {
    "rpq_2p5": {"rate_id": 0, "k_c": 2, "f_bits": 2, "n_bins": 256, "strip_bytes": 320},
    "rpq_3p0": {"rate_id": 1, "k_c": 4, "f_bits": 2, "n_bins": 256, "strip_bytes": 384},
    "rpq_3p5": {"rate_id": 2, "k_c": 2, "f_bits": 3, "n_bins": 256, "strip_bytes": 448},
    "rpq_4p0": {"rate_id": 3, "k_c": 4, "f_bits": 3, "n_bins": 1024, "strip_bytes": 512},
}


def make_rht_signs(seed: int, block_size: int = 128) -> torch.Tensor:
    """Deterministic +/-1 int8 RHT sign vector (matches FORMAT_v1p1.md xorshift32 seeding)."""
    st = (seed & 0xFFFFFFFF) or 1
    signs = []
    for _ in range(block_size):
        st ^= (st << 13) & 0xFFFFFFFF
        st ^= (st >> 17) & 0xFFFFFFFF
        st ^= (st << 5) & 0xFFFFFFFF
        signs.append(1 if (st & 1) == 0 else -1)
    return torch.tensor(signs, dtype=torch.int8)


class S4XRPQLinearMethod(LinearMethodBase):
    """S4X-RPQ v1.1 LinearMethod calling torch.ops.s4x.linear_v1p1."""

    def __init__(self, quant_config: "S4XRPQConfig", profile: str) -> None:
        load_s4x_ops()
        self.quant_config = quant_config
        if profile not in PROFILE_META:
            raise ValueError(f"Unsupported S4X-RPQ v1.1 profile: {profile}")
        self.profile = profile
        meta = PROFILE_META[profile]
        self.rate_id = meta["rate_id"]
        self.strip_bytes = meta["strip_bytes"]
        self.act_mode_id = 0 if quant_config.act_mode == "a8_tok" else 1

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size, params_dtype
        out_per_part = sum(output_partition_sizes)
        if out_per_part % 16 != 0 or input_size_per_partition % 64 != 0:
            raise ValueError(
                f"S4X-RPQ v1.1 requires N%16==0 and K%64==0, got ({out_per_part}, {input_size_per_partition})"
            )

        q_data = Parameter(
            torch.empty(
                (out_per_part // 16, input_size_per_partition // 64, self.strip_bytes),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        is_row = isinstance(layer, RowParallelLinear)
        set_weight_attrs(
            q_data,
            {
                "output_dim": 0,
                "input_dim": 1,
                "packed_dim": 1 if is_row else 0,
                "packed_factor": 64 if is_row else 16,
                "pack_factor": 64 if is_row else 16,
                **extra_weight_attrs,
            },
        )
        layer.register_parameter("q_data", q_data)

        s_row_eff = Parameter(
            torch.empty((out_per_part,), dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(
            s_row_eff,
            {
                "output_dim": 0,
                **extra_weight_attrs,
            },
        )
        layer.register_parameter("s_row_eff", s_row_eff)

        layer.register_buffer(
            "sign_u128",
            make_rht_signs(self.quant_config.seed_u128, 128),
            persistent=False,
        )
        layer.register_buffer(
            "sign_v128",
            make_rht_signs(self.quant_config.seed_v128, 128),
            persistent=False,
        )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sv = layer.sign_v128 if self.quant_config.use_output_rht else None
        if _USE_PYTORCH_REF:
            return reference_s4x_linear(
                x,
                layer.q_data,
                layer.s_row_eff,
                layer.sign_u128,
                sv,
                self.profile,
                bias=bias,
                act_mode=self.quant_config.act_mode,
            )
        return torch.ops.s4x.linear_v1p1(
            x,
            layer.q_data,
            layer.s_row_eff,
            layer.sign_u128,
            sv,
            bias,
            self.rate_id,
            self.act_mode_id,
            0,
            0,
        )


class S4XRPQEmbeddingMethod(QuantizeMethodBase):
    """Per-row symmetric INT8 embedding & LM head method (weight_i8 + scale_f32)."""

    supports_pre_processed_weights = True

    def __init__(self, quant_config: "S4XRPQConfig") -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size
        out_per_part = sum(output_partition_sizes)
        layer.s4x_params_dtype = params_dtype

        weight_i8 = Parameter(
            torch.empty((out_per_part, input_size_per_partition), dtype=torch.int8),
            requires_grad=False,
        )
        set_weight_attrs(
            weight_i8,
            {
                "output_dim": 0,
                "input_dim": 1,
                **extra_weight_attrs,
            },
        )
        layer.register_parameter("weight_i8", weight_i8)

        scale_f32 = Parameter(
            torch.empty((out_per_part,), dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(
            scale_f32,
            {
                "output_dim": 0,
                **extra_weight_attrs,
            },
        )
        layer.register_parameter("scale_f32", scale_f32)

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        w_i8 = F.embedding(input_, layer.weight_i8)
        sc = F.embedding(input_, layer.scale_f32.unsqueeze(-1))
        out = w_i8.to(torch.float32) * sc
        target_dtype = getattr(layer, "s4x_params_dtype", torch.float16)
        return out.to(target_dtype)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Fused 1-pass W8A16 kernel (zero quality loss, ~18x faster than chunked FP32 dequant).
        if (
            not _USE_PYTORCH_REF
            and x.is_cuda
            and (layer.weight_i8.shape[1] % 16 == 0)
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            load_s4x_ops()
            return torch.ops.s4x.int8_linear(x, layer.weight_i8, layer.scale_f32, bias)
        # Fallback: chunked FP32 row-dequantization
        vocab_part = layer.weight_i8.shape[0]
        chunk = 16384
        if vocab_part <= chunk:
            w = (layer.weight_i8.to(torch.float32) * layer.scale_f32.unsqueeze(-1)).to(x.dtype)
            return F.linear(x, w, bias)
        outs = []
        for s in range(0, vocab_part, chunk):
            e = min(s + chunk, vocab_part)
            w_c = (
                layer.weight_i8[s:e].to(torch.float32)
                * layer.scale_f32[s:e].unsqueeze(-1)
            ).to(x.dtype)
            b_c = bias[s:e] if bias is not None else None
            outs.append(F.linear(x, w_c, b_c))
        return torch.cat(outs, dim=-1)

    def tie_weights(
        self,
        layer: nn.Module,
        embed_tokens: VocabParallelEmbedding,
    ) -> nn.Module:
        layer.weight_i8 = embed_tokens.weight_i8
        layer.scale_f32 = embed_tokens.scale_f32
        layer.s4x_params_dtype = getattr(embed_tokens, "s4x_params_dtype", torch.float16)
        return layer


@register_quantization_config("s4x_rpq")
class S4XRPQConfig(QuantizationConfig):
    """vLLM QuantizationConfig for S4X-RPQ v1.1 checkpoints."""

    def __init__(
        self,
        default_profile: str = "rpq_3p0",
        act_mode: str = "a8_tok",
        ple_embed_dtype: str = "int8_per_row",
        seed_u128: int = 20261226,
        seed_v128: int = 20261227,
        use_output_rht: bool = True,
        layers: dict[str, dict[str, Any]] | None = None,
        ignored_layers: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.default_profile = default_profile
        self.act_mode = act_mode
        self.ple_embed_dtype = ple_embed_dtype
        self.seed_u128 = int(seed_u128)
        self.seed_v128 = int(seed_v128)
        self.use_output_rht = bool(use_output_rht)
        self.layers = layers or {}
        self.ignored_layers = set(ignored_layers or [])

    def get_name(self) -> str:
        return "s4x_rpq"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["s4x_manifest.json"]

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        del hf_config
        qm = hf_quant_cfg.get("quant_method", "")
        fmt = hf_quant_cfg.get("format", hf_quant_cfg.get("format_version", ""))
        if qm in ("s4x_rpq", "s4x-rpq-v1.1") or fmt == "s4x-rpq-v1.1":
            return "s4x_rpq"
        if user_quant == "s4x_rpq":
            return "s4x_rpq"
        return None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "S4XRPQConfig":
        rot = config.get("rotation", {})
        seeds = rot.get("seeds", {})
        layers = config.get("layers", {})
        default_profile = config.get("default_profile") or config.get("profile")
        if not default_profile:
            # Infer from first layer entry or n_bins
            for info in layers.values():
                if isinstance(info, dict) and "profile" in info:
                    default_profile = info["profile"]
                    break
        if not default_profile:
            n_bins = int(config.get("n_bins", 256))
            default_profile = "rpq_4p0" if n_bins == 1024 else "rpq_3p0"

        return cls(
            default_profile=default_profile,
            act_mode=os.environ.get("S4X_ACT_MODE") or config.get("act_mode", "a8_tok"),
            ple_embed_dtype=config.get("ple_embed_dtype", "int8_per_row"),
            seed_u128=int(seeds.get("u128", 20261226)),
            seed_v128=int(seeds.get("v128", 20261227)),
            use_output_rht=bool(rot.get("use_output_rht", True)),
            layers=layers,
            ignored_layers=config.get("ignored_layers", []),
        )

    def _resolve_profile(self, prefix: str) -> str | None:
        if prefix in self.ignored_layers:
            return None
        if prefix in self.layers:
            info = self.layers[prefix]
            if isinstance(info, dict):
                return info.get("profile", self.default_profile)
        # Fused projections: check unpacked sibling prefixes in manifest
        fused_expansions = {
            ".qkv_proj": [".q_proj", ".k_proj", ".v_proj"],
            ".gate_up_proj": [".gate_proj", ".up_proj"],
            ".in_proj_qkvz": [".in_proj_qkv", ".in_proj_z"],
            ".in_proj_ba": [".in_proj_b", ".in_proj_a"],
        }
        for fused_suf, parts in fused_expansions.items():
            if prefix.endswith(fused_suf):
                base = prefix[: -len(fused_suf)]
                for p in parts:
                    cand = base + p
                    if cand in self.ignored_layers:
                        return None
                    if cand in self.layers and isinstance(self.layers[cand], dict):
                        return self.layers[cand].get("profile", self.default_profile)
        return self.default_profile

    def _active_config_for_current_model(self) -> "S4XRPQConfig":
        """Load per-model s4x_manifest.json when target and MTP draft models use different profiles."""
        try:
            cur_cfg = get_current_vllm_config()
            if cur_cfg is not None and cur_cfg.model_config is not None:
                mpath = getattr(cur_cfg.model_config, "model", None)
                if isinstance(mpath, str) and os.path.isdir(mpath):
                    man_file = os.path.join(mpath, "s4x_manifest.json")
                    if os.path.isfile(man_file):
                        cache = getattr(self, "_sub_cfg_cache", None)
                        if cache is None:
                            cache = {}
                            self._sub_cfg_cache = cache
                        if mpath not in cache:
                            import json as _json

                            with open(man_file, "r", encoding="utf-8") as _f:
                                cache[mpath] = S4XRPQConfig.from_config(_json.load(_f))
                        return cache[mpath]
        except Exception:
            pass
        return self

    def get_quant_method(
        self,
        layer: nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        active = self._active_config_for_current_model()
        if active is not self:
            return active.get_quant_method(layer, prefix)
        if isinstance(layer, (VocabParallelEmbedding, ParallelLMHead)):
            if self.ple_embed_dtype == "int8_per_row" and prefix not in self.ignored_layers:
                return S4XRPQEmbeddingMethod(self)
            return UnquantizedEmbeddingMethod()

        if isinstance(layer, LinearBase):
            profile = self._resolve_profile(prefix)
            if profile is None:
                return UnquantizedLinearMethod()
            in_sz = getattr(layer, "input_size_per_partition", 0)
            out_sz = getattr(layer, "output_size_per_partition", 0)
            if in_sz < 128 or out_sz < 128 or (in_sz % 128 != 0) or (out_sz % 128 != 0):
                return UnquantizedLinearMethod()
            return S4XRPQLinearMethod(self, profile=profile)

        return None


_install_vocab_embed_hook()


def _install_align_pad_filter() -> None:
    """Skip 256 B safetensors alignment padding tensors (__s4x_align_pad_*) and *.embed_scale cleanly."""
    from vllm.model_executor.models.utils import AutoWeightsLoader

    if getattr(AutoWeightsLoader.load_weights, "_s4x_pad_filtered", False):
        return
    orig_lw = AutoWeightsLoader.load_weights

    def _wrapped_lw(self, weights, *args, **kwargs):
        filtered = (
            (k, v)
            for k, v in weights
            if not k.startswith("__s4x_align_pad_") and not k.endswith(".embed_scale")
        )
        return orig_lw(self, filtered, *args, **kwargs)

    _wrapped_lw._s4x_pad_filtered = True  # type: ignore[attr-defined]
    AutoWeightsLoader.load_weights = _wrapped_lw  # type: ignore[method-assign]


_install_align_pad_filter()
