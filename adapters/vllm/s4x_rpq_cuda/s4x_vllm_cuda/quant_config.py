"""
S4X-RPQ v1.1 Tuned QuantizationConfig, LinearMethod, and Fused W8A16 Embedding/LM-Head
Method for vLLM CUDA (sm_86). Feature-parity with the tuned ROCm gfx1200 plugin.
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

from . import init_s4x_cuda_tables, load_s4x_cuda_ops
from .ckpt_utils import reference_s4x_linear

_USE_PYTORCH_REF = os.environ.get("S4X_USE_PYTORCH_REF", "0") == "1"


def _install_vocab_embed_hook() -> None:
    """
    Some vLLM model definitions (e.g. Qwen3_5Model) construct VocabParallelEmbedding
    without forwarding quant_config=vllm_config.quant_config.
    Attach a minimal non-invasive wrapper that activates only when the active
    vLLM quantization config is S4XRPQConfig and ple_embed_dtype == "int8_per_row".
    """
    if getattr(VocabParallelEmbedding.__init__, "_s4x_cuda_patched", False):
        return
    orig_init = VocabParallelEmbedding.__init__

    def _wrapped_init(self, *args, **kwargs):
        if kwargs.get("quant_config", None) is None and len(args) < 5:
            try:
                cur_cfg = get_current_vllm_config()
                if (
                    cur_cfg is not None
                    and isinstance(cur_cfg.quant_config, S4XRPQConfig)
                    and cur_cfg.quant_config.ple_embed_dtype == "int8_per_row"
                ):
                    kwargs["quant_config"] = cur_cfg.quant_config
                    if not kwargs.get("prefix"):
                        kwargs["prefix"] = "model.embed_tokens"
            except Exception:
                pass
        return orig_init(self, *args, **kwargs)

    _wrapped_init._s4x_cuda_patched = True  # type: ignore[attr-defined]
    VocabParallelEmbedding.__init__ = _wrapped_init  # type: ignore[method-assign]


def _install_align_pad_filter() -> None:
    """
    Filter S4X 256 B alignment padding tensors (__s4x_align_pad_*) and Gemma-4
    non-trainable *.embed_scale metadata out of checkpoint weight streams so
    AutoWeightsLoader / model.load_weights never fail with unexpected tensor keys.
    """
    try:
        from vllm.model_executor.models.utils import AutoWeightsLoader
    except Exception:
        return
    if getattr(AutoWeightsLoader.load_weights, "_s4x_cuda_align_patched", False):
        return
    orig_load = AutoWeightsLoader.load_weights

    def _wrapped_load(self, weights, *args, **kwargs):
        def _filtered(it):
            for k, v in it:
                if k.startswith("__s4x_align_pad_") or k.endswith(".embed_scale"):
                    continue
                yield k, v

        return orig_load(self, _filtered(weights), *args, **kwargs)

    _wrapped_load._s4x_cuda_align_patched = True  # type: ignore[attr-defined]
    AutoWeightsLoader.load_weights = _wrapped_load  # type: ignore[method-assign]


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
    """S4X-RPQ v1.1 LinearMethod calling torch.ops.s4x.linear_v1p1 on sm_86."""

    def __init__(
        self,
        quant_config: "S4XRPQConfig",
        profile: str,
        use_output_rht: bool | None = None,
    ) -> None:
        load_s4x_cuda_ops()
        init_s4x_cuda_tables()
        self.quant_config = quant_config
        if profile not in PROFILE_META:
            raise ValueError(f"Unsupported S4X-RPQ v1.1 profile: {profile}")
        self.profile = profile
        meta = PROFILE_META[profile]
        self.rate_id = meta["rate_id"]
        self.strip_bytes = meta["strip_bytes"]
        self.act_mode_id = 0 if quant_config.act_mode == "a8_tok" else 1
        self.use_output_rht = (
            quant_config.use_output_rht if use_output_rht is None else bool(use_output_rht)
        )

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
        if out_per_part % 16 != 0 or input_size_per_partition % 128 != 0:
            raise ValueError(
                f"S4X-RPQ v1.1 requires N%16==0 and K%128==0, got ({out_per_part}, {input_size_per_partition})"
            )
        if self.use_output_rht and out_per_part % 128 != 0:
            raise ValueError(
                f"S4X-RPQ v1.1 with output RHT-128 requires N%128==0, got N={out_per_part}"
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
        sv = layer.sign_v128 if self.use_output_rht else None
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
    """Per-row symmetric INT8 embedding & fused 1-pass W8A16 LM head method."""

    supports_pre_processed_weights = True

    def __init__(self, quant_config: "S4XRPQConfig") -> None:
        load_s4x_cuda_ops()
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
        # Fused 1-pass CUDA W8A16 lm_head (0 temporary dequant buffer allocation,
        # CUDAGraph-safe, dynamic SymInt Meta-compatible) when K % 16 == 0.
        if (
            not _USE_PYTORCH_REF
            and x.is_cuda
            and layer.weight_i8.shape[1] % 16 == 0
            and x.dtype in (torch.bfloat16, torch.float16)
            and hasattr(torch.ops, "s4x")
            and hasattr(torch.ops.s4x, "int8_linear")
        ):
            return torch.ops.s4x.int8_linear(
                x, layer.weight_i8, layer.scale_f32, bias
            )

        # Fallback: overflow-proof chunked FP32 row-dequantization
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


@register_quantization_config("s4x-rpq-v1.1")
@register_quantization_config("s4x_rpq")
class S4XRPQConfig(QuantizationConfig):
    """vLLM QuantizationConfig for S4X-RPQ v1.1 CUDA (sm_86) checkpoints."""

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
        self._m5_aliases_built = False
        self._m5_linear_aliases: dict[str, dict[str, Any]] = {}
        self._m5_moe_aliases: dict[str, dict[str, dict[str, Any]]] = {}

    def get_name(self) -> str:
        return "s4x-rpq-v1.1"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 86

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
        if user_quant in ("s4x-rpq-v1.1", "s4x_rpq"):
            return user_quant
        qm = hf_quant_cfg.get("quant_method", "")
        fmt = hf_quant_cfg.get("format", hf_quant_cfg.get("format_version", ""))
        if qm in ("s4x-rpq-v1.1", "s4x_rpq") or fmt == "s4x-rpq-v1.1":
            return "s4x-rpq-v1.1"
        return None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "S4XRPQConfig":
        rot = config.get("rotation", {})
        seeds = rot.get("seeds", {})
        layers = config.get("layers", {})
        default_profile = config.get("default_profile")
        if not default_profile:
            for info in layers.values():
                if isinstance(info, dict) and "profile" in info:
                    default_profile = info["profile"]
                    break
        if not default_profile:
            n_bins = int(config.get("n_bins", 256))
            default_profile = "rpq_4p0" if n_bins == 1024 else "rpq_3p0"

        act_mode = os.environ.get("S4X_ACT_MODE") or config.get("act_mode", "a8_tok")
        if act_mode not in ("a8_tok", "a8_b128"):
            raise ValueError(
                f"Unsupported S4X_ACT_MODE={act_mode!r}; expected 'a8_tok' or 'a8_b128'"
            )

        return cls(
            default_profile=default_profile,
            act_mode=act_mode,
            ple_embed_dtype=config.get("ple_embed_dtype", "int8_per_row"),
            seed_u128=int(seeds.get("u128", 20261226)),
            seed_v128=int(seeds.get("v128", 20261227)),
            use_output_rht=bool(rot.get("use_output_rht", True)),
            layers=layers,
            ignored_layers=config.get("ignored_layers", []),
        )

    def _ensure_manifest_loaded(self) -> None:
        """
        When --config-format mistral overrides hf_config.quantization_config from
        params.json, vLLM passes that dict (without 'layers') into from_config()
        instead of reading s4x_manifest.json. Lazily load s4x_manifest.json from
        the active model directory so per-layer profiles (e.g. rpq_4p0 vs rpq_3p0,
        and unquantized gate/indexer.wq_b) and act_mode are always 100% exact.
        """
        if self.layers:
            return
        try:
            import json
            from pathlib import Path

            cfg = get_current_vllm_config()
            model_path = getattr(getattr(cfg, "model_config", None), "model", None)
            if not model_path:
                return
            man_path = Path(str(model_path)) / "s4x_manifest.json"
            if not man_path.is_file():
                return
            man = json.loads(man_path.read_text())
            layers = man.get("layers", {})
            if layers:
                self.layers = layers
            if man.get("default_profile"):
                self.default_profile = man["default_profile"]
            if not os.environ.get("S4X_ACT_MODE") and man.get("act_mode"):
                self.act_mode = man["act_mode"]
            if man.get("ple_embed_dtype"):
                self.ple_embed_dtype = man["ple_embed_dtype"]
            rot = man.get("rotation", {})
            seeds = rot.get("seeds", {})
            if "u128" in seeds:
                self.seed_u128 = int(seeds["u128"])
            if "v128" in seeds:
                self.seed_v128 = int(seeds["v128"])
            if "use_output_rht" in rot:
                self.use_output_rht = bool(rot["use_output_rht"])
            if man.get("ignored_layers"):
                self.ignored_layers.update(man["ignored_layers"])
        except Exception:
            pass

    def _ensure_m5_aliases(self) -> None:
        self._ensure_manifest_loaded()
        if self._m5_aliases_built or not self.layers:
            return
        from .mistral5_s4x import build_mistral5_manifest_aliases

        lin, moe = build_mistral5_manifest_aliases(self.layers)
        if lin or moe:
            self._m5_linear_aliases = lin
            self._m5_moe_aliases = moe
            self._m5_aliases_built = True

    def _resolve_layer_spec(self, prefix: str) -> tuple[str | None, bool]:
        """Return (profile_or_None, use_output_rht) for a linear prefix."""
        self._ensure_m5_aliases()
        if prefix in self.ignored_layers:
            return None, self.use_output_rht
        if prefix in self.layers:
            info = self.layers[prefix]
            if isinstance(info, dict) and "profile" in info:
                return (
                    info["profile"],
                    bool(info.get("use_output_rht", self.use_output_rht)),
                )
        if self._m5_linear_aliases:
            for cand_prefix in (
                prefix,
                prefix.removeprefix("language_model."),
                prefix.removeprefix("draft_model."),
                prefix.removeprefix("mtp."),
            ):
                if cand_prefix in self._m5_linear_aliases:
                    info = self._m5_linear_aliases[cand_prefix]
                    if "profile" in info:
                        return (
                            info["profile"],
                            bool(info.get("use_output_rht", self.use_output_rht)),
                        )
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
                        return None, self.use_output_rht
                    if cand in self.layers and isinstance(self.layers[cand], dict):
                        info = self.layers[cand]
                        if "profile" in info:
                            return (
                                info["profile"],
                                bool(info.get("use_output_rht", self.use_output_rht)),
                            )
        if self.layers:
            return None, self.use_output_rht
        return self.default_profile, self.use_output_rht

    def _resolve_moe_spec(self, prefix: str) -> tuple[str, str, bool]:
        """Return (profile_w1, profile_w2, use_output_rht) for a RoutedExperts prefix."""
        self._ensure_m5_aliases()
        for cand_prefix in (
            prefix,
            prefix.removeprefix("language_model."),
            prefix.removeprefix("draft_model."),
            prefix.removeprefix("mtp."),
        ):
            if cand_prefix in self._m5_moe_aliases:
                entry = self._m5_moe_aliases[cand_prefix]
                i1 = entry.get("w1", {})
                i2 = entry.get("w2", i1)
                return (
                    i1.get("profile", self.default_profile),
                    i2.get("profile", self.default_profile),
                    bool(i2.get("use_output_rht", self.use_output_rht)),
                )
        return self.default_profile, self.default_profile, self.use_output_rht

    def get_quant_method(
        self,
        layer: nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, (VocabParallelEmbedding, ParallelLMHead)):
            if self.ple_embed_dtype == "int8_per_row" and prefix not in self.ignored_layers:
                return S4XRPQEmbeddingMethod(self)
            return UnquantizedEmbeddingMethod()

        try:
            from vllm.model_executor.layers.fused_moe import RoutedExperts
            if isinstance(layer, RoutedExperts):
                from .mistral5_s4x import S4XRPQMoEMethod

                p1, p2, use_out_rht = self._resolve_moe_spec(prefix)
                return S4XRPQMoEMethod(
                    self,
                    layer.moe_config,
                    profile_w1=p1,
                    profile_w2=p2,
                    use_output_rht=use_out_rht,
                )
        except Exception:
            pass

        if isinstance(layer, LinearBase):
            profile, use_out_rht = self._resolve_layer_spec(prefix)
            if profile is None:
                return UnquantizedLinearMethod()
            in_sz = getattr(
                layer, "input_size_per_partition", getattr(layer, "input_size", 0)
            )
            out_sz = getattr(
                layer, "output_size_per_partition", getattr(layer, "output_size", 0)
            )
            if in_sz < 128 or (in_sz % 128 != 0) or out_sz < 16 or (out_sz % 16 != 0):
                return UnquantizedLinearMethod()
            if use_out_rht and (out_sz < 128 or out_sz % 128 != 0):
                return UnquantizedLinearMethod()
            return S4XRPQLinearMethod(self, profile=profile, use_output_rht=use_out_rht)

        return None


_install_vocab_embed_hook()
_install_align_pad_filter()
try:
    from .mistral5_s4x import install_mistral5_s4x_hooks
    install_mistral5_s4x_hooks()
except Exception:
    pass
