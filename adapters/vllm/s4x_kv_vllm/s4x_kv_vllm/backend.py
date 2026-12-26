"""vLLM V1 AttentionBackend for S4X-KV v1 (Page-64 Online 4-Bit KV Compression)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

try:
    from vllm.v1.attention.backend import (
        AttentionBackend,
        AttentionCGSupport,
        AttentionImpl,
        AttentionLayer,
        AttentionMetadataBuilder,
        AttentionType,
        CommonAttentionMetadata,
    )
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    _HAS_VLLM = True
except ImportError:  # pragma: no cover - allows offline import checks without vLLM
    _HAS_VLLM = False

    class AttentionBackend:  # type: ignore[no-redef]
        pass

    class AttentionImpl:  # type: ignore[no-redef]
        pass

    class AttentionMetadataBuilder:  # type: ignore[no-redef]
        pass

    class AttentionCGSupport:  # type: ignore[no-redef]
        UNIFORM_SINGLE_TOKEN_DECODE = "UNIFORM_SINGLE_TOKEN_DECODE"

    class AttentionType:  # type: ignore[no-redef]
        DECODER = "decoder"

    AttentionLayer = Any  # type: ignore[misc,assignment]
    CommonAttentionMetadata = Any  # type: ignore[misc,assignment]
    AttentionBackendEnum = None  # type: ignore[assignment]
    register_backend = None  # type: ignore[assignment]


PAGE_TOKENS = 64
DEFAULT_SINK_TOKENS = 4
DEFAULT_WINDOW_TOKENS = 128


@dataclass
class S4XKVPool:
    """5-tensor naturally coalesced S4X-KV v1 paged memory pool."""

    k_q: torch.Tensor
    k_mu: torch.Tensor
    k_rms: torch.Tensor
    v_q: torch.Tensor
    v_rms: torch.Tensor
    num_pages: int
    num_kv_heads: int
    head_dim: int
    rot_v: int
    next_free_page: int = 0

    @classmethod
    def allocate(
        cls,
        num_pages: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str = "cuda",
    ) -> "S4XKVPool":
        if head_dim not in (64, 128, 256, 512):
            raise ValueError(f"Unsupported S4X-KV head_dim={head_dim}; expected one of 64, 128, 256, 512")
        rot_v = 128 if (head_dim % 128 == 0) else 64
        n_groups = head_dim // rot_v
        dev = torch.device(device)
        return cls(
            k_q=torch.zeros((num_pages, num_kv_heads, head_dim, 32), dtype=torch.uint8, device=dev),
            k_mu=torch.zeros((num_pages, num_kv_heads, head_dim), dtype=torch.float16, device=dev),
            k_rms=torch.zeros((num_pages, num_kv_heads, head_dim), dtype=torch.float16, device=dev),
            v_q=torch.zeros((num_pages, num_kv_heads, PAGE_TOKENS, head_dim // 2), dtype=torch.uint8, device=dev),
            v_rms=torch.zeros((num_pages, num_kv_heads, PAGE_TOKENS, n_groups), dtype=torch.float16, device=dev),
            num_pages=num_pages,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rot_v=rot_v,
        )

    def alloc_page_ids(self, count: int, device: torch.device | None = None) -> torch.Tensor:
        if self.next_free_page + count > self.num_pages:
            raise RuntimeError(
                f"S4XKVPool exhausted: requested {count} pages, only "
                f"{self.num_pages - self.next_free_page} free of {self.num_pages}"
            )
        start = self.next_free_page
        self.next_free_page += count
        dev = device or self.k_q.device
        return torch.arange(start, start + count, dtype=torch.int32, device=dev)

    def seal_pages(
        self,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        page_ids: torch.Tensor,
    ) -> None:
        """Seal [P_s, H_kv, 64, D] fp16/bf16 K/V pages into this pool."""
        torch.ops.s4x_kv_v1.seal_page64(
            k_in.contiguous(),
            v_in.contiguous(),
            page_ids.to(dtype=torch.int32, device=self.k_q.device).contiguous(),
            self.k_q,
            self.k_mu,
            self.k_rms,
            self.v_q,
            self.v_rms,
        )


@dataclass
class S4XKVMetadata:
    """Attention metadata for S4X-KV v1 prefill and paged decode."""

    is_prefill: bool
    block_tables: torch.Tensor          # [B, max_pages] int32
    num_sealed_pages: torch.Tensor      # [B] int32
    k_tail: torch.Tensor | None = None  # [B, max_tail, H_kv, D] fp16/bf16 (sink + recent window)
    v_tail: torch.Tensor | None = None  # [B, max_tail, H_kv, D] fp16/bf16
    num_tail_tokens: torch.Tensor | None = None  # [B] int32
    sink_size: int = DEFAULT_SINK_TOKENS
    window_size: int = DEFAULT_WINDOW_TOKENS
    v_skip_unrot: int = 0
    kv_pool: S4XKVPool | None = None
    seq_lens: list[int] = field(default_factory=list)


class S4XKVMetadataBuilder(AttentionMetadataBuilder):
    """vLLM V1 metadata builder for S4X-KV v1."""

    _cudagraph_support: ClassVar[Any] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE if _HAS_VLLM else None
    )

    def __init__(
        self,
        kv_cache_spec: Any,
        layer_names: list[str],
        vllm_config: Any,
        device: torch.device,
    ) -> None:
        self.kv_cache_spec = kv_cache_spec
        self.layer_names = layer_names
        self.vllm_config = vllm_config
        self.device = device

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> S4XKVMetadata:
        _ = (common_prefix_len, fast_build)
        block_table = common_attn_metadata.block_table_tensor.to(dtype=torch.int32)
        seq_lens = common_attn_metadata.seq_lens
        num_reqs = int(common_attn_metadata.num_reqs)
        max_q_len = int(common_attn_metadata.max_query_len)
        is_prefill = max_q_len > 1

        # Pages available for sealing after excluding sink + active recent window
        reserved = DEFAULT_SINK_TOKENS + DEFAULT_WINDOW_TOKENS
        sealed_counts = torch.clamp((seq_lens[:num_reqs] - reserved) // PAGE_TOKENS, min=0).to(
            dtype=torch.int32
        )
        return S4XKVMetadata(
            is_prefill=is_prefill,
            block_tables=block_table[:num_reqs].contiguous(),
            num_sealed_pages=sealed_counts.contiguous(),
            sink_size=DEFAULT_SINK_TOKENS,
            window_size=DEFAULT_WINDOW_TOKENS,
        )


class S4XKVAttentionImpl(AttentionImpl):
    """S4X-KV v1 attention implementation supporting prefill+seal and paged decode."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        if head_size not in (64, 128, 256, 512):
            raise ValueError(f"S4X-KV v1 requires head_size in {{64,128,256,512}}, got {head_size}")
        if alibi_slopes is not None:
            raise ValueError("S4X-KV v1 does not support ALiBi slopes")
        if logits_soft_cap is not None and logits_soft_cap > 0:
            raise ValueError("S4X-KV v1 does not support logits soft cap")
        if attn_type != AttentionType.DECODER:
            raise ValueError(f"S4X-KV v1 supports DECODER attention only, got {attn_type}")

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale if scale > 0.0 else (1.0 / math.sqrt(head_size))
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        self.gqa_ratio = self.num_heads // self.num_kv_heads
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

    def _resolve_pool(self, kv_cache: Any, attn_metadata: S4XKVMetadata) -> S4XKVPool:
        if isinstance(kv_cache, S4XKVPool):
            return kv_cache
        if attn_metadata.kv_pool is not None:
            return attn_metadata.kv_pool
        raise ValueError(
            "S4XKVAttentionImpl requires an S4XKVPool via `kv_cache` or `attn_metadata.kv_pool`."
        )

    def _forward_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        pool: S4XKVPool,
        attn_metadata: S4XKVMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """
        Prefill via standard causal SDPA and seal completed middle 64-token pages
        into the S4X-KV v1 pool while preserving 4 sink + recent window tokens in tail.

        Expected shapes:
          query:  [B, T, H_q, D]  (or [T, H_q, D] for B=1)
          key:    [B, T, H_kv, D] (or [T, H_kv, D] for B=1)
          value:  [B, T, H_kv, D] (or [T, H_kv, D] for B=1)
        """
        unbatched = query.dim() == 3
        q = query.unsqueeze(0) if unbatched else query
        k = key.unsqueeze(0) if unbatched else key
        v = value.unsqueeze(0) if unbatched else value

        bsz, seq_len, h_q, head_dim = q.shape
        h_kv = k.shape[2]

        # 1. Exact causal SDPA for prefill output
        q_bh = q.transpose(1, 2)  # [B, H_q, T, D]
        k_bh = k.transpose(1, 2)  # [B, H_kv, T, D]
        v_bh = v.transpose(1, 2)  # [B, H_kv, T, D]
        if self.gqa_ratio > 1:
            k_exp = k_bh.repeat_interleave(self.gqa_ratio, dim=1)
            v_exp = v_bh.repeat_interleave(self.gqa_ratio, dim=1)
        else:
            k_exp, v_exp = k_bh, v_bh

        attn_out = F.scaled_dot_product_attention(
            q_bh, k_exp, v_exp, is_causal=True, scale=self.scale
        ).transpose(1, 2).contiguous()  # [B, T, H_q, D]

        # 2. Seal completed middle 64-token pages (after sink, before recent window)
        sink = max(0, attn_metadata.sink_size)
        win = max(0, attn_metadata.window_size)
        max_sealable = max(0, seq_len - sink - win)
        num_pages_per_seq = max_sealable // PAGE_TOKENS
        sealed_tok_end = sink + num_pages_per_seq * PAGE_TOKENS

        if num_pages_per_seq > 0:
            # Slice middle [B, num_pages_per_seq * 64, H_kv, D] -> [B * P, H_kv, 64, D]
            k_mid = k[:, sink:sealed_tok_end, :, :].reshape(
                bsz * num_pages_per_seq, PAGE_TOKENS, h_kv, head_dim
            ).transpose(1, 2).contiguous()
            v_mid = v[:, sink:sealed_tok_end, :, :].reshape(
                bsz * num_pages_per_seq, PAGE_TOKENS, h_kv, head_dim
            ).transpose(1, 2).contiguous()

            page_ids = pool.alloc_page_ids(bsz * num_pages_per_seq, device=q.device)
            pool.seal_pages(k_mid, v_mid, page_ids)

            if attn_metadata.block_tables.shape[1] < num_pages_per_seq:
                raise ValueError("block_tables max_pages is smaller than sealed prefill pages")
            attn_metadata.block_tables[:bsz, :num_pages_per_seq] = page_ids.view(bsz, num_pages_per_seq)
            attn_metadata.num_sealed_pages[:bsz] = num_pages_per_seq
        else:
            attn_metadata.num_sealed_pages[:bsz] = 0

        # 3. Populate unquantized tail buffer: [0..sink) + [sealed_tok_end..seq_len)
        if attn_metadata.k_tail is not None and attn_metadata.v_tail is not None and attn_metadata.num_tail_tokens is not None:
            actual_sink = min(sink, seq_len)
            recent_start = max(actual_sink, sealed_tok_end)
            recent_len = seq_len - recent_start
            tail_len = actual_sink + recent_len
            if tail_len > attn_metadata.k_tail.shape[1]:
                raise ValueError(
                    f"Tail buffer capacity {attn_metadata.k_tail.shape[1]} < required {tail_len}"
                )
            if actual_sink > 0:
                attn_metadata.k_tail[:bsz, :actual_sink] = k[:, :actual_sink]
                attn_metadata.v_tail[:bsz, :actual_sink] = v[:, :actual_sink]
            if recent_len > 0:
                attn_metadata.k_tail[:bsz, actual_sink:tail_len] = k[:, recent_start:seq_len]
                attn_metadata.v_tail[:bsz, actual_sink:tail_len] = v[:, recent_start:seq_len]
            attn_metadata.num_tail_tokens[:bsz] = tail_len

        res = attn_out.squeeze(0) if unbatched else attn_out
        if output is not None:
            output.copy_(res)
            return output
        return res

    def _forward_decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        pool: S4XKVPool,
        attn_metadata: S4XKVMetadata,
        output: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Single-token decode step:
          1. Optional KV update into tail buffer (and auto-seal a 64-token page when
             non-sink tail reaches window_size + 64).
          2. Dispatch torch.ops.s4x_kv_v1.paged_decode.
        """
        q = query.contiguous()  # [B, H_q, D]
        bsz = q.shape[0]

        if (
            key is not None
            and value is not None
            and attn_metadata.k_tail is not None
            and attn_metadata.v_tail is not None
            and attn_metadata.num_tail_tokens is not None
        ):
            k_new = key.view(bsz, self.num_kv_heads, self.head_size)
            v_new = value.view(bsz, self.num_kv_heads, self.head_size)
            sink = max(0, attn_metadata.sink_size)
            win = max(0, attn_metadata.window_size)

            # Append new token to tail for each sequence; seal oldest 64 non-sink tokens if full
            counts = attn_metadata.num_tail_tokens[:bsz].tolist()
            sealed = attn_metadata.num_sealed_pages[:bsz].tolist()
            for b in range(bsz):
                pos = int(counts[b])
                attn_metadata.k_tail[b, pos] = k_new[b]
                attn_metadata.v_tail[b, pos] = v_new[b]
                pos += 1
                if pos >= sink + win + PAGE_TOKENS:
                    # Seal 64 tokens right after sink: [sink : sink + 64]
                    k_page = attn_metadata.k_tail[b, sink : sink + PAGE_TOKENS].transpose(0, 1).unsqueeze(0).contiguous()
                    v_page = attn_metadata.v_tail[b, sink : sink + PAGE_TOKENS].transpose(0, 1).unsqueeze(0).contiguous()
                    pid = pool.alloc_page_ids(1, device=q.device)
                    pool.seal_pages(k_page, v_page, pid)
                    attn_metadata.block_tables[b, sealed[b]] = pid[0]
                    sealed[b] += 1
                    # Shift remaining recent tokens down to [sink : pos - 64]
                    rem = pos - (sink + PAGE_TOKENS)
                    if rem > 0:
                        attn_metadata.k_tail[b, sink : sink + rem].copy_(
                            attn_metadata.k_tail[b, sink + PAGE_TOKENS : pos].clone()
                        )
                        attn_metadata.v_tail[b, sink : sink + rem].copy_(
                            attn_metadata.v_tail[b, sink + PAGE_TOKENS : pos].clone()
                        )
                    pos = sink + rem
                counts[b] = pos

            attn_metadata.num_tail_tokens[:bsz] = torch.tensor(counts, dtype=torch.int32, device=q.device)
            attn_metadata.num_sealed_pages[:bsz] = torch.tensor(sealed, dtype=torch.int32, device=q.device)

        out = torch.ops.s4x_kv_v1.paged_decode(
            q,
            pool.k_q,
            pool.k_mu,
            pool.k_rms,
            pool.v_q,
            pool.v_rms,
            attn_metadata.block_tables.contiguous(),
            attn_metadata.num_sealed_pages.contiguous(),
            attn_metadata.k_tail.contiguous() if attn_metadata.k_tail is not None else None,
            attn_metadata.v_tail.contiguous() if attn_metadata.v_tail is not None else None,
            attn_metadata.num_tail_tokens.contiguous() if attn_metadata.num_tail_tokens is not None else None,
            float(self.scale),
            int(attn_metadata.v_skip_unrot),
        )
        if output is not None:
            output.copy_(out)
            return output
        return out

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Any,
        attn_metadata: S4XKVMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (layer, output_scale, output_block_scale)
        pool = self._resolve_pool(kv_cache, attn_metadata)
        if attn_metadata.is_prefill:
            return self._forward_prefill(query, key, value, pool, attn_metadata, output)
        return self._forward_decode(query, key, value, pool, attn_metadata, output)


class S4XKVAttentionBackend(AttentionBackend):
    """vLLM V1 AttentionBackend for S4X-KV v1 (block_size = 64)."""

    block_size: ClassVar[int] = PAGE_TOKENS
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[Any]] = ["auto", "float16", "bfloat16"]
    supported_head_sizes: ClassVar[list[int]] = [64, 128, 256, 512]

    @staticmethod
    def get_name() -> str:
        return "S4X_KV_V1"

    @staticmethod
    def get_impl_cls() -> type[S4XKVAttentionImpl]:
        return S4XKVAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[S4XKVMetadataBuilder]:
        return S4XKVMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return list(cls.supported_head_sizes)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> list[int]:
        _ = kv_cache_spec
        return [PAGE_TOKENS]

    @classmethod
    def register(cls) -> Any:
        return register()


def register() -> Any:
    """Register S4XKVAttentionBackend with vLLM V1's attention backend registry."""
    if not _HAS_VLLM:
        raise RuntimeError("vLLM V1 is not installed in this environment")
    class_path = f"{S4XKVAttentionBackend.__module__}.{S4XKVAttentionBackend.__qualname__}"
    if hasattr(AttentionBackendEnum, "S4X_KV_V1"):
        register_backend(AttentionBackendEnum.S4X_KV_V1, class_path)
        return AttentionBackendEnum.S4X_KV_V1
    register_backend("S4X_KV_V1", class_path)
    return AttentionBackendEnum.S4X_KV_V1
