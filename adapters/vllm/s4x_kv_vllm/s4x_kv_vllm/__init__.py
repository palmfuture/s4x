"""S4X-KV v1 PyTorch CUDA ops & vLLM V1 AttentionBackend adapter."""

from __future__ import annotations

import pathlib
import torch

_OPS_LOADED = False


def load_ops(build_if_missing: bool = False) -> None:
    """Load the compiled _s4x_kv_v1_ops.so library registering torch.ops.s4x_kv_v1."""
    global _OPS_LOADED
    if _OPS_LOADED or hasattr(torch.ops, "s4x_kv_v1"):
        try:
            _ = torch.ops.s4x_kv_v1.paged_decode
            _OPS_LOADED = True
            return
        except AttributeError:
            pass

    pkg_dir = pathlib.Path(__file__).resolve().parent
    ext_dir = pkg_dir / "_ext"
    candidates = sorted(ext_dir.glob("_s4x_kv_v1_ops*.so")) if ext_dir.exists() else []
    if not candidates and build_if_missing:
        import sys

        adapter_root = pkg_dir.parent
        if str(adapter_root) not in sys.path:
            sys.path.insert(0, str(adapter_root))
        from build_kv_ops import build_extension

        so_path = build_extension(verbose=False)
        candidates = [so_path]

    if not candidates:
        raise RuntimeError(
            "S4X-KV v1 CUDA extension not built. Run `python3 build_kv_ops.py` first."
        )

    torch.ops.load_library(str(candidates[0]))
    _OPS_LOADED = True


from .backend import (  # noqa: E402
    S4XKVAttentionBackend,
    S4XKVAttentionImpl,
    S4XKVMetadata,
    S4XKVMetadataBuilder,
    S4XKVPool,
    register,
)

__all__ = [
    "load_ops",
    "register",
    "S4XKVPool",
    "S4XKVMetadata",
    "S4XKVMetadataBuilder",
    "S4XKVAttentionImpl",
    "S4XKVAttentionBackend",
]
