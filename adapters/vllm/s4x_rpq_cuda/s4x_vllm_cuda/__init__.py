"""S4X-RPQ v1.1 Tuned vLLM NVIDIA CUDA (sm_86) quantization plugin (Clean-Room 100%).

Exports:
  - torch.ops.s4x.linear_v1p1      (native BF16/FP16 RHT-128 + static CUDAGraph scratch + SymInt Meta)
  - torch.ops.s4x.int8_linear      (fused 1-pass W8A16 lm_head + SymInt Meta)
  - torch.ops.s4x_v1p1.gemm_sm86   (backward-compatible alias)
"""

from __future__ import annotations

import glob
import importlib.util
from pathlib import Path
from typing import Any

import torch

_OPS_LOADED = False
_OPS_MOD: Any = None
_REGISTERED = False


def load_s4x_cuda_ops() -> Any:
    """Load the compiled _s4x_cuda_ops.so PyTorch custom op extension."""
    global _OPS_LOADED, _OPS_MOD
    if (
        _OPS_LOADED
        and hasattr(torch.ops, "s4x")
        and hasattr(torch.ops.s4x, "linear_v1p1")
        and hasattr(torch.ops.s4x, "int8_linear")
    ):
        return _OPS_MOD

    pkg_dir = Path(__file__).resolve().parent
    op_candidates = sorted(glob.glob(str(pkg_dir / "_s4x_cuda_ops*.so")))
    if not op_candidates:
        raise RuntimeError(
            f"Compiled _s4x_cuda_ops*.so not found in {pkg_dir}. Run build_ops.py first."
        )
    so_path = op_candidates[0]
    torch.ops.load_library(so_path)

    # Also import pybind11 module so init_tables() / free_tables() are accessible.
    spec = importlib.util.spec_from_file_location("_s4x_cuda_ops", so_path)
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _OPS_MOD = mod

    _OPS_LOADED = True
    return _OPS_MOD


def init_s4x_cuda_tables(device: int = -1) -> None:
    """Eagerly allocate normative v1.1 lookup tables and CUDAGraph scratch arena."""
    mod = load_s4x_cuda_ops()
    if mod is not None and torch.cuda.is_available():
        mod.init_tables(int(device))


def free_s4x_cuda_tables() -> None:
    """Free cached v1.1 lookup tables and fixed-address scratch arenas."""
    if _OPS_MOD is not None:
        _OPS_MOD.free_tables()


def register() -> None:
    """vLLM general_plugins entry point (executed in process0, engine core, and workers)."""
    global _REGISTERED
    if _REGISTERED:
        return
    load_s4x_cuda_ops()
    from . import quant_config  # noqa: F401
    from .mistral5_s4x import install_mistral5_s4x_hooks
    from .s4x_kv_sparse_mqa import install_s4x_kv_sparse_mqa_hooks
    install_mistral5_s4x_hooks()
    install_s4x_kv_sparse_mqa_hooks()
    _REGISTERED = True
