#!/usr/bin/env python3
"""Build script for S4X-KV v1 PyTorch CUDA extension (_s4x_kv_v1_ops.so)."""

from __future__ import annotations

import os
import pathlib
import sys
from torch.utils.cpp_extension import load


def build_extension(arch: str = "8.6", verbose: bool = True) -> pathlib.Path:
    adapter_root = pathlib.Path(__file__).resolve().parent
    repo_root = adapter_root.parents[2]
    kernels_dir = repo_root / "kernels"
    cuda_dir = kernels_dir / "cuda_sm86"
    csrc_dir = adapter_root / "csrc"
    out_dir = adapter_root / "s4x_kv_vllm" / "_ext"
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["TORCH_CUDA_ARCH_LIST"] = arch

    sources = [
        str(csrc_dir / "s4x_kv_torch_ops.cpp"),
        str(cuda_dir / "s4x_kv_v1_sm86.cu"),
    ]
    include_paths = [
        str(kernels_dir),
        str(cuda_dir),
    ]

    mod = load(
        name="_s4x_kv_v1_ops",
        sources=sources,
        extra_include_paths=include_paths,
        extra_cflags=["-O3", "-Wall"],
        extra_cuda_cflags=[
            "-O3",
            f"-arch=sm_{arch.replace('.', '')}",
            "-Xcompiler",
            "-Wall",
        ],
        build_directory=str(out_dir),
        is_python_module=False,
        verbose=verbose,
    )
    so_path = out_dir / "_s4x_kv_v1_ops.so"
    if not so_path.exists():
        matches = sorted(out_dir.glob("_s4x_kv_v1_ops*.so"))
        if matches:
            so_path = matches[0]
    _ = mod
    return so_path


if __name__ == "__main__":
    arch = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("S4X_KV_CUDA_ARCH", "8.6")
    path = build_extension(arch=arch, verbose=True)
    print(f"Built S4X-KV v1 PyTorch ops library: {path}")
