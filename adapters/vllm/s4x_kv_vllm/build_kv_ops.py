#!/usr/bin/env python3
"""Build script for S4X-KV v1 PyTorch extension (_s4x_kv_v1_ops.so) on CUDA (sm_86) or ROCm (gfx1200)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import torch
from torch.utils.cpp_extension import include_paths as torch_include_paths
from torch.utils.cpp_extension import library_paths as torch_library_paths
from torch.utils.cpp_extension import load


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def build_rocm(arch: str = "gfx1200", verbose: bool = True) -> pathlib.Path:
    adapter_root = pathlib.Path(__file__).resolve().parent
    repo_root = adapter_root.parents[2]
    kernels_dir = repo_root / "kernels"
    rocm_dir = kernels_dir / "rocm_gfx1200"
    csrc_dir = adapter_root / "csrc"
    out_dir = adapter_root / "s4x_kv_vllm" / "_ext"
    out_dir.mkdir(parents=True, exist_ok=True)

    hipcc = os.environ.get("HIPCC", "hipcc")
    rocm_lib_dirs = []
    for env_k in ("ROCM_PATH", "ROCM_LIBS"):
        val = os.environ.get(env_k)
        if val:
            p = pathlib.Path(val)
            rocm_lib_dirs.append(str(p / "lib" if (p / "lib").is_dir() else p))
    for cand in (
        "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_libraries/lib",
        "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/lib",
    ):
        if pathlib.Path(cand).is_dir() and cand not in rocm_lib_dirs:
            rocm_lib_dirs.append(cand)

    kern_o = out_dir / "s4x_kv_v1_gfx1200.o"
    ops_o = out_dir / "s4x_kv_torch_ops_rocm.o"
    so_path = out_dir / "_s4x_kv_v1_ops.so"

    hip_cmd = [
        hipcc, "-O3", "-std=c++17", f"--offload-arch={arch}", "-fPIC",
        f"-I{kernels_dir}", f"-I{rocm_dir}",
        "-c", str(rocm_dir / "s4x_kv_v1_gfx1200.hip"), "-o", str(kern_o),
    ]
    if verbose:
        print("Running:", " ".join(hip_cmd), flush=True)
    subprocess.check_call(hip_cmd)

    cxx = os.environ.get("CXX", "g++")
    inc_flags = [f"-I{p}" for p in torch_include_paths(device_type="cuda")] + [
        f"-I{kernels_dir}", f"-I{rocm_dir}",
    ]
    for cand in (
        "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/include",
        "/opt/rocm/include",
    ):
        if pathlib.Path(cand).is_dir():
            inc_flags.append(f"-I{cand}")
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    ops_cmd = [
        cxx, "-O3", "-std=c++20", "-fPIC", "-Wall",
        "-DS4X_KV_USE_ROCM=1", "-DUSE_ROCM=1", "-D__HIP_PLATFORM_AMD__=1",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *inc_flags,
        "-c", str(csrc_dir / "s4x_kv_torch_ops.cpp"), "-o", str(ops_o),
    ]
    if verbose:
        print("Running:", " ".join(ops_cmd), flush=True)
    subprocess.check_call(ops_cmd)

    lib_flags = []
    for lp in torch_library_paths(device_type="cuda") + rocm_lib_dirs:
        lib_flags += [f"-L{lp}", f"-Wl,-rpath,{lp}"]
    link_cmd = [
        hipcc, f"--offload-arch={arch}", "-shared",
        str(ops_o), str(kern_o),
        *lib_flags,
        "-ltorch", "-ltorch_cpu", "-ltorch_hip", "-lc10", "-lc10_hip", "-lamdhip64", "-lm",
        "-o", str(so_path),
    ]
    if verbose:
        print("Running:", " ".join(link_cmd), flush=True)
    subprocess.check_call(link_cmd)
    return so_path


def build_extension(arch: str = "", verbose: bool = True) -> pathlib.Path:
    if _is_rocm():
        return build_rocm(arch=arch or os.environ.get("S4X_KV_ROCM_ARCH", "gfx1200"), verbose=verbose)

    arch = arch or os.environ.get("S4X_KV_CUDA_ARCH", "8.6")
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
    arch = sys.argv[1] if len(sys.argv) > 1 else ""
    path = build_extension(arch=arch, verbose=True)
    print(f"Built S4X-KV v1 PyTorch ops library: {path}")
