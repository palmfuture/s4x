#!/usr/bin/env python3
"""
Build s4x_vllm_cuda/_s4x_cuda_ops.so compiling:
  - s4x_ref_decoder_v1p1.c    (normative v1.1 symmetric s8 table initializers)
  - s4x_gemm_v1p1_sm86.cu     (sm_86 Ampere CUDA kernels, -arch=sm_86 -O3 --use_fast_math)
  - csrc/s4x_fast_ops_sm86.cu (fused 1-pass W8A16 lm_head + native BF16 RHT-128 quant + fast FP16->BF16)
  - csrc/s4x_torch_ops_cuda.cpp (PyTorch custom ops: torch.ops.s4x.{linear_v1p1,int8_linear} + SymInt Meta)
Clean-Room 100%, Zero Spec Change vs FORMAT_v1p1.md.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, include_paths, library_paths


def _locate_dir(env_var: str, candidates: list[Path], required_file: str) -> Path:
    env_val = os.environ.get(env_var, "")
    if env_val:
        p = Path(env_val).resolve()
        if (p / required_file).is_file():
            return p
        raise FileNotFoundError(f"{env_var}={p} does not contain {required_file}")
    for cand in candidates:
        p = cand.resolve()
        if (p / required_file).is_file():
            return p
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not locate {required_file} (tried: {tried})")


def _is_up_to_date(out_obj: Path, deps: list[Path]) -> bool:
    if not out_obj.is_file():
        return False
    out_mtime = out_obj.stat().st_mtime
    return all(d.is_file() and d.stat().st_mtime <= out_mtime for d in deps)


def main() -> None:
    force = "--force" in sys.argv
    root = Path(__file__).resolve().parent
    parent = root.parent

    kernels_dir = _locate_dir(
        "S4X_KERNELS_DIR",
        [
            root.parents[2] / "kernels",
            root / "kernels",
            parent / "rht64",
            parent / "kernels",
            parent.parent / "s4x-repo" / "kernels",
        ],
        "s4x_v1p1_common.h",
    )
    cuda_sm86_dir = kernels_dir / "cuda_sm86"
    if not (cuda_sm86_dir / "s4x_gemm_v1p1_sm86.cu").is_file():
        if (kernels_dir / "s4x_gemm_v1p1_sm86.cu").is_file():
            cuda_sm86_dir = kernels_dir
        else:
            raise FileNotFoundError(f"Missing s4x_gemm_v1p1_sm86.cu under {kernels_dir}")

    ref_dir = _locate_dir(
        "S4X_REF_DIR",
        [
            root.parents[2] / "reference",
            root / "reference",
            parent / "rht64" / "reference",
            parent / "reference",
            parent.parent / "s4x-repo" / "reference",
        ],
        "s4x_ref_decoder_v1p1.c",
    )

    nvcc = shutil.which("nvcc")
    if not nvcc and CUDA_HOME:
        cand = Path(CUDA_HOME) / "bin" / "nvcc"
        if cand.is_file():
            nvcc = str(cand)
    if not nvcc:
        raise RuntimeError("nvcc not found in PATH or CUDA_HOME")

    cuda_home = Path(CUDA_HOME) if CUDA_HOME else Path(nvcc).resolve().parent.parent
    cuda_inc = cuda_home / "include"
    cuda_lib = cuda_home / "lib64"

    build_dir = root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    out_so = root / "s4x_vllm_cuda" / "_s4x_cuda_ops.so"

    ref_c = ref_dir / "s4x_ref_decoder_v1p1.c"
    gemm_cu = cuda_sm86_dir / "s4x_gemm_v1p1_sm86.cu"
    moe_cu = cuda_sm86_dir / "s4x_fused_moe_v1p1_sm86.cu"
    fast_cu = root / "csrc" / "s4x_fast_ops_sm86.cu"
    fast_h = root / "csrc" / "s4x_fast_ops_sm86.h"
    ops_cpp = root / "csrc" / "s4x_torch_ops_cuda.cpp"

    ref_o = build_dir / "s4x_ref_decoder_v1p1.o"
    gemm_o = build_dir / "s4x_gemm_v1p1_sm86.o"
    moe_o = build_dir / "s4x_fused_moe_v1p1_sm86.o"
    fast_o = build_dir / "s4x_fast_ops_sm86.o"
    ops_o = build_dir / "s4x_torch_ops_cuda.o"

    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    py_inc = sysconfig.get_path("include")
    torch_incs = include_paths(device_type="cuda")
    torch_libs = library_paths(device_type="cuda")

    # 1. Compile normative C99 table initializer
    if force or not _is_up_to_date(ref_o, [ref_c, ref_dir / "s4x_ref_decoder_v1p1.h"]):
        cmd_ref = [
            "gcc",
            "-O3",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-fPIC",
            f"-I{ref_dir}",
            "-c",
            str(ref_c),
            "-o",
            str(ref_o),
        ]
        print("Compiling ref tables:", " ".join(cmd_ref))
        subprocess.check_call(cmd_ref)
    else:
        print("Up-to-date:", ref_o)

    # 2. Compile sm_86 CUDA GEMM kernel object
    cu_deps = [
        gemm_cu,
        cuda_sm86_dir / "s4x_gemm_v1p1_sm86.h",
        kernels_dir / "s4x_v1p1_common.h",
        ref_dir / "s4x_ref_decoder_v1p1.h",
    ]
    if force or not _is_up_to_date(gemm_o, cu_deps):
        cmd_cu = [
            nvcc,
            "-arch=sm_86",
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC,-Wall,-Wextra",
            "-Xptxas",
            "-v",
            f"-I{kernels_dir}",
            f"-I{cuda_sm86_dir}",
            f"-I{ref_dir}",
            "-c",
            str(gemm_cu),
            "-o",
            str(gemm_o),
        ]
        print("Compiling sm_86 CUDA GEMM kernels:", " ".join(cmd_cu))
        subprocess.check_call(cmd_cu)
    else:
        print("Up-to-date:", gemm_o)

    # 2b. Compile sm_86 CUDA Fused MoE kernel object
    moe_deps = [
        moe_cu,
        cuda_sm86_dir / "s4x_fused_moe_v1p1_sm86.h",
        cuda_sm86_dir / "s4x_gemm_v1p1_sm86.h",
        kernels_dir / "s4x_v1p1_common.h",
        ref_dir / "s4x_ref_decoder_v1p1.h",
    ]
    if force or not _is_up_to_date(moe_o, moe_deps):
        cmd_moe = [
            nvcc,
            "-arch=sm_86",
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC,-Wall,-Wextra",
            "-Xptxas",
            "-v",
            f"-I{kernels_dir}",
            f"-I{cuda_sm86_dir}",
            f"-I{ref_dir}",
            "-c",
            str(moe_cu),
            "-o",
            str(moe_o),
        ]
        print("Compiling sm_86 CUDA Fused MoE kernels:", " ".join(cmd_moe))
        subprocess.check_call(cmd_moe)
    else:
        print("Up-to-date:", moe_o)

    # 3. Compile sm_86 fast ops (fused W8A16 lm_head + native BF16 RHT-128 quant + FP16->BF16)
    fast_deps = [
        fast_cu,
        fast_h,
        kernels_dir / "s4x_v1p1_common.h",
    ]
    if force or not _is_up_to_date(fast_o, fast_deps):
        cmd_fast = [
            nvcc,
            "-arch=sm_86",
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "-Xcompiler",
            "-fPIC,-Wall,-Wextra",
            "-Xptxas",
            "-v",
            f"-I{kernels_dir}",
            f"-I{root / 'csrc'}",
            "-c",
            str(fast_cu),
            "-o",
            str(fast_o),
        ]
        print("Compiling sm_86 CUDA fast ops:", " ".join(cmd_fast))
        subprocess.check_call(cmd_fast)
    else:
        print("Up-to-date:", fast_o)

    # 4. Compile PyTorch C++ custom op binding
    inc_dirs = [
        py_inc,
        str(kernels_dir),
        str(cuda_sm86_dir),
        str(ref_dir),
        str(root / "csrc"),
        str(cuda_inc),
        *torch_incs,
    ]
    cmd_cpp = [
        "g++",
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        "-DTORCH_EXTENSION_NAME=_s4x_cuda_ops",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        *[f"-I{d}" for d in inc_dirs if d],
        "-c",
        str(ops_cpp),
        "-o",
        str(ops_o),
    ]
    print("Compiling PyTorch C++ ops:", " ".join(cmd_cpp))
    subprocess.check_call(cmd_cpp)

    # 5. Link self-contained _s4x_cuda_ops.so
    lib_dirs = [str(cuda_lib), *torch_libs]
    cmd_link = [
        "g++",
        "-shared",
        "-fPIC",
        str(ref_o),
        str(gemm_o),
        str(moe_o),
        str(fast_o),
        str(ops_o),
        *[f"-L{d}" for d in lib_dirs if d and os.path.isdir(d)],
        *[f"-Wl,-rpath,{d}" for d in lib_dirs if d and os.path.isdir(d)],
        "-lcudart",
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_cuda",
        "-ltorch_python",
        "-lc10",
        "-lc10_cuda",
        "-lm",
        "-o",
        str(out_so),
    ]
    print("Linking:", " ".join(cmd_link))
    subprocess.check_call(cmd_link)
    print("Built:", out_so, f"({out_so.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
