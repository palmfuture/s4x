#!/usr/bin/env python3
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
"""Build _s4x_torch_ops.so for S4X-RPQ v1.1 vLLM plugin (ROCm gfx1200; CUDA sm_86 ready)."""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _resolve_repo_root(adapter_root: Path) -> Path:
    env_root = os.environ.get("S4X_REPO_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    # adapters/vllm/s4x_rpq_vllm -> repo root is adapter_root.parents[2]
    return adapter_root.parents[2]


def build_rocm(arch: str = "gfx1200", verbose: bool = True) -> Path:
    adapter_root = Path(__file__).resolve().parent
    repo_root = _resolve_repo_root(adapter_root)
    kernels_dir = repo_root / "kernels"
    rocm_dir = kernels_dir / "rocm_gfx1200"
    ref_dir = repo_root / "reference"
    csrc_dir = adapter_root / "csrc"
    build_dir = adapter_root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    src_cpp = csrc_dir / "s4x_torch_ops.cpp"
    src_hip = csrc_dir / "s4x_fast_ops_gfx1200.hip"
    obj_hip = build_dir / "s4x_fast_ops_gfx1200.o"
    obj_cpp = build_dir / "s4x_torch_ops.o"
    out_so = adapter_root / "s4x_vllm" / "_s4x_torch_ops.so"

    hipcc = os.environ.get("HIPCC", "hipcc")
    cxx = os.environ.get("CXX", "g++")
    cc = os.environ.get("CC", "cc")
    s4x_lib_dir = os.environ.get("S4X_LIB_DIR", "").strip()

    inc_dirs: list[str] = [
        sysconfig.get_path("include") or "",
        str(csrc_dir),
        str(kernels_dir),
        str(rocm_dir),
        str(ref_dir),
        *include_paths(device_type="cuda"),
    ]
    extra_spec_dir = os.environ.get("S4X_SPEC_DIR", "").strip()
    if extra_spec_dir and extra_spec_dir not in inc_dirs:
        inc_dirs.append(extra_spec_dir)

    rocm_inc_cands = [
        "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/include",
        "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_core/include",
        "/opt/rocm/include",
    ]
    rocm_path = os.environ.get("ROCM_PATH", "").strip()
    if rocm_path:
        rocm_inc_cands.insert(0, str(Path(rocm_path) / "include"))
    for cand in rocm_inc_cands:
        if os.path.isdir(cand) and cand not in inc_dirs:
            inc_dirs.append(cand)

    lib_dirs: list[str] = []
    if s4x_lib_dir:
        lib_dirs.append(s4x_lib_dir)
    lib_dirs.extend(library_paths(device_type="cuda"))

    rocm_lib_cands: list[str] = []
    for env_k in ("ROCM_PATH", "ROCM_LIBS"):
        val = os.environ.get(env_k, "").strip()
        if val:
            p = Path(val)
            rocm_lib_cands.append(str(p / "lib" if (p / "lib").is_dir() else p))
    rocm_lib_cands.extend([
        "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_libraries/lib",
        "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_core/lib",
        "/opt/rocm/lib",
    ])
    for cand in rocm_lib_cands:
        if os.path.isdir(cand) and cand not in lib_dirs:
            lib_dirs.append(cand)

    # 1. Compile fast auxiliary HIP kernels (fused W8A16 lm_head, native BF16 RHT quant, vec f16->bf16)
    hip_cmd = [
        hipcc,
        "-O3",
        "-std=c++17",
        f"--offload-arch={arch}",
        "-fPIC",
        "-Wall",
        f"-I{csrc_dir}",
        f"-I{kernels_dir}",
        f"-I{rocm_dir}",
        "-c",
        str(src_hip),
        "-o",
        str(obj_hip),
    ]
    if verbose:
        print("Compiling HIP aux ops:", " ".join(hip_cmd), flush=True)
    subprocess.check_call(hip_cmd)

    # 2. Link against prebuilt libs4x_gemm_v1p1_gfx1200.so if S4X_LIB_DIR is set,
    #    otherwise compile s4x_gemm_v1p1_gfx1200.hip + reference/s4x_ref_decoder_v1p1.c directly.
    extra_objs: list[str] = []
    extra_libs: list[str] = []
    if s4x_lib_dir:
        prebuilt = Path(s4x_lib_dir) / "libs4x_gemm_v1p1_gfx1200.so"
        if not prebuilt.is_file():
            raise FileNotFoundError(
                f"S4X_LIB_DIR is set to {s4x_lib_dir}, but {prebuilt} was not found."
            )
        extra_libs.append("-ls4x_gemm_v1p1_gfx1200")
    else:
        gemm_src = rocm_dir / "s4x_gemm_v1p1_gfx1200.hip"
        ref_src = ref_dir / "s4x_ref_decoder_v1p1.c"
        if not gemm_src.is_file() or not ref_src.is_file():
            raise FileNotFoundError(
                f"Expected core sources at {gemm_src} and {ref_src} "
                "(or set S4X_LIB_DIR to a directory with libs4x_gemm_v1p1_gfx1200.so)."
            )
        obj_ref = build_dir / "s4x_ref_decoder_v1p1.o"
        obj_gemm = build_dir / "s4x_gemm_v1p1_gfx1200.o"

        ref_cmd = [
            cc,
            "-O3",
            "-std=c99",
            "-fPIC",
            f"-I{ref_dir}",
            "-c",
            str(ref_src),
            "-o",
            str(obj_ref),
        ]
        if verbose:
            print("Compiling C99 reference tables:", " ".join(ref_cmd), flush=True)
        subprocess.check_call(ref_cmd)

        gemm_cmd = [
            hipcc,
            "-O3",
            "-std=c++17",
            f"--offload-arch={arch}",
            "-fPIC",
            f"-I{ref_dir}",
            f"-I{kernels_dir}",
            f"-I{rocm_dir}",
            "-c",
            str(gemm_src),
            "-o",
            str(obj_gemm),
        ]
        if verbose:
            print("Compiling HIP core GEMM:", " ".join(gemm_cmd), flush=True)
        subprocess.check_call(gemm_cmd)

        extra_objs.extend([str(obj_gemm), str(obj_ref)])

    # 3. Compile PyTorch C++ custom ops
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    cpp_cmd = [
        cxx,
        "-O3",
        "-std=c++20",
        "-fPIC",
        "-Wall",
        "-D__HIP_PLATFORM_AMD__=1",
        "-DUSE_ROCM=1",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        "-DTORCH_EXTENSION_NAME=_s4x_torch_ops",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        *[f"-I{d}" for d in inc_dirs if d],
        "-c",
        str(src_cpp),
        "-o",
        str(obj_cpp),
    ]
    if verbose:
        print("Compiling C++ ops:", " ".join(cpp_cmd), flush=True)
    subprocess.check_call(cpp_cmd)

    # 4. Link with hipcc --offload-arch so device fatbins are linked cleanly
    link_cmd = [
        hipcc,
        f"--offload-arch={arch}",
        "-shared",
        str(obj_cpp),
        str(obj_hip),
        *extra_objs,
        *[f"-L{d}" for d in lib_dirs if d],
        *[f"-Wl,-rpath,{d}" for d in lib_dirs if d],
        *extra_libs,
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_python",
        "-lc10",
        "-lc10_hip",
        "-ltorch_hip",
        "-lamdhip64",
        "-lm",
        "-o",
        str(out_so),
    ]
    if verbose:
        print("Linking:", " ".join(link_cmd), flush=True)
    subprocess.check_call(link_cmd)
    if verbose:
        print("Built:", out_so, f"({out_so.stat().st_size} bytes)", flush=True)
    return out_so


def build_cuda(arch: str = "8.6", verbose: bool = True) -> Path:
    del arch, verbose
    raise NotImplementedError(
        "CUDA sm_86 PyTorch custom-op glue for s4x-rpq-vllm is not yet wired in this adapter "
        "(core sm_86 kernels live in kernels/cuda_sm86/s4x_gemm_v1p1_sm86.cu)."
    )


def build_extension(arch: str = "", verbose: bool = True) -> Path:
    if _is_rocm():
        return build_rocm(arch=arch or os.environ.get("S4X_ROCM_ARCH", "gfx1200"), verbose=verbose)
    return build_cuda(arch=arch or os.environ.get("S4X_CUDA_ARCH", "8.6"), verbose=verbose)


def main() -> None:
    arch = sys.argv[1] if len(sys.argv) > 1 else ""
    build_extension(arch=arch, verbose=True)


if __name__ == "__main__":
    main()
