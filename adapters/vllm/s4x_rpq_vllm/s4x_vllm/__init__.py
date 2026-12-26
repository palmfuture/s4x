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
"""S4X-RPQ v1.1 vLLM quantization plugin (Clean-Room 100%)."""

from __future__ import annotations

import ctypes
import glob
import os
from pathlib import Path

import torch

_OPS_LOADED = False
_REGISTERED = False

__all__ = ["load_s4x_ops", "register"]


def load_s4x_ops() -> None:
    """Load the S4X-RPQ v1.1 backend library (if external) and PyTorch custom ops."""
    global _OPS_LOADED
    if _OPS_LOADED and hasattr(torch.ops, "s4x") and hasattr(torch.ops.s4x, "linear_v1p1"):
        return

    pkg_dir = Path(__file__).resolve().parent
    # If built dynamically against libs4x_gemm_v1p1_gfx1200.so, load it with RTLD_GLOBAL first.
    lib_candidates: list[str] = [
        os.environ.get("S4X_GFX1200_LIB", ""),
        str(pkg_dir / "libs4x_gemm_v1p1_gfx1200.so"),
    ]
    if len(pkg_dir.parents) >= 4:
        lib_candidates.append(str(pkg_dir.parents[3] / "build" / "libs4x_gemm_v1p1_gfx1200.so"))
    for cand in lib_candidates:
        if cand and os.path.isfile(cand):
            ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
            break

    # Load compiled PyTorch custom-op shared library.
    op_candidates = sorted(glob.glob(str(pkg_dir / "_s4x_torch_ops*.so")))
    if not op_candidates:
        raise RuntimeError(
            f"Compiled _s4x_torch_ops*.so not found in {pkg_dir}. Run build_ops.py first."
        )
    torch.ops.load_library(op_candidates[0])
    _OPS_LOADED = True


def register() -> None:
    """vLLM general_plugins entry point (executed in process0, engine core, and workers)."""
    global _REGISTERED
    if _REGISTERED:
        return
    load_s4x_ops()
    # Importing quant_config registers @register_quantization_config("s4x_rpq")
    from . import quant_config  # noqa: F401
    _REGISTERED = True
