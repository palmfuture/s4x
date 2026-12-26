# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""Standalone clean-room S4X-RPQ v1.1 quantizer and 256 B-aligned exporter."""

from .s4x_trellis_encoder import (
    PROFILES,
    RHT_SEEDS,
    ProfileSpec,
    S4XProfile,
    TwoSidedRHT,
    build_s8_table,
    calibrate_unit,
    encode_strips,
    quantize_linear_weight,
    s4x_v1p1_init_s8_table_256,
    s4x_v1p1_init_s8_table_1024,
)
from .s4x_exporter import (
    RawTensor,
    build_manifest,
    quantize_per_row_symmetric_int8,
    read_safetensors_file,
    update_config_json,
    verify_aligned_safetensors,
    write_aligned_safetensors,
    write_manifest,
    write_sharded_aligned_safetensors,
)

__all__ = [
    "PROFILES",
    "RHT_SEEDS",
    "ProfileSpec",
    "S4XProfile",
    "TwoSidedRHT",
    "build_s8_table",
    "calibrate_unit",
    "encode_strips",
    "quantize_linear_weight",
    "s4x_v1p1_init_s8_table_256",
    "s4x_v1p1_init_s8_table_1024",
    "RawTensor",
    "build_manifest",
    "quantize_per_row_symmetric_int8",
    "read_safetensors_file",
    "update_config_json",
    "verify_aligned_safetensors",
    "write_aligned_safetensors",
    "write_manifest",
    "write_sharded_aligned_safetensors",
]
