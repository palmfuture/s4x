/*
 * Copyright 2026 palmfuture labs / S4X Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * S4X-RPQ v1.1 Blackwell (sm_121 / NVIDIA DGX Spark GB10) Tuned GEMM/GEMV Header
 *
 * Drop-in C-ABI compatible with s4x_gemm_v1p1_sm86.h, tuned specifically for
 * NVIDIA GB10 (sm_121: 48 SMs, 24 MiB L2, 100 KiB SMEM/SM, 243.5 GB/s cold-L2
 * LPDDR5X read ceiling, 153.6 TOPS INT8 Tensor Core ceiling).
 */
#ifndef S4X_GEMM_V1P1_SM121_H
#define S4X_GEMM_V1P1_SM121_H

#include "s4x_gemm_v1p1_sm86.h"

#ifdef __cplusplus
extern "C" {
#endif

/* NOTE: `_sm121_` entrypoints currently alias the `_sm86_` C-ABI symbols.
 * Build and load one target backend `.so` per process (do not link both
 * `libs4x_gemm_v1p1_sm86.so` and `libs4x_gemm_v1p1_sm121.so` into the same
 * process simultaneously). Native BF16 decode epilogue is currently sm_86-only. */
typedef s4x_v1p1_sm86_tables_t s4x_v1p1_sm121_tables_t;

/* Native sm_121 aliases pointing to the sm_121-tuned C-ABI implementations */
#define s4x_v1p1_sm121_init_tables          s4x_v1p1_sm86_init_tables
#define s4x_v1p1_sm121_free_tables          s4x_v1p1_sm86_free_tables
#define s4x_v1p1_sm121_gemm_s32             s4x_v1p1_sm86_gemm_s32
#define s4x_v1p1_sm121_gemm_f16             s4x_v1p1_sm86_gemm_f16
#define s4x_v1p1_sm121_fused_rht128_quant_a8 s4x_v1p1_sm86_fused_rht128_quant_a8
#define s4x_v1p1_sm121_rht128_unrot_f16     s4x_v1p1_sm86_rht128_unrot_f16
#define s4x_v1p1_sm121_gemm_f16_rht64       s4x_v1p1_sm86_gemm_f16_rht64
#define s4x_v1p1_sm121_fused_rht64_quant_a8 s4x_v1p1_sm86_fused_rht64_quant_a8
#define s4x_v1p1_sm121_rht64_unrot_f16      s4x_v1p1_sm86_rht64_unrot_f16

#ifdef __cplusplus
}
#endif

#endif /* S4X_GEMM_V1P1_SM121_H */
