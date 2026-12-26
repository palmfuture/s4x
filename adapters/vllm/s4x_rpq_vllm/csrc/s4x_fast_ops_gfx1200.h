/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Copyright 2026 S4X Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef S4X_FAST_OPS_GFX1200_H
#define S4X_FAST_OPS_GFX1200_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fused 1-pass W8A16 Linear (lm_head / int8_per_row):
 *   out[m, n] = (sum_k x[m, k] * (float)weight_i8[n, k]) * scale_f32[n] + bias[n]
 * dtype_is_bf16: 1 for bfloat16 x/bias/out, 0 for float16 x/bias/out.
 * Requires K % 16 == 0.
 */
hipError_t s4x_fast_int8_linear_gfx1200(
    const void *d_x,
    const int8_t *d_weight_i8,
    const float *d_scale_f32,
    const void *d_bias,
    void *d_out,
    int M, int N, int K,
    int dtype_is_bf16,
    hipStream_t stream
);

/* Native BF16 Fused Input RHT-128 + Dynamic INT8 Quantization (zero bf16->fp16 cast).
 * act_mode: 0 = a8_tok, 1 = a8_b128. Requires K % 128 == 0.
 */
hipError_t s4x_fast_rht128_quant_bf16_a8(
    const uint16_t *d_X_bf16,
    const int8_t *d_sign_u128,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    int act_mode,
    hipStream_t stream
);

/* Vectorized FP16 -> BF16 conversion (8 elements per thread, round-to-nearest-even). */
hipError_t s4x_fast_f16_to_bf16_vec(
    const __half *d_in_f16,
    uint16_t *d_out_bf16,
    int64_t numel,
    hipStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_FAST_OPS_GFX1200_H */
