/*
 * Copyright 2026 S4X-RPQ Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * S4X-RPQ v1.1 Pure C-ABI Fused MoE CUDA Kernel Header for NVIDIA Ampere (sm_86)
 * Normative v1.1 Specification:
 *   - V = 4, L = 14, H1 (1-mul SHA-256 sqrt-prime hash)
 *   - n_bins = 256  (256 B SMEM exact s8)   for 2.5 / 3.0 / 3.5 bpw
 *   - n_bins = 1024 (1,024 B SMEM exact s8) for 4.0 bpw
 *   - 4D expert-major weight packing:
 *       q_w1   : uint8  [E, N1/16, K1/64, strip_bytes(rate_w1)]
 *       s_row1 : float  [E, N1]
 *       q_w2   : uint8  [E, N2/16, K2/64, strip_bytes(rate_w2)]
 *       s_row2 : float  [E, N2]
 *   - Supports FP16 & BF16 I/O, a8_tok & a8_b128, CLAMPED_RELU2 & SWIGLU,
 *     optional output RHT-128 cancellation (d_sign_v128_w2 == NULL),
 *     zero dynamic allocation, and 100% CUDA-Graph capture safety.
 */
#ifndef S4X_FUSED_MOE_V1P1_SM86_H
#define S4X_FUSED_MOE_V1P1_SM86_H

#include "s4x_v1p1_common.h"
#include "s4x_gemm_v1p1_sm86.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define S4X_MOE_V1P1_MAX_EXPERTS 1024

typedef enum {
    S4X_MOE_ACT_CLAMPED_RELU2 = 0, /* scale * tanhf(relu(x)^2 / scale), K2 = N1 */
    S4X_MOE_ACT_SWIGLU        = 1  /* silu(gate) * up, where N1 = 2 * K2        */
} s4x_moe_act_t;

typedef enum {
    S4X_MOE_DTYPE_F16  = 0,
    S4X_MOE_DTYPE_BF16 = 1
} s4x_moe_dtype_t;

typedef struct {
    /* Input / routing / output device buffers */
    const void    *d_X;              /* [M, K1] in FP16 or BF16 per dtype         */
    const int32_t *d_topk_ids;       /* [M, top_k] expert indices in [0, E)       */
    const float   *d_topk_weights;   /* [M, top_k] routing weights                */
    void          *d_Y;              /* [M, N2] in FP16 or BF16 per dtype         */

    /* 4D expert-major packed S4X-RPQ v1.1 weights & effective row scales */
    const uint8_t *d_q_w1;           /* [E, N1/16, K1/64, strip_bytes(rate_w1)]   */
    const float   *d_s_row_w1;       /* [E, N1]                                   */
    const uint8_t *d_q_w2;           /* [E, N2/16, K2/64, strip_bytes(rate_w2)]   */
    const float   *d_s_row_w2;       /* [E, N2]                                   */

    /* Shared normative v1.1 exact s8 tables & RHT-128 sign vectors */
    const s4x_v1p1_sm86_tables_t *tbls;
    const int8_t  *d_sign_u128_w1;   /* [128]                                     */
    const int8_t  *d_sign_v128_w1;   /* [128]                                     */
    const int8_t  *d_sign_u128_w2;   /* [128]                                     */
    const int8_t  *d_sign_v128_w2;   /* [128], nullable (skips output RHT if NULL)*/

    /* Problem dimensions (K2 = N1 for CLAMPED_RELU2, K2 = N1/2 for SWIGLU) */
    int M;
    int E;
    int top_k;
    int N1;
    int K1;
    int N2;

    /* Quantization, activation, and I/O configuration */
    s4x_v1p1_rate_t     rate_w1;
    s4x_v1p1_rate_t     rate_w2;
    s4x_v1p1_act_mode_t act_mode;
    s4x_moe_act_t       moe_act;
    s4x_moe_dtype_t     dtype;
    float               clamp_scale; /* used by CLAMPED_RELU2 (e.g. 16.0f)        */

    /* Preallocated device workspace (zero malloc, 100% CUDA-graph safe) */
    void  *workspace;
    size_t workspace_bytes;
} s4x_v1p1_sm86_fused_moe_desc_t;

/* Compute minimum required device workspace size in bytes (256-byte aligned).
 * Safe upper bound covering both CLAMPED_RELU2 (K2 = N1) and SWIGLU (K2 = N1/2). */
size_t s4x_v1p1_sm86_fused_moe_workspace_bytes(
    int M, int E, int top_k, int N1, int K1, int N2,
    s4x_v1p1_act_mode_t act_mode
);

/* Execute the 6-stage S4X-RPQ v1.1 Fused MoE pipeline via descriptor struct. */
cudaError_t s4x_v1p1_sm86_fused_moe(
    const s4x_v1p1_sm86_fused_moe_desc_t *desc,
    cudaStream_t stream
);

/* Convenience FP16 wrapper for symmetric latent/hidden dimension (N2 = K1, rate_w1 = rate_w2). */
cudaError_t s4x_v1p1_sm86_fused_moe_f16(
    const half *d_X_latent_f16,
    const int32_t *d_topk_ids,
    const float *d_topk_weights,
    const uint8_t *d_q_w1,
    const float *d_s_row_w1,
    const uint8_t *d_q_w2,
    const float *d_s_row_w2,
    const s4x_v1p1_sm86_tables_t *tbls,
    const int8_t *d_sign_u128_w1,
    const int8_t *d_sign_v128_w1,
    const int8_t *d_sign_u128_w2,
    const int8_t *d_sign_v128_w2,
    half *d_Y_latent_f16,
    int M, int E, int top_k, int N1, int K1,
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    s4x_moe_act_t moe_act,
    float clamp_scale,
    void *d_workspace,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_FUSED_MOE_V1P1_SM86_H */
