/*
 * S4X-RPQ v1.1 Inference GEMM/GEMV Header for NVIDIA Ampere (sm_86)
 * Normative v1.1 Specification:
 *   - V = 4, L = 14, H1 (1-mul SHA-256 sqrt-prime hash)
 *   - n_bins = 256  (256 B on-chip SMEM exact s8)   for 2.5 / 3.0 / 3.5 bpw
 *   - n_bins = 1024 (1,024 B on-chip SMEM exact s8) for 4.0 bpw
 *   - Zero SFU, 0 B local spill, <= 49 KiB dynamic SMEM
 *   - Fused RHT-128 Output Unrotation Epilogue (zero intermediate Y_rot DRAM traffic)
 */
#ifndef S4X_GEMM_V1P1_SM86_H
#define S4X_GEMM_V1P1_SM86_H

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    S4X_V1P1_RATE_2P5 = 0, /* V=4, K_C=2, F=2, n_bins=256,  strip=320 B */
    S4X_V1P1_RATE_3P0 = 1, /* V=4, K_C=4, F=2, n_bins=256,  strip=384 B */
    S4X_V1P1_RATE_3P5 = 2, /* V=4, K_C=2, F=3, n_bins=256,  strip=448 B */
    S4X_V1P1_RATE_4P0 = 3  /* V=4, K_C=4, F=3, n_bins=1024, strip=512 B */
} s4x_v1p1_rate_t;

typedef enum {
    S4X_V1P1_ACT_TOK  = 0, /* per-token symmetric INT8: s_act[M] */
    S4X_V1P1_ACT_B128 = 1  /* per-128-K block symmetric INT8: s_act[M, K/128] */
} s4x_v1p1_act_mode_t;

typedef struct {
    int8_t   *d_tbl_256;   /* 256 B exact symmetric s8 table */
    int8_t   *d_tbl_1024;  /* 1,024 B exact symmetric s8 table (4.0 bpw) */
    uint16_t *d_pair_f2;   /* 128 KiB Zero-Split Pair256 table (2.5 / 3.0 bpw) */
    uint16_t *d_pair_f3;   /* 128 KiB Zero-Split Pair256 table (3.5 bpw) */
} s4x_v1p1_tables_t;

/* Allocate and upload normative v1.1 GPU lookup tables */
cudaError_t s4x_v1p1_init_tables(s4x_v1p1_tables_t *tbls);
cudaError_t s4x_v1p1_free_tables(s4x_v1p1_tables_t *tbls);

/* Exact INT32 GEMM: C_s32[M, N] = A_s8[M, K] @ Q_s8[N, K]^T (for 0-mismatch verification)
 * force_mode: 0=auto, 1=decode_gemv, 2=64x64_8W, 3=64x128_8W, 4=128x128_8W_2CTA, 5=256x64_8W_2CTA, 6=256x128_16W
 */
cudaError_t s4x_v1p1_sm86_gemm_s32(
    const int8_t *d_A,
    const uint8_t *d_q_data,
    const s4x_v1p1_tables_t *tbls,
    int32_t *d_C_s32,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    int force_mode,
    int split_k,
    cudaStream_t stream
);

/* Scaled FP16 GEMM with optional FUSED Output RHT-128 Unrotation Epilogue:
 *   If d_sign_v128 == NULL: writes Y_rot[M, N] in FP16.
 *   If d_sign_v128 != NULL: applies Y = Y_rot @ V^T + bias inside epilogue (0 extra DRAM Y_rot round-trip!).
 */
cudaError_t s4x_v1p1_sm86_gemm_f16(
    const int8_t *d_A,
    const float *d_s_act,
    const uint8_t *d_q_data,
    const float *d_s_row_eff,
    const s4x_v1p1_tables_t *tbls,
    const int8_t *d_sign_v128, /* nullable: enables fused output RHT-128 unrotation */
    const half *d_bias,        /* nullable */
    half *d_Y_f16,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    int force_mode,
    int split_k,
    float *d_workspace_f32,    /* required if split_k > 1 in mode 1: size >= M * N floats */
    cudaStream_t stream
);

/* Fused Input RHT-128 + Dynamic INT8 Quantization (supports both a8_tok and a8_b128) */
cudaError_t s4x_v1p1_sm86_fused_rht128_quant_a8(
    const half *d_X_f16,
    const int8_t *d_sign_u128,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    s4x_v1p1_act_mode_t act_mode,
    cudaStream_t stream
);

/* Standalone Output RHT-128 Unrotation (fallback / reference check) */
cudaError_t s4x_v1p1_sm86_rht128_unrot_f16(
    const half *d_Y_rot,
    const int8_t *d_sign_v128,
    const half *d_bias,
    half *d_Y_out,
    int M, int N,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_GEMM_V1P1_SM86_H */
