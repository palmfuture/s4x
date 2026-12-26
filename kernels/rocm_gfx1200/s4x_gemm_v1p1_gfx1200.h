/*
 * S4X-RPQ v1.1 Inference GEMM/GEMV Header for AMD RDNA 4 (gfx1200 / RX 9060 XT)
 * Normative v1.1 Specification:
 *   - V = 4, L = 14, H1 (1-mul SHA-256 sqrt-prime hash)
 *   - n_bins = 256  (256 B LDS exact s8)   for 2.5 / 3.0 / 3.5 bpw
 *   - n_bins = 1024 (1,024 B LDS exact s8) for 4.0 bpw
 *   - Zero SFU ops, 0 B scratch spill, <= 64 KiB LDS per workgroup
 *   - Decode (M=1..8): Lean LDS + coalesced uint4 whole-strip load + v_dot4_i32_iu8 (sudot4)
 *   - Prefill (M=16..4096): Native RDNA 4 Wave32 WMMA INT8 (16x16x16 iu8) + Fused RHT-128 Epilogue
 */
#ifndef S4X_GEMM_V1P1_GFX1200_H
#define S4X_GEMM_V1P1_GFX1200_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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
    int8_t *d_tbl_256;   /* 256 B exact symmetric s8 table */
    int8_t *d_tbl_1024;  /* 1,024 B exact symmetric s8 table (4.0 bpw) */
} s4x_v1p1_tables_t;

/* Allocate and upload normative v1.1 GPU lookup tables */
hipError_t s4x_v1p1_init_tables(s4x_v1p1_tables_t *tbls);
hipError_t s4x_v1p1_free_tables(s4x_v1p1_tables_t *tbls);

/* Exact INT32 GEMM: C_s32[M, N] = A_s8[M, K] @ Q_s8[N, K]^T (for 0-mismatch verification)
 * force_mode:
 *   0 = auto
 *   1 = decode_gemv (WARPS=2, Lean LDS + sudot4)
 *   2 = 64x64_8W_COOP2W (WMMA 16x16x16)
 *   3 = 64x128_8W (WMMA 16x16x16, Fused RHT-128)
 *   4 = 128x128_16W_COOP2W (WMMA 16x16x16, Fused RHT-128)
 *   5 = 256x64_8W_COOP2W (WMMA 16x16x16)
 *   6 = 256x128_16W_COOP2W (WMMA 16x16x16, Fused RHT-128)
 */
hipError_t s4x_v1p1_gfx1200_gemm_s32(
    const int8_t *d_A,
    const uint8_t *d_q_data,
    const s4x_v1p1_tables_t *tbls,
    int32_t *d_C_s32,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    int force_mode,
    int split_k,
    hipStream_t stream
);

/* Scaled FP16 GEMM with optional FUSED Output RHT-128 Unrotation Epilogue:
 *   If d_sign_v128 == NULL: writes Y_rot[M, N] in FP16.
 *   If d_sign_v128 != NULL: applies Y = Y_rot @ V^T + bias inside epilogue.
 */
hipError_t s4x_v1p1_gfx1200_gemm_f16(
    const int8_t *d_A,
    const float *d_s_act,
    const uint8_t *d_q_data,
    const float *d_s_row_eff,
    const s4x_v1p1_tables_t *tbls,
    const int8_t *d_sign_v128, /* nullable: enables fused output RHT-128 unrotation */
    const __half *d_bias,      /* nullable */
    __half *d_Y_f16,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    int force_mode,
    int split_k,
    float *d_workspace_f32,    /* required if split_k > 1 or fused RHT in mode 1: >= split_k * M * N floats */
    hipStream_t stream
);

/* Fused Input RHT-128 + Dynamic INT8 Quantization (supports both a8_tok and a8_b128) */
hipError_t s4x_v1p1_gfx1200_fused_rht128_quant_a8(
    const __half *d_X_f16,
    const int8_t *d_sign_u128,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    s4x_v1p1_act_mode_t act_mode,
    hipStream_t stream
);

/* Standalone Output RHT-128 Unrotation (fallback / reference check) */
hipError_t s4x_v1p1_gfx1200_rht128_unrot_f16(
    const __half *d_Y_rot,
    const int8_t *d_sign_v128,
    const __half *d_bias,
    __half *d_Y_out,
    int M, int N,
    hipStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_GEMM_V1P1_GFX1200_H */
