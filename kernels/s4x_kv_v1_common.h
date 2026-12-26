/*
 * S4X-KV v1: Shared Clean-Room Normative Constants & C-ABI Types
 * License: Apache-2.0
 *
 * Page-64 zero-Viterbi, zero-SFU rotated KV cache compression:
 *   - Keys (K):   Per-channel mean-centering (k_mu) + RHT-64 along the 64-token page
 *                 + 4-bit Gaussian N(0,1) Lloyd-Max (36 * D bytes/page = 4.50 bpw)
 *   - Values (V): Per-token RHT-128 (or RHT-64 when D == 64) along head_dim
 *                 + 4-bit Gaussian N(0,1) Lloyd-Max (32 * D + 128 * (D/rot_dim) B/page = 4.125 bpw)
 *   - Combined:   4.3125 bpw core (4.41 bpw effective at 16K with 4 sink + 128 window = 3.63x vs BF16)
 *   - Decode:     Exploits R64^T linearity (1 FWHT-64 per 64-token page, not D FWHT-64s)
 *                 and optional V unrotation skip (v_skip_unrot=1) for direct o_proj fusion.
 */

#ifndef S4X_KV_V1_COMMON_H
#define S4X_KV_V1_COMMON_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define S4X_KV_V1_PAGE_TOKENS 64
#define S4X_KV_V1_DEFAULT_SINK 4
#define S4X_KV_V1_DEFAULT_WINDOW 128
#define S4X_KV_V1_RMS_EPS 1e-6f

/* Deterministic SHA-256 derived sign masks (bit i == 1 => +1.0f, 0 => -1.0f) */
#define S4X_KV_V1_SIGN_K64     0x44a5a749a05fe493ULL
#define S4X_KV_V1_SIGN_V64     0x036df10c74a991e2ULL
#define S4X_KV_V1_SIGN_V128_LO 0x561361169951af8bULL
#define S4X_KV_V1_SIGN_V128_HI 0xdac3b5633bc507e7ULL

/* Exact symmetric 16-level N(0,1) Gaussian Lloyd-Max centroids (64 B) */
static const float S4X_KV_V1_LM4_CENTROIDS[16] = {
    -2.7359414f, -2.0729091f, -1.6221353f, -1.2602135f,
    -0.9459190f, -0.6596904f, -0.3900546f, -0.1291219f,
    +0.1291219f, +0.3900546f, +0.6596904f, +0.9459190f,
    +1.2602135f, +1.6221353f, +2.0729091f, +2.7359414f
};

/* Exact decision midpoints M[i] = 0.5 * (C[i] + C[i+1]) */
static const float S4X_KV_V1_LM4_MIDPOINTS[15] = {
    -2.4044251f, -1.8475223f, -1.4411744f, -1.1030662f,
    -0.8028047f, -0.5248725f, -0.2595882f, +0.0000000f,
    +0.2595882f, +0.5248725f, +0.8028047f, +1.1030662f,
    +1.4411744f, +1.8475223f, +2.4044251f
};

typedef enum {
    S4X_KV_DTYPE_F16  = 0,
    S4X_KV_DTYPE_BF16 = 1
} s4x_kv_v1_dtype_t;

typedef enum {
    S4X_KV_OK                = 0,
    S4X_KV_ERR_INVALID_ARG   = 1,
    S4X_KV_ERR_UNSUPPORTED   = 2,
    S4X_KV_ERR_RUNTIME       = 3
} s4x_kv_v1_status_t;

/*
 * Paged S4X-KV v1 memory pool descriptor (engine-agnostic: vLLM, TensorFold, SGLang).
 *
 * Separate tensor layout guarantees 256 B alignment and coalesced loads on all GPUs:
 *   k_q:   [num_pages, num_kv_heads, head_dim, 32]          uint8  (2x 4-bit nibbles/byte, token-major LSB-first)
 *   k_mu:  [num_pages, num_kv_heads, head_dim]              fp16   (per-channel page mean)
 *   k_rms: [num_pages, num_kv_heads, head_dim]              fp16   (per-channel RHT-64 RMS scale)
 *   v_q:   [num_pages, num_kv_heads, 64, head_dim / 2]      uint8  (2x 4-bit nibbles/byte, dim-major LSB-first)
 *   v_rms: [num_pages, num_kv_heads, 64, head_dim / rot_v]  fp16   (per-token per-rot_v RMS scale; rot_v = 128 if D%128==0 else 64)
 */
typedef struct {
    uint8_t*  k_q;
    uint16_t* k_mu;
    uint16_t* k_rms;
    uint8_t*  v_q;
    uint16_t* v_rms;
    int32_t   num_pages;
    int32_t   num_kv_heads;
    int32_t   head_dim;
    int32_t   rot_v;          /* 128 when head_dim % 128 == 0, else 64 */
} s4x_kv_v1_pool_t;

static inline int32_t s4x_kv_v1_rot_v_for_dim(int32_t head_dim) {
    return (head_dim % 128 == 0) ? 128 : 64;
}

static inline uint32_t s4x_kv_v1_k_page_bytes(int32_t head_dim) {
    return (uint32_t)(36 * head_dim); /* 32*D (k_q) + 2*D (k_mu) + 2*D (k_rms) */
}

static inline uint32_t s4x_kv_v1_v_page_bytes(int32_t head_dim) {
    int32_t rv = s4x_kv_v1_rot_v_for_dim(head_dim);
    return (uint32_t)(32 * head_dim + 128 * (head_dim / rv)); /* 32*D (v_q) + 64*(D/rv)*2 (v_rms) */
}

#ifdef __cplusplus
}
#endif

#endif /* S4X_KV_V1_COMMON_H */
