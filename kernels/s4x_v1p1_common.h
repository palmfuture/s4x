/*
 * S4X-RPQ v1.1 Shared Backend-Neutral C-ABI Types
 * Included by both NVIDIA CUDA (sm_86) and AMD ROCm (gfx1200) kernel headers
 * so multiple backends can be linked into the same binary without symbol collisions.
 */
#ifndef S4X_V1P1_COMMON_H
#define S4X_V1P1_COMMON_H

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
    S4X_V1P1_ACT_B128 = 1, /* per-128-K block symmetric INT8: s_act[M, K/128] */
    S4X_V1P1_ACT_B64  = 2  /* per-64-K block symmetric INT8 (RHT-64 fallback): s_act[M, K/64] */
} s4x_v1p1_act_mode_t;

#ifdef __cplusplus
}
#endif

#endif /* S4X_V1P1_COMMON_H */
