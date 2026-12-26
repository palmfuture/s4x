/*
 * S4X-RPQ v1.1 Normative C99 Reference Decoder Header (Clean-Room 100%)
 * Locked Stage A3b Specification:
 *   - V = 4, L = 14 (S = 16,384 states), H1 (1-mul SHA-256 sqrt-prime hash)
 *   - n_bins = 256  (Zero-Split Pair256 L1-friendly) for 2.5 / 3.0 / 3.5 bpw
 *   - n_bins = 1024 (1,024-byte exact symmetric s8)  for 4.0 bpw
 *   - Zero SFU instructions in decode path
 */
#ifndef S4X_REF_DECODER_V1P1_H
#define S4X_REF_DECODER_V1P1_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Odd-adjusted SHA-256 fractional sqrt primes (FIPS 180-4) */
#define S4X_V1P1_C0 0x6A09E667u
#define S4X_V1P1_C2 0x3C6EF373u
#define S4X_V1P1_C3 0xA54FF53Bu

#define S4X_V1P1_V_DIM    4u
#define S4X_V1P1_L_BITS   14u
#define S4X_V1P1_L_MASK   ((1u << S4X_V1P1_L_BITS) - 1u)
#define S4X_V1P1_STRIP_W  1024u
#define S4X_V1P1_N_STEPS  256u
#define S4X_V1P1_ROWS     16u
#define S4X_V1P1_COLS     64u

typedef struct {
    uint32_t v_dim;       /* 4 */
    uint32_t k_c;         /* 2 or 4 */
    uint32_t f_bits;      /* 2 or 3 */
    uint32_t n_bins;      /* 256 (2.5/3.0/3.5 bpw) or 1024 (4.0 bpw) */
    uint32_t n_steps;     /* 256 */
    uint32_t t_bytes;     /* 64 (k_c=2) or 128 (k_c=4) */
    uint32_t f_bytes;     /* 256 (f_bits=2) or 384 (f_bits=3) */
    uint32_t strip_bytes; /* t_bytes + f_bytes: 320 / 384 / 448 / 512 */
} s4x_v1p1_profile_t;

/* H1: 1-multiply clean-room state hash */
static inline uint32_t s4x_mix32_h1_c(uint32_t state, uint32_t step_t) {
    uint32_t salt = S4X_V1P1_C2 ^ ((step_t & 63u) * S4X_V1P1_C3);
    uint32_t x = (state ^ salt) * S4X_V1P1_C0;
    x ^= x >> 16;
    return x;
}

/* Extract L=14-bit state at step t in [0, 255] from right-shifting tail-biting T */
static inline uint32_t s4x_extract_state_v1p1_c(
    const uint32_t *t_words,
    uint32_t n_t_words,
    uint32_t k_c,
    uint32_t step_t
) {
    uint32_t t_bits = n_t_words * 32u;
    int32_t bit_pos = (int32_t)((step_t + 1u) * k_c) - (int32_t)S4X_V1P1_L_BITS;
    if (bit_pos < 0) bit_pos += (int32_t)t_bits;
    uint32_t w_idx = (uint32_t)bit_pos >> 5;
    uint32_t b_off = (uint32_t)bit_pos & 31u;
    uint32_t w_lo  = t_words[w_idx];
    uint32_t w_hi  = t_words[(w_idx + 1u == n_t_words) ? 0u : (w_idx + 1u)];
    uint64_t pair  = ((uint64_t)w_hi << 32) | (uint64_t)w_lo;
    return (uint32_t)(pair >> b_off) & S4X_V1P1_L_MASK;
}

/* Extract f_bits fine stratum for weight index i in [0, 1023] */
static inline uint32_t s4x_extract_fine_v1p1_c(
    const uint32_t *f_words,
    uint32_t f_bits,
    uint32_t weight_i
) {
    uint32_t bit_pos = weight_i * f_bits;
    uint32_t w_idx   = bit_pos >> 5;
    uint32_t b_off   = bit_pos & 31u;
    uint32_t w_lo    = f_words[w_idx];
    uint32_t mask    = (1u << f_bits) - 1u;
    if (b_off + f_bits <= 32u) {
        return (w_lo >> b_off) & mask;
    }
    uint32_t w_hi = f_words[w_idx + 1u];
    uint64_t pair = ((uint64_t)w_hi << 32) | (uint64_t)w_lo;
    return (uint32_t)(pair >> b_off) & mask;
}

/* Build normative symmetric s8 tables from FP64 inverse normal CDF (init once offline) */
void s4x_v1p1_init_s8_table_256(int8_t tbl_256[256]);
void s4x_v1p1_init_s8_table_1024(int8_t tbl_1024[1024]);

/* Build Zero-Split Pair256 lookup tables (65536 x uint16_t = 128 KiB each) from tbl_256.
 *   f_bits == 2 (2.5/3.0 bpw): idx = (u1[5:0] << 10) | (u0[5:0] << 4) | (f1[1:0] << 2) | f0[1:0]
 *   f_bits == 3 (3.5 bpw):     idx = (u1[4:0] << 11) | (u0[4:0] << 6) | (f1[2:0] << 3) | f0[2:0]
 * Entry packs low byte = (uint8_t)q0, high byte = (uint8_t)q1.
 */
void s4x_v1p1_init_pair256_table(const int8_t tbl_256[256], uint32_t f_bits, uint16_t pair_tbl[65536]);

/* Decode a single 16x64=1024-weight strip into int8[1024] using scalar tbl_256 / tbl_1024 */
void s4x_v1p1_decode_strip_s8(
    const uint8_t *strip_bytes,
    const s4x_v1p1_profile_t *prof,
    const int8_t *tbl_s8, /* length prof->n_bins (256 or 1024) */
    int8_t out_q[1024]
);

/* Decode a single strip via Zero-Split Pair256 table (for n_bins == 256; bit-exact to scalar) */
void s4x_v1p1_decode_strip_pair256_s8(
    const uint8_t *strip_bytes,
    const s4x_v1p1_profile_t *prof,
    const uint16_t pair_tbl[65536],
    int8_t out_q[1024]
);

/* Reference INT32 GEMM: C_s32[M, N] = A_s8[M, K] @ W_s8[N, K]^T */
void s4x_v1p1_ref_gemm_s8_s32(
    const int8_t *A_s8,
    const uint8_t *q_data,
    const s4x_v1p1_profile_t *prof,
    const int8_t *tbl_s8,
    int32_t *C_s32,
    int M, int N, int K
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_REF_DECODER_V1P1_H */
