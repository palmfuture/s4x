/*
 * S4X-RPQ v1.1 Normative C99 Reference Decoder Implementation (Clean-Room 100%)
 * Compile standalone test:
 *   cc -O3 -std=c99 -Wall -Wextra -DS4X_V1P1_REF_MAIN s4x_ref_decoder_v1p1.c -lm -o s4x_v1p1_ref_test
 */
#include "s4x_ref_decoder_v1p1.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* High-precision FP64 inverse normal CDF (Acklam rational approximation, err < 1.15e-9).
 * Used ONLY once at offline table initialization, NEVER during inference decoding. */
static double s4x_v1p1_norm_ppf_f64(double p) {
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    const double p_low = 0.02425;
    const double p_high = 1.0 - p_low;
    double q, r;
    if (p < p_low) {
        q = sqrt(-2.0 * log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    } else if (p <= p_high) {
        q = p - 0.5;
        r = q * q;
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    } else {
        q = sqrt(-2.0 * log(1.0 - p));
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
}

static void init_sym_s8_table(int8_t *tbl, int n_bins) {
    int half = n_bins / 2;
    for (int j = 0; j < half; ++j) {
        double u = ((double)(half + j) + 0.5) / (double)n_bins;
        double z = s4x_v1p1_norm_ppf_f64(u);
        long q = lrint(z * 28.0);
        if (q < 0) q = 0;
        if (q > 127) q = 127;
        tbl[half + j]     = (int8_t)q;
        tbl[half - 1 - j] = (int8_t)(-q);
    }
}

void s4x_v1p1_init_s8_table_256(int8_t tbl_256[256]) {
    init_sym_s8_table(tbl_256, 256);
}

void s4x_v1p1_init_s8_table_1024(int8_t tbl_1024[1024]) {
    init_sym_s8_table(tbl_1024, 1024);
}

void s4x_v1p1_init_pair256_table(const int8_t tbl_256[256], uint32_t f_bits, uint16_t pair_tbl[65536]) {
    uint32_t shift = 8u - f_bits;
    uint32_t u_mask = (1u << shift) - 1u;
    uint32_t f_mask = (1u << f_bits) - 1u;
    for (uint32_t idx = 0; idx < 65536u; ++idx) {
        uint32_t f0 = idx & f_mask;
        uint32_t f1 = (idx >> f_bits) & f_mask;
        uint32_t u0 = (idx >> (2u * f_bits)) & u_mask;
        uint32_t u1 = (idx >> (2u * f_bits + shift)) & u_mask;
        int8_t q0 = tbl_256[(f0 << shift) | u0];
        int8_t q1 = tbl_256[(f1 << shift) | u1];
        pair_tbl[idx] = (uint16_t)((uint8_t)q0) | ((uint16_t)((uint8_t)q1) << 8);
    }
}

void s4x_v1p1_decode_strip_s8(
    const uint8_t *strip_bytes,
    const s4x_v1p1_profile_t *prof,
    const int8_t *tbl_s8,
    int8_t out_q[1024]
) {
    uint32_t t_words[64];
    uint32_t f_words[128];
    uint32_t n_t_words = prof->t_bytes / 4u;
    memcpy(t_words, strip_bytes, prof->t_bytes);
    memcpy(f_words, strip_bytes + prof->t_bytes, prof->f_bytes);

    for (uint32_t t = 0; t < S4X_V1P1_N_STEPS; ++t) {
        uint32_t st = s4x_extract_state_v1p1_c(t_words, n_t_words, prof->k_c, t);
        uint32_t h  = s4x_mix32_h1_c(st, t);
        uint32_t i0 = 4u * t;
        uint32_t f0 = s4x_extract_fine_v1p1_c(f_words, prof->f_bits, i0 + 0u);
        uint32_t f1 = s4x_extract_fine_v1p1_c(f_words, prof->f_bits, i0 + 1u);
        uint32_t f2 = s4x_extract_fine_v1p1_c(f_words, prof->f_bits, i0 + 2u);
        uint32_t f3 = s4x_extract_fine_v1p1_c(f_words, prof->f_bits, i0 + 3u);

        uint32_t u0, u1, u2, u3, shift;
        if (prof->n_bins == 256u && prof->f_bits == 2u) {
            /* Zero-Split Pair256 F=2: h[15:4] -> (u0=h[9:4], u1=h[15:10]), h[31:20] -> (u2=h[25:20], u3=h[31:26]) */
            shift = 6u;
            u0 = (h >> 4)  & 0x3Fu;
            u1 = (h >> 10) & 0x3Fu;
            u2 = (h >> 20) & 0x3Fu;
            u3 = (h >> 26) & 0x3Fu;
        } else if (prof->n_bins == 256u && prof->f_bits == 3u) {
            /* Zero-Split Pair256 F=3: h[15:6] -> (u0=h[10:6], u1=h[15:11]), h[31:22] -> (u2=h[26:22], u3=h[31:27]) */
            shift = 5u;
            u0 = (h >> 6)  & 0x1Fu;
            u1 = (h >> 11) & 0x1Fu;
            u2 = (h >> 22) & 0x1Fu;
            u3 = (h >> 27) & 0x1Fu;
        } else {
            /* n_bins == 1024, F=3 (4.0 bpw): 4 x 7-bit contiguous slices in h[31:4] */
            shift = 7u;
            u0 = (h >> 4)  & 0x7Fu;
            u1 = (h >> 11) & 0x7Fu;
            u2 = (h >> 18) & 0x7Fu;
            u3 = (h >> 25) & 0x7Fu;
        }
        out_q[i0 + 0u] = tbl_s8[(f0 << shift) | u0];
        out_q[i0 + 1u] = tbl_s8[(f1 << shift) | u1];
        out_q[i0 + 2u] = tbl_s8[(f2 << shift) | u2];
        out_q[i0 + 3u] = tbl_s8[(f3 << shift) | u3];
    }
}

void s4x_v1p1_decode_strip_pair256_s8(
    const uint8_t *strip_bytes,
    const s4x_v1p1_profile_t *prof,
    const uint16_t pair_tbl[65536],
    int8_t out_q[1024]
) {
    uint32_t t_words[64];
    uint32_t f_words[128];
    uint32_t n_t_words = prof->t_bytes / 4u;
    memcpy(t_words, strip_bytes, prof->t_bytes);
    memcpy(f_words, strip_bytes + prof->t_bytes, prof->f_bytes);

    for (uint32_t t = 0; t < S4X_V1P1_N_STEPS; ++t) {
        uint32_t st = s4x_extract_state_v1p1_c(t_words, n_t_words, prof->k_c, t);
        uint32_t h  = s4x_mix32_h1_c(st, t);
        uint32_t i0 = 4u * t;
        uint32_t idx01, idx23;
        if (prof->f_bits == 2u) {
            uint32_t fv = (f_words[t >> 2] >> ((t & 3u) * 8u)) & 0xFFu;
            idx01 = (h & 0xFFF0u) | (fv & 0x0Fu);
            idx23 = ((h >> 16) & 0xFFF0u) | ((fv >> 4) & 0x0Fu);
        } else {
            uint32_t bit_pos = t * 12u;
            uint32_t wi = bit_pos >> 5;
            uint32_t bo = bit_pos & 31u;
            uint64_t pair = ((uint64_t)f_words[wi + 1u] << 32) | (uint64_t)f_words[wi];
            uint32_t f12 = (uint32_t)(pair >> bo) & 0xFFFu;
            idx01 = (h & 0xFFC0u) | (f12 & 0x3Fu);
            idx23 = ((h >> 16) & 0xFFC0u) | ((f12 >> 6) & 0x3Fu);
        }
        uint16_t p01 = pair_tbl[idx01];
        uint16_t p23 = pair_tbl[idx23];
        out_q[i0 + 0u] = (int8_t)(p01 & 0xFFu);
        out_q[i0 + 1u] = (int8_t)(p01 >> 8);
        out_q[i0 + 2u] = (int8_t)(p23 & 0xFFu);
        out_q[i0 + 3u] = (int8_t)(p23 >> 8);
    }
}

void s4x_v1p1_ref_gemm_s8_s32(
    const int8_t *A_s8,
    const uint8_t *q_data,
    const s4x_v1p1_profile_t *prof,
    const int8_t *tbl_s8,
    int32_t *C_s32,
    int M, int N, int K
) {
    int n_tiles = N / 16;
    int k_tiles = K / 64;
    int8_t *W_s8 = (int8_t *)malloc((size_t)N * (size_t)K);
    int8_t strip_q[1024];
    for (int nt = 0; nt < n_tiles; ++nt) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            const uint8_t *src = q_data + ((size_t)(nt * k_tiles + kt) * prof->strip_bytes);
            s4x_v1p1_decode_strip_s8(src, prof, tbl_s8, strip_q);
            for (int r = 0; r < 16; ++r) {
                memcpy(W_s8 + (size_t)(nt * 16 + r) * K + (size_t)(kt * 64),
                       strip_q + r * 64, 64);
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            const int8_t *a_row = A_s8 + (size_t)m * K;
            const int8_t *w_row = W_s8 + (size_t)n * K;
            for (int k = 0; k < K; ++k) {
                acc += (int32_t)a_row[k] * (int32_t)w_row[k];
            }
            C_s32[(size_t)m * N + n] = acc;
        }
    }
    free(W_s8);
}

#ifdef S4X_V1P1_REF_MAIN
static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x;
    return x;
}

static uint64_t fnv1a_64(const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int main(void) {
    int8_t tbl_256[256], tbl_1024[1024];
    s4x_v1p1_init_s8_table_256(tbl_256);
    s4x_v1p1_init_s8_table_1024(tbl_1024);
    uint16_t *pair_f2 = (uint16_t *)malloc(65536 * sizeof(uint16_t));
    uint16_t *pair_f3 = (uint16_t *)malloc(65536 * sizeof(uint16_t));
    s4x_v1p1_init_pair256_table(tbl_256, 2u, pair_f2);
    s4x_v1p1_init_pair256_table(tbl_256, 3u, pair_f3);

    printf("tbl_256_fnv1a=0x%016llx min=%d max=%d\n",
           (unsigned long long)fnv1a_64(tbl_256, 256), (int)tbl_256[0], (int)tbl_256[255]);
    printf("tbl_1024_fnv1a=0x%016llx min=%d max=%d\n",
           (unsigned long long)fnv1a_64(tbl_1024, 1024), (int)tbl_1024[0], (int)tbl_1024[1023]);

    const s4x_v1p1_profile_t profs[4] = {
        {4, 2, 2,  256, 256,  64, 256, 320}, /* 2.5 bpw */
        {4, 4, 2,  256, 256, 128, 256, 384}, /* 3.0 bpw */
        {4, 2, 3,  256, 256,  64, 384, 448}, /* 3.5 bpw */
        {4, 4, 3, 1024, 256, 128, 384, 512}, /* 4.0 bpw */
    };
    const char *names[4] = {"rpq_2p5", "rpq_3p0", "rpq_3p5", "rpq_4p0"};

    for (int pi = 0; pi < 4; ++pi) {
        uint32_t rng = 0x54583131u + (uint32_t)pi * 0x9E3779B9u;
        uint8_t strip[512];
        for (uint32_t i = 0; i < profs[pi].strip_bytes; ++i) {
            strip[i] = (uint8_t)(xorshift32(&rng) & 0xFFu);
        }
        int8_t out_q[1024];
        const int8_t *tbl = (profs[pi].n_bins == 256u) ? tbl_256 : tbl_1024;
        s4x_v1p1_decode_strip_s8(strip, &profs[pi], tbl, out_q);

        if (profs[pi].n_bins == 256u) {
            int8_t out_pair[1024];
            s4x_v1p1_decode_strip_pair256_s8(strip, &profs[pi], (profs[pi].f_bits == 2u) ? pair_f2 : pair_f3, out_pair);
            if (memcmp(out_q, out_pair, 1024) != 0) {
                fprintf(stderr, "FATAL: Pair256 mismatch on %s\n", names[pi]);
                return 2;
            }
        }

        printf("%s strip_bytes=%u n_bins=%u out_fnv1a=0x%016llx first8=%d,%d,%d,%d,%d,%d,%d,%d\n",
               names[pi], profs[pi].strip_bytes, profs[pi].n_bins,
               (unsigned long long)fnv1a_64(out_q, 1024),
               out_q[0], out_q[1], out_q[2], out_q[3],
               out_q[4], out_q[5], out_q[6], out_q[7]);
    }
    free(pair_f2);
    free(pair_f3);
    return 0;
}
#endif
