/*
 * S4X-KV v1 Normative C99 Reference Implementation
 * License: Apache-2.0
 */

#include "s4x_kv_ref_v1.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

/* Exact IEEE-754 binary32 -> binary16 (round-to-nearest-even) */
uint16_t s4x_kv_f32_to_f16(float x) {
    uint32_t f = f32_to_u32(x);
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((f >> 23) & 0xFFu) - 127;
    uint32_t mant = f & 0x007FFFFFu;

    if (exp == 128) { /* Inf or NaN */
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | (mant >> 13) | 1u);
    }
    if (exp > 15) { /* Overflow to Inf */
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp < -14) { /* Subnormal or underflow */
        if (exp < -25) return (uint16_t)sign;
        mant |= 0x00800000u;
        int shift = -14 - exp + 13;
        uint32_t half = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t q = mant >> shift;
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t hexp = (uint32_t)(exp + 15) << 10;
    uint32_t hmant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        hmant++;
        if (hmant == 0x400u) {
            hmant = 0;
            hexp += 0x400u;
            if (hexp >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | hexp | hmant);
}

/* Exact IEEE-754 binary16 -> binary32 */
float s4x_kv_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return u32_to_f32(sign);
        int e = -14;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            e--;
        }
        mant &= 0x03FFu;
        return u32_to_f32(sign | ((uint32_t)(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31) {
        return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    return u32_to_f32(sign | ((exp - 15u + 127u) << 23) | (mant << 13));
}

uint8_t s4x_kv_snap_lm4(float xn) {
    /* 4-step branchless-friendly binary search in 15 exact midpoints */
    uint8_t lo = 0;
    if (xn >= S4X_KV_V1_LM4_MIDPOINTS[7])  lo = 8;
    if (xn >= S4X_KV_V1_LM4_MIDPOINTS[lo + 3]) lo += 4;
    if (xn >= S4X_KV_V1_LM4_MIDPOINTS[lo + 1]) lo += 2;
    if (xn >= S4X_KV_V1_LM4_MIDPOINTS[lo])     lo += 1;
    return lo;
}

static void fwht_inplace(float* a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = a[i + j];
                float v = a[i + j + len];
                a[i + j]       = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    float inv_sqrt = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; ++i) a[i] *= inv_sqrt;
}

static inline float mask64_sign(uint64_t mask, int i) {
    return ((mask >> i) & 1ULL) ? 1.0f : -1.0f;
}

static inline float mask128_sign(uint64_t lo, uint64_t hi, int i) {
    return (i < 64) ? mask64_sign(lo, i) : mask64_sign(hi, i - 64);
}

void s4x_kv_rht64_fwd(const float* in, float* out, uint64_t sign_mask) {
    for (int i = 0; i < 64; ++i) out[i] = in[i] * mask64_sign(sign_mask, i);
    fwht_inplace(out, 64);
}

void s4x_kv_rht64_inv(const float* in, float* out, uint64_t sign_mask) {
    memcpy(out, in, 64 * sizeof(float));
    fwht_inplace(out, 64);
    for (int i = 0; i < 64; ++i) out[i] *= mask64_sign(sign_mask, i);
}

void s4x_kv_rht128_fwd(const float* in, float* out, uint64_t mask_lo, uint64_t mask_hi) {
    for (int i = 0; i < 128; ++i) out[i] = in[i] * mask128_sign(mask_lo, mask_hi, i);
    fwht_inplace(out, 128);
}

void s4x_kv_rht128_inv(const float* in, float* out, uint64_t mask_lo, uint64_t mask_hi) {
    memcpy(out, in, 128 * sizeof(float));
    fwht_inplace(out, 128);
    for (int i = 0; i < 128; ++i) out[i] *= mask128_sign(mask_lo, mask_hi, i);
}

static int seal_page64_ref_impl(
    const float* k_in,
    const float* v_in,
    int32_t head_dim,
    uint8_t* k_q,
    uint16_t* k_mu,
    uint16_t* k_rms,
    uint8_t* v_q,
    uint16_t* v_rms,
    int refit
) {
    if (!k_in || !v_in || !k_q || !k_mu || !k_rms || !v_q || !v_rms) return S4X_KV_ERR_INVALID_ARG;
    if (head_dim <= 0 || (head_dim % 64) != 0) return S4X_KV_ERR_INVALID_ARG;

    /* 1. Keys: per-channel mean-center + RHT-64 along token axis + 4-bit Lloyd-Max */
    float kc[64], kr[64];
    for (int32_t d = 0; d < head_dim; ++d) {
        double sum = 0.0;
        for (int t = 0; t < 64; ++t) sum += (double)k_in[t * head_dim + d];
        uint16_t mu_h = s4x_kv_f32_to_f16((float)(sum / 64.0));
        float mu = s4x_kv_f16_to_f32(mu_h);
        k_mu[d] = mu_h;

        for (int t = 0; t < 64; ++t) kc[t] = k_in[t * head_dim + d] - mu;
        s4x_kv_rht64_fwd(kc, kr, S4X_KV_V1_SIGN_K64);

        double sq = 0.0;
        for (int t = 0; t < 64; ++t) sq += (double)kr[t] * (double)kr[t];
        float rms_raw = sqrtf((float)(sq / 64.0));
        if (rms_raw < S4X_KV_V1_RMS_EPS) rms_raw = S4X_KV_V1_RMS_EPS;
        uint16_t rms_h = s4x_kv_f32_to_f16(rms_raw);
        float rms = s4x_kv_f16_to_f32(rms_h);
        if (rms < S4X_KV_V1_RMS_EPS) rms = S4X_KV_V1_RMS_EPS;

        float inv_rms = 1.0f / rms;
        uint8_t* dst = k_q + (size_t)d * 32u;
        double dot_xc = 0.0;
        for (int b = 0; b < 32; ++b) {
            uint8_t lo = s4x_kv_snap_lm4(kr[2 * b + 0] * inv_rms);
            uint8_t hi = s4x_kv_snap_lm4(kr[2 * b + 1] * inv_rms);
            dst[b] = (uint8_t)(lo | (hi << 4));
            if (refit) {
                dot_xc += (double)kr[2 * b + 0] * (double)S4X_KV_V1_LM4_CENTROIDS[lo]
                        + (double)kr[2 * b + 1] * (double)S4X_KV_V1_LM4_CENTROIDS[hi];
            }
        }
        if (refit) {
            float s_ip = (dot_xc > 1e-8) ? (float)(sq / dot_xc) : rms_raw;
            float s_lo = rms_raw * 0.95f;
            float s_hi = rms_raw * 1.08f;
            if (s_ip < s_lo) s_ip = s_lo;
            if (s_ip > s_hi) s_ip = s_hi;
            if (s_ip < S4X_KV_V1_RMS_EPS) s_ip = S4X_KV_V1_RMS_EPS;
            rms_h = s4x_kv_f32_to_f16(s_ip);
        }
        k_rms[d] = rms_h;
    }

    /* 2. Values: per-token per-rot_v RHT + 4-bit Lloyd-Max */
    int32_t rot_v = s4x_kv_v1_rot_v_for_dim(head_dim);
    int32_t n_groups = head_dim / rot_v;
    float vr[128];
    for (int t = 0; t < 64; ++t) {
        const float* v_row = v_in + (size_t)t * (size_t)head_dim;
        uint8_t* dst_v = v_q + (size_t)t * (size_t)(head_dim / 2);
        uint16_t* dst_rms = v_rms + (size_t)t * (size_t)n_groups;
        for (int32_t g = 0; g < n_groups; ++g) {
            const float* v_blk = v_row + (size_t)g * (size_t)rot_v;
            if (rot_v == 128) {
                s4x_kv_rht128_fwd(v_blk, vr, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
            } else {
                s4x_kv_rht64_fwd(v_blk, vr, S4X_KV_V1_SIGN_V64);
            }
            double sq = 0.0;
            for (int i = 0; i < rot_v; ++i) sq += (double)vr[i] * (double)vr[i];
            float rms_raw = sqrtf((float)(sq / (double)rot_v));
            if (rms_raw < S4X_KV_V1_RMS_EPS) rms_raw = S4X_KV_V1_RMS_EPS;
            uint16_t rms_h = s4x_kv_f32_to_f16(rms_raw);
            float rms = s4x_kv_f16_to_f32(rms_h);
            if (rms < S4X_KV_V1_RMS_EPS) rms = S4X_KV_V1_RMS_EPS;

            float inv_rms = 1.0f / rms;
            uint8_t* dst_blk = dst_v + (size_t)g * (size_t)(rot_v / 2);
            double dot_xc = 0.0;
            for (int b = 0; b < rot_v / 2; ++b) {
                uint8_t lo = s4x_kv_snap_lm4(vr[2 * b + 0] * inv_rms);
                uint8_t hi = s4x_kv_snap_lm4(vr[2 * b + 1] * inv_rms);
                dst_blk[b] = (uint8_t)(lo | (hi << 4));
                if (refit) {
                    dot_xc += (double)vr[2 * b + 0] * (double)S4X_KV_V1_LM4_CENTROIDS[lo]
                            + (double)vr[2 * b + 1] * (double)S4X_KV_V1_LM4_CENTROIDS[hi];
                }
            }
            if (refit) {
                float s_ip = (dot_xc > 1e-8) ? (float)(sq / dot_xc) : rms_raw;
                float s_lo = rms_raw * 0.95f;
                float s_hi = rms_raw * 1.08f;
                if (s_ip < s_lo) s_ip = s_lo;
                if (s_ip > s_hi) s_ip = s_hi;
                if (s_ip < S4X_KV_V1_RMS_EPS) s_ip = S4X_KV_V1_RMS_EPS;
                rms_h = s4x_kv_f32_to_f16(s_ip);
            }
            dst_rms[g] = rms_h;
        }
    }
    return S4X_KV_OK;
}

int s4x_kv_v1_ref_seal_page64(
    const float* k_in,
    const float* v_in,
    int32_t head_dim,
    uint8_t* k_q,
    uint16_t* k_mu,
    uint16_t* k_rms,
    uint8_t* v_q,
    uint16_t* v_rms
) {
    return seal_page64_ref_impl(k_in, v_in, head_dim, k_q, k_mu, k_rms, v_q, v_rms, 0);
}

int s4x_kv_v1_ref_seal_page64_refit(
    const float* k_in,
    const float* v_in,
    int32_t head_dim,
    uint8_t* k_q,
    uint16_t* k_mu,
    uint16_t* k_rms,
    uint8_t* v_q,
    uint16_t* v_rms
) {
    return seal_page64_ref_impl(k_in, v_in, head_dim, k_q, k_mu, k_rms, v_q, v_rms, 1);
}

int s4x_kv_v1_ref_unseal_page64(
    const uint8_t* k_q,
    const uint16_t* k_mu,
    const uint16_t* k_rms,
    const uint8_t* v_q,
    const uint16_t* v_rms,
    int32_t head_dim,
    float* k_out,
    float* v_out
) {
    if (!k_q || !k_mu || !k_rms || !v_q || !v_rms || !k_out || !v_out) return S4X_KV_ERR_INVALID_ARG;
    if (head_dim <= 0 || (head_dim % 64) != 0) return S4X_KV_ERR_INVALID_ARG;

    float kr[64], kc[64];
    for (int32_t d = 0; d < head_dim; ++d) {
        float mu  = s4x_kv_f16_to_f32(k_mu[d]);
        float rms = s4x_kv_f16_to_f32(k_rms[d]);
        const uint8_t* src = k_q + (size_t)d * 32u;
        for (int b = 0; b < 32; ++b) {
            uint8_t byte = src[b];
            kr[2 * b + 0] = S4X_KV_V1_LM4_CENTROIDS[byte & 0x0Fu] * rms;
            kr[2 * b + 1] = S4X_KV_V1_LM4_CENTROIDS[(byte >> 4) & 0x0Fu] * rms;
        }
        s4x_kv_rht64_inv(kr, kc, S4X_KV_V1_SIGN_K64);
        for (int t = 0; t < 64; ++t) k_out[t * head_dim + d] = kc[t] + mu;
    }

    int32_t rot_v = s4x_kv_v1_rot_v_for_dim(head_dim);
    int32_t n_groups = head_dim / rot_v;
    float vr[128], vo[128];
    for (int t = 0; t < 64; ++t) {
        const uint8_t* src_v = v_q + (size_t)t * (size_t)(head_dim / 2);
        const uint16_t* src_rms = v_rms + (size_t)t * (size_t)n_groups;
        float* dst_row = v_out + (size_t)t * (size_t)head_dim;
        for (int32_t g = 0; g < n_groups; ++g) {
            float rms = s4x_kv_f16_to_f32(src_rms[g]);
            const uint8_t* src_blk = src_v + (size_t)g * (size_t)(rot_v / 2);
            for (int b = 0; b < rot_v / 2; ++b) {
                uint8_t byte = src_blk[b];
                vr[2 * b + 0] = S4X_KV_V1_LM4_CENTROIDS[byte & 0x0Fu] * rms;
                vr[2 * b + 1] = S4X_KV_V1_LM4_CENTROIDS[(byte >> 4) & 0x0Fu] * rms;
            }
            if (rot_v == 128) {
                s4x_kv_rht128_inv(vr, vo, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
            } else {
                s4x_kv_rht64_inv(vr, vo, S4X_KV_V1_SIGN_V64);
            }
            memcpy(dst_row + (size_t)g * (size_t)rot_v, vo, (size_t)rot_v * sizeof(float));
        }
    }
    return S4X_KV_OK;
}

int s4x_kv_v1_ref_paged_decode_head(
    const float* q,
    const s4x_kv_v1_pool_t* pool,
    int32_t kv_head_idx,
    const int32_t* page_ids,
    int32_t num_sealed_pages,
    const float* k_tail,
    const float* v_tail,
    int32_t num_tail_tokens,
    float sm_scale,
    int32_t v_skip_unrot,
    float* out
) {
    if (!q || !pool || !out) return S4X_KV_ERR_INVALID_ARG;
    if (num_sealed_pages < 0 || num_tail_tokens < 0) return S4X_KV_ERR_INVALID_ARG;
    if (num_sealed_pages > 0 && !page_ids) return S4X_KV_ERR_INVALID_ARG;
    if (num_tail_tokens > 0 && (!k_tail || !v_tail)) return S4X_KV_ERR_INVALID_ARG;
    if (kv_head_idx < 0 || kv_head_idx >= pool->num_kv_heads) return S4X_KV_ERR_INVALID_ARG;

    int32_t D = pool->head_dim;
    int32_t H = pool->num_kv_heads;
    int32_t rot_v = pool->rot_v;
    int32_t n_groups = D / rot_v;
    int32_t total_toks = num_sealed_pages * 64 + num_tail_tokens;
    if (total_toks == 0) {
        memset(out, 0, (size_t)D * sizeof(float));
        return S4X_KV_OK;
    }

    double* logits = (double*)malloc((size_t)total_toks * sizeof(double));
    double* acc_rot = (double*)calloc((size_t)D, sizeof(double));
    double* acc_raw = (double*)calloc((size_t)D, sizeof(double));
    if (!logits || !acc_rot || !acc_raw) {
        free(logits); free(acc_rot); free(acc_raw);
        return S4X_KV_ERR_RUNTIME;
    }

    double max_logit = -1e300;
    float rot_proj[64], page_scores[64];

    /* 1. Compute exact logits for sealed pages via R64^T linearity (1 FWHT-64 per page!) */
    for (int32_t pi = 0; pi < num_sealed_pages; ++pi) {
        int32_t pid = page_ids[pi];
        if (pid < 0 || pid >= pool->num_pages) {
            free(logits); free(acc_rot); free(acc_raw);
            return S4X_KV_ERR_INVALID_ARG;
        }
        size_t head_base = (size_t)pid * (size_t)H + (size_t)kv_head_idx;
        const uint8_t*  kq   = pool->k_q   + head_base * (size_t)D * 32u;
        const uint16_t* kmu  = pool->k_mu  + head_base * (size_t)D;
        const uint16_t* krms = pool->k_rms + head_base * (size_t)D;

        double bias = 0.0;
        double acc64[64];
        memset(acc64, 0, sizeof(acc64));

        for (int32_t d = 0; d < D; ++d) {
            double qd = (double)q[d];
            bias += qd * (double)s4x_kv_f16_to_f32(kmu[d]);
            double qd_rms = qd * (double)s4x_kv_f16_to_f32(krms[d]);
            const uint8_t* src = kq + (size_t)d * 32u;
            for (int b = 0; b < 32; ++b) {
                uint8_t byte = src[b];
                acc64[2 * b + 0] += qd_rms * (double)S4X_KV_V1_LM4_CENTROIDS[byte & 0x0Fu];
                acc64[2 * b + 1] += qd_rms * (double)S4X_KV_V1_LM4_CENTROIDS[(byte >> 4) & 0x0Fu];
            }
        }
        for (int t = 0; t < 64; ++t) rot_proj[t] = (float)acc64[t];
        s4x_kv_rht64_inv(rot_proj, page_scores, S4X_KV_V1_SIGN_K64);

        for (int t = 0; t < 64; ++t) {
            double sc = ((double)page_scores[t] + bias) * (double)sm_scale;
            logits[pi * 64 + t] = sc;
            if (sc > max_logit) max_logit = sc;
        }
    }

    /* 2. Compute exact logits for unquantized tail tokens (sink + recent window) */
    for (int32_t ti = 0; ti < num_tail_tokens; ++ti) {
        const float* kt = k_tail + (size_t)ti * (size_t)D;
        double dot = 0.0;
        for (int32_t d = 0; d < D; ++d) dot += (double)q[d] * (double)kt[d];
        double sc = dot * (double)sm_scale;
        logits[num_sealed_pages * 64 + ti] = sc;
        if (sc > max_logit) max_logit = sc;
    }

    /* 3. Exact softmax normalization */
    double denom = 0.0;
    for (int32_t i = 0; i < total_toks; ++i) {
        logits[i] = exp(logits[i] - max_logit);
        denom += logits[i];
    }
    double inv_denom = 1.0 / denom;
    for (int32_t i = 0; i < total_toks; ++i) logits[i] *= inv_denom;

    /* 4. Accumulate sealed V pages in V-rotated basis */
    for (int32_t pi = 0; pi < num_sealed_pages; ++pi) {
        int32_t pid = page_ids[pi];
        size_t head_base = (size_t)pid * (size_t)H + (size_t)kv_head_idx;
        const uint8_t*  vq   = pool->v_q   + head_base * 64u * (size_t)(D / 2);
        const uint16_t* vrms = pool->v_rms + head_base * 64u * (size_t)n_groups;

        for (int t = 0; t < 64; ++t) {
            double w = logits[pi * 64 + t];
            const uint8_t* src_v = vq + (size_t)t * (size_t)(D / 2);
            const uint16_t* src_r = vrms + (size_t)t * (size_t)n_groups;
            for (int32_t g = 0; g < n_groups; ++g) {
                double wr = w * (double)s4x_kv_f16_to_f32(src_r[g]);
                const uint8_t* sb = src_v + (size_t)g * (size_t)(rot_v / 2);
                int32_t d0 = g * rot_v;
                for (int b = 0; b < rot_v / 2; ++b) {
                    uint8_t byte = sb[b];
                    acc_rot[d0 + 2 * b + 0] += wr * (double)S4X_KV_V1_LM4_CENTROIDS[byte & 0x0Fu];
                    acc_rot[d0 + 2 * b + 1] += wr * (double)S4X_KV_V1_LM4_CENTROIDS[(byte >> 4) & 0x0Fu];
                }
            }
        }
    }

    /* 5. Accumulate unquantized tail V tokens */
    for (int32_t ti = 0; ti < num_tail_tokens; ++ti) {
        double w = logits[num_sealed_pages * 64 + ti];
        const float* vt = v_tail + (size_t)ti * (size_t)D;
        for (int32_t d = 0; d < D; ++d) acc_raw[d] += w * (double)vt[d];
    }

    /* 6. Combine sealed + tail outputs (unrotating once at the end, or rotating tail into V-basis) */
    float tmp_in[128], tmp_out[128];
    for (int32_t g = 0; g < n_groups; ++g) {
        int32_t d0 = g * rot_v;
        if (v_skip_unrot) {
            /* Keep output in V-rotated basis (for zero-overhead direct o_proj S4X fusion) */
            for (int i = 0; i < rot_v; ++i) tmp_in[i] = (float)acc_raw[d0 + i];
            if (rot_v == 128) s4x_kv_rht128_fwd(tmp_in, tmp_out, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
            else              s4x_kv_rht64_fwd(tmp_in, tmp_out, S4X_KV_V1_SIGN_V64);
            for (int i = 0; i < rot_v; ++i) out[d0 + i] = (float)acc_rot[d0 + i] + tmp_out[i];
        } else {
            /* Standard output basis: apply R_v^T ONCE at the very end! */
            for (int i = 0; i < rot_v; ++i) tmp_in[i] = (float)acc_rot[d0 + i];
            if (rot_v == 128) s4x_kv_rht128_inv(tmp_in, tmp_out, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
            else              s4x_kv_rht64_inv(tmp_in, tmp_out, S4X_KV_V1_SIGN_V64);
            for (int i = 0; i < rot_v; ++i) out[d0 + i] = tmp_out[i] + (float)acc_raw[d0 + i];
        }
    }

    free(logits); free(acc_rot); free(acc_raw);
    return S4X_KV_OK;
}
