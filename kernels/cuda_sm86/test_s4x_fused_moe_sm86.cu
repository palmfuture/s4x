/*
 * Copyright 2026 S4X-RPQ Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Unit Test & Benchmark Suite for S4X-RPQ v1.1 Fused MoE CUDA Kernel (sm_86)
 *
 * Usage:
 *   ./test_s4x_fused_moe_sm86           (run full numerical & CUDA-Graph parity suite)
 *   ./test_s4x_fused_moe_sm86 --bench   (run latency / MBU / TOPS benchmark only)
 */

#include "s4x_fused_moe_v1p1_sm86.h"
#include "s4x_ref_decoder_v1p1.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(_e));                                   \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static inline uint32_t xorshift32(uint32_t &st) {
    uint32_t x = st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    st = x;
    return x;
}

static inline float rand_uniform(uint32_t &st, float lo, float hi) {
    float u = (float)(xorshift32(st) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static s4x_v1p1_profile_t profile_for_rate(s4x_v1p1_rate_t rate) {
    switch (rate) {
        case S4X_V1P1_RATE_2P5: return {4, 2, 2,  256, 256,  64, 256, 320};
        case S4X_V1P1_RATE_3P0: return {4, 4, 2,  256, 256, 128, 256, 384};
        case S4X_V1P1_RATE_3P5: return {4, 2, 3,  256, 256,  64, 384, 448};
        case S4X_V1P1_RATE_4P0: return {4, 4, 3, 1024, 256, 128, 384, 512};
        default: exit(2);
    }
}

static const char *rate_name(s4x_v1p1_rate_t r) {
    switch (r) {
        case S4X_V1P1_RATE_2P5: return "2.5b";
        case S4X_V1P1_RATE_3P0: return "3.0b";
        case S4X_V1P1_RATE_3P5: return "3.5b";
        case S4X_V1P1_RATE_4P0: return "4.0b";
        default: return "?";
    }
}

static const char *act_mode_name(s4x_v1p1_act_mode_t a) {
    return (a == S4X_V1P1_ACT_TOK) ? "a8_tok" : "a8_b128";
}

static const char *dtype_name(s4x_moe_dtype_t d) {
    return (d == S4X_MOE_DTYPE_F16) ? "FP16" : "BF16";
}

static const char *moe_act_name(s4x_moe_act_t a) {
    return (a == S4X_MOE_ACT_CLAMPED_RELU2) ? "CLAMPED_RELU2" : "SWIGLU";
}

// ============================================================================
// Exact CPU Reference Pipeline (matching GPU FWHT-128 & v1.1 decoder)
// ============================================================================

static void cpu_fwht128(float v[128]) {
    // 4-point inner butterfly per group of 4 (matches warp_fwht128_inreg)
    for (int lane = 0; lane < 32; ++lane) {
        int i = lane * 4;
        float a0 = v[i + 0] + v[i + 1], a1 = v[i + 0] - v[i + 1];
        float a2 = v[i + 2] + v[i + 3], a3 = v[i + 2] - v[i + 3];
        v[i + 0] = a0 + a2;
        v[i + 1] = a1 + a3;
        v[i + 2] = a0 - a2;
        v[i + 3] = a1 - a3;
    }
    // 5 warp-shuffle stages across 32 lanes
    for (int off = 1; off < 32; off <<= 1) {
        for (int lane = 0; lane < 32; ++lane) {
            int partner = lane ^ off;
            if (lane < partner) {
                for (int j = 0; j < 4; ++j) {
                    float a = v[lane * 4 + j];
                    float b = v[partner * 4 + j];
                    v[lane * 4 + j] = a + b;
                    v[partner * 4 + j] = a - b;
                }
            }
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831844f;
    for (int i = 0; i < 128; ++i) v[i] *= INV_SQRT128;
}

static inline int8_t cpu_quant_rn(float x, float inv_s) {
    long q = lrintf(x * inv_s);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return (int8_t)q;
}

static void cpu_rht128_quant_row(
    const float *x_row,
    const int8_t sign_u128[128],
    int K,
    s4x_v1p1_act_mode_t act_mode,
    int8_t *a_out,
    float *s_out
) {
    int n_blk = K / 128;
    std::vector<float> rot(K);
    for (int b = 0; b < n_blk; ++b) {
        float tmp[128];
        for (int i = 0; i < 128; ++i) tmp[i] = x_row[b * 128 + i] * (float)sign_u128[i];
        cpu_fwht128(tmp);
        memcpy(rot.data() + b * 128, tmp, 128 * sizeof(float));
    }
    if (act_mode == S4X_V1P1_ACT_TOK) {
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, fabsf(rot[k]));
        float scale = std::max(amax * (1.0f / 127.0f), 1e-8f);
        float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        s_out[0] = scale;
        for (int k = 0; k < K; ++k) a_out[k] = cpu_quant_rn(rot[k], inv_s);
    } else {
        for (int b = 0; b < n_blk; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) amax = std::max(amax, fabsf(rot[b * 128 + i]));
            float scale = std::max(amax * (1.0f / 127.0f), 1e-8f);
            float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            s_out[b] = scale;
            for (int i = 0; i < 128; ++i) a_out[b * 128 + i] = cpu_quant_rn(rot[b * 128 + i], inv_s);
        }
    }
}

struct ExpertWeightCache {
    int E, N, K;
    s4x_v1p1_profile_t prof;
    const uint8_t *q_data;
    const int8_t *tbl;
    std::vector<std::vector<int8_t>> decoded;

    void init(int E_, int N_, int K_, s4x_v1p1_rate_t rate, const uint8_t *q_,
              const int8_t *tbl_256, const int8_t *tbl_1024) {
        E = E_; N = N_; K = K_;
        prof = profile_for_rate(rate);
        q_data = q_;
        tbl = (prof.n_bins == 256u) ? tbl_256 : tbl_1024;
        decoded.assign(E, {});
    }

    void ensure_decoded(const std::vector<int> &active_list) {
        std::vector<int> todo;
        for (int e : active_list) {
            if (decoded[e].empty()) todo.push_back(e);
        }
        if (todo.empty()) return;
        int n_threads = std::min((int)todo.size(), std::max(1, (int)std::thread::hardware_concurrency()));
        n_threads = std::min(n_threads, 16);
        auto worker = [&](int tid) {
            int n_tiles = N / 16;
            int k_tiles = K / 64;
            size_t e_stride = (size_t)n_tiles * (size_t)k_tiles * (size_t)prof.strip_bytes;
            int8_t strip_q[1024];
            for (size_t idx = tid; idx < todo.size(); idx += n_threads) {
                int e = todo[idx];
                std::vector<int8_t> W((size_t)N * (size_t)K);
                const uint8_t *qe = q_data + (size_t)e * e_stride;
                for (int nt = 0; nt < n_tiles; ++nt) {
                    for (int kt = 0; kt < k_tiles; ++kt) {
                        const uint8_t *sp = qe + (size_t)(nt * k_tiles + kt) * prof.strip_bytes;
                        s4x_v1p1_decode_strip_s8(sp, &prof, tbl, strip_q);
                        for (int r = 0; r < 16; ++r) {
                            memcpy(W.data() + (size_t)(nt * 16 + r) * K + (size_t)(kt * 64),
                                   strip_q + r * 64, 64);
                        }
                    }
                }
                decoded[e] = std::move(W);
            }
        };
        std::vector<std::thread> threads;
        for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
        for (auto &th : threads) th.join();
    }
};

static void cpu_matvec_scaled(
    const int8_t *a_row,
    const float *s_act_row,
    const int8_t *W_e,
    const float *s_row_e,
    float *y_out,
    int N, int K,
    s4x_v1p1_act_mode_t act_mode
) {
    int n_blk = K / 128;
    for (int n = 0; n < N; ++n) {
        const int8_t *w_row = W_e + (size_t)n * K;
        float val = 0.0f;
        if (act_mode == S4X_V1P1_ACT_TOK) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) acc += (int32_t)a_row[k] * (int32_t)w_row[k];
            val = (float)acc * s_act_row[0] * s_row_e[n];
        } else {
            float facc = 0.0f;
            for (int b = 0; b < n_blk; ++b) {
                int32_t acc = 0;
                const int8_t *ab = a_row + b * 128;
                const int8_t *wb = w_row + b * 128;
                for (int i = 0; i < 128; ++i) acc += (int32_t)ab[i] * (int32_t)wb[i];
                facc += (float)acc * s_act_row[b];
            }
            val = facc * s_row_e[n];
        }
        y_out[n] = val;
    }
}

static void cpu_fused_moe_reference(
    const float *X_f32,
    const int32_t *topk_ids,
    const float *topk_weights,
    ExpertWeightCache &w1_cache,
    const float *s_row_w1,
    ExpertWeightCache &w2_cache,
    const float *s_row_w2,
    const int8_t sign_u128_w1[128],
    const int8_t sign_v128_w1[128],
    const int8_t sign_u128_w2[128],
    const int8_t *sign_v128_w2, // nullable
    float *Y_ref_f32,
    int M, int E, int top_k, int N1, int K1, int N2,
    s4x_v1p1_act_mode_t act_mode,
    s4x_moe_act_t moe_act,
    float clamp_scale
) {
    const int K2 = (moe_act == S4X_MOE_ACT_SWIGLU) ? (N1 / 2) : N1;
    const int s1_stride = (act_mode == S4X_V1P1_ACT_TOK) ? 1 : (K1 / 128);
    const int s2_stride = (act_mode == S4X_V1P1_ACT_TOK) ? 1 : (K2 / 128);

    // Ensure all active experts are decoded
    std::vector<uint8_t> seen(E, 0);
    std::vector<int> active;
    for (int i = 0; i < M * top_k; ++i) {
        int e = topk_ids[i];
        if (!seen[e]) { seen[e] = 1; active.push_back(e); }
    }
    w1_cache.ensure_decoded(active);
    w2_cache.ensure_decoded(active);

    int n_threads = std::min(M, std::max(1, (int)std::thread::hardware_concurrency()));
    n_threads = std::min(n_threads, 16);

    auto worker = [&](int tid) {
        std::vector<int8_t> a1(K1);
        std::vector<float> s1(s1_stride);
        std::vector<float> h1_rot(N1);
        std::vector<float> h1_act(K2);
        std::vector<int8_t> a2(K2);
        std::vector<float> s2(s2_stride);
        std::vector<float> y2_rot(N2);
        std::vector<float> y_acc(N2);

        for (int m = tid; m < M; m += n_threads) {
            cpu_rht128_quant_row(X_f32 + (size_t)m * K1, sign_u128_w1, K1, act_mode, a1.data(), s1.data());
            std::fill(y_acc.begin(), y_acc.end(), 0.0f);

            for (int ks = 0; ks < top_k; ++ks) {
                int e = topk_ids[m * top_k + ks];
                float w = topk_weights[m * top_k + ks];

                cpu_matvec_scaled(
                    a1.data(), s1.data(),
                    w1_cache.decoded[e].data(), s_row_w1 + (size_t)e * N1,
                    h1_rot.data(), N1, K1, act_mode
                );

                // Unrot V_w1 + activation
                if (moe_act == S4X_MOE_ACT_CLAMPED_RELU2) {
                    for (int b = 0; b < K2 / 128; ++b) {
                        float tmp[128];
                        memcpy(tmp, h1_rot.data() + b * 128, 128 * sizeof(float));
                        cpu_fwht128(tmp);
                        for (int i = 0; i < 128; ++i) {
                            float x = tmp[i] * (float)sign_v128_w1[i];
                            float r = x > 0.0f ? x : 0.0f;
                            float r2 = r * r;
                            h1_act[b * 128 + i] = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(r2 / clamp_scale)) : r2;
                        }
                    }
                } else {
                    for (int b = 0; b < K2 / 128; ++b) {
                        float g[128], u[128];
                        memcpy(g, h1_rot.data() + b * 128, 128 * sizeof(float));
                        memcpy(u, h1_rot.data() + K2 + b * 128, 128 * sizeof(float));
                        cpu_fwht128(g);
                        cpu_fwht128(u);
                        for (int i = 0; i < 128; ++i) {
                            float gv = g[i] * (float)sign_v128_w1[i];
                            float uv = u[i] * (float)sign_v128_w1[i];
                            h1_act[b * 128 + i] = (gv / (1.0f + expf(-gv))) * uv;
                        }
                    }
                }

                // Rot U_w2 + quant
                cpu_rht128_quant_row(h1_act.data(), sign_u128_w2, K2, act_mode, a2.data(), s2.data());

                // W2
                cpu_matvec_scaled(
                    a2.data(), s2.data(),
                    w2_cache.decoded[e].data(), s_row_w2 + (size_t)e * N2,
                    y2_rot.data(), N2, K2, act_mode
                );

                for (int n = 0; n < N2; ++n) {
                    y_acc[n] = fmaf(w, y2_rot[n], y_acc[n]);
                }
            }

            if (sign_v128_w2 != nullptr) {
                for (int b = 0; b < N2 / 128; ++b) {
                    float tmp[128];
                    memcpy(tmp, y_acc.data() + b * 128, 128 * sizeof(float));
                    cpu_fwht128(tmp);
                    for (int i = 0; i < 128; ++i) {
                        Y_ref_f32[(size_t)m * N2 + b * 128 + i] = tmp[i] * (float)sign_v128_w2[i];
                    }
                }
            } else {
                memcpy(Y_ref_f32 + (size_t)m * N2, y_acc.data(), N2 * sizeof(float));
            }
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker, t);
    for (auto &th : threads) th.join();
}

// ============================================================================
// Comparison Metrics & Helpers
// ============================================================================

struct ErrorMetrics {
    double max_abs;
    double max_rel;
    double rel_l2;
    double cos_sim;
};

static ErrorMetrics compare_outputs(const float *gpu, const float *ref, size_t n) {
    double max_abs = 0.0, max_rel = 0.0;
    double dot = 0.0, n_g = 0.0, n_r = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = (double)gpu[i];
        double r = (double)ref[i];
        double d = fabs(g - r);
        if (d > max_abs) max_abs = d;
        double rel = d / std::max(fabs(r), 1e-3);
        if (rel > max_rel) max_rel = rel;
        dot += g * r;
        n_g += g * g;
        n_r += r * r;
        diff2 += d * d;
    }
    double denom = sqrt(n_g) * sqrt(n_r);
    double cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    double rel_l2 = (n_r > 0.0) ? sqrt(diff2 / n_r) : sqrt(diff2);
    return {max_abs, max_rel, rel_l2, cos_sim};
}

struct WeightSet {
    int E, N1, K1, N2, K2;
    s4x_v1p1_rate_t rate_w1, rate_w2;
    std::vector<uint8_t> h_q_w1, h_q_w2;
    std::vector<float> h_s_row_w1, h_s_row_w2;
    int8_t h_u1[128], h_v1[128], h_u2[128], h_v2[128];

    uint8_t *d_q_w1 = nullptr, *d_q_w2 = nullptr;
    float *d_s_row_w1 = nullptr, *d_s_row_w2 = nullptr;
    int8_t *d_u1 = nullptr, *d_v1 = nullptr, *d_u2 = nullptr, *d_v2 = nullptr;

    ExpertWeightCache cache_w1, cache_w2;

    void init(int E_, int N1_, int K1_, int N2_, int K2_,
              s4x_v1p1_rate_t rw1, s4x_v1p1_rate_t rw2, uint32_t seed,
              const int8_t *h_tbl_256, const int8_t *h_tbl_1024) {
        E = E_; N1 = N1_; K1 = K1_; N2 = N2_; K2 = K2_;
        rate_w1 = rw1; rate_w2 = rw2;
        s4x_v1p1_profile_t p1 = profile_for_rate(rw1);
        s4x_v1p1_profile_t p2 = profile_for_rate(rw2);

        size_t q1_bytes = (size_t)E * (N1 / 16) * (K1 / 64) * p1.strip_bytes;
        size_t q2_bytes = (size_t)E * (N2 / 16) * (K2 / 64) * p2.strip_bytes;
        h_q_w1.resize(q1_bytes);
        h_q_w2.resize(q2_bytes);
        h_s_row_w1.resize((size_t)E * N1);
        h_s_row_w2.resize((size_t)E * N2);

        uint32_t rng = seed;
        // Fill packed bitstreams with deterministic high-entropy random bytes
        for (size_t i = 0; i < q1_bytes; i += 4) {
            uint32_t v = xorshift32(rng);
            memcpy(h_q_w1.data() + i, &v, std::min<size_t>(4, q1_bytes - i));
        }
        for (size_t i = 0; i < q2_bytes; i += 4) {
            uint32_t v = xorshift32(rng);
            memcpy(h_q_w2.data() + i, &v, std::min<size_t>(4, q2_bytes - i));
        }
        // Realistic row scales so intermediate & output activations sit cleanly in ~[-4, 4]
        float s1_base = 1.0f / (28.0f * sqrtf((float)K1));
        float s2_base = 1.0f / (28.0f * sqrtf((float)K2));
        for (size_t i = 0; i < h_s_row_w1.size(); ++i) h_s_row_w1[i] = rand_uniform(rng, 0.5f * s1_base, 1.5f * s1_base);
        for (size_t i = 0; i < h_s_row_w2.size(); ++i) h_s_row_w2[i] = rand_uniform(rng, 0.5f * s2_base, 1.5f * s2_base);
        for (int i = 0; i < 128; ++i) {
            h_u1[i] = (xorshift32(rng) & 1) ? 1 : -1;
            h_v1[i] = (xorshift32(rng) & 1) ? 1 : -1;
            h_u2[i] = (xorshift32(rng) & 1) ? 1 : -1;
            h_v2[i] = (xorshift32(rng) & 1) ? 1 : -1;
        }

        CUDA_CHECK(cudaMalloc(&d_q_w1, q1_bytes));
        CUDA_CHECK(cudaMalloc(&d_q_w2, q2_bytes));
        CUDA_CHECK(cudaMalloc(&d_s_row_w1, h_s_row_w1.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_s_row_w2, h_s_row_w2.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u1, 128));
        CUDA_CHECK(cudaMalloc(&d_v1, 128));
        CUDA_CHECK(cudaMalloc(&d_u2, 128));
        CUDA_CHECK(cudaMalloc(&d_v2, 128));

        CUDA_CHECK(cudaMemcpy(d_q_w1, h_q_w1.data(), q1_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_w2, h_q_w2.data(), q2_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_row_w1, h_s_row_w1.data(), h_s_row_w1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_row_w2, h_s_row_w2.data(), h_s_row_w2.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u1, h_u1, 128, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v1, h_v1, 128, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u2, h_u2, 128, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v2, h_v2, 128, cudaMemcpyHostToDevice));

        cache_w1.init(E, N1, K1, rw1, h_q_w1.data(), h_tbl_256, h_tbl_1024);
        cache_w2.init(E, N2, K2, rw2, h_q_w2.data(), h_tbl_256, h_tbl_1024);
    }

    void destroy() {
        cudaFree(d_q_w1); cudaFree(d_q_w2);
        cudaFree(d_s_row_w1); cudaFree(d_s_row_w2);
        cudaFree(d_u1); cudaFree(d_v1); cudaFree(d_u2); cudaFree(d_v2);
    }
};

static bool run_one_case(
    WeightSet &ws,
    const s4x_v1p1_sm86_tables_t &tbls,
    int M, int top_k,
    s4x_v1p1_act_mode_t act_mode,
    s4x_moe_act_t moe_act,
    s4x_moe_dtype_t dtype,
    bool use_v2_unrot,
    bool force_collision,
    bool use_f16_wrapper,
    uint32_t seed,
    const char *tag
) {
    uint32_t rng = seed;
    const int E = ws.E, N1 = ws.N1, K1 = ws.K1, N2 = ws.N2;
    const float clamp_scale = 16.0f;

    // Generate inputs in target dtype and exact-round back to f32 for CPU reference
    std::vector<float> h_X_f32((size_t)M * K1);
    std::vector<uint16_t> h_X_raw((size_t)M * K1);
    for (size_t i = 0; i < h_X_f32.size(); ++i) {
        float v = rand_uniform(rng, -1.5f, 1.5f);
        if (dtype == S4X_MOE_DTYPE_F16) {
            __half h = __float2half(v);
            h_X_raw[i] = __half_as_ushort(h);
            h_X_f32[i] = __half2float(h);
        } else {
            __nv_bfloat16 b = __float2bfloat16(v);
            h_X_raw[i] = __bfloat16_as_ushort(b);
            h_X_f32[i] = __bfloat162float(b);
        }
    }

    // Generate topk_ids (unique per token unless force_collision) and topk_weights
    std::vector<int32_t> h_topk_ids((size_t)M * top_k);
    std::vector<float> h_topk_weights((size_t)M * top_k);
    for (int m = 0; m < M; ++m) {
        std::vector<int32_t> chosen;
        chosen.reserve(top_k);
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int32_t e;
            if (force_collision) {
                e = k; // Every token routes to the EXACT same top_k experts -> collision count == M!
            } else {
                do {
                    e = (int32_t)(xorshift32(rng) % (uint32_t)E);
                } while (std::find(chosen.begin(), chosen.end(), e) != chosen.end());
            }
            chosen.push_back(e);
            h_topk_ids[m * top_k + k] = e;
            float w = rand_uniform(rng, 0.1f, 1.0f);
            h_topk_weights[m * top_k + k] = w;
            wsum += w;
        }
        // Normalize and multiply by 3.16f (matching routed_scale)
        for (int k = 0; k < top_k; ++k) {
            h_topk_weights[m * top_k + k] = (h_topk_weights[m * top_k + k] / wsum) * 3.16f;
        }
    }

    void *d_X = nullptr, *d_Y = nullptr, *d_ws = nullptr;
    int32_t *d_ids = nullptr;
    float *d_wts = nullptr;

    size_t ws_bytes = s4x_v1p1_sm86_fused_moe_workspace_bytes(M, E, top_k, N1, K1, N2, act_mode);
    CUDA_CHECK(cudaMalloc(&d_X, h_X_raw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_Y, (size_t)M * N2 * 2));
    CUDA_CHECK(cudaMalloc(&d_ids, h_topk_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_topk_weights.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    CUDA_CHECK(cudaMemcpy(d_X, h_X_raw.data(), h_X_raw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_topk_weights.data(), h_topk_weights.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_Y, 0, (size_t)M * N2 * 2));

    if (use_f16_wrapper) {
        CUDA_CHECK(s4x_v1p1_sm86_fused_moe_f16(
            reinterpret_cast<const half *>(d_X), d_ids, d_wts,
            ws.d_q_w1, ws.d_s_row_w1, ws.d_q_w2, ws.d_s_row_w2,
            &tbls, ws.d_u1, ws.d_v1, ws.d_u2, use_v2_unrot ? ws.d_v2 : nullptr,
            reinterpret_cast<half *>(d_Y),
            M, E, top_k, N1, K1,
            ws.rate_w1, act_mode, moe_act, clamp_scale, d_ws, 0
        ));
    } else {
        s4x_v1p1_sm86_fused_moe_desc_t desc{};
        desc.d_X = d_X;
        desc.d_topk_ids = d_ids;
        desc.d_topk_weights = d_wts;
        desc.d_Y = d_Y;
        desc.d_q_w1 = ws.d_q_w1;
        desc.d_s_row_w1 = ws.d_s_row_w1;
        desc.d_q_w2 = ws.d_q_w2;
        desc.d_s_row_w2 = ws.d_s_row_w2;
        desc.tbls = &tbls;
        desc.d_sign_u128_w1 = ws.d_u1;
        desc.d_sign_v128_w1 = ws.d_v1;
        desc.d_sign_u128_w2 = ws.d_u2;
        desc.d_sign_v128_w2 = use_v2_unrot ? ws.d_v2 : nullptr;
        desc.M = M;
        desc.E = E;
        desc.top_k = top_k;
        desc.N1 = N1;
        desc.K1 = K1;
        desc.N2 = N2;
        desc.rate_w1 = ws.rate_w1;
        desc.rate_w2 = ws.rate_w2;
        desc.act_mode = act_mode;
        desc.moe_act = moe_act;
        desc.dtype = dtype;
        desc.clamp_scale = clamp_scale;
        desc.workspace = d_ws;
        desc.workspace_bytes = ws_bytes;
        CUDA_CHECK(s4x_v1p1_sm86_fused_moe(&desc, 0));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_Y_raw((size_t)M * N2);
    std::vector<float> h_Y_gpu((size_t)M * N2);
    CUDA_CHECK(cudaMemcpy(h_Y_raw.data(), d_Y, h_Y_raw.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_Y_raw.size(); ++i) {
        if (dtype == S4X_MOE_DTYPE_F16) {
            __half h = __ushort_as_half(h_Y_raw[i]);
            h_Y_gpu[i] = __half2float(h);
        } else {
            __nv_bfloat16 b = __ushort_as_bfloat16(h_Y_raw[i]);
            h_Y_gpu[i] = __bfloat162float(b);
        }
    }

    std::vector<float> h_Y_ref((size_t)M * N2);
    cpu_fused_moe_reference(
        h_X_f32.data(), h_topk_ids.data(), h_topk_weights.data(),
        ws.cache_w1, ws.h_s_row_w1.data(),
        ws.cache_w2, ws.h_s_row_w2.data(),
        ws.h_u1, ws.h_v1, ws.h_u2, use_v2_unrot ? ws.h_v2 : nullptr,
        h_Y_ref.data(),
        M, E, top_k, N1, K1, N2, act_mode, moe_act, clamp_scale
    );

    ErrorMetrics em = compare_outputs(h_Y_gpu.data(), h_Y_ref.data(), h_Y_gpu.size());
    double cos_tol = (dtype == S4X_MOE_DTYPE_F16) ? 0.99999 : 0.9999;
    double l2_tol  = (dtype == S4X_MOE_DTYPE_F16) ? 2.5e-3  : 1.0e-2;
    bool pass = (em.cos_sim >= cos_tol) && (em.rel_l2 <= l2_tol) && !std::isnan(em.max_abs);

    printf("[%s] %-16s rate=%s/%s %-7s %-4s %-13s v2=%d M=%-4d | max_abs=%.3e max_rel=%.3e rel_l2=%.3e cos=%.8f\n",
           pass ? "PASS" : "FAIL", tag,
           rate_name(ws.rate_w1), rate_name(ws.rate_w2),
           act_mode_name(act_mode), dtype_name(dtype), moe_act_name(moe_act),
           use_v2_unrot ? 1 : 0, M,
           em.max_abs, em.max_rel, em.rel_l2, em.cos_sim);

    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_ws);
    return pass;
}

static bool test_cuda_graph_parity(
    WeightSet &ws, const s4x_v1p1_sm86_tables_t &tbls, int M, int top_k, uint32_t seed
) {
    uint32_t rng = seed;
    const int E = ws.E, N1 = ws.N1, K1 = ws.K1, N2 = ws.N2;
    std::vector<__half> h_X((size_t)M * K1);
    for (auto &v : h_X) v = __float2half(rand_uniform(rng, -1.5f, 1.5f));
    std::vector<int32_t> h_ids((size_t)M * top_k);
    std::vector<float> h_wts((size_t)M * top_k);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            h_ids[m * top_k + k] = (int32_t)((m * 13 + k * 37) % E);
            h_wts[m * top_k + k] = 3.16f / (float)top_k;
        }
    }

    size_t ws_bytes = s4x_v1p1_sm86_fused_moe_workspace_bytes(M, E, top_k, N1, K1, N2, S4X_V1P1_ACT_B128);
    void *d_X = nullptr, *d_Y_eager = nullptr, *d_Y_graph = nullptr, *d_ws = nullptr;
    int32_t *d_ids = nullptr;
    float *d_wts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Y_eager, (size_t)M * N2 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Y_graph, (size_t)M * N2 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    s4x_v1p1_sm86_fused_moe_desc_t desc{};
    desc.d_X = d_X;
    desc.d_topk_ids = d_ids;
    desc.d_topk_weights = d_wts;
    desc.d_Y = d_Y_eager;
    desc.d_q_w1 = ws.d_q_w1;
    desc.d_s_row_w1 = ws.d_s_row_w1;
    desc.d_q_w2 = ws.d_q_w2;
    desc.d_s_row_w2 = ws.d_s_row_w2;
    desc.tbls = &tbls;
    desc.d_sign_u128_w1 = ws.d_u1;
    desc.d_sign_v128_w1 = ws.d_v1;
    desc.d_sign_u128_w2 = ws.d_u2;
    desc.d_sign_v128_w2 = ws.d_v2;
    desc.M = M; desc.E = E; desc.top_k = top_k; desc.N1 = N1; desc.K1 = K1; desc.N2 = N2;
    desc.rate_w1 = ws.rate_w1; desc.rate_w2 = ws.rate_w2;
    desc.act_mode = S4X_V1P1_ACT_B128;
    desc.moe_act = S4X_MOE_ACT_CLAMPED_RELU2;
    desc.dtype = S4X_MOE_DTYPE_F16;
    desc.clamp_scale = 16.0f;
    desc.workspace = d_ws;
    desc.workspace_bytes = ws_bytes;

    // Eager run
    CUDA_CHECK(s4x_v1p1_sm86_fused_moe(&desc, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // CUDA Graph capture + replay (twice to confirm workspace reuse is clean)
    desc.d_Y = d_Y_graph;
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(s4x_v1p1_sm86_fused_moe(&desc, stream));
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    CUDA_CHECK(cudaMemsetAsync(d_Y_graph, 0x5A, (size_t)M * N2 * sizeof(__half), stream));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> h_eager((size_t)M * N2), h_graph((size_t)M * N2);
    CUDA_CHECK(cudaMemcpy(h_eager.data(), d_Y_eager, h_eager.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_graph.data(), d_Y_graph, h_graph.size() * 2, cudaMemcpyDeviceToHost));

    int bit_diffs = 0;
    double max_diff = 0.0;
    for (size_t i = 0; i < h_eager.size(); ++i) {
        if (h_eager[i] != h_graph[i]) {
            bit_diffs++;
            __half a = __ushort_as_half(h_eager[i]);
            __half b = __ushort_as_half(h_graph[i]);
            max_diff = std::max(max_diff, fabs((double)__half2float(a) - (double)__half2float(b)));
        }
    }
    bool pass = (bit_diffs == 0 && max_diff == 0.0);
    printf("[%s] CUDA_GRAPH_PARITY rate=%s M=%-4d | bit_diffs=%d max_diff=%.3e\n",
           pass ? "PASS" : "FAIL", rate_name(ws.rate_w1), M, bit_diffs, max_diff);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_X); cudaFree(d_Y_eager); cudaFree(d_Y_graph);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_ws);
    return pass;
}

static void run_benchmark(const s4x_v1p1_sm86_tables_t &tbls, const int8_t *h_tbl_256, const int8_t *h_tbl_1024) {
    const int E = 512, top_k = 10, N1 = 1024, K1 = 768, N2 = 768;
    const int Ms[] = {1, 4, 16, 512, 2048};
    const s4x_v1p1_rate_t rates[] = {S4X_V1P1_RATE_2P5, S4X_V1P1_RATE_3P0};

    printf("\n=== S4X-RPQ v1.1 Fused MoE Benchmark (E=%d, top_k=%d, N1=%d, K1=%d, N2=%d) ===\n",
           E, top_k, N1, K1, N2);

    for (s4x_v1p1_rate_t r : rates) {
        WeightSet ws;
        ws.init(E, N1, K1, N2, N1, r, r, 0xBEEF0001u + (uint32_t)r, h_tbl_256, h_tbl_1024);
        s4x_v1p1_profile_t prof = profile_for_rate(r);
        double expert_bytes_both =
            (double)((N1 / 16) * (K1 / 64) + (N2 / 16) * (N1 / 64)) * (double)prof.strip_bytes
            + (double)(N1 + N2) * 4.0;

        for (int M : Ms) {
            uint32_t rng = 0x12345678u + (uint32_t)M;
            std::vector<__half> h_X((size_t)M * K1);
            for (auto &v : h_X) v = __float2half(rand_uniform(rng, -1.0f, 1.0f));
            std::vector<int32_t> h_ids((size_t)M * top_k);
            std::vector<float> h_wts((size_t)M * top_k);
            std::vector<uint8_t> active(E, 0);
            int num_unique = 0;
            for (int m = 0; m < M; ++m) {
                std::vector<int32_t> chosen;
                for (int k = 0; k < top_k; ++k) {
                    int32_t e;
                    do { e = (int32_t)(xorshift32(rng) % (uint32_t)E); }
                    while (std::find(chosen.begin(), chosen.end(), e) != chosen.end());
                    chosen.push_back(e);
                    h_ids[m * top_k + k] = e;
                    h_wts[m * top_k + k] = 3.16f / (float)top_k;
                    if (!active[e]) { active[e] = 1; num_unique++; }
                }
            }

            size_t ws_bytes = s4x_v1p1_sm86_fused_moe_workspace_bytes(M, E, top_k, N1, K1, N2, S4X_V1P1_ACT_B128);
            void *d_X, *d_Y, *d_ws;
            int32_t *d_ids;
            float *d_wts;
            CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
            CUDA_CHECK(cudaMalloc(&d_Y, (size_t)M * N2 * 2));
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
            CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * 4));
            CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
            CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

            s4x_v1p1_sm86_fused_moe_desc_t desc{};
            desc.d_X = d_X; desc.d_topk_ids = d_ids; desc.d_topk_weights = d_wts; desc.d_Y = d_Y;
            desc.d_q_w1 = ws.d_q_w1; desc.d_s_row_w1 = ws.d_s_row_w1;
            desc.d_q_w2 = ws.d_q_w2; desc.d_s_row_w2 = ws.d_s_row_w2;
            desc.tbls = &tbls;
            desc.d_sign_u128_w1 = ws.d_u1; desc.d_sign_v128_w1 = ws.d_v1;
            desc.d_sign_u128_w2 = ws.d_u2; desc.d_sign_v128_w2 = ws.d_v2;
            desc.M = M; desc.E = E; desc.top_k = top_k; desc.N1 = N1; desc.K1 = K1; desc.N2 = N2;
            desc.rate_w1 = r; desc.rate_w2 = r;
            desc.act_mode = S4X_V1P1_ACT_B128;
            desc.moe_act = S4X_MOE_ACT_CLAMPED_RELU2;
            desc.dtype = S4X_MOE_DTYPE_F16;
            desc.clamp_scale = 16.0f;
            desc.workspace = d_ws; desc.workspace_bytes = ws_bytes;

            for (int i = 0; i < 10; ++i) CUDA_CHECK(s4x_v1p1_sm86_fused_moe(&desc, 0));
            CUDA_CHECK(cudaDeviceSynchronize());

            int iters = (M <= 16) ? 200 : 50;
            cudaEvent_t ev0, ev1;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            CUDA_CHECK(cudaEventRecord(ev0, 0));
            for (int i = 0; i < iters; ++i) CUDA_CHECK(s4x_v1p1_sm86_fused_moe(&desc, 0));
            CUDA_CHECK(cudaEventRecord(ev1, 0));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            double us = (double)ms * 1000.0 / (double)iters;

            double read_bytes = (double)num_unique * expert_bytes_both;
            double gbps = (read_bytes / (us * 1e-6)) * 1e-9;
            double mbu = gbps / 360.0 * 100.0; // RTX 3060 360 GB/s peak
            double ops = 2.0 * (double)M * (double)top_k * ((double)N1 * K1 + (double)N2 * N1);
            double tops = (ops / (us * 1e-6)) * 1e-12;

            printf("BENCH rate=%s M=%-4d unique_exp=%-3d | lat=%8.2f us | eff_BW=%6.1f GB/s (MBU=%5.1f%%) | eff_TOPS=%5.2f\n",
                   rate_name(r), M, num_unique, us, gbps, mbu, tops);

            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
            cudaFree(d_X); cudaFree(d_Y); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_ws);
        }
        ws.destroy();
    }
}

int main(int argc, char **argv) {
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) bench_only = true;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("Device %d: %s (sm_%d%d, %d SMs, %.1f GiB)\n",
           dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    int8_t h_tbl_256[256], h_tbl_1024[1024];
    s4x_v1p1_init_s8_table_256(h_tbl_256);
    s4x_v1p1_init_s8_table_1024(h_tbl_1024);

    s4x_v1p1_sm86_tables_t tbls{};
    CUDA_CHECK(s4x_v1p1_sm86_init_tables(&tbls));

    if (bench_only) {
        run_benchmark(tbls, h_tbl_256, h_tbl_1024);
        CUDA_CHECK(s4x_v1p1_sm86_free_tables(&tbls));
        return 0;
    }

    int total = 0, passed = 0;
    auto record = [&](bool ok) { total++; if (ok) passed++; };

    // ------------------------------------------------------------------------
    // Suite A: Exact Latent MoE TP=4 Shape (E=512, top_k=10, N1=1024, K1=768, N2=768)
    //          All 4 rates x a8_tok & a8_b128 x FP16 & BF16 x M in {1, 4, 8, 16, 32, 64, 512, 576}
    // ------------------------------------------------------------------------
    printf("\n=== Suite A: E=512, top_k=10, N1=1024, K1=768, N2=768 (CLAMPED_RELU2) ===\n");
    const s4x_v1p1_rate_t all_rates[4] = {
        S4X_V1P1_RATE_2P5, S4X_V1P1_RATE_3P0, S4X_V1P1_RATE_3P5, S4X_V1P1_RATE_4P0
    };
    const int main_Ms[] = {1, 4, 8, 16, 32, 64, 512};
    const s4x_v1p1_act_mode_t act_modes[2] = {S4X_V1P1_ACT_TOK, S4X_V1P1_ACT_B128};
    const s4x_moe_dtype_t dtypes[2] = {S4X_MOE_DTYPE_F16, S4X_MOE_DTYPE_BF16};

    for (int ri = 0; ri < 4; ++ri) {
        s4x_v1p1_rate_t r = all_rates[ri];
        WeightSet ws;
        ws.init(512, 1024, 768, 768, 1024, r, r, 0x54580000u + (uint32_t)ri * 1009u, h_tbl_256, h_tbl_1024);

        for (int M : main_Ms) {
            for (s4x_v1p1_act_mode_t am : act_modes) {
                for (s4x_moe_dtype_t dt : dtypes) {
                    // Test every combination on M in {1, 4, 16, 32, 64} and both modes/dtypes on M=8, 512
                    bool ok = run_one_case(
                        ws, tbls, M, 10, am, S4X_MOE_ACT_CLAMPED_RELU2, dt,
                        true, false, false,
                        0xA0000000u + (uint32_t)(ri * 10000 + M * 10 + (int)am * 2 + (int)dt),
                        "MAIN_512E"
                    );
                    record(ok);
                }
            }
        }

        // Also verify BM=32 prefill path (M > 512) for every rate
        record(run_one_case(
            ws, tbls, 576, 10, S4X_V1P1_ACT_B128, S4X_MOE_ACT_CLAMPED_RELU2, S4X_MOE_DTYPE_F16,
            true, false, false, 0xB0000000u + (uint32_t)ri, "PREFILL_BM32"
        ));
        record(run_one_case(
            ws, tbls, 576, 10, S4X_V1P1_ACT_TOK, S4X_MOE_ACT_CLAMPED_RELU2, S4X_MOE_DTYPE_BF16,
            true, false, false, 0xB1000000u + (uint32_t)ri, "PREFILL_BM32"
        ));

        // On 2.5b and 3.0b: test cancellation (v2 == NULL), collision stress (M=16), f16 wrapper, CUDA Graph
        if (r == S4X_V1P1_RATE_2P5 || r == S4X_V1P1_RATE_3P0) {
            for (int M : {1, 4, 64}) {
                record(run_one_case(
                    ws, tbls, M, 10, S4X_V1P1_ACT_B128, S4X_MOE_ACT_CLAMPED_RELU2, S4X_MOE_DTYPE_F16,
                    false, false, false, 0xC0000000u + (uint32_t)(ri * 100 + M), "NO_V2_CANCEL"
                ));
                record(run_one_case(
                    ws, tbls, M, 10, S4X_V1P1_ACT_TOK, S4X_MOE_ACT_CLAMPED_RELU2, S4X_MOE_DTYPE_BF16,
                    false, false, false, 0xC1000000u + (uint32_t)(ri * 100 + M), "NO_V2_CANCEL"
                ));
            }
            // Adversarial collision: all 16 tokens route to exact same 10 experts (c = 16 > C_TILE = 4)
            record(run_one_case(
                ws, tbls, 16, 10, S4X_V1P1_ACT_B128, S4X_MOE_ACT_CLAMPED_RELU2, S4X_MOE_DTYPE_F16,
                true, true, false, 0xC2000000u + (uint32_t)ri, "COLLISION_C16"
            ));
            // Convenience wrapper test
            record(run_one_case(
                ws, tbls, 4, 10, S4X_V1P1_ACT_B128, S4X_MOE_ACT_CLAMPED_RELU2, S4X_MOE_DTYPE_F16,
                true, false, true, 0xC3000000u + (uint32_t)ri, "F16_WRAPPER"
            ));
            // CUDA Graph capture + replay parity (diff == 0.0)
            record(test_cuda_graph_parity(ws, tbls, 1, 10, 0xD0000000u + (uint32_t)ri));
            record(test_cuda_graph_parity(ws, tbls, 4, 10, 0xD1000000u + (uint32_t)ri));
            record(test_cuda_graph_parity(ws, tbls, 64, 10, 0xD2000000u + (uint32_t)ri));
        }
        ws.destroy();
    }

    // ------------------------------------------------------------------------
    // Suite B: SWIGLU (N1=2048, K1=768, N2=768, E=64, top_k=4, M in {1, 4, 64})
    //          + Mixed rate_w1 != rate_w2 test
    // ------------------------------------------------------------------------
    printf("\n=== Suite B: E=64, top_k=4, N1=2048, K1=768, N2=768 (SWIGLU & Mixed Rates) ===\n");
    {
        WeightSet ws_sw;
        ws_sw.init(64, 2048, 768, 768, 1024, S4X_V1P1_RATE_3P0, S4X_V1P1_RATE_2P5, 0xE0001111u, h_tbl_256, h_tbl_1024);
        for (int M : {1, 4, 64}) {
            for (s4x_v1p1_act_mode_t am : act_modes) {
                for (s4x_moe_dtype_t dt : dtypes) {
                    record(run_one_case(
                        ws_sw, tbls, M, 4, am, S4X_MOE_ACT_SWIGLU, dt,
                        true, false, false,
                        0xE1000000u + (uint32_t)(M * 10 + (int)am * 2 + (int)dt),
                        "SWIGLU_MIX"
                    ));
                }
            }
        }
        // Also test SWIGLU with v2 == NULL
        record(run_one_case(
            ws_sw, tbls, 4, 4, S4X_V1P1_ACT_B128, S4X_MOE_ACT_SWIGLU, S4X_MOE_DTYPE_F16,
            false, false, false, 0xE2000000u, "SWIGLU_NO_V2"
        ));
        ws_sw.destroy();
    }

    printf("\n===========================================================\n");
    printf("SUMMARY: %d / %d PASSED\n", passed, total);
    printf("===========================================================\n");

    CUDA_CHECK(s4x_v1p1_sm86_free_tables(&tbls));
    return (passed == total) ? 0 : 1;
}
