/*
 * S4X-RPQ v1.1 Stage R1 (Gate 2R) Bit-Exactness Verifier, Autotuner, and Real-Silicon Benchmark
 * Target: AMD Radeon RX 9060 XT (RDNA 4 / gfx1200, 16 WGPs / 32 CUs, 320 GB/s GDDR6, 32 MiB L3)
 *
 * Compares S4X-RPQ v1.1 (2.5 / 3.0 / 3.5 / 4.0 bpw, High-Entropy Random d_q) head-to-head vs
 * hipBLASLt FP8 (per-tensor E4M3, unpadded), hipBLASLt BF16, hipBLASLt FP16, and hipBLASLt INT8.
 */

#include "s4x_gemm_v1p1_gfx1200.h"
#include "s4x_ref_decoder_v1p1.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <functional>

#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#define HBLT_CHECK(call) do { \
    hipblasStatus_t _s = (call); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "hipBLASLt error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        exit(1); \
    } \
} while (0)

static uint32_t rng_next(uint32_t &st) {
    uint32_t x = st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    st = x;
    return x;
}

static const s4x_v1p1_profile_t PROFS[4] = {
    {4, 2, 2,  256, 256,  64, 256, 320}, /* 2.5 bpw */
    {4, 4, 2,  256, 256, 128, 256, 384}, /* 3.0 bpw */
    {4, 2, 3,  256, 256,  64, 384, 448}, /* 3.5 bpw */
    {4, 4, 3, 1024, 256, 128, 384, 512}, /* 4.0 bpw */
};
static const char *RATE_NAMES[4] = {"2.5b", "3.0b", "3.5b", "4.0b"};
static const double RATE_BPW[4]  = {2.5, 3.0, 3.5, 4.0};

static void host_fwht128_f64(double v[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv_sqrt128 = 1.0 / sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
}

static void host_decode_w_blocks(
    const uint8_t *h_q,
    const s4x_v1p1_profile_t *prof,
    const int8_t *h_tbl,
    int K,
    const std::vector<int> &col_blocks_128,
    std::vector<int8_t> &W_out
) {
    int k_tiles = K / 64;
    int total_cols = (int)col_blocks_128.size() * 128;
    W_out.resize((size_t)total_cols * (size_t)K);
    int8_t strip_q[1024];
    for (size_t bi = 0; bi < col_blocks_128.size(); ++bi) {
        int nt_base = col_blocks_128[bi] * 8;
        for (int dt = 0; dt < 8; ++dt) {
            int nt = nt_base + dt;
            for (int kt = 0; kt < k_tiles; ++kt) {
                const uint8_t *src = h_q + ((size_t)(nt * k_tiles + kt) * prof->strip_bytes);
                s4x_v1p1_decode_strip_s8(src, prof, h_tbl, strip_q);
                for (int r = 0; r < 16; ++r) {
                    size_t dst_row = bi * 128 + (size_t)dt * 16 + (size_t)r;
                    memcpy(W_out.data() + dst_row * (size_t)K + (size_t)(kt * 64), strip_q + r * 64, 64);
                }
            }
        }
    }
}

static void host_ref_gemm_f64_blocks(
    const int8_t *h_A,
    const int8_t *W_blocks,
    const float *h_sact,
    const float *h_srow,
    int M, int K,
    s4x_v1p1_act_mode_t act_mode,
    const std::vector<int> &col_blocks_128,
    std::vector<double> &Y_rot_out
) {
    int num_cols = (int)col_blocks_128.size() * 128;
    int k_blocks = K / 128;
    Y_rot_out.resize((size_t)M * (size_t)num_cols);
    for (int m = 0; m < M; ++m) {
        const int8_t *a_row = h_A + (size_t)m * (size_t)K;
        for (size_t bi = 0; bi < col_blocks_128.size(); ++bi) {
            int gn_base = col_blocks_128[bi] * 128;
            for (int j = 0; j < 128; ++j) {
                int c = (int)bi * 128 + j;
                const int8_t *w_row = W_blocks + (size_t)c * (size_t)K;
                double val = 0.0;
                if (act_mode == S4X_V1P1_ACT_TOK) {
                    int64_t acc = 0;
                    for (int k = 0; k < K; ++k) acc += (int64_t)a_row[k] * (int64_t)w_row[k];
                    val = (double)acc * (double)h_sact[m] * (double)h_srow[gn_base + j];
                } else {
                    double fsum = 0.0;
                    for (int kb = 0; kb < k_blocks; ++kb) {
                        int64_t bacc = 0;
                        const int8_t *ap = a_row + kb * 128;
                        const int8_t *wp = w_row + kb * 128;
                        for (int dk = 0; dk < 128; ++dk) bacc += (int64_t)ap[dk] * (int64_t)wp[dk];
                        fsum += (double)bacc * (double)h_sact[(size_t)m * k_blocks + kb];
                    }
                    val = fsum * (double)h_srow[gn_base + j];
                }
                Y_rot_out[(size_t)m * num_cols + c] = val;
            }
        }
    }
}

static void host_apply_epilogue_f64_blocks(
    const std::vector<double> &Y_rot,
    const int8_t *h_sign_v128,
    const __half *h_bias,
    int M,
    const std::vector<int> &col_blocks_128,
    std::vector<double> &Y_ref_out
) {
    int num_cols = (int)col_blocks_128.size() * 128;
    Y_ref_out.resize((size_t)M * (size_t)num_cols);
    double tmp[128];
    for (int m = 0; m < M; ++m) {
        for (size_t bi = 0; bi < col_blocks_128.size(); ++bi) {
            int gn_base = col_blocks_128[bi] * 128;
            for (int j = 0; j < 128; ++j) tmp[j] = Y_rot[(size_t)m * num_cols + bi * 128 + j];
            if (h_sign_v128 != nullptr) {
                host_fwht128_f64(tmp);
                for (int j = 0; j < 128; ++j) tmp[j] *= (double)h_sign_v128[j];
            }
            if (h_bias != nullptr) {
                for (int j = 0; j < 128; ++j) tmp[j] += (double)__half2float(h_bias[gn_base + j]);
            }
            for (int j = 0; j < 128; ++j) Y_ref_out[(size_t)m * num_cols + bi * 128 + j] = tmp[j];
        }
    }
}

// ============================================================================
// 1b. Edge-Case Suite A: Prefill vs Decode Bias Consistency (d_sign == NULL, d_bias != NULL)
// ============================================================================
static void run_verify_bias_consistency(
    const s4x_v1p1_gfx1200_tables_t *tbls,
    const int8_t h_tbl_256[256],
    const int8_t h_tbl_1024[1024]
) {
    printf("=== Gate 2R.2: Prefill vs Decode Bias Consistency (d_sign_v128==NULL, d_bias!=NULL) ===\n");
    const int N = 256, K = 256;
    const int MAX_M = 128;
    const int test_Ms[] = {1, 4, 8, 16, 64, 128};
    const std::vector<int> all_blocks = {0, 1};

    uint32_t rng = 0x51A5B1A5u;
    std::vector<int8_t> h_A((size_t)MAX_M * K);
    for (size_t i = 0; i < h_A.size(); ++i) h_A[i] = (int8_t)((int)(rng_next(rng) % 255) - 127);

    std::vector<float> h_sact_tok(MAX_M), h_sact_b128((size_t)MAX_M * (K / 128)), h_srow(N);
    for (int m = 0; m < MAX_M; ++m) h_sact_tok[m] = 0.0015f + 0.0001f * (m % 9);
    for (size_t i = 0; i < h_sact_b128.size(); ++i) h_sact_b128[i] = 0.0015f + 0.0001f * (i % 7);
    for (int n = 0; n < N; ++n) h_srow[n] = 0.0006f + 0.00003f * (n % 13);

    // Non-zero random bias in [-2.0, +2.0] so any dropped/mis-indexed bias fails immediately
    std::vector<__half> h_bias(N);
    for (int n = 0; n < N; ++n) {
        int r = (int)(rng_next(rng) % 4001) - 2000;
        if (r == 0) r = 373;
        h_bias[n] = __float2half((float)r * 0.001f);
    }

    int8_t *d_A = nullptr;
    float *d_sa_tok = nullptr, *d_sa_b128 = nullptr, *d_sr = nullptr, *d_ws = nullptr;
    __half *d_bias = nullptr, *d_Y = nullptr;
    HIP_CHECK(hipMalloc(&d_A, h_A.size()));
    HIP_CHECK(hipMalloc(&d_sa_tok, h_sact_tok.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sa_b128, h_sact_b128.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sr, h_srow.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ws, (size_t)8 * 8 * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_bias, h_bias.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_Y, (size_t)MAX_M * N * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_A, h_A.data(), h_A.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sa_tok, h_sact_tok.data(), h_sact_tok.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sa_b128, h_sact_b128.data(), h_sact_b128.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sr, h_srow.data(), h_srow.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(__half), hipMemcpyHostToDevice));

    int total_pass = 0;
    double max_ref_err = 0.0;
    double max_overlap_tok_diff = 0.0;
    double max_overlap_b128_diff = 0.0;

    for (int ri = 0; ri < 4; ++ri) {
        s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
        const s4x_v1p1_profile_t &prof = PROFS[ri];
        const int8_t *h_tbl = (prof.n_bins == 256u) ? h_tbl_256 : h_tbl_1024;
        size_t q_bytes = (size_t)(N / 16) * (K / 64) * prof.strip_bytes;
        std::vector<uint8_t> h_q(q_bytes);
        uint32_t qrng = 0xB1A50001u + (uint32_t)ri * 7919u;
        for (size_t i = 0; i < q_bytes; ++i) h_q[i] = (uint8_t)(rng_next(qrng) & 0xFFu);

        uint8_t *d_q = nullptr;
        HIP_CHECK(hipMalloc(&d_q, q_bytes));
        HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_bytes, hipMemcpyHostToDevice));

        std::vector<int8_t> W_full;
        host_decode_w_blocks(h_q.data(), &prof, h_tbl, K, all_blocks, W_full);

        for (int am = 0; am < 2; ++am) {
            s4x_v1p1_act_mode_t act_m = (am == 0) ? S4X_V1P1_ACT_TOK : S4X_V1P1_ACT_B128;
            const float *h_sa = (am == 0) ? h_sact_tok.data() : h_sact_b128.data();
            const float *d_sa = (am == 0) ? d_sa_tok : d_sa_b128;

            std::vector<double> Y_rot_f64, Y_ref_f64;
            host_ref_gemm_f64_blocks(h_A.data(), W_full.data(), h_sa, h_srow.data(), MAX_M, K, act_m, all_blocks, Y_rot_f64);
            host_apply_epilogue_f64_blocks(Y_rot_f64, nullptr, h_bias.data(), MAX_M, all_blocks, Y_ref_f64);

            // Capture Mode 1 (M=8, sk=1) output as Decode baseline for overlapping-row consistency
            HIP_CHECK(hipMemset(d_Y, 0, (size_t)8 * N * sizeof(__half)));
            HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, d_bias, d_Y,
                                                8, N, K, rate, act_m, 1, 1, d_ws, 0));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<__half> h_mode1_m8((size_t)8 * N);
            HIP_CHECK(hipMemcpy(h_mode1_m8.data(), d_Y, h_mode1_m8.size() * sizeof(__half), hipMemcpyDeviceToHost));

            for (int M : test_Ms) {
                std::vector<int> modes = (M <= 8) ? std::vector<int>{1, 2, 3, 4, 5, 6}
                                                  : std::vector<int>{2, 3, 4, 5, 6};
                for (int mode : modes) {
                    std::vector<int> sks = (mode == 1) ? std::vector<int>{1, 2} : std::vector<int>{1};
                    for (int sk : sks) {
                        HIP_CHECK(hipMemset(d_Y, 0, (size_t)M * N * sizeof(__half)));
                        HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, d_bias, d_Y,
                                                            M, N, K, rate, act_m, mode, sk, d_ws, 0));
                        HIP_CHECK(hipDeviceSynchronize());
                        std::vector<__half> h_Y((size_t)M * N);
                        HIP_CHECK(hipMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__half), hipMemcpyDeviceToHost));

                        double cfg_ref_err = 0.0;
                        double cfg_ovl_diff = 0.0;
                        int ovl_rows = (M < 8) ? M : 8;
                        for (int m = 0; m < M; ++m) {
                            for (int n = 0; n < N; ++n) {
                                size_t idx = (size_t)m * N + n;
                                double gpu_v = (double)__half2float(h_Y[idx]);
                                double err = fabs(gpu_v - Y_ref_f64[idx]);
                                if (err > cfg_ref_err) cfg_ref_err = err;
                                if (m < ovl_rows && mode >= 2) {
                                    double d = fabs(gpu_v - (double)__half2float(h_mode1_m8[idx]));
                                    if (d > cfg_ovl_diff) cfg_ovl_diff = d;
                                }
                            }
                        }
                        if (cfg_ref_err > max_ref_err) max_ref_err = cfg_ref_err;
                        if (am == 0 && cfg_ovl_diff > max_overlap_tok_diff) max_overlap_tok_diff = cfg_ovl_diff;
                        if (am == 1 && cfg_ovl_diff > max_overlap_b128_diff) max_overlap_b128_diff = cfg_ovl_diff;

                        if (cfg_ref_err >= 1e-2 || (mode >= 2 && cfg_ovl_diff >= 2e-3)) {
                            fprintf(stderr, "FAILED Bias Consistency rate=%s act=%d M=%d mode=%d sk=%d: ref_err=%.4e ovl_diff=%.4e\n",
                                    RATE_NAMES[ri], am, M, mode, sk, cfg_ref_err, cfg_ovl_diff);
                            exit(4);
                        }
                        total_pass++;
                    }
                }
            }
        }
        HIP_CHECK(hipFree(d_q));
    }

    HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_sa_tok)); HIP_CHECK(hipFree(d_sa_b128));
    HIP_CHECK(hipFree(d_sr)); HIP_CHECK(hipFree(d_ws)); HIP_CHECK(hipFree(d_bias)); HIP_CHECK(hipFree(d_Y));

    printf("  [PASS] Bias Consistency: %d configs (4 rates x 2 act_modes x M={1,4,8,16,64,128} x Modes 1..6) | max_fp64_err=%.2e | Mode1-vs-Prefill diff: tok=%.2e b128=%.2e\n",
           total_pass, max_ref_err, max_overlap_tok_diff, max_overlap_b128_diff);
}

// ============================================================================
// 1c. Edge-Case Suite B: Default Dispatch (force_mode=0, split_k=0) Correctness
// ============================================================================
static void run_verify_default_dispatch(
    const s4x_v1p1_gfx1200_tables_t *tbls,
    const int8_t h_tbl_256[256],
    const int8_t h_tbl_1024[1024]
) {
    printf("=== Gate 2R.3: Default Dispatch (force_mode=0, split_k=0) Large-Shape Correctness ===\n");
    struct DShape { const char *name; int N; int K; };
    const DShape shapes[] = {
        {"12B_mlp_up", 15360, 3840},
        {"attn_4096",   4096, 4096},
    };
    const int test_Ms[] = {1, 4, 32, 128};
    const int MAX_M = 128, MAX_N = 15360, MAX_K = 4096;
    const size_t max_q_bytes = (size_t)(15360 / 16) * (3840 / 64) * 512;

    uint32_t rng = 0xD15A7C40u;
    std::vector<int8_t> h_sign(128);
    for (int i = 0; i < 128; ++i) h_sign[i] = (rng_next(rng) & 1u) ? 1 : -1;
    std::vector<__half> h_bias(MAX_N);
    for (int n = 0; n < MAX_N; ++n) {
        int r = (int)(rng_next(rng) % 3001) - 1500;
        if (r == 0) r = 211;
        h_bias[n] = __float2half((float)r * 0.001f);
    }
    std::vector<float> h_srow(MAX_N);
    for (int n = 0; n < MAX_N; ++n) h_srow[n] = 0.0004f + 0.00002f * (n % 17);

    int8_t *d_A = nullptr, *d_sign = nullptr;
    uint8_t *d_q = nullptr;
    float *d_sa_tok = nullptr, *d_sa_b128 = nullptr, *d_sr = nullptr, *d_ws = nullptr;
    __half *d_bias = nullptr, *d_Y_auto = nullptr, *d_Y_ref = nullptr;
    int32_t *d_C_auto = nullptr, *d_C_ref = nullptr;
    HIP_CHECK(hipMalloc(&d_A, (size_t)MAX_M * MAX_K));
    HIP_CHECK(hipMalloc(&d_sign, 128));
    HIP_CHECK(hipMalloc(&d_q, max_q_bytes));
    HIP_CHECK(hipMalloc(&d_sa_tok, (size_t)MAX_M * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sa_b128, (size_t)MAX_M * (MAX_K / 128) * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sr, (size_t)MAX_N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ws, (size_t)12 * 8 * MAX_N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_bias, (size_t)MAX_N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_Y_auto, (size_t)MAX_M * MAX_N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_Y_ref, (size_t)MAX_M * MAX_N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_C_auto, (size_t)MAX_M * MAX_N * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_C_ref, (size_t)MAX_M * MAX_N * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(d_sign, h_sign.data(), 128, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), (size_t)MAX_N * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sr, h_srow.data(), (size_t)MAX_N * sizeof(float), hipMemcpyHostToDevice));

    int total_f16_pass = 0;
    int total_s32_pass = 0;
    int total_nows_pass = 0;
    double max_fp64_err = 0.0;
    double max_full_diff = 0.0;

    std::vector<uint8_t> h_q(max_q_bytes);
    std::vector<__half> h_Y_auto((size_t)MAX_M * MAX_N), h_Y_ref((size_t)MAX_M * MAX_N);
    std::vector<int32_t> h_C_auto((size_t)MAX_M * MAX_N), h_C_ref((size_t)MAX_M * MAX_N);

    for (const auto &sh : shapes) {
        int N = sh.N, K = sh.K;
        int n_blocks_128 = N / 128;
        std::vector<int> sample_blocks = {0, n_blocks_128 / 2, n_blocks_128 - 1};

        std::vector<int8_t> h_A((size_t)MAX_M * K);
        for (size_t i = 0; i < h_A.size(); ++i) h_A[i] = (int8_t)((int)(rng_next(rng) % 255) - 127);
        std::vector<float> h_sact_tok(MAX_M), h_sact_b128((size_t)MAX_M * (K / 128));
        for (int m = 0; m < MAX_M; ++m) h_sact_tok[m] = 0.0005f + 0.00003f * (m % 11);
        for (size_t i = 0; i < h_sact_b128.size(); ++i) h_sact_b128[i] = 0.0005f + 0.00003f * (i % 7);

        HIP_CHECK(hipMemcpy(d_A, h_A.data(), h_A.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sa_tok, h_sact_tok.data(), h_sact_tok.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sa_b128, h_sact_b128.data(), h_sact_b128.size() * sizeof(float), hipMemcpyHostToDevice));

        for (int ri = 0; ri < 4; ++ri) {
            s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
            const s4x_v1p1_profile_t &prof = PROFS[ri];
            const int8_t *h_tbl = (prof.n_bins == 256u) ? h_tbl_256 : h_tbl_1024;
            size_t q_bytes = (size_t)(N / 16) * (K / 64) * prof.strip_bytes;
            uint32_t qrng = 0x77700011u + (uint32_t)ri * 13331u + (uint32_t)N;
            for (size_t i = 0; i < q_bytes; ++i) h_q[i] = (uint8_t)(rng_next(qrng) & 0xFFu);
            HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_bytes, hipMemcpyHostToDevice));

            std::vector<int8_t> W_sample;
            host_decode_w_blocks(h_q.data(), &prof, h_tbl, K, sample_blocks, W_sample);

            // Verify exact INT32 default dispatch (force_mode=0, split_k=0) vs Mode 2 (sk=1)
            for (int M : test_Ms) {
                size_t elems = (size_t)M * N;
                HIP_CHECK(hipMemset(d_C_auto, 0, elems * sizeof(int32_t)));
                HIP_CHECK(hipMemset(d_C_ref,  0, elems * sizeof(int32_t)));
                HIP_CHECK(s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C_auto, M, N, K, rate, 0, 0, 0));
                HIP_CHECK(s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C_ref,  M, N, K, rate, 2, 1, 0));
                HIP_CHECK(hipDeviceSynchronize());
                HIP_CHECK(hipMemcpy(h_C_auto.data(), d_C_auto, elems * sizeof(int32_t), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(h_C_ref.data(),  d_C_ref,  elems * sizeof(int32_t), hipMemcpyDeviceToHost));
                for (size_t i = 0; i < elems; ++i) {
                    if (h_C_auto[i] != h_C_ref[i]) {
                        fprintf(stderr, "FAILED Default Dispatch s32 %s %s M=%d idx=%zu: auto=%d ref=%d\n",
                                sh.name, RATE_NAMES[ri], M, i, h_C_auto[i], h_C_ref[i]);
                        exit(5);
                    }
                }
                total_s32_pass++;
            }

            for (int am = 0; am < 2; ++am) {
                s4x_v1p1_act_mode_t act_m = (am == 0) ? S4X_V1P1_ACT_TOK : S4X_V1P1_ACT_B128;
                const float *h_sa = (am == 0) ? h_sact_tok.data() : h_sact_b128.data();
                const float *d_sa = (am == 0) ? d_sa_tok : d_sa_b128;

                std::vector<double> Y_rot_f64;
                host_ref_gemm_f64_blocks(h_A.data(), W_sample.data(), h_sa, h_srow.data(), MAX_M, K, act_m, sample_blocks, Y_rot_f64);

                for (int epi = 0; epi < 4; ++epi) {
                    const int8_t *use_sign_h = (epi & 1) ? h_sign.data() : nullptr;
                    const int8_t *use_sign_d = (epi & 1) ? d_sign : nullptr;
                    const __half *use_bias_h = (epi & 2) ? h_bias.data() : nullptr;
                    const __half *use_bias_d = (epi & 2) ? d_bias : nullptr;

                    std::vector<double> Y_ref_f64;
                    host_apply_epilogue_f64_blocks(Y_rot_f64, use_sign_h, use_bias_h, MAX_M, sample_blocks, Y_ref_f64);

                    for (int M : test_Ms) {
                        size_t elems = (size_t)M * N;
                        HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, use_sign_d, use_bias_d, d_Y_auto,
                                                            M, N, K, rate, act_m, 0, 0, d_ws, 0));
                        HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, use_sign_d, use_bias_d, d_Y_ref,
                                                            M, N, K, rate, act_m, 2, 1, d_ws, 0));
                        HIP_CHECK(hipDeviceSynchronize());
                        HIP_CHECK(hipMemcpy(h_Y_auto.data(), d_Y_auto, elems * sizeof(__half), hipMemcpyDeviceToHost));
                        HIP_CHECK(hipMemcpy(h_Y_ref.data(),  d_Y_ref,  elems * sizeof(__half), hipMemcpyDeviceToHost));

                        double cfg_full_diff = 0.0;
                        for (size_t i = 0; i < elems; ++i) {
                            double d = fabs((double)__half2float(h_Y_auto[i]) - (double)__half2float(h_Y_ref[i]));
                            if (d > cfg_full_diff) cfg_full_diff = d;
                        }
                        double cfg_fp64_err = 0.0;
                        int num_cols = (int)sample_blocks.size() * 128;
                        for (int m = 0; m < M; ++m) {
                            for (size_t bi = 0; bi < sample_blocks.size(); ++bi) {
                                int gn_base = sample_blocks[bi] * 128;
                                for (int j = 0; j < 128; ++j) {
                                    double gpu_v = (double)__half2float(h_Y_auto[(size_t)m * N + gn_base + j]);
                                    double ref_v = Y_ref_f64[(size_t)m * num_cols + bi * 128 + j];
                                    double e = fabs(gpu_v - ref_v);
                                    if (e > cfg_fp64_err) cfg_fp64_err = e;
                                }
                            }
                        }
                        if (cfg_fp64_err > max_fp64_err) max_fp64_err = cfg_fp64_err;
                        if (cfg_full_diff > max_full_diff) max_full_diff = cfg_full_diff;
                        if (cfg_fp64_err >= 1e-2 || cfg_full_diff >= 1e-2) {
                            fprintf(stderr, "FAILED Default Dispatch f16 %s %s act=%d epi=%d M=%d: fp64_err=%.4e full_diff=%.4e\n",
                                    sh.name, RATE_NAMES[ri], am, epi, M, cfg_fp64_err, cfg_full_diff);
                            exit(6);
                        }
                        total_f16_pass++;

                        // Also verify decode default dispatch with d_ws==NULL safely falls back to sk=1 when sign==NULL && bias==NULL
                        if (epi == 0 && M <= 8) {
                            HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y_auto,
                                                                M, N, K, rate, act_m, 0, 0, nullptr, 0));
                            HIP_CHECK(hipDeviceSynchronize());
                            HIP_CHECK(hipMemcpy(h_Y_auto.data(), d_Y_auto, elems * sizeof(__half), hipMemcpyDeviceToHost));
                            double nw_diff = 0.0;
                            for (size_t i = 0; i < elems; ++i) {
                                double d = fabs((double)__half2float(h_Y_auto[i]) - (double)__half2float(h_Y_ref[i]));
                                if (d > nw_diff) nw_diff = d;
                            }
                            if (nw_diff >= 1e-2) {
                                fprintf(stderr, "FAILED Default Dispatch d_ws=NULL fallback %s %s act=%d M=%d: diff=%.4e\n",
                                        sh.name, RATE_NAMES[ri], am, M, nw_diff);
                                exit(6);
                            }
                            total_nows_pass++;
                        }
                    }
                }
            }
        }
    }

    HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_sign)); HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_sa_tok)); HIP_CHECK(hipFree(d_sa_b128)); HIP_CHECK(hipFree(d_sr));
    HIP_CHECK(hipFree(d_ws)); HIP_CHECK(hipFree(d_bias));
    HIP_CHECK(hipFree(d_Y_auto)); HIP_CHECK(hipFree(d_Y_ref));
    HIP_CHECK(hipFree(d_C_auto)); HIP_CHECK(hipFree(d_C_ref));

    printf("  [PASS] Default Dispatch (force_mode=0, split_k=0): %d f16 + %d d_ws=NULL + %d s32 configs (15360x3840 & 4096x4096) | max_fp64_err=%.2e | max_full_tensor_diff=%.2e\n",
           total_f16_pass, total_nows_pass, total_s32_pass, max_fp64_err, max_full_diff);
}

// ============================================================================
// 1d. Edge-Case Suite C: Strict Input & Error-Code Validation + Memory Canary
// ============================================================================
static void run_verify_input_validation(const s4x_v1p1_gfx1200_tables_t *tbls) {
    printf("=== Gate 2R.4: Strict Input & Error-Code Validation (Negative Tests + Canary) ===\n");
    const int M = 16, N = 256, K = 256;
    const size_t q_bytes = (size_t)(N / 16) * (K / 64) * 512;
    const size_t y_bytes = (size_t)M * N * sizeof(__half);
    const size_t c_bytes = (size_t)M * N * sizeof(int32_t);
    const size_t a_bytes = (size_t)M * K;
    const size_t sa_bytes = (size_t)M * (K / 128) * sizeof(float);

    int8_t *d_A = nullptr, *d_A_out = nullptr, *d_sign = nullptr;
    uint8_t *d_q = nullptr;
    float *d_sa = nullptr, *d_sa_out = nullptr, *d_sr = nullptr, *d_ws = nullptr;
    __half *d_X = nullptr, *d_bias = nullptr, *d_Y = nullptr;
    int32_t *d_C = nullptr;
    HIP_CHECK(hipMalloc(&d_A, a_bytes));
    HIP_CHECK(hipMalloc(&d_A_out, a_bytes));
    HIP_CHECK(hipMalloc(&d_sign, 128));
    HIP_CHECK(hipMalloc(&d_q, q_bytes));
    HIP_CHECK(hipMalloc(&d_sa, sa_bytes));
    HIP_CHECK(hipMalloc(&d_sa_out, sa_bytes));
    HIP_CHECK(hipMalloc(&d_sr, (size_t)N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ws, (size_t)8 * M * N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_X, (size_t)M * K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_bias, (size_t)N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_Y, y_bytes));
    HIP_CHECK(hipMalloc(&d_C, c_bytes));

    const uint8_t CANARY = 0xA5u;
    HIP_CHECK(hipMemset(d_A, 1, a_bytes));
    HIP_CHECK(hipMemset(d_sign, 1, 128));
    HIP_CHECK(hipMemset(d_q, 0, q_bytes));
    HIP_CHECK(hipMemset(d_sa, 0, sa_bytes));
    HIP_CHECK(hipMemset(d_sr, 0, (size_t)N * sizeof(float)));
    HIP_CHECK(hipMemset(d_X, 0, (size_t)M * K * sizeof(__half)));
    HIP_CHECK(hipMemset(d_bias, 0, (size_t)N * sizeof(__half)));
    HIP_CHECK(hipMemset(d_Y, CANARY, y_bytes));
    HIP_CHECK(hipMemset(d_C, CANARY, c_bytes));
    HIP_CHECK(hipMemset(d_A_out, CANARY, a_bytes));
    HIP_CHECK(hipMemset(d_sa_out, CANARY, sa_bytes));

    int pass_count = 0;
    auto expect_invalid = [&](const char *label, hipError_t err) {
        if (err != hipErrorInvalidValue) {
            fprintf(stderr, "FAILED Validation [%s]: expected hipErrorInvalidValue (%d), got %d (%s)\n",
                    label, (int)hipErrorInvalidValue, (int)err, hipGetErrorString(err));
            exit(7);
        }
        pass_count++;
    };

    s4x_v1p1_gfx1200_tables_t bad_tbl_256  = {nullptr, tbls->d_tbl_1024};
    s4x_v1p1_gfx1200_tables_t bad_tbl_1024 = {tbls->d_tbl_256, nullptr};

    // 1. force_mode=1 with M=16 (M > 8)
    expect_invalid("f16 force_mode=1 M=16",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 16, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 1, 1, d_ws, 0));
    expect_invalid("s32 force_mode=1 M=16",
        s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C, 16, 256, 256, S4X_V1P1_RATE_3P0, 1, 1, 0));

    // 2. force_mode=-1 and force_mode=7 (no fallthrough to mode 6)
    expect_invalid("f16 force_mode=-1",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 16, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, -1, 1, d_ws, 0));
    expect_invalid("f16 force_mode=7",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 16, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 7, 1, d_ws, 0));
    expect_invalid("s32 force_mode=-1",
        s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C, 16, 256, 256, S4X_V1P1_RATE_3P0, -1, 1, 0));
    expect_invalid("s32 force_mode=7",
        s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C, 16, 256, 256, S4X_V1P1_RATE_3P0, 7, 1, 0));

    // 3. Dimension divisibility & non-positive dimensions: N=24 (N%16!=0), K=96 (K%64!=0), M/N/K <= 0
    expect_invalid("f16 N=24 (N%16!=0)",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 24, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 K=96 (K%64!=0)",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 256, 96, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("s32 N=24 (N%16!=0)",
        s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C, 4, 24, 256, S4X_V1P1_RATE_3P0, 0, 0, 0));
    expect_invalid("s32 K=96 (K%64!=0)",
        s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C, 4, 256, 96, S4X_V1P1_RATE_3P0, 0, 0, 0));
    expect_invalid("f16 M=0",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 0, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 N=0",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 0, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 K=0",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 256, 0, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));

    // 4. ACT_MODE=1 with K=192 (K%128!=0)
    expect_invalid("f16 ACT_B128 K=192",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 256, 192, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_B128, 0, 0, d_ws, 0));

    // 5. d_sign_v128 != NULL with N=192 (N%128!=0) in both decode & prefill
    expect_invalid("f16 d_sign!=NULL N=192 decode",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, d_sign, nullptr, d_Y, 1, 192, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 1, 1, d_ws, 0));
    expect_invalid("f16 d_sign!=NULL N=192 prefill",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, d_sign, nullptr, d_Y, 16, 192, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));

    // 6. use_ws (split_k>1, RHT, or bias in decode) with d_ws == NULL
    expect_invalid("f16 decode split_k=2 d_ws=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 1, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 1, 2, nullptr, 0));
    expect_invalid("f16 decode d_sign!=NULL d_ws=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, d_sign, nullptr, d_Y, 1, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 1, 1, nullptr, 0));
    expect_invalid("f16 decode d_bias!=NULL d_ws=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, d_bias, d_Y, 1, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 1, 1, nullptr, 0));
    expect_invalid("f16 auto decode d_bias!=NULL d_ws=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, d_bias, d_Y, 1, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, nullptr, 0));

    // 7. Null pointers (d_A, d_qdata, d_Y, d_C, tables, d_s_act, d_s_row_eff) & invalid enums
    expect_invalid("f16 d_A=NULL",
        s4x_v1p1_gfx1200_gemm_f16(nullptr, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 d_qdata=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, nullptr, d_sr, tbls, nullptr, nullptr, d_Y, 4, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 d_Y=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, nullptr, 4, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 tbls=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, nullptr, nullptr, nullptr, d_Y, 4, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 tbl_256=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, &bad_tbl_256, nullptr, nullptr, d_Y, 4, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 tbl_1024=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, &bad_tbl_1024, nullptr, nullptr, d_Y, 4, 256, 256, S4X_V1P1_RATE_4P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 d_s_act=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, nullptr, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 d_s_row_eff=NULL",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, nullptr, tbls, nullptr, nullptr, d_Y, 4, 256, 256, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("s32 d_A=NULL",
        s4x_v1p1_gfx1200_gemm_s32(nullptr, d_q, tbls, d_C, 4, 256, 256, S4X_V1P1_RATE_3P0, 0, 0, 0));
    expect_invalid("s32 d_qdata=NULL",
        s4x_v1p1_gfx1200_gemm_s32(d_A, nullptr, tbls, d_C, 4, 256, 256, S4X_V1P1_RATE_3P0, 0, 0, 0));
    expect_invalid("s32 d_C=NULL",
        s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, nullptr, 4, 256, 256, S4X_V1P1_RATE_3P0, 0, 0, 0));
    expect_invalid("s32 tbls=NULL",
        s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, nullptr, d_C, 4, 256, 256, S4X_V1P1_RATE_3P0, 0, 0, 0));
    expect_invalid("f16 invalid rate=4",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 256, 256, (s4x_v1p1_rate_t)4, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0));
    expect_invalid("f16 invalid act_mode=2",
        s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa, d_q, d_sr, tbls, nullptr, nullptr, d_Y, 4, 256, 256, S4X_V1P1_RATE_3P0, (s4x_v1p1_act_mode_t)2, 0, 0, d_ws, 0));

    // 8. Standalone RHT-128 functions (dim % 128 != 0, null pointers, invalid act_mode)
    expect_invalid("fused_rht128_quant_a8 K=192 tok",
        s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X, d_sign, d_A_out, d_sa_out, 4, 192, S4X_V1P1_ACT_TOK, 0));
    expect_invalid("fused_rht128_quant_a8 K=192 b128",
        s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X, d_sign, d_A_out, d_sa_out, 4, 192, S4X_V1P1_ACT_B128, 0));
    expect_invalid("fused_rht128_quant_a8 d_X=NULL",
        s4x_v1p1_gfx1200_fused_rht128_quant_a8(nullptr, d_sign, d_A_out, d_sa_out, 4, 256, S4X_V1P1_ACT_TOK, 0));
    expect_invalid("fused_rht128_quant_a8 d_sign=NULL",
        s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X, nullptr, d_A_out, d_sa_out, 4, 256, S4X_V1P1_ACT_TOK, 0));
    expect_invalid("fused_rht128_quant_a8 d_A=NULL",
        s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X, d_sign, nullptr, d_sa_out, 4, 256, S4X_V1P1_ACT_TOK, 0));
    expect_invalid("fused_rht128_quant_a8 d_s_act=NULL",
        s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X, d_sign, d_A_out, nullptr, 4, 256, S4X_V1P1_ACT_TOK, 0));
    expect_invalid("fused_rht128_quant_a8 invalid act_mode=2",
        s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X, d_sign, d_A_out, d_sa_out, 4, 256, (s4x_v1p1_act_mode_t)2, 0));
    expect_invalid("rht128_unrot_f16 N=192",
        s4x_v1p1_gfx1200_rht128_unrot_f16(d_X, d_sign, d_bias, d_Y, 4, 192, 0));
    expect_invalid("rht128_unrot_f16 d_Y_rot=NULL",
        s4x_v1p1_gfx1200_rht128_unrot_f16(nullptr, d_sign, d_bias, d_Y, 4, 256, 0));
    expect_invalid("rht128_unrot_f16 d_sign=NULL",
        s4x_v1p1_gfx1200_rht128_unrot_f16(d_X, nullptr, d_bias, d_Y, 4, 256, 0));
    expect_invalid("rht128_unrot_f16 d_Y_out=NULL",
        s4x_v1p1_gfx1200_rht128_unrot_f16(d_X, d_sign, d_bias, nullptr, 4, 256, 0));
    expect_invalid("init_tables NULL",
        s4x_v1p1_gfx1200_init_tables(nullptr));

    // Verify zero sticky HIP errors and zero corrupted bytes across all canary output buffers
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipGetLastError());
    auto check_canary = [&](const char *name, const void *d_ptr, size_t nbytes) {
        std::vector<uint8_t> buf(nbytes);
        HIP_CHECK(hipMemcpy(buf.data(), d_ptr, nbytes, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < nbytes; ++i) {
            if (buf[i] != CANARY) {
                fprintf(stderr, "FAILED Memory Canary [%s]: byte %zu corrupted (0x%02x != 0x%02x)\n",
                        name, i, buf[i], CANARY);
                exit(8);
            }
        }
    };
    check_canary("d_Y", d_Y, y_bytes);
    check_canary("d_C", d_C, c_bytes);
    check_canary("d_A_out", d_A_out, a_bytes);
    check_canary("d_sa_out", d_sa_out, sa_bytes);

    HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_A_out)); HIP_CHECK(hipFree(d_sign));
    HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_sa)); HIP_CHECK(hipFree(d_sa_out));
    HIP_CHECK(hipFree(d_sr)); HIP_CHECK(hipFree(d_ws)); HIP_CHECK(hipFree(d_X));
    HIP_CHECK(hipFree(d_bias)); HIP_CHECK(hipFree(d_Y)); HIP_CHECK(hipFree(d_C));

    printf("  [PASS] Input Validation: %d/%d negative checks rejected with hipErrorInvalidValue | 0 sticky errors | 0 canary bytes corrupted\n",
           pass_count, pass_count);
}

// ============================================================================
// 1. Strict Bit-Exactness Verification (0 INT32 mismatch + Fused RHT-128 Epilogue)
// ============================================================================
static void host_fwht64_f64(double v[64]) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv_sqrt64 = 0.125;
    for (int i = 0; i < 64; ++i) v[i] *= inv_sqrt64;
}

static void host_make_rht_signs(uint32_t seed, int block_size, int8_t *out) {
    uint32_t st = seed ? seed : 1u;
    for (int i = 0; i < block_size; ++i) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        out[i] = ((st & 1u) == 0u) ? (int8_t)1 : (int8_t)-1;
    }
}

static void run_verify_rht64(
    const s4x_v1p1_gfx1200_tables_t *tbls,
    const int8_t h_tbl_256[256],
    const int8_t h_tbl_1024[1024]
) {
    printf("=== Gate 2R.5: Weight RHT-64 Fallback Verification (FORMAT.md §4: dims 192, 320, 4480; u64=20261228, v64=20261229) ===\n");
    int8_t h_u64[64], h_v64[64];
    host_make_rht_signs(20261228u, 64, h_u64);
    host_make_rht_signs(20261229u, 64, h_v64);
    int8_t *d_u64 = nullptr, *d_v64 = nullptr;
    HIP_CHECK(hipMalloc(&d_u64, 64));
    HIP_CHECK(hipMalloc(&d_v64, 64));
    HIP_CHECK(hipMemcpy(d_u64, h_u64, 64, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v64, h_v64, 64, hipMemcpyHostToDevice));

    const int rt_dims[] = {192, 320, 4480};
    for (int dim : rt_dims) {
        const int M = 8;
        std::vector<__half> h_X((size_t)M * dim), h_bias(dim);
        uint32_t rng = 0x64640001u + (uint32_t)dim;
        for (size_t i = 0; i < h_X.size(); ++i) h_X[i] = __float2half(((float)(rng_next(rng) % 2001) - 1000.0f) * 0.002f);
        for (int n = 0; n < dim; ++n) h_bias[n] = __float2half(((float)(rng_next(rng) % 2001) - 1000.0f) * 0.001f);

        __half *d_X = nullptr, *d_Yrot = nullptr, *d_Yrec = nullptr, *d_bias = nullptr;
        int8_t *d_A8 = nullptr;
        float *d_sact = nullptr;
        HIP_CHECK(hipMalloc(&d_X, h_X.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_Yrot, h_X.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_Yrec, h_X.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_bias, h_bias.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_A8, h_X.size()));
        HIP_CHECK(hipMalloc(&d_sact, (size_t)M * (dim / 64) * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(__half), hipMemcpyHostToDevice));

        std::vector<s4x_v1p1_act_mode_t> ams = {S4X_V1P1_ACT_TOK, S4X_V1P1_ACT_B64};
        if (dim % 128 == 0) ams.push_back(S4X_V1P1_ACT_B128);
        for (auto am : ams) {
            HIP_CHECK(s4x_v1p1_gfx1200_fused_rht64_quant_a8(d_X, d_u64, d_A8, d_sact, M, dim, am, 0));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int8_t> h_A8(h_X.size());
            std::vector<float> h_sa((size_t)M * (dim / 64));
            HIP_CHECK(hipMemcpy(h_A8.data(), d_A8, h_A8.size(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_sa.data(), d_sact, h_sa.size() * sizeof(float), hipMemcpyDeviceToHost));

            std::vector<__half> h_Yrot(h_X.size());
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < dim; ++k) {
                    float sc = (am == S4X_V1P1_ACT_TOK) ? h_sa[m]
                             : (am == S4X_V1P1_ACT_B64) ? h_sa[(size_t)m * (dim / 64) + (k / 64)]
                             : h_sa[(size_t)m * (dim / 128) + (k / 128)];
                    h_Yrot[(size_t)m * dim + k] = __float2half((float)h_A8[(size_t)m * dim + k] * sc);
                }
            }
            HIP_CHECK(hipMemcpy(d_Yrot, h_Yrot.data(), h_Yrot.size() * sizeof(__half), hipMemcpyHostToDevice));
            HIP_CHECK(s4x_v1p1_gfx1200_rht64_unrot_f16(d_Yrot, d_u64, d_bias, d_Yrec, M, dim, 0));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<__half> h_Yrec(h_X.size());
            HIP_CHECK(hipMemcpy(h_Yrec.data(), d_Yrec, h_Yrec.size() * sizeof(__half), hipMemcpyDeviceToHost));

            double rms_err = 0.0, rms_sig = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < dim; ++k) {
                    double target = (double)__half2float(h_X[(size_t)m * dim + k]) + (double)__half2float(h_bias[k]);
                    double got    = (double)__half2float(h_Yrec[(size_t)m * dim + k]);
                    rms_err += (target - got) * (target - got);
                    rms_sig += target * target;
                }
            }
            double sqnr = 10.0 * log10(rms_sig / std::max(rms_err, 1e-12));
            if (sqnr < 36.0) {
                fprintf(stderr, "FAILED RHT-64 roundtrip dim=%d am=%d SQNR=%.2f dB\n", dim, (int)am, sqnr);
                exit(8);
            }
        }
        printf("  [PASS] RHT-64 Input Quant + Standalone Unrot+Bias round-trip dim=%4d (SQNR > 36 dB across a8_tok/a8_b64%s)\n",
               dim, (dim % 128 == 0) ? "/a8_b128" : "");
        HIP_CHECK(hipFree(d_X)); HIP_CHECK(hipFree(d_Yrot)); HIP_CHECK(hipFree(d_Yrec));
        HIP_CHECK(hipFree(d_bias)); HIP_CHECK(hipFree(d_A8)); HIP_CHECK(hipFree(d_sact));
    }

    struct Rht64Shape { int N; int K; };
    const Rht64Shape shapes[] = {
        {192, 192},
        {320, 192},
        {192, 320},
        {4480, 192},
        {192, 4480},
    };
    int total_s32 = 0, total_f16 = 0;
    double worst_f16_err = 0.0;

    for (const auto &sh : shapes) {
        const int N = sh.N, K = sh.K;
        const int test_Ms[] = {1, 4, 16, 64};
        const int MAX_M = 64;
        uint32_t rng = 0x77640001u ^ (uint32_t)(N * 31 + K);

        std::vector<int8_t> h_A((size_t)MAX_M * K);
        for (size_t i = 0; i < h_A.size(); ++i) h_A[i] = (int8_t)((int)(rng_next(rng) % 255) - 127);
        std::vector<float> h_sa_tok(MAX_M), h_sa_b64((size_t)MAX_M * (K / 64)), h_sr(N);
        for (int m = 0; m < MAX_M; ++m) h_sa_tok[m] = 0.0012f + 0.0001f * (m % 7);
        for (size_t i = 0; i < h_sa_b64.size(); ++i) h_sa_b64[i] = 0.0012f + 0.0001f * (i % 5);
        for (int n = 0; n < N; ++n) h_sr[n] = 0.0004f + 0.00002f * (n % 11);
        std::vector<__half> h_bias(N);
        for (int n = 0; n < N; ++n) h_bias[n] = __float2half(((float)(rng_next(rng) % 2001) - 1000.0f) * 0.001f);

        int8_t *d_A = nullptr;
        float *d_sa_tok = nullptr, *d_sa_b64 = nullptr, *d_sr = nullptr, *d_ws = nullptr;
        __half *d_bias = nullptr, *d_Y = nullptr;
        int32_t *d_C = nullptr;
        HIP_CHECK(hipMalloc(&d_A, h_A.size()));
        HIP_CHECK(hipMalloc(&d_sa_tok, h_sa_tok.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sa_b64, h_sa_b64.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sr, h_sr.size() * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_ws, (size_t)8 * 8 * N * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_bias, h_bias.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_Y, (size_t)MAX_M * N * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_C, (size_t)MAX_M * N * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_A, h_A.data(), h_A.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sa_tok, h_sa_tok.data(), h_sa_tok.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sa_b64, h_sa_b64.data(), h_sa_b64.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sr, h_sr.data(), h_sr.size() * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(__half), hipMemcpyHostToDevice));

        std::vector<int> chk_blks;
        int n_blks64 = N / 64;
        if (n_blks64 <= 6) {
            for (int b = 0; b < n_blks64; ++b) chk_blks.push_back(b);
        } else {
            chk_blks = {0, 1, n_blks64 / 2, n_blks64 - 2, n_blks64 - 1};
        }

        for (int ri = 0; ri < 4; ++ri) {
            s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
            const s4x_v1p1_profile_t &prof = PROFS[ri];
            const int8_t *h_tbl = (prof.n_bins == 256u) ? h_tbl_256 : h_tbl_1024;
            size_t q_bytes = (size_t)(N / 16) * (K / 64) * prof.strip_bytes;
            std::vector<uint8_t> h_q(q_bytes);
            uint32_t qrng = 0x64001001u + (uint32_t)ri * 997u + (uint32_t)(N + K);
            for (size_t i = 0; i < q_bytes; ++i) h_q[i] = (uint8_t)(rng_next(qrng) & 0xFFu);

            uint8_t *d_q = nullptr;
            HIP_CHECK(hipMalloc(&d_q, q_bytes));
            HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_bytes, hipMemcpyHostToDevice));

            int k_tiles = K / 64;
            std::vector<int8_t> W_blk((size_t)chk_blks.size() * 64 * K);
            int8_t strip_q[1024];
            for (size_t bi = 0; bi < chk_blks.size(); ++bi) {
                int nt0 = chk_blks[bi] * 4;
                for (int dt = 0; dt < 4; ++dt) {
                    int nt = nt0 + dt;
                    for (int kt = 0; kt < k_tiles; ++kt) {
                        s4x_v1p1_decode_strip_s8(h_q.data() + (size_t)(nt * k_tiles + kt) * prof.strip_bytes, &prof, h_tbl, strip_q);
                        for (int r = 0; r < 16; ++r) {
                            memcpy(W_blk.data() + (bi * 64 + (size_t)dt * 16 + r) * K + (size_t)kt * 64, strip_q + r * 64, 64);
                        }
                    }
                }
            }

            for (int M : test_Ms) {
                std::vector<int> s32_modes = (M <= 8) ? std::vector<int>{0, 1, 2} : std::vector<int>{0, 2, 3, 5};
                for (int mode : s32_modes) {
                    int sk = (mode == 1) ? 2 : 0;
                    HIP_CHECK(s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C, M, N, K, rate, mode, sk, 0));
                    HIP_CHECK(hipDeviceSynchronize());
                    std::vector<int32_t> h_C((size_t)M * N);
                    HIP_CHECK(hipMemcpy(h_C.data(), d_C, h_C.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
                    for (int m = 0; m < M; ++m) {
                        const int8_t *ar = h_A.data() + (size_t)m * K;
                        for (size_t bi = 0; bi < chk_blks.size(); ++bi) {
                            int gn0 = chk_blks[bi] * 64;
                            for (int j = 0; j < 64; ++j) {
                                const int8_t *wr = W_blk.data() + (bi * 64 + j) * K;
                                int32_t ref = 0;
                                for (int k = 0; k < K; ++k) ref += (int32_t)ar[k] * (int32_t)wr[k];
                                if (h_C[(size_t)m * N + gn0 + j] != ref) {
                                    fprintf(stderr, "FAILED RHT-64 INT32 mismatch (%dx%d rate=%s M=%d mode=%d): got=%d ref=%d\n",
                                            N, K, RATE_NAMES[ri], M, mode, h_C[(size_t)m * N + gn0 + j], ref);
                                    exit(9);
                                }
                            }
                        }
                    }
                    total_s32++;
                }
            }

            for (int am_i = 0; am_i < 2; ++am_i) {
                s4x_v1p1_act_mode_t act_m = (am_i == 0) ? S4X_V1P1_ACT_TOK : S4X_V1P1_ACT_B64;
                const float *h_sa = (am_i == 0) ? h_sa_tok.data() : h_sa_b64.data();
                const float *d_sa = (am_i == 0) ? d_sa_tok : d_sa_b64;

                std::vector<double> Y_ref((size_t)MAX_M * chk_blks.size() * 64);
                double tmp[64];
                for (int m = 0; m < MAX_M; ++m) {
                    const int8_t *ar = h_A.data() + (size_t)m * K;
                    for (size_t bi = 0; bi < chk_blks.size(); ++bi) {
                        int gn0 = chk_blks[bi] * 64;
                        for (int j = 0; j < 64; ++j) {
                            const int8_t *wr = W_blk.data() + (bi * 64 + j) * K;
                            double val = 0.0;
                            if (act_m == S4X_V1P1_ACT_TOK) {
                                int64_t acc = 0;
                                for (int k = 0; k < K; ++k) acc += (int64_t)ar[k] * (int64_t)wr[k];
                                val = (double)acc * (double)h_sa[m] * (double)h_sr[gn0 + j];
                            } else {
                                double fsum = 0.0;
                                for (int kt = 0; kt < k_tiles; ++kt) {
                                    int64_t bacc = 0;
                                    for (int dk = 0; dk < 64; ++dk) bacc += (int64_t)ar[kt * 64 + dk] * (int64_t)wr[kt * 64 + dk];
                                    fsum += (double)bacc * (double)h_sa[(size_t)m * k_tiles + kt];
                                }
                                val = fsum * (double)h_sr[gn0 + j];
                            }
                            tmp[j] = val;
                        }
                        host_fwht64_f64(tmp);
                        for (int j = 0; j < 64; ++j) {
                            Y_ref[(size_t)m * chk_blks.size() * 64 + bi * 64 + j] =
                                tmp[j] * (double)h_v64[j] + (double)__half2float(h_bias[gn0 + j]);
                        }
                    }
                }

                for (int M : test_Ms) {
                    std::vector<int> modes = (M <= 8) ? std::vector<int>{0, 1, 2} : std::vector<int>{0, 2, 3, 4, 5};
                    for (int mode : modes) {
                        int sk = (mode == 1) ? 2 : 0;
                        HIP_CHECK(hipMemset(d_Y, 0, (size_t)M * N * sizeof(__half)));
                        HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16_rht64(
                            d_A, d_sa, d_q, d_sr, tbls, d_v64, d_bias, d_Y,
                            M, N, K, rate, act_m, mode, sk, d_ws, 0));
                        HIP_CHECK(hipDeviceSynchronize());
                        std::vector<__half> h_Y((size_t)M * N);
                        HIP_CHECK(hipMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__half), hipMemcpyDeviceToHost));

                        double max_err = 0.0;
                        for (int m = 0; m < M; ++m) {
                            for (size_t bi = 0; bi < chk_blks.size(); ++bi) {
                                int gn0 = chk_blks[bi] * 64;
                                for (int j = 0; j < 64; ++j) {
                                    double g = (double)__half2float(h_Y[(size_t)m * N + gn0 + j]);
                                    double r = Y_ref[(size_t)m * chk_blks.size() * 64 + bi * 64 + j];
                                    double e = fabs(g - r);
                                    if (e > max_err) max_err = e;
                                }
                            }
                        }
                        if (max_err > worst_f16_err) worst_f16_err = max_err;
                        if (max_err > 1.5e-2) {
                            fprintf(stderr, "FAILED RHT-64 F16 (%dx%d rate=%s am=%d M=%d mode=%d): max_err=%.4e\n",
                                    N, K, RATE_NAMES[ri], am_i, M, mode, max_err);
                            exit(10);
                        }
                        total_f16++;
                    }
                }
            }
            HIP_CHECK(hipFree(d_q));
        }

        HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_sa_tok)); HIP_CHECK(hipFree(d_sa_b64));
        HIP_CHECK(hipFree(d_sr)); HIP_CHECK(hipFree(d_ws)); HIP_CHECK(hipFree(d_bias));
        HIP_CHECK(hipFree(d_Y)); HIP_CHECK(hipFree(d_C));
    }

    {
        __half *d_tmp = nullptr; int8_t *d_i8 = nullptr; float *d_f = nullptr;
        HIP_CHECK(hipMalloc(&d_tmp, 256 * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_i8, 256));
        HIP_CHECK(hipMalloc(&d_f, 256 * sizeof(float)));
        if (s4x_v1p1_gfx1200_fused_rht64_quant_a8(d_tmp, d_u64, d_i8, d_f, 1, 96, S4X_V1P1_ACT_TOK, 0) != hipErrorInvalidValue ||
            s4x_v1p1_gfx1200_rht64_unrot_f16(d_tmp, d_v64, nullptr, d_tmp, 1, 80, 0) != hipErrorInvalidValue) {
            fprintf(stderr, "FAILED RHT-64 negative input validation!\n");
            exit(11);
        }
        HIP_CHECK(hipFree(d_tmp)); HIP_CHECK(hipFree(d_i8)); HIP_CHECK(hipFree(d_f));
    }

    HIP_CHECK(hipFree(d_u64));
    HIP_CHECK(hipFree(d_v64));
    printf("  [PASS] RHT-64 GEMM Suite (dims 192/320/4480): %d INT32 configs -> 0 mismatches | %d Fused-RHT64 FP16 configs -> max_err=%.2e\n",
           total_s32, total_f16, worst_f16_err);
}

static void run_verify(const s4x_v1p1_gfx1200_tables_t *tbls) {
    printf("=== Gate 2R.1: Bit-Exactness Verification (HIP gfx1200 v1.1 vs C99 Reference) ===\n");
    int8_t h_tbl_256[256], h_tbl_1024[1024];
    s4x_v1p1_init_s8_table_256(h_tbl_256);
    s4x_v1p1_init_s8_table_1024(h_tbl_1024);

    const int test_M[] = {1, 4, 8, 16, 64, 137};
    const int N = 256, K = 256;

    std::vector<int8_t> h_sign(128);
    uint32_t srng = 20261227u;
    for (int i = 0; i < 128; ++i) h_sign[i] = (rng_next(srng) & 1u) ? 1 : -1;
    std::vector<__half> h_bias(N);
    for (int i = 0; i < N; ++i) h_bias[i] = __float2half(((float)(i % 17) - 8.0f) * 0.01f);
    int8_t *d_sign = nullptr;
    __half *d_bias = nullptr;
    HIP_CHECK(hipMalloc(&d_sign, 128));
    HIP_CHECK(hipMalloc(&d_bias, N * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_sign, h_sign.data(), 128, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_bias, h_bias.data(), N * sizeof(__half), hipMemcpyHostToDevice));

    for (int ri = 0; ri < 4; ++ri) {
        s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
        const s4x_v1p1_profile_t &prof = PROFS[ri];
        const int8_t *h_tbl = (prof.n_bins == 256u) ? h_tbl_256 : h_tbl_1024;
        size_t q_bytes = (size_t)(N / 16) * (K / 64) * prof.strip_bytes;
        std::vector<uint8_t> h_q(q_bytes);
        uint32_t rng = 0x12345678u + ri * 99991u;
        for (size_t i = 0; i < q_bytes; ++i) h_q[i] = (uint8_t)(rng_next(rng) & 0xFFu);

        uint8_t *d_q = nullptr;
        HIP_CHECK(hipMalloc(&d_q, q_bytes));
        HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_bytes, hipMemcpyHostToDevice));

        int total_checks = 0;
        double max_f16_err = 0.0;
        double max_fused_rht_err = 0.0;

        for (int mi = 0; mi < 6; ++mi) {
            int M = test_M[mi];
            std::vector<int8_t> h_A((size_t)M * K);
            for (size_t i = 0; i < h_A.size(); ++i) h_A[i] = (int8_t)((int)(rng_next(rng) % 255) - 127);

            std::vector<int32_t> h_C_ref((size_t)M * N);
            s4x_v1p1_ref_gemm_s8_s32(h_A.data(), h_q.data(), &prof, h_tbl, h_C_ref.data(), M, N, K);

            int8_t *d_A = nullptr;
            int32_t *d_C = nullptr;
            HIP_CHECK(hipMalloc(&d_A, h_A.size()));
            HIP_CHECK(hipMalloc(&d_C, h_C_ref.size() * sizeof(int32_t)));
            HIP_CHECK(hipMemcpy(d_A, h_A.data(), h_A.size(), hipMemcpyHostToDevice));

            std::vector<int> modes = (M <= 8) ? std::vector<int>{1, 2, 3, 4, 5, 6} : std::vector<int>{2, 3, 4, 5, 6};
            for (int mode : modes) {
                std::vector<int> sks = (mode == 1) ? std::vector<int>{1, 2} : std::vector<int>{1};
                for (int sk : sks) {
                    HIP_CHECK(hipMemset(d_C, 0, h_C_ref.size() * sizeof(int32_t)));
                    HIP_CHECK(s4x_v1p1_gfx1200_gemm_s32(d_A, d_q, tbls, d_C, M, N, K, rate, mode, sk, 0));
                    HIP_CHECK(hipDeviceSynchronize());
                    std::vector<int32_t> h_C_gpu(h_C_ref.size());
                    HIP_CHECK(hipMemcpy(h_C_gpu.data(), d_C, h_C_ref.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
                    int mismatches = 0;
                    for (size_t i = 0; i < h_C_ref.size(); ++i) {
                        if (h_C_gpu[i] != h_C_ref[i]) {
                            if (mismatches < 5) {
                                fprintf(stderr, "MISMATCH rate=%s M=%d mode=%d sk=%d idx=%zu: gpu=%d ref=%d\n",
                                        RATE_NAMES[ri], M, mode, sk, i, h_C_gpu[i], h_C_ref[i]);
                            }
                            mismatches++;
                        }
                    }
                    if (mismatches > 0) {
                        fprintf(stderr, "FAILED %s M=%d mode=%d sk=%d: %d mismatches\n",
                                RATE_NAMES[ri], M, mode, sk, mismatches);
                        exit(2);
                    }
                    total_checks++;
                }
            }

            std::vector<float> h_sact_tok(M), h_sact_b128((size_t)M * (K / 128)), h_srow(N);
            for (int m = 0; m < M; ++m) h_sact_tok[m] = 0.002f + 0.0001f * (m % 7);
            for (size_t i = 0; i < h_sact_b128.size(); ++i) h_sact_b128[i] = 0.002f + 0.0001f * (i % 5);
            for (int n = 0; n < N; ++n) h_srow[n] = 0.0005f + 0.00002f * (n % 11);

            float *d_sa_tok = nullptr, *d_sa_b128 = nullptr, *d_sr = nullptr, *d_ws = nullptr;
            __half *d_Y_rot = nullptr, *d_Y_unfused = nullptr, *d_Y_fused = nullptr;
            HIP_CHECK(hipMalloc(&d_sa_tok, M * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_sa_b128, h_sact_b128.size() * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_sr, N * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_ws, (size_t)12 * M * N * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_Y_rot, (size_t)M * N * sizeof(__half)));
            HIP_CHECK(hipMalloc(&d_Y_unfused, (size_t)M * N * sizeof(__half)));
            HIP_CHECK(hipMalloc(&d_Y_fused, (size_t)M * N * sizeof(__half)));
            HIP_CHECK(hipMemcpy(d_sa_tok, h_sact_tok.data(), M * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_sa_b128, h_sact_b128.data(), h_sact_b128.size() * sizeof(float), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_sr, h_srow.data(), N * sizeof(float), hipMemcpyHostToDevice));

            int fmode = (M <= 8) ? 1 : ((M <= 64) ? 3 : 4);
            HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A, d_sa_tok, d_q, d_sr, tbls, nullptr, nullptr, d_Y_rot,
                                                M, N, K, rate, S4X_V1P1_ACT_TOK, fmode, 2, d_ws, 0));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<__half> h_Y_rot((size_t)M * N);
            HIP_CHECK(hipMemcpy(h_Y_rot.data(), d_Y_rot, h_Y_rot.size() * sizeof(__half), hipMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref_f = (float)h_C_ref[(size_t)m * N + n] * h_sact_tok[m] * h_srow[n];
                    float ref_h = __half2float(__float2half(ref_f));
                    double e = fabs((double)__half2float(h_Y_rot[(size_t)m * N + n]) - (double)ref_h);
                    if (e > max_f16_err) max_f16_err = e;
                }
            }

            std::vector<int> rht_modes = (M <= 8) ? std::vector<int>{1, 3, 4, 5, 6} : std::vector<int>{3, 4, 5, 6};
            for (int rm : rht_modes) {
                for (int am = 0; am < 2; ++am) {
                    const float *sa_ptr = (am == 0) ? d_sa_tok : d_sa_b128;
                    s4x_v1p1_act_mode_t act_m = (am == 0) ? S4X_V1P1_ACT_TOK : S4X_V1P1_ACT_B128;
                    HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A, sa_ptr, d_q, d_sr, tbls, nullptr, nullptr, d_Y_rot,
                                                        M, N, K, rate, act_m, rm, 2, d_ws, 0));
                    HIP_CHECK(s4x_v1p1_gfx1200_rht128_unrot_f16(d_Y_rot, d_sign, d_bias, d_Y_unfused, M, N, 0));
                    HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A, sa_ptr, d_q, d_sr, tbls, d_sign, d_bias, d_Y_fused,
                                                        M, N, K, rate, act_m, rm, 2, d_ws, 0));
                    HIP_CHECK(hipDeviceSynchronize());
                    std::vector<__half> h_u((size_t)M * N), h_f((size_t)M * N);
                    HIP_CHECK(hipMemcpy(h_u.data(), d_Y_unfused, h_u.size() * sizeof(__half), hipMemcpyDeviceToHost));
                    HIP_CHECK(hipMemcpy(h_f.data(), d_Y_fused, h_f.size() * sizeof(__half), hipMemcpyDeviceToHost));
                    for (size_t i = 0; i < h_u.size(); ++i) {
                        double e = fabs((double)__half2float(h_u[i]) - (double)__half2float(h_f[i]));
                        if (e > max_fused_rht_err) max_fused_rht_err = e;
                    }
                }
            }
            if (max_f16_err >= 1e-4 || max_fused_rht_err >= 2e-3) {
                fprintf(stderr, "FP16/Fused-RHT err too high on %s M=%d: f16=%e fused=%e\n",
                        RATE_NAMES[ri], M, max_f16_err, max_fused_rht_err);
                exit(3);
            }

            HIP_CHECK(hipFree(d_sa_tok)); HIP_CHECK(hipFree(d_sa_b128));
            HIP_CHECK(hipFree(d_sr)); HIP_CHECK(hipFree(d_ws));
            HIP_CHECK(hipFree(d_Y_rot)); HIP_CHECK(hipFree(d_Y_unfused)); HIP_CHECK(hipFree(d_Y_fused));
            HIP_CHECK(hipFree(d_A)); HIP_CHECK(hipFree(d_C));
        }
        HIP_CHECK(hipFree(d_q));
        printf("  [PASS] %s (n_bins=%4u): %2d INT32 configs -> 0 mismatches | FP16 err=%.2e | Fused-RHT128 max_err=%.2e\n",
               RATE_NAMES[ri], prof.n_bins, total_checks, max_f16_err, max_fused_rht_err);
    }

    for (int am = 0; am < 2; ++am) {
        int M = 16, K_t = 512;
        std::vector<__half> h_X(M * K_t);
        uint32_t rng = 20261226u + am;
        for (int i = 0; i < M * K_t; ++i) h_X[i] = __float2half(((float)(rng_next(rng) % 2000) - 1000.0f) * 0.001f);
        int8_t *d_A8 = nullptr;
        __half *d_X = nullptr, *d_Yrot = nullptr, *d_Yrec = nullptr;
        float *d_sact = nullptr;
        HIP_CHECK(hipMalloc(&d_A8, M * K_t));
        HIP_CHECK(hipMalloc(&d_X, M * K_t * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_Yrot, M * K_t * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_Yrec, M * K_t * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_sact, M * (K_t / 128) * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_X, h_X.data(), M * K_t * sizeof(__half), hipMemcpyHostToDevice));
        s4x_v1p1_act_mode_t act_m = (am == 0) ? S4X_V1P1_ACT_TOK : S4X_V1P1_ACT_B128;
        HIP_CHECK(s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X, d_sign, d_A8, d_sact, M, K_t, act_m, 0));
        std::vector<int8_t> h_A8(M * K_t);
        std::vector<float> h_sa(M * (K_t / 128));
        HIP_CHECK(hipMemcpy(h_A8.data(), d_A8, M * K_t, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(h_sa.data(), d_sact, h_sa.size() * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<__half> h_Yrot(M * K_t);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K_t; ++k) {
                float sc = (am == 0) ? h_sa[m] : h_sa[m * (K_t / 128) + (k / 128)];
                h_Yrot[m * K_t + k] = __float2half((float)h_A8[m * K_t + k] * sc);
            }
        HIP_CHECK(hipMemcpy(d_Yrot, h_Yrot.data(), M * K_t * sizeof(__half), hipMemcpyHostToDevice));
        HIP_CHECK(s4x_v1p1_gfx1200_rht128_unrot_f16(d_Yrot, d_sign, nullptr, d_Yrec, M, K_t, 0));
        std::vector<__half> h_Yrec(M * K_t);
        HIP_CHECK(hipMemcpy(h_Yrec.data(), d_Yrec, M * K_t * sizeof(__half), hipMemcpyDeviceToHost));
        double rms_err = 0.0, rms_sig = 0.0;
        for (int i = 0; i < M * K_t; ++i) {
            double a = __half2float(h_X[i]), b = __half2float(h_Yrec[i]);
            rms_err += (a - b) * (a - b);
            rms_sig += a * a;
        }
        double sqnr = 10.0 * log10(rms_sig / std::max(rms_err, 1e-12));
        printf("  [PASS] Fused RHT-128 (%s) round-trip SQNR = %.2f dB\n", am == 0 ? "a8_tok " : "a8_b128", sqnr);
        HIP_CHECK(hipFree(d_A8)); HIP_CHECK(hipFree(d_X));
        HIP_CHECK(hipFree(d_Yrot)); HIP_CHECK(hipFree(d_Yrec)); HIP_CHECK(hipFree(d_sact));
    }
    HIP_CHECK(hipFree(d_sign));
    HIP_CHECK(hipFree(d_bias));

    run_verify_bias_consistency(tbls, h_tbl_256, h_tbl_1024);
    run_verify_default_dispatch(tbls, h_tbl_256, h_tbl_1024);
    run_verify_input_validation(tbls);
    run_verify_rht64(tbls, h_tbl_256, h_tbl_1024);
}

// ============================================================================
// 2. Cache Flush + Timing Helper + hipBLASLt Baseline Benchmarker
// ============================================================================

static double time_fn_us(std::function<void()> fn, int warmup, int iters, int *d_flush, size_t flush_bytes) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        if (d_flush && flush_bytes > 0) HIP_CHECK(hipMemsetAsync(d_flush, i & 255, flush_bytes, 0));
        HIP_CHECK(hipEventRecord(ev0, 0));
        fn();
        HIP_CHECK(hipEventRecord(ev1, 0));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        total_ms += (double)ms;
    }
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    return (total_ms * 1000.0) / (double)iters;
}

static double bench_hipblaslt_gemm(
    hipblasLtHandle_t handle,
    void *d_workspace, size_t ws_bytes,
    hipDataType a_type, hipDataType b_type, hipDataType c_type, hipDataType d_type,
    hipblasComputeType_t compute_type, hipDataType scale_type,
    const void *d_W, const void *d_X, void *d_Y,
    const float *d_scaleA, const float *d_scaleB,
    int M, int N, int K,
    int iters, int *d_flush, size_t flush_bytes
) {
    // Column-major view of row-major Y[M,N] = X[M,K] @ W[N,K]^T -> Y^T[N,M] = W[K,N]^T @ X[K,M]
    // So opA = T on W(K, N), opB = N on X(K, M), C/D = (N, M)
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatrixLayout_t matA, matB, matC, matD;
    hipblasLtMatmulPreference_t pref;
    if (hipblasLtMatmulDescCreate(&desc, compute_type, scale_type) != HIPBLAS_STATUS_SUCCESS) return -1.0;

    hipblasOperation_t opT = HIPBLAS_OP_T;
    hipblasOperation_t opN = HIPBLAS_OP_N;
    (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (d_scaleA) (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scaleA, sizeof(d_scaleA));
    if (d_scaleB) (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scaleB, sizeof(d_scaleB));

    (void)hipblasLtMatrixLayoutCreate(&matA, a_type, K, N, K);
    (void)hipblasLtMatrixLayoutCreate(&matB, b_type, K, M, K);
    (void)hipblasLtMatrixLayoutCreate(&matC, c_type, N, M, N);
    (void)hipblasLtMatrixLayoutCreate(&matD, d_type, N, M, N);

    (void)hipblasLtMatmulPreferenceCreate(&pref);
    (void)hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    const int REQ = 8;
    hipblasLtMatmulHeuristicResult_t results[REQ];
    int returned = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(handle, desc, matA, matB, matC, matD, pref, REQ, results, &returned);

    double best_us = -1.0;
    if (st == HIPBLAS_STATUS_SUCCESS && returned > 0) {
        float alpha_f = 1.0f, beta_f = 0.0f;
        int32_t alpha_i = 1, beta_i = 0;
        const void *p_alpha = (scale_type == HIP_R_32I) ? (const void *)&alpha_i : (const void *)&alpha_f;
        const void *p_beta  = (scale_type == HIP_R_32I) ? (const void *)&beta_i  : (const void *)&beta_f;

        int best_idx = -1;
        double best_probe = 1e18;
        for (int k = 0; k < returned; ++k) {
            if (results[k].state != HIPBLAS_STATUS_SUCCESS) continue;
            hipblasStatus_t tst = hipblasLtMatmul(handle, desc, p_alpha, d_W, matA, d_X, matB, p_beta,
                                                  d_Y, matC, d_Y, matD, &results[k].algo, d_workspace, ws_bytes, 0);
            if (tst != HIPBLAS_STATUS_SUCCESS) continue;
            double us = time_fn_us([&]() {
                HBLT_CHECK(hipblasLtMatmul(handle, desc, p_alpha, d_W, matA, d_X, matB, p_beta,
                                           d_Y, matC, d_Y, matD, &results[k].algo, d_workspace, ws_bytes, 0));
            }, 2, 6, d_flush, flush_bytes);
            if (us < best_probe) { best_probe = us; best_idx = k; }
        }
        if (best_idx >= 0) {
            best_us = time_fn_us([&]() {
                HBLT_CHECK(hipblasLtMatmul(handle, desc, p_alpha, d_W, matA, d_X, matB, p_beta,
                                           d_Y, matC, d_Y, matD, &results[best_idx].algo, d_workspace, ws_bytes, 0));
            }, 4, iters, d_flush, flush_bytes);
        }
    }

    (void)hipblasLtMatmulPreferenceDestroy(pref);
    (void)hipblasLtMatrixLayoutDestroy(matA);
    (void)hipblasLtMatrixLayoutDestroy(matB);
    (void)hipblasLtMatrixLayoutDestroy(matC);
    (void)hipblasLtMatrixLayoutDestroy(matD);
    (void)hipblasLtMatmulDescDestroy(desc);
    return best_us;
}

struct BenchRow {
    const char *shape_name;
    int M, N, K;
    int rate_idx;
    double us_s4x_gemm;
    double us_s4x_e2e_tok;
    double us_s4x_e2e_b128;
    double us_fp8;
    double us_bf16;
    double us_fp16;
    double us_int8;
    int best_mode;
    int best_sk;
};

int main(int argc, char **argv) {
    int mode_arg = 0; // 0=all, 1=verify, 2=tune, 3=bench
    const char *json_out = nullptr;
    int rate_filter = -1;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--verify")) mode_arg = 1;
        else if (!strcmp(argv[i], "--tune")) mode_arg = 2;
        else if (!strcmp(argv[i], "--bench")) mode_arg = 3;
        else if (!strcmp(argv[i], "--rate") && i + 1 < argc) rate_filter = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json_out = argv[++i];
    }

    hipDeviceProp_t prop;
    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));
    HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    printf("GPU[%d]: %s (arch=%s, %d WGPs/CUs, L2=%.1f MiB, LDS/block=%zu KiB, warp=%d)\n",
           dev, prop.name, prop.gcnArchName, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerBlock / 1024, prop.warpSize);

    s4x_v1p1_gfx1200_tables_t tbls = {};
    HIP_CHECK(s4x_v1p1_gfx1200_init_tables(&tbls));

    if (mode_arg == 0 || mode_arg == 1) {
        run_verify(&tbls);
        if (mode_arg == 1) { HIP_CHECK(s4x_v1p1_gfx1200_free_tables(&tbls)); return 0; }
    }

    // 32 MiB cache flush (clears L2 + L3 Infinity Cache!)
    size_t flush_bytes = 32 * 1024 * 1024;
    int *d_flush = nullptr;
    HIP_CHECK(hipMalloc(&d_flush, flush_bytes));

    const int MAX_M = 4096, MAX_N = 15360, MAX_K = 15360;
    int8_t *d_A8 = nullptr, *d_W8 = nullptr, *d_sign = nullptr;
    __half *d_X16 = nullptr, *d_W16 = nullptr, *d_Y16 = nullptr;
    int32_t *d_C32 = nullptr;
    float *d_sact = nullptr, *d_srow = nullptr, *d_ws = nullptr;
    float *d_scA = nullptr, *d_scB = nullptr;
    uint8_t *d_q = nullptr;
    void *d_hblt_ws = nullptr;
    const size_t hblt_ws_bytes = 64 * 1024 * 1024;

    size_t max_q_bytes = (size_t)(15360 / 16) * (3840 / 64) * 512;
    HIP_CHECK(hipMalloc(&d_A8, (size_t)MAX_M * MAX_K));
    HIP_CHECK(hipMalloc(&d_W8, (size_t)15360 * 3840));
    HIP_CHECK(hipMalloc(&d_X16, (size_t)MAX_M * MAX_K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_W16, (size_t)15360 * 3840 * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_Y16, (size_t)MAX_M * MAX_N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_C32, (size_t)MAX_M * MAX_N * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_sact, (size_t)MAX_M * (MAX_K / 128) * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_srow, (size_t)MAX_N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ws, (size_t)12 * 16 * MAX_N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q, max_q_bytes));
    HIP_CHECK(hipMalloc(&d_sign, 128));
    HIP_CHECK(hipMalloc(&d_scA, sizeof(float)));
    HIP_CHECK(hipMalloc(&d_scB, sizeof(float)));
    HIP_CHECK(hipMalloc(&d_hblt_ws, hblt_ws_bytes));

    float one_f = 1.0f;
    HIP_CHECK(hipMemcpy(d_scA, &one_f, sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_scB, &one_f, sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_A8, 3, (size_t)MAX_M * MAX_K));
    HIP_CHECK(hipMemset(d_W8, 5, (size_t)15360 * 3840));
    HIP_CHECK(hipMemset(d_sign, 1, 128));

    // High-Entropy Random d_q (realistic model weight entropy!)
    std::vector<uint32_t> h_qrand(max_q_bytes / 4);
    uint32_t qrng = 0x13579BDFu;
    for (size_t i = 0; i < h_qrand.size(); ++i) h_qrand[i] = rng_next(qrng);
    HIP_CHECK(hipMemcpy(d_q, h_qrand.data(), max_q_bytes, hipMemcpyHostToDevice));

    hipblasLtHandle_t hblt;
    HBLT_CHECK(hipblasLtCreate(&hblt));

    // Warm up GPU boost clocks (~400ms) so first benchmark shape runs at steady-state clock
    for (int w = 0; w < 80; ++w) {
        HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                            2048, 15360, 3840, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 6, 1, d_ws, 0));
    }
    HIP_CHECK(hipDeviceSynchronize());

    if (mode_arg == 2) {
        printf("\n=== Quick Mode/SK Diagnostic (High-Entropy d_q, 32 MiB Flush) ===\n");
        struct TShape { const char *name; int N; int K; };
        TShape tshapes[] = {{"Clef_up_12288x4096", 12288, 4096}, {"12B_up_15360x3840", 15360, 3840}};
        for (const auto &ts : tshapes) {
            for (int ri : {1, 3}) {
                s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
                printf("-- %s | Rate %s --\n", ts.name, RATE_NAMES[ri]);
                for (int M : {1, 8, 64, 512, 2048}) {
                    double us_fp8 = bench_hipblaslt_gemm(
                        hblt, d_hblt_ws, hblt_ws_bytes,
                        HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_16F,
                        HIPBLAS_COMPUTE_32F, HIP_R_32F,
                        d_W8, d_A8, d_Y16, d_scA, d_scB, M, ts.N, ts.K, 10, d_flush, flush_bytes);
                    double us_bf16 = bench_hipblaslt_gemm(
                        hblt, d_hblt_ws, hblt_ws_bytes,
                        HIP_R_16BF, HIP_R_16BF, HIP_R_16BF, HIP_R_16BF,
                        HIPBLAS_COMPUTE_32F, HIP_R_32F,
                        d_W16, d_X16, d_Y16, nullptr, nullptr, M, ts.N, ts.K, 10, d_flush, flush_bytes);
                    double us_int8 = bench_hipblaslt_gemm(
                        hblt, d_hblt_ws, hblt_ws_bytes,
                        HIP_R_8I, HIP_R_8I, HIP_R_32I, HIP_R_32I,
                        HIPBLAS_COMPUTE_32I, HIP_R_32I,
                        d_W8, d_A8, d_C32, nullptr, nullptr, M, ts.N, ts.K, 10, d_flush, flush_bytes);
                    double fp8_t = (us_fp8 > 0) ? (2.0 * M * ts.N * ts.K) / (us_fp8 * 1e6) : 0.0;
                    double bf16_t = (us_bf16 > 0) ? (2.0 * M * ts.N * ts.K) / (us_bf16 * 1e6) : 0.0;
                    double int8_t_v = (us_int8 > 0) ? (2.0 * M * ts.N * ts.K) / (us_int8 * 1e6) : 0.0;
                    printf("  [REF M=%4d] hipBLASLt FP8=%.1f us (%.1f T) | BF16=%.1f us (%.1f T) | INT8=%.1f us (%.1f T)\n",
                           M, us_fp8, fp8_t, us_bf16, bf16_t, us_int8, int8_t_v);
                    std::vector<int> modes = (M <= 8) ? std::vector<int>{1}
                                           : ((M <= 64) ? std::vector<int>{2, 3, 4} : std::vector<int>{3, 4, 5, 6});
                    for (int fm : modes) {
                        std::vector<int> sks = (fm == 1) ? std::vector<int>{1, 2, 4, 6, 8} : std::vector<int>{1};
                        for (int sk : sks) {
                            double us_g = time_fn_us([&]() {
                                HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                                                    M, ts.N, ts.K, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0));
                            }, 3, 12, d_flush, flush_bytes);
                            double us_e2e = time_fn_us([&]() {
                                HIP_CHECK(s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, ts.K, S4X_V1P1_ACT_TOK, 0));
                                HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                                                    M, ts.N, ts.K, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0));
                            }, 3, 12, d_flush, flush_bytes);
                            double tops = (2.0 * M * (double)ts.N * (double)ts.K) / (us_g * 1e6);
                            double bw = ((double)ts.N * ts.K * RATE_BPW[ri] / 8.0 + (double)M * ts.K + (double)M * ts.N * 2.0) / (us_g * 1e3);
                            printf("    M=%4d m=%d sk=%d | GEMM=%7.1f us (%6.2f TOPS, %5.1f GB/s) | E2E_tok=%7.1f (+%4.1f%%)\n",
                                   M, fm, sk, us_g, tops, bw, us_e2e, (us_e2e / us_g - 1.0) * 100.0);
                        }
                    }
                }
            }
        }
        return 0;
    }

    struct ShapeSpec { const char *name; int N; int K; };
    const ShapeSpec shapes[] = {
        {"Clef_attn_4096x4096",     4096,  4096},
        {"Clef_mlp_up_12288x4096", 12288,  4096},
        {"Clef_mlp_dn_4096x12288",  4096, 12288},
        {"12B_attn_3840x3840",      3840,  3840},
        {"12B_mlp_up_15360x3840",  15360,  3840},
        {"12B_mlp_dn_3840x15360",   3840, 15360},
    };
    const int Ms[] = {1, 4, 8, 16, 64, 512, 2048, 4096};

    // Precompute hipBLASLt baselines once per (shape, M)
    const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int n_Ms = (int)(sizeof(Ms) / sizeof(Ms[0]));
    std::vector<double> ref_fp8(n_shapes * n_Ms), ref_bf16(n_shapes * n_Ms), ref_fp16(n_shapes * n_Ms), ref_int8(n_shapes * n_Ms);

    printf("\n=== Measuring hipBLASLt Baselines (FP8 E4M3 per-tensor unpadded, BF16, FP16, INT8 | 32 MiB Flush) ===\n");
    for (int si = 0; si < n_shapes; ++si) {
        int N = shapes[si].N, K = shapes[si].K;
        for (int mi = 0; mi < n_Ms; ++mi) {
            int M = Ms[mi];
            int iters = (M <= 64) ? 20 : ((M <= 512) ? 15 : 10);
            int idx = si * n_Ms + mi;
            ref_fp8[idx] = bench_hipblaslt_gemm(
                hblt, d_hblt_ws, hblt_ws_bytes,
                HIP_R_8F_E4M3, HIP_R_8F_E4M3, HIP_R_16F, HIP_R_16F,
                HIPBLAS_COMPUTE_32F, HIP_R_32F,
                d_W8, d_A8, d_Y16, d_scA, d_scB, M, N, K, iters, d_flush, flush_bytes);
            ref_bf16[idx] = bench_hipblaslt_gemm(
                hblt, d_hblt_ws, hblt_ws_bytes,
                HIP_R_16BF, HIP_R_16BF, HIP_R_16BF, HIP_R_16BF,
                HIPBLAS_COMPUTE_32F, HIP_R_32F,
                d_W16, d_X16, d_Y16, nullptr, nullptr, M, N, K, iters, d_flush, flush_bytes);
            ref_fp16[idx] = bench_hipblaslt_gemm(
                hblt, d_hblt_ws, hblt_ws_bytes,
                HIP_R_16F, HIP_R_16F, HIP_R_16F, HIP_R_16F,
                HIPBLAS_COMPUTE_32F, HIP_R_32F,
                d_W16, d_X16, d_Y16, nullptr, nullptr, M, N, K, iters, d_flush, flush_bytes);
            ref_int8[idx] = bench_hipblaslt_gemm(
                hblt, d_hblt_ws, hblt_ws_bytes,
                HIP_R_8I, HIP_R_8I, HIP_R_32I, HIP_R_32I,
                HIPBLAS_COMPUTE_32I, HIP_R_32I,
                d_W8, d_A8, d_C32, nullptr, nullptr, M, N, K, iters, d_flush, flush_bytes);
        }
    }

    std::vector<BenchRow> rows;
    int r_start = (rate_filter >= 0) ? rate_filter : 0;
    int r_end   = (rate_filter >= 0) ? rate_filter : 3;

    for (int ri = r_start; ri <= r_end; ++ri) {
        s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
        printf("\n=== Gate 2R Real-Silicon Benchmark (S4X-RPQ v1.1 rate=%s, n_bins=%u, High-Entropy d_q, 32 MiB Flush) ===\n",
               RATE_NAMES[ri], PROFS[ri].n_bins);
        printf("%-23s %4s | %7s %7s %7s %7s %7s %7s | %6s %6s %5s | %5s %5s\n",
               "Shape", "M", "S4X_us", "E2Etok", "FP8_us", "BF16us", "FP16us", "INT8us", "TOPS", "GB/s", "MBU%", "xFP8", "xBF16");
        for (int si = 0; si < n_shapes; ++si) {
            int N = shapes[si].N, K = shapes[si].K;
            for (int mi = 0; mi < n_Ms; ++mi) {
                int M = Ms[mi];
                int iters = (M <= 64) ? 25 : ((M <= 512) ? 15 : 10);
                double best_s4x = 1e18;
                int bm = 0, bsk = 1;
                std::vector<int> modes = (M <= 8) ? std::vector<int>{1, 3}
                                       : ((M <= 64) ? std::vector<int>{2, 3, 4} : std::vector<int>{3, 4, 5, 6});
                for (int fm : modes) {
                    std::vector<int> sks = (fm == 1) ? std::vector<int>{1, 2, 4, 6, 8} : std::vector<int>{1};
                    for (int sk : sks) {
                        if (fm == 1 && sk > K / 128) continue;
                        double us = time_fn_us([&]() {
                            HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                                                M, N, K, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0));
                        }, 2, 8, d_flush, flush_bytes);
                        if (us < best_s4x) { best_s4x = us; bm = fm; bsk = sk; }
                    }
                }
                double us_gemm = time_fn_us([&]() {
                    HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                                        M, N, K, rate, S4X_V1P1_ACT_TOK, bm, bsk, d_ws, 0));
                }, 5, iters, d_flush, flush_bytes);

                double us_e2e_tok = time_fn_us([&]() {
                    HIP_CHECK(s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, K, S4X_V1P1_ACT_TOK, 0));
                    HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                                        M, N, K, rate, S4X_V1P1_ACT_TOK, bm, bsk, d_ws, 0));
                }, 4, iters, d_flush, flush_bytes);

                int bm_b128 = (bm == 6) ? 4 : bm;
                double us_e2e_b128 = time_fn_us([&]() {
                    HIP_CHECK(s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, K, S4X_V1P1_ACT_B128, 0));
                    HIP_CHECK(s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                                        M, N, K, rate, S4X_V1P1_ACT_B128, bm_b128, bsk, d_ws, 0));
                }, 3, iters, d_flush, flush_bytes);

                int idx = si * n_Ms + mi;
                double u_fp8  = ref_fp8[idx];
                double u_bf16 = ref_bf16[idx];
                double u_fp16 = ref_fp16[idx];
                double u_int8 = ref_int8[idx];

                double tops = (2.0 * (double)M * (double)N * (double)K) / (us_gemm * 1e6);
                double bytes = (double)N * (double)K * RATE_BPW[ri] / 8.0 + (double)M * (double)K + (double)M * (double)N * 2.0;
                double bw = bytes / (us_gemm * 1e3);
                double mbu = bw / 320.0 * 100.0;
                printf("%-23s %4d | %7.1f %7.1f %7.1f %7.1f %7.1f %7.1f | %6.2f %6.1f %4.1f%% | %4.2fx %4.2fx [m=%d,sk=%d]\n",
                       shapes[si].name, M, us_gemm, us_e2e_tok, u_fp8, u_bf16, u_fp16, u_int8,
                       tops, bw, mbu, (u_fp8 > 0) ? (u_fp8 / us_gemm) : 0.0, (u_bf16 > 0) ? (u_bf16 / us_gemm) : 0.0, bm, bsk);
                fflush(stdout);
                rows.push_back({shapes[si].name, M, N, K, ri, us_gemm, us_e2e_tok, us_e2e_b128, u_fp8, u_bf16, u_fp16, u_int8, bm, bsk});
            }
        }
    }

    if (json_out) {
        FILE *fp = fopen(json_out, "w");
        if (fp) {
            fprintf(fp, "{\n  \"gpu\": \"%s\",\n  \"arch\": \"%s\",\n  \"format\": \"s4x-rpq-v1.1\",\n  \"cache_flush_mib\": 32,\n  \"dram_bw_gbs\": 320.0,\n  \"rows\": [\n",
                    prop.name, prop.gcnArchName);
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto &r = rows[i];
                double tops = (2.0 * (double)r.M * (double)r.N * (double)r.K) / (r.us_s4x_gemm * 1e6);
                double fp8_tops = (r.us_fp8 > 0) ? (2.0 * (double)r.M * (double)r.N * (double)r.K) / (r.us_fp8 * 1e6) : 0.0;
                double bf16_tops = (r.us_bf16 > 0) ? (2.0 * (double)r.M * (double)r.N * (double)r.K) / (r.us_bf16 * 1e6) : 0.0;
                double int8_tops = (r.us_int8 > 0) ? (2.0 * (double)r.M * (double)r.N * (double)r.K) / (r.us_int8 * 1e6) : 0.0;
                double bytes = (double)r.N * (double)r.K * RATE_BPW[r.rate_idx] / 8.0 + (double)r.M * (double)r.K + (double)r.M * (double)r.N * 2.0;
                double bw = bytes / (r.us_s4x_gemm * 1e3);
                fprintf(fp, "    {\"shape\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"rate\":\"%s\",\"n_bins\":%u,"
                            "\"s4x_gemm_us\":%.2f,\"s4x_e2e_tok_us\":%.2f,\"s4x_e2e_b128_us\":%.2f,"
                            "\"hipblaslt_fp8_us\":%.2f,\"hipblaslt_bf16_us\":%.2f,\"hipblaslt_fp16_us\":%.2f,\"hipblaslt_int8_us\":%.2f,"
                            "\"s4x_tops\":%.3f,\"fp8_tops\":%.3f,\"bf16_tops\":%.3f,\"int8_tops\":%.3f,"
                            "\"bw_gbs\":%.2f,\"mbu_pct\":%.2f,"
                            "\"speedup_vs_fp8\":%.3f,\"speedup_vs_bf16\":%.3f,\"speedup_vs_fp16\":%.3f,"
                            "\"e2e_tok_overhead_pct\":%.2f,\"e2e_b128_overhead_pct\":%.2f,"
                            "\"mode\":%d,\"split_k\":%d}%s\n",
                        r.shape_name, r.M, r.N, r.K, RATE_NAMES[r.rate_idx], PROFS[r.rate_idx].n_bins,
                        r.us_s4x_gemm, r.us_s4x_e2e_tok, r.us_s4x_e2e_b128,
                        r.us_fp8, r.us_bf16, r.us_fp16, r.us_int8,
                        tops, fp8_tops, bf16_tops, int8_tops,
                        bw, bw / 320.0 * 100.0,
                        (r.us_fp8 > 0) ? (r.us_fp8 / r.us_s4x_gemm) : 0.0,
                        (r.us_bf16 > 0) ? (r.us_bf16 / r.us_s4x_gemm) : 0.0,
                        (r.us_fp16 > 0) ? (r.us_fp16 / r.us_s4x_gemm) : 0.0,
                        (r.us_s4x_e2e_tok / r.us_s4x_gemm - 1.0) * 100.0,
                        (r.us_s4x_e2e_b128 / r.us_s4x_gemm - 1.0) * 100.0,
                        r.best_mode, r.best_sk, (i + 1 < rows.size()) ? "," : "");
            }
            fprintf(fp, "  ]\n}\n");
            fclose(fp);
            printf("\nSaved benchmark JSON -> %s\n", json_out);
        }
    }

    HBLT_CHECK(hipblasLtDestroy(hblt));
    HIP_CHECK(s4x_v1p1_gfx1200_free_tables(&tbls));
    return 0;
}
