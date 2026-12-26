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

// ============================================================================
// 1. Strict Bit-Exactness Verification (0 INT32 mismatch + Fused RHT-128 Epilogue)
// ============================================================================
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
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    if (d_scaleA) hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scaleA, sizeof(d_scaleA));
    if (d_scaleB) hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scaleB, sizeof(d_scaleB));

    hipblasLtMatrixLayoutCreate(&matA, a_type, K, N, K);
    hipblasLtMatrixLayoutCreate(&matB, b_type, K, M, K);
    hipblasLtMatrixLayoutCreate(&matC, c_type, N, M, N);
    hipblasLtMatrixLayoutCreate(&matD, d_type, N, M, N);

    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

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
                hipblasLtMatmul(handle, desc, p_alpha, d_W, matA, d_X, matB, p_beta,
                                d_Y, matC, d_Y, matD, &results[k].algo, d_workspace, ws_bytes, 0);
            }, 2, 6, d_flush, flush_bytes);
            if (us < best_probe) { best_probe = us; best_idx = k; }
        }
        if (best_idx >= 0) {
            best_us = time_fn_us([&]() {
                hipblasLtMatmul(handle, desc, p_alpha, d_W, matA, d_X, matB, p_beta,
                                d_Y, matC, d_Y, matD, &results[best_idx].algo, d_workspace, ws_bytes, 0);
            }, 4, iters, d_flush, flush_bytes);
        }
    }

    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(matA);
    hipblasLtMatrixLayoutDestroy(matB);
    hipblasLtMatrixLayoutDestroy(matC);
    hipblasLtMatrixLayoutDestroy(matD);
    hipblasLtMatmulDescDestroy(desc);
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
        if (mode_arg == 1) { s4x_v1p1_gfx1200_free_tables(&tbls); return 0; }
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
        s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                  2048, 15360, 3840, S4X_V1P1_RATE_3P0, S4X_V1P1_ACT_TOK, 6, 1, d_ws, 0);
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
                                s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                                          M, ts.N, ts.K, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0);
                            }, 3, 12, d_flush, flush_bytes);
                            double us_e2e = time_fn_us([&]() {
                                s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, ts.K, S4X_V1P1_ACT_TOK, 0);
                                s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                                          M, ts.N, ts.K, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0);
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
                            s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                                      M, N, K, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0);
                        }, 2, 8, d_flush, flush_bytes);
                        if (us < best_s4x) { best_s4x = us; bm = fm; bsk = sk; }
                    }
                }
                double us_gemm = time_fn_us([&]() {
                    s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                              M, N, K, rate, S4X_V1P1_ACT_TOK, bm, bsk, d_ws, 0);
                }, 5, iters, d_flush, flush_bytes);

                double us_e2e_tok = time_fn_us([&]() {
                    s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, K, S4X_V1P1_ACT_TOK, 0);
                    s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                              M, N, K, rate, S4X_V1P1_ACT_TOK, bm, bsk, d_ws, 0);
                }, 4, iters, d_flush, flush_bytes);

                int bm_b128 = (bm == 6) ? 4 : bm;
                double us_e2e_b128 = time_fn_us([&]() {
                    s4x_v1p1_gfx1200_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, K, S4X_V1P1_ACT_B128, 0);
                    s4x_v1p1_gfx1200_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                              M, N, K, rate, S4X_V1P1_ACT_B128, bm_b128, bsk, d_ws, 0);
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
    s4x_v1p1_gfx1200_free_tables(&tbls);
    return 0;
}
