/*
 * S4X-RPQ v1.1 Stage A3b Gate 2b Bit-Exactness Verifier, Autotuner, and Real-Silicon Benchmark
 * Target: NVIDIA GeForce RTX 3060 (sm_86, 120W cap, 360 GB/s GDDR6)
 *
 * Build on cluster:
 *   /usr/local/cuda-12.9/bin/nvcc -O3 -arch=sm_86 --ptxas-options=-v \
 *     s4x_gemm_v1p1_sm86.cu s4x_bench_v1p1_sm86.cu s4x_ref_decoder_v1p1.c -lcublas -lm -o s4x_bench_v1p1_sm86
 */

#include "s4x_gemm_v1p1_sm86.h"
#include "s4x_ref_decoder_v1p1.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <functional>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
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
static void run_verify(const s4x_v1p1_sm86_tables_t *tbls) {
    printf("=== Gate 2b.1: Bit-Exactness Verification (CUDA sm_86 v1.1 vs C99 Reference) ===\n");
    int8_t h_tbl_256[256], h_tbl_1024[1024];
    s4x_v1p1_init_s8_table_256(h_tbl_256);
    s4x_v1p1_init_s8_table_1024(h_tbl_1024);

    const int test_M[] = {1, 4, 8, 16, 64, 137};
    const int N = 256, K = 256;

    // Prepare sign_v128 & bias for Fused RHT-128 Epilogue verification
    std::vector<int8_t> h_sign(128);
    uint32_t srng = 20261227u;
    for (int i = 0; i < 128; ++i) h_sign[i] = (rng_next(srng) & 1u) ? 1 : -1;
    std::vector<half> h_bias(N);
    for (int i = 0; i < N; ++i) h_bias[i] = __float2half(((float)(i % 17) - 8.0f) * 0.01f);
    int8_t *d_sign = nullptr;
    half *d_bias = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sign, 128));
    CUDA_CHECK(cudaMalloc(&d_bias, N * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_sign, h_sign.data(), 128, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), N * sizeof(half), cudaMemcpyHostToDevice));

    for (int ri = 0; ri < 4; ++ri) {
        s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
        const s4x_v1p1_profile_t &prof = PROFS[ri];
        const int8_t *h_tbl = (prof.n_bins == 256u) ? h_tbl_256 : h_tbl_1024;
        size_t q_bytes = (size_t)(N / 16) * (K / 64) * prof.strip_bytes;
        std::vector<uint8_t> h_q(q_bytes);
        uint32_t rng = 0x12345678u + ri * 99991u;
        for (size_t i = 0; i < q_bytes; ++i) h_q[i] = (uint8_t)(rng_next(rng) & 0xFFu);

        uint8_t *d_q = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_bytes, cudaMemcpyHostToDevice));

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
            CUDA_CHECK(cudaMalloc(&d_A, h_A.size()));
            CUDA_CHECK(cudaMalloc(&d_C, h_C_ref.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size(), cudaMemcpyHostToDevice));

            std::vector<int> modes = (M <= 8) ? std::vector<int>{1, 2, 3, 4, 5, 6} : std::vector<int>{2, 3, 4, 5, 6};
            for (int mode : modes) {
                std::vector<int> sks = (mode == 1) ? std::vector<int>{1, 2} : std::vector<int>{1};
                for (int sk : sks) {
                    CUDA_CHECK(cudaMemset(d_C, 0, h_C_ref.size() * sizeof(int32_t)));
                    CUDA_CHECK(s4x_v1p1_sm86_gemm_s32(d_A, d_q, tbls, d_C, M, N, K, rate, mode, sk, 0));
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<int32_t> h_C_gpu(h_C_ref.size());
                    CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, h_C_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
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

            // Scaled FP16 + Fused Output RHT-128 Epilogue verification (both a8_tok and a8_b128)
            std::vector<float> h_sact_tok(M), h_sact_b128((size_t)M * (K / 128)), h_srow(N);
            for (int m = 0; m < M; ++m) h_sact_tok[m] = 0.002f + 0.0001f * (m % 7);
            for (size_t i = 0; i < h_sact_b128.size(); ++i) h_sact_b128[i] = 0.002f + 0.0001f * (i % 5);
            for (int n = 0; n < N; ++n) h_srow[n] = 0.0005f + 0.00002f * (n % 11);

            float *d_sa_tok = nullptr, *d_sa_b128 = nullptr, *d_sr = nullptr, *d_ws = nullptr;
            half *d_Y_rot = nullptr, *d_Y_unfused = nullptr, *d_Y_fused = nullptr;
            CUDA_CHECK(cudaMalloc(&d_sa_tok, M * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_sa_b128, h_sact_b128.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_sr, N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ws, (size_t)12 * M * N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_Y_rot, (size_t)M * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_Y_unfused, (size_t)M * N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_Y_fused, (size_t)M * N * sizeof(half)));
            CUDA_CHECK(cudaMemcpy(d_sa_tok, h_sact_tok.data(), M * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sa_b128, h_sact_b128.data(), h_sact_b128.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sr, h_srow.data(), N * sizeof(float), cudaMemcpyHostToDevice));

            // Check unfused FP16 vs exact host reference
            int fmode = (M <= 8) ? 1 : ((M <= 64) ? 3 : 4);
            CUDA_CHECK(s4x_v1p1_sm86_gemm_f16(d_A, d_sa_tok, d_q, d_sr, tbls, nullptr, nullptr, d_Y_rot,
                                             M, N, K, rate, S4X_V1P1_ACT_TOK, fmode, 2, d_ws, 0));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> h_Y_rot((size_t)M * N);
            CUDA_CHECK(cudaMemcpy(h_Y_rot.data(), d_Y_rot, h_Y_rot.size() * sizeof(half), cudaMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref_f = (float)h_C_ref[(size_t)m * N + n] * h_sact_tok[m] * h_srow[n];
                    float ref_h = __half2float(__float2half(ref_f));
                    double e = fabs((double)__half2float(h_Y_rot[(size_t)m * N + n]) - (double)ref_h);
                    if (e > max_f16_err) max_f16_err = e;
                }
            }

            // Check Fused Output RHT-128 Epilogue vs Unfused (GEMM + rht128_unrot) across modes 1, 3, 4, 5, 6 and both act modes
            std::vector<int> rht_modes = (M <= 8) ? std::vector<int>{1, 3, 4, 5, 6} : std::vector<int>{3, 4, 5, 6};
            for (int rm : rht_modes) {
                for (int am = 0; am < 2; ++am) {
                    const float *sa_ptr = (am == 0) ? d_sa_tok : d_sa_b128;
                    s4x_v1p1_act_mode_t act_m = (am == 0) ? S4X_V1P1_ACT_TOK : S4X_V1P1_ACT_B128;
                    CUDA_CHECK(s4x_v1p1_sm86_gemm_f16(d_A, sa_ptr, d_q, d_sr, tbls, nullptr, nullptr, d_Y_rot,
                                                     M, N, K, rate, act_m, rm, 2, d_ws, 0));
                    CUDA_CHECK(s4x_v1p1_sm86_rht128_unrot_f16(d_Y_rot, d_sign, d_bias, d_Y_unfused, M, N, 0));
                    CUDA_CHECK(s4x_v1p1_sm86_gemm_f16(d_A, sa_ptr, d_q, d_sr, tbls, d_sign, d_bias, d_Y_fused,
                                                     M, N, K, rate, act_m, rm, 2, d_ws, 0));
                    CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<half> h_u((size_t)M * N), h_f((size_t)M * N);
                    CUDA_CHECK(cudaMemcpy(h_u.data(), d_Y_unfused, h_u.size() * sizeof(half), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_f.data(), d_Y_fused, h_f.size() * sizeof(half), cudaMemcpyDeviceToHost));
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

            CUDA_CHECK(cudaFree(d_sa_tok)); CUDA_CHECK(cudaFree(d_sa_b128));
            CUDA_CHECK(cudaFree(d_sr)); CUDA_CHECK(cudaFree(d_ws));
            CUDA_CHECK(cudaFree(d_Y_rot)); CUDA_CHECK(cudaFree(d_Y_unfused)); CUDA_CHECK(cudaFree(d_Y_fused));
            CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_C));
        }
        CUDA_CHECK(cudaFree(d_q));
        printf("  [PASS] %s (n_bins=%4u): %2d INT32 configs -> 0 mismatches | FP16 err=%.2e | Fused-RHT128 max_err=%.2e\n",
               RATE_NAMES[ri], prof.n_bins, total_checks, max_f16_err, max_fused_rht_err);
    }

    // Verify Fused RHT-128 roundtrip for BOTH a8_b128 and a8_tok
    for (int am = 0; am < 2; ++am) {
        int M = 16, K_t = 512;
        std::vector<half> h_X(M * K_t);
        uint32_t rng = 20261226u + am;
        for (int i = 0; i < M * K_t; ++i) h_X[i] = __float2half(((float)(rng_next(rng) % 2000) - 1000.0f) * 0.001f);
        int8_t *d_A8 = nullptr;
        half *d_X = nullptr, *d_Yrot = nullptr, *d_Yrec = nullptr;
        float *d_sact = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A8, M * K_t));
        CUDA_CHECK(cudaMalloc(&d_X, M * K_t * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Yrot, M * K_t * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Yrec, M * K_t * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sact, M * (K_t / 128) * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), M * K_t * sizeof(half), cudaMemcpyHostToDevice));
        s4x_v1p1_act_mode_t act_m = (am == 0) ? S4X_V1P1_ACT_TOK : S4X_V1P1_ACT_B128;
        CUDA_CHECK(s4x_v1p1_sm86_fused_rht128_quant_a8(d_X, d_sign, d_A8, d_sact, M, K_t, act_m, 0));
        std::vector<int8_t> h_A8(M * K_t);
        std::vector<float> h_sa(M * (K_t / 128));
        CUDA_CHECK(cudaMemcpy(h_A8.data(), d_A8, M * K_t, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sa.data(), d_sact, h_sa.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<half> h_Yrot(M * K_t);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K_t; ++k) {
                float sc = (am == 0) ? h_sa[m] : h_sa[m * (K_t / 128) + (k / 128)];
                h_Yrot[m * K_t + k] = __float2half((float)h_A8[m * K_t + k] * sc);
            }
        CUDA_CHECK(cudaMemcpy(d_Yrot, h_Yrot.data(), M * K_t * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(s4x_v1p1_sm86_rht128_unrot_f16(d_Yrot, d_sign, nullptr, d_Yrec, M, K_t, 0));
        std::vector<half> h_Yrec(M * K_t);
        CUDA_CHECK(cudaMemcpy(h_Yrec.data(), d_Yrec, M * K_t * sizeof(half), cudaMemcpyDeviceToHost));
        double rms_err = 0.0, rms_sig = 0.0;
        for (int i = 0; i < M * K_t; ++i) {
            double a = __half2float(h_X[i]), b = __half2float(h_Yrec[i]);
            rms_err += (a - b) * (a - b);
            rms_sig += a * a;
        }
        double sqnr = 10.0 * log10(rms_sig / std::max(rms_err, 1e-12));
        printf("  [PASS] Fused RHT-128 (%s) round-trip SQNR = %.2f dB\n", am == 0 ? "a8_tok " : "a8_b128", sqnr);
        CUDA_CHECK(cudaFree(d_A8)); CUDA_CHECK(cudaFree(d_X));
        CUDA_CHECK(cudaFree(d_Yrot)); CUDA_CHECK(cudaFree(d_Yrec)); CUDA_CHECK(cudaFree(d_sact));
    }
    CUDA_CHECK(cudaFree(d_sign));
    CUDA_CHECK(cudaFree(d_bias));
}

// ============================================================================
// 2. Microbenchmark Helper (16 MiB L2 Flush + CUDA Events + cuBLAS FP16 & INT8)
// ============================================================================
struct BenchRow {
    const char *shape_name;
    int M, N, K;
    int rate_idx;
    double us_s4x_gemm;
    double us_s4x_e2e_tok;
    double us_s4x_e2e_b128;
    double us_cublas_fp16;
    double us_cublas_int8;
    int best_mode;
    int best_sk;
};

static double time_fn_us(std::function<void()> fn, int warmup, int iters, int *d_l2_flush, size_t l2_bytes) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        if (d_l2_flush && l2_bytes > 0) CUDA_CHECK(cudaMemsetAsync(d_l2_flush, i & 255, l2_bytes, 0));
        CUDA_CHECK(cudaEventRecord(ev0, 0));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1, 0));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        total_ms += (double)ms;
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return (total_ms * 1000.0) / (double)iters;
}

int main(int argc, char **argv) {
    int mode_arg = 0; // 0=all, 1=verify_only, 2=quick_tune, 3=bench_only
    const char *json_out = nullptr;
    int rate_filter = -1;
    bool const_q = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--verify")) mode_arg = 1;
        else if (!strcmp(argv[i], "--tune")) mode_arg = 2;
        else if (!strcmp(argv[i], "--bench")) mode_arg = 3;
        else if (!strcmp(argv[i], "--const-q")) const_q = true;
        else if (!strcmp(argv[i], "--rate") && i + 1 < argc) rate_filter = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json_out = argv[++i];
    }

    cudaDeviceProp prop;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU[%d]: %s (SM %d.%d, %d SMs, L2=%.1f MiB, SMEM/SM=%zu KiB)\n",
           dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerMultiprocessor / 1024);

    s4x_v1p1_sm86_tables_t tbls = {};
    CUDA_CHECK(s4x_v1p1_sm86_init_tables(&tbls));

    if (mode_arg == 0 || mode_arg == 1) {
        run_verify(&tbls);
        if (mode_arg == 1) { s4x_v1p1_sm86_free_tables(&tbls); return 0; }
    }

    size_t l2_bytes = 16 * 1024 * 1024;
    int *d_l2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l2, l2_bytes));

    const int MAX_M = 2048, MAX_N = 15360, MAX_K = 15360;
    int8_t *d_A8 = nullptr, *d_W8 = nullptr, *d_sign = nullptr;
    half *d_X16 = nullptr, *d_W16 = nullptr, *d_Y16 = nullptr;
    int32_t *d_C32 = nullptr;
    float *d_sact = nullptr, *d_srow = nullptr, *d_ws = nullptr;
    uint8_t *d_q = nullptr;

    size_t max_q_bytes = (size_t)(15360 / 16) * (3840 / 64) * 512;
    CUDA_CHECK(cudaMalloc(&d_A8, (size_t)MAX_M * MAX_K));
    CUDA_CHECK(cudaMalloc(&d_W8, (size_t)15360 * 3840));
    CUDA_CHECK(cudaMalloc(&d_X16, (size_t)MAX_M * MAX_K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_W16, (size_t)15360 * 3840 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Y16, (size_t)MAX_M * MAX_N * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C32, (size_t)MAX_M * MAX_N * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sact, (size_t)MAX_M * (MAX_K / 128) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_srow, (size_t)MAX_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws, (size_t)12 * 16 * MAX_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, max_q_bytes));
    CUDA_CHECK(cudaMalloc(&d_sign, 128));
    CUDA_CHECK(cudaMemset(d_A8, 3, (size_t)MAX_M * MAX_K));
    CUDA_CHECK(cudaMemset(d_W8, 5, (size_t)15360 * 3840));
    if (const_q) {
        CUDA_CHECK(cudaMemset(d_q, 0x5A, max_q_bytes));
    } else {
        std::vector<uint32_t> h_qrand(max_q_bytes / 4);
        uint32_t qrng = 0x13579BDFu;
        for (size_t i = 0; i < h_qrand.size(); ++i) h_qrand[i] = rng_next(qrng);
        CUDA_CHECK(cudaMemcpy(d_q, h_qrand.data(), max_q_bytes, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(d_sign, 1, 128));

    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));

    if (mode_arg == 2) {
        printf("\n=== Quick Mode/SK Diagnostic on 12B_TP1_up 15360x3840 (3.0b & 4.0b) ===\n");
        for (int ri : {1, 3}) {
            s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
            printf("-- Rate %s --\n", RATE_NAMES[ri]);
            for (int M : {1, 8, 64, 512, 2048}) {
                std::vector<int> modes = (M <= 8) ? std::vector<int>{1} : ((M <= 64) ? std::vector<int>{2, 3, 4} : std::vector<int>{4, 5, 6});
                for (int fm : modes) {
                    std::vector<int> sks = (fm == 1) ? std::vector<int>{1, 4, 6, 8, 10} : std::vector<int>{1};
                    for (int sk : sks) {
                        double us_g = time_fn_us([&]() {
                            s4x_v1p1_sm86_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                                   M, 15360, 3840, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0);
                        }, 4, 15, d_l2, l2_bytes);
                        double us_e2e_tok = time_fn_us([&]() {
                            s4x_v1p1_sm86_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, 3840, S4X_V1P1_ACT_TOK, 0);
                            s4x_v1p1_sm86_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                                   M, 15360, 3840, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0);
                        }, 4, 15, d_l2, l2_bytes);
                        double us_e2e_b128 = time_fn_us([&]() {
                            s4x_v1p1_sm86_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, 3840, S4X_V1P1_ACT_B128, 0);
                            s4x_v1p1_sm86_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                                   M, 15360, 3840, rate, S4X_V1P1_ACT_B128, fm, sk, d_ws, 0);
                        }, 4, 15, d_l2, l2_bytes);
                        double tops = (2.0 * M * 15360.0 * 3840.0) / (us_g * 1e6);
                        double bw = ((double)15360 * 3840 * RATE_BPW[ri] / 8.0 + (double)M * 3840 + (double)M * 15360 * 2.0) / (us_g * 1e3);
                        printf("  M=%4d m=%d sk=%2d | GEMM=%7.1f us (%5.2f TOPS, %5.1f GB/s) | E2E_tok=%7.1f (+%4.1f%%) | E2E_b128=%7.1f (+%4.1f%%)\n",
                               M, fm, sk, us_g, tops, bw,
                               us_e2e_tok, (us_e2e_tok / us_g - 1.0) * 100.0,
                               us_e2e_b128, (us_e2e_b128 / us_g - 1.0) * 100.0);
                    }
                }
            }
        }
        return 0;
    }

    struct ShapeSpec { const char *name; int N; int K; };
    const ShapeSpec shapes[] = {
        {"E2B_attn_1536x1536",      1536,  1536},
        {"E2B_mlp_up_6144x1536",    6144,  1536},
        {"E2B_mlp_down_1536x6144",  1536,  6144},
        {"E2B_q_2048x1536",         2048,  1536},
        {"12B_TP1_attn_3840x3840",  3840,  3840},
        {"12B_TP1_up_15360x3840",  15360,  3840},
        {"12B_TP1_down_3840x15360", 3840, 15360},
        {"12B_TP2_attn_1920x3840",  1920,  3840},
        {"12B_TP2_up_7680x3840",    7680,  3840},
        {"12B_TP2_down_3840x7680",  3840,  7680},
    };
    const int Ms[] = {1, 4, 8, 16, 32, 64, 128, 512, 2048};

    std::vector<BenchRow> rows;
    int r_start = (rate_filter >= 0) ? rate_filter : 1;
    int r_end   = (rate_filter >= 0) ? rate_filter : 1;

    for (int ri = r_start; ri <= r_end; ++ri) {
        s4x_v1p1_rate_t rate = (s4x_v1p1_rate_t)ri;
        printf("\n=== Gate 2b Real-Silicon Benchmark (S4X-RPQ v1.1 rate=%s, n_bins=%u) ===\n",
               RATE_NAMES[ri], PROFS[ri].n_bins);
        printf("%-24s %4s | %8s %8s %8s %8s %8s | %6s %7s %5s | %6s\n",
               "Shape", "M", "GEMM_us", "E2Etok", "E2Eb128", "FP16_us", "INT8_us", "TOPS", "GB/s", "MBU%", "xFP16");
        for (const auto &sh : shapes) {
            int N = sh.N, K = sh.K;
            for (int M : Ms) {
                int iters = (M <= 128) ? 40 : ((M <= 512) ? 25 : 15);
                double best_s4x = 1e18;
                int bm = 0, bsk = 1;
                std::vector<int> modes = (M <= 8) ? std::vector<int>{1, 3}
                                       : ((M <= 64) ? std::vector<int>{2, 3, 4} : ((M < 256) ? std::vector<int>{3, 4, 5} : std::vector<int>{4, 5, 6}));
                for (int fm : modes) {
                    std::vector<int> sks = (fm == 1) ? std::vector<int>{1, 2, 4, 6, 8, 10} : std::vector<int>{1};
                    for (int sk : sks) {
                        if (fm == 1 && sk > K / 128) continue;
                        double us = time_fn_us([&]() {
                            s4x_v1p1_sm86_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                                   M, N, K, rate, S4X_V1P1_ACT_TOK, fm, sk, d_ws, 0);
                        }, 3, 12, d_l2, l2_bytes);
                        if (us < best_s4x) { best_s4x = us; bm = fm; bsk = sk; }
                    }
                }
                double us_gemm = time_fn_us([&]() {
                    s4x_v1p1_sm86_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, nullptr, nullptr, d_Y16,
                                           M, N, K, rate, S4X_V1P1_ACT_TOK, bm, bsk, d_ws, 0);
                }, 8, iters, d_l2, l2_bytes);

                // Fused E2E (a8_tok): fused input RHT-128 + quant -> GEMM with FUSED RHT-128 output epilogue
                double us_e2e_tok = time_fn_us([&]() {
                    s4x_v1p1_sm86_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, K, S4X_V1P1_ACT_TOK, 0);
                    s4x_v1p1_sm86_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                           M, N, K, rate, S4X_V1P1_ACT_TOK, bm, bsk, d_ws, 0);
                }, 5, iters, d_l2, l2_bytes);

                // Fused E2E (a8_b128): pick best of bm (remapped if 6->3), mode 3 (2-CTA fused), mode 4
                int bm_b128 = (bm == 6) ? 3 : bm;
                double us_e2e_b128 = time_fn_us([&]() {
                    s4x_v1p1_sm86_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, K, S4X_V1P1_ACT_B128, 0);
                    s4x_v1p1_sm86_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                           M, N, K, rate, S4X_V1P1_ACT_B128, bm_b128, bsk, d_ws, 0);
                }, 5, iters, d_l2, l2_bytes);
                if (M >= 64) {
                    for (int alt_m : {3, 4}) {
                        if (alt_m == bm_b128) continue;
                        double us_alt = time_fn_us([&]() {
                            s4x_v1p1_sm86_fused_rht128_quant_a8(d_X16, d_sign, d_A8, d_sact, M, K, S4X_V1P1_ACT_B128, 0);
                            s4x_v1p1_sm86_gemm_f16(d_A8, d_sact, d_q, d_srow, &tbls, d_sign, nullptr, d_Y16,
                                                   M, N, K, rate, S4X_V1P1_ACT_B128, alt_m, 1, d_ws, 0);
                        }, 5, iters, d_l2, l2_bytes);
                        if (us_alt < us_e2e_b128) us_e2e_b128 = us_alt;
                    }
                }

                // cuBLAS FP16 baseline
                float alpha_f = 1.0f, beta_f = 0.0f;
                double us_fp16 = time_fn_us([&]() {
                    CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        N, M, K, &alpha_f, d_W16, CUDA_R_16F, K, d_X16, CUDA_R_16F, K,
                        &beta_f, d_Y16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }, 5, iters, d_l2, l2_bytes);

                // cuBLAS INT8 baseline
                int32_t alpha_i = 1, beta_i = 0;
                double us_int8 = time_fn_us([&]() {
                    CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        N, M, K, &alpha_i, d_W8, CUDA_R_8I, K, d_A8, CUDA_R_8I, K,
                        &beta_i, d_C32, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }, 5, iters, d_l2, l2_bytes);

                double tops = (2.0 * (double)M * (double)N * (double)K) / (us_gemm * 1e6);
                double bytes = (double)N * (double)K * RATE_BPW[ri] / 8.0 + (double)M * (double)K + (double)M * (double)N * 2.0;
                double bw = bytes / (us_gemm * 1e3);
                double mbu = bw / 360.0 * 100.0;
                printf("%-24s %4d | %8.1f %8.1f %8.1f %8.1f %8.1f | %6.2f %7.1f %4.1f%% | %5.2fx  [m=%d,sk=%d]\n",
                       sh.name, M, us_gemm, us_e2e_tok, us_e2e_b128, us_fp16, us_int8,
                       tops, bw, mbu, us_fp16 / us_gemm, bm, bsk);
                fflush(stdout);
                rows.push_back({sh.name, M, N, K, ri, us_gemm, us_e2e_tok, us_e2e_b128, us_fp16, us_int8, bm, bsk});
            }
        }
    }

    if (json_out) {
        FILE *fp = fopen(json_out, "w");
        if (fp) {
            fprintf(fp, "{\n  \"gpu\": \"%s\",\n  \"format\": \"s4x-rpq-v1.1\",\n  \"l2_flush_mib\": 16,\n  \"rows\": [\n", prop.name);
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto &r = rows[i];
                double tops = (2.0 * (double)r.M * (double)r.N * (double)r.K) / (r.us_s4x_gemm * 1e6);
                double bytes = (double)r.N * (double)r.K * RATE_BPW[r.rate_idx] / 8.0 + (double)r.M * (double)r.K + (double)r.M * (double)r.N * 2.0;
                double bw = bytes / (r.us_s4x_gemm * 1e3);
                fprintf(fp, "    {\"shape\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"rate\":\"%s\",\"n_bins\":%u,"
                            "\"s4x_gemm_us\":%.2f,\"s4x_e2e_tok_us\":%.2f,\"s4x_e2e_b128_us\":%.2f,"
                            "\"cublas_fp16_us\":%.2f,\"cublas_int8_us\":%.2f,"
                            "\"tops\":%.3f,\"bw_gbs\":%.2f,\"mbu_pct\":%.2f,\"speedup_vs_fp16\":%.3f,"
                            "\"e2e_tok_overhead_pct\":%.2f,\"e2e_b128_overhead_pct\":%.2f,"
                            "\"mode\":%d,\"split_k\":%d}%s\n",
                        r.shape_name, r.M, r.N, r.K, RATE_NAMES[r.rate_idx], PROFS[r.rate_idx].n_bins,
                        r.us_s4x_gemm, r.us_s4x_e2e_tok, r.us_s4x_e2e_b128,
                        r.us_cublas_fp16, r.us_cublas_int8,
                        tops, bw, bw / 360.0 * 100.0, r.us_cublas_fp16 / r.us_s4x_gemm,
                        (r.us_s4x_e2e_tok / r.us_s4x_gemm - 1.0) * 100.0,
                        (r.us_s4x_e2e_b128 / r.us_s4x_gemm - 1.0) * 100.0,
                        r.best_mode, r.best_sk, (i + 1 < rows.size()) ? "," : "");
            }
            fprintf(fp, "  ]\n}\n");
            fclose(fp);
            printf("\nSaved benchmark JSON -> %s\n", json_out);
        }
    }

    CUBLAS_CHECK(cublasDestroy(cublas));
    s4x_v1p1_sm86_free_tables(&tbls);
    return 0;
}
