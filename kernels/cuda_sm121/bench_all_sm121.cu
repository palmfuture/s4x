#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <set>

#include "s4x_v1p1_common.h"
#include "s4x_gemm_v1p1_sm86.h"
#include "s4x_fused_moe_v1p1_sm86.h"
#include "s4x_kv_v1_common.h"
#include "s4x_kv_v1_sm86.h"
#include "s4x_kv_v1_dsa_sm86.h"

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

static constexpr double GB10_EMP_BW = 243.5;    // 512 MB cold-L2 empirical LPDDR5X read ceiling (GB/s)
static constexpr double GB10_EMP_TOPS = 153.58; // cuBLAS INT8 peak ceiling (TOPS)

__global__ void l2_flush_kernel(const uint4* __restrict__ buf, uint32_t* __restrict__ sink, size_t n_u4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v;
        // Normal caching load (ld.global.ca): fills L2 with CLEAN lines -> 100% evicts prior data with ZERO dirty writebacks!
        asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(buf + i));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) sink[tid & 255] = acc;
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    uint32_t* d_sink = nullptr;
    size_t n_u4 = 0;
    void init(size_t mb = 96) {
        size_t bytes = mb * 1024ULL * 1024ULL;
        n_u4 = bytes / 16;
        CUDA_CHECK(cudaMalloc(&d_buf, bytes));
        CUDA_CHECK(cudaMalloc(&d_sink, 1024));
        CUDA_CHECK(cudaMemset(d_buf, 0x33, bytes));
        // One clean sweep after memset so d_buf itself has no dirty L2 lines
        l2_flush_kernel<<<48 * 16, 256>>>(d_buf, d_sink, n_u4);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    void flush() {
        l2_flush_kernel<<<48 * 16, 256>>>(d_buf, d_sink, n_u4);
    }
    void destroy() {
        if (d_buf) cudaFree(d_buf);
        if (d_sink) cudaFree(d_sink);
    }
};

template <typename Fn>
static double bench_cold_us(L2Flusher& flusher, int warmup, int iters, Fn fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<float> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush();
        CUDA_CHECK(cudaEventRecord(e0));
        fn();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        times.push_back(ms * 1000.0f);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static size_t strip_bytes_for_rate(s4x_v1p1_rate_t r) {
    switch (r) {
        case S4X_V1P1_RATE_2P5: return 320;
        case S4X_V1P1_RATE_3P0: return 384;
        case S4X_V1P1_RATE_3P5: return 448;
        case S4X_V1P1_RATE_4P0: return 512;
        default: return 384;
    }
}

static const char* rate_name(s4x_v1p1_rate_t r) {
    switch (r) {
        case S4X_V1P1_RATE_2P5: return "2.5b";
        case S4X_V1P1_RATE_3P0: return "3.0b";
        case S4X_V1P1_RATE_3P5: return "3.5b";
        case S4X_V1P1_RATE_4P0: return "4.0b";
        default: return "?";
    }
}

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static void bench_linear(L2Flusher& flusher, const s4x_v1p1_sm86_tables_t& tbls) {
    printf("\n==================== 1. LINEAR S4X GEMM/GEMV (COLD L2) ====================\n");
    printf("%-10s %-5s %5s | %9s | %7s | %6s | %7s\n", "Shape", "Rate", "M", "us", "GB/s", "%BW", "TOPS");

    struct Sh { const char* name; int N, K; };
    Sh shapes[] = {
        {"12288x4096", 12288, 4096},
        {"4096x12288",  4096, 12288},
        {"4096x4096",   4096, 4096},
    };
    s4x_v1p1_rate_t rates[] = {S4X_V1P1_RATE_2P5, S4X_V1P1_RATE_3P0, S4X_V1P1_RATE_3P5, S4X_V1P1_RATE_4P0};
    int Ms[] = {1, 4, 8, 16, 512, 2048};

    int maxM = 2048, maxN = 12288, maxK = 12288;
    int8_t* d_A = nullptr;
    float *d_sa = nullptr, *d_sr = nullptr, *d_ws = nullptr;
    uint8_t* d_q = nullptr;
    half* d_Y = nullptr;
    int8_t* d_sv = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, (size_t)maxM * maxK));
    CUDA_CHECK(cudaMalloc(&d_sa, (size_t)maxM * (maxK / 128) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sr, (size_t)maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws, (size_t)16 * 16 * maxN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)(12288 / 16) * (4096 / 64) * 512));
    CUDA_CHECK(cudaMalloc(&d_Y, (size_t)maxM * maxN * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_sv, 128));

    // Fill with non-zero pseudo-random bytes so decode isn't degenerate
    std::vector<uint8_t> h_rand(1024 * 1024);
    uint32_t rng = 0x12345678u;
    for (auto& b : h_rand) b = (uint8_t)(xorshift32(rng) & 0xFF);
    size_t max_q_bytes = (size_t)(12288 / 16) * (4096 / 64) * 512;
    for (size_t off = 0; off < max_q_bytes; off += h_rand.size()) {
        size_t chunk = std::min(h_rand.size(), max_q_bytes - off);
        CUDA_CHECK(cudaMemcpy(d_q + off, h_rand.data(), chunk, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(d_A, 1, (size_t)maxM * maxK));
    std::vector<float> h_ones(maxM * (maxK / 128), 0.01f);
    CUDA_CHECK(cudaMemcpy(d_sa, h_ones.data(), h_ones.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sr, h_ones.data(), maxN * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<int8_t> h_sv(128, 1);
    CUDA_CHECK(cudaMemcpy(d_sv, h_sv.data(), 128, cudaMemcpyHostToDevice));

    for (const auto& sh : shapes) {
        for (auto r : rates) {
            // For 4096x12288 and 4096x4096, test all rates or key rates? Test ALL rates!
            size_t q_bytes = (size_t)(sh.N / 16) * (sh.K / 64) * strip_bytes_for_rate(r);
            for (int M : Ms) {
                int iters = (M <= 16) ? 25 : 15;
                double us = bench_cold_us(flusher, 5, iters, [&]() {
                    CUDA_CHECK(s4x_v1p1_sm86_gemm_f16(
                        d_A, d_sa, d_q, d_sr, &tbls, d_sv, nullptr, d_Y,
                        M, sh.N, sh.K, r, S4X_V1P1_ACT_TOK, 0, 0, d_ws, 0
                    ));
                });
                double total_bytes = (double)q_bytes + (double)M * sh.K + (double)M * sh.N * 2.0 + (double)sh.N * 4.0;
                double gbs = total_bytes / (us * 1e3);
                double pct_bw = 100.0 * gbs / GB10_EMP_BW;
                double tops = (2.0 * M * sh.N * sh.K) / (us * 1e6);
                printf("%-10s %-5s %5d | %9.2f | %7.2f | %5.1f%% | %7.2f\n",
                       sh.name, rate_name(r), M, us, gbs, pct_bw, tops);
            }
        }
    }

    cudaFree(d_A); cudaFree(d_sa); cudaFree(d_sr); cudaFree(d_ws);
    cudaFree(d_q); cudaFree(d_Y); cudaFree(d_sv);
}

static void bench_moe(L2Flusher& flusher, const s4x_v1p1_sm86_tables_t& tbls) {
    printf("\n==================== 2. FUSED MOE NEMOCHONK-95B (COLD L2) ====================\n");
    printf("%-16s %-5s %4s %4s | %9s | %7s | %6s\n", "Config", "Rate", "M", "UniqE", "us/layer", "GB/s", "%BW");

    struct MoeCfg { const char* name; int E, topk, N1, K1, N2; };
    MoeCfg cfgs[] = {
        {"NC95B_1GPU_4096", 512, 10, 4096, 768, 768},
        {"NC95B_TP4_1024",  512, 10, 1024, 768, 768},
    };
    s4x_v1p1_rate_t rates[] = {S4X_V1P1_RATE_2P5, S4X_V1P1_RATE_3P0};
    int Ms[] = {1, 4, 8, 16};

    int8_t *d_u1, *d_v1, *d_u2, *d_v2;
    CUDA_CHECK(cudaMalloc(&d_u1, 128)); CUDA_CHECK(cudaMalloc(&d_v1, 128));
    CUDA_CHECK(cudaMalloc(&d_u2, 128)); CUDA_CHECK(cudaMalloc(&d_v2, 128));
    std::vector<int8_t> h_s(128, 1);
    CUDA_CHECK(cudaMemcpy(d_u1, h_s.data(), 128, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v1, h_s.data(), 128, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u2, h_s.data(), 128, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v2, h_s.data(), 128, cudaMemcpyHostToDevice));

    std::vector<uint8_t> h_rand(4 * 1024 * 1024);
    uint32_t rng = 0x87654321u;
    for (auto& b : h_rand) b = (uint8_t)(xorshift32(rng) & 0xFF);

    for (const auto& c : cfgs) {
        for (auto r : rates) {
            size_t sb = strip_bytes_for_rate(r);
            size_t w1_e = (size_t)(c.N1 / 16) * (c.K1 / 64) * sb;
            size_t w2_e = (size_t)(c.N2 / 16) * (c.N1 / 64) * sb;
            size_t w1_bytes = (size_t)c.E * w1_e;
            size_t w2_bytes = (size_t)c.E * w2_e;

            uint8_t *d_qw1, *d_qw2;
            float *d_sr1, *d_sr2;
            CUDA_CHECK(cudaMalloc(&d_qw1, w1_bytes));
            CUDA_CHECK(cudaMalloc(&d_qw2, w2_bytes));
            CUDA_CHECK(cudaMalloc(&d_sr1, (size_t)c.E * c.N1 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_sr2, (size_t)c.E * c.N2 * sizeof(float)));

            for (size_t off = 0; off < w1_bytes; off += h_rand.size())
                CUDA_CHECK(cudaMemcpy(d_qw1 + off, h_rand.data(), std::min(h_rand.size(), w1_bytes - off), cudaMemcpyHostToDevice));
            for (size_t off = 0; off < w2_bytes; off += h_rand.size())
                CUDA_CHECK(cudaMemcpy(d_qw2 + off, h_rand.data(), std::min(h_rand.size(), w2_bytes - off), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_sr1, 0x3C, (size_t)c.E * c.N1 * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_sr2, 0x3C, (size_t)c.E * c.N2 * sizeof(float)));

            for (int M : Ms) {
                int P = M * c.topk;
                std::vector<int32_t> h_ids(P);
                std::vector<float> h_wts(P, 1.0f / c.topk);
                std::set<int> uniq;
                uint32_t r2 = 0xCAFE0000u + (uint32_t)M * 17u;
                for (int m = 0; m < M; ++m) {
                    std::set<int> row_e;
                    for (int k = 0; k < c.topk; ++k) {
                        int e;
                        do { e = (int)(xorshift32(r2) % c.E); } while (row_e.count(e));
                        row_e.insert(e);
                        h_ids[m * c.topk + k] = e;
                        uniq.insert(e);
                    }
                }
                int n_uniq = (int)uniq.size();

                __nv_bfloat16 *d_X, *d_Y;
                int32_t* d_ids;
                float* d_wts;
                CUDA_CHECK(cudaMalloc(&d_X, (size_t)M * c.K1 * 2));
                CUDA_CHECK(cudaMalloc(&d_Y, (size_t)M * c.N2 * 2));
                CUDA_CHECK(cudaMalloc(&d_ids, P * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_wts, P * sizeof(float)));
                CUDA_CHECK(cudaMemset(d_X, 0x3C, (size_t)M * c.K1 * 2));
                CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), P * sizeof(float), cudaMemcpyHostToDevice));

                size_t ws_bytes = s4x_v1p1_sm86_fused_moe_workspace_bytes(M, c.E, c.topk, c.N1, c.K1, c.N2, S4X_V1P1_ACT_B128);
                void* d_ws = nullptr;
                CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

                s4x_v1p1_sm86_fused_moe_desc_t desc{};
                desc.d_X = d_X; desc.d_topk_ids = d_ids; desc.d_topk_weights = d_wts; desc.d_Y = d_Y;
                desc.d_q_w1 = d_qw1; desc.d_s_row_w1 = d_sr1;
                desc.d_q_w2 = d_qw2; desc.d_s_row_w2 = d_sr2;
                desc.tbls = &tbls;
                desc.d_sign_u128_w1 = d_u1; desc.d_sign_v128_w1 = d_v1;
                desc.d_sign_u128_w2 = d_u2; desc.d_sign_v128_w2 = d_v2;
                desc.M = M; desc.E = c.E; desc.top_k = c.topk;
                desc.N1 = c.N1; desc.K1 = c.K1; desc.N2 = c.N2;
                desc.rate_w1 = r; desc.rate_w2 = r;
                desc.act_mode = S4X_V1P1_ACT_B128;
                desc.moe_act = S4X_MOE_ACT_CLAMPED_RELU2;
                desc.dtype = S4X_MOE_DTYPE_BF16;
                desc.clamp_scale = 16.0f;
                desc.workspace = d_ws;
                desc.workspace_bytes = ws_bytes;

                double us = bench_cold_us(flusher, 5, 25, [&]() {
                    CUDA_CHECK(s4x_v1p1_sm86_fused_moe(&desc, 0));
                });
                double weight_bytes = (double)n_uniq * (double)(w1_e + w2_e + (c.N1 + c.N2) * 4);
                double gbs = weight_bytes / (us * 1e3);
                double pct_bw = 100.0 * gbs / GB10_EMP_BW;
                printf("%-16s %-5s %4d %4d | %9.2f | %7.2f | %5.1f%%\n",
                       c.name, rate_name(r), M, n_uniq, us, gbs, pct_bw);

                cudaFree(d_ws); cudaFree(d_X); cudaFree(d_Y); cudaFree(d_ids); cudaFree(d_wts);
            }
            cudaFree(d_qw1); cudaFree(d_qw2); cudaFree(d_sr1); cudaFree(d_sr2);
        }
    }
    cudaFree(d_u1); cudaFree(d_v1); cudaFree(d_u2); cudaFree(d_v2);
}

struct KvPoolDev {
    s4x_kv_v1_pool_t p{};
    void alloc(int32_t num_pages, int32_t num_kv_heads, int32_t head_dim) {
        p.num_pages = num_pages;
        p.num_kv_heads = num_kv_heads;
        p.head_dim = head_dim;
        p.rot_v = s4x_kv_v1_rot_v_for_dim(head_dim);
        size_t nh = (size_t)num_pages * num_kv_heads;
        size_t n_grp = head_dim / p.rot_v;
        CUDA_CHECK(cudaMalloc(&p.k_q, nh * head_dim * 32));
        CUDA_CHECK(cudaMalloc(&p.k_mu, nh * head_dim * 2));
        CUDA_CHECK(cudaMalloc(&p.k_rms, nh * head_dim * 2));
        CUDA_CHECK(cudaMalloc(&p.v_q, nh * 64 * (head_dim / 2)));
        CUDA_CHECK(cudaMalloc(&p.v_rms, nh * 64 * n_grp * 2));
        CUDA_CHECK(cudaMemset(p.k_q, 0x5A, nh * head_dim * 32));
        CUDA_CHECK(cudaMemset(p.k_mu, 0x3C, nh * head_dim * 2));
        CUDA_CHECK(cudaMemset(p.k_rms, 0x3C, nh * head_dim * 2));
        CUDA_CHECK(cudaMemset(p.v_q, 0x5A, nh * 64 * (head_dim / 2)));
        CUDA_CHECK(cudaMemset(p.v_rms, 0x3C, nh * 64 * n_grp * 2));
    }
    void destroy() {
        cudaFree(p.k_q); cudaFree(p.k_mu); cudaFree(p.k_rms);
        cudaFree(p.v_q); cudaFree(p.v_rms);
    }
};

static void bench_kv(L2Flusher& flusher) {
    printf("\n==================== 3. S4X-KV v1 PAGED DECODE (COLD L2) ====================\n");
    printf("%-16s %3s %5s %5s %6s | %9s | %7s | %6s\n", "Config", "B", "Ctx", "Pages", "Splits", "us", "GB/s", "%BW");

    struct KvCfg { const char* name; int Hq, Hkv, D; };
    KvCfg cfgs[] = {
        {"GQA_D128_32x8", 32, 8, 128},
        {"MQA_D256_16x1", 16, 1, 256},
    };
    int ctxs[] = {4096, 8192, 16384};
    int Bs[] = {1, 4, 8};

    for (const auto& c : cfgs) {
        float sm_scale = 1.0f / sqrtf((float)c.D);
        for (int B : Bs) {
            for (int ctx : ctxs) {
                int np = ctx / 64;
                int total_pages = B * np;
                KvPoolDev pool;
                pool.alloc(total_pages, c.Hkv, c.D);

                size_t q_bytes = (size_t)B * c.Hq * c.D * 2;
                __nv_bfloat16 *d_q, *d_out;
                CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
                CUDA_CHECK(cudaMalloc(&d_out, q_bytes));
                CUDA_CHECK(cudaMemset(d_q, 0x3C, q_bytes));

                std::vector<int32_t> h_bt(total_pages), h_nsp(B, np);
                for (int i = 0; i < total_pages; ++i) h_bt[i] = i;
                int32_t *d_bt, *d_nsp;
                CUDA_CHECK(cudaMalloc(&d_bt, total_pages * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_nsp, B * sizeof(int32_t)));
                CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), total_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_nsp, h_nsp.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

                int32_t splits = s4x_kv_v1_sm86_decode_num_splits(B, c.Hq, c.Hkv, c.D, np);
                size_t ws_bytes = s4x_kv_v1_sm86_decode_workspace_bytes(B, c.Hq, c.Hkv, c.D, np);
                void* d_ws = nullptr;
                if (ws_bytes > 0) CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

                double us = bench_cold_us(flusher, 5, 30, [&]() {
                    CUDA_CHECK(s4x_kv_v1_sm86_paged_decode(
                        d_q, &pool.p, d_bt, d_nsp, np,
                        nullptr, nullptr, nullptr, 0,
                        B, c.Hq, sm_scale, 0, S4X_KV_DTYPE_BF16,
                        d_out, d_ws, ws_bytes, 0
                    ));
                });

                double kv_bytes = (double)total_pages * c.Hkv * (s4x_kv_v1_k_page_bytes(c.D) + s4x_kv_v1_v_page_bytes(c.D)) + 2.0 * q_bytes;
                double gbs = kv_bytes / (us * 1e3);
                double pct_bw = 100.0 * gbs / GB10_EMP_BW;
                printf("%-16s %3d %5d %5d %6d | %9.2f | %7.2f | %5.1f%%\n",
                       c.name, B, ctx, np, splits, us, gbs, pct_bw);

                if (d_ws) cudaFree(d_ws);
                cudaFree(d_bt); cudaFree(d_nsp); cudaFree(d_q); cudaFree(d_out);
                pool.destroy();
            }
        }
    }
}

static void bench_kv_dsa(L2Flusher& flusher) {
    printf("\n==================== 4. S4X-KV v1 DSA SPARSE (D=256, 32p, COLD L2) ====================\n");
    printf("%-22s %3s %5s %6s | %9s | %7s | %6s\n", "Mode", "B", "Pages", "Splits", "us", "GB/s", "%BW");

    int Hq = 16, Hkv = 1, D = 256, np_touch = 32;
    float sm_scale = 1.0f / sqrtf((float)D);
    int Bs[] = {1, 8};

    for (int B : Bs) {
        int pool_pages = B * 256; // 16K ctx per seq
        KvPoolDev pool;
        pool.alloc(pool_pages, Hkv, D);

        size_t q_bytes = (size_t)B * Hq * D * 2;
        __nv_bfloat16 *d_q, *d_out;
        CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
        CUDA_CHECK(cudaMalloc(&d_out, q_bytes));
        CUDA_CHECK(cudaMemset(d_q, 0x3C, q_bytes));

        // Mode B: 32 full pages (32 * 64 = 2048 tokens)
        std::vector<int32_t> h_pids(B * np_touch), h_nt(B, np_touch);
        for (int b = 0; b < B; ++b)
            for (int p = 0; p < np_touch; ++p)
                h_pids[b * np_touch + p] = b * 256 + p * 7;
        int32_t *d_pids, *d_nt;
        CUDA_CHECK(cudaMalloc(&d_pids, B * np_touch * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_nt, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_pids, h_pids.data(), B * np_touch * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nt, h_nt.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

        int32_t splits = s4x_kv_v1_sm86_dsa_num_splits(B, Hq, Hkv, D, np_touch);
        size_t ws_bytes = s4x_kv_v1_sm86_dsa_workspace_bytes(B, Hq, Hkv, D, 2048, np_touch);
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

        s4x_kv_v1_sm86_dsa_desc_t desc{};
        desc.q = d_q; desc.out = d_out; desc.pool = &pool.p;
        desc.sparse_page_ids = d_pids; desc.sparse_slot_masks = nullptr;
        desc.num_touched_pages = d_nt; desc.max_touched_pages = np_touch;
        desc.batch_size = B; desc.num_q_heads = Hq; desc.sm_scale = sm_scale;
        desc.v_skip_unrot = 0; desc.dtype = S4X_KV_DTYPE_BF16;
        desc.workspace = d_ws; desc.workspace_bytes = ws_bytes;

        double us_b = bench_cold_us(flusher, 5, 40, [&]() {
            CUDA_CHECK(s4x_kv_v1_sm86_dsa_sparse_decode(&desc, 0));
        });
        double kv_bytes = (double)B * np_touch * Hkv * (s4x_kv_v1_k_page_bytes(D) + s4x_kv_v1_v_page_bytes(D)) + 2.0 * q_bytes;
        double gbs_b = kv_bytes / (us_b * 1e3);
        printf("%-22s %3d %5d %6d | %9.2f | %7.2f | %5.1f%%\n",
               "ModeB_Full32p_D256", B, np_touch, splits, us_b, gbs_b, 100.0 * gbs_b / GB10_EMP_BW);

        // Mode A: Scattered topk=2048 tokens across 32 pages (mask builder + decode)
        std::vector<int32_t> h_bt(pool_pages), h_nsp(B, 256), h_topk(B * 2048);
        for (int i = 0; i < pool_pages; ++i) h_bt[i] = i;
        for (int b = 0; b < B; ++b) {
            for (int p = 0; p < np_touch; ++p)
                for (int s = 0; s < 64; ++s)
                    h_topk[b * 2048 + p * 64 + s] = (p * 7) * 64 + s;
        }
        int32_t *d_bt, *d_nsp, *d_topk;
        CUDA_CHECK(cudaMalloc(&d_bt, pool_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_nsp, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk, B * 2048 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), pool_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nsp, h_nsp.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), B * 2048 * sizeof(int32_t), cudaMemcpyHostToDevice));

        s4x_kv_v1_sm86_dsa_desc_t descA{};
        descA.q = d_q; descA.out = d_out; descA.pool = &pool.p;
        descA.topk_token_ids = d_topk; descA.num_topk = nullptr; descA.max_topk = 2048;
        descA.block_tables = d_bt; descA.num_sealed_pages = d_nsp; descA.max_pages = 256;
        descA.num_sink_tokens = 0; descA.max_touched_pages = np_touch;
        descA.batch_size = B; descA.num_q_heads = Hq; descA.sm_scale = sm_scale;
        descA.v_skip_unrot = 0; descA.dtype = S4X_KV_DTYPE_BF16;
        descA.workspace = d_ws; descA.workspace_bytes = ws_bytes;

        double us_a = bench_cold_us(flusher, 5, 40, [&]() {
            CUDA_CHECK(s4x_kv_v1_sm86_dsa_sparse_decode(&descA, 0));
        });
        double gbs_a = kv_bytes / (us_a * 1e3);
        printf("%-22s %3d %5d %6d | %9.2f | %7.2f | %5.1f%%\n",
               "ModeA_TopK2048_32p", B, np_touch, splits, us_a, gbs_a, 100.0 * gbs_a / GB10_EMP_BW);

        cudaFree(d_bt); cudaFree(d_nsp); cudaFree(d_topk);
        cudaFree(d_ws); cudaFree(d_pids); cudaFree(d_nt);
        cudaFree(d_q); cudaFree(d_out);
        pool.destroy();
    }
}

int main(int argc, char** argv) {
    bool do_lin = true, do_moe = true, do_kv = true, do_dsa = true;
    if (argc > 1) {
        do_lin = do_moe = do_kv = do_dsa = false;
        for (int i = 1; i < argc; ++i) {
            if (strcmp(argv[i], "linear") == 0) do_lin = true;
            if (strcmp(argv[i], "moe") == 0) do_moe = true;
            if (strcmp(argv[i], "kv") == 0) do_kv = true;
            if (strcmp(argv[i], "dsa") == 0) do_dsa = true;
        }
    }
    L2Flusher flusher;
    flusher.init(96);
    s4x_v1p1_sm86_tables_t tbls{};
    CUDA_CHECK(s4x_v1p1_sm86_init_tables(&tbls));

    if (do_lin) bench_linear(flusher, tbls);
    if (do_moe) bench_moe(flusher, tbls);
    if (do_kv)  bench_kv(flusher);
    if (do_dsa) bench_kv_dsa(flusher);

    CUDA_CHECK(s4x_v1p1_sm86_free_tables(&tbls));
    flusher.destroy();
    return 0;
}
