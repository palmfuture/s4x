/*
 * S4X-KV v1 Verification & Benchmark Harness for NVIDIA Ampere (sm_86)
 * License: Apache-2.0
 *
 * Modes:
 *   --verify             Full bit-exact seal + paged_decode accuracy + negative validation suite
 *   --bench              RTX 3060 decode latency/BW (S4X-KV v1 vs BF16 paged decode) + seal latency
 *   --json <path>        Write benchmark results JSON to <path>
 */

#include "s4x_kv_v1_sm86.h"
#include "../../reference/s4x_kv_ref_v1.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_e));                                  \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

/* ---------- Deterministic xorshift64* + Box-Muller PRNG ---------- */

static uint64_t rng_next(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

static float rng_uniform(uint64_t& s) {
    return (float)((rng_next(s) >> 40) + 1) * (1.0f / 16777217.0f);
}

static float rng_normal(uint64_t& s) {
    float u1 = rng_uniform(s);
    float u2 = rng_uniform(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static uint16_t f32_to_bf16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static uint16_t f32_to_dtype_bits(float x, s4x_kv_v1_dtype_t dt) {
    return (dt == S4X_KV_DTYPE_F16) ? s4x_kv_f32_to_f16(x) : f32_to_bf16_bits(x);
}

static float dtype_bits_to_f32(uint16_t b, s4x_kv_v1_dtype_t dt) {
    return (dt == S4X_KV_DTYPE_F16) ? s4x_kv_f16_to_f32(b) : bf16_bits_to_f32(b);
}

/* ---------- Direct PTX Entrypoint Declarations (for verification) ---------- */

extern "C" __global__ void s4x_kv_v1_paged_decode_f16(
    const __half*, const uint8_t*, const uint16_t*, const uint16_t*,
    const uint8_t*, const uint16_t*, int32_t, int32_t, int32_t,
    const int32_t*, const int32_t*, int32_t,
    const __half*, const __half*, const int32_t*, int32_t,
    int32_t, int32_t, float, int32_t, int32_t, __half*, float2*, float*
);

extern "C" __global__ void s4x_kv_v1_paged_decode_bf16(
    const __nv_bfloat16*, const uint8_t*, const uint16_t*, const uint16_t*,
    const uint8_t*, const uint16_t*, int32_t, int32_t, int32_t,
    const int32_t*, const int32_t*, int32_t,
    const __nv_bfloat16*, const __nv_bfloat16*, const int32_t*, int32_t,
    int32_t, int32_t, float, int32_t, int32_t, __nv_bfloat16*, float2*, float*
);

/* ---------- Device Pool Helper ---------- */

struct DevPool {
    s4x_kv_v1_pool_t p{};
    size_t kq_bytes = 0, kmu_bytes = 0, krms_bytes = 0, vq_bytes = 0, vrms_bytes = 0;

    void alloc(int32_t num_pages, int32_t num_kv_heads, int32_t head_dim) {
        p.num_pages = num_pages;
        p.num_kv_heads = num_kv_heads;
        p.head_dim = head_dim;
        p.rot_v = s4x_kv_v1_rot_v_for_dim(head_dim);
        int32_t n_groups = head_dim / p.rot_v;
        size_t ph = (size_t)num_pages * (size_t)num_kv_heads;
        kq_bytes   = ph * (size_t)head_dim * 32u;
        kmu_bytes  = ph * (size_t)head_dim * sizeof(uint16_t);
        krms_bytes = ph * (size_t)head_dim * sizeof(uint16_t);
        vq_bytes   = ph * 64u * (size_t)(head_dim / 2);
        vrms_bytes = ph * 64u * (size_t)n_groups * sizeof(uint16_t);
        CUDA_CHECK(cudaMalloc(&p.k_q,   kq_bytes));
        CUDA_CHECK(cudaMalloc(&p.k_mu,  kmu_bytes));
        CUDA_CHECK(cudaMalloc(&p.k_rms, krms_bytes));
        CUDA_CHECK(cudaMalloc(&p.v_q,   vq_bytes));
        CUDA_CHECK(cudaMalloc(&p.v_rms, vrms_bytes));
        CUDA_CHECK(cudaMemset(p.k_q,   0, kq_bytes));
        CUDA_CHECK(cudaMemset(p.k_mu,  0, kmu_bytes));
        CUDA_CHECK(cudaMemset(p.k_rms, 0, krms_bytes));
        CUDA_CHECK(cudaMemset(p.v_q,   0, vq_bytes));
        CUDA_CHECK(cudaMemset(p.v_rms, 0, vrms_bytes));
    }

    void free_all() {
        if (p.k_q)   cudaFree(p.k_q);
        if (p.k_mu)  cudaFree(p.k_mu);
        if (p.k_rms) cudaFree(p.k_rms);
        if (p.v_q)   cudaFree(p.v_q);
        if (p.v_rms) cudaFree(p.v_rms);
        p = {};
    }
};

/* ---------- Fair Apples-to-Apples BF16 Paged Decode Baseline (GQA-4 + Split-KV) ---------- */

__device__ __forceinline__ float bf16_warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    return v;
}

template <int HEAD_DIM, int G_TILE>
__global__ void bf16_paged_decode_baseline_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_pool,  /* [P, H_kv, 64, D] */
    const __nv_bfloat16* __restrict__ v_pool,  /* [P, H_kv, 64, D] */
    const int32_t* __restrict__       block_tables,
    const int32_t* __restrict__       num_pages_arr,
    int32_t                           max_pages,
    int32_t                           batch_size,
    int32_t                           num_q_heads,
    int32_t                           num_kv_heads,
    float                             sm_scale,
    int32_t                           num_splits,
    __nv_bfloat16* __restrict__       out,
    float2* __restrict__              ws_ml,
    float* __restrict__               ws_o
) {
    constexpr int NUM_WARPS = 4;
    constexpr int ELEMS = HEAD_DIM / 32;

    const int32_t split_idx = (int32_t)blockIdx.x;
    const int32_t kv_h      = (int32_t)blockIdx.y;
    const int32_t b         = (int32_t)blockIdx.z;
    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int     warp_id   = threadIdx.x >> 5;
    const int     lane      = threadIdx.x & 31;

    __shared__ float s_q[G_TILE][HEAD_DIM];
    __shared__ float s_red_o[NUM_WARPS][G_TILE][HEAD_DIM];
    __shared__ float s_red_m[NUM_WARPS][G_TILE];
    __shared__ float s_red_l[NUM_WARPS][G_TILE];

    for (int idx = threadIdx.x; idx < G_TILE * HEAD_DIM; idx += blockDim.x) {
        int g = idx / HEAD_DIM;
        int d = idx % HEAD_DIM;
        int32_t q_h = kv_h * gqa_ratio + g;
        s_q[g][d] = __bfloat162float(__ldg(q + ((size_t)b * num_q_heads + q_h) * HEAD_DIM + d));
    }
    __syncthreads();

    int32_t n_pages = num_pages_arr[b];
    int32_t pps = (n_pages + num_splits - 1) / num_splits;
    int32_t p_start = split_idx * pps;
    int32_t p_end   = min(n_pages, p_start + pps);

    float m_st[G_TILE], l_st[G_TILE], o_st[G_TILE][ELEMS];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        m_st[g] = -3.402823466e+38f;
        l_st[g] = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) o_st[g][e] = 0.0f;
    }

    const int32_t* bt = block_tables + (size_t)b * max_pages;
    for (int32_t pi = p_start + warp_id; pi < p_end; pi += NUM_WARPS) {
        int32_t pid = __ldg(bt + pi);
        size_t head_base = ((size_t)pid * num_kv_heads + kv_h) * 64u * HEAD_DIM;
        const __nv_bfloat16* kp = k_pool + head_base;
        const __nv_bfloat16* vp = v_pool + head_base;

        for (int t = 0; t < 64; ++t) {
            uint2 kr = __ldg(reinterpret_cast<const uint2*>(kp + t * HEAD_DIM) + lane);
            uint2 vr = __ldg(reinterpret_cast<const uint2*>(vp + t * HEAD_DIM) + lane);
            const __nv_bfloat16* ke = reinterpret_cast<const __nv_bfloat16*>(&kr);
            const __nv_bfloat16* ve = reinterpret_cast<const __nv_bfloat16*>(&vr);
            float k0 = __bfloat162float(ke[0]), k1 = __bfloat162float(ke[1]);
            float k2 = __bfloat162float(ke[2]), k3 = __bfloat162float(ke[3]);
            float v0 = __bfloat162float(ve[0]), v1 = __bfloat162float(ve[1]);
            float v2 = __bfloat162float(ve[2]), v3 = __bfloat162float(ve[3]);

            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                float dot = s_q[g][4 * lane + 0] * k0 + s_q[g][4 * lane + 1] * k1
                          + s_q[g][4 * lane + 2] * k2 + s_q[g][4 * lane + 3] * k3;
                float sc = bf16_warp_sum(dot) * sm_scale;
                float m_new = (l_st[g] == 0.0f) ? sc : fmaxf(m_st[g], sc);
                float resc  = (l_st[g] == 0.0f) ? 0.0f : expf(m_st[g] - m_new);
                float w     = (l_st[g] == 0.0f) ? 1.0f : expf(sc - m_new);
                l_st[g] = l_st[g] * resc + w;
                m_st[g] = m_new;
                o_st[g][0] = fmaf(w, v0, o_st[g][0] * resc);
                o_st[g][1] = fmaf(w, v1, o_st[g][1] * resc);
                o_st[g][2] = fmaf(w, v2, o_st[g][2] * resc);
                o_st[g][3] = fmaf(w, v3, o_st[g][3] * resc);
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (lane == 0) {
            s_red_m[warp_id][g] = m_st[g];
            s_red_l[warp_id][g] = l_st[g];
        }
        s_red_o[warp_id][g][4 * lane + 0] = o_st[g][0];
        s_red_o[warp_id][g][4 * lane + 1] = o_st[g][1];
        s_red_o[warp_id][g][4 * lane + 2] = o_st[g][2];
        s_red_o[warp_id][g][4 * lane + 3] = o_st[g][3];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < G_TILE * HEAD_DIM; idx += blockDim.x) {
        int g = idx / HEAD_DIM;
        int d = idx % HEAD_DIM;
        float m_max = -3.402823466e+38f;
        bool any = false;
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (s_red_l[w][g] > 0.0f) {
                m_max = any ? fmaxf(m_max, s_red_m[w][g]) : s_red_m[w][g];
                any = true;
            }
        }
        float l_tot = 0.0f, o_tot = 0.0f;
        if (any) {
            for (int w = 0; w < NUM_WARPS; ++w) {
                if (s_red_l[w][g] > 0.0f) {
                    float a = expf(s_red_m[w][g] - m_max);
                    l_tot += s_red_l[w][g] * a;
                    o_tot = fmaf(s_red_o[w][g][d], a, o_tot);
                }
            }
        }
        int32_t q_h = kv_h * gqa_ratio + g;
        if (num_splits == 1) {
            out[((size_t)b * num_q_heads + q_h) * HEAD_DIM + d] =
                __float2bfloat16_rn((l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f);
        } else {
            size_t slot = ((size_t)b * num_q_heads + q_h) * num_splits + split_idx;
            ws_o[slot * HEAD_DIM + d] = o_tot;
            if (d == 0) ws_ml[slot] = make_float2(m_max, l_tot);
        }
    }
}

extern "C" __global__ void s4x_kv_v1_paged_decode_reduce_bf16(
    const float2*, const float*, int32_t, int32_t, int32_t, int32_t, __nv_bfloat16*
);

/* ============================================================================
 * VERIFICATION SUITE
 * ============================================================================ */

static int run_verify() {
    printf("=== S4X-KV v1 CUDA (sm_86) Verification Suite ===\n");
    int passed = 0;
    int failed = 0;
    uint64_t rng = 0x544553544B563031ULL;

    /* (a) Seal Page64 Bit-Exactness vs s4x_kv_v1_ref_seal_page64 */
    printf("\n[1/3] Seal Page64 Bit-Exactness Tests\n");
    const int32_t seal_dims[] = {64, 128, 256, 512};
    const s4x_kv_v1_dtype_t dtypes[] = {S4X_KV_DTYPE_F16, S4X_KV_DTYPE_BF16};

    for (int di = 0; di < 4; ++di) {
        for (int ti = 0; ti < 2; ++ti) {
            int32_t D = seal_dims[di];
            s4x_kv_v1_dtype_t dt = dtypes[ti];
            int32_t H_kv = (D == 512) ? 2 : 4;
            int32_t num_pool_pages = 10;
            int32_t num_seal = 3;
            std::vector<int32_t> h_page_ids = {7, 2, 9}; /* non-contiguous */

            size_t kv_elems = (size_t)num_seal * H_kv * 64 * D;
            std::vector<uint16_t> h_k_in(kv_elems), h_v_in(kv_elems);
            std::vector<float> h_k_f32(kv_elems), h_v_f32(kv_elems);

            /* Realistic LLM K (channel DC bias + outlier channels) & V */
            std::vector<float> ch_bias(D), ch_scale(D);
            for (int d = 0; d < D; ++d) {
                ch_bias[d] = (d % 17 == 0) ? 4.5f * rng_normal(rng) : 0.4f * rng_normal(rng);
                ch_scale[d] = (d % 23 == 0) ? 2.8f : 0.7f;
            }
            for (size_t i = 0; i < kv_elems; ++i) {
                int d = (int)(i % D);
                float kf = ch_bias[d] + ch_scale[d] * rng_normal(rng);
                float vf = 0.8f * rng_normal(rng);
                h_k_in[i] = f32_to_dtype_bits(kf, dt);
                h_v_in[i] = f32_to_dtype_bits(vf, dt);
                h_k_f32[i] = dtype_bits_to_f32(h_k_in[i], dt);
                h_v_f32[i] = dtype_bits_to_f32(h_v_in[i], dt);
            }

            DevPool dpool;
            dpool.alloc(num_pool_pages, H_kv, D);

            void *d_k = nullptr, *d_v = nullptr;
            int32_t* d_pids = nullptr;
            CUDA_CHECK(cudaMalloc(&d_k, kv_elems * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_v, kv_elems * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_pids, num_seal * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_k, h_k_in.data(), kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v, h_v_in.data(), kv_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pids, h_page_ids.data(), num_seal * sizeof(int32_t), cudaMemcpyHostToDevice));

            CUDA_CHECK(s4x_kv_v1_sm86_seal_page64(d_k, d_v, d_pids, num_seal, &dpool.p, dt, 0));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint8_t>  g_kq(dpool.kq_bytes), g_vq(dpool.vq_bytes);
            std::vector<uint16_t> g_kmu(dpool.kmu_bytes / 2), g_krms(dpool.krms_bytes / 2), g_vrms(dpool.vrms_bytes / 2);
            CUDA_CHECK(cudaMemcpy(g_kq.data(),   dpool.p.k_q,   dpool.kq_bytes,   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_kmu.data(),  dpool.p.k_mu,  dpool.kmu_bytes,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_krms.data(), dpool.p.k_rms, dpool.krms_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_vq.data(),   dpool.p.v_q,   dpool.vq_bytes,   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_vrms.data(), dpool.p.v_rms, dpool.vrms_bytes, cudaMemcpyDeviceToHost));

            int32_t rot_v = dpool.p.rot_v;
            int32_t n_groups = D / rot_v;
            size_t mm_kq = 0, mm_kmu = 0, mm_krms = 0, mm_vq = 0, mm_vrms = 0;

            std::vector<uint8_t>  r_kq((size_t)D * 32u), r_vq(64u * (size_t)(D / 2));
            std::vector<uint16_t> r_kmu(D), r_krms(D), r_vrms(64u * (size_t)n_groups);

            for (int b = 0; b < num_seal; ++b) {
                int pid = h_page_ids[b];
                for (int h = 0; h < H_kv; ++h) {
                    size_t src_off = ((size_t)b * H_kv + h) * 64u * D;
                    int rc = s4x_kv_v1_ref_seal_page64(
                        h_k_f32.data() + src_off, h_v_f32.data() + src_off, D,
                        r_kq.data(), r_kmu.data(), r_krms.data(), r_vq.data(), r_vrms.data()
                    );
                    if (rc != S4X_KV_OK) { failed++; continue; }

                    size_t hb = (size_t)pid * H_kv + h;
                    const uint8_t*  pkq   = g_kq.data()   + hb * D * 32u;
                    const uint16_t* pkmu  = g_kmu.data()  + hb * D;
                    const uint16_t* pkrms = g_krms.data() + hb * D;
                    const uint8_t*  pvq   = g_vq.data()   + hb * 64u * (D / 2);
                    const uint16_t* pvrms = g_vrms.data() + hb * 64u * n_groups;

                    for (size_t i = 0; i < r_kq.size(); ++i)   if (pkq[i]   != r_kq[i])   mm_kq++;
                    for (size_t i = 0; i < r_kmu.size(); ++i)  if (pkmu[i]  != r_kmu[i])  mm_kmu++;
                    for (size_t i = 0; i < r_krms.size(); ++i) if (pkrms[i] != r_krms[i]) mm_krms++;
                    for (size_t i = 0; i < r_vq.size(); ++i)   if (pvq[i]   != r_vq[i])   mm_vq++;
                    for (size_t i = 0; i < r_vrms.size(); ++i) if (pvrms[i] != r_vrms[i]) mm_vrms++;
                }
            }

            size_t tot_mm = mm_kq + mm_kmu + mm_krms + mm_vq + mm_vrms;
            if (tot_mm == 0) {
                printf("  PASS seal_page64 D=%-3d %-4s (0-bit mismatch across %d pages x %d heads)\n",
                       D, (dt == S4X_KV_DTYPE_F16 ? "FP16" : "BF16"), num_seal, H_kv);
                passed++;
            } else {
                printf("  FAIL seal_page64 D=%-3d %-4s mismatches: k_q=%zu k_mu=%zu k_rms=%zu v_q=%zu v_rms=%zu\n",
                       D, (dt == S4X_KV_DTYPE_F16 ? "FP16" : "BF16"), mm_kq, mm_kmu, mm_krms, mm_vq, mm_vrms);
                failed++;
            }

            cudaFree(d_k); cudaFree(d_v); cudaFree(d_pids);
            dpool.free_all();
        }
    }

    /* (b) Paged Decode Accuracy vs s4x_kv_v1_ref_paged_decode_head */
    printf("\n[2/3] Paged Decode Accuracy Tests (threshold < 2e-3)\n");
    struct DecodeCase {
        int32_t B, H_q, H_kv, D, max_pages, max_tail;
        int32_t v_skip;
        s4x_kv_v1_dtype_t dt;
        bool use_ws;
        bool test_direct_ptx;
    };
    const DecodeCase cases[] = {
        {2,  4, 4,  64,   4,   0, 0, S4X_KV_DTYPE_F16,  false, true},
        {2,  8, 2,  64,  12,  17, 1, S4X_KV_DTYPE_BF16, true,  false},
        {2, 32, 8, 128,   1,   0, 0, S4X_KV_DTYPE_F16,  false, true},
        {2, 32, 8, 128,  16, 132, 0, S4X_KV_DTYPE_BF16, true,  true},
        {2, 32, 8, 128,  16, 132, 1, S4X_KV_DTYPE_F16,  true,  false},
        {1, 24, 8, 128,  32,  12, 0, S4X_KV_DTYPE_BF16, true,  false},  /* GQA=3 */
        {1, 32, 4, 128,  64,   4, 0, S4X_KV_DTYPE_F16,  true,  false},  /* GQA=8 */
        {1,  8, 2, 128, 256,   0, 0, S4X_KV_DTYPE_BF16, true,  false},  /* 256 pages = 16K */
        {2,  8, 4, 256,  10,  20, 0, S4X_KV_DTYPE_F16,  true,  true},
        {2,  8, 2, 256,  10,  20, 1, S4X_KV_DTYPE_BF16, true,  false},
        {1,  4, 2, 512,   6,   8, 0, S4X_KV_DTYPE_F16,  false, true},
        {1,  4, 2, 512,   6,   8, 1, S4X_KV_DTYPE_BF16, false, false},
        {2,  8, 4, 128,   0,  16, 0, S4X_KV_DTYPE_F16,  false, false},  /* 0 sealed pages, tail only */
        /* Muse-Glimmer & high-GQA Tensor Core tc_gqa16_d128 / tc_mqa256 coverage */
        {2, 32, 2, 128,   8,   0, 0, S4X_KV_DTYPE_F16,  false, false},  /* GQA=16 D=128 FP16 single-split */
        {2, 32, 2, 128,  16,  19, 0, S4X_KV_DTYPE_BF16, true,  false},  /* GQA=16 D=128 BF16 multi-split + tail */
        {2, 32, 2, 128,  16,  19, 1, S4X_KV_DTYPE_F16,  true,  false},  /* GQA=16 D=128 FP16 v_skip_unrot=1 + tail */
        {1, 32, 2, 128,   0,  13, 0, S4X_KV_DTYPE_BF16, false, false},  /* GQA=16 D=128 0 sealed pages + tail */
        {1, 32, 1, 128,  12,   7, 0, S4X_KV_DTYPE_BF16, true,  false},  /* GQA=32 D=128 multi-q_tile (2x16) */
        {2, 32, 2, 256,  10,  15, 0, S4X_KV_DTYPE_BF16, true,  false},  /* GQA=16 D=256 tc_mqa256 */
        {1, 32, 2, 256,  10,  15, 1, S4X_KV_DTYPE_F16,  true,  false},  /* GQA=16 D=256 tc_mqa256 v_skip_unrot=1 */
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const DecodeCase& c = cases[ci];
        int32_t pool_pages = (c.max_pages > 0) ? (c.max_pages * c.B + 4) : 2;
        DevPool dpool;
        dpool.alloc(pool_pages, c.H_kv, c.D);

        /* Host mirror pool for C99 oracle */
        std::vector<uint8_t>  h_kq(dpool.kq_bytes, 0), h_vq(dpool.vq_bytes, 0);
        std::vector<uint16_t> h_kmu(dpool.kmu_bytes / 2, 0), h_krms(dpool.krms_bytes / 2, 0), h_vrms(dpool.vrms_bytes / 2, 0);
        s4x_kv_v1_pool_t hpool = dpool.p;
        hpool.k_q = h_kq.data(); hpool.k_mu = h_kmu.data(); hpool.k_rms = h_krms.data();
        hpool.v_q = h_vq.data(); hpool.v_rms = h_vrms.data();

        /* Build random block tables & heterogeneous lengths */
        std::vector<int32_t> h_bt((size_t)c.B * (size_t)(c.max_pages > 0 ? c.max_pages : 1), 0);
        std::vector<int32_t> h_nsp(c.B, 0);
        std::vector<int32_t> used_pids;
        int32_t next_pid = 1;
        for (int b = 0; b < c.B; ++b) {
            int32_t np = (c.max_pages == 0) ? 0 : ((b == 0) ? c.max_pages : std::max(1, c.max_pages / 2));
            h_nsp[b] = np;
            for (int p = 0; p < np; ++p) {
                int32_t pid = (next_pid++) % pool_pages;
                h_bt[(size_t)b * c.max_pages + p] = pid;
                used_pids.push_back(pid);
            }
        }

        /* Seal all used pages on GPU and copy pool back to host mirror */
        if (!used_pids.empty()) {
            int32_t n_seal = (int32_t)used_pids.size();
            size_t kv_elems = (size_t)n_seal * c.H_kv * 64 * c.D;
            std::vector<uint16_t> h_kin(kv_elems), h_vin(kv_elems);
            for (size_t i = 0; i < kv_elems; ++i) {
                h_kin[i] = f32_to_dtype_bits(0.7f * rng_normal(rng) + ((i % c.D == 0) ? 2.5f : 0.0f), c.dt);
                h_vin[i] = f32_to_dtype_bits(0.7f * rng_normal(rng), c.dt);
            }
            void *d_kin = nullptr, *d_vin = nullptr;
            int32_t* d_pids = nullptr;
            CUDA_CHECK(cudaMalloc(&d_kin, kv_elems * 2));
            CUDA_CHECK(cudaMalloc(&d_vin, kv_elems * 2));
            CUDA_CHECK(cudaMalloc(&d_pids, n_seal * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_kin, h_kin.data(), kv_elems * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vin, h_vin.data(), kv_elems * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pids, used_pids.data(), n_seal * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(s4x_kv_v1_sm86_seal_page64(d_kin, d_vin, d_pids, n_seal, &dpool.p, c.dt, 0));
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaFree(d_kin); cudaFree(d_vin); cudaFree(d_pids);

            CUDA_CHECK(cudaMemcpy(h_kq.data(),   dpool.p.k_q,   dpool.kq_bytes,   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_kmu.data(),  dpool.p.k_mu,  dpool.kmu_bytes,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_krms.data(), dpool.p.k_rms, dpool.krms_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_vq.data(),   dpool.p.v_q,   dpool.vq_bytes,   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_vrms.data(), dpool.p.v_rms, dpool.vrms_bytes, cudaMemcpyDeviceToHost));
        }

        /* Queries */
        size_t q_elems = (size_t)c.B * c.H_q * c.D;
        std::vector<uint16_t> h_q(q_elems), h_out(q_elems, 0);
        std::vector<float> h_q_f32(q_elems);
        for (size_t i = 0; i < q_elems; ++i) {
            h_q[i] = f32_to_dtype_bits(0.5f * rng_normal(rng), c.dt);
            h_q_f32[i] = dtype_bits_to_f32(h_q[i], c.dt);
        }

        /* Optional tail */
        std::vector<uint16_t> h_kt, h_vt;
        std::vector<float> h_kt_f32, h_vt_f32;
        std::vector<int32_t> h_ntail(c.B, 0);
        void *d_kt = nullptr, *d_vt = nullptr;
        int32_t* d_ntail = nullptr;
        if (c.max_tail > 0) {
            size_t t_elems = (size_t)c.B * c.max_tail * c.H_kv * c.D;
            h_kt.resize(t_elems); h_vt.resize(t_elems);
            h_kt_f32.resize(t_elems); h_vt_f32.resize(t_elems);
            for (size_t i = 0; i < t_elems; ++i) {
                h_kt[i] = f32_to_dtype_bits(0.7f * rng_normal(rng), c.dt);
                h_vt[i] = f32_to_dtype_bits(0.7f * rng_normal(rng), c.dt);
                h_kt_f32[i] = dtype_bits_to_f32(h_kt[i], c.dt);
                h_vt_f32[i] = dtype_bits_to_f32(h_vt[i], c.dt);
            }
            for (int b = 0; b < c.B; ++b) {
                h_ntail[b] = (b == 0) ? c.max_tail : std::max(1, c.max_tail / 3);
            }
            CUDA_CHECK(cudaMalloc(&d_kt, t_elems * 2));
            CUDA_CHECK(cudaMalloc(&d_vt, t_elems * 2));
            CUDA_CHECK(cudaMalloc(&d_ntail, c.B * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_kt, h_kt.data(), t_elems * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vt, h_vt.data(), t_elems * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ntail, h_ntail.data(), c.B * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        void *d_q = nullptr, *d_out = nullptr, *d_ws = nullptr;
        int32_t *d_bt = nullptr, *d_nsp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, q_elems * 2));
        CUDA_CHECK(cudaMalloc(&d_out, q_elems * 2));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * 2, cudaMemcpyHostToDevice));
        if (c.max_pages > 0) {
            CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_nsp, c.B * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nsp, h_nsp.data(), c.B * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        size_t ws_bytes = c.use_ws
            ? s4x_kv_v1_sm86_decode_workspace_bytes(c.B, c.H_q, c.H_kv, c.D, c.max_pages)
            : 0;
        if (ws_bytes > 0) CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

        float sm_scale = 1.0f / sqrtf((float)c.D);
        CUDA_CHECK(s4x_kv_v1_sm86_paged_decode(
            d_q, &dpool.p, d_bt, d_nsp, c.max_pages,
            d_kt, d_vt, d_ntail, c.max_tail,
            c.B, c.H_q, sm_scale, c.v_skip, c.dt,
            d_out, d_ws, ws_bytes, 0
        ));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, q_elems * 2, cudaMemcpyDeviceToHost));

        /* Compare against exact FP64 C99 oracle */
        double max_abs_err = 0.0;
        int32_t gqa = c.H_q / c.H_kv;
        std::vector<float> ref_out(c.D), kt_head, vt_head;
        for (int b = 0; b < c.B; ++b) {
            for (int qh = 0; qh < c.H_q; ++qh) {
                int kvh = qh / gqa;
                const float* q_ptr = h_q_f32.data() + ((size_t)b * c.H_q + qh) * c.D;
                const int32_t* pids = (c.max_pages > 0) ? (h_bt.data() + (size_t)b * c.max_pages) : nullptr;
                const float *ktp = nullptr, *vtp = nullptr;
                if (h_ntail[b] > 0) {
                    kt_head.resize((size_t)h_ntail[b] * c.D);
                    vt_head.resize((size_t)h_ntail[b] * c.D);
                    for (int ti = 0; ti < h_ntail[b]; ++ti) {
                        size_t off = (((size_t)b * c.max_tail + ti) * c.H_kv + kvh) * c.D;
                        memcpy(kt_head.data() + (size_t)ti * c.D, h_kt_f32.data() + off, c.D * sizeof(float));
                        memcpy(vt_head.data() + (size_t)ti * c.D, h_vt_f32.data() + off, c.D * sizeof(float));
                    }
                    ktp = kt_head.data();
                    vtp = vt_head.data();
                }
                int rc = s4x_kv_v1_ref_paged_decode_head(
                    q_ptr, &hpool, kvh, pids, h_nsp[b],
                    ktp, vtp, h_ntail[b], sm_scale, c.v_skip, ref_out.data()
                );
                if (rc != S4X_KV_OK) { failed++; continue; }

                const uint16_t* got = h_out.data() + ((size_t)b * c.H_q + qh) * c.D;
                for (int d = 0; d < c.D; ++d) {
                    double err = fabs((double)dtype_bits_to_f32(got[d], c.dt) - (double)ref_out[d]);
                    if (err > max_abs_err) max_abs_err = err;
                }
            }
        }

        double thresh = (c.dt == S4X_KV_DTYPE_BF16) ? 2e-3 : 1e-3;
        if (max_abs_err < thresh) {
            printf("  PASS decode B=%d Hq=%-2d Hkv=%d D=%-3d P=%-3d tail=%-3d skip=%d %-4s split=%-2d max_abs_err=%.6f\n",
                   c.B, c.H_q, c.H_kv, c.D, c.max_pages, c.max_tail, c.v_skip,
                   (c.dt == S4X_KV_DTYPE_F16 ? "FP16" : "BF16"),
                   (ws_bytes > 0 ? s4x_kv_v1_sm86_decode_num_splits(c.B, c.H_q, c.H_kv, c.D, c.max_pages) : 1),
                   max_abs_err);
            passed++;
        } else {
            printf("  FAIL decode B=%d Hq=%-2d Hkv=%d D=%-3d P=%-3d tail=%-3d skip=%d %-4s max_abs_err=%.6f (>= %.4f)\n",
                   c.B, c.H_q, c.H_kv, c.D, c.max_pages, c.max_tail, c.v_skip,
                   (c.dt == S4X_KV_DTYPE_F16 ? "FP16" : "BF16"), max_abs_err, thresh);
            failed++;
        }

        /* Also verify direct extern "C" PTX entrypoint when requested */
        if (c.test_direct_ptx) {
            CUDA_CHECK(cudaMemset(d_out, 0, q_elems * 2));
            dim3 grid(1u, (unsigned)c.H_q, (unsigned)c.B);
            dim3 block(128u);
            if (c.dt == S4X_KV_DTYPE_F16) {
                s4x_kv_v1_paged_decode_f16<<<grid, block>>>(
                    (const __half*)d_q, dpool.p.k_q, dpool.p.k_mu, dpool.p.k_rms,
                    dpool.p.v_q, dpool.p.v_rms, dpool.p.num_pages, dpool.p.num_kv_heads,
                    dpool.p.head_dim, d_bt, d_nsp, c.max_pages,
                    (const __half*)d_kt, (const __half*)d_vt, d_ntail, c.max_tail,
                    c.B, c.H_q, sm_scale, c.v_skip, 1, (__half*)d_out, nullptr, nullptr
                );
            } else {
                s4x_kv_v1_paged_decode_bf16<<<grid, block>>>(
                    (const __nv_bfloat16*)d_q, dpool.p.k_q, dpool.p.k_mu, dpool.p.k_rms,
                    dpool.p.v_q, dpool.p.v_rms, dpool.p.num_pages, dpool.p.num_kv_heads,
                    dpool.p.head_dim, d_bt, d_nsp, c.max_pages,
                    (const __nv_bfloat16*)d_kt, (const __nv_bfloat16*)d_vt, d_ntail, c.max_tail,
                    c.B, c.H_q, sm_scale, c.v_skip, 1, (__nv_bfloat16*)d_out, nullptr, nullptr
                );
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> h_out_ptx(q_elems);
            CUDA_CHECK(cudaMemcpy(h_out_ptx.data(), d_out, q_elems * 2, cudaMemcpyDeviceToHost));
            double ptx_diff = 0.0;
            for (size_t i = 0; i < q_elems; ++i) {
                double d = fabs((double)dtype_bits_to_f32(h_out_ptx[i], c.dt) - (double)dtype_bits_to_f32(h_out[i], c.dt));
                if (d > ptx_diff) ptx_diff = d;
            }
            if (ptx_diff < 2e-3) {
                printf("  PASS direct PTX entrypoint D=%-3d %-4s diff_vs_host=%.6f\n",
                       c.D, (c.dt == S4X_KV_DTYPE_F16 ? "FP16" : "BF16"), ptx_diff);
                passed++;
            } else {
                printf("  FAIL direct PTX entrypoint D=%-3d %-4s diff_vs_host=%.6f\n",
                       c.D, (c.dt == S4X_KV_DTYPE_F16 ? "FP16" : "BF16"), ptx_diff);
                failed++;
            }
        }

        if (d_ws) cudaFree(d_ws);
        if (d_bt) cudaFree(d_bt);
        if (d_nsp) cudaFree(d_nsp);
        if (d_kt) cudaFree(d_kt);
        if (d_vt) cudaFree(d_vt);
        if (d_ntail) cudaFree(d_ntail);
        cudaFree(d_q); cudaFree(d_out);
        dpool.free_all();
    }

    /* (c) Negative Input Validation Checks */
    printf("\n[3/3] Negative Input Validation Tests\n");
    {
        DevPool vp;
        vp.alloc(2, 2, 128);
        uint16_t dummy_u16 = 0;
        int32_t dummy_i32 = 0;

        auto expect_invalid = [&](const char* name, cudaError_t got) {
            if (got == cudaErrorInvalidValue) {
                printf("  PASS invalid-arg: %s -> cudaErrorInvalidValue\n", name);
                passed++;
            } else {
                printf("  FAIL invalid-arg: %s -> got %d (%s)\n", name, (int)got, cudaGetErrorString(got));
                failed++;
            }
        };

        /* Seal validation */
        expect_invalid("seal null pool", s4x_kv_v1_sm86_seal_page64(&dummy_u16, &dummy_u16, &dummy_i32, 1, nullptr, S4X_KV_DTYPE_F16, 0));
        expect_invalid("seal null k_in", s4x_kv_v1_sm86_seal_page64(nullptr, &dummy_u16, &dummy_i32, 1, &vp.p, S4X_KV_DTYPE_F16, 0));
        expect_invalid("seal null page_ids", s4x_kv_v1_sm86_seal_page64(&dummy_u16, &dummy_u16, nullptr, 1, &vp.p, S4X_KV_DTYPE_F16, 0));
        expect_invalid("seal invalid dtype", s4x_kv_v1_sm86_seal_page64(&dummy_u16, &dummy_u16, &dummy_i32, 1, &vp.p, (s4x_kv_v1_dtype_t)99, 0));
        expect_invalid("seal negative count", s4x_kv_v1_sm86_seal_page64(&dummy_u16, &dummy_u16, &dummy_i32, -1, &vp.p, S4X_KV_DTYPE_F16, 0));

        s4x_kv_v1_pool_t bad_dim = vp.p; bad_dim.head_dim = 96; bad_dim.rot_v = 64;
        expect_invalid("seal head_dim%64!=0 (96)", s4x_kv_v1_sm86_seal_page64(&dummy_u16, &dummy_u16, &dummy_i32, 1, &bad_dim, S4X_KV_DTYPE_F16, 0));

        s4x_kv_v1_pool_t bad_rot = vp.p; bad_rot.rot_v = 64; /* mismatch for D=128 */
        expect_invalid("seal bad rot_v", s4x_kv_v1_sm86_seal_page64(&dummy_u16, &dummy_u16, &dummy_i32, 1, &bad_rot, S4X_KV_DTYPE_F16, 0));

        /* Decode validation */
        expect_invalid("decode null q", s4x_kv_v1_sm86_paged_decode(nullptr, &vp.p, &dummy_i32, &dummy_i32, 1, nullptr, nullptr, nullptr, 0, 1, 4, 0.1f, 0, S4X_KV_DTYPE_F16, &dummy_u16, nullptr, 0, 0));
        expect_invalid("decode null out", s4x_kv_v1_sm86_paged_decode(&dummy_u16, &vp.p, &dummy_i32, &dummy_i32, 1, nullptr, nullptr, nullptr, 0, 1, 4, 0.1f, 0, S4X_KV_DTYPE_F16, nullptr, nullptr, 0, 0));
        expect_invalid("decode bad GQA (5%2!=0)", s4x_kv_v1_sm86_paged_decode(&dummy_u16, &vp.p, &dummy_i32, &dummy_i32, 1, nullptr, nullptr, nullptr, 0, 1, 5, 0.1f, 0, S4X_KV_DTYPE_F16, &dummy_u16, nullptr, 0, 0));
        expect_invalid("decode bad head_dim (96)", s4x_kv_v1_sm86_paged_decode(&dummy_u16, &bad_dim, &dummy_i32, &dummy_i32, 1, nullptr, nullptr, nullptr, 0, 1, 4, 0.1f, 0, S4X_KV_DTYPE_F16, &dummy_u16, nullptr, 0, 0));
        expect_invalid("decode bad v_skip_unrot (2)", s4x_kv_v1_sm86_paged_decode(&dummy_u16, &vp.p, &dummy_i32, &dummy_i32, 1, nullptr, nullptr, nullptr, 0, 1, 4, 0.1f, 2, S4X_KV_DTYPE_F16, &dummy_u16, nullptr, 0, 0));
        expect_invalid("decode bad dtype (7)", s4x_kv_v1_sm86_paged_decode(&dummy_u16, &vp.p, &dummy_i32, &dummy_i32, 1, nullptr, nullptr, nullptr, 0, 1, 4, 0.1f, 0, (s4x_kv_v1_dtype_t)7, &dummy_u16, nullptr, 0, 0));
        expect_invalid("decode null block_tables w/ max_pages>0", s4x_kv_v1_sm86_paged_decode(&dummy_u16, &vp.p, nullptr, &dummy_i32, 1, nullptr, nullptr, nullptr, 0, 1, 4, 0.1f, 0, S4X_KV_DTYPE_F16, &dummy_u16, nullptr, 0, 0));
        expect_invalid("decode null k_tail w/ max_tail>0", s4x_kv_v1_sm86_paged_decode(&dummy_u16, &vp.p, &dummy_i32, &dummy_i32, 1, nullptr, &dummy_u16, &dummy_i32, 4, 1, 4, 0.1f, 0, S4X_KV_DTYPE_F16, &dummy_u16, nullptr, 0, 0));
        expect_invalid("decode NaN sm_scale", s4x_kv_v1_sm86_paged_decode(&dummy_u16, &vp.p, &dummy_i32, &dummy_i32, 1, nullptr, nullptr, nullptr, 0, 1, 4, NAN, 0, S4X_KV_DTYPE_F16, &dummy_u16, nullptr, 0, 0));

        vp.free_all();
    }

    printf("\nVerification Summary: %d PASSED, %d FAILED\n", passed, failed);
    return (failed == 0) ? 0 : 1;
}

/* ============================================================================
 * BENCHMARK SUITE (RTX 3060 sm_86)
 * ============================================================================ */

static float time_cuda_ms(int warmup, int iters, const std::function<void()>& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t st, ed;
    CUDA_CHECK(cudaEventCreate(&st));
    CUDA_CHECK(cudaEventCreate(&ed));
    CUDA_CHECK(cudaEventRecord(st));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ed));
    CUDA_CHECK(cudaEventSynchronize(ed));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, st, ed));
    CUDA_CHECK(cudaEventDestroy(st));
    CUDA_CHECK(cudaEventDestroy(ed));
    return ms / (float)iters;
}

static int run_bench(const std::string& json_path) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== S4X-KV v1 Benchmark on %s (sm_%d%d, %d SMs) ===\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const int32_t H_q = 32, H_kv = 8, D = 128;
    const float sm_scale = 1.0f / sqrtf((float)D);

    struct DecodeBenchRow {
        int32_t bs, seq_len, num_pages, splits;
        double s4x_us, s4x_bw_gbs, bf16_us, bf16_bw_gbs, speedup;
    };
    std::vector<DecodeBenchRow> decode_rows;

    const int32_t bs_list[] = {1, 8};
    const int32_t T_list[]  = {2048, 8192, 16384, 32768};

    printf("\nDecode Benchmark (H_q=%d, H_kv=%d, D=%d, BF16):\n", H_q, H_kv, D);
    printf("  %4s %6s %5s %6s | %9s %9s | %9s %9s | %7s\n",
           "BS", "T", "Pages", "Splits", "S4X (us)", "S4X GB/s", "BF16 (us)", "BF16 GB/s", "Speedup");

    for (int bi = 0; bi < 2; ++bi) {
        int32_t bs = bs_list[bi];
        for (int ti = 0; ti < 4; ++ti) {
            int32_t T = T_list[ti];
            int32_t n_pages = T / 64;
            int32_t total_pages = bs * n_pages;

            /* Allocate S4X pool */
            DevPool dpool;
            dpool.alloc(total_pages, H_kv, D);

            /* Allocate BF16 baseline pool: [total_pages, H_kv, 64, D] x 2 */
            size_t bf16_pool_bytes = (size_t)total_pages * H_kv * 64u * D * sizeof(uint16_t);
            __nv_bfloat16 *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_k_bf16, bf16_pool_bytes));
            CUDA_CHECK(cudaMalloc(&d_v_bf16, bf16_pool_bytes));
            CUDA_CHECK(cudaMemset(d_k_bf16, 0x3C, bf16_pool_bytes));
            CUDA_CHECK(cudaMemset(d_v_bf16, 0x3C, bf16_pool_bytes));

            /* Q, Out, block_tables, num_sealed_pages */
            size_t q_bytes = (size_t)bs * H_q * D * sizeof(uint16_t);
            __nv_bfloat16 *d_q = nullptr, *d_out_s4x = nullptr, *d_out_bf16 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
            CUDA_CHECK(cudaMalloc(&d_out_s4x, q_bytes));
            CUDA_CHECK(cudaMalloc(&d_out_bf16, q_bytes));
            CUDA_CHECK(cudaMemset(d_q, 0x3C, q_bytes));

            std::vector<int32_t> h_bt(total_pages), h_nsp(bs, n_pages);
            for (int i = 0; i < total_pages; ++i) h_bt[i] = i;
            int32_t *d_bt = nullptr, *d_nsp = nullptr;
            CUDA_CHECK(cudaMalloc(&d_bt, total_pages * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_nsp, bs * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), total_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nsp, h_nsp.data(), bs * sizeof(int32_t), cudaMemcpyHostToDevice));

            int32_t splits = s4x_kv_v1_sm86_decode_num_splits(bs, H_q, H_kv, D, n_pages);
            size_t ws_bytes = s4x_kv_v1_sm86_decode_workspace_bytes(bs, H_q, H_kv, D, n_pages);
            void* d_ws = nullptr;
            if (ws_bytes > 0) CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

            /* Also split-KV workspace for BF16 baseline (same splits!) */
            float2* d_ws_ml = nullptr;
            float*  d_ws_o  = nullptr;
            if (splits > 1) {
                size_t slots = (size_t)bs * H_q * splits;
                size_t ml_b = ((slots * sizeof(float2)) + 255u) & ~(size_t)255u;
                d_ws_ml = (float2*)d_ws;
                d_ws_o  = (float*)((uint8_t*)d_ws + ml_b);
            }

            int iters = (bs * T <= 16384) ? 200 : 80;
            float s4x_ms = time_cuda_ms(20, iters, [&]() {
                CUDA_CHECK(s4x_kv_v1_sm86_paged_decode(
                    d_q, &dpool.p, d_bt, d_nsp, n_pages,
                    nullptr, nullptr, nullptr, 0,
                    bs, H_q, sm_scale, 0, S4X_KV_DTYPE_BF16,
                    d_out_s4x, d_ws, ws_bytes, 0
                ));
            });

            float bf16_ms = time_cuda_ms(20, iters, [&]() {
                dim3 grid((unsigned)splits, (unsigned)H_kv, (unsigned)bs);
                dim3 block(128u);
                bf16_paged_decode_baseline_kernel<128, 4><<<grid, block>>>(
                    d_q, d_k_bf16, d_v_bf16, d_bt, d_nsp, n_pages,
                    bs, H_q, H_kv, sm_scale, splits, d_out_bf16, d_ws_ml, d_ws_o
                );
                if (splits > 1) {
                    s4x_kv_v1_paged_decode_reduce_bf16<<<(unsigned)(bs * H_q), 128u>>>(
                        d_ws_ml, d_ws_o, bs, H_q, D, splits, d_out_bf16
                    );
                }
            });

            double s4x_us  = s4x_ms * 1000.0;
            double bf16_us = bf16_ms * 1000.0;
            double s4x_bytes  = (double)total_pages * H_kv * (s4x_kv_v1_k_page_bytes(D) + s4x_kv_v1_v_page_bytes(D)) + 2.0 * q_bytes;
            double bf16_bytes = 2.0 * (double)bf16_pool_bytes + 2.0 * q_bytes;
            double s4x_bw  = (s4x_bytes  / (s4x_ms  * 1e-3)) / 1e9;
            double bf16_bw = (bf16_bytes / (bf16_ms * 1e-3)) / 1e9;
            double speedup = bf16_us / s4x_us;

            printf("  %4d %6d %5d %6d | %9.2f %9.1f | %9.2f %9.1f | %6.2fx\n",
                   bs, T, n_pages, splits, s4x_us, s4x_bw, bf16_us, bf16_bw, speedup);

            decode_rows.push_back({bs, T, n_pages, splits, s4x_us, s4x_bw, bf16_us, bf16_bw, speedup});

            if (d_ws) cudaFree(d_ws);
            cudaFree(d_bt); cudaFree(d_nsp);
            cudaFree(d_q); cudaFree(d_out_s4x); cudaFree(d_out_bf16);
            cudaFree(d_k_bf16); cudaFree(d_v_bf16);
            dpool.free_all();
        }
    }

    /* Seal benchmark */
    struct SealBenchRow {
        int32_t num_pages;
        double us, bw_gbs;
    };
    std::vector<SealBenchRow> seal_rows;
    const int32_t seal_counts[] = {1, 8, 64};

    printf("\nSeal Page64 Benchmark (H_kv=%d, D=%d, BF16):\n", H_kv, D);
    printf("  %9s | %9s %9s\n", "Pages", "Seal (us)", "Eff GB/s");

    for (int si = 0; si < 3; ++si) {
        int32_t np = seal_counts[si];
        DevPool dpool;
        dpool.alloc(np, H_kv, D);

        size_t in_bytes = (size_t)np * H_kv * 64u * D * sizeof(uint16_t);
        void *d_k = nullptr, *d_v = nullptr;
        int32_t* d_pids = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, in_bytes));
        CUDA_CHECK(cudaMalloc(&d_v, in_bytes));
        CUDA_CHECK(cudaMalloc(&d_pids, np * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_k, 0x3C, in_bytes));
        CUDA_CHECK(cudaMemset(d_v, 0x3C, in_bytes));
        std::vector<int32_t> h_pids(np);
        for (int i = 0; i < np; ++i) h_pids[i] = i;
        CUDA_CHECK(cudaMemcpy(d_pids, h_pids.data(), np * sizeof(int32_t), cudaMemcpyHostToDevice));

        float ms = time_cuda_ms(30, 300, [&]() {
            CUDA_CHECK(s4x_kv_v1_sm86_seal_page64(d_k, d_v, d_pids, np, &dpool.p, S4X_KV_DTYPE_BF16, 0));
        });
        double us = ms * 1000.0;
        double out_bytes = (double)np * H_kv * (s4x_kv_v1_k_page_bytes(D) + s4x_kv_v1_v_page_bytes(D));
        double tot_bytes = 2.0 * (double)in_bytes + out_bytes;
        double bw = (tot_bytes / (ms * 1e-3)) / 1e9;
        printf("  %9d | %9.2f %9.1f\n", np, us, bw);
        seal_rows.push_back({np, us, bw});

        cudaFree(d_k); cudaFree(d_v); cudaFree(d_pids);
        dpool.free_all();
    }

    if (!json_path.empty()) {
        FILE* f = fopen(json_path.c_str(), "w");
        if (!f) {
            fprintf(stderr, "Failed to open %s for writing\n", json_path.c_str());
            return 1;
        }
        fprintf(f, "{\n");
        fprintf(f, "  \"format\": \"s4x-kv-v1\",\n");
        fprintf(f, "  \"device\": \"%s\",\n", prop.name);
        fprintf(f, "  \"arch\": \"sm_%d%d\",\n", prop.major, prop.minor);
        fprintf(f, "  \"sm_count\": %d,\n", prop.multiProcessorCount);
        fprintf(f, "  \"dtype\": \"bf16\",\n");
        fprintf(f, "  \"config\": {\"num_q_heads\": %d, \"num_kv_heads\": %d, \"head_dim\": %d, \"page_tokens\": 64},\n",
                H_q, H_kv, D);
        fprintf(f, "  \"decode\": [\n");
        for (size_t i = 0; i < decode_rows.size(); ++i) {
            const auto& r = decode_rows[i];
            fprintf(f,
                "    {\"batch_size\": %d, \"seq_len\": %d, \"num_pages\": %d, \"num_splits\": %d, "
                "\"s4x_kv_us\": %.2f, \"s4x_kv_bw_gbs\": %.2f, \"bf16_us\": %.2f, \"bf16_bw_gbs\": %.2f, "
                "\"speedup_vs_bf16\": %.3f}%s\n",
                r.bs, r.seq_len, r.num_pages, r.splits,
                r.s4x_us, r.s4x_bw_gbs, r.bf16_us, r.bf16_bw_gbs, r.speedup,
                (i + 1 < decode_rows.size()) ? "," : "");
        }
        fprintf(f, "  ],\n");
        fprintf(f, "  \"seal_page64\": [\n");
        for (size_t i = 0; i < seal_rows.size(); ++i) {
            const auto& r = seal_rows[i];
            fprintf(f,
                "    {\"num_pages\": %d, \"latency_us\": %.2f, \"eff_bw_gbs\": %.2f}%s\n",
                r.num_pages, r.us, r.bw_gbs,
                (i + 1 < seal_rows.size()) ? "," : "");
        }
        fprintf(f, "  ]\n");
        fprintf(f, "}\n");
        fclose(f);
        printf("\nWrote JSON results to %s\n", json_path.c_str());
    }
    return 0;
}

int main(int argc, char** argv) {
    bool do_verify = false;
    bool do_bench = false;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) do_verify = true;
        else if (strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }
    if (!do_verify && !do_bench) {
        do_verify = true;
        do_bench = true;
    }
    int rc = 0;
    if (do_verify) rc |= run_verify();
    if (do_bench)  rc |= run_bench(json_path);
    return rc;
}
