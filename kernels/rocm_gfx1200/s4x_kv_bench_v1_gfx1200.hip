/*
 * S4X-KV v1 ROCm Verification & Benchmark Harness for AMD RDNA 4 (gfx1200 / RX 9060 XT)
 * License: Apache-2.0
 *
 * Usage:
 *   ./s4x_kv_bench_v1_gfx1200 --verify
 *   ./s4x_kv_bench_v1_gfx1200 --bench [--json <out.json>]
 *   ./s4x_kv_bench_v1_gfx1200 --verify --bench [--json <out.json>]
 */

#include "s4x_kv_v1_gfx1200.h"
#include "s4x_kv_ref_v1.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define HIP_CHECK(expr)                                                             \
    do {                                                                            \
        hipError_t _err = (expr);                                                   \
        if (_err != hipSuccess) {                                                   \
            fprintf(stderr, "HIP error at %s:%d: %s (%d)\n", __FILE__, __LINE__,    \
                    hipGetErrorString(_err), static_cast<int>(_err));               \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

namespace {

/* Deterministic SplitMix64 PRNG */
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    float normal() {
        /* Box-Muller */
        double u1 = static_cast<double>((next_u64() >> 11) + 1ULL) * (1.0 / 9007199254740993.0);
        double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
    }
};

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline uint16_t host_f32_to_dtype(float x, s4x_kv_v1_dtype_t dt) {
    return (dt == S4X_KV_DTYPE_BF16) ? host_f32_to_bf16(x) : s4x_kv_f32_to_f16(x);
}

static inline float host_dtype_to_f32(uint16_t v, s4x_kv_v1_dtype_t dt) {
    return (dt == S4X_KV_DTYPE_BF16) ? host_bf16_to_f32(v) : s4x_kv_f16_to_f32(v);
}

struct DevicePool {
    s4x_kv_v1_pool_t desc{};
    size_t kq_bytes = 0, kmu_bytes = 0, krms_bytes = 0, vq_bytes = 0, vrms_bytes = 0;

    void alloc(int32_t num_pages, int32_t num_kv_heads, int32_t head_dim) {
        free_all();
        int32_t rot_v = s4x_kv_v1_rot_v_for_dim(head_dim);
        size_t ph = static_cast<size_t>(num_pages) * static_cast<size_t>(num_kv_heads);
        kq_bytes   = ph * static_cast<size_t>(head_dim) * 32u;
        kmu_bytes  = ph * static_cast<size_t>(head_dim) * sizeof(uint16_t);
        krms_bytes = ph * static_cast<size_t>(head_dim) * sizeof(uint16_t);
        vq_bytes   = ph * 64u * static_cast<size_t>(head_dim / 2);
        vrms_bytes = ph * 64u * static_cast<size_t>(head_dim / rot_v) * sizeof(uint16_t);

        HIP_CHECK(hipMalloc(&desc.k_q,   kq_bytes));
        HIP_CHECK(hipMalloc(&desc.k_mu,  kmu_bytes));
        HIP_CHECK(hipMalloc(&desc.k_rms, krms_bytes));
        HIP_CHECK(hipMalloc(&desc.v_q,   vq_bytes));
        HIP_CHECK(hipMalloc(&desc.v_rms, vrms_bytes));
        HIP_CHECK(hipMemset(desc.k_q,   0, kq_bytes));
        HIP_CHECK(hipMemset(desc.k_mu,  0, kmu_bytes));
        HIP_CHECK(hipMemset(desc.k_rms, 0, krms_bytes));
        HIP_CHECK(hipMemset(desc.v_q,   0, vq_bytes));
        HIP_CHECK(hipMemset(desc.v_rms, 0, vrms_bytes));

        desc.num_pages    = num_pages;
        desc.num_kv_heads = num_kv_heads;
        desc.head_dim     = head_dim;
        desc.rot_v        = rot_v;
    }

    void free_all() {
        if (desc.k_q)   HIP_CHECK(hipFree(desc.k_q));
        if (desc.k_mu)  HIP_CHECK(hipFree(desc.k_mu));
        if (desc.k_rms) HIP_CHECK(hipFree(desc.k_rms));
        if (desc.v_q)   HIP_CHECK(hipFree(desc.v_q));
        if (desc.v_rms) HIP_CHECK(hipFree(desc.v_rms));
        desc = {};
    }

    ~DevicePool() { free_all(); }
};

// ============================================================================
// Optimized Fair BF16 Paged Decode Baseline (Split-K FlashDecoding, GQA G=4)
// ============================================================================

static constexpr float kBenchLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float b_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t b_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

__device__ __forceinline__ float b_wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

/*
 * Fair BF16 Paged Decode Stage 1:
 *   - Layout: k_cache / v_cache [num_pages, num_kv_heads, 64, 128] BF16
 *   - 4 Wave32s (128 threads) per block, GQA G_BLK = 4 Q-heads share each BF16 KV page load!
 *   - Vectorized uint2 (4x BF16 = 8 B) coalesced loads per lane -> 256 B per wave per token!
 */
__global__ __launch_bounds__(128, 4)
void bf16_paged_decode_stage1_d128_g4_kernel(
    const uint16_t *__restrict__ d_q,
    const uint16_t *__restrict__ d_k_cache,
    const uint16_t *__restrict__ d_v_cache,
    const int32_t  *__restrict__ d_block_tables,
    int32_t max_pages_per_seq,
    const int32_t  *__restrict__ d_num_pages,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t num_splits,
    float sm_scale,
    float *__restrict__ d_workspace
) {
    constexpr int kD = 128;
    constexpr int kG = 4;
    constexpr int kNW = 4;

    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_head   = static_cast<int32_t>(blockIdx.y);
    const int32_t batch_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t q_head_base = kv_head * kG;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red_m[kNW];
    __shared__ float s_red_l[kNW];
    __shared__ float s_red_acc[kNW * kD];

    /* Each lane loads its 4 Q elements for all 4 GQA heads directly into registers */
    float q_reg[kG][4];
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        const size_t q_off = (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads)
                            + static_cast<size_t>(q_head_base + g)) * kD + lane * 4;
        uint2 raw = *reinterpret_cast<const uint2 *>(d_q + q_off);
        q_reg[g][0] = b_bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        q_reg[g][1] = b_bf16_to_f32(static_cast<uint16_t>(raw.x >> 16));
        q_reg[g][2] = b_bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        q_reg[g][3] = b_bf16_to_f32(static_cast<uint16_t>(raw.y >> 16));
    }

    float m_run[kG];
    float l_run[kG];
    float acc[kG][4];
    #pragma unroll
    for (int g = 0; g < kG; ++g) {
        m_run[g] = -1e30f;
        l_run[g] = 0.0f;
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    }

    const int32_t n_pages = d_num_pages[batch_idx];
    const int32_t pages_per_split = (n_pages + num_splits - 1) / num_splits;
    const int32_t p_start = split_idx * pages_per_split;
    int32_t p_end = p_start + pages_per_split;
    if (p_end > n_pages) p_end = n_pages;

    const int32_t *bt_row = d_block_tables + static_cast<size_t>(batch_idx) * static_cast<size_t>(max_pages_per_seq);

    for (int32_t pi = p_start + wave; pi < p_end; pi += kNW) {
        const int32_t pid = bt_row[pi];
        const size_t page_base = (static_cast<size_t>(pid) * static_cast<size_t>(num_kv_heads)
                                + static_cast<size_t>(kv_head)) * 64u * kD;
        const uint16_t *k_page = d_k_cache + page_base;
        const uint16_t *v_page = d_v_cache + page_base;

        for (int t = 0; t < 64; ++t) {
            const uint2 kraw = *reinterpret_cast<const uint2 *>(k_page + t * kD + lane * 4);
            const float k0 = b_bf16_to_f32(static_cast<uint16_t>(kraw.x & 0xFFFFu));
            const float k1 = b_bf16_to_f32(static_cast<uint16_t>(kraw.x >> 16));
            const float k2 = b_bf16_to_f32(static_cast<uint16_t>(kraw.y & 0xFFFFu));
            const float k3 = b_bf16_to_f32(static_cast<uint16_t>(kraw.y >> 16));

            const uint2 vraw = *reinterpret_cast<const uint2 *>(v_page + t * kD + lane * 4);
            const float v0 = b_bf16_to_f32(static_cast<uint16_t>(vraw.x & 0xFFFFu));
            const float v1 = b_bf16_to_f32(static_cast<uint16_t>(vraw.x >> 16));
            const float v2 = b_bf16_to_f32(static_cast<uint16_t>(vraw.y & 0xFFFFu));
            const float v3 = b_bf16_to_f32(static_cast<uint16_t>(vraw.y >> 16));

            #pragma unroll
            for (int g = 0; g < kG; ++g) {
                float dot = q_reg[g][0] * k0 + q_reg[g][1] * k1 + q_reg[g][2] * k2 + q_reg[g][3] * k3;
                float sc = b_wave32_sum(dot) * sm_scale;
                float m_new = fmaxf(m_run[g], sc);
                float alpha = (l_run[g] > 0.0f) ? exp2f((m_run[g] - m_new) * kBenchLog2E) : 0.0f;
                float p     = exp2f((sc - m_new) * kBenchLog2E);
                l_run[g] = l_run[g] * alpha + p;
                m_run[g] = m_new;
                acc[g][0] = fmaf(p, v0, acc[g][0] * alpha);
                acc[g][1] = fmaf(p, v1, acc[g][1] * alpha);
                acc[g][2] = fmaf(p, v2, acc[g][2] * alpha);
                acc[g][3] = fmaf(p, v3, acc[g][3] * alpha);
            }
        }
    }

    const size_t split_elems = kD + 2;
    for (int g = 0; g < kG; ++g) {
        const int32_t qh = q_head_base + g;
        if (lane == 0) {
            s_red_m[wave] = m_run[g];
            s_red_l[wave] = l_run[g];
        }
        s_red_acc[wave * kD + lane * 4 + 0] = acc[g][0];
        s_red_acc[wave * kD + lane * 4 + 1] = acc[g][1];
        s_red_acc[wave * kD + lane * 4 + 2] = acc[g][2];
        s_red_acc[wave * kD + lane * 4 + 3] = acc[g][3];
        __syncthreads();

        if (wave == 0) {
            float m0 = s_red_m[0], l0 = s_red_l[0];
            float m1 = s_red_m[1], l1 = s_red_l[1];
            float m2 = s_red_m[2], l2 = s_red_l[2];
            float m3 = s_red_m[3], l3 = s_red_l[3];
            float m_max = -1e30f;
            if (l0 > 0.0f) m_max = fmaxf(m_max, m0);
            if (l1 > 0.0f) m_max = fmaxf(m_max, m1);
            if (l2 > 0.0f) m_max = fmaxf(m_max, m2);
            if (l3 > 0.0f) m_max = fmaxf(m_max, m3);

            float w0 = (l0 > 0.0f) ? exp2f((m0 - m_max) * kBenchLog2E) : 0.0f;
            float w1 = (l1 > 0.0f) ? exp2f((m1 - m_max) * kBenchLog2E) : 0.0f;
            float w2 = (l2 > 0.0f) ? exp2f((m2 - m_max) * kBenchLog2E) : 0.0f;
            float w3 = (l3 > 0.0f) ? exp2f((m3 - m_max) * kBenchLog2E) : 0.0f;
            float l_tot = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3;

            const size_t ws_base =
                ((static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(qh))
                 * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) * split_elems;
            if (lane == 0) {
                d_workspace[ws_base + 0] = m_max;
                d_workspace[ws_base + 1] = l_tot;
            }
            for (int d = lane; d < kD; d += 32) {
                d_workspace[ws_base + 2 + d] =
                    w0 * s_red_acc[0 * kD + d] + w1 * s_red_acc[1 * kD + d] +
                    w2 * s_red_acc[2 * kD + d] + w3 * s_red_acc[3 * kD + d];
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(32, 8)
void bf16_paged_decode_stage2_d128_kernel(
    const float *__restrict__ d_workspace,
    int32_t num_splits,
    uint16_t *__restrict__ d_out,
    int32_t num_q_heads
) {
    constexpr int kD = 128;
    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t b  = static_cast<int32_t>(blockIdx.y);
    const int lane   = static_cast<int>(threadIdx.x);

    const size_t split_elems = kD + 2;
    const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(qh))
                      * static_cast<size_t>(num_splits) * split_elems;

    float m_max = -1e30f;
    for (int32_t s = 0; s < num_splits; ++s) {
        const float *ws = d_workspace + base + static_cast<size_t>(s) * split_elems;
        if (ws[1] > 0.0f) m_max = fmaxf(m_max, ws[0]);
    }
    float l_tot = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int32_t s = 0; s < num_splits; ++s) {
        const float *ws = d_workspace + base + static_cast<size_t>(s) * split_elems;
        if (ws[1] > 0.0f) {
            float w = exp2f((ws[0] - m_max) * kBenchLog2E);
            l_tot += w * ws[1];
            const float *wa = ws + 2;
            a0 = fmaf(w, wa[lane * 4 + 0], a0);
            a1 = fmaf(w, wa[lane * 4 + 1], a1);
            a2 = fmaf(w, wa[lane * 4 + 2], a2);
            a3 = fmaf(w, wa[lane * 4 + 3], a3);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint2 pack;
    pack.x = static_cast<uint32_t>(b_f32_to_bf16(a0 * inv_l))
           | (static_cast<uint32_t>(b_f32_to_bf16(a1 * inv_l)) << 16);
    pack.y = static_cast<uint32_t>(b_f32_to_bf16(a2 * inv_l))
           | (static_cast<uint32_t>(b_f32_to_bf16(a3 * inv_l)) << 16);
    uint16_t *out_ptr = d_out + (static_cast<size_t>(b) * static_cast<size_t>(num_q_heads)
                               + static_cast<size_t>(qh)) * kD;
    *reinterpret_cast<uint2 *>(out_ptr + lane * 4) = pack;
}

static void launch_bf16_baseline_d128(
    const uint16_t *d_q,
    const uint16_t *d_k_cache,
    const uint16_t *d_v_cache,
    const int32_t *d_block_tables,
    int32_t max_pages_per_seq,
    const int32_t *d_num_pages,
    uint16_t *d_out,
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    float sm_scale,
    float *d_workspace,
    hipStream_t stream
) {
    int32_t base_blocks = batch_size * num_kv_heads;
    int32_t splits = (256 + base_blocks - 1) / base_blocks;
    int32_t max_useful = max_pages_per_seq / 4;
    if (max_useful < 1) max_useful = 1;
    if (splits > max_useful) splits = max_useful;
    if (splits > 64) splits = 64;
    if (splits < 1) splits = 1;

    dim3 g1(static_cast<unsigned>(splits), static_cast<unsigned>(num_kv_heads), static_cast<unsigned>(batch_size));
    dim3 b1(128u, 1u, 1u);
    hipLaunchKernelGGL(bf16_paged_decode_stage1_d128_g4_kernel, g1, b1, 0, stream,
        d_q, d_k_cache, d_v_cache, d_block_tables, max_pages_per_seq, d_num_pages,
        num_q_heads, num_kv_heads, splits, sm_scale, d_workspace);
    HIP_CHECK(hipGetLastError());

    dim3 g2(static_cast<unsigned>(num_q_heads), static_cast<unsigned>(batch_size), 1u);
    dim3 b2(32u, 1u, 1u);
    hipLaunchKernelGGL(bf16_paged_decode_stage2_d128_kernel, g2, b2, 0, stream,
        d_workspace, splits, d_out, num_q_heads);
    HIP_CHECK(hipGetLastError());
}

// ============================================================================
// Verification Suite (--verify)
// ============================================================================

struct VerifyStats {
    int seal_passed = 0;
    int seal_total  = 0;
    int decode_passed = 0;
    int decode_total  = 0;
    int neg_passed = 0;
    int neg_total  = 0;
    double worst_decode_err = 0.0;
};

static bool verify_seal_case(
    int32_t head_dim,
    int32_t num_kv_heads,
    int32_t num_seal_pages,
    int32_t pool_pages,
    bool scatter_ids,
    s4x_kv_v1_dtype_t dtype,
    uint64_t seed
) {
    Rng rng(seed);
    const size_t elem_per_page_head = 64u * static_cast<size_t>(head_dim);
    const size_t total_elems = static_cast<size_t>(num_seal_pages) * static_cast<size_t>(num_kv_heads) * elem_per_page_head;

    std::vector<uint16_t> h_k_in(total_elems), h_v_in(total_elems);
    std::vector<float>    h_k_f32(total_elems), h_v_f32(total_elems);

    /* Mix realistic channel DC biases + outlier channels + near-zero page edge case */
    std::vector<float> ch_bias(static_cast<size_t>(head_dim));
    for (int32_t d = 0; d < head_dim; ++d) {
        ch_bias[d] = (d % 17 == 0) ? rng.uniform(-6.0f, 6.0f) : rng.uniform(-0.8f, 0.8f);
    }
    for (int32_t p = 0; p < num_seal_pages; ++p) {
        for (int32_t h = 0; h < num_kv_heads; ++h) {
            bool zero_case = (p == num_seal_pages - 1 && h == num_kv_heads - 1 && num_seal_pages > 1);
            size_t base = (static_cast<size_t>(p) * num_kv_heads + h) * elem_per_page_head;
            for (int t = 0; t < 64; ++t) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    float kv = zero_case ? 0.0f : (ch_bias[d] + 0.75f * rng.normal());
                    float vv = zero_case ? 0.0f : (0.65f * rng.normal());
                    uint16_t kq = host_f32_to_dtype(kv, dtype);
                    uint16_t vq = host_f32_to_dtype(vv, dtype);
                    h_k_in[base + t * head_dim + d]  = kq;
                    h_v_in[base + t * head_dim + d]  = vq;
                    h_k_f32[base + t * head_dim + d] = host_dtype_to_f32(kq, dtype);
                    h_v_f32[base + t * head_dim + d] = host_dtype_to_f32(vq, dtype);
                }
            }
        }
    }

    std::vector<int32_t> h_dst_ids;
    if (scatter_ids) {
        h_dst_ids.resize(static_cast<size_t>(num_seal_pages));
        for (int32_t p = 0; p < num_seal_pages; ++p) {
            h_dst_ids[p] = (pool_pages - 1) - (p * 3) % pool_pages;
        }
        /* Ensure unique IDs */
        std::vector<int32_t> perm(static_cast<size_t>(pool_pages));
        for (int32_t i = 0; i < pool_pages; ++i) perm[i] = i;
        for (int32_t i = pool_pages - 1; i > 0; --i) {
            int32_t j = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }
        for (int32_t p = 0; p < num_seal_pages; ++p) h_dst_ids[p] = perm[p];
    }

    DevicePool dpool;
    dpool.alloc(pool_pages, num_kv_heads, head_dim);

    uint16_t *d_k = nullptr, *d_v = nullptr;
    int32_t *d_ids = nullptr;
    HIP_CHECK(hipMalloc(&d_k, total_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_v, total_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(d_k, h_k_in.data(), total_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v, h_v_in.data(), total_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    if (scatter_ids) {
        HIP_CHECK(hipMalloc(&d_ids, static_cast<size_t>(num_seal_pages) * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_ids, h_dst_ids.data(), static_cast<size_t>(num_seal_pages) * sizeof(int32_t), hipMemcpyHostToDevice));
    }

    HIP_CHECK(s4x_kv_v1_gfx1200_seal_page64(
        d_k, d_v, d_ids, &dpool.desc, num_seal_pages, dtype, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint8_t>  gpu_kq(dpool.kq_bytes);
    std::vector<uint16_t> gpu_kmu(dpool.kmu_bytes / 2);
    std::vector<uint16_t> gpu_krms(dpool.krms_bytes / 2);
    std::vector<uint8_t>  gpu_vq(dpool.vq_bytes);
    std::vector<uint16_t> gpu_vrms(dpool.vrms_bytes / 2);

    HIP_CHECK(hipMemcpy(gpu_kq.data(),   dpool.desc.k_q,   dpool.kq_bytes,   hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_kmu.data(),  dpool.desc.k_mu,  dpool.kmu_bytes,  hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_krms.data(), dpool.desc.k_rms, dpool.krms_bytes, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_vq.data(),   dpool.desc.v_q,   dpool.vq_bytes,   hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(gpu_vrms.data(), dpool.desc.v_rms, dpool.vrms_bytes, hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_k));
    HIP_CHECK(hipFree(d_v));
    if (d_ids) HIP_CHECK(hipFree(d_ids));

    int32_t rot_v = s4x_kv_v1_rot_v_for_dim(head_dim);
    int32_t n_groups = head_dim / rot_v;
    std::vector<uint8_t>  ref_kq(static_cast<size_t>(head_dim) * 32u);
    std::vector<uint16_t> ref_kmu(static_cast<size_t>(head_dim));
    std::vector<uint16_t> ref_krms(static_cast<size_t>(head_dim));
    std::vector<uint8_t>  ref_vq(64u * static_cast<size_t>(head_dim / 2));
    std::vector<uint16_t> ref_vrms(64u * static_cast<size_t>(n_groups));

    size_t mismatch_kq = 0, mismatch_kmu = 0, mismatch_krms = 0, mismatch_vq = 0, mismatch_vrms = 0;

    for (int32_t p = 0; p < num_seal_pages; ++p) {
        int32_t pid = scatter_ids ? h_dst_ids[p] : p;
        for (int32_t h = 0; h < num_kv_heads; ++h) {
            size_t src_base = (static_cast<size_t>(p) * num_kv_heads + h) * elem_per_page_head;
            int rc = s4x_kv_v1_ref_seal_page64(
                h_k_f32.data() + src_base, h_v_f32.data() + src_base, head_dim,
                ref_kq.data(), ref_kmu.data(), ref_krms.data(), ref_vq.data(), ref_vrms.data());
            if (rc != S4X_KV_OK) return false;

            size_t hb = static_cast<size_t>(pid) * num_kv_heads + h;
            const uint8_t  *gkq   = gpu_kq.data()   + hb * static_cast<size_t>(head_dim) * 32u;
            const uint16_t *gkmu  = gpu_kmu.data()  + hb * static_cast<size_t>(head_dim);
            const uint16_t *gkrms = gpu_krms.data() + hb * static_cast<size_t>(head_dim);
            const uint8_t  *gvq   = gpu_vq.data()   + hb * 64u * static_cast<size_t>(head_dim / 2);
            const uint16_t *gvrms = gpu_vrms.data() + hb * 64u * static_cast<size_t>(n_groups);

            for (size_t i = 0; i < ref_kq.size();   ++i) if (gkq[i]   != ref_kq[i])   mismatch_kq++;
            for (size_t i = 0; i < ref_kmu.size();  ++i) if (gkmu[i]  != ref_kmu[i])  mismatch_kmu++;
            for (size_t i = 0; i < ref_krms.size(); ++i) if (gkrms[i] != ref_krms[i]) mismatch_krms++;
            for (size_t i = 0; i < ref_vq.size();   ++i) if (gvq[i]   != ref_vq[i])   mismatch_vq++;
            for (size_t i = 0; i < ref_vrms.size(); ++i) if (gvrms[i] != ref_vrms[i]) mismatch_vrms++;
        }
    }

    size_t total_mm = mismatch_kq + mismatch_kmu + mismatch_krms + mismatch_vq + mismatch_vrms;
    printf("  [SEAL] D=%-3d Hkv=%d pages=%-2d scatter=%d dt=%-4s : %s (mm: kq=%zu kmu=%zu krms=%zu vq=%zu vrms=%zu)\n",
           head_dim, num_kv_heads, num_seal_pages, scatter_ids ? 1 : 0,
           dtype == S4X_KV_DTYPE_BF16 ? "BF16" : "FP16",
           total_mm == 0 ? "PASS (0-bit mismatch)" : "FAIL",
           mismatch_kq, mismatch_kmu, mismatch_krms, mismatch_vq, mismatch_vrms);
    return total_mm == 0;
}

static bool verify_decode_case(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_pages,
    int32_t max_tail,
    int32_t v_skip_unrot,
    s4x_kv_v1_dtype_t dtype,
    bool use_workspace,
    uint64_t seed,
    double &worst_err_out
) {
    Rng rng(seed);
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const int32_t pool_pages = std::max(1, max_pages + 4);
    const int32_t rot_v = s4x_kv_v1_rot_v_for_dim(head_dim);
    const int32_t n_groups = head_dim / rot_v;

    /* Seal random pages into host pool and upload to device */
    size_t ph = static_cast<size_t>(pool_pages) * static_cast<size_t>(num_kv_heads);
    std::vector<uint8_t>  h_kq(ph * static_cast<size_t>(head_dim) * 32u);
    std::vector<uint16_t> h_kmu(ph * static_cast<size_t>(head_dim));
    std::vector<uint16_t> h_krms(ph * static_cast<size_t>(head_dim));
    std::vector<uint8_t>  h_vq(ph * 64u * static_cast<size_t>(head_dim / 2));
    std::vector<uint16_t> h_vrms(ph * 64u * static_cast<size_t>(n_groups));

    std::vector<float> tmp_k(64u * static_cast<size_t>(head_dim));
    std::vector<float> tmp_v(64u * static_cast<size_t>(head_dim));
    for (int32_t p = 0; p < pool_pages; ++p) {
        for (int32_t h = 0; h < num_kv_heads; ++h) {
            for (int t = 0; t < 64; ++t) {
                for (int32_t d = 0; d < head_dim; ++d) {
                    tmp_k[t * head_dim + d] = ((d % 11 == 0) ? 2.5f : 0.0f) + 0.6f * rng.normal();
                    tmp_v[t * head_dim + d] = 0.5f * rng.normal();
                }
            }
            size_t hb = static_cast<size_t>(p) * num_kv_heads + h;
            s4x_kv_v1_ref_seal_page64(
                tmp_k.data(), tmp_v.data(), head_dim,
                h_kq.data()   + hb * static_cast<size_t>(head_dim) * 32u,
                h_kmu.data()  + hb * static_cast<size_t>(head_dim),
                h_krms.data() + hb * static_cast<size_t>(head_dim),
                h_vq.data()   + hb * 64u * static_cast<size_t>(head_dim / 2),
                h_vrms.data() + hb * 64u * static_cast<size_t>(n_groups));
        }
    }

    s4x_kv_v1_pool_t h_pool{};
    h_pool.k_q = h_kq.data();
    h_pool.k_mu = h_kmu.data();
    h_pool.k_rms = h_krms.data();
    h_pool.v_q = h_vq.data();
    h_pool.v_rms = h_vrms.data();
    h_pool.num_pages = pool_pages;
    h_pool.num_kv_heads = num_kv_heads;
    h_pool.head_dim = head_dim;
    h_pool.rot_v = rot_v;

    DevicePool dpool;
    dpool.alloc(pool_pages, num_kv_heads, head_dim);
    HIP_CHECK(hipMemcpy(dpool.desc.k_q,   h_kq.data(),   dpool.kq_bytes,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dpool.desc.k_mu,  h_kmu.data(),  dpool.kmu_bytes,  hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dpool.desc.k_rms, h_krms.data(), dpool.krms_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dpool.desc.v_q,   h_vq.data(),   dpool.vq_bytes,   hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dpool.desc.v_rms, h_vrms.data(), dpool.vrms_bytes, hipMemcpyHostToDevice));

    /* Queries */
    size_t q_elems = static_cast<size_t>(batch_size) * num_q_heads * head_dim;
    std::vector<uint16_t> h_q(q_elems);
    std::vector<float>    h_q_f32(q_elems);
    for (size_t i = 0; i < q_elems; ++i) {
        h_q[i]     = host_f32_to_dtype(0.7f * rng.normal(), dtype);
        h_q_f32[i] = host_dtype_to_f32(h_q[i], dtype);
    }

    /* Block tables & variable per-seq lengths */
    std::vector<int32_t> h_bt(static_cast<size_t>(batch_size) * static_cast<size_t>(std::max(1, max_pages)), 0);
    std::vector<int32_t> h_np(static_cast<size_t>(batch_size), 0);
    for (int32_t b = 0; b < batch_size; ++b) {
        if (max_pages == 0) {
            h_np[b] = 0;
        } else {
            h_np[b] = (b == 0) ? max_pages : std::max(1, max_pages - b * (max_pages / std::max(2, batch_size)));
            for (int32_t p = 0; p < max_pages; ++p) {
                h_bt[b * max_pages + p] = static_cast<int32_t>(rng.next_u64() % static_cast<uint64_t>(pool_pages));
            }
        }
    }

    /* Optional tail K/V */
    size_t tail_elems = static_cast<size_t>(batch_size) * num_kv_heads * static_cast<size_t>(max_tail) * head_dim;
    std::vector<uint16_t> h_kt(tail_elems), h_vt(tail_elems);
    std::vector<float>    h_kt_f32(tail_elems), h_vt_f32(tail_elems);
    std::vector<int32_t>  h_nt(static_cast<size_t>(batch_size), 0);
    for (int32_t b = 0; b < batch_size; ++b) {
        h_nt[b] = (max_tail == 0) ? 0 : ((b == 0) ? max_tail : std::max(1, max_tail - b * 3));
    }
    for (size_t i = 0; i < tail_elems; ++i) {
        h_kt[i]     = host_f32_to_dtype(0.6f * rng.normal(), dtype);
        h_vt[i]     = host_f32_to_dtype(0.5f * rng.normal(), dtype);
        h_kt_f32[i] = host_dtype_to_f32(h_kt[i], dtype);
        h_vt_f32[i] = host_dtype_to_f32(h_vt[i], dtype);
    }

    /* Device allocations */
    uint16_t *d_q = nullptr, *d_out = nullptr, *d_kt = nullptr, *d_vt = nullptr;
    int32_t *d_bt = nullptr, *d_np = nullptr, *d_nt = nullptr;
    void *d_ws = nullptr;
    size_t ws_bytes = 0;

    HIP_CHECK(hipMalloc(&d_q,   q_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_out, q_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_out, 0xAA, q_elems * sizeof(uint16_t)));

    if (max_pages > 0) {
        HIP_CHECK(hipMalloc(&d_bt, static_cast<size_t>(batch_size) * max_pages * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_np, static_cast<size_t>(batch_size) * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_bt, h_bt.data(), static_cast<size_t>(batch_size) * max_pages * sizeof(int32_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_np, h_np.data(), static_cast<size_t>(batch_size) * sizeof(int32_t), hipMemcpyHostToDevice));
    }
    if (max_tail > 0) {
        HIP_CHECK(hipMalloc(&d_kt, tail_elems * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_vt, tail_elems * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_nt, static_cast<size_t>(batch_size) * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_kt, h_kt.data(), tail_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_vt, h_vt.data(), tail_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_nt, h_nt.data(), static_cast<size_t>(batch_size) * sizeof(int32_t), hipMemcpyHostToDevice));
    }
    if (use_workspace) {
        ws_bytes = s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(batch_size, num_q_heads, head_dim, max_pages);
        if (ws_bytes > 0) HIP_CHECK(hipMalloc(&d_ws, ws_bytes));
    }

    HIP_CHECK(s4x_kv_v1_gfx1200_paged_decode(
        d_q, &dpool.desc,
        d_bt, max_pages, d_np,
        d_kt, d_vt, max_tail, d_nt,
        d_out,
        batch_size, num_q_heads, num_kv_heads, head_dim,
        sm_scale, v_skip_unrot, dtype,
        d_ws, ws_bytes, nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> h_out(q_elems);
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, q_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));

    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_out));
    if (d_bt) HIP_CHECK(hipFree(d_bt));
    if (d_np) HIP_CHECK(hipFree(d_np));
    if (d_kt) HIP_CHECK(hipFree(d_kt));
    if (d_vt) HIP_CHECK(hipFree(d_vt));
    if (d_nt) HIP_CHECK(hipFree(d_nt));
    if (d_ws) HIP_CHECK(hipFree(d_ws));

    /* Compare every (b, qh, d) against exact FP64 reference */
    const int32_t gqa = num_q_heads / num_kv_heads;
    std::vector<float> ref_out(static_cast<size_t>(head_dim));
    double max_abs_err = 0.0;
    for (int32_t b = 0; b < batch_size; ++b) {
        for (int32_t qh = 0; qh < num_q_heads; ++qh) {
            int32_t kvh = qh / gqa;
            const float *q_ptr = h_q_f32.data() + (static_cast<size_t>(b) * num_q_heads + qh) * head_dim;
            const int32_t *pids = (max_pages > 0) ? (h_bt.data() + static_cast<size_t>(b) * max_pages) : nullptr;
            const float *kt_ptr = (max_tail > 0) ? (h_kt_f32.data() + (static_cast<size_t>(b) * num_kv_heads + kvh) * max_tail * head_dim) : nullptr;
            const float *vt_ptr = (max_tail > 0) ? (h_vt_f32.data() + (static_cast<size_t>(b) * num_kv_heads + kvh) * max_tail * head_dim) : nullptr;

            int rc = s4x_kv_v1_ref_paged_decode_head(
                q_ptr, &h_pool, kvh, pids, h_np[b], kt_ptr, vt_ptr, h_nt[b],
                sm_scale, v_skip_unrot, ref_out.data());
            if (rc != S4X_KV_OK) return false;

            const uint16_t *gpu_ptr = h_out.data() + (static_cast<size_t>(b) * num_q_heads + qh) * head_dim;
            for (int32_t d = 0; d < head_dim; ++d) {
                /* Compare GPU output (quantized to dtype) against FP64 oracle (also note BF16 has 7-bit mantissa ~0.004 at magnitude 1,
                 * so we check against raw ref_out and enforce < 2e-3 for FP16/BF16 as required by gate!) */
                float gv = host_dtype_to_f32(gpu_ptr[d], dtype);
                double err = fabs(static_cast<double>(gv) - static_cast<double>(ref_out[d]));
                if (err > max_abs_err) max_abs_err = err;
            }
        }
    }

    if (max_abs_err > worst_err_out) worst_err_out = max_abs_err;
    /* Note: BF16 output rounding itself has 1/2 ULP = 2^-8 * |y| (~0.00195 at |y|=0.5, well under 2e-3 for unit-variance V) */
    bool ok = (max_abs_err < 2e-3);
    printf("  [DECODE] bs=%d Hq=%-2d Hkv=%d (G=%d) D=%-3d P=%-3d tail=%-3d skip=%d dt=%-4s ws=%d : %s (max_err=%.6f)\n",
           batch_size, num_q_heads, num_kv_heads, gqa, head_dim, max_pages, max_tail,
           v_skip_unrot, dtype == S4X_KV_DTYPE_BF16 ? "BF16" : "FP16",
           use_workspace ? 1 : 0, ok ? "PASS" : "FAIL", max_abs_err);
    return ok;
}

static bool run_negative_validation_tests(int &passed, int &total) {
    DevicePool dpool;
    dpool.alloc(4, 2, 128);
    void *dummy = nullptr;
    HIP_CHECK(hipMalloc(&dummy, 1024));

    auto check_invalid = [&](const char *label, hipError_t got) {
        total++;
        bool ok = (got == hipErrorInvalidValue);
        if (ok) passed++;
        printf("  [NEG] %-44s : %s (got=%d)\n", label, ok ? "PASS" : "FAIL", static_cast<int>(got));
    };

    /* seal_page64 negative tests */
    check_invalid("seal: NULL pool",
        s4x_kv_v1_gfx1200_seal_page64(dummy, dummy, nullptr, nullptr, 1, S4X_KV_DTYPE_F16, nullptr));
    check_invalid("seal: NULL d_k_in",
        s4x_kv_v1_gfx1200_seal_page64(nullptr, dummy, nullptr, &dpool.desc, 1, S4X_KV_DTYPE_F16, nullptr));
    check_invalid("seal: negative num_seal_pages",
        s4x_kv_v1_gfx1200_seal_page64(dummy, dummy, nullptr, &dpool.desc, -1, S4X_KV_DTYPE_F16, nullptr));
    check_invalid("seal: num_seal_pages > pool->num_pages",
        s4x_kv_v1_gfx1200_seal_page64(dummy, dummy, nullptr, &dpool.desc, 5, S4X_KV_DTYPE_F16, nullptr));
    check_invalid("seal: invalid dtype",
        s4x_kv_v1_gfx1200_seal_page64(dummy, dummy, nullptr, &dpool.desc, 1, static_cast<s4x_kv_v1_dtype_t>(99), nullptr));
    {
        s4x_kv_v1_pool_t bad = dpool.desc;
        bad.head_dim = 96;
        check_invalid("seal: unsupported head_dim=96",
            s4x_kv_v1_gfx1200_seal_page64(dummy, dummy, nullptr, &bad, 1, S4X_KV_DTYPE_F16, nullptr));
    }
    {
        s4x_kv_v1_pool_t bad = dpool.desc;
        bad.rot_v = 64; /* mismatch for D=128 */
        check_invalid("seal: mismatched pool->rot_v",
            s4x_kv_v1_gfx1200_seal_page64(dummy, dummy, nullptr, &bad, 1, S4X_KV_DTYPE_F16, nullptr));
    }

    /* paged_decode negative tests */
    int32_t *d_i32 = reinterpret_cast<int32_t *>(dummy);
    check_invalid("decode: NULL d_q",
        s4x_kv_v1_gfx1200_paged_decode(nullptr, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 1, 4, 2, 128, 0.1f, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: NULL d_out",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            nullptr, 1, 4, 2, 128, 0.1f, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: batch_size == 0",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 0, 4, 2, 128, 0.1f, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: num_q_heads % num_kv_heads != 0",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 1, 5, 2, 128, 0.1f, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: head_dim mismatch with pool",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 1, 4, 2, 64, 0.1f, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: sm_scale <= 0",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 1, 4, 2, 128, 0.0f, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: sm_scale == NaN",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 1, 4, 2, 128, NAN, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: v_skip_unrot == 2",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 1, 4, 2, 128, 0.1f, 2, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: max_pages > 0 with NULL block_tables",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, nullptr, 2, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 1, 4, 2, 128, 0.1f, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: max_tail > 0 with NULL k_tail",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, dummy, 4, d_i32,
            dummy, 1, 4, 2, 128, 0.1f, 0, S4X_KV_DTYPE_BF16, nullptr, 0, nullptr));
    check_invalid("decode: NULL workspace with nonzero bytes",
        s4x_kv_v1_gfx1200_paged_decode(dummy, &dpool.desc, d_i32, 1, d_i32, nullptr, nullptr, 0, nullptr,
            dummy, 1, 4, 2, 128, 0.1f, 0, S4X_KV_DTYPE_BF16, nullptr, 4096, nullptr));

    HIP_CHECK(hipFree(dummy));
    return passed == total;
}

static bool run_verify() {
    printf("=== S4X-KV v1 ROCm (gfx1200) Verification Suite ===\n");
    VerifyStats st{};

    printf("\n[1/3] seal_page64 bit-exactness vs s4x_kv_v1_ref_seal_page64:\n");
    const int32_t seal_dims[] = {64, 128, 256, 512};
    uint64_t seed = 10001;
    for (int32_t d : seal_dims) {
        for (int dt_i = 0; dt_i < 2; ++dt_i) {
            s4x_kv_v1_dtype_t dt = (dt_i == 0) ? S4X_KV_DTYPE_F16 : S4X_KV_DTYPE_BF16;
            bool scatter = (dt_i == 1);
            st.seal_total++;
            if (verify_seal_case(d, 4, 5, 12, scatter, dt, seed++)) st.seal_passed++;
        }
    }

    printf("\n[2/3] paged_decode accuracy (< 2e-3) vs FP64 oracle:\n");
    struct DecodeCase {
        int32_t bs, hq, hkv, d, pages, tail, skip;
        s4x_kv_v1_dtype_t dt;
        bool ws;
    };
    const DecodeCase cases[] = {
        /* D = 64 */
        {2,  4, 4,  64,   1,  0, 0, S4X_KV_DTYPE_F16,  true},
        {2,  8, 2,  64,  17, 13, 0, S4X_KV_DTYPE_BF16, true},
        {1, 16, 2,  64,  64,  4, 1, S4X_KV_DTYPE_F16,  true},
        {2,  8, 4,  64,  32,  0, 1, S4X_KV_DTYPE_BF16, false},
        /* D = 128 (primary LLM shape, GQA 1, 2, 4, 8; 1..256 pages; tail & no-tail; skip 0/1) */
        {2,  4, 4, 128,   1,  0, 0, S4X_KV_DTYPE_F16,  true},
        {2,  8, 4, 128,   4,  9, 0, S4X_KV_DTYPE_BF16, true},
        {2, 16, 4, 128,  33,  0, 0, S4X_KV_DTYPE_F16,  true},
        {2, 16, 4, 128,  33, 37, 0, S4X_KV_DTYPE_BF16, true},
        {1, 32, 8, 128, 256,  0, 0, S4X_KV_DTYPE_BF16, true},
        {1, 32, 8, 128, 256, 132, 0, S4X_KV_DTYPE_F16, true},
        {1, 32, 8, 128, 256,  0, 1, S4X_KV_DTYPE_BF16, true},
        {1, 32, 8, 128,  64, 17, 1, S4X_KV_DTYPE_F16,  true},
        {1, 16, 2, 128,  48,  5, 0, S4X_KV_DTYPE_BF16, true},  /* GQA = 8 */
        {2,  8, 2, 128,  16, 11, 1, S4X_KV_DTYPE_BF16, false}, /* zero-workspace fallback */
        /* Edge cases: 0 sealed pages + tail only; 0 sealed + 0 tail */
        {2,  8, 2, 128,   0, 19, 0, S4X_KV_DTYPE_F16,  false},
        {1,  8, 2, 128,   0, 19, 1, S4X_KV_DTYPE_BF16, false},
        {1,  8, 2, 128,   0,  0, 0, S4X_KV_DTYPE_BF16, false},
        /* D = 256 */
        {1,  8, 2, 256,  32,  0, 0, S4X_KV_DTYPE_F16,  true},
        {2,  8, 4, 256,  64, 15, 0, S4X_KV_DTYPE_BF16, true},
        {1, 16, 2, 256,  40,  7, 1, S4X_KV_DTYPE_F16,  true},
        {1,  4, 4, 256,  12,  0, 1, S4X_KV_DTYPE_BF16, false},
        /* D = 512 */
        {1,  4, 2, 512,  16,  5, 0, S4X_KV_DTYPE_F16,  true},
        {1,  4, 2, 512,  16,  5, 1, S4X_KV_DTYPE_BF16, true},
    };
    for (const auto &c : cases) {
        st.decode_total++;
        if (verify_decode_case(c.bs, c.hq, c.hkv, c.d, c.pages, c.tail, c.skip, c.dt, c.ws, seed++, st.worst_decode_err)) {
            st.decode_passed++;
        }
    }

    printf("\n[3/3] Negative input validation (hipErrorInvalidValue):\n");
    run_negative_validation_tests(st.neg_passed, st.neg_total);

    printf("\n=== VERIFY SUMMARY ===\n");
    printf("  seal_page64  : %d / %d PASS (strict 0-bit mismatch)\n", st.seal_passed, st.seal_total);
    printf("  paged_decode : %d / %d PASS (worst_max_abs_err = %.6f < 0.002000)\n",
           st.decode_passed, st.decode_total, st.worst_decode_err);
    printf("  neg_validate : %d / %d PASS\n", st.neg_passed, st.neg_total);

    return (st.seal_passed == st.seal_total) &&
           (st.decode_passed == st.decode_total) &&
           (st.neg_passed == st.neg_total);
}

// ============================================================================
// Real-Silicon Benchmark Suite (--bench)
// ============================================================================

static double time_us(int warmup, int iters, hipStream_t stream, void (*fn)(void *), void *ctx) {
    for (int i = 0; i < warmup; ++i) fn(ctx);
    HIP_CHECK(hipStreamSynchronize(stream));

    /* Take median of 5 trials to reject transient host/clock jitter */
    constexpr int kTrials = 5;
    double samples[kTrials];
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    for (int t = 0; t < kTrials; ++t) {
        HIP_CHECK(hipEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn(ctx);
        HIP_CHECK(hipEventRecord(ev1, stream));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        samples[t] = (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
    }
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    std::sort(samples, samples + kTrials);
    return samples[kTrials / 2];
}

struct DecodeBenchResult {
    int32_t bs;
    int32_t seq_len;
    int32_t num_pages;
    double s4x_us;
    double s4x_skip_us;
    double bf16_us;
    double s4x_gbps;
    double s4x_skip_gbps;
    double bf16_gbps;
    double speedup;
    double speedup_skip;
};

struct SealBenchResult {
    int32_t num_pages;
    double bf16_us;
    double fp16_us;
    double bf16_gbps;
    double fp16_gbps;
};

struct S4xCtx {
    const void *d_q;
    const s4x_kv_v1_pool_t *pool;
    const int32_t *d_bt;
    int32_t max_pages;
    const int32_t *d_np;
    void *d_out;
    int32_t bs, hq, hkv, d;
    float sm_scale;
    int32_t skip;
    void *d_ws;
    size_t ws_bytes;
    hipStream_t stream;
};

static void run_s4x_cb(void *p) {
    auto *c = reinterpret_cast<S4xCtx *>(p);
    HIP_CHECK(s4x_kv_v1_gfx1200_paged_decode(
        c->d_q, c->pool, c->d_bt, c->max_pages, c->d_np,
        nullptr, nullptr, 0, nullptr,
        c->d_out, c->bs, c->hq, c->hkv, c->d,
        c->sm_scale, c->skip, S4X_KV_DTYPE_BF16,
        c->d_ws, c->ws_bytes, c->stream));
}

struct Bf16Ctx {
    const uint16_t *d_q, *d_k, *d_v;
    const int32_t *d_bt, *d_np;
    int32_t max_pages, bs, hq, hkv;
    uint16_t *d_out;
    float sm_scale;
    float *d_ws;
    hipStream_t stream;
};

static void run_bf16_cb(void *p) {
    auto *c = reinterpret_cast<Bf16Ctx *>(p);
    launch_bf16_baseline_d128(
        c->d_q, c->d_k, c->d_v, c->d_bt, c->max_pages, c->d_np,
        c->d_out, c->bs, c->hq, c->hkv, c->sm_scale, c->d_ws, c->stream);
}

struct SealCtx {
    const void *d_k, *d_v;
    const s4x_kv_v1_pool_t *pool;
    int32_t num_pages;
    s4x_kv_v1_dtype_t dt;
    hipStream_t stream;
};

static void run_seal_cb(void *p) {
    auto *c = reinterpret_cast<SealCtx *>(p);
    HIP_CHECK(s4x_kv_v1_gfx1200_seal_page64(
        c->d_k, c->d_v, nullptr, c->pool, c->num_pages, c->dt, c->stream));
}

static void run_bench(const std::string &json_path) {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    const int compute_units = (prop.major >= 10) ? (prop.multiProcessorCount * 2) : prop.multiProcessorCount;
    printf("\n=== S4X-KV v1 ROCm (gfx1200) Real-Silicon Benchmark ===\n");
    printf("Device: %s (%s), WGPs=%d, CUs=%d, GlobalMem=%.2f GiB\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, compute_units,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    const int32_t Hq = 32, Hkv = 8, D = 128;
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(D));
    const int32_t bs_list[] = {1, 8};
    const int32_t T_list[]  = {2048, 8192, 16384, 32768};

    /* Max pool size: bs=8, T=32768 -> 8 * 512 = 4096 distinct pages!
     * Wait: 4096 pages * 8 heads * 32768 B (BF16) = 1.07 GiB — fits comfortably in 16 GiB RX 9060 XT! */
    const int32_t max_total_pages = 8 * (32768 / 64);

    DevicePool dpool;
    dpool.alloc(max_total_pages, Hkv, D);

    size_t bf16_kv_elems = static_cast<size_t>(max_total_pages) * Hkv * 64u * D;
    uint16_t *d_bf16_k = nullptr, *d_bf16_v = nullptr;
    HIP_CHECK(hipMalloc(&d_bf16_k, bf16_kv_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_bf16_v, bf16_kv_elems * sizeof(uint16_t)));

    /* Populate realistic BF16 KV cache (small deterministic pattern via memset/upload of 64-page tile) */
    {
        Rng rng(424242);
        size_t chunk_pages = 64;
        size_t chunk_elems = chunk_pages * Hkv * 64u * D;
        std::vector<uint16_t> h_k(chunk_elems), h_v(chunk_elems);
        for (size_t i = 0; i < chunk_elems; ++i) {
            h_k[i] = host_f32_to_bf16(0.5f * rng.normal());
            h_v[i] = host_f32_to_bf16(0.5f * rng.normal());
        }
        for (int32_t p0 = 0; p0 < max_total_pages; p0 += static_cast<int32_t>(chunk_pages)) {
            size_t off = static_cast<size_t>(p0) * Hkv * 64u * D;
            HIP_CHECK(hipMemcpy(d_bf16_k + off, h_k.data(), chunk_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_bf16_v + off, h_v.data(), chunk_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
        }
        /* Seal all pages using our own GPU seal_page64 kernel! */
        HIP_CHECK(s4x_kv_v1_gfx1200_seal_page64(
            d_bf16_k, d_bf16_v, nullptr, &dpool.desc, max_total_pages, S4X_KV_DTYPE_BF16, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
    }

    uint16_t *d_q = nullptr, *d_out_s4x = nullptr, *d_out_bf16 = nullptr;
    size_t max_q_elems = 8u * Hq * D;
    HIP_CHECK(hipMalloc(&d_q,        max_q_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_out_s4x,  max_q_elems * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_out_bf16, max_q_elems * sizeof(uint16_t)));
    {
        Rng rng(9999);
        std::vector<uint16_t> h_q(max_q_elems);
        for (size_t i = 0; i < max_q_elems; ++i) h_q[i] = host_f32_to_bf16(0.6f * rng.normal());
        HIP_CHECK(hipMemcpy(d_q, h_q.data(), max_q_elems * sizeof(uint16_t), hipMemcpyHostToDevice));
    }

    int32_t *d_bt = nullptr, *d_np = nullptr;
    HIP_CHECK(hipMalloc(&d_bt, static_cast<size_t>(max_total_pages) * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_np, 8u * sizeof(int32_t)));

    size_t ws_bytes = s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(8, Hq, D, 32768 / 64);
    void *d_ws = nullptr;
    HIP_CHECK(hipMalloc(&d_ws, ws_bytes));

    printf("\n--- Paged Decode (Hq=32, Hkv=8, D=128, BF16 Q/Out, Distinct Non-Overlapping Pages) ---\n");
    printf("%-4s %-7s %-6s | %9s %9s | %9s %9s | %9s %9s | %7s %7s\n",
           "bs", "T", "pages", "S4X(us)", "S4X(GB/s)", "Skip(us)", "Skip(GB/s)",
           "BF16(us)", "BF16(GB/s)", "Spdup", "SkipSpd");

    std::vector<DecodeBenchResult> dec_results;
    for (int32_t bs : bs_list) {
        for (int32_t T : T_list) {
            int32_t n_pages = T / 64;
            std::vector<int32_t> h_bt(static_cast<size_t>(bs) * n_pages);
            std::vector<int32_t> h_np(static_cast<size_t>(bs), n_pages);
            /* Distinct pages per sequence so bs=8 genuinely reads 8x distinct VRAM pages */
            for (int32_t b = 0; b < bs; ++b) {
                for (int32_t p = 0; p < n_pages; ++p) {
                    h_bt[b * n_pages + p] = b * n_pages + p;
                }
            }
            HIP_CHECK(hipMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_np, h_np.data(), h_np.size() * sizeof(int32_t), hipMemcpyHostToDevice));

            int warmup = 10;
            int iters  = (bs == 1 && T <= 8192) ? 100 : 40;

            S4xCtx s4x_ctx{d_q, &dpool.desc, d_bt, n_pages, d_np, d_out_s4x,
                           bs, Hq, Hkv, D, sm_scale, 0, d_ws, ws_bytes, nullptr};
            double s4x_us = time_us(warmup, iters, nullptr, run_s4x_cb, &s4x_ctx);

            s4x_ctx.skip = 1;
            double s4x_skip_us = time_us(warmup, iters, nullptr, run_s4x_cb, &s4x_ctx);

            Bf16Ctx bf16_ctx{d_q, d_bf16_k, d_bf16_v, d_bt, d_np, n_pages,
                             bs, Hq, Hkv, d_out_bf16, sm_scale, reinterpret_cast<float *>(d_ws), nullptr};
            double bf16_us = time_us(warmup, iters, nullptr, run_bf16_cb, &bf16_ctx);

            double s4x_bytes = static_cast<double>(bs) * Hkv * n_pages *
                               (s4x_kv_v1_k_page_bytes(D) + s4x_kv_v1_v_page_bytes(D));
            double bf16_bytes = static_cast<double>(bs) * Hkv * n_pages * 64.0 * D * 2.0 * 2.0;

            DecodeBenchResult r{};
            r.bs = bs;
            r.seq_len = T;
            r.num_pages = n_pages;
            r.s4x_us = s4x_us;
            r.s4x_skip_us = s4x_skip_us;
            r.bf16_us = bf16_us;
            r.s4x_gbps = (s4x_bytes / (s4x_us * 1e-6)) / 1e9;
            r.s4x_skip_gbps = (s4x_bytes / (s4x_skip_us * 1e-6)) / 1e9;
            r.bf16_gbps = (bf16_bytes / (bf16_us * 1e-6)) / 1e9;
            r.speedup = bf16_us / s4x_us;
            r.speedup_skip = bf16_us / s4x_skip_us;
            dec_results.push_back(r);

            printf("%-4d %-7d %-6d | %9.2f %9.1f | %9.2f %9.1f | %9.2f %9.1f | %6.2fx %6.2fx\n",
                   r.bs, r.seq_len, r.num_pages,
                   r.s4x_us, r.s4x_gbps, r.s4x_skip_us, r.s4x_skip_gbps,
                   r.bf16_us, r.bf16_gbps, r.speedup, r.speedup_skip);
        }
    }

    printf("\n--- seal_page64 Latency (Hkv=8, D=128) ---\n");
    printf("%-8s | %10s %10s | %10s %10s\n", "pages", "BF16(us)", "BF16(GB/s)", "FP16(us)", "FP16(GB/s)");
    const int32_t seal_pages_list[] = {1, 8, 64};
    std::vector<SealBenchResult> seal_results;
    for (int32_t np : seal_pages_list) {
        int warmup = 15, iters = 100;
        SealCtx c_bf16{d_bf16_k, d_bf16_v, &dpool.desc, np, S4X_KV_DTYPE_BF16, nullptr};
        double bf16_us = time_us(warmup, iters, nullptr, run_seal_cb, &c_bf16);

        SealCtx c_fp16{d_bf16_k, d_bf16_v, &dpool.desc, np, S4X_KV_DTYPE_F16, nullptr};
        double fp16_us = time_us(warmup, iters, nullptr, run_seal_cb, &c_fp16);

        /* Total traffic = read BF16/FP16 K+V + write S4X-KV page */
        double rw_bytes = static_cast<double>(np) * Hkv *
                          (64.0 * D * 4.0 + s4x_kv_v1_k_page_bytes(D) + s4x_kv_v1_v_page_bytes(D));
        SealBenchResult sr{};
        sr.num_pages = np;
        sr.bf16_us = bf16_us;
        sr.fp16_us = fp16_us;
        sr.bf16_gbps = (rw_bytes / (bf16_us * 1e-6)) / 1e9;
        sr.fp16_gbps = (rw_bytes / (fp16_us * 1e-6)) / 1e9;
        seal_results.push_back(sr);

        printf("%-8d | %10.2f %10.1f | %10.2f %10.1f\n",
               sr.num_pages, sr.bf16_us, sr.bf16_gbps, sr.fp16_us, sr.fp16_gbps);
    }

    if (!json_path.empty()) {
        FILE *fp = fopen(json_path.c_str(), "w");
        if (!fp) {
            fprintf(stderr, "Failed to open %s for writing\n", json_path.c_str());
            exit(1);
        }
        fprintf(fp, "{\n");
        fprintf(fp, "  \"format\": \"s4x-kv-v1\",\n");
        fprintf(fp, "  \"backend\": \"rocm_gfx1200\",\n");
        fprintf(fp, "  \"device\": \"%s\",\n", prop.name);
        fprintf(fp, "  \"gcn_arch\": \"%s\",\n", prop.gcnArchName);
        fprintf(fp, "  \"workgroup_processors\": %d,\n", prop.multiProcessorCount);
        fprintf(fp, "  \"compute_units\": %d,\n", compute_units);
        fprintf(fp, "  \"config\": {\n");
        fprintf(fp, "    \"num_q_heads\": %d,\n", Hq);
        fprintf(fp, "    \"num_kv_heads\": %d,\n", Hkv);
        fprintf(fp, "    \"head_dim\": %d,\n", D);
        fprintf(fp, "    \"page_tokens\": 64,\n");
        fprintf(fp, "    \"s4x_bytes_per_page_head\": %u,\n",
                s4x_kv_v1_k_page_bytes(D) + s4x_kv_v1_v_page_bytes(D));
        fprintf(fp, "    \"bf16_bytes_per_page_head\": %d,\n", 64 * D * 4);
        fprintf(fp, "    \"compression_ratio\": %.4f\n",
                static_cast<double>(64 * D * 4) /
                static_cast<double>(s4x_kv_v1_k_page_bytes(D) + s4x_kv_v1_v_page_bytes(D)));
        fprintf(fp, "  },\n");
        fprintf(fp, "  \"paged_decode\": [\n");
        for (size_t i = 0; i < dec_results.size(); ++i) {
            const auto &r = dec_results[i];
            fprintf(fp, "    {\n");
            fprintf(fp, "      \"batch_size\": %d,\n", r.bs);
            fprintf(fp, "      \"seq_len\": %d,\n", r.seq_len);
            fprintf(fp, "      \"num_pages\": %d,\n", r.num_pages);
            fprintf(fp, "      \"s4x_kv_us\": %.3f,\n", r.s4x_us);
            fprintf(fp, "      \"s4x_kv_gbps\": %.2f,\n", r.s4x_gbps);
            fprintf(fp, "      \"s4x_kv_skip_unrot_us\": %.3f,\n", r.s4x_skip_us);
            fprintf(fp, "      \"s4x_kv_skip_unrot_gbps\": %.2f,\n", r.s4x_skip_gbps);
            fprintf(fp, "      \"bf16_us\": %.3f,\n", r.bf16_us);
            fprintf(fp, "      \"bf16_gbps\": %.2f,\n", r.bf16_gbps);
            fprintf(fp, "      \"speedup_vs_bf16\": %.3f,\n", r.speedup);
            fprintf(fp, "      \"speedup_skip_unrot_vs_bf16\": %.3f\n", r.speedup_skip);
            fprintf(fp, "    }%s\n", (i + 1 < dec_results.size()) ? "," : "");
        }
        fprintf(fp, "  ],\n");
        fprintf(fp, "  \"seal_page64\": [\n");
        for (size_t i = 0; i < seal_results.size(); ++i) {
            const auto &sr = seal_results[i];
            fprintf(fp, "    {\n");
            fprintf(fp, "      \"num_pages\": %d,\n", sr.num_pages);
            fprintf(fp, "      \"bf16_us\": %.3f,\n", sr.bf16_us);
            fprintf(fp, "      \"bf16_rw_gbps\": %.2f,\n", sr.bf16_gbps);
            fprintf(fp, "      \"fp16_us\": %.3f,\n", sr.fp16_us);
            fprintf(fp, "      \"fp16_rw_gbps\": %.2f\n", sr.fp16_gbps);
            fprintf(fp, "    }%s\n", (i + 1 < seal_results.size()) ? "," : "");
        }
        fprintf(fp, "  ]\n");
        fprintf(fp, "}\n");
        fclose(fp);
        printf("\nSaved JSON benchmark results to %s\n", json_path.c_str());
    }

    HIP_CHECK(hipFree(d_bf16_k));
    HIP_CHECK(hipFree(d_bf16_v));
    HIP_CHECK(hipFree(d_q));
    HIP_CHECK(hipFree(d_out_s4x));
    HIP_CHECK(hipFree(d_out_bf16));
    HIP_CHECK(hipFree(d_bt));
    HIP_CHECK(hipFree(d_np));
    HIP_CHECK(hipFree(d_ws));
}

} /* namespace */

int main(int argc, char **argv) {
    bool do_verify = false;
    bool do_bench  = false;
    std::string json_path;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) {
            do_verify = true;
        } else if (strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else {
            fprintf(stderr, "Usage: %s [--verify] [--bench] [--json <path>]\n", argv[0]);
            return 2;
        }
    }
    if (!do_verify && !do_bench) {
        do_verify = true;
        do_bench  = true;
    }

    if (do_verify) {
        if (!run_verify()) {
            fprintf(stderr, "VERIFICATION FAILED!\n");
            return 1;
        }
    }
    if (do_bench) {
        run_bench(json_path);
    }
    return 0;
}
