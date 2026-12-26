/*
 * S4X-KV v1 CUDA Kernels for NVIDIA Ampere (sm_86)
 * License: Apache-2.0
 *
 * Implements:
 *   1. Exact bit-for-bit Page-64 Seal kernel (FP16 & BF16 -> S4X-KV v1 paged pool)
 *   2. High-bandwidth GQA Paged Decode kernel with:
 *      - R64^T Linearity Decode Factorization (1 FWHT-64 per 64-token page)
 *      - Register-shuffle 16-centroid Lloyd-Max LUT (0 bank conflicts)
 *      - GQA head-group sharing (single DRAM pass over KV per head group)
 *      - Intra-CTA multi-warp page streaming + Cross-CTA Split-KV FlashDecoding
 *      - Hybrid unquantized FP16/BF16 tail (sink + recent window) support
 *      - Single end-of-attention V unrotation (or skipped with v_skip_unrot=1)
 *   3. Unmangled extern "C" __global__ PTX entrypoints for direct CUDA Driver launch
 */

#include "s4x_kv_v1_sm86.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace {

/* ---------- Type Conversion Helpers ---------- */

template <typename T>
__device__ __forceinline__ float load_f32(const T* ptr);

template <>
__device__ __forceinline__ float load_f32<__half>(const __half* ptr) {
    return __half2float(__ldg(ptr));
}

template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    return __bfloat162float(__ldg(ptr));
}

template <typename T>
__device__ __forceinline__ float to_f32(T x);

template <>
__device__ __forceinline__ float to_f32<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

/* ---------- Device Normative Tables ---------- */

__device__ __forceinline__ float lm4_centroid_scalar(uint32_t idx) {
    static const float c[16] = {
        -2.7359414f, -2.0729091f, -1.6221353f, -1.2602135f,
        -0.9459190f, -0.6596904f, -0.3900546f, -0.1291219f,
        +0.1291219f, +0.3900546f, +0.6596904f, +0.9459190f,
        +1.2602135f, +1.6221353f, +2.0729091f, +2.7359414f
    };
    return c[idx & 15u];
}

__device__ __forceinline__ uint8_t snap_lm4_dev(float xn) {
    /* Exact 4-step binary search matching s4x_kv_snap_lm4 in s4x_kv_ref_v1.c */
    uint8_t lo = 0;
    if (xn >= +0.0000000f) lo = 8;
    float m3 = (lo == 0) ? -1.1030662f : +1.1030662f;
    if (xn >= m3) lo += 4;
    float m1;
    if (lo == 0)       m1 = -1.8475223f;
    else if (lo == 4)  m1 = -0.5248725f;
    else if (lo == 8)  m1 = +0.5248725f;
    else               m1 = +1.8475223f;
    if (xn >= m1) lo += 2;
    float m0;
    switch (lo) {
        case 0:  m0 = -2.4044251f; break;
        case 2:  m0 = -1.4411744f; break;
        case 4:  m0 = -0.8028047f; break;
        case 6:  m0 = -0.2595882f; break;
        case 8:  m0 = +0.2595882f; break;
        case 10: m0 = +0.8028047f; break;
        case 12: m0 = +1.4411744f; break;
        default: m0 = +2.4044251f; break;
    }
    if (xn >= m0) lo += 1;
    return lo;
}

/* ---------- Exact Warp-Level Walsh-Hadamard Transforms ---------- */

__device__ __forceinline__ float mask64_sign_dev(uint64_t mask, int idx) {
    return ((mask >> idx) & 1ULL) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void fwht64_warp_2elem(float& x0, float& x1, int lane) {
    /* len = 1 */
    {
        float u = x0, v = x1;
        x0 = u + v;
        x1 = u - v;
    }
    /* len = 2, 4, 8, 16, 32 */
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, x0, delta);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, x1, delta);
        bool hi = (lane & delta) != 0;
        x0 = hi ? (p0 - x0) : (x0 + p0);
        x1 = hi ? (p1 - x1) : (x1 + p1);
    }
    x0 *= 0.125f;
    x1 *= 0.125f;
}

__device__ __forceinline__ void rht64_fwd_warp(float& x0, float& x1, uint64_t sign_mask, int lane) {
    x0 *= mask64_sign_dev(sign_mask, 2 * lane + 0);
    x1 *= mask64_sign_dev(sign_mask, 2 * lane + 1);
    fwht64_warp_2elem(x0, x1, lane);
}

__device__ __forceinline__ void rht64_inv_warp(float& x0, float& x1, uint64_t sign_mask, int lane) {
    fwht64_warp_2elem(x0, x1, lane);
    x0 *= mask64_sign_dev(sign_mask, 2 * lane + 0);
    x1 *= mask64_sign_dev(sign_mask, 2 * lane + 1);
}

__device__ __forceinline__ void fwht128_warp_4elem(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    /* len = 1 */
    {
        float a = v0, b = v1, c = v2, d = v3;
        v0 = a + b; v1 = a - b;
        v2 = c + d; v3 = c - d;
    }
    /* len = 2 */
    {
        float a = v0, b = v2, c = v1, d = v3;
        v0 = a + b; v2 = a - b;
        v1 = c + d; v3 = c - d;
    }
    /* len = 4, 8, 16, 32, 64 */
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, delta);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, delta);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, delta);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, delta);
        bool hi = (lane & delta) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    /* Exact 1.0f / sqrtf(128.0f) = 0x3db504f3 */
    const float inv_sqrt128 = __fdiv_rn(1.0f, __fsqrt_rn(128.0f));
    v0 *= inv_sqrt128;
    v1 *= inv_sqrt128;
    v2 *= inv_sqrt128;
    v3 *= inv_sqrt128;
}

__device__ __forceinline__ void rht128_fwd_warp(
    float& v0, float& v1, float& v2, float& v3,
    uint64_t mask_lo, uint64_t mask_hi, int lane
) {
    int base = 4 * lane;
    uint64_t m = (base < 64) ? mask_lo : mask_hi;
    int sh = base & 63;
    v0 *= ((m >> (sh + 0)) & 1ULL) ? 1.0f : -1.0f;
    v1 *= ((m >> (sh + 1)) & 1ULL) ? 1.0f : -1.0f;
    v2 *= ((m >> (sh + 2)) & 1ULL) ? 1.0f : -1.0f;
    v3 *= ((m >> (sh + 3)) & 1ULL) ? 1.0f : -1.0f;
    fwht128_warp_4elem(v0, v1, v2, v3, lane);
}

__device__ __forceinline__ void rht128_inv_warp(
    float& v0, float& v1, float& v2, float& v3,
    uint64_t mask_lo, uint64_t mask_hi, int lane
) {
    fwht128_warp_4elem(v0, v1, v2, v3, lane);
    int base = 4 * lane;
    uint64_t m = (base < 64) ? mask_lo : mask_hi;
    int sh = base & 63;
    v0 *= ((m >> (sh + 0)) & 1ULL) ? 1.0f : -1.0f;
    v1 *= ((m >> (sh + 1)) & 1ULL) ? 1.0f : -1.0f;
    v2 *= ((m >> (sh + 2)) & 1ULL) ? 1.0f : -1.0f;
    v3 *= ((m >> (sh + 3)) & 1ULL) ? 1.0f : -1.0f;
}

__device__ __forceinline__ double warp_sum_f64(double val) {
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, delta);
    }
    return val;
}

__device__ __forceinline__ float warp_sum_f32(float val) {
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, delta);
    }
    return val;
}

__device__ __forceinline__ float warp_max_f32(float val) {
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, delta));
    }
    return val;
}

/* ============================================================================
 * 1. Page-64 Seal Device Implementation (Exact Bit-for-Bit IEEE-754 Match)
 * ============================================================================
 * Grid:
 *   blockIdx.x in [0, n_k_blocks + n_v_blocks)
 *     where n_k_blocks = head_dim / 32
 *           n_v_blocks = 16 * (head_dim / rot_v)   (4 tokens per block)
 *   blockIdx.y in [0, num_seal_pages * num_kv_heads)
 * Block: 128 threads (4 warps)
 */
template <typename T>
__device__ __forceinline__ void seal_page64_impl(
    const T* __restrict__       k_in,
    const T* __restrict__       v_in,
    const int32_t* __restrict__ page_ids,
    int32_t                     num_seal_pages,
    uint8_t* __restrict__       k_q,
    uint16_t* __restrict__      k_mu,
    uint16_t* __restrict__      k_rms,
    uint8_t* __restrict__       v_q,
    uint16_t* __restrict__      v_rms,
    int32_t                     pool_num_pages,
    int32_t                     num_kv_heads,
    int32_t                     head_dim
) {
    const int32_t pair_idx = (int32_t)blockIdx.y;
    const int32_t b        = pair_idx / num_kv_heads;
    const int32_t kv_h     = pair_idx % num_kv_heads;
    if (b >= num_seal_pages) return;

    const int32_t pid = page_ids[b];
    if (pid < 0 || pid >= pool_num_pages) return;

    const int32_t rot_v      = (head_dim % 128 == 0) ? 128 : 64;
    const int32_t n_groups   = head_dim / rot_v;
    const int32_t n_k_blocks = head_dim >> 5; /* head_dim / 32 */
    const int     warp_id    = threadIdx.x >> 5;
    const int     lane       = threadIdx.x & 31;

    const size_t src_head_base = (size_t)pair_idx * 64u * (size_t)head_dim;
    const size_t dst_head_base = (size_t)pid * (size_t)num_kv_heads + (size_t)kv_h;

    __shared__ float smem_k[64 * 33];

    if ((int32_t)blockIdx.x < n_k_blocks) {
        /* --- Seal Keys: tile of 32 channels x 64 tokens --- */
        const int32_t d0 = (int32_t)blockIdx.x * 32;
        const T* k_src = k_in + src_head_base;

        /* Coalesced load of [64, 32] into padded SMEM */
        #pragma unroll
        for (int t = warp_id; t < 64; t += 4) {
            smem_k[t * 33 + lane] = load_f32<T>(k_src + (size_t)t * (size_t)head_dim + d0 + lane);
        }
        __syncthreads();

        uint8_t*  dst_kq   = k_q   + dst_head_base * (size_t)head_dim * 32u;
        uint16_t* dst_kmu  = k_mu  + dst_head_base * (size_t)head_dim;
        uint16_t* dst_krms = k_rms + dst_head_base * (size_t)head_dim;

        /* Each warp seals 8 channels */
        for (int c = warp_id; c < 32; c += 4) {
            const int32_t d = d0 + c;
            float k0 = smem_k[(2 * lane + 0) * 33 + c];
            float k1 = smem_k[(2 * lane + 1) * 33 + c];

            double sum = warp_sum_f64((double)k0 + (double)k1);
            __half mu_half = __float2half_rn((float)(sum * (1.0 / 64.0)));
            uint16_t mu_h = __half_as_ushort(mu_half);
            float mu = __half2float(mu_half);

            float kr0 = k0 - mu;
            float kr1 = k1 - mu;
            rht64_fwd_warp(kr0, kr1, S4X_KV_V1_SIGN_K64, lane);

            double sq = warp_sum_f64((double)kr0 * (double)kr0 + (double)kr1 * (double)kr1);
            float rms_raw = __fsqrt_rn((float)(sq * (1.0 / 64.0)));
            if (rms_raw < S4X_KV_V1_RMS_EPS) rms_raw = S4X_KV_V1_RMS_EPS;
            __half rms_half = __float2half_rn(rms_raw);
            uint16_t rms_h = __half_as_ushort(rms_half);
            float rms = __half2float(rms_half);
            if (rms < S4X_KV_V1_RMS_EPS) rms = S4X_KV_V1_RMS_EPS;

            float inv_rms = __fdiv_rn(1.0f, rms);
            uint8_t lo = snap_lm4_dev(kr0 * inv_rms);
            uint8_t hi = snap_lm4_dev(kr1 * inv_rms);

            dst_kq[(size_t)d * 32u + lane] = (uint8_t)(lo | (hi << 4));
            if (lane == 0) {
                dst_kmu[d]  = mu_h;
                dst_krms[d] = rms_h;
            }
        }
    } else {
        /* --- Seal Values: 4 tokens x 1 rot_v group per block --- */
        const int32_t v_tile  = (int32_t)blockIdx.x - n_k_blocks;
        const int32_t t_block = v_tile & 15;
        const int32_t g       = v_tile >> 4;
        if (g >= n_groups) return;

        const int32_t t = t_block * 4 + warp_id;
        const T* v_row = v_in + src_head_base + (size_t)t * (size_t)head_dim + (size_t)g * (size_t)rot_v;
        uint8_t*  dst_vq   = v_q   + dst_head_base * 64u * (size_t)(head_dim >> 1)
                                   + (size_t)t * (size_t)(head_dim >> 1)
                                   + (size_t)g * (size_t)(rot_v >> 1);
        uint16_t* dst_vrms = v_rms + dst_head_base * 64u * (size_t)n_groups
                                   + (size_t)t * (size_t)n_groups;

        if (rot_v == 128) {
            /* Coalesced 8-byte (4 x 16-bit) load per lane */
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(v_row) + lane);
            const T* elems = reinterpret_cast<const T*>(&raw);
            float v0 = to_f32<T>(elems[0]);
            float v1 = to_f32<T>(elems[1]);
            float v2 = to_f32<T>(elems[2]);
            float v3 = to_f32<T>(elems[3]);

            rht128_fwd_warp(v0, v1, v2, v3, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI, lane);

            double sq = warp_sum_f64(
                (double)v0 * (double)v0 + (double)v1 * (double)v1 +
                (double)v2 * (double)v2 + (double)v3 * (double)v3
            );
            float rms_raw = __fsqrt_rn((float)(sq * (1.0 / 128.0)));
            if (rms_raw < S4X_KV_V1_RMS_EPS) rms_raw = S4X_KV_V1_RMS_EPS;
            __half rms_half = __float2half_rn(rms_raw);
            uint16_t rms_h = __half_as_ushort(rms_half);
            float rms = __half2float(rms_half);
            if (rms < S4X_KV_V1_RMS_EPS) rms = S4X_KV_V1_RMS_EPS;

            float inv_rms = __fdiv_rn(1.0f, rms);
            uint8_t b0 = (uint8_t)(snap_lm4_dev(v0 * inv_rms) | (snap_lm4_dev(v1 * inv_rms) << 4));
            uint8_t b1 = (uint8_t)(snap_lm4_dev(v2 * inv_rms) | (snap_lm4_dev(v3 * inv_rms) << 4));
            uint16_t packed = (uint16_t)b0 | ((uint16_t)b1 << 8);

            reinterpret_cast<uint16_t*>(dst_vq)[lane] = packed;
            if (lane == 0) dst_vrms[g] = rms_h;
        } else {
            /* rot_v == 64: coalesced 4-byte (2 x 16-bit) load per lane */
            const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(v_row) + lane);
            const T* elems = reinterpret_cast<const T*>(&raw);
            float v0 = to_f32<T>(elems[0]);
            float v1 = to_f32<T>(elems[1]);

            rht64_fwd_warp(v0, v1, S4X_KV_V1_SIGN_V64, lane);

            double sq = warp_sum_f64((double)v0 * (double)v0 + (double)v1 * (double)v1);
            float rms_raw = __fsqrt_rn((float)(sq * (1.0 / 64.0)));
            if (rms_raw < S4X_KV_V1_RMS_EPS) rms_raw = S4X_KV_V1_RMS_EPS;
            __half rms_half = __float2half_rn(rms_raw);
            uint16_t rms_h = __half_as_ushort(rms_half);
            float rms = __half2float(rms_half);
            if (rms < S4X_KV_V1_RMS_EPS) rms = S4X_KV_V1_RMS_EPS;

            float inv_rms = __fdiv_rn(1.0f, rms);
            uint8_t b0 = (uint8_t)(snap_lm4_dev(v0 * inv_rms) | (snap_lm4_dev(v1 * inv_rms) << 4));
            dst_vq[lane] = b0;
            if (lane == 0) dst_vrms[g] = rms_h;
        }
    }
}

/* ============================================================================
 * 2. GQA Paged Decode Device Implementation (Templated on T, HEAD_DIM, G_TILE)
 * ============================================================================
 * Grid:
 *   blockIdx.x = split_idx in [0, num_splits)
 *   blockIdx.y = kv_h * q_tiles_per_kv + q_tile
 *   blockIdx.z = batch_idx in [0, batch_size)
 * Block: 128 threads (NUM_WARPS = 4)
 */
static constexpr int DECODE_NUM_WARPS = 4;

template <int HEAD_DIM>
__device__ __forceinline__ void apply_v_transform_warp(
    float* o_lane, bool forward, int lane
) {
    if constexpr (HEAD_DIM == 64) {
        if (forward) rht64_fwd_warp(o_lane[0], o_lane[1], S4X_KV_V1_SIGN_V64, lane);
        else         rht64_inv_warp(o_lane[0], o_lane[1], S4X_KV_V1_SIGN_V64, lane);
    } else {
        constexpr int N_GROUPS = HEAD_DIM / 128;
        #pragma unroll
        for (int grp = 0; grp < N_GROUPS; ++grp) {
            float& v0 = o_lane[grp * 4 + 0];
            float& v1 = o_lane[grp * 4 + 1];
            float& v2 = o_lane[grp * 4 + 2];
            float& v3 = o_lane[grp * 4 + 3];
            if (forward) rht128_fwd_warp(v0, v1, v2, v3, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI, lane);
            else         rht128_inv_warp(v0, v1, v2, v3, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI, lane);
        }
    }
}

template <typename T, int HEAD_DIM, int G_TILE>
__device__ __forceinline__ void process_tail_tokens(
    const T* __restrict__ k_tail_seq,
    const T* __restrict__ v_tail_seq,
    int32_t               n_tail,
    int32_t               kv_h,
    int32_t               num_kv_heads,
    int32_t               g_count,
    float                 sm_scale,
    const float           (&s_q)[G_TILE][HEAD_DIM],
    float                 (&m_st)[G_TILE],
    float                 (&l_st)[G_TILE],
    float                 (&o_st)[G_TILE][HEAD_DIM / 32],
    int                   warp_id,
    int                   lane
) {
    constexpr int ELEMS = HEAD_DIM / 32;
    const size_t tok_stride = (size_t)num_kv_heads * (size_t)HEAD_DIM;

    for (int32_t ti = warp_id; ti < n_tail; ti += DECODE_NUM_WARPS) {
        const T* kt_row = k_tail_seq + (size_t)ti * tok_stride + (size_t)kv_h * (size_t)HEAD_DIM;
        const T* vt_row = v_tail_seq + (size_t)ti * tok_stride + (size_t)kv_h * (size_t)HEAD_DIM;

        float k_reg[ELEMS];
        if constexpr (HEAD_DIM == 64) {
            uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(kt_row) + lane);
            const T* e = reinterpret_cast<const T*>(&raw);
            k_reg[0] = to_f32<T>(e[0]);
            k_reg[1] = to_f32<T>(e[1]);
        } else {
            constexpr int N_GROUPS = HEAD_DIM / 128;
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                uint2 raw = __ldg(reinterpret_cast<const uint2*>(kt_row + grp * 128) + lane);
                const T* e = reinterpret_cast<const T*>(&raw);
                k_reg[grp * 4 + 0] = to_f32<T>(e[0]);
                k_reg[grp * 4 + 1] = to_f32<T>(e[1]);
                k_reg[grp * 4 + 2] = to_f32<T>(e[2]);
                k_reg[grp * 4 + 3] = to_f32<T>(e[3]);
            }
        }

        float v_reg[ELEMS];
        if constexpr (HEAD_DIM == 64) {
            uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(vt_row) + lane);
            const T* e = reinterpret_cast<const T*>(&raw);
            v_reg[0] = to_f32<T>(e[0]);
            v_reg[1] = to_f32<T>(e[1]);
        } else {
            constexpr int N_GROUPS = HEAD_DIM / 128;
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                uint2 raw = __ldg(reinterpret_cast<const uint2*>(vt_row + grp * 128) + lane);
                const T* e = reinterpret_cast<const T*>(&raw);
                v_reg[grp * 4 + 0] = to_f32<T>(e[0]);
                v_reg[grp * 4 + 1] = to_f32<T>(e[1]);
                v_reg[grp * 4 + 2] = to_f32<T>(e[2]);
                v_reg[grp * 4 + 3] = to_f32<T>(e[3]);
            }
        }

        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            if (g >= g_count) break;
            float dot = 0.0f;
            if constexpr (HEAD_DIM == 64) {
                dot = fmaf(s_q[g][2 * lane + 0], k_reg[0], dot);
                dot = fmaf(s_q[g][2 * lane + 1], k_reg[1], dot);
            } else {
                constexpr int N_GROUPS = HEAD_DIM / 128;
                #pragma unroll
                for (int grp = 0; grp < N_GROUPS; ++grp) {
                    int base = grp * 128 + 4 * lane;
                    dot = fmaf(s_q[g][base + 0], k_reg[grp * 4 + 0], dot);
                    dot = fmaf(s_q[g][base + 1], k_reg[grp * 4 + 1], dot);
                    dot = fmaf(s_q[g][base + 2], k_reg[grp * 4 + 2], dot);
                    dot = fmaf(s_q[g][base + 3], k_reg[grp * 4 + 3], dot);
                }
            }
            float sc = warp_sum_f32(dot) * sm_scale;
            float m_new, rescale, w;
            if (l_st[g] == 0.0f) {
                m_new = sc;
                rescale = 0.0f;
                w = 1.0f;
            } else {
                m_new = fmaxf(m_st[g], sc);
                rescale = expf(m_st[g] - m_new);
                w = expf(sc - m_new);
            }
            l_st[g] = l_st[g] * rescale + w;
            m_st[g] = m_new;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                o_st[g][e] = fmaf(w, v_reg[e], o_st[g][e] * rescale);
            }
        }
    }
}

template <int HEAD_DIM, int G_TILE>
struct WarpScratch {
    union {
        float krms[HEAD_DIM];
        float w[G_TILE][64];
    };
};

template <int HEAD_DIM, int G_TILE>
__device__ __forceinline__ void process_sealed_pages(
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    const int32_t* __restrict__  page_ids,
    int32_t                      p_start,
    int32_t                      p_end,
    int32_t                      pool_num_pages,
    int32_t                      kv_h,
    int32_t                      num_kv_heads,
    int32_t                      g_count,
    float                        sm_scale,
    const float2* __restrict__   s_lut256,
    const float                  (&s_q)[G_TILE][HEAD_DIM],
    WarpScratch<HEAD_DIM, G_TILE>& w_scratch,
    float                        (&m_st)[G_TILE],
    float                        (&l_st)[G_TILE],
    float                        (&o_st)[G_TILE][HEAD_DIM / 32],
    int                          lane
) {
    constexpr int ROT_V    = (HEAD_DIM % 128 == 0) ? 128 : 64;
    constexpr int N_GROUPS = HEAD_DIM / ROT_V;
    constexpr int ELEMS    = HEAD_DIM / 32;

    for (int32_t pi = p_start + (threadIdx.x >> 5); pi < p_end; pi += DECODE_NUM_WARPS) {
        const int32_t pid = __ldg(page_ids + pi);
        if (pid < 0 || pid >= pool_num_pages) continue;

        const size_t head_base = (size_t)pid * (size_t)num_kv_heads + (size_t)kv_h;
        const uint8_t*  kq   = k_q_pool   + head_base * (size_t)HEAD_DIM * 32u;
        const uint16_t* kmu  = k_mu_pool  + head_base * (size_t)HEAD_DIM;
        const uint16_t* krms = k_rms_pool + head_base * (size_t)HEAD_DIM;

        /* 1. Coalesced load of k_mu & k_rms; compute bias[g] and cache fp32 k_rms in per-warp SMEM */
        float bias_part[G_TILE];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) bias_part[g] = 0.0f;

        #pragma unroll
        for (int d0 = 0; d0 < HEAD_DIM; d0 += 32) {
            int d = d0 + lane;
            float mu_f   = __half2float(__ushort_as_half(__ldg(kmu + d)));
            float krms_f = __half2float(__ushort_as_half(__ldg(krms + d)));
            w_scratch.krms[d] = krms_f;
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g < g_count) {
                    bias_part[g] = fmaf(s_q[g][d], mu_f, bias_part[g]);
                }
            }
        }
        __syncwarp();

        float bias[G_TILE];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            bias[g] = (g < g_count) ? warp_sum_f32(bias_part[g]) : 0.0f;
        }

        /* 2. Accumulate rotated QK projection (4 channels/iter via LDS.128 + 256-entry float2 LUT, 0 F2F) */
        float acc0[G_TILE], acc1[G_TILE];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            acc0[g] = 0.0f;
            acc1[g] = 0.0f;
        }

        for (int d4 = 0; d4 < HEAD_DIM / 4; ++d4) {
            const int d = d4 * 4;
            const float4 kr4 = reinterpret_cast<const float4*>(w_scratch.krms)[d4];
            const float2 c0 = s_lut256[__ldg(kq + (d + 0) * 32 + lane)];
            const float2 c1 = s_lut256[__ldg(kq + (d + 1) * 32 + lane)];
            const float2 c2 = s_lut256[__ldg(kq + (d + 2) * 32 + lane)];
            const float2 c3 = s_lut256[__ldg(kq + (d + 3) * 32 + lane)];

            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g < g_count) {
                    const float4 q4 = reinterpret_cast<const float4*>(s_q[g])[d4];
                    const float qr0 = q4.x * kr4.x;
                    const float qr1 = q4.y * kr4.y;
                    const float qr2 = q4.z * kr4.z;
                    const float qr3 = q4.w * kr4.w;
                    acc0[g] = fmaf(qr0, c0.x, acc0[g]);
                    acc1[g] = fmaf(qr0, c0.y, acc1[g]);
                    acc0[g] = fmaf(qr1, c1.x, acc0[g]);
                    acc1[g] = fmaf(qr1, c1.y, acc1[g]);
                    acc0[g] = fmaf(qr2, c2.x, acc0[g]);
                    acc1[g] = fmaf(qr2, c2.y, acc1[g]);
                    acc0[g] = fmaf(qr3, c3.x, acc0[g]);
                    acc1[g] = fmaf(qr3, c3.y, acc1[g]);
                }
            }
        }
        __syncwarp();

        /* 3. R64^T Linearity: ONE FWHT-64 per page per query head + Online Softmax */
        const uint16_t* vrms = v_rms_pool + head_base * 64u * (size_t)N_GROUPS;
        float vr0_g0 = 1.0f, vr1_g0 = 1.0f;
        if constexpr (N_GROUPS == 1) {
            uint32_t vr_pair = __ldg(reinterpret_cast<const uint32_t*>(vrms) + lane);
            vr0_g0 = __half2float(__ushort_as_half((uint16_t)(vr_pair & 0xFFFFu)));
            vr1_g0 = __half2float(__ushort_as_half((uint16_t)(vr_pair >> 16)));
        }

        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            if (g >= g_count) break;
            rht64_inv_warp(acc0[g], acc1[g], S4X_KV_V1_SIGN_K64, lane);
            float s0 = (acc0[g] + bias[g]) * sm_scale;
            float s1 = (acc1[g] + bias[g]) * sm_scale;

            float page_max = warp_max_f32(fmaxf(s0, s1));
            float m_new, rescale;
            if (l_st[g] == 0.0f) {
                m_new = page_max;
                rescale = 0.0f;
            } else {
                m_new = fmaxf(m_st[g], page_max);
                rescale = expf(m_st[g] - m_new);
            }

            float w0 = expf(s0 - m_new);
            float w1 = expf(s1 - m_new);
            float page_l = warp_sum_f32(w0 + w1);

            l_st[g] = l_st[g] * rescale + page_l;
            m_st[g] = m_new;

            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                o_st[g][e] *= rescale;
            }

            if constexpr (N_GROUPS == 1) {
                w_scratch.w[g][2 * lane + 0] = w0 * vr0_g0;
                w_scratch.w[g][2 * lane + 1] = w1 * vr1_g0;
            } else {
                w_scratch.w[g][2 * lane + 0] = w0;
                w_scratch.w[g][2 * lane + 1] = w1;
            }
        }
        __syncwarp();

        /* 4. Accumulate V in V-rotated basis (256-entry float2 LUT + LDS.64/128, 0 F2F) */
        const uint8_t* vq = v_q_pool + head_base * 64u * (size_t)(HEAD_DIM >> 1);

        if constexpr (HEAD_DIM == 64) {
            for (int t4 = 0; t4 < 16; ++t4) {
                const int t = t4 * 4;
                const float2 v0 = s_lut256[__ldg(vq + (t + 0) * 32 + lane)];
                const float2 v1 = s_lut256[__ldg(vq + (t + 1) * 32 + lane)];
                const float2 v2 = s_lut256[__ldg(vq + (t + 2) * 32 + lane)];
                const float2 v3 = s_lut256[__ldg(vq + (t + 3) * 32 + lane)];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    if (g < g_count) {
                        const float4 w4 = reinterpret_cast<const float4*>(w_scratch.w[g])[t4];
                        o_st[g][0] = fmaf(w4.x, v0.x, o_st[g][0]);
                        o_st[g][1] = fmaf(w4.x, v0.y, o_st[g][1]);
                        o_st[g][0] = fmaf(w4.y, v1.x, o_st[g][0]);
                        o_st[g][1] = fmaf(w4.y, v1.y, o_st[g][1]);
                        o_st[g][0] = fmaf(w4.z, v2.x, o_st[g][0]);
                        o_st[g][1] = fmaf(w4.z, v2.y, o_st[g][1]);
                        o_st[g][0] = fmaf(w4.w, v3.x, o_st[g][0]);
                        o_st[g][1] = fmaf(w4.w, v3.y, o_st[g][1]);
                    }
                }
            }
        } else if constexpr (HEAD_DIM == 128) {
            const uint16_t* vq16 = reinterpret_cast<const uint16_t*>(vq);
            for (int t2 = 0; t2 < 32; ++t2) {
                const int t = t2 * 2;
                const uint16_t p0 = __ldg(vq16 + (t + 0) * 32 + lane);
                const uint16_t p1 = __ldg(vq16 + (t + 1) * 32 + lane);
                const float2 a01 = s_lut256[p0 & 0xFFu];
                const float2 a23 = s_lut256[p0 >> 8];
                const float2 b01 = s_lut256[p1 & 0xFFu];
                const float2 b23 = s_lut256[p1 >> 8];

                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    if (g < g_count) {
                        const float2 w2 = reinterpret_cast<const float2*>(w_scratch.w[g])[t2];
                        o_st[g][0] = fmaf(w2.x, a01.x, o_st[g][0]);
                        o_st[g][1] = fmaf(w2.x, a01.y, o_st[g][1]);
                        o_st[g][2] = fmaf(w2.x, a23.x, o_st[g][2]);
                        o_st[g][3] = fmaf(w2.x, a23.y, o_st[g][3]);
                        o_st[g][0] = fmaf(w2.y, b01.x, o_st[g][0]);
                        o_st[g][1] = fmaf(w2.y, b01.y, o_st[g][1]);
                        o_st[g][2] = fmaf(w2.y, b23.x, o_st[g][2]);
                        o_st[g][3] = fmaf(w2.y, b23.y, o_st[g][3]);
                    }
                }
            }
        } else {
            /* HEAD_DIM == 256 (N_GROUPS=2) or 512 (N_GROUPS=4) */
            const uint16_t* vq16 = reinterpret_cast<const uint16_t*>(vq);
            for (int t = 0; t < 64; ++t) {
                #pragma unroll
                for (int grp = 0; grp < N_GROUPS; ++grp) {
                    const uint16_t pair = __ldg(vq16 + (t * N_GROUPS + grp) * 32 + lane);
                    const float vr = __half2float(__ushort_as_half(__ldg(vrms + t * N_GROUPS + grp)));
                    const float2 v01 = s_lut256[pair & 0xFFu];
                    const float2 v23 = s_lut256[pair >> 8];
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (g < g_count) {
                            const float wr = w_scratch.w[g][t] * vr;
                            o_st[g][grp * 4 + 0] = fmaf(wr, v01.x, o_st[g][grp * 4 + 0]);
                            o_st[g][grp * 4 + 1] = fmaf(wr, v01.y, o_st[g][grp * 4 + 1]);
                            o_st[g][grp * 4 + 2] = fmaf(wr, v23.x, o_st[g][grp * 4 + 2]);
                            o_st[g][grp * 4 + 3] = fmaf(wr, v23.y, o_st[g][grp * 4 + 3]);
                        }
                    }
                }
            }
        }
        __syncwarp();
    }
}

template <typename T, int HEAD_DIM, int G_TILE>
__device__ __forceinline__ void paged_decode_cta_impl(
    const T* __restrict__        q,
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    int32_t                      pool_num_pages,
    int32_t                      num_kv_heads,
    const int32_t* __restrict__  block_tables,
    const int32_t* __restrict__  num_sealed_pages,
    int32_t                      max_pages,
    const T* __restrict__        k_tail,
    const T* __restrict__        v_tail,
    const int32_t* __restrict__  num_tail_tokens,
    int32_t                      max_tail,
    int32_t                      batch_size,
    int32_t                      num_q_heads,
    float                        sm_scale,
    int32_t                      v_skip_unrot,
    int32_t                      num_splits,
    T* __restrict__              out,
    float2* __restrict__         ws_ml,
    float* __restrict__          ws_o
) {
    constexpr int ELEMS = HEAD_DIM / 32;

    const int32_t split_idx = (int32_t)blockIdx.x;
    const int32_t b         = (int32_t)blockIdx.z;
    if (b >= batch_size || split_idx >= num_splits) return;

    const int32_t gqa_ratio      = num_q_heads / num_kv_heads;
    const int32_t q_tiles_per_kv = (gqa_ratio + G_TILE - 1) / G_TILE;
    const int32_t kv_h           = (int32_t)blockIdx.y / q_tiles_per_kv;
    const int32_t q_tile         = (int32_t)blockIdx.y % q_tiles_per_kv;
    if (kv_h >= num_kv_heads) return;

    const int32_t g_base  = q_tile * G_TILE;
    const int32_t g_count = ((gqa_ratio - g_base) < G_TILE) ? (gqa_ratio - g_base) : G_TILE;
    if (g_count <= 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    /* Lean shared memory (~8.3 KiB for D=128, G=4 -> 5-6 CTAs/SM):
     *   - s_lut256: 2,048 B 256-entry exact float2 pair LUT (decodes 2 nibbles per LDS.64, 0 F2F!)
     *   - s_q:      2,048 B query vectors for this GQA tile
     *   - s_work:   4,096 B per-warp scratch reused for 1-head-at-a-time end reduction
     */
    __shared__ float2 s_lut256[256];
    __shared__ float  s_q[G_TILE][HEAD_DIM];
    __shared__ union {
        WarpScratch<HEAD_DIM, G_TILE> warp[DECODE_NUM_WARPS];
        float red_o[DECODE_NUM_WARPS][HEAD_DIM];
    } s_work;
    __shared__ float s_red_m[DECODE_NUM_WARPS][G_TILE];
    __shared__ float s_red_l[DECODE_NUM_WARPS][G_TILE];

    /* Populate 256-entry exact FP32 pair LUT (2 entries per thread across 128 threads) */
    for (int b_idx = threadIdx.x; b_idx < 256; b_idx += blockDim.x) {
        s_lut256[b_idx] = make_float2(
            lm4_centroid_scalar((uint32_t)(b_idx & 0x0F)),
            lm4_centroid_scalar((uint32_t)(b_idx >> 4))
        );
    }

    /* Load Q[b, kv_h*gqa_ratio + g_base + 0..g_count-1, 0..HEAD_DIM-1] into SMEM */
    for (int idx = threadIdx.x; idx < g_count * HEAD_DIM; idx += blockDim.x) {
        int g = idx / HEAD_DIM;
        int d = idx % HEAD_DIM;
        int32_t q_h = kv_h * gqa_ratio + g_base + g;
        s_q[g][d] = load_f32<T>(q + ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)HEAD_DIM + d);
    }
    __syncthreads();

    int32_t n_pages = (max_pages > 0 && num_sealed_pages != nullptr) ? num_sealed_pages[b] : 0;
    if (n_pages < 0) n_pages = 0;
    if (n_pages > max_pages) n_pages = max_pages;

    int32_t pages_per_split = (n_pages + num_splits - 1) / num_splits;
    int32_t p_start = split_idx * pages_per_split;
    int32_t p_end   = p_start + pages_per_split;
    if (p_end > n_pages) p_end = n_pages;
    if (p_start > p_end) p_start = p_end;

    int32_t n_tail = (max_tail > 0 && split_idx == 0 && num_tail_tokens != nullptr) ? num_tail_tokens[b] : 0;
    if (n_tail < 0) n_tail = 0;
    if (n_tail > max_tail) n_tail = max_tail;

    const int32_t* page_ids_seq = (max_pages > 0 && block_tables != nullptr)
        ? (block_tables + (size_t)b * (size_t)max_pages)
        : nullptr;
    const T* k_tail_seq = (n_tail > 0 && k_tail != nullptr)
        ? (k_tail + (size_t)b * (size_t)max_tail * (size_t)num_kv_heads * (size_t)HEAD_DIM)
        : nullptr;
    const T* v_tail_seq = (n_tail > 0 && v_tail != nullptr)
        ? (v_tail + (size_t)b * (size_t)max_tail * (size_t)num_kv_heads * (size_t)HEAD_DIM)
        : nullptr;

    float m_st[G_TILE];
    float l_st[G_TILE];
    float o_st[G_TILE][ELEMS];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        m_st[g] = -3.402823466e+38f;
        l_st[g] = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) o_st[g][e] = 0.0f;
    }

    /* Single non-duplicated sealed-pages pass:
     *   - If v_skip_unrot == 1: process tail first -> R_v fwd -> process sealed pages (V-rotated basis)
     *   - If v_skip_unrot == 0: process sealed pages -> R_v^T inv -> process tail (standard basis)
     */
    if (v_skip_unrot != 0 && n_tail > 0 && k_tail_seq != nullptr && v_tail_seq != nullptr) {
        process_tail_tokens<T, HEAD_DIM, G_TILE>(
            k_tail_seq, v_tail_seq, n_tail, kv_h, num_kv_heads,
            g_count, sm_scale, s_q, m_st, l_st, o_st, warp_id, lane
        );
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            if (g < g_count && l_st[g] > 0.0f) {
                apply_v_transform_warp<HEAD_DIM>(o_st[g], true, lane);
            }
        }
    }

    if (p_start < p_end && page_ids_seq != nullptr) {
        process_sealed_pages<HEAD_DIM, G_TILE>(
            k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            page_ids_seq, p_start, p_end, pool_num_pages, kv_h, num_kv_heads,
            g_count, sm_scale, s_lut256, s_q, s_work.warp[warp_id],
            m_st, l_st, o_st, lane
        );
        if (v_skip_unrot == 0) {
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g < g_count && l_st[g] > 0.0f) {
                    apply_v_transform_warp<HEAD_DIM>(o_st[g], false, lane);
                }
            }
        }
    }

    if (v_skip_unrot == 0 && n_tail > 0 && k_tail_seq != nullptr && v_tail_seq != nullptr) {
        process_tail_tokens<T, HEAD_DIM, G_TILE>(
            k_tail_seq, v_tail_seq, n_tail, kv_h, num_kv_heads,
            g_count, sm_scale, s_q, m_st, l_st, o_st, warp_id, lane
        );
    }

    /* Cross-warp merge: 1 query head at a time so red_o uses only 2 KiB SMEM */
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (g >= g_count) break;
        if (lane == 0) {
            s_red_m[warp_id][g] = m_st[g];
            s_red_l[warp_id][g] = l_st[g];
        }
    }

    for (int g = 0; g < g_count; ++g) {
        __syncthreads();
        if constexpr (HEAD_DIM == 64) {
            s_work.red_o[warp_id][2 * lane + 0] = o_st[g][0];
            s_work.red_o[warp_id][2 * lane + 1] = o_st[g][1];
        } else {
            constexpr int N_GROUPS = HEAD_DIM / 128;
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                int base = grp * 128 + 4 * lane;
                s_work.red_o[warp_id][base + 0] = o_st[g][grp * 4 + 0];
                s_work.red_o[warp_id][base + 1] = o_st[g][grp * 4 + 1];
                s_work.red_o[warp_id][base + 2] = o_st[g][grp * 4 + 2];
                s_work.red_o[warp_id][base + 3] = o_st[g][grp * 4 + 3];
            }
        }
        __syncthreads();

        for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
            float m_max = -3.402823466e+38f;
            bool any = false;
            #pragma unroll
            for (int w = 0; w < DECODE_NUM_WARPS; ++w) {
                if (s_red_l[w][g] > 0.0f) {
                    m_max = any ? fmaxf(m_max, s_red_m[w][g]) : s_red_m[w][g];
                    any = true;
                }
            }

            float l_tot = 0.0f;
            float o_tot = 0.0f;
            if (any) {
                #pragma unroll
                for (int w = 0; w < DECODE_NUM_WARPS; ++w) {
                    float lw = s_red_l[w][g];
                    if (lw > 0.0f) {
                        float alpha = expf(s_red_m[w][g] - m_max);
                        l_tot += lw * alpha;
                        o_tot = fmaf(s_work.red_o[w][d], alpha, o_tot);
                    }
                }
            }

            const int32_t q_h = kv_h * gqa_ratio + g_base + g;
            if (num_splits == 1) {
                float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
                out[((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)HEAD_DIM + d] = from_f32<T>(val);
            } else {
                const size_t slot = ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)num_splits + (size_t)split_idx;
                ws_o[slot * (size_t)HEAD_DIM + d] = o_tot;
                if (d == 0) {
                    ws_ml[slot] = make_float2(m_max, l_tot);
                }
            }
        }
    }
}

/* ---------- Templated Host-Dispatched Decode Kernels ---------- */

template <typename T, int HEAD_DIM, int G_TILE>
__global__ void s4x_kv_v1_paged_decode_tmpl_kernel(
    const T* __restrict__        q,
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    int32_t                      pool_num_pages,
    int32_t                      num_kv_heads,
    const int32_t* __restrict__  block_tables,
    const int32_t* __restrict__  num_sealed_pages,
    int32_t                      max_pages,
    const T* __restrict__        k_tail,
    const T* __restrict__        v_tail,
    const int32_t* __restrict__  num_tail_tokens,
    int32_t                      max_tail,
    int32_t                      batch_size,
    int32_t                      num_q_heads,
    float                        sm_scale,
    int32_t                      v_skip_unrot,
    int32_t                      num_splits,
    T* __restrict__              out,
    float2* __restrict__         ws_ml,
    float* __restrict__          ws_o
) {
    paged_decode_cta_impl<T, HEAD_DIM, G_TILE>(
        q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
        pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
        k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
        sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
    );
}

/* ---------- Split-KV Stage 2 Reduce Implementation ---------- */

template <typename T>
__device__ __forceinline__ void paged_decode_reduce_impl(
    const float2* __restrict__ ws_ml,
    const float* __restrict__  ws_o,
    int32_t                    batch_size,
    int32_t                    num_q_heads,
    int32_t                    head_dim,
    int32_t                    num_splits,
    T* __restrict__            out
) {
    const int32_t bh = (int32_t)blockIdx.x;
    if (bh >= batch_size * num_q_heads) return;

    const float2* ml_base = ws_ml + (size_t)bh * (size_t)num_splits;
    const float*  o_base  = ws_o  + (size_t)bh * (size_t)num_splits * (size_t)head_dim;

    __shared__ float s_alpha[64];
    __shared__ float s_inv_l;

    if (threadIdx.x == 0) {
        float m_max = -3.402823466e+38f;
        bool any = false;
        for (int32_t s = 0; s < num_splits; ++s) {
            float2 ml = ml_base[s];
            if (ml.y > 0.0f) {
                m_max = any ? fmaxf(m_max, ml.x) : ml.x;
                any = true;
            }
        }
        float l_tot = 0.0f;
        if (any) {
            for (int32_t s = 0; s < num_splits; ++s) {
                float2 ml = ml_base[s];
                if (ml.y > 0.0f) {
                    float a = expf(ml.x - m_max);
                    s_alpha[s] = a;
                    l_tot += ml.y * a;
                } else {
                    s_alpha[s] = 0.0f;
                }
            }
        } else {
            for (int32_t s = 0; s < num_splits; ++s) s_alpha[s] = 0.0f;
        }
        s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    for (int32_t d = (int32_t)threadIdx.x; d < head_dim; d += (int32_t)blockDim.x) {
        float acc = 0.0f;
        for (int32_t s = 0; s < num_splits; ++s) {
            float a = s_alpha[s];
            if (a != 0.0f) {
                acc = fmaf(o_base[(size_t)s * (size_t)head_dim + d], a, acc);
            }
        }
        out[(size_t)bh * (size_t)head_dim + d] = from_f32<T>(acc * inv_l);
    }
}

/* ---------- Host Validation Helpers ---------- */

static inline bool is_valid_pool(const s4x_kv_v1_pool_t* pool) {
    if (!pool) return false;
    if (!pool->k_q || !pool->k_mu || !pool->k_rms || !pool->v_q || !pool->v_rms) return false;
    if (pool->num_pages <= 0 || pool->num_kv_heads <= 0 || pool->head_dim <= 0) return false;
    if ((pool->head_dim % 64) != 0) return false;
    if (pool->rot_v != s4x_kv_v1_rot_v_for_dim(pool->head_dim)) return false;
    return true;
}

static inline int32_t select_g_tile(int32_t head_dim, int32_t gqa_ratio) {
    if (head_dim <= 128) {
        if (gqa_ratio >= 3) return 4;
        if (gqa_ratio == 2) return 2;
        return 1;
    }
    if (head_dim == 256) {
        return (gqa_ratio >= 2) ? 2 : 1;
    }
    return 1;
}

template <typename T, int HEAD_DIM>
static cudaError_t launch_decode_for_dim(
    const T*                q,
    const s4x_kv_v1_pool_t* pool,
    const int32_t*          block_tables,
    const int32_t*          num_sealed_pages,
    int32_t                 max_pages,
    const T*                k_tail,
    const T*                v_tail,
    const int32_t*          num_tail_tokens,
    int32_t                 max_tail,
    int32_t                 batch_size,
    int32_t                 num_q_heads,
    float                   sm_scale,
    int32_t                 v_skip_unrot,
    int32_t                 num_splits,
    T*                      out,
    float2*                 ws_ml,
    float*                  ws_o,
    cudaStream_t            stream
) {
    const int32_t gqa_ratio = num_q_heads / pool->num_kv_heads;
    const int32_t g_tile    = select_g_tile(HEAD_DIM, gqa_ratio);
    const int32_t q_tiles   = (gqa_ratio + g_tile - 1) / g_tile;

    const dim3 grid((unsigned)num_splits, (unsigned)(pool->num_kv_heads * q_tiles), (unsigned)batch_size);
    const dim3 block(DECODE_NUM_WARPS * 32);

    if constexpr (HEAD_DIM <= 128) {
        if (g_tile == 4) {
            s4x_kv_v1_paged_decode_tmpl_kernel<T, HEAD_DIM, 4><<<grid, block, 0, stream>>>(
                q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads, block_tables, num_sealed_pages, max_pages,
                k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
            );
        } else if (g_tile == 2) {
            s4x_kv_v1_paged_decode_tmpl_kernel<T, HEAD_DIM, 2><<<grid, block, 0, stream>>>(
                q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads, block_tables, num_sealed_pages, max_pages,
                k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
            );
        } else {
            s4x_kv_v1_paged_decode_tmpl_kernel<T, HEAD_DIM, 1><<<grid, block, 0, stream>>>(
                q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads, block_tables, num_sealed_pages, max_pages,
                k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
            );
        }
    } else if constexpr (HEAD_DIM == 256) {
        if (g_tile == 2) {
            s4x_kv_v1_paged_decode_tmpl_kernel<T, 256, 2><<<grid, block, 0, stream>>>(
                q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads, block_tables, num_sealed_pages, max_pages,
                k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
            );
        } else {
            s4x_kv_v1_paged_decode_tmpl_kernel<T, 256, 1><<<grid, block, 0, stream>>>(
                q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads, block_tables, num_sealed_pages, max_pages,
                k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
            );
        }
    } else {
        s4x_kv_v1_paged_decode_tmpl_kernel<T, 512, 1><<<grid, block, 0, stream>>>(
            q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            pool->num_pages, pool->num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    }
    return cudaGetLastError();
}

} /* anonymous namespace */

/* ============================================================================
 * 3. Unmangled extern "C" __global__ PTX Entrypoints (TensorFold / Driver API)
 * ============================================================================ */

extern "C" __global__ void s4x_kv_v1_seal_page64_f16(
    const __half* __restrict__  k_in,
    const __half* __restrict__  v_in,
    const int32_t* __restrict__ page_ids,
    int32_t                     num_seal_pages,
    uint8_t* __restrict__       k_q,
    uint16_t* __restrict__      k_mu,
    uint16_t* __restrict__      k_rms,
    uint8_t* __restrict__       v_q,
    uint16_t* __restrict__      v_rms,
    int32_t                     pool_num_pages,
    int32_t                     num_kv_heads,
    int32_t                     head_dim
) {
    seal_page64_impl<__half>(
        k_in, v_in, page_ids, num_seal_pages,
        k_q, k_mu, k_rms, v_q, v_rms,
        pool_num_pages, num_kv_heads, head_dim
    );
}

extern "C" __global__ void s4x_kv_v1_seal_page64_bf16(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int32_t* __restrict__       page_ids,
    int32_t                           num_seal_pages,
    uint8_t* __restrict__             k_q,
    uint16_t* __restrict__            k_mu,
    uint16_t* __restrict__            k_rms,
    uint8_t* __restrict__             v_q,
    uint16_t* __restrict__            v_rms,
    int32_t                           pool_num_pages,
    int32_t                           num_kv_heads,
    int32_t                           head_dim
) {
    seal_page64_impl<__nv_bfloat16>(
        k_in, v_in, page_ids, num_seal_pages,
        k_q, k_mu, k_rms, v_q, v_rms,
        pool_num_pages, num_kv_heads, head_dim
    );
}

/*
 * Direct Driver API PTX entrypoint for paged decode (supports D in {64, 128, 256, 512},
 * single-pass when num_splits == 1 or Split-KV Stage 1 when num_splits > 1).
 * Grid: (num_splits, num_q_heads, batch_size), Block: (128, 1, 1).
 */
extern "C" __global__ void s4x_kv_v1_paged_decode_f16(
    const __half* __restrict__   q,
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    int32_t                      pool_num_pages,
    int32_t                      num_kv_heads,
    int32_t                      head_dim,
    const int32_t* __restrict__  block_tables,
    const int32_t* __restrict__  num_sealed_pages,
    int32_t                      max_pages,
    const __half* __restrict__   k_tail,
    const __half* __restrict__   v_tail,
    const int32_t* __restrict__  num_tail_tokens,
    int32_t                      max_tail,
    int32_t                      batch_size,
    int32_t                      num_q_heads,
    float                        sm_scale,
    int32_t                      v_skip_unrot,
    int32_t                      num_splits,
    __half* __restrict__         out,
    float2* __restrict__         ws_ml,
    float* __restrict__          ws_o
) {
    if (head_dim == 128) {
        paged_decode_cta_impl<__half, 128, 1>(
            q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    } else if (head_dim == 64) {
        paged_decode_cta_impl<__half, 64, 1>(
            q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    } else if (head_dim == 256) {
        paged_decode_cta_impl<__half, 256, 1>(
            q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    } else if (head_dim == 512) {
        paged_decode_cta_impl<__half, 512, 1>(
            q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    }
}

extern "C" __global__ void s4x_kv_v1_paged_decode_bf16(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__       k_q_pool,
    const uint16_t* __restrict__      k_mu_pool,
    const uint16_t* __restrict__      k_rms_pool,
    const uint8_t* __restrict__       v_q_pool,
    const uint16_t* __restrict__      v_rms_pool,
    int32_t                           pool_num_pages,
    int32_t                           num_kv_heads,
    int32_t                           head_dim,
    const int32_t* __restrict__       block_tables,
    const int32_t* __restrict__       num_sealed_pages,
    int32_t                           max_pages,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const int32_t* __restrict__       num_tail_tokens,
    int32_t                           max_tail,
    int32_t                           batch_size,
    int32_t                           num_q_heads,
    float                             sm_scale,
    int32_t                           v_skip_unrot,
    int32_t                           num_splits,
    __nv_bfloat16* __restrict__       out,
    float2* __restrict__              ws_ml,
    float* __restrict__               ws_o
) {
    if (head_dim == 128) {
        paged_decode_cta_impl<__nv_bfloat16, 128, 1>(
            q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    } else if (head_dim == 64) {
        paged_decode_cta_impl<__nv_bfloat16, 64, 1>(
            q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    } else if (head_dim == 256) {
        paged_decode_cta_impl<__nv_bfloat16, 256, 1>(
            q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    } else if (head_dim == 512) {
        paged_decode_cta_impl<__nv_bfloat16, 512, 1>(
            q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            pool_num_pages, num_kv_heads, block_tables, num_sealed_pages, max_pages,
            k_tail, v_tail, num_tail_tokens, max_tail, batch_size, num_q_heads,
            sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o
        );
    }
}

extern "C" __global__ void s4x_kv_v1_paged_decode_reduce_f16(
    const float2* __restrict__ ws_ml,
    const float* __restrict__  ws_o,
    int32_t                    batch_size,
    int32_t                    num_q_heads,
    int32_t                    head_dim,
    int32_t                    num_splits,
    __half* __restrict__       out
) {
    paged_decode_reduce_impl<__half>(ws_ml, ws_o, batch_size, num_q_heads, head_dim, num_splits, out);
}

extern "C" __global__ void s4x_kv_v1_paged_decode_reduce_bf16(
    const float2* __restrict__  ws_ml,
    const float* __restrict__   ws_o,
    int32_t                     batch_size,
    int32_t                     num_q_heads,
    int32_t                     head_dim,
    int32_t                     num_splits,
    __nv_bfloat16* __restrict__ out
) {
    paged_decode_reduce_impl<__nv_bfloat16>(ws_ml, ws_o, batch_size, num_q_heads, head_dim, num_splits, out);
}

/* ============================================================================
 * 4. C-ABI Host Launchers
 * ============================================================================ */

extern "C" cudaError_t s4x_kv_v1_sm86_seal_page64(
    const void*             k_in,
    const void*             v_in,
    const int32_t*          page_ids,
    int32_t                 num_seal_pages,
    const s4x_kv_v1_pool_t* pool,
    s4x_kv_v1_dtype_t       dtype,
    cudaStream_t            stream
) {
    if (!is_valid_pool(pool)) return cudaErrorInvalidValue;
    if (dtype != S4X_KV_DTYPE_F16 && dtype != S4X_KV_DTYPE_BF16) return cudaErrorInvalidValue;
    if (num_seal_pages < 0) return cudaErrorInvalidValue;
    if (num_seal_pages == 0) return cudaSuccess;
    if (!k_in || !v_in || !page_ids) return cudaErrorInvalidValue;

    const int32_t n_k_blocks = pool->head_dim / 32;
    const int32_t n_v_blocks = 16 * (pool->head_dim / pool->rot_v);
    const dim3 grid((unsigned)(n_k_blocks + n_v_blocks), (unsigned)(num_seal_pages * pool->num_kv_heads), 1u);
    const dim3 block(128u, 1u, 1u);

    if (dtype == S4X_KV_DTYPE_F16) {
        s4x_kv_v1_seal_page64_f16<<<grid, block, 0, stream>>>(
            static_cast<const __half*>(k_in),
            static_cast<const __half*>(v_in),
            page_ids, num_seal_pages,
            pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            pool->num_pages, pool->num_kv_heads, pool->head_dim
        );
    } else {
        s4x_kv_v1_seal_page64_bf16<<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_in),
            static_cast<const __nv_bfloat16*>(v_in),
            page_ids, num_seal_pages,
            pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            pool->num_pages, pool->num_kv_heads, pool->head_dim
        );
    }
    return cudaGetLastError();
}

extern "C" int32_t s4x_kv_v1_sm86_decode_num_splits(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_pages
) {
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || (num_q_heads % num_kv_heads) != 0 || max_pages < 8) {
        return 1;
    }
    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t g_tile    = select_g_tile(head_dim, gqa_ratio);
    const int32_t q_tiles   = (gqa_ratio + g_tile - 1) / g_tile;
    const int32_t base_ctas = batch_size * num_kv_heads * q_tiles;

    /* Target 1 full wave of 28 SMs (~140 CTAs on RTX 3060), keeping >= 4 pages/split
     * and avoiding wave-tail quantization & intra-CTA 4-warp load imbalance. */
    if (base_ctas >= 128) return 1;
    int32_t want = 140 / base_ctas;
    if (want < 1) want = 1;
    int32_t cap  = max_pages / 4;
    int32_t splits = (want < cap) ? want : cap;
    /* Prefer power-of-2 / balanced split counts when max_pages is a power-of-2 multiple of 4 */
    if (splits > 16) splits = 16;
    if (splits > 8 && splits < 16 && (max_pages % 16) == 0 && (max_pages / 16) >= 4 && (base_ctas * 16) <= 168) {
        splits = 16;
    } else if (splits > 8 && splits < 16 && (max_pages % 8) == 0) {
        splits = 8;
    }
    if (splits < 1) splits = 1;
    return splits;
}

extern "C" size_t s4x_kv_v1_sm86_decode_workspace_bytes(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_pages
) {
    int32_t splits = s4x_kv_v1_sm86_decode_num_splits(batch_size, num_q_heads, num_kv_heads, head_dim, max_pages);
    if (splits <= 1) return 0;
    size_t slots = (size_t)batch_size * (size_t)num_q_heads * (size_t)splits;
    size_t ml_bytes = ((slots * sizeof(float2)) + 255u) & ~(size_t)255u;
    size_t o_bytes  = ((slots * (size_t)head_dim * sizeof(float)) + 255u) & ~(size_t)255u;
    return ml_bytes + o_bytes;
}

extern "C" cudaError_t s4x_kv_v1_sm86_paged_decode(
    const void*             q,
    const s4x_kv_v1_pool_t* pool,
    const int32_t*          block_tables,
    const int32_t*          num_sealed_pages,
    int32_t                 max_pages,
    const void*             k_tail,
    const void*             v_tail,
    const int32_t*          num_tail_tokens,
    int32_t                 max_tail,
    int32_t                 batch_size,
    int32_t                 num_q_heads,
    float                   sm_scale,
    int32_t                 v_skip_unrot,
    s4x_kv_v1_dtype_t       dtype,
    void*                   out,
    void*                   workspace,
    size_t                  workspace_bytes,
    cudaStream_t            stream
) {
    if (!q || !out || !is_valid_pool(pool)) return cudaErrorInvalidValue;
    if (pool->head_dim != 64 && pool->head_dim != 128 &&
        pool->head_dim != 256 && pool->head_dim != 512) {
        return cudaErrorInvalidValue;
    }
    if (batch_size <= 0 || num_q_heads <= 0) return cudaErrorInvalidValue;
    if ((num_q_heads % pool->num_kv_heads) != 0) return cudaErrorInvalidValue;
    if (max_pages < 0 || (max_pages > 0 && (!block_tables || !num_sealed_pages))) return cudaErrorInvalidValue;
    if (max_tail < 0 || (max_tail > 0 && (!k_tail || !v_tail || !num_tail_tokens))) return cudaErrorInvalidValue;
    if (dtype != S4X_KV_DTYPE_F16 && dtype != S4X_KV_DTYPE_BF16) return cudaErrorInvalidValue;
    if (v_skip_unrot != 0 && v_skip_unrot != 1) return cudaErrorInvalidValue;
    if (!isfinite(sm_scale)) return cudaErrorInvalidValue;

    int32_t num_splits = s4x_kv_v1_sm86_decode_num_splits(
        batch_size, num_q_heads, pool->num_kv_heads, pool->head_dim, max_pages
    );
    size_t req_ws = s4x_kv_v1_sm86_decode_workspace_bytes(
        batch_size, num_q_heads, pool->num_kv_heads, pool->head_dim, max_pages
    );
    float2* ws_ml = nullptr;
    float*  ws_o  = nullptr;
    if (num_splits > 1 && workspace != nullptr && workspace_bytes >= req_ws) {
        size_t slots    = (size_t)batch_size * (size_t)num_q_heads * (size_t)num_splits;
        size_t ml_bytes = ((slots * sizeof(float2)) + 255u) & ~(size_t)255u;
        ws_ml = reinterpret_cast<float2*>(workspace);
        ws_o  = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(workspace) + ml_bytes);
    } else {
        num_splits = 1;
    }

    cudaError_t err = cudaSuccess;
    if (dtype == S4X_KV_DTYPE_F16) {
        const __half* q_t  = static_cast<const __half*>(q);
        const __half* kt_t = static_cast<const __half*>(k_tail);
        const __half* vt_t = static_cast<const __half*>(v_tail);
        __half*       o_t  = static_cast<__half*>(out);

        if (pool->head_dim == 64) {
            err = launch_decode_for_dim<__half, 64>(
                q_t, pool, block_tables, num_sealed_pages, max_pages,
                kt_t, vt_t, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else if (pool->head_dim == 128) {
            err = launch_decode_for_dim<__half, 128>(
                q_t, pool, block_tables, num_sealed_pages, max_pages,
                kt_t, vt_t, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else if (pool->head_dim == 256) {
            err = launch_decode_for_dim<__half, 256>(
                q_t, pool, block_tables, num_sealed_pages, max_pages,
                kt_t, vt_t, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else {
            err = launch_decode_for_dim<__half, 512>(
                q_t, pool, block_tables, num_sealed_pages, max_pages,
                kt_t, vt_t, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        }
        if (err == cudaSuccess && num_splits > 1) {
            const unsigned red_threads = (pool->head_dim <= 128) ? 128u : 256u;
            s4x_kv_v1_paged_decode_reduce_f16<<<(unsigned)(batch_size * num_q_heads), red_threads, 0, stream>>>(
                ws_ml, ws_o, batch_size, num_q_heads, pool->head_dim, num_splits, o_t
            );
            err = cudaGetLastError();
        }
    } else {
        const __nv_bfloat16* q_t  = static_cast<const __nv_bfloat16*>(q);
        const __nv_bfloat16* kt_t = static_cast<const __nv_bfloat16*>(k_tail);
        const __nv_bfloat16* vt_t = static_cast<const __nv_bfloat16*>(v_tail);
        __nv_bfloat16*       o_t  = static_cast<__nv_bfloat16*>(out);

        if (pool->head_dim == 64) {
            err = launch_decode_for_dim<__nv_bfloat16, 64>(
                q_t, pool, block_tables, num_sealed_pages, max_pages,
                kt_t, vt_t, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else if (pool->head_dim == 128) {
            err = launch_decode_for_dim<__nv_bfloat16, 128>(
                q_t, pool, block_tables, num_sealed_pages, max_pages,
                kt_t, vt_t, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else if (pool->head_dim == 256) {
            err = launch_decode_for_dim<__nv_bfloat16, 256>(
                q_t, pool, block_tables, num_sealed_pages, max_pages,
                kt_t, vt_t, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else {
            err = launch_decode_for_dim<__nv_bfloat16, 512>(
                q_t, pool, block_tables, num_sealed_pages, max_pages,
                kt_t, vt_t, num_tail_tokens, max_tail, batch_size, num_q_heads,
                sm_scale, v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        }
        if (err == cudaSuccess && num_splits > 1) {
            const unsigned red_threads = (pool->head_dim <= 128) ? 128u : 256u;
            s4x_kv_v1_paged_decode_reduce_bf16<<<(unsigned)(batch_size * num_q_heads), red_threads, 0, stream>>>(
                ws_ml, ws_o, batch_size, num_q_heads, pool->head_dim, num_splits, o_t
            );
            err = cudaGetLastError();
        }
    }
    return err;
}
