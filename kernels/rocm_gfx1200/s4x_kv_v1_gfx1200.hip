/*
 * S4X-KV v1 ROCm HIP Kernels for AMD RDNA 4 (gfx1200 / RX 9060 XT)
 * License: Apache-2.0
 *
 * Design highlights:
 *   - Wave32-native in-register FWHT-64 & FWHT-128 (zero LDS transpose, zero SFU)
 *   - Zero-bank-conflict 16-float Lloyd-Max centroid lookup in LDS (64 B)
 *   - R64^T linearity decode factorization: 1 FWHT-64 per 64-token page (not D)
 *   - GQA KV-head sharing: up to 4 query heads share a single coalesced KV page read
 *   - Split-K FlashDecoding across 32 CUs + single end-of-decode R_v^T unrotation
 *   - Zero scratch spill, zero VGPR/SGPR spill, zero compiler warnings under -Wall
 */

#include "s4x_kv_v1_gfx1200.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {

static constexpr int32_t kMaxSplits = 64;
static constexpr float kInvSqrt64  = 0.125f;
static constexpr float kInvSqrt128 = 0.088388346135616302490234375f; /* exact 1.0f / sqrtf(128.0f) = 0x3db504f3 */
static constexpr float kLog2E      = 1.44269504088896340736f;
static constexpr float kNegInf     = -1e30f;

__constant__ float c_lm4_centroids[16] = {
    -2.7359414f, -2.0729091f, -1.6221353f, -1.2602135f,
    -0.9459190f, -0.6596904f, -0.3900546f, -0.1291219f,
    +0.1291219f, +0.3900546f, +0.6596904f, +0.9459190f,
    +1.2602135f, +1.6221353f, +2.0729091f, +2.7359414f
};

__constant__ float c_lm4_midpoints[15] = {
    -2.4044251f, -1.8475223f, -1.4411744f, -1.1030662f,
    -0.8028047f, -0.5248725f, -0.2595882f, +0.0000000f,
    +0.2595882f, +0.5248725f, +0.8028047f, +1.1030662f,
    +1.4411744f, +1.8475223f, +2.4044251f
};

// ============================================================================
// 1. IEEE-754 FP16 / BF16 Conversion Helpers
// ============================================================================

__device__ __forceinline__ float u16_f16_to_f32(uint16_t h) {
    __half hv;
    memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
}

__device__ __forceinline__ uint16_t f32_to_u16_f16(float x) {
    __half hv = __float2half_rn(x);
    uint16_t h;
    memcpy(&h, &hv, sizeof(h));
    return h;
}

__device__ __forceinline__ float u16_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_u16_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

template <bool IS_BF16>
__device__ __forceinline__ float load_elem_f32(const uint16_t *ptr) {
    uint16_t raw = *ptr;
    if constexpr (IS_BF16) {
        return u16_bf16_to_f32(raw);
    } else {
        return u16_f16_to_f32(raw);
    }
}

template <bool IS_BF16>
__device__ __forceinline__ uint16_t store_elem_u16(float x) {
    if constexpr (IS_BF16) {
        return f32_to_u16_bf16(x);
    } else {
        return f32_to_u16_f16(x);
    }
}

// ============================================================================
// 2. Wave32 Reductions & Signed Walsh-Hadamard Transforms (RHT-64 / RHT-128)
// ============================================================================

template <int OFF>
__device__ __forceinline__ float wave32_shfl_xor_f32(float v) {
    constexpr int kPattern = (OFF << 10) | 0x1F;
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), kPattern));
}

__device__ __forceinline__ float wave32_readlane_f32(float v, int src_lane) {
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), src_lane));
}

/* Error-free FP32 double-float (48-bit mantissa, full-rate FP32, zero FP64) */
struct F32Pair {
    float hi;
    float lo;
};

__device__ __forceinline__ F32Pair f32_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return {s, e};
}

__device__ __forceinline__ F32Pair f32_pair_add(F32Pair a, F32Pair b) {
    F32Pair s = f32_two_sum(a.hi, b.hi);
    return f32_two_sum(s.hi, s.lo + a.lo + b.lo);
}

__device__ __forceinline__ F32Pair f32_two_prod_sq(float x) {
    float p = x * x;
    float e = fmaf(x, x, -p);
    return {p, e};
}

__device__ __forceinline__ float wave32_sum_hi_prec(F32Pair v) {
    F32Pair p16 = {wave32_shfl_xor_f32<16>(v.hi), wave32_shfl_xor_f32<16>(v.lo)};
    v = f32_pair_add(v, p16);
    F32Pair p8  = {wave32_shfl_xor_f32<8>(v.hi),  wave32_shfl_xor_f32<8>(v.lo)};
    v = f32_pair_add(v, p8);
    F32Pair p4  = {wave32_shfl_xor_f32<4>(v.hi),  wave32_shfl_xor_f32<4>(v.lo)};
    v = f32_pair_add(v, p4);
    F32Pair p2  = {wave32_shfl_xor_f32<2>(v.hi),  wave32_shfl_xor_f32<2>(v.lo)};
    v = f32_pair_add(v, p2);
    F32Pair p1  = {wave32_shfl_xor_f32<1>(v.hi),  wave32_shfl_xor_f32<1>(v.lo)};
    v = f32_pair_add(v, p1);
    return v.hi + v.lo;
}

__device__ __forceinline__ float wave32_sum_f32(float v) {
    v += wave32_shfl_xor_f32<16>(v);
    v += wave32_shfl_xor_f32<8>(v);
    v += wave32_shfl_xor_f32<4>(v);
    v += wave32_shfl_xor_f32<2>(v);
    v += wave32_shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float wave32_max_f32(float v) {
    v = fmaxf(v, wave32_shfl_xor_f32<16>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<8>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<4>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<2>(v));
    v = fmaxf(v, wave32_shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float mask64_sign_f32(uint64_t mask, int idx) {
    return ((mask >> idx) & 1ULL) ? 1.0f : -1.0f;
}

template <int OFF>
__device__ __forceinline__ void fwht_step2(float &v0, float &v1, int lane) {
    float o0 = wave32_shfl_xor_f32<OFF>(v0);
    float o1 = wave32_shfl_xor_f32<OFF>(v1);
    bool hi = (lane & OFF) != 0;
    v0 = hi ? (o0 - v0) : (v0 + o0);
    v1 = hi ? (o1 - v1) : (v1 + o1);
}

/* Exact Sylvester FWHT-64 in-register across Wave32: lane holds (x[2*l], x[2*l+1]) */
__device__ __forceinline__ void wave32_fwht64_core(float &v0, float &v1, int lane) {
    /* len = 1 */
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    v0 = a0;
    v1 = a1;
    /* len = 2, 4, 8, 16, 32 (single-instruction ds_swizzle_b32 per butterfly!) */
    fwht_step2<1>(v0, v1, lane);
    fwht_step2<2>(v0, v1, lane);
    fwht_step2<4>(v0, v1, lane);
    fwht_step2<8>(v0, v1, lane);
    fwht_step2<16>(v0, v1, lane);
    v0 *= kInvSqrt64;
    v1 *= kInvSqrt64;
}

__device__ __forceinline__ void wave32_rht64_fwd(float &v0, float &v1, int lane, uint64_t mask) {
    v0 *= mask64_sign_f32(mask, 2 * lane);
    v1 *= mask64_sign_f32(mask, 2 * lane + 1);
    wave32_fwht64_core(v0, v1, lane);
}

__device__ __forceinline__ void wave32_rht64_inv(float &v0, float &v1, int lane, uint64_t mask) {
    wave32_fwht64_core(v0, v1, lane);
    v0 *= mask64_sign_f32(mask, 2 * lane);
    v1 *= mask64_sign_f32(mask, 2 * lane + 1);
}

template <int OFF>
__device__ __forceinline__ void fwht_step4(float &v0, float &v1, float &v2, float &v3, int lane) {
    float o0 = wave32_shfl_xor_f32<OFF>(v0);
    float o1 = wave32_shfl_xor_f32<OFF>(v1);
    float o2 = wave32_shfl_xor_f32<OFF>(v2);
    float o3 = wave32_shfl_xor_f32<OFF>(v3);
    bool hi = (lane & OFF) != 0;
    v0 = hi ? (o0 - v0) : (v0 + o0);
    v1 = hi ? (o1 - v1) : (v1 + o1);
    v2 = hi ? (o2 - v2) : (v2 + o2);
    v3 = hi ? (o3 - v3) : (v3 + o3);
}

/* Exact Sylvester FWHT-128 in-register across Wave32: lane holds (x[4*l + 0..3]) */
__device__ __forceinline__ void wave32_fwht128_core(
    float &v0, float &v1, float &v2, float &v3, int lane
) {
    /* len = 1 */
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    /* len = 2 */
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
    /* len = 4, 8, 16, 32, 64 */
    fwht_step4<1>(v0, v1, v2, v3, lane);
    fwht_step4<2>(v0, v1, v2, v3, lane);
    fwht_step4<4>(v0, v1, v2, v3, lane);
    fwht_step4<8>(v0, v1, v2, v3, lane);
    fwht_step4<16>(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

__device__ __forceinline__ void wave32_rht128_fwd(
    float &v0, float &v1, float &v2, float &v3,
    int lane, uint64_t mask_lo, uint64_t mask_hi
) {
    uint64_t m = (lane < 16) ? mask_lo : mask_hi;
    int sh = (lane & 15) * 4;
    v0 *= mask64_sign_f32(m, sh + 0);
    v1 *= mask64_sign_f32(m, sh + 1);
    v2 *= mask64_sign_f32(m, sh + 2);
    v3 *= mask64_sign_f32(m, sh + 3);
    wave32_fwht128_core(v0, v1, v2, v3, lane);
}

__device__ __forceinline__ void wave32_rht128_inv(
    float &v0, float &v1, float &v2, float &v3,
    int lane, uint64_t mask_lo, uint64_t mask_hi
) {
    wave32_fwht128_core(v0, v1, v2, v3, lane);
    uint64_t m = (lane < 16) ? mask_lo : mask_hi;
    int sh = (lane & 15) * 4;
    v0 *= mask64_sign_f32(m, sh + 0);
    v1 *= mask64_sign_f32(m, sh + 1);
    v2 *= mask64_sign_f32(m, sh + 2);
    v3 *= mask64_sign_f32(m, sh + 3);
}

/* Exact 4-step Lloyd-Max midpoint snap matching reference s4x_kv_snap_lm4 */
__device__ __forceinline__ uint8_t snap_lm4_lds(float xn, const float *__restrict__ s_mid) {
    uint32_t lo = (xn >= s_mid[7]) ? 8u : 0u;
    lo += (xn >= s_mid[lo + 3u]) ? 4u : 0u;
    lo += (xn >= s_mid[lo + 1u]) ? 2u : 0u;
    lo += (xn >= s_mid[lo])      ? 1u : 0u;
    return static_cast<uint8_t>(lo);
}

// ============================================================================
// 3. Bit-Exact Page-64 Seal Kernel (K + V unified single launch)
// ============================================================================

template <bool IS_BF16, int HEAD_DIM>
__global__ __launch_bounds__(256, 4)
void s4x_kv_v1_seal_page64_kernel(
    const uint16_t *__restrict__ k_in,
    const uint16_t *__restrict__ v_in,
    const int32_t  *__restrict__ dst_page_ids,
    uint8_t        *__restrict__ pool_k_q,
    uint16_t       *__restrict__ pool_k_mu,
    uint16_t       *__restrict__ pool_k_rms,
    uint8_t        *__restrict__ pool_v_q,
    uint16_t       *__restrict__ pool_v_rms,
    int32_t num_pages_cap,
    int32_t num_kv_heads
) {
    constexpr int32_t kKBlocksPerHead = HEAD_DIM / 32;
    constexpr int32_t kRotV = (HEAD_DIM % 128 == 0) ? 128 : 64;
    constexpr int32_t kVGroups = HEAD_DIM / kRotV;

    const int32_t ph = static_cast<int32_t>(blockIdx.y);
    const int32_t seal_idx = ph / num_kv_heads;
    const int32_t kv_head  = ph - seal_idx * num_kv_heads;
    const int32_t dst_pid  = dst_page_ids ? dst_page_ids[seal_idx] : seal_idx;
    if (dst_pid < 0 || dst_pid >= num_pages_cap) return;

    const size_t src_head_base = static_cast<size_t>(ph);
    const size_t dst_head_base = static_cast<size_t>(dst_pid) * static_cast<size_t>(num_kv_heads)
                               + static_cast<size_t>(kv_head);

    __shared__ float s_mid[16];
    __shared__ float s_k[32][65]; /* padded to 65 floats for 0 LDS bank conflicts */

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (tid < 15) {
        s_mid[tid] = c_lm4_midpoints[tid];
    }

    const int32_t bx = static_cast<int32_t>(blockIdx.x);

    if (bx < kKBlocksPerHead) {
        /* --- Key seal: 32 channels x 64 tokens --- */
        const int32_t d0 = bx * 32;
        const uint16_t *k_head = k_in + src_head_base * 64u * static_cast<size_t>(HEAD_DIM);

        /* Coalesced load of [64 tokens, 32 channels] -> transpose into s_k[32][65] */
        #pragma unroll
        for (int t_blk = 0; t_blk < 64; t_blk += 8) {
            int t = t_blk + wave;
            float val = load_elem_f32<IS_BF16>(k_head + static_cast<size_t>(t) * HEAD_DIM + d0 + lane);
            s_k[lane][t] = val;
        }
        __syncthreads();

        uint8_t  *dst_kq   = pool_k_q   + dst_head_base * static_cast<size_t>(HEAD_DIM) * 32u;
        uint16_t *dst_kmu  = pool_k_mu  + dst_head_base * static_cast<size_t>(HEAD_DIM);
        uint16_t *dst_krms = pool_k_rms + dst_head_base * static_cast<size_t>(HEAD_DIM);

        #pragma unroll
        for (int c_off = 0; c_off < 32; c_off += 8) {
            int c = c_off + wave;
            int d = d0 + c;
            float x0 = s_k[c][2 * lane + 0];
            float x1 = s_k[c][2 * lane + 1];

            float sum = wave32_sum_hi_prec(f32_two_sum(x0, x1));
            uint16_t mu_h = f32_to_u16_f16(sum * (1.0f / 64.0f));
            float mu = u16_f16_to_f32(mu_h);

            float kr0 = x0 - mu;
            float kr1 = x1 - mu;
            wave32_rht64_fwd(kr0, kr1, lane, S4X_KV_V1_SIGN_K64);

            float sq = wave32_sum_hi_prec(f32_pair_add(f32_two_prod_sq(kr0), f32_two_prod_sq(kr1)));
            float rms_raw = sqrtf(sq * (1.0f / 64.0f));
            if (rms_raw < S4X_KV_V1_RMS_EPS) rms_raw = S4X_KV_V1_RMS_EPS;
            uint16_t rms_h = f32_to_u16_f16(rms_raw);
            float rms = u16_f16_to_f32(rms_h);
            if (rms < S4X_KV_V1_RMS_EPS) rms = S4X_KV_V1_RMS_EPS;

            float inv_rms = 1.0f / rms;
            uint8_t lo = snap_lm4_lds(kr0 * inv_rms, s_mid);
            uint8_t hi = snap_lm4_lds(kr1 * inv_rms, s_mid);
            dst_kq[static_cast<size_t>(d) * 32u + static_cast<size_t>(lane)] =
                static_cast<uint8_t>(lo | (hi << 4));

            if (lane == 0) {
                dst_kmu[d]  = mu_h;
                dst_krms[d] = rms_h;
            }
        }
    } else {
        /* --- Value seal: 8 tokens per workgroup (1 Wave32 per token) --- */
        __syncthreads();
        const int32_t t_base = (bx - kKBlocksPerHead) * 8;
        const int32_t t = t_base + wave;
        if (t >= 64) return;

        const uint16_t *v_row = v_in + (src_head_base * 64u + static_cast<size_t>(t)) * static_cast<size_t>(HEAD_DIM);
        uint8_t  *dst_vq   = pool_v_q   + (dst_head_base * 64u + static_cast<size_t>(t)) * static_cast<size_t>(HEAD_DIM / 2);
        uint16_t *dst_vrms = pool_v_rms + (dst_head_base * 64u + static_cast<size_t>(t)) * static_cast<size_t>(kVGroups);

        if constexpr (kRotV == 128) {
            #pragma unroll
            for (int g = 0; g < kVGroups; ++g) {
                const uint16_t *blk = v_row + g * 128 + lane * 4;
                uint2 raw4 = *reinterpret_cast<const uint2 *>(blk);
                uint16_t r0 = static_cast<uint16_t>(raw4.x & 0xFFFFu);
                uint16_t r1 = static_cast<uint16_t>(raw4.x >> 16);
                uint16_t r2 = static_cast<uint16_t>(raw4.y & 0xFFFFu);
                uint16_t r3 = static_cast<uint16_t>(raw4.y >> 16);

                float v0 = IS_BF16 ? u16_bf16_to_f32(r0) : u16_f16_to_f32(r0);
                float v1 = IS_BF16 ? u16_bf16_to_f32(r1) : u16_f16_to_f32(r1);
                float v2 = IS_BF16 ? u16_bf16_to_f32(r2) : u16_f16_to_f32(r2);
                float v3 = IS_BF16 ? u16_bf16_to_f32(r3) : u16_f16_to_f32(r3);

                wave32_rht128_fwd(v0, v1, v2, v3, lane, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);

                F32Pair sq01 = f32_pair_add(f32_two_prod_sq(v0), f32_two_prod_sq(v1));
                F32Pair sq23 = f32_pair_add(f32_two_prod_sq(v2), f32_two_prod_sq(v3));
                float sq = wave32_sum_hi_prec(f32_pair_add(sq01, sq23));
                float rms_raw = sqrtf(sq * (1.0f / 128.0f));
                if (rms_raw < S4X_KV_V1_RMS_EPS) rms_raw = S4X_KV_V1_RMS_EPS;
                uint16_t rms_h = f32_to_u16_f16(rms_raw);
                float rms = u16_f16_to_f32(rms_h);
                if (rms < S4X_KV_V1_RMS_EPS) rms = S4X_KV_V1_RMS_EPS;

                float inv_rms = 1.0f / rms;
                uint8_t b0 = static_cast<uint8_t>(snap_lm4_lds(v0 * inv_rms, s_mid)
                                                | (snap_lm4_lds(v1 * inv_rms, s_mid) << 4));
                uint8_t b1 = static_cast<uint8_t>(snap_lm4_lds(v2 * inv_rms, s_mid)
                                                | (snap_lm4_lds(v3 * inv_rms, s_mid) << 4));
                uint16_t packed2 = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
                reinterpret_cast<uint16_t *>(dst_vq + g * 64)[lane] = packed2;

                if (lane == 0) {
                    dst_vrms[g] = rms_h;
                }
            }
        } else {
            /* rot_v == 64 (HEAD_DIM == 64) */
            const uint16_t *blk = v_row + lane * 2;
            uint32_t raw2 = *reinterpret_cast<const uint32_t *>(blk);
            uint16_t r0 = static_cast<uint16_t>(raw2 & 0xFFFFu);
            uint16_t r1 = static_cast<uint16_t>(raw2 >> 16);

            float v0 = IS_BF16 ? u16_bf16_to_f32(r0) : u16_f16_to_f32(r0);
            float v1 = IS_BF16 ? u16_bf16_to_f32(r1) : u16_f16_to_f32(r1);

            wave32_rht64_fwd(v0, v1, lane, S4X_KV_V1_SIGN_V64);

            float sq = wave32_sum_hi_prec(f32_pair_add(f32_two_prod_sq(v0), f32_two_prod_sq(v1)));
            float rms_raw = sqrtf(sq * (1.0f / 64.0f));
            if (rms_raw < S4X_KV_V1_RMS_EPS) rms_raw = S4X_KV_V1_RMS_EPS;
            uint16_t rms_h = f32_to_u16_f16(rms_raw);
            float rms = u16_f16_to_f32(rms_h);
            if (rms < S4X_KV_V1_RMS_EPS) rms = S4X_KV_V1_RMS_EPS;

            float inv_rms = 1.0f / rms;
            uint8_t lo = snap_lm4_lds(v0 * inv_rms, s_mid);
            uint8_t hi = snap_lm4_lds(v1 * inv_rms, s_mid);
            dst_vq[lane] = static_cast<uint8_t>(lo | (hi << 4));

            if (lane == 0) {
                dst_vrms[0] = rms_h;
            }
        }
    }
}

// ============================================================================
// 4. S4X-KV v1 Paged Decode: Stage 1 (GQA Split-K FlashDecoding over Pages)
// ============================================================================

/*
 * Process one sealed 64-token page for up to G_BLK query heads simultaneously
 * inside a single Wave32. Zero SFU in K/V inner loops; 1 FWHT-64 per Q-head.
 */
template <int HEAD_DIM, int G_BLK>
__device__ __forceinline__ void decode_sealed_page_wave32(
    int32_t pid,
    int32_t kv_head,
    int32_t num_kv_heads,
    const uint8_t  *__restrict__ pool_k_q,
    const uint16_t *__restrict__ pool_k_mu,
    const uint16_t *__restrict__ pool_k_rms,
    const uint8_t  *__restrict__ pool_v_q,
    const uint16_t *__restrict__ pool_v_rms,
    const float    *__restrict__ s_q,     /* [G_BLK * HEAD_DIM] */
    const float    *__restrict__ s_lm4,   /* [16] zero-bank-conflict LDS LUT */
    float sm_scale,
    int lane,
    float (&m_run)[G_BLK],
    float (&l_run)[G_BLK],
    float (&acc_rot)[G_BLK][HEAD_DIM / 32]
) {
    constexpr int32_t kRotV = (HEAD_DIM % 128 == 0) ? 128 : 64;
    constexpr int32_t kVGroups = HEAD_DIM / kRotV;
    constexpr int32_t kAccPerLane = HEAD_DIM / 32;

    const size_t head_base = static_cast<size_t>(pid) * static_cast<size_t>(num_kv_heads)
                           + static_cast<size_t>(kv_head);

    const uint32_t *kq_u32 = reinterpret_cast<const uint32_t *>(
        pool_k_q + head_base * static_cast<size_t>(HEAD_DIM) * 32u);
    const uint16_t *kmu  = pool_k_mu  + head_base * static_cast<size_t>(HEAD_DIM);
    const uint16_t *krms = pool_k_rms + head_base * static_cast<size_t>(HEAD_DIM);
    const uint8_t  *vq   = pool_v_q   + head_base * 64u * static_cast<size_t>(HEAD_DIM / 2);
    const uint16_t *vrms = pool_v_rms + head_base * 64u * static_cast<size_t>(kVGroups);

    /* ---- Phase K: 4 row-groups (rg = lane & 3) x 8 token-chunks (tc = lane >> 2) ---- */
    const int rg = lane & 3;
    const int tc = lane >> 2;

    float acc_k[G_BLK][8];
    float bias_part[G_BLK];
    #pragma unroll
    for (int g = 0; g < G_BLK; ++g) {
        bias_part[g] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc_k[g][j] = 0.0f;
    }

    #pragma unroll 1
    for (int d_blk = 0; d_blk < HEAD_DIM; d_blk += 4) {
        const int d = d_blk + rg;
        const uint32_t packed = kq_u32[d * 8 + tc];
        const float mu_d  = u16_f16_to_f32(kmu[d]);
        const float rms_d = u16_f16_to_f32(krms[d]);

        /* Zero-bank-conflict 16-float LDS lookup for 8 rotated tokens */
        const float c0 = s_lm4[(packed >>  0) & 0xFu];
        const float c1 = s_lm4[(packed >>  4) & 0xFu];
        const float c2 = s_lm4[(packed >>  8) & 0xFu];
        const float c3 = s_lm4[(packed >> 12) & 0xFu];
        const float c4 = s_lm4[(packed >> 16) & 0xFu];
        const float c5 = s_lm4[(packed >> 20) & 0xFu];
        const float c6 = s_lm4[(packed >> 24) & 0xFu];
        const float c7 = s_lm4[(packed >> 28) & 0xFu];

        #pragma unroll
        for (int g = 0; g < G_BLK; ++g) {
            const float qd = s_q[g * HEAD_DIM + d];
            bias_part[g] = fmaf(qd, mu_d, bias_part[g]);
            const float qr = qd * rms_d;
            acc_k[g][0] = fmaf(qr, c0, acc_k[g][0]);
            acc_k[g][1] = fmaf(qr, c1, acc_k[g][1]);
            acc_k[g][2] = fmaf(qr, c2, acc_k[g][2]);
            acc_k[g][3] = fmaf(qr, c3, acc_k[g][3]);
            acc_k[g][4] = fmaf(qr, c4, acc_k[g][4]);
            acc_k[g][5] = fmaf(qr, c5, acc_k[g][5]);
            acc_k[g][6] = fmaf(qr, c6, acc_k[g][6]);
            acc_k[g][7] = fmaf(qr, c7, acc_k[g][7]);
        }
    }

    /* Reduce across the 4 row-groups (rg = 0..3 -> 1-insn ds_swizzle!) + 1 FWHT-64 + online softmax */
    float p0[G_BLK];
    float p1[G_BLK];
    #pragma unroll
    for (int g = 0; g < G_BLK; ++g) {
        float b = bias_part[g];
        b += wave32_shfl_xor_f32<1>(b);
        b += wave32_shfl_xor_f32<2>(b);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc_k[g][j];
            v += wave32_shfl_xor_f32<1>(v);
            v += wave32_shfl_xor_f32<2>(v);
            acc_k[g][j] = v;
        }

        /* Lane (tc*4 + rg) directly selects its pair (2*lane, 2*lane+1) — zero transpose! */
        float r0 = (rg == 0) ? acc_k[g][0] : ((rg == 1) ? acc_k[g][2] : ((rg == 2) ? acc_k[g][4] : acc_k[g][6]));
        float r1 = (rg == 0) ? acc_k[g][1] : ((rg == 1) ? acc_k[g][3] : ((rg == 2) ? acc_k[g][5] : acc_k[g][7]));

        /* Single RHT-64^T per page per Q-head */
        wave32_rht64_inv(r0, r1, lane, S4X_KV_V1_SIGN_K64);

        const float s0 = (r0 + b) * sm_scale;
        const float s1 = (r1 + b) * sm_scale;

        const float page_max = wave32_max_f32(fmaxf(s0, s1));
        const float m_old = m_run[g];
        const float m_new = fmaxf(m_old, page_max);
        const float alpha = (l_run[g] > 0.0f) ? exp2f((m_old - m_new) * kLog2E) : 0.0f;

        const float e0 = exp2f((s0 - m_new) * kLog2E);
        const float e1 = exp2f((s1 - m_new) * kLog2E);
        const float page_sum = wave32_sum_f32(e0 + e1);

        l_run[g] = l_run[g] * alpha + page_sum;
        m_run[g] = m_new;

        if (alpha != 1.0f) {
            #pragma unroll
            for (int i = 0; i < kAccPerLane; ++i) {
                acc_rot[g][i] *= alpha;
            }
        }
        p0[g] = e0;
        p1[g] = e1;
    }

    /* ---- Phase V: Coalesced V-nibble read + v_readlane_b32 (<= 96 VGPRs, 16 waves/SIMD) ---- */
    if constexpr (kRotV == 128) {
        #pragma unroll 1
        for (int k = 0; k < 32; ++k) {
            const int t0 = 2 * k;
            const int t1 = 2 * k + 1;

            float w0[G_BLK], w1[G_BLK];
            #pragma unroll
            for (int g = 0; g < G_BLK; ++g) {
                w0[g] = wave32_readlane_f32(p0[g], k);
                w1[g] = wave32_readlane_f32(p1[g], k);
            }

            #pragma unroll
            for (int vg = 0; vg < kVGroups; ++vg) {
                const float rms0 = u16_f16_to_f32(vrms[t0 * kVGroups + vg]);
                const float rms1 = u16_f16_to_f32(vrms[t1 * kVGroups + vg]);

                const uint16_t raw0 = reinterpret_cast<const uint16_t *>(vq + t0 * (HEAD_DIM / 2) + vg * 64)[lane];
                const uint16_t raw1 = reinterpret_cast<const uint16_t *>(vq + t1 * (HEAD_DIM / 2) + vg * 64)[lane];

                const float a0 = s_lm4[(raw0 >>  0) & 0xFu];
                const float a1 = s_lm4[(raw0 >>  4) & 0xFu];
                const float a2 = s_lm4[(raw0 >>  8) & 0xFu];
                const float a3 = s_lm4[(raw0 >> 12) & 0xFu];

                const float b0 = s_lm4[(raw1 >>  0) & 0xFu];
                const float b1 = s_lm4[(raw1 >>  4) & 0xFu];
                const float b2 = s_lm4[(raw1 >>  8) & 0xFu];
                const float b3 = s_lm4[(raw1 >> 12) & 0xFu];

                const int base_i = vg * 4;
                #pragma unroll
                for (int g = 0; g < G_BLK; ++g) {
                    const float wr0 = w0[g] * rms0;
                    const float wr1 = w1[g] * rms1;
                    acc_rot[g][base_i + 0] = fmaf(wr1, b0, fmaf(wr0, a0, acc_rot[g][base_i + 0]));
                    acc_rot[g][base_i + 1] = fmaf(wr1, b1, fmaf(wr0, a1, acc_rot[g][base_i + 1]));
                    acc_rot[g][base_i + 2] = fmaf(wr1, b2, fmaf(wr0, a2, acc_rot[g][base_i + 2]));
                    acc_rot[g][base_i + 3] = fmaf(wr1, b3, fmaf(wr0, a3, acc_rot[g][base_i + 3]));
                }
            }
        }
    } else {
        /* HEAD_DIM == 64, rot_v == 64, 1 byte per lane per token */
        #pragma unroll 1
        for (int k = 0; k < 32; ++k) {
            const int t0 = 2 * k;
            const int t1 = 2 * k + 1;

            const float rms0 = u16_f16_to_f32(vrms[t0]);
            const float rms1 = u16_f16_to_f32(vrms[t1]);
            const uint8_t raw0 = vq[t0 * 32 + lane];
            const uint8_t raw1 = vq[t1 * 32 + lane];

            const float a0 = s_lm4[raw0 & 0xFu];
            const float a1 = s_lm4[(raw0 >> 4) & 0xFu];
            const float b0 = s_lm4[raw1 & 0xFu];
            const float b1 = s_lm4[(raw1 >> 4) & 0xFu];

            #pragma unroll
            for (int g = 0; g < G_BLK; ++g) {
                const float wr0 = wave32_readlane_f32(p0[g], k) * rms0;
                const float wr1 = wave32_readlane_f32(p1[g], k) * rms1;
                acc_rot[g][0] = fmaf(wr1, b0, fmaf(wr0, a0, acc_rot[g][0]));
                acc_rot[g][1] = fmaf(wr1, b1, fmaf(wr0, a1, acc_rot[g][1]));
            }
        }
    }
}

/*
 * Stage 1 Kernel: 4 Wave32s (128 threads) per workgroup.
 * Grid: (num_splits, num_kv_heads * q_tiles, batch_size)
 * Writes per-split partial (m, l, acc_rot[HEAD_DIM]) to workspace:
 *   ws_stride_head = num_splits * (HEAD_DIM + 2)
 */
template <bool IS_BF16, int HEAD_DIM, int G_BLK>
__global__ __launch_bounds__(128, 4)
void s4x_kv_v1_decode_stage1_kernel(
    const uint16_t *__restrict__ d_q,
    const uint8_t  *__restrict__ pool_k_q,
    const uint16_t *__restrict__ pool_k_mu,
    const uint16_t *__restrict__ pool_k_rms,
    const uint8_t  *__restrict__ pool_v_q,
    const uint16_t *__restrict__ pool_v_rms,
    const int32_t  *__restrict__ d_block_tables,
    int32_t max_pages_per_seq,
    const int32_t  *__restrict__ d_num_sealed_pages,
    int32_t num_pages_cap,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t q_tiles,
    int32_t num_splits,
    float sm_scale,
    float *__restrict__ d_workspace
) {
    constexpr int kNW = 4;
    constexpr int kAccPerLane = HEAD_DIM / 32;

    const int32_t split_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t hq_block  = static_cast<int32_t>(blockIdx.y);
    const int32_t batch_idx = static_cast<int32_t>(blockIdx.z);

    const int32_t kv_head = hq_block / q_tiles;
    const int32_t q_tile  = hq_block - kv_head * q_tiles;
    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t q_head_base = kv_head * gqa_ratio + q_tile * G_BLK;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_lm4[16];
    __shared__ float s_q[G_BLK * HEAD_DIM];
    __shared__ float s_red_m[kNW];
    __shared__ float s_red_l[kNW];
    __shared__ float s_red_acc[kNW * HEAD_DIM];

    if (tid < 16) {
        s_lm4[tid] = c_lm4_centroids[tid];
    }

    int32_t n_pages = d_num_sealed_pages ? d_num_sealed_pages[batch_idx] : 0;
    if (n_pages > max_pages_per_seq) n_pages = max_pages_per_seq;
    if (n_pages < 0) n_pages = 0;
    const int32_t pages_per_split = (n_pages + num_splits - 1) / num_splits;
    const int32_t p_start = split_idx * pages_per_split;
    int32_t p_end = p_start + pages_per_split;
    if (p_end > n_pages) p_end = n_pages;

    /* Load Q heads for this GQA tile into LDS */
    for (int idx = tid; idx < G_BLK * HEAD_DIM; idx += 128) {
        int g = idx / HEAD_DIM;
        int d = idx - g * HEAD_DIM;
        int32_t qh = q_head_base + g;
        float qv = 0.0f;
        if (qh < (kv_head + 1) * gqa_ratio) {
            const size_t q_off = (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads)
                                + static_cast<size_t>(qh)) * static_cast<size_t>(HEAD_DIM)
                                + static_cast<size_t>(d);
            qv = load_elem_f32<IS_BF16>(d_q + q_off);
        }
        s_q[idx] = qv;
    }
    __syncthreads();

    float m_run[G_BLK];
    float l_run[G_BLK];
    float acc_rot[G_BLK][kAccPerLane];
    #pragma unroll
    for (int g = 0; g < G_BLK; ++g) {
        m_run[g] = kNegInf;
        l_run[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < kAccPerLane; ++i) acc_rot[g][i] = 0.0f;
    }

    if (p_start < p_end) {
        const int32_t *bt_row = d_block_tables + static_cast<size_t>(batch_idx) * static_cast<size_t>(max_pages_per_seq);
        for (int32_t pi = p_start + wave; pi < p_end; pi += kNW) {
            const int32_t pid = bt_row[pi];
            if (pid < 0 || pid >= num_pages_cap) continue;
            decode_sealed_page_wave32<HEAD_DIM, G_BLK>(
                pid, kv_head, num_kv_heads,
                pool_k_q, pool_k_mu, pool_k_rms, pool_v_q, pool_v_rms,
                s_q, s_lm4, sm_scale, lane, m_run, l_run, acc_rot);
        }
    }

    /* Reduce the 4 waves per Q-head in LDS and store to workspace */
    const size_t split_elems = static_cast<size_t>(HEAD_DIM + 2);
    for (int g = 0; g < G_BLK; ++g) {
        const int32_t qh = q_head_base + g;
        if (qh >= (kv_head + 1) * gqa_ratio) continue;

        if (lane == 0) {
            s_red_m[wave] = m_run[g];
            s_red_l[wave] = l_run[g];
        }
        #pragma unroll
        for (int i = 0; i < kAccPerLane; ++i) {
            int d_idx;
            if constexpr (HEAD_DIM == 64) {
                d_idx = lane * 2 + i;
            } else {
                int vg = i >> 2;
                int sub = i & 3;
                d_idx = vg * 128 + lane * 4 + sub;
            }
            s_red_acc[wave * HEAD_DIM + d_idx] = acc_rot[g][i];
        }
        __syncthreads();

        if (wave == 0) {
            float m0 = s_red_m[0], l0 = s_red_l[0];
            float m1 = s_red_m[1], l1 = s_red_l[1];
            float m2 = s_red_m[2], l2 = s_red_l[2];
            float m3 = s_red_m[3], l3 = s_red_l[3];

            float m_max = kNegInf;
            if (l0 > 0.0f) m_max = fmaxf(m_max, m0);
            if (l1 > 0.0f) m_max = fmaxf(m_max, m1);
            if (l2 > 0.0f) m_max = fmaxf(m_max, m2);
            if (l3 > 0.0f) m_max = fmaxf(m_max, m3);

            float w0 = (l0 > 0.0f) ? exp2f((m0 - m_max) * kLog2E) : 0.0f;
            float w1 = (l1 > 0.0f) ? exp2f((m1 - m_max) * kLog2E) : 0.0f;
            float w2 = (l2 > 0.0f) ? exp2f((m2 - m_max) * kLog2E) : 0.0f;
            float w3 = (l3 > 0.0f) ? exp2f((m3 - m_max) * kLog2E) : 0.0f;
            float l_tot = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3;

            const size_t ws_base =
                ((static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(qh))
                 * static_cast<size_t>(num_splits) + static_cast<size_t>(split_idx)) * split_elems;

            if (lane == 0) {
                d_workspace[ws_base + 0] = m_max;
                d_workspace[ws_base + 1] = l_tot;
            }
            for (int d = lane; d < HEAD_DIM; d += 32) {
                float acc = w0 * s_red_acc[0 * HEAD_DIM + d]
                          + w1 * s_red_acc[1 * HEAD_DIM + d]
                          + w2 * s_red_acc[2 * HEAD_DIM + d]
                          + w3 * s_red_acc[3 * HEAD_DIM + d];
                d_workspace[ws_base + 2 + d] = acc;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Stage 2 Kernel: Merge Splits + Unquantized Tail + Final R_v^T Unrotation
// ============================================================================

template <bool IS_BF16, int HEAD_DIM>
__global__ __launch_bounds__(32, 8)
void s4x_kv_v1_decode_stage2_kernel(
    const uint16_t *__restrict__ d_q,
    const float    *__restrict__ d_workspace,
    int32_t num_splits,
    const uint16_t *__restrict__ d_k_tail,
    const uint16_t *__restrict__ d_v_tail,
    int32_t max_tail_tokens,
    const int32_t  *__restrict__ d_num_tail_tokens,
    uint16_t       *__restrict__ d_out,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    float sm_scale,
    int32_t v_skip_unrot
) {
    constexpr int32_t kRotV = (HEAD_DIM % 128 == 0) ? 128 : 64;
    constexpr int32_t kVGroups = HEAD_DIM / kRotV;
    constexpr int32_t kPerLane = HEAD_DIM / 32;

    const int32_t qh        = static_cast<int32_t>(blockIdx.x);
    const int32_t batch_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t kv_head   = qh / gqa_ratio;
    const int lane          = static_cast<int>(threadIdx.x);

    float acc_rot[kPerLane];
    float acc_raw[kPerLane];
    #pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        acc_rot[i] = 0.0f;
        acc_raw[i] = 0.0f;
    }

    float m_max = kNegInf;
    float l_tot = 0.0f;

    /* 1. Merge split-K partials from workspace */
    if (d_workspace && num_splits > 0) {
        const size_t split_elems = static_cast<size_t>(HEAD_DIM + 2);
        const size_t head_ws_base =
            (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(qh))
            * static_cast<size_t>(num_splits) * split_elems;

        for (int32_t s = 0; s < num_splits; ++s) {
            const float *ws = d_workspace + head_ws_base + static_cast<size_t>(s) * split_elems;
            const float ls = ws[1];
            if (ls > 0.0f) {
                m_max = fmaxf(m_max, ws[0]);
            }
        }
        for (int32_t s = 0; s < num_splits; ++s) {
            const float *ws = d_workspace + head_ws_base + static_cast<size_t>(s) * split_elems;
            const float ls = ws[1];
            if (ls > 0.0f) {
                const float w = exp2f((ws[0] - m_max) * kLog2E);
                l_tot += w * ls;
                const float *ws_acc = ws + 2;
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) {
                    int d_idx;
                    if constexpr (HEAD_DIM == 64) {
                        d_idx = lane * 2 + i;
                    } else {
                        d_idx = (i >> 2) * 128 + lane * 4 + (i & 3);
                    }
                    acc_rot[i] = fmaf(w, ws_acc[d_idx], acc_rot[i]);
                }
            }
        }
    }

    /* 2. Optional unquantized tail tokens (sink + recent window) */
    const int32_t n_tail = (d_num_tail_tokens && max_tail_tokens > 0) ? d_num_tail_tokens[batch_idx] : 0;
    if (n_tail > 0 && d_k_tail && d_v_tail) {
        const size_t q_base = (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads)
                             + static_cast<size_t>(qh)) * static_cast<size_t>(HEAD_DIM);
        float q_reg[kPerLane];
        #pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
            q_reg[i] = load_elem_f32<IS_BF16>(d_q + q_base + d_idx);
        }

        const size_t tail_head_base =
            (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kv_head))
            * static_cast<size_t>(max_tail_tokens) * static_cast<size_t>(HEAD_DIM);

        const int32_t tail_lim = (n_tail <= max_tail_tokens) ? n_tail : max_tail_tokens;
        for (int32_t ti = 0; ti < tail_lim; ++ti) {
            const uint16_t *kt = d_k_tail + tail_head_base + static_cast<size_t>(ti) * static_cast<size_t>(HEAD_DIM);
            const uint16_t *vt = d_v_tail + tail_head_base + static_cast<size_t>(ti) * static_cast<size_t>(HEAD_DIM);

            float dot_part = 0.0f;
            #pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
                dot_part = fmaf(q_reg[i], load_elem_f32<IS_BF16>(kt + d_idx), dot_part);
            }
            const float sc = wave32_sum_f32(dot_part) * sm_scale;
            const float m_new = (l_tot > 0.0f) ? fmaxf(m_max, sc) : sc;
            const float alpha = (l_tot > 0.0f) ? exp2f((m_max - m_new) * kLog2E) : 0.0f;
            const float p     = exp2f((sc - m_new) * kLog2E);

            l_tot = l_tot * alpha + p;
            m_max = m_new;

            #pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
                acc_rot[i] *= alpha;
                acc_raw[i] = fmaf(p, load_elem_f32<IS_BF16>(vt + d_idx), acc_raw[i] * alpha);
            }
        }
    }

    /* 3. Final normalization + single R_v^T unrotation (or R_v on tail if v_skip_unrot == 1) */
    uint16_t *out_ptr = d_out + (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads)
                               + static_cast<size_t>(qh)) * static_cast<size_t>(HEAD_DIM);

    if (l_tot <= 0.0f) {
        #pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
            out_ptr[d_idx] = 0;
        }
        return;
    }

    const float inv_l = 1.0f / l_tot;
    #pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        acc_rot[i] *= inv_l;
        acc_raw[i] *= inv_l;
    }

    if constexpr (kRotV == 128) {
        #pragma unroll
        for (int vg = 0; vg < kVGroups; ++vg) {
            float r0 = acc_rot[vg * 4 + 0];
            float r1 = acc_rot[vg * 4 + 1];
            float r2 = acc_rot[vg * 4 + 2];
            float r3 = acc_rot[vg * 4 + 3];
            float u0 = acc_raw[vg * 4 + 0];
            float u1 = acc_raw[vg * 4 + 1];
            float u2 = acc_raw[vg * 4 + 2];
            float u3 = acc_raw[vg * 4 + 3];

            if (v_skip_unrot == 0) {
                wave32_rht128_inv(r0, r1, r2, r3, lane, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
                r0 += u0; r1 += u1; r2 += u2; r3 += u3;
            } else if (n_tail > 0) {
                wave32_rht128_fwd(u0, u1, u2, u3, lane, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
                r0 += u0; r1 += u1; r2 += u2; r3 += u3;
            }

            uint16_t o0 = store_elem_u16<IS_BF16>(r0);
            uint16_t o1 = store_elem_u16<IS_BF16>(r1);
            uint16_t o2 = store_elem_u16<IS_BF16>(r2);
            uint16_t o3 = store_elem_u16<IS_BF16>(r3);
            uint2 pack;
            pack.x = static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16);
            pack.y = static_cast<uint32_t>(o2) | (static_cast<uint32_t>(o3) << 16);
            *reinterpret_cast<uint2 *>(out_ptr + vg * 128 + lane * 4) = pack;
        }
    } else {
        float r0 = acc_rot[0], r1 = acc_rot[1];
        float u0 = acc_raw[0], u1 = acc_raw[1];
        if (v_skip_unrot == 0) {
            wave32_rht64_inv(r0, r1, lane, S4X_KV_V1_SIGN_V64);
            r0 += u0; r1 += u1;
        } else if (n_tail > 0) {
            wave32_rht64_fwd(u0, u1, lane, S4X_KV_V1_SIGN_V64);
            r0 += u0; r1 += u1;
        }
        uint16_t o0 = store_elem_u16<IS_BF16>(r0);
        uint16_t o1 = store_elem_u16<IS_BF16>(r1);
        uint32_t pack = static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16);
        *reinterpret_cast<uint32_t *>(out_ptr + lane * 2) = pack;
    }
}

// ============================================================================
// 6. Single-Pass Zero-Workspace Paged Decode Fallback (when d_workspace == NULL)
// ============================================================================

template <bool IS_BF16, int HEAD_DIM, int G_BLK>
__global__ __launch_bounds__(128, 4)
void s4x_kv_v1_decode_singlepass_kernel(
    const uint16_t *__restrict__ d_q,
    const uint8_t  *__restrict__ pool_k_q,
    const uint16_t *__restrict__ pool_k_mu,
    const uint16_t *__restrict__ pool_k_rms,
    const uint8_t  *__restrict__ pool_v_q,
    const uint16_t *__restrict__ pool_v_rms,
    const int32_t  *__restrict__ d_block_tables,
    int32_t max_pages_per_seq,
    const int32_t  *__restrict__ d_num_sealed_pages,
    const uint16_t *__restrict__ d_k_tail,
    const uint16_t *__restrict__ d_v_tail,
    int32_t max_tail_tokens,
    const int32_t  *__restrict__ d_num_tail_tokens,
    uint16_t       *__restrict__ d_out,
    int32_t num_pages_cap,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t q_tiles,
    float sm_scale,
    int32_t v_skip_unrot
) {
    constexpr int kNW = 4;
    constexpr int32_t kRotV = (HEAD_DIM % 128 == 0) ? 128 : 64;
    constexpr int32_t kVGroups = HEAD_DIM / kRotV;
    constexpr int kPerLane = HEAD_DIM / 32;

    const int32_t hq_block  = static_cast<int32_t>(blockIdx.x);
    const int32_t batch_idx = static_cast<int32_t>(blockIdx.y);

    const int32_t kv_head = hq_block / q_tiles;
    const int32_t q_tile  = hq_block - kv_head * q_tiles;
    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t q_head_base = kv_head * gqa_ratio + q_tile * G_BLK;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_lm4[16];
    __shared__ float s_q[G_BLK * HEAD_DIM];
    __shared__ float s_red_m[kNW];
    __shared__ float s_red_l[kNW];
    __shared__ float s_red_acc[kNW * HEAD_DIM];

    if (tid < 16) s_lm4[tid] = c_lm4_centroids[tid];

    for (int idx = tid; idx < G_BLK * HEAD_DIM; idx += 128) {
        int g = idx / HEAD_DIM;
        int d = idx - g * HEAD_DIM;
        int32_t qh = q_head_base + g;
        float qv = 0.0f;
        if (qh < (kv_head + 1) * gqa_ratio) {
            const size_t q_off = (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads)
                                + static_cast<size_t>(qh)) * static_cast<size_t>(HEAD_DIM)
                                + static_cast<size_t>(d);
            qv = load_elem_f32<IS_BF16>(d_q + q_off);
        }
        s_q[idx] = qv;
    }
    __syncthreads();

    float m_run[G_BLK];
    float l_run[G_BLK];
    float acc_rot[G_BLK][kPerLane];
    #pragma unroll
    for (int g = 0; g < G_BLK; ++g) {
        m_run[g] = kNegInf;
        l_run[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < kPerLane; ++i) acc_rot[g][i] = 0.0f;
    }

    const int32_t n_pages = (d_num_sealed_pages && max_pages_per_seq > 0) ? d_num_sealed_pages[batch_idx] : 0;
    if (n_pages > 0 && d_block_tables) {
        const int32_t *bt_row = d_block_tables + static_cast<size_t>(batch_idx) * static_cast<size_t>(max_pages_per_seq);
        const int32_t page_lim = (n_pages <= max_pages_per_seq) ? n_pages : max_pages_per_seq;
        for (int32_t pi = wave; pi < page_lim; pi += kNW) {
            const int32_t pid = bt_row[pi];
            if (pid < 0 || pid >= num_pages_cap) continue;
            decode_sealed_page_wave32<HEAD_DIM, G_BLK>(
                pid, kv_head, num_kv_heads,
                pool_k_q, pool_k_mu, pool_k_rms, pool_v_q, pool_v_rms,
                s_q, s_lm4, sm_scale, lane, m_run, l_run, acc_rot);
        }
    }

    const int32_t n_tail = (d_num_tail_tokens && max_tail_tokens > 0) ? d_num_tail_tokens[batch_idx] : 0;
    const size_t tail_head_base =
        (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_kv_heads) + static_cast<size_t>(kv_head))
        * static_cast<size_t>(max_tail_tokens) * static_cast<size_t>(HEAD_DIM);

    for (int g = 0; g < G_BLK; ++g) {
        const int32_t qh = q_head_base + g;
        if (qh >= (kv_head + 1) * gqa_ratio) continue;

        if (lane == 0) {
            s_red_m[wave] = m_run[g];
            s_red_l[wave] = l_run[g];
        }
        #pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
            s_red_acc[wave * HEAD_DIM + d_idx] = acc_rot[g][i];
        }
        __syncthreads();

        if (wave == 0) {
            float m0 = s_red_m[0], l0 = s_red_l[0];
            float m1 = s_red_m[1], l1 = s_red_l[1];
            float m2 = s_red_m[2], l2 = s_red_l[2];
            float m3 = s_red_m[3], l3 = s_red_l[3];

            float m_max = kNegInf;
            if (l0 > 0.0f) m_max = fmaxf(m_max, m0);
            if (l1 > 0.0f) m_max = fmaxf(m_max, m1);
            if (l2 > 0.0f) m_max = fmaxf(m_max, m2);
            if (l3 > 0.0f) m_max = fmaxf(m_max, m3);

            float w0 = (l0 > 0.0f) ? exp2f((m0 - m_max) * kLog2E) : 0.0f;
            float w1 = (l1 > 0.0f) ? exp2f((m1 - m_max) * kLog2E) : 0.0f;
            float w2 = (l2 > 0.0f) ? exp2f((m2 - m_max) * kLog2E) : 0.0f;
            float w3 = (l3 > 0.0f) ? exp2f((m3 - m_max) * kLog2E) : 0.0f;
            float l_tot = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3;

            float arot[kPerLane];
            float araw[kPerLane];
            #pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
                arot[i] = w0 * s_red_acc[0 * HEAD_DIM + d_idx]
                        + w1 * s_red_acc[1 * HEAD_DIM + d_idx]
                        + w2 * s_red_acc[2 * HEAD_DIM + d_idx]
                        + w3 * s_red_acc[3 * HEAD_DIM + d_idx];
                araw[i] = 0.0f;
            }

            if (n_tail > 0 && d_k_tail && d_v_tail) {
                const int32_t tail_lim = (n_tail <= max_tail_tokens) ? n_tail : max_tail_tokens;
                for (int32_t ti = 0; ti < tail_lim; ++ti) {
                    const uint16_t *kt = d_k_tail + tail_head_base + static_cast<size_t>(ti) * static_cast<size_t>(HEAD_DIM);
                    const uint16_t *vt = d_v_tail + tail_head_base + static_cast<size_t>(ti) * static_cast<size_t>(HEAD_DIM);
                    float dot_part = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < kPerLane; ++i) {
                        int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
                        dot_part = fmaf(s_q[g * HEAD_DIM + d_idx], load_elem_f32<IS_BF16>(kt + d_idx), dot_part);
                    }
                    const float sc = wave32_sum_f32(dot_part) * sm_scale;
                    const float m_new = (l_tot > 0.0f) ? fmaxf(m_max, sc) : sc;
                    const float alpha = (l_tot > 0.0f) ? exp2f((m_max - m_new) * kLog2E) : 0.0f;
                    const float p     = exp2f((sc - m_new) * kLog2E);
                    l_tot = l_tot * alpha + p;
                    m_max = m_new;
                    #pragma unroll
                    for (int i = 0; i < kPerLane; ++i) {
                        int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
                        arot[i] *= alpha;
                        araw[i] = fmaf(p, load_elem_f32<IS_BF16>(vt + d_idx), araw[i] * alpha);
                    }
                }
            }

            uint16_t *out_ptr = d_out + (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_q_heads)
                                       + static_cast<size_t>(qh)) * static_cast<size_t>(HEAD_DIM);
            if (l_tot <= 0.0f) {
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) {
                    int d_idx = (HEAD_DIM == 64) ? (lane * 2 + i) : ((i >> 2) * 128 + lane * 4 + (i & 3));
                    out_ptr[d_idx] = 0;
                }
            } else {
                const float inv_l = 1.0f / l_tot;
                #pragma unroll
                for (int i = 0; i < kPerLane; ++i) {
                    arot[i] *= inv_l;
                    araw[i] *= inv_l;
                }
                if constexpr (kRotV == 128) {
                    #pragma unroll
                    for (int vg = 0; vg < kVGroups; ++vg) {
                        float r0 = arot[vg * 4 + 0], r1 = arot[vg * 4 + 1], r2 = arot[vg * 4 + 2], r3 = arot[vg * 4 + 3];
                        float u0 = araw[vg * 4 + 0], u1 = araw[vg * 4 + 1], u2 = araw[vg * 4 + 2], u3 = araw[vg * 4 + 3];
                        if (v_skip_unrot == 0) {
                            wave32_rht128_inv(r0, r1, r2, r3, lane, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
                            r0 += u0; r1 += u1; r2 += u2; r3 += u3;
                        } else if (n_tail > 0) {
                            wave32_rht128_fwd(u0, u1, u2, u3, lane, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
                            r0 += u0; r1 += u1; r2 += u2; r3 += u3;
                        }
                        uint2 pack;
                        pack.x = static_cast<uint32_t>(store_elem_u16<IS_BF16>(r0))
                               | (static_cast<uint32_t>(store_elem_u16<IS_BF16>(r1)) << 16);
                        pack.y = static_cast<uint32_t>(store_elem_u16<IS_BF16>(r2))
                               | (static_cast<uint32_t>(store_elem_u16<IS_BF16>(r3)) << 16);
                        *reinterpret_cast<uint2 *>(out_ptr + vg * 128 + lane * 4) = pack;
                    }
                } else {
                    float r0 = arot[0], r1 = arot[1], u0 = araw[0], u1 = araw[1];
                    if (v_skip_unrot == 0) {
                        wave32_rht64_inv(r0, r1, lane, S4X_KV_V1_SIGN_V64);
                        r0 += u0; r1 += u1;
                    } else if (n_tail > 0) {
                        wave32_rht64_fwd(u0, u1, lane, S4X_KV_V1_SIGN_V64);
                        r0 += u0; r1 += u1;
                    }
                    uint32_t pack = static_cast<uint32_t>(store_elem_u16<IS_BF16>(r0))
                                  | (static_cast<uint32_t>(store_elem_u16<IS_BF16>(r1)) << 16);
                    *reinterpret_cast<uint32_t *>(out_ptr + lane * 2) = pack;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 7. Dispatch Helpers & Validation
// ============================================================================

static inline bool is_valid_head_dim(int32_t d) {
    return (d == 64 || d == 128 || d == 256 || d == 512);
}

static inline bool is_valid_dtype(s4x_kv_v1_dtype_t dt) {
    return (dt == S4X_KV_DTYPE_F16 || dt == S4X_KV_DTYPE_BF16);
}

static inline bool is_valid_pool(const s4x_kv_v1_pool_t *p) {
    if (!p) return false;
    if (!p->k_q || !p->k_mu || !p->k_rms || !p->v_q || !p->v_rms) return false;
    if (p->num_pages <= 0 || p->num_kv_heads <= 0) return false;
    if (!is_valid_head_dim(p->head_dim)) return false;
    if (p->rot_v != s4x_kv_v1_rot_v_for_dim(p->head_dim)) return false;
    return true;
}

static inline int32_t choose_g_blk(int32_t head_dim, int32_t gqa_ratio) {
    int32_t max_g = (head_dim <= 128) ? 4 : ((head_dim == 256) ? 2 : 1);
    if (gqa_ratio >= 4 && max_g >= 4) return 4;
    if (gqa_ratio >= 2 && max_g >= 2) return 2;
    return 1;
}

static inline int32_t choose_splits(
    int32_t batch_size,
    int32_t num_kv_heads,
    int32_t q_tiles,
    int32_t max_pages_per_seq
) {
    if (max_pages_per_seq <= 4) return 1;
    const int32_t base_blocks = batch_size * num_kv_heads * q_tiles;
    const int32_t target_blocks = 256;
    int32_t splits = (target_blocks + base_blocks - 1) / base_blocks;
    int32_t max_useful = max_pages_per_seq / 4;
    if (max_useful < 1) max_useful = 1;
    if (splits > max_useful) splits = max_useful;
    if (splits > kMaxSplits) splits = kMaxSplits;
    if (splits < 1) splits = 1;
    return splits;
}

template <bool IS_BF16, int HEAD_DIM, int G_BLK>
static hipError_t launch_decode_typed(
    const uint16_t *d_q,
    const s4x_kv_v1_pool_t *pool,
    const int32_t *d_block_tables,
    int32_t max_pages_per_seq,
    const int32_t *d_num_sealed_pages,
    const uint16_t *d_k_tail,
    const uint16_t *d_v_tail,
    int32_t max_tail_tokens,
    const int32_t *d_num_tail_tokens,
    uint16_t *d_out,
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    float sm_scale,
    int32_t v_skip_unrot,
    void *d_workspace,
    size_t workspace_bytes,
    hipStream_t stream
) {
    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t q_tiles   = (gqa_ratio + G_BLK - 1) / G_BLK;

    int32_t num_splits = 1;
    if (d_workspace && max_pages_per_seq > 0) {
        num_splits = choose_splits(batch_size, num_kv_heads, q_tiles, max_pages_per_seq);
        const size_t bytes_per_split = static_cast<size_t>(batch_size)
                                     * static_cast<size_t>(num_q_heads)
                                     * static_cast<size_t>(HEAD_DIM + 2)
                                     * sizeof(float);
        int32_t fit_splits = static_cast<int32_t>(workspace_bytes / bytes_per_split);
        if (fit_splits < num_splits) num_splits = fit_splits;
        if (num_splits < 1) num_splits = 1;
    }

    if (num_splits == 1) {
        dim3 grid(static_cast<unsigned>(num_kv_heads * q_tiles),
                  static_cast<unsigned>(batch_size), 1u);
        dim3 block(128u, 1u, 1u);
        hipLaunchKernelGGL(
            (s4x_kv_v1_decode_singlepass_kernel<IS_BF16, HEAD_DIM, G_BLK>),
            grid, block, 0, stream,
            d_q,
            pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            d_block_tables, max_pages_per_seq, d_num_sealed_pages,
            d_k_tail, d_v_tail, max_tail_tokens, d_num_tail_tokens,
            d_out,
            pool->num_pages, num_q_heads, num_kv_heads, q_tiles,
            sm_scale, v_skip_unrot);
        return hipGetLastError();
    }

    float *ws_f32 = reinterpret_cast<float *>(d_workspace);
    {
        dim3 grid1(static_cast<unsigned>(num_splits),
                   static_cast<unsigned>(num_kv_heads * q_tiles),
                   static_cast<unsigned>(batch_size));
        dim3 block1(128u, 1u, 1u);
        hipLaunchKernelGGL(
            (s4x_kv_v1_decode_stage1_kernel<IS_BF16, HEAD_DIM, G_BLK>),
            grid1, block1, 0, stream,
            d_q,
            pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            d_block_tables, max_pages_per_seq, d_num_sealed_pages,
            pool->num_pages, num_q_heads, num_kv_heads, q_tiles, num_splits,
            sm_scale, ws_f32);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    {
        dim3 grid2(static_cast<unsigned>(num_q_heads),
                   static_cast<unsigned>(batch_size), 1u);
        dim3 block2(32u, 1u, 1u);
        hipLaunchKernelGGL(
            (s4x_kv_v1_decode_stage2_kernel<IS_BF16, HEAD_DIM>),
            grid2, block2, 0, stream,
            d_q, ws_f32, num_splits,
            d_k_tail, d_v_tail, max_tail_tokens, d_num_tail_tokens,
            d_out, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot);
        return hipGetLastError();
    }
}

template <bool IS_BF16, int HEAD_DIM>
static hipError_t dispatch_g_blk(
    const uint16_t *d_q,
    const s4x_kv_v1_pool_t *pool,
    const int32_t *d_block_tables,
    int32_t max_pages_per_seq,
    const int32_t *d_num_sealed_pages,
    const uint16_t *d_k_tail,
    const uint16_t *d_v_tail,
    int32_t max_tail_tokens,
    const int32_t *d_num_tail_tokens,
    uint16_t *d_out,
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    float sm_scale,
    int32_t v_skip_unrot,
    void *d_workspace,
    size_t workspace_bytes,
    hipStream_t stream
) {
    const int32_t g_blk = choose_g_blk(HEAD_DIM, num_q_heads / num_kv_heads);
    if constexpr (HEAD_DIM <= 128) {
        if (g_blk == 4) {
            return launch_decode_typed<IS_BF16, HEAD_DIM, 4>(
                d_q, pool, d_block_tables, max_pages_per_seq, d_num_sealed_pages,
                d_k_tail, d_v_tail, max_tail_tokens, d_num_tail_tokens,
                d_out, batch_size, num_q_heads, num_kv_heads, sm_scale,
                v_skip_unrot, d_workspace, workspace_bytes, stream);
        }
    }
    if constexpr (HEAD_DIM <= 256) {
        if (g_blk == 2) {
            return launch_decode_typed<IS_BF16, HEAD_DIM, 2>(
                d_q, pool, d_block_tables, max_pages_per_seq, d_num_sealed_pages,
                d_k_tail, d_v_tail, max_tail_tokens, d_num_tail_tokens,
                d_out, batch_size, num_q_heads, num_kv_heads, sm_scale,
                v_skip_unrot, d_workspace, workspace_bytes, stream);
        }
    }
    return launch_decode_typed<IS_BF16, HEAD_DIM, 1>(
        d_q, pool, d_block_tables, max_pages_per_seq, d_num_sealed_pages,
        d_k_tail, d_v_tail, max_tail_tokens, d_num_tail_tokens,
        d_out, batch_size, num_q_heads, num_kv_heads, sm_scale,
        v_skip_unrot, d_workspace, workspace_bytes, stream);
}

template <bool IS_BF16>
static hipError_t dispatch_seal_dim(
    const uint16_t *d_k_in,
    const uint16_t *d_v_in,
    const int32_t *d_dst_page_ids,
    const s4x_kv_v1_pool_t *pool,
    int32_t num_seal_pages,
    hipStream_t stream
) {
    const uint32_t grid_y = static_cast<uint32_t>(num_seal_pages) * static_cast<uint32_t>(pool->num_kv_heads);
    const uint32_t grid_x = static_cast<uint32_t>(pool->head_dim / 32) + 8u;
    dim3 grid(grid_x, grid_y, 1u);
    dim3 block(256u, 1u, 1u);

    switch (pool->head_dim) {
        case 64:
            hipLaunchKernelGGL((s4x_kv_v1_seal_page64_kernel<IS_BF16, 64>), grid, block, 0, stream,
                d_k_in, d_v_in, d_dst_page_ids,
                pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads);
            return hipGetLastError();
        case 128:
            hipLaunchKernelGGL((s4x_kv_v1_seal_page64_kernel<IS_BF16, 128>), grid, block, 0, stream,
                d_k_in, d_v_in, d_dst_page_ids,
                pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads);
            return hipGetLastError();
        case 256:
            hipLaunchKernelGGL((s4x_kv_v1_seal_page64_kernel<IS_BF16, 256>), grid, block, 0, stream,
                d_k_in, d_v_in, d_dst_page_ids,
                pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads);
            return hipGetLastError();
        case 512:
            hipLaunchKernelGGL((s4x_kv_v1_seal_page64_kernel<IS_BF16, 512>), grid, block, 0, stream,
                d_k_in, d_v_in, d_dst_page_ids,
                pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                pool->num_pages, pool->num_kv_heads);
            return hipGetLastError();
        default:
            return hipErrorInvalidValue;
    }
}

} /* namespace */

// ============================================================================
// 8. Public C-ABI Entry Points
// ============================================================================

extern "C" hipError_t s4x_kv_v1_gfx1200_seal_page64(
    const void *d_k_in,
    const void *d_v_in,
    const int32_t *d_dst_page_ids,
    const s4x_kv_v1_pool_t *pool,
    int32_t num_seal_pages,
    s4x_kv_v1_dtype_t dtype,
    hipStream_t stream
) {
    /* Reference common-header constants so -Wall stays clean */
    (void)S4X_KV_V1_LM4_CENTROIDS[0];
    (void)S4X_KV_V1_LM4_MIDPOINTS[0];

    if (!is_valid_pool(pool) || !is_valid_dtype(dtype)) {
        return hipErrorInvalidValue;
    }
    if (num_seal_pages < 0) {
        return hipErrorInvalidValue;
    }
    if (num_seal_pages == 0) {
        return hipSuccess;
    }
    if (!d_k_in || !d_v_in) {
        return hipErrorInvalidValue;
    }
    if (!d_dst_page_ids && num_seal_pages > pool->num_pages) {
        return hipErrorInvalidValue;
    }

    const uint16_t *k_u16 = reinterpret_cast<const uint16_t *>(d_k_in);
    const uint16_t *v_u16 = reinterpret_cast<const uint16_t *>(d_v_in);
    if (dtype == S4X_KV_DTYPE_BF16) {
        return dispatch_seal_dim<true>(k_u16, v_u16, d_dst_page_ids, pool, num_seal_pages, stream);
    }
    return dispatch_seal_dim<false>(k_u16, v_u16, d_dst_page_ids, pool, num_seal_pages, stream);
}

extern "C" size_t s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t max_pages_per_seq
) {
    if (batch_size <= 0 || num_q_heads <= 0 || !is_valid_head_dim(head_dim) || max_pages_per_seq <= 4) {
        return 0;
    }
    int32_t max_splits = max_pages_per_seq / 4;
    if (max_splits > kMaxSplits) max_splits = kMaxSplits;
    if (max_splits <= 1) return 0;
    return static_cast<size_t>(batch_size)
         * static_cast<size_t>(num_q_heads)
         * static_cast<size_t>(max_splits)
         * static_cast<size_t>(head_dim + 2)
         * sizeof(float);
}

extern "C" hipError_t s4x_kv_v1_gfx1200_paged_decode(
    const void *d_q,
    const s4x_kv_v1_pool_t *pool,
    const int32_t *d_block_tables,
    int32_t max_pages_per_seq,
    const int32_t *d_num_sealed_pages,
    const void *d_k_tail,
    const void *d_v_tail,
    int32_t max_tail_tokens,
    const int32_t *d_num_tail_tokens,
    void *d_out,
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t v_skip_unrot,
    s4x_kv_v1_dtype_t dtype,
    void *d_workspace,
    size_t workspace_bytes,
    hipStream_t stream
) {
    if (!d_q || !d_out || !is_valid_pool(pool) || !is_valid_dtype(dtype)) {
        return hipErrorInvalidValue;
    }
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0) {
        return hipErrorInvalidValue;
    }
    if ((num_q_heads % num_kv_heads) != 0) {
        return hipErrorInvalidValue;
    }
    if (!is_valid_head_dim(head_dim)) {
        return hipErrorInvalidValue;
    }
    if (pool->head_dim != head_dim || pool->num_kv_heads != num_kv_heads) {
        return hipErrorInvalidValue;
    }
    if (max_pages_per_seq < 0 || max_tail_tokens < 0) {
        return hipErrorInvalidValue;
    }
    if (max_pages_per_seq > 0 && (!d_block_tables || !d_num_sealed_pages)) {
        return hipErrorInvalidValue;
    }
    if (max_tail_tokens > 0 && (!d_k_tail || !d_v_tail || !d_num_tail_tokens)) {
        return hipErrorInvalidValue;
    }
    if (v_skip_unrot != 0 && v_skip_unrot != 1) {
        return hipErrorInvalidValue;
    }
    if (!isfinite(sm_scale) || sm_scale <= 0.0f) {
        return hipErrorInvalidValue;
    }
    if (!d_workspace && workspace_bytes > 0) {
        return hipErrorInvalidValue;
    }

    const uint16_t *q_u16    = reinterpret_cast<const uint16_t *>(d_q);
    const uint16_t *kt_u16   = reinterpret_cast<const uint16_t *>(d_k_tail);
    const uint16_t *vt_u16   = reinterpret_cast<const uint16_t *>(d_v_tail);
    uint16_t       *out_u16  = reinterpret_cast<uint16_t *>(d_out);

    if (dtype == S4X_KV_DTYPE_BF16) {
        switch (head_dim) {
            case 64:
                return dispatch_g_blk<true, 64>(q_u16, pool, d_block_tables, max_pages_per_seq,
                    d_num_sealed_pages, kt_u16, vt_u16, max_tail_tokens, d_num_tail_tokens,
                    out_u16, batch_size, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot,
                    d_workspace, workspace_bytes, stream);
            case 128:
                return dispatch_g_blk<true, 128>(q_u16, pool, d_block_tables, max_pages_per_seq,
                    d_num_sealed_pages, kt_u16, vt_u16, max_tail_tokens, d_num_tail_tokens,
                    out_u16, batch_size, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot,
                    d_workspace, workspace_bytes, stream);
            case 256:
                return dispatch_g_blk<true, 256>(q_u16, pool, d_block_tables, max_pages_per_seq,
                    d_num_sealed_pages, kt_u16, vt_u16, max_tail_tokens, d_num_tail_tokens,
                    out_u16, batch_size, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot,
                    d_workspace, workspace_bytes, stream);
            case 512:
                return dispatch_g_blk<true, 512>(q_u16, pool, d_block_tables, max_pages_per_seq,
                    d_num_sealed_pages, kt_u16, vt_u16, max_tail_tokens, d_num_tail_tokens,
                    out_u16, batch_size, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot,
                    d_workspace, workspace_bytes, stream);
            default:
                return hipErrorInvalidValue;
        }
    } else {
        switch (head_dim) {
            case 64:
                return dispatch_g_blk<false, 64>(q_u16, pool, d_block_tables, max_pages_per_seq,
                    d_num_sealed_pages, kt_u16, vt_u16, max_tail_tokens, d_num_tail_tokens,
                    out_u16, batch_size, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot,
                    d_workspace, workspace_bytes, stream);
            case 128:
                return dispatch_g_blk<false, 128>(q_u16, pool, d_block_tables, max_pages_per_seq,
                    d_num_sealed_pages, kt_u16, vt_u16, max_tail_tokens, d_num_tail_tokens,
                    out_u16, batch_size, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot,
                    d_workspace, workspace_bytes, stream);
            case 256:
                return dispatch_g_blk<false, 256>(q_u16, pool, d_block_tables, max_pages_per_seq,
                    d_num_sealed_pages, kt_u16, vt_u16, max_tail_tokens, d_num_tail_tokens,
                    out_u16, batch_size, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot,
                    d_workspace, workspace_bytes, stream);
            case 512:
                return dispatch_g_blk<false, 512>(q_u16, pool, d_block_tables, max_pages_per_seq,
                    d_num_sealed_pages, kt_u16, vt_u16, max_tail_tokens, d_num_tail_tokens,
                    out_u16, batch_size, num_q_heads, num_kv_heads, sm_scale, v_skip_unrot,
                    d_workspace, workspace_bytes, stream);
            default:
                return hipErrorInvalidValue;
        }
    }
}
