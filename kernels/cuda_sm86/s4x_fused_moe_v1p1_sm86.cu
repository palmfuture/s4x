/*
 * Copyright 2026 S4X-RPQ Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * S4X-RPQ v1.1 Pure C-ABI Fused MoE CUDA Kernel for NVIDIA Ampere (sm_86)
 *
 * 6-Stage Zero-Allocation, 100% CUDA-Graph-Safe Pipeline:
 *   (1) Shared Input RHT-128 + A8 Quantization (ONCE per token, FP16/BF16, a8_tok/a8_b128)
 *   (2) Device Counting Sort + Active Expert Compaction + Prefill Tile Alignment (E <= 1024)
 *   (3) W1 Grouped S4X-RPQ v1.1:
 *         - Decode (M <= 16): Lean 256 B / 1,024 B SMEM exact s8 decoder + __ldcs + __dp4a,
 *           decodes each strip ONCE per active expert across colliding tokens; lock-free Split-K
 *           (sk=2 for M <= 2, sk=1 for M > 2).
 *         - Prefill (M >= 32): Tile-aligned expert-grouped INT8 Tensor Core GEMM
 *           (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32), adaptive BM=16 (M <= 512) /
 *           BM=32 (M > 512), BN=64, BK=64, double-buffered SMEM.
 *   (4) Fused Intermediate Bridge (1 CTA of 256 threads per pair):
 *         H1_rot -> RHT-128 Unrot (V_w1) -> CLAMPED_RELU2 / SWIGLU -> RHT-128 Rot (U_w2) -> A2_s8 + s_act2
 *   (5) W2 Grouped S4X-RPQ v1.1 Decode GEMV / Prefill TC GEMM -> Y2_rot[M*top_k, N2]
 *   (6) Fused Top-K Weighted Reduce + Single Output RHT-128 Unrotation (or direct store if V_w2 == NULL)
 */

#include "s4x_fused_moe_v1p1_sm86.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

static constexpr uint32_t MOE_C0 = 0x6A09E667u;
static constexpr uint32_t MOE_C2 = 0x3C6EF373u;
static constexpr uint32_t MOE_C3 = 0xA54FF53Bu;

// ============================================================================
// 1. PTX Primitives & I/O Type Helpers (sm_86 Ampere)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32addr(const void *ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void *smem_ptr, const void *gmem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr
) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t &r0, uint32_t &r1, const void *smem_ptr
) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t lop3_mask_or(uint32_t a, uint32_t b, uint32_t mask) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;" : "=r"(d) : "r"(a), "r"(b), "r"(mask));
    return d;
}

__device__ __forceinline__ uint32_t bfe_u32(uint32_t x, uint32_t pos, uint32_t len) {
    uint32_t d;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(pos), "r"(len));
    return d;
}

template <typename T_IO>
__device__ __forceinline__ void load_io4(
    const T_IO *__restrict__ ptr, float &v0, float &v1, float &v2, float &v3
);

template <>
__device__ __forceinline__ void load_io4<__half>(
    const __half *__restrict__ ptr, float &v0, float &v1, float &v2, float &v3
) {
    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(ptr));
    __half2 h01 = *reinterpret_cast<const __half2 *>(&raw.x);
    __half2 h23 = *reinterpret_cast<const __half2 *>(&raw.y);
    v0 = __half2float(__low2half(h01));
    v1 = __half2float(__high2half(h01));
    v2 = __half2float(__low2half(h23));
    v3 = __half2float(__high2half(h23));
}

template <>
__device__ __forceinline__ void load_io4<__nv_bfloat16>(
    const __nv_bfloat16 *__restrict__ ptr, float &v0, float &v1, float &v2, float &v3
) {
    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(ptr));
    __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.x);
    __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.y);
    v0 = __bfloat162float(__low2bfloat16(b01));
    v1 = __bfloat162float(__high2bfloat16(b01));
    v2 = __bfloat162float(__low2bfloat16(b23));
    v3 = __bfloat162float(__high2bfloat16(b23));
}

template <typename T_IO>
__device__ __forceinline__ void store_io4(
    T_IO *__restrict__ ptr, float v0, float v1, float v2, float v3
);

template <>
__device__ __forceinline__ void store_io4<__half>(
    __half *__restrict__ ptr, float v0, float v1, float v2, float v3
) {
    __half2 *out2 = reinterpret_cast<__half2 *>(ptr);
    out2[0] = __floats2half2_rn(v0, v1);
    out2[1] = __floats2half2_rn(v2, v3);
}

template <>
__device__ __forceinline__ void store_io4<__nv_bfloat16>(
    __nv_bfloat16 *__restrict__ ptr, float v0, float v1, float v2, float v3
) {
    __nv_bfloat162 *out2 = reinterpret_cast<__nv_bfloat162 *>(ptr);
    out2[0] = __floats2bfloat162_rn(v0, v1);
    out2[1] = __floats2bfloat162_rn(v2, v3);
}

__device__ __forceinline__ uint32_t pack_s8x4_rn(
    float v0, float v1, float v2, float v3, float inv_s
) {
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    return ((uint32_t)(uint8_t)(int8_t)q0)
         | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
         | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
         | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
}

// ============================================================================
// 2. In-Register Warp FWHT-128 Helper (Zero SFU)
// ============================================================================

__device__ __forceinline__ void warp_fwht128_inreg(float &v0, float &v1, float &v2, float &v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, off);
        bool hi = (lane & off) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float INV_SQRT128 = 0.08838834764831844f;
    v0 *= INV_SQRT128; v1 *= INV_SQRT128;
    v2 *= INV_SQRT128; v3 *= INV_SQRT128;
}

// ============================================================================
// 3. S4X-RPQ v1.1 Normative Strip Decoder Primitives (Exact Bit-Compatible)
// ============================================================================

template <int F_BITS, int N_BINS>
__device__ __forceinline__ uint32_t decode_step_smem(
    uint32_t state,
    uint32_t salt,
    uint32_t f_bits_val,
    const int8_t *__restrict__ s_tbl
) {
    uint32_t h = ((state & 0x3FFFu) ^ salt) * MOE_C0;
    h ^= h >> 16;

    uint32_t b0, b1, b2, b3;
    if constexpr (N_BINS == 256 && F_BITS == 2) {
        b0 = lop3_mask_or(f_bits_val << 6, bfe_u32(h,  4, 6), 0xC0u);
        b1 = lop3_mask_or(f_bits_val << 4, bfe_u32(h, 10, 6), 0xC0u);
        b2 = lop3_mask_or(f_bits_val << 2, bfe_u32(h, 20, 6), 0xC0u);
        b3 = lop3_mask_or(f_bits_val,      h >> 26,           0xC0u);
    } else if constexpr (N_BINS == 256 && F_BITS == 3) {
        b0 = lop3_mask_or(f_bits_val << 5, bfe_u32(h,  6, 5), 0xE0u);
        b1 = lop3_mask_or(f_bits_val << 2, bfe_u32(h, 11, 5), 0xE0u);
        b2 = lop3_mask_or(f_bits_val >> 1, bfe_u32(h, 22, 5), 0xE0u);
        b3 = lop3_mask_or(f_bits_val >> 4, h >> 27,           0xE0u);
    } else {
        b0 = lop3_mask_or(f_bits_val << 7, bfe_u32(h,  4, 7), 0x380u);
        b1 = lop3_mask_or(f_bits_val << 4, bfe_u32(h, 11, 7), 0x380u);
        b2 = lop3_mask_or(f_bits_val << 1, bfe_u32(h, 18, 7), 0x380u);
        b3 = lop3_mask_or(f_bits_val >> 2, h >> 25,           0x380u);
    }
    uint32_t r0 = (uint8_t)s_tbl[b0];
    uint32_t r1 = (uint8_t)s_tbl[b1];
    uint32_t r2 = (uint8_t)s_tbl[b2];
    uint32_t r3 = (uint8_t)s_tbl[b3];
    return __byte_perm(__byte_perm(r0, r1, 0x7640), __byte_perm(r2, r3, 0x7640), 0x5410);
}

template <int K_C, int F_BITS>
struct StripLaneRaw1W {
    uint32_t t_cur;
    uint32_t f0, f1, f2;
};

template <int K_C, int F_BITS>
__device__ __forceinline__ StripLaneRaw1W<K_C, F_BITS> load_strip_1w(
    const uint8_t *__restrict__ sp, int lane
) {
    constexpr int T_BYTES = (256 * K_C) / 8;
    StripLaneRaw1W<K_C, F_BITS> r;
    if constexpr (K_C == 4) {
        r.t_cur = __ldcs(reinterpret_cast<const uint32_t *>(sp) + lane);
    } else {
        r.t_cur = __ldcs(reinterpret_cast<const uint32_t *>(sp) + (lane >> 1));
    }
    if constexpr (F_BITS == 2) {
        uint2 fv = __ldcs(reinterpret_cast<const uint2 *>(sp + T_BYTES) + lane);
        r.f0 = fv.x; r.f1 = fv.y; r.f2 = 0u;
    } else {
        const uint32_t *fbase = reinterpret_cast<const uint32_t *>(sp + T_BYTES);
        r.f0 = __ldcs(fbase + lane);
        r.f1 = __ldcs(fbase + 32 + lane);
        r.f2 = __ldcs(fbase + 64 + lane);
    }
    return r;
}

template <int K_C, int F_BITS, int N_BINS>
__device__ __forceinline__ void decode_strip_1w(
    const StripLaneRaw1W<K_C, F_BITS> &raw,
    int lane,
    uint32_t step_base,
    const int8_t *__restrict__ s_tbl,
    uint4 &w_lo,
    uint4 &w_hi
) {
    uint32_t f0 = raw.f0, f1 = raw.f1, f2 = raw.f2;
    if constexpr (F_BITS == 3) {
        int i0 = 3 * lane;
        int s0 = i0 & 31, s1 = (i0 + 1) & 31, s2 = (i0 + 2) & 31;
        uint32_t a0 = __shfl_sync(0xFFFFFFFFu, raw.f0, s0);
        uint32_t a1 = __shfl_sync(0xFFFFFFFFu, raw.f1, s0);
        uint32_t a2 = __shfl_sync(0xFFFFFFFFu, raw.f2, s0);
        f0 = (lane < 11) ? a0 : ((lane < 22) ? a1 : a2);

        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, raw.f0, s1);
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, raw.f1, s1);
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, raw.f2, s1);
        f1 = (lane < 11) ? b0 : ((lane < 21) ? b1 : b2);

        uint32_t c0 = __shfl_sync(0xFFFFFFFFu, raw.f0, s2);
        uint32_t c1 = __shfl_sync(0xFFFFFFFFu, raw.f1, s2);
        uint32_t c2 = __shfl_sync(0xFFFFFFFFu, raw.f2, s2);
        f2 = (lane < 10) ? c0 : ((lane < 21) ? c1 : c2);
    }

    uint32_t t_prv;
    uint32_t win28 = 0u;
    if constexpr (K_C == 4) {
        t_prv = __shfl_sync(0xFFFFFFFFu, raw.t_cur, (lane - 1) & 31);
    } else {
        t_prv = __shfl_sync(0xFFFFFFFFu, raw.t_cur, (lane - 2) & 31);
        win28 = (lane & 1) ? (raw.t_cur >> 4) : __funnelshift_r(t_prv, raw.t_cur, 20);
    }

    const uint32_t salt_base = step_base * MOE_C3;

    auto get_state = [&](int g) -> uint32_t {
        if constexpr (K_C == 4) {
            return (g < 3) ? __funnelshift_r(t_prv, raw.t_cur, 22 + g * 4) : (raw.t_cur >> (g * 4 - 10));
        } else {
            return win28 >> (2 * g);
        }
    };

    auto get_f = [&](int g) -> uint32_t {
        if constexpr (F_BITS == 2) {
            return (g < 4) ? (f0 >> (g * 8)) : (f1 >> ((g - 4) * 8));
        } else {
            switch (g) {
                case 0: return f0;
                case 1: return f0 >> 12;
                case 2: return __funnelshift_r(f0, f1, 24);
                case 3: return f1 >> 4;
                case 4: return f1 >> 16;
                case 5: return __funnelshift_r(f1, f2, 28);
                case 6: return f2 >> 8;
                default: return f2 >> 20;
            }
        }
    };

    auto dec_g = [&](int g) -> uint32_t {
        uint32_t salt = MOE_C2 ^ (salt_base + (uint32_t)g * MOE_C3);
        return decode_step_smem<F_BITS, N_BINS>(get_state(g), salt, get_f(g), s_tbl);
    };

    w_lo.x = dec_g(0); w_lo.y = dec_g(1); w_lo.z = dec_g(2); w_lo.w = dec_g(3);
    w_hi.x = dec_g(4); w_hi.y = dec_g(5); w_hi.z = dec_g(6); w_hi.w = dec_g(7);
}

// ============================================================================
// 4. Stage 1: Shared Input RHT-128 + Dynamic A8 Quantization (FP16 / BF16)
// ============================================================================

template <typename T_IO>
__global__ void __launch_bounds__(256, 4)
s4x_moe_rht128_quant_b128_kernel(
    const T_IO *__restrict__ X,
    const int8_t *__restrict__ sign_u128,
    int8_t *__restrict__ A_s8,
    float *__restrict__ s_act,
    int M, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = K >> 7;
    if (warp_global >= M * blocks_per_row) return;

    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const size_t base = (size_t)m * K + (size_t)b * 128 + lane * 4;

    float v0, v1, v2, v3;
    load_io4(X + base, v0, v1, v2, v3);
    const int8_t *su = sign_u128 + lane * 4;
    v0 *= (float)su[0]; v1 *= (float)su[1];
    v2 *= (float)su[2]; v3 *= (float)su[3];

    warp_fwht128_inreg(v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) s_act[warp_global] = scale;

    *reinterpret_cast<uint32_t *>(A_s8 + base) = pack_s8x4_rn(v0, v1, v2, v3, inv_s);
}

template <typename T_IO>
__global__ void __launch_bounds__(256, 4)
s4x_moe_rht128_quant_tok_kernel(
    const T_IO *__restrict__ X,
    const int8_t *__restrict__ sign_u128,
    int8_t *__restrict__ A_s8,
    float *__restrict__ s_act,
    int M, int K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_per_row = K >> 7;
    __shared__ float s_wmax[8];

    const int8_t *su = sign_u128 + lane * 4;
    float s0 = (float)su[0], s1 = (float)su[1], s2 = (float)su[2], s3 = (float)su[3];

    // Fast single-pass path when K <= 1024 (<= 8 blocks of 128)
    if (blocks_per_row <= 8) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float local_max = 0.0f;
        if (warp < blocks_per_row) {
            size_t base = (size_t)m * K + (size_t)warp * 128 + lane * 4;
            load_io4(X + base, v0, v1, v2, v3);
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
            warp_fwht128_inreg(v0, v1, v2, v3);
            local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
        if (lane == 0) s_wmax[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            float w = (lane < 8) ? s_wmax[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, off));
            if (lane == 0) {
                s_wmax[0] = w;
                s_act[m] = fmaxf(w * (1.0f / 127.0f), 1e-8f);
            }
        }
        __syncthreads();
        float amax = s_wmax[0];
        float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        if (warp < blocks_per_row) {
            size_t base = (size_t)m * K + (size_t)warp * 128 + lane * 4;
            *reinterpret_cast<uint32_t *>(A_s8 + base) = pack_s8x4_rn(v0, v1, v2, v3, inv_s);
        }
        return;
    }

    float local_max = 0.0f;
    for (int b = warp; b < blocks_per_row; b += 8) {
        size_t base = (size_t)m * K + (size_t)b * 128 + lane * 4;
        float v0, v1, v2, v3;
        load_io4(X + base, v0, v1, v2, v3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        warp_fwht128_inreg(v0, v1, v2, v3);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, off));
        if (lane == 0) {
            s_wmax[0] = w;
            s_act[m] = fmaxf(w * (1.0f / 127.0f), 1e-8f);
        }
    }
    __syncthreads();
    float amax = s_wmax[0];
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

    for (int b = warp; b < blocks_per_row; b += 8) {
        size_t base = (size_t)m * K + (size_t)b * 128 + lane * 4;
        float v0, v1, v2, v3;
        load_io4(X + base, v0, v1, v2, v3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        warp_fwht128_inreg(v0, v1, v2, v3);
        *reinterpret_cast<uint32_t *>(A_s8 + base) = pack_s8x4_rn(v0, v1, v2, v3, inv_s);
    }
}

// ============================================================================
// 5. Stage 2: Fast CUDA-Graph-Safe Device Counting Sort (E <= 1024)
//    Produces: expert_counts[E], expert_offsets[E+1], active_experts[E],
//              num_active_and_tiles[2], sorted_pair_ids[P], sorted_tok_ids[P],
//              and (if bm > 0) tile_expert_id/tile_pair_start/tile_pair_count.
// ============================================================================

__device__ __forceinline__ int warp_scan_inc_i32(int v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

__global__ void __launch_bounds__(256)
s4x_moe_counting_sort_kernel(
    const int32_t *__restrict__ topk_ids,
    int32_t *__restrict__ expert_counts,
    int32_t *__restrict__ expert_offsets,
    int32_t *__restrict__ active_experts,
    int32_t *__restrict__ num_active_and_tiles,
    int32_t *__restrict__ sorted_pair_ids,
    int32_t *__restrict__ sorted_tok_ids,
    int32_t *__restrict__ tile_expert_id,
    int32_t *__restrict__ tile_pair_start,
    int32_t *__restrict__ tile_pair_count,
    int P, int E, int top_k, int bm
) {
    __shared__ int32_t s_counts[S4X_MOE_V1P1_MAX_EXPERTS];
    __shared__ int32_t s_cursors[S4X_MOE_V1P1_MAX_EXPERTS];
    __shared__ int32_t s_warp_c[8];
    __shared__ int32_t s_warp_a[8];
    __shared__ int32_t s_warp_t[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e0 = tid * 4;

    s_counts[e0 + 0] = 0;
    s_counts[e0 + 1] = 0;
    s_counts[e0 + 2] = 0;
    s_counts[e0 + 3] = 0;
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        int e = __ldg(topk_ids + p);
        if ((unsigned)e < (unsigned)E) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    int c0 = (e0 + 0 < E) ? s_counts[e0 + 0] : 0;
    int c1 = (e0 + 1 < E) ? s_counts[e0 + 1] : 0;
    int c2 = (e0 + 2 < E) ? s_counts[e0 + 2] : 0;
    int c3 = (e0 + 3 < E) ? s_counts[e0 + 3] : 0;

    int a0 = (c0 > 0) ? 1 : 0;
    int a1 = (c1 > 0) ? 1 : 0;
    int a2 = (c2 > 0) ? 1 : 0;
    int a3 = (c3 > 0) ? 1 : 0;

    int t0 = (bm > 0 && c0 > 0) ? ((c0 + bm - 1) / bm) : 0;
    int t1 = (bm > 0 && c1 > 0) ? ((c1 + bm - 1) / bm) : 0;
    int t2 = (bm > 0 && c2 > 0) ? ((c2 + bm - 1) / bm) : 0;
    int t3 = (bm > 0 && c3 > 0) ? ((c3 + bm - 1) / bm) : 0;

    int cs = c0 + c1 + c2 + c3;
    int as = a0 + a1 + a2 + a3;
    int ts = t0 + t1 + t2 + t3;

    int c_winc = warp_scan_inc_i32(cs, lane);
    int a_winc = warp_scan_inc_i32(as, lane);
    int t_winc = warp_scan_inc_i32(ts, lane);
    int c_wexc = c_winc - cs;
    int a_wexc = a_winc - as;
    int t_wexc = t_winc - ts;

    if (lane == 31) {
        s_warp_c[warp] = c_winc;
        s_warp_a[warp] = a_winc;
        s_warp_t[warp] = t_winc;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 8) ? s_warp_c[lane] : 0;
        int wa = (lane < 8) ? s_warp_a[lane] : 0;
        int wt = (lane < 8) ? s_warp_t[lane] : 0;
        int wc_inc = wc, wa_inc = wa, wt_inc = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
            int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
            int nt = __shfl_up_sync(0xFFFFFFFFu, wt_inc, off);
            if (lane >= off) { wc_inc += nc; wa_inc += na; wt_inc += nt; }
        }
        if (lane < 8) {
            s_warp_c[lane] = wc_inc - wc;
            s_warp_a[lane] = wa_inc - wa;
            s_warp_t[lane] = wt_inc - wt;
        }
        if (lane == 7) {
            expert_offsets[E] = wc_inc;
            num_active_and_tiles[0] = wa_inc;
            num_active_and_tiles[1] = wt_inc;
        }
    }
    __syncthreads();

    int c_base = s_warp_c[warp] + c_wexc;
    int a_base = s_warp_a[warp] + a_wexc;
    int t_base = s_warp_t[warp] + t_wexc;

    int cs_arr[4] = {c0, c1, c2, c3};
    int as_arr[4] = {a0, a1, a2, a3};
    int ts_arr[4] = {t0, t1, t2, t3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int e = e0 + k;
        if (e < E) {
            expert_counts[e] = cs_arr[k];
            expert_offsets[e] = c_base;
            s_cursors[e] = c_base;
            if (as_arr[k]) {
                active_experts[a_base] = e;
            }
            if (ts_arr[k] > 0) {
                for (int lt = 0; lt < ts_arr[k]; ++lt) {
                    int tidx = t_base + lt;
                    tile_expert_id[tidx] = e;
                    tile_pair_start[tidx] = c_base + lt * bm;
                    tile_pair_count[tidx] = min(bm, cs_arr[k] - lt * bm);
                }
            }
        }
        c_base += cs_arr[k];
        a_base += as_arr[k];
        t_base += ts_arr[k];
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        int e = __ldg(topk_ids + p);
        if ((unsigned)e < (unsigned)E) {
            int pos = atomicAdd(&s_cursors[e], 1);
            sorted_pair_ids[pos] = p;
            sorted_tok_ids[pos] = p / top_k;
        }
    }
}


template <typename T_IO>
__global__ void __launch_bounds__(256)
s4x_moe_fused_b128_sort_sm86_kernel(
    const T_IO *__restrict__ X,
    const int8_t *__restrict__ sign_u128,
    int8_t *__restrict__ A_s8,
    float *__restrict__ s_act,
    int M, int K,
    const int32_t *__restrict__ topk_ids,
    int32_t *__restrict__ expert_counts,
    int32_t *__restrict__ expert_offsets,
    int32_t *__restrict__ active_experts,
    int32_t *__restrict__ num_active_and_tiles,
    int32_t *__restrict__ sorted_pair_ids,
    int32_t *__restrict__ sorted_tok_ids,
    int P, int E, int top_k
) {
    __shared__ int32_t s_counts[S4X_MOE_V1P1_MAX_EXPERTS];
    __shared__ int32_t s_cursors[S4X_MOE_V1P1_MAX_EXPERTS];
    __shared__ int32_t s_warp_c[8];
    __shared__ int32_t s_warp_a[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_per_row = K >> 7;
    const int total_blks = M * blocks_per_row;

    // Part A: Input RHT-128 + A8 Quant (a8_b128)
    const int8_t *su = sign_u128 + lane * 4;
    const float s0 = (float)su[0], s1 = (float)su[1], s2 = (float)su[2], s3 = (float)su[3];
    for (int wb = warp; wb < total_blks; wb += 8) {
        int m = wb / blocks_per_row;
        int b = wb - m * blocks_per_row;
        size_t base = (size_t)m * K + (size_t)b * 128 + lane * 4;
        float v0, v1, v2, v3;
        load_io4(X + base, v0, v1, v2, v3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        warp_fwht128_inreg(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
        float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        if (lane == 0) s_act[wb] = scale;
        *reinterpret_cast<uint32_t *>(A_s8 + base) = pack_s8x4_rn(v0, v1, v2, v3, inv_s);
    }

    // Part B: Device Counting Sort (decode regime: bm == 0)
    const int e0 = tid * 4;
    s_counts[e0 + 0] = 0; s_counts[e0 + 1] = 0;
    s_counts[e0 + 2] = 0; s_counts[e0 + 3] = 0;
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        int e = __ldg(topk_ids + p);
        if ((unsigned)e < (unsigned)E) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    int c0 = (e0 + 0 < E) ? s_counts[e0 + 0] : 0;
    int c1 = (e0 + 1 < E) ? s_counts[e0 + 1] : 0;
    int c2 = (e0 + 2 < E) ? s_counts[e0 + 2] : 0;
    int c3 = (e0 + 3 < E) ? s_counts[e0 + 3] : 0;
    int a0 = (c0 > 0) ? 1 : 0, a1 = (c1 > 0) ? 1 : 0, a2 = (c2 > 0) ? 1 : 0, a3 = (c3 > 0) ? 1 : 0;
    int cs = c0 + c1 + c2 + c3;
    int as = a0 + a1 + a2 + a3;
    int c_winc = warp_scan_inc_i32(cs, lane);
    int a_winc = warp_scan_inc_i32(as, lane);
    if (lane == 31) { s_warp_c[warp] = c_winc; s_warp_a[warp] = a_winc; }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 8) ? s_warp_c[lane] : 0;
        int wa = (lane < 8) ? s_warp_a[lane] : 0;
        int wc_inc = wc, wa_inc = wa;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
            int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
            if (lane >= off) { wc_inc += nc; wa_inc += na; }
        }
        if (lane < 8) { s_warp_c[lane] = wc_inc - wc; s_warp_a[lane] = wa_inc - wa; }
        if (lane == 7) {
            expert_offsets[E] = wc_inc;
            num_active_and_tiles[0] = wa_inc;
            num_active_and_tiles[1] = 0;
        }
    }
    __syncthreads();

    int c_base = s_warp_c[warp] + (c_winc - cs);
    int a_base = s_warp_a[warp] + (a_winc - as);
    int cs_arr[4] = {c0, c1, c2, c3};
    int as_arr[4] = {a0, a1, a2, a3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int e = e0 + k;
        if (e < E) {
            expert_counts[e] = cs_arr[k];
            expert_offsets[e] = c_base;
            s_cursors[e] = c_base;
            if (as_arr[k]) active_experts[a_base] = e;
        }
        c_base += cs_arr[k];
        a_base += as_arr[k];
    }
    __syncthreads();

    for (int p = tid; p < P; p += 256) {
        int e = __ldg(topk_ids + p);
        if ((unsigned)e < (unsigned)E) {
            int pos = atomicAdd(&s_cursors[e], 1);
            sorted_pair_ids[pos] = p;
            sorted_tok_ids[pos] = p / top_k;
        }
    }
}

// ============================================================================
// 6. Stage 3 & 5 (Decode Regime, M <= 16): Grouped Lean SMEM S4X-RPQ GEMV
//    - 256 B (2.5/3.0/3.5 bpw) / 1,024 B (4.0 bpw) exact s8 SMEM LUT
//    - Decodes each strip ONCE per active expert across up to C_TILE colliding tokens
//    - Lock-free Split-K (sk=2 for M <= 2, sk=1 for M > 2), zero atomics
// ============================================================================

template <int K_C, int F_BITS, int N_BINS, int C_TILE, int ACT_MODE>
__global__ void __launch_bounds__(64, (F_BITS == 3 && C_TILE >= 4) ? 8 : 16)
s4x_moe_decode_gemv_kernel(
    const int8_t *__restrict__ A,
    const float *__restrict__ s_act,
    const uint8_t *__restrict__ q_data,
    const float *__restrict__ s_row_eff,
    const int8_t *__restrict__ g_tbl,
    const int32_t *__restrict__ active_experts,
    const int32_t *__restrict__ num_active_ptr,
    const int32_t *__restrict__ expert_counts,
    const int32_t *__restrict__ expert_offsets,
    const int32_t *__restrict__ src_row_ids,
    const int32_t *__restrict__ dst_row_ids,
    float *__restrict__ out_f32,
    int P, int N, int K, int split_k
) {
    const int act_idx = blockIdx.y;
    if (act_idx >= __ldg(num_active_ptr)) return;

    constexpr int T_BYTES = (256 * K_C) / 8;
    constexpr int F_BYTES = (1024 * F_BITS) / 8;
    constexpr int STRIP_BYTES = T_BYTES + F_BYTES;
    constexpr int STRIP_U4 = STRIP_BYTES / 16;
    constexpr int STRIP_U32 = STRIP_BYTES / 4;
    constexpr int WARPS = 2;

    __shared__ alignas(16) int8_t s_tbl[N_BINS];
    __shared__ alignas(16) uint32_t s_strip[(F_BITS == 3) ? 2 : 1][(F_BITS == 3) ? WARPS : 1][(F_BITS == 3) ? STRIP_U32 : 1];

    const int tid = threadIdx.x;
    for (int j = tid; j < N_BINS / 4; j += WARPS * 32) {
        reinterpret_cast<uint32_t *>(s_tbl)[j] = reinterpret_cast<const uint32_t *>(g_tbl)[j];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = N >> 4;
    const int nt = blockIdx.x * WARPS + warp;
    if (nt >= n_tiles) return;

    const int expert_id = __ldg(active_experts + act_idx);
    const int c_total   = __ldg(expert_counts + expert_id);
    const int c_off     = __ldg(expert_offsets + expert_id);

    const int k_tiles = K >> 6;
    const int sk_id = blockIdx.z;
    int kt_per_split = (((k_tiles >> 1) + split_k - 1) / split_k) << 1;
    int kt0 = sk_id * kt_per_split;
    int kt1 = min(kt0 + kt_per_split, k_tiles);

    const int row = lane >> 1;
    const int half_k = lane & 1;
    const uint32_t step_base = (uint32_t)((row * 16 + half_k * 8) & 63);
    const uint32_t salt_base = step_base * MOE_C3;

    const size_t expert_q_stride = (size_t)n_tiles * (size_t)k_tiles * (size_t)STRIP_BYTES;
    const uint8_t *strip_row_base =
        q_data + (size_t)expert_id * expert_q_stride + (size_t)nt * (size_t)k_tiles * (size_t)STRIP_BYTES;

    const int k_b128_stride = K >> 7;
    const int out_n = nt * 16 + row;
    const float sr = (half_k == 0) ? __ldg(s_row_eff + (size_t)expert_id * N + out_n) : 0.0f;
    const size_t sk_stride = (size_t)P * (size_t)N;
    float *out_slice = out_f32 + (size_t)sk_id * sk_stride;

    for (int base = 0; base < c_total; base += C_TILE) {
        const int chunk = min(C_TILE, c_total - base);
        int32_t src_r[C_TILE];
        int32_t dst_r[C_TILE];
        int32_t i_acc[C_TILE];
        float   f_acc[ACT_MODE == 1 ? C_TILE : 1];

        #pragma unroll
        for (int j = 0; j < C_TILE; ++j) {
            if (j < chunk) {
                src_r[j] = __ldg(src_row_ids + c_off + base + j);
                dst_r[j] = __ldg(dst_row_ids + c_off + base + j);
            } else {
                src_r[j] = 0;
                dst_r[j] = 0;
            }
            i_acc[j] = 0;
            if constexpr (ACT_MODE == 1) f_acc[j] = 0.0f;
        }

        uint32_t p_t_cur = 0u, p_f0 = 0u, p_f1 = 0u;
        if constexpr (F_BITS == 2) {
            if (kt0 < kt1) {
                const uint8_t *sp0 = strip_row_base + (size_t)kt0 * (size_t)STRIP_BYTES;
                p_t_cur = (K_C == 4) ? __ldcs(reinterpret_cast<const uint32_t *>(sp0) + lane)
                                     : __ldcs(reinterpret_cast<const uint32_t *>(sp0) + (lane >> 1));
                uint2 fv0 = __ldcs(reinterpret_cast<const uint2 *>(sp0 + T_BYTES) + lane);
                p_f0 = fv0.x; p_f1 = fv0.y;
            }
        } else {
            auto issue_strip = [&](int stage, int kt_idx) {
                if (lane < STRIP_U4) {
                    const uint8_t *sp = strip_row_base + (size_t)kt_idx * (size_t)STRIP_BYTES;
                    cp_async_cg_16(&s_strip[stage][warp][lane * 4], sp + lane * 16);
                }
                cp_async_commit();
            };
            if (kt0 < kt1) issue_strip(0, kt0);
            if (kt0 + 1 < kt1) issue_strip(1, kt0 + 1);
        }

        for (int kt = kt0; kt < kt1; ++kt) {
            uint32_t t_cur, f0, f1, f2 = 0u;
            if constexpr (F_BITS == 2) {
                t_cur = p_t_cur; f0 = p_f0; f1 = p_f1;
                if (kt + 1 < kt1) {
                    const uint8_t *spn = strip_row_base + (size_t)(kt + 1) * (size_t)STRIP_BYTES;
                    p_t_cur = (K_C == 4) ? __ldcs(reinterpret_cast<const uint32_t *>(spn) + lane)
                                         : __ldcs(reinterpret_cast<const uint32_t *>(spn) + (lane >> 1));
                    uint2 fvn = __ldcs(reinterpret_cast<const uint2 *>(spn + T_BYTES) + lane);
                    p_f0 = fvn.x; p_f1 = fvn.y;
                }
            } else {
                const int cur = (kt - kt0) & 1;
                if (kt + 1 < kt1) cp_async_wait<1>();
                else              cp_async_wait<0>();
                __syncwarp();
                const uint32_t *sb = s_strip[cur][warp];
                t_cur = (K_C == 4) ? sb[lane] : sb[lane >> 1];
                const uint32_t *fb = sb + (T_BYTES / 4);
                f0 = fb[lane * 3 + 0];
                f1 = fb[lane * 3 + 1];
                f2 = fb[lane * 3 + 2];
                __syncwarp();
                if (kt + 2 < kt1) {
                    if (lane < STRIP_U4) {
                        const uint8_t *sp = strip_row_base + (size_t)(kt + 2) * (size_t)STRIP_BYTES;
                        cp_async_cg_16(&s_strip[cur][warp][lane * 4], sp + lane * 16);
                    }
                    cp_async_commit();
                }
            }

            uint32_t t_prv, win28 = 0u;
            if constexpr (K_C == 4) {
                t_prv = __shfl_sync(0xFFFFFFFFu, t_cur, (lane - 1) & 31);
            } else {
                t_prv = __shfl_sync(0xFFFFFFFFu, t_cur, (lane - 2) & 31);
                win28 = (lane & 1) ? (t_cur >> 4) : __funnelshift_r(t_prv, t_cur, 20);
            }

            auto dec_g = [&](int g) -> uint32_t {
                uint32_t st;
                if constexpr (K_C == 4) {
                    st = (g < 3) ? __funnelshift_r(t_prv, t_cur, 22 + g * 4) : (t_cur >> (g * 4 - 10));
                } else {
                    st = win28 >> (2 * g);
                }
                uint32_t fv;
                if constexpr (F_BITS == 2) {
                    fv = (g < 4) ? (f0 >> (g * 8)) : (f1 >> ((g - 4) * 8));
                } else {
                    switch (g) {
                        case 0: fv = f0; break;
                        case 1: fv = f0 >> 12; break;
                        case 2: fv = __funnelshift_r(f0, f1, 24); break;
                        case 3: fv = f1 >> 4; break;
                        case 4: fv = f1 >> 16; break;
                        case 5: fv = __funnelshift_r(f1, f2, 28); break;
                        case 6: fv = f2 >> 8; break;
                        default: fv = f2 >> 20; break;
                    }
                }
                uint32_t salt = MOE_C2 ^ (salt_base + (uint32_t)g * MOE_C3);
                return decode_step_smem<F_BITS, N_BINS>(st, salt, fv, s_tbl);
            };

            uint4 w_lo, w_hi;
            w_lo.x = dec_g(0); w_lo.y = dec_g(1); w_lo.z = dec_g(2); w_lo.w = dec_g(3);
            w_hi.x = dec_g(4); w_hi.y = dec_g(5); w_hi.z = dec_g(6); w_hi.w = dec_g(7);

            const int k_base = kt * 64 + half_k * 32;
            #pragma unroll
            for (int j = 0; j < C_TILE; ++j) {
                if (j < chunk) {
                    const uint4 *ap = reinterpret_cast<const uint4 *>(A + (size_t)src_r[j] * K + k_base);
                    uint4 a0 = __ldg(ap + 0);
                    uint4 a1 = __ldg(ap + 1);
                    i_acc[j] = __dp4a((int)a0.x, (int)w_lo.x, i_acc[j]);
                    i_acc[j] = __dp4a((int)a0.y, (int)w_lo.y, i_acc[j]);
                    i_acc[j] = __dp4a((int)a0.z, (int)w_lo.z, i_acc[j]);
                    i_acc[j] = __dp4a((int)a0.w, (int)w_lo.w, i_acc[j]);
                    i_acc[j] = __dp4a((int)a1.x, (int)w_hi.x, i_acc[j]);
                    i_acc[j] = __dp4a((int)a1.y, (int)w_hi.y, i_acc[j]);
                    i_acc[j] = __dp4a((int)a1.z, (int)w_hi.z, i_acc[j]);
                    i_acc[j] = __dp4a((int)a1.w, (int)w_hi.w, i_acc[j]);
                }
            }

            if constexpr (ACT_MODE == 1) {
                if ((kt & 1) == 1) {
                    int kb = kt >> 1;
                    #pragma unroll
                    for (int j = 0; j < C_TILE; ++j) {
                        if (j < chunk) {
                            float sa = __ldg(s_act + (size_t)src_r[j] * k_b128_stride + kb);
                            f_acc[j] += (float)i_acc[j] * sa;
                            i_acc[j] = 0;
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < C_TILE; ++j) {
            if (j < chunk) {
                float val;
                if constexpr (ACT_MODE == 0) {
                    int32_t s = i_acc[j] + __shfl_xor_sync(0xFFFFFFFFu, i_acc[j], 1);
                    val = (float)s * __ldg(s_act + src_r[j]) * sr;
                } else {
                    float s = f_acc[j] + __shfl_xor_sync(0xFFFFFFFFu, f_acc[j], 1);
                    val = s * sr;
                }
                if (half_k == 0) {
                    out_slice[(size_t)dst_r[j] * N + out_n] = val;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
s4x_moe_sk2_reduce_f32_kernel(
    const float *__restrict__ ws_sk,
    float *__restrict__ out_f32,
    int total_elems
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < total_elems) {
        float4 a = *reinterpret_cast<const float4 *>(ws_sk + idx);
        float4 b = *reinterpret_cast<const float4 *>(ws_sk + (size_t)total_elems + idx);
        float4 sum = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        *reinterpret_cast<float4 *>(out_f32 + idx) = sum;
    }
}

// ============================================================================
// 7. Stage 3 & 5 (Prefill Regime, M >= 32): Tile-Aligned Grouped INT8 TC GEMM
//    - BM = 16 (M <= 512) or BM = 32 (M > 512), BN = 64, BK = 64, 4 warps (128 threads)
//    - Double-buffered sA[2] + sW[2] + 256 B / 1,024 B SMEM LUT (<= 13.5 KiB SMEM)
//    - Exact mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 + 1W strip decode
// ============================================================================

template <int K_C, int F_BITS, int N_BINS, int BM, int ACT_MODE>
__global__ void __launch_bounds__(128, 2)
s4x_moe_prefill_tc_kernel(
    const int8_t *__restrict__ A,
    const float *__restrict__ s_act,
    const uint8_t *__restrict__ q_data,
    const float *__restrict__ s_row_eff,
    const int8_t *__restrict__ g_tbl,
    const int32_t *__restrict__ total_tiles_ptr,
    const int32_t *__restrict__ tile_expert_id,
    const int32_t *__restrict__ tile_pair_start,
    const int32_t *__restrict__ tile_pair_count,
    const int32_t *__restrict__ src_row_ids,
    const int32_t *__restrict__ dst_row_ids,
    float *__restrict__ out_f32,
    int N, int K
) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= __ldg(total_tiles_ptr)) return;

    static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int NWARPS = 4;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int T_BYTES = (256 * K_C) / 8;
    constexpr int F_BYTES = (1024 * F_BITS) / 8;
    constexpr int STRIP_BYTES = T_BYTES + F_BYTES;
    constexpr int WARPS_M = (BM == 16) ? 1 : 2;
    constexpr int WARPS_N = NWARPS / WARPS_M;
    constexpr int WM = BM / WARPS_M;  // 16
    constexpr int WN = BN / WARPS_N;  // 16 (BM=16) or 32 (BM=32)
    constexpr int N_TILES = WN / 8;   // 2 (BM=16) or 4 (BM=32)
    constexpr int TOTAL_A_CHUNKS = (BM * BK) >> 4;

    __shared__ alignas(16) int8_t  sA[2][BM][BK];
    __shared__ alignas(16) int8_t  sW[2][BN][BK];
    __shared__ alignas(16) int8_t  s_tbl[N_BINS];
    __shared__ int32_t s_src_rows[BM];
    __shared__ int32_t s_dst_rows[BM];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int expert_id  = __ldg(tile_expert_id + tile_idx);
    const int tile_start = __ldg(tile_pair_start + tile_idx);
    const int tile_count = __ldg(tile_pair_count + tile_idx);

    for (int j = tid; j < N_BINS / 4; j += NTHREADS) {
        reinterpret_cast<uint32_t *>(s_tbl)[j] = reinterpret_cast<const uint32_t *>(g_tbl)[j];
    }
    if (tid < BM) {
        if (tid < tile_count) {
            s_src_rows[tid] = __ldg(src_row_ids + tile_start + tid);
            s_dst_rows[tid] = __ldg(dst_row_ids + tile_start + tid);
        } else {
            s_src_rows[tid] = -1;
            s_dst_rows[tid] = -1;
        }
    }
    __syncthreads();

    const int cta_n = blockIdx.x * BN;
    const int n_tiles_total = N >> 4;
    const int k_tiles = K >> 6;

    // Each of the 4 warps decodes 1 of the 4 strips in BN=64
    const int dec_nt = (cta_n >> 4) + warp_id;
    const bool valid_dec = (dec_nt < n_tiles_total);
    const size_t expert_q_stride = (size_t)n_tiles_total * (size_t)k_tiles * (size_t)STRIP_BYTES;
    const uint8_t *dec_strip_base =
        q_data + (size_t)expert_id * expert_q_stride + (size_t)dec_nt * (size_t)k_tiles * (size_t)STRIP_BYTES;

    const int row_in_strip = lane >> 1;
    const int qtr_k = (lane & 1) * 2;
    const int dec_r_sw = warp_id * 16 + row_in_strip;
    const int dec_c0_phys = qtr_k ^ ((dec_r_sw >> 1) & 3);
    const int dec_c1_phys = (qtr_k + 1) ^ ((dec_r_sw >> 1) & 3);
    const uint32_t sb = (uint32_t)((row_in_strip * 16 + (lane & 1) * 8) & 63);

    auto issue_A = [&](int stage, int kt) {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_A_CHUNKS; idx += NTHREADS) {
            int r = idx >> 2;
            int c = idx & 3;
            int c_phys = c ^ ((r >> 1) & 3);
            void *dst = &sA[stage][r][c_phys * 16];
            int src_r = s_src_rows[r];
            if (src_r >= 0) {
                cp_async_cg_16(dst, A + (size_t)src_r * K + kt * 64 + c * 16);
            } else {
                *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    // Prologue: load kt=0 into stage 0
    if (k_tiles > 0) {
        issue_A(0, 0);
        if (valid_dec) {
            StripLaneRaw1W<K_C, F_BITS> r0 = load_strip_1w<K_C, F_BITS>(dec_strip_base, lane);
            uint4 wl, wh;
            decode_strip_1w<K_C, F_BITS, N_BINS>(r0, lane, sb, s_tbl, wl, wh);
            *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c0_phys * 16]) = wl;
            *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c1_phys * 16]) = wh;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    int32_t acc[N_TILES][4];
    float   facc[ACT_MODE == 1 ? N_TILES : 1][4];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        acc[ni][0] = 0; acc[ni][1] = 0; acc[ni][2] = 0; acc[ni][3] = 0;
        if constexpr (ACT_MODE == 1) {
            facc[ni][0] = 0.0f; facc[ni][1] = 0.0f; facc[ni][2] = 0.0f; facc[ni][3] = 0.0f;
        }
    }

    const int g_id = lane >> 2;
    const int t_in = lane & 3;
    const int r_m0 = warp_m * WM + g_id;
    const int r_m1 = r_m0 + 8;
    const int src_m0 = s_src_rows[r_m0];
    const int src_m1 = s_src_rows[r_m1];
    const int k_b128_stride = K >> 7;

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        int nxt_kt = kt + 1;

        if (nxt_kt < k_tiles) issue_A(nxt, nxt_kt);

        const bool do_dec = valid_dec && (nxt_kt < k_tiles);
        StripLaneRaw1W<K_C, F_BITS> r1_nxt;
        if (do_dec) {
            const uint8_t *sp = dec_strip_base + (size_t)nxt_kt * (size_t)STRIP_BYTES;
            r1_nxt = load_strip_1w<K_C, F_BITS>(sp, lane);
        }

        // ks = 0 (K = 0..31)
        uint32_t af0, af1, af2, af3;
        uint32_t bf[N_TILES][2];
        {
            int r_loc = warp_m * WM + (lane & 15);
            int c_p = (lane >> 4) ^ ((r_loc >> 1) & 3);
            ldmatrix_x4(af0, af1, af2, af3, &sA[cur][r_loc][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int r_w = warp_n * WN + ni * 8 + (lane & 7);
            int c_p = ((lane >> 3) & 1) ^ ((r_w >> 1) & 3);
            ldmatrix_x2(bf[ni][0], bf[ni][1], &sW[cur][r_w][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            mma_m16n8k32_s8(
                acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                af0, af1, af2, af3, bf[ni][0], bf[ni][1]
            );
        }

        // Decode kt+1 strip between ks=0 and ks=1
        uint4 w_lo_n, w_hi_n;
        if (do_dec) {
            decode_strip_1w<K_C, F_BITS, N_BINS>(r1_nxt, lane, sb, s_tbl, w_lo_n, w_hi_n);
        }

        // ks = 1 (K = 32..63)
        {
            int r_loc = warp_m * WM + (lane & 15);
            int c_p = (2 + (lane >> 4)) ^ ((r_loc >> 1) & 3);
            ldmatrix_x4(af0, af1, af2, af3, &sA[cur][r_loc][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int r_w = warp_n * WN + ni * 8 + (lane & 7);
            int c_p = (2 + ((lane >> 3) & 1)) ^ ((r_w >> 1) & 3);
            ldmatrix_x2(bf[ni][0], bf[ni][1], &sW[cur][r_w][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            mma_m16n8k32_s8(
                acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                af0, af1, af2, af3, bf[ni][0], bf[ni][1]
            );
        }

        if (do_dec) {
            *reinterpret_cast<uint4 *>(&sW[nxt][dec_r_sw][dec_c0_phys * 16]) = w_lo_n;
            *reinterpret_cast<uint4 *>(&sW[nxt][dec_r_sw][dec_c1_phys * 16]) = w_hi_n;
        }

        if constexpr (ACT_MODE == 1) {
            if ((kt & 1) == 1) {
                int kb = kt >> 1;
                float sa0 = (src_m0 >= 0) ? __ldg(s_act + (size_t)src_m0 * k_b128_stride + kb) : 0.0f;
                float sa1 = (src_m1 >= 0) ? __ldg(s_act + (size_t)src_m1 * k_b128_stride + kb) : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    facc[ni][0] += (float)acc[ni][0] * sa0;
                    facc[ni][1] += (float)acc[ni][1] * sa0;
                    facc[ni][2] += (float)acc[ni][2] * sa1;
                    facc[ni][3] += (float)acc[ni][3] * sa1;
                    acc[ni][0] = 0; acc[ni][1] = 0; acc[ni][2] = 0; acc[ni][3] = 0;
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();
    }

    // Epilogue: scale and scatter to out_f32[dst_r, n]
    const int dst_m0 = s_dst_rows[r_m0];
    const int dst_m1 = s_dst_rows[r_m1];
    const float *s_row_e = s_row_eff + (size_t)expert_id * N;
    float sa0 = 1.0f, sa1 = 1.0f;
    if constexpr (ACT_MODE == 0) {
        sa0 = (src_m0 >= 0) ? __ldg(s_act + src_m0) : 0.0f;
        sa1 = (src_m1 >= 0) ? __ldg(s_act + src_m1) : 0.0f;
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int n0 = cta_n + warp_n * WN + ni * 8 + t_in * 2;
        if (n0 + 1 < N) {
            float sr0 = __ldg(s_row_e + n0);
            float sr1 = __ldg(s_row_e + n0 + 1);
            if constexpr (ACT_MODE == 0) {
                if (dst_m0 >= 0) {
                    *reinterpret_cast<float2 *>(out_f32 + (size_t)dst_m0 * N + n0) =
                        make_float2((float)acc[ni][0] * sa0 * sr0, (float)acc[ni][1] * sa0 * sr1);
                }
                if (dst_m1 >= 0) {
                    *reinterpret_cast<float2 *>(out_f32 + (size_t)dst_m1 * N + n0) =
                        make_float2((float)acc[ni][2] * sa1 * sr0, (float)acc[ni][3] * sa1 * sr1);
                }
            } else {
                if (dst_m0 >= 0) {
                    *reinterpret_cast<float2 *>(out_f32 + (size_t)dst_m0 * N + n0) =
                        make_float2(facc[ni][0] * sr0, facc[ni][1] * sr1);
                }
                if (dst_m1 >= 0) {
                    *reinterpret_cast<float2 *>(out_f32 + (size_t)dst_m1 * N + n0) =
                        make_float2(facc[ni][2] * sr0, facc[ni][3] * sr1);
                }
            }
        }
    }
}

// ============================================================================
// 8. Stage 4: Fused Intermediate Bridge Kernel (1 CTA of 256 threads per pair)
//    H1_rot[p, N1] -> V_w1 RHT-128 Unrot -> CLAMPED_RELU2 / SWIGLU
//                  -> U_w2 RHT-128 Rot -> A2_s8[p, K2] + s_act2
// ============================================================================

__device__ __forceinline__ float apply_clamped_relu2(float x, float scale) {
    float r = fmaxf(x, 0.0f);
    float r2 = r * r;
    return (scale > 0.0f) ? (scale * tanhf(r2 / scale)) : r2;
}

__device__ __forceinline__ float apply_silu_mul(float gate, float up) {
    return (gate / (1.0f + expf(-gate))) * up;
}

template <int MOE_ACT, int ACT_MODE>
__global__ void __launch_bounds__(256, 2)
s4x_moe_bridge_kernel(
    const float *__restrict__ H1_rot,
    const int8_t *__restrict__ sign_v128_w1,
    const int8_t *__restrict__ sign_u128_w2,
    int8_t *__restrict__ A2_s8,
    float *__restrict__ s_act2,
    int P, int N1, int K2, float clamp_scale
) {
    const int p = blockIdx.x;
    if (p >= P) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_k2 = K2 >> 7;

    const int8_t *sv = sign_v128_w1 + lane * 4;
    const int8_t *su = sign_u128_w2 + lane * 4;
    const float sv0 = (float)sv[0], sv1 = (float)sv[1], sv2 = (float)sv[2], sv3 = (float)sv[3];
    const float su0 = (float)su[0], su1 = (float)su[1], su2 = (float)su[2], su3 = (float)su[3];

    const float *h1_row = H1_rot + (size_t)p * N1;
    int8_t *a2_row = A2_s8 + (size_t)p * K2;

    auto compute_block = [&](int b, float &v0, float &v1, float &v2, float &v3) {
        const int off = b * 128 + lane * 4;
        if constexpr (MOE_ACT == S4X_MOE_ACT_CLAMPED_RELU2) {
            float4 h = *reinterpret_cast<const float4 *>(h1_row + off);
            v0 = h.x; v1 = h.y; v2 = h.z; v3 = h.w;
            warp_fwht128_inreg(v0, v1, v2, v3);
            v0 = apply_clamped_relu2(v0 * sv0, clamp_scale) * su0;
            v1 = apply_clamped_relu2(v1 * sv1, clamp_scale) * su1;
            v2 = apply_clamped_relu2(v2 * sv2, clamp_scale) * su2;
            v3 = apply_clamped_relu2(v3 * sv3, clamp_scale) * su3;
            warp_fwht128_inreg(v0, v1, v2, v3);
        } else {
            float4 g = *reinterpret_cast<const float4 *>(h1_row + off);
            float4 u = *reinterpret_cast<const float4 *>(h1_row + K2 + off);
            float g0 = g.x, g1 = g.y, g2 = g.z, g3 = g.w;
            float u0 = u.x, u1 = u.y, u2 = u.z, u3 = u.w;
            warp_fwht128_inreg(g0, g1, g2, g3);
            warp_fwht128_inreg(u0, u1, u2, u3);
            v0 = apply_silu_mul(g0 * sv0, u0 * sv0) * su0;
            v1 = apply_silu_mul(g1 * sv1, u1 * sv1) * su1;
            v2 = apply_silu_mul(g2 * sv2, u2 * sv2) * su2;
            v3 = apply_silu_mul(g3 * sv3, u3 * sv3) * su3;
            warp_fwht128_inreg(v0, v1, v2, v3);
        }
    };

    if constexpr (ACT_MODE == S4X_V1P1_ACT_B128) {
        for (int b = warp; b < blocks_k2; b += 8) {
            float v0, v1, v2, v3;
            compute_block(b, v0, v1, v2, v3);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
            float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            if (lane == 0) s_act2[(size_t)p * blocks_k2 + b] = scale;
            *reinterpret_cast<uint32_t *>(a2_row + b * 128 + lane * 4) = pack_s8x4_rn(v0, v1, v2, v3, inv_s);
        }
        return;
    }

    // ACT_MODE == S4X_V1P1_ACT_TOK
    __shared__ float s_wmax[8];
    if (blocks_k2 <= 8) {
        // Fast single-pass path (zero second H1_rot read, keeps rotated values in registers!)
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float local_max = 0.0f;
        if (warp < blocks_k2) {
            compute_block(warp, v0, v1, v2, v3);
            local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
        if (lane == 0) s_wmax[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            float w = (lane < 8) ? s_wmax[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, off));
            if (lane == 0) {
                s_wmax[0] = w;
                s_act2[p] = fmaxf(w * (1.0f / 127.0f), 1e-8f);
            }
        }
        __syncthreads();
        float amax = s_wmax[0];
        float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        if (warp < blocks_k2) {
            *reinterpret_cast<uint32_t *>(a2_row + warp * 128 + lane * 4) = pack_s8x4_rn(v0, v1, v2, v3, inv_s);
        }
        return;
    }

    // General path when K2 > 1024
    float local_max = 0.0f;
    for (int b = warp; b < blocks_k2; b += 8) {
        float v0, v1, v2, v3;
        compute_block(b, v0, v1, v2, v3);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, off));
        if (lane == 0) {
            s_wmax[0] = w;
            s_act2[p] = fmaxf(w * (1.0f / 127.0f), 1e-8f);
        }
    }
    __syncthreads();
    float amax = s_wmax[0];
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    for (int b = warp; b < blocks_k2; b += 8) {
        float v0, v1, v2, v3;
        compute_block(b, v0, v1, v2, v3);
        *reinterpret_cast<uint32_t *>(a2_row + b * 128 + lane * 4) = pack_s8x4_rn(v0, v1, v2, v3, inv_s);
    }
}

template <int MOE_ACT>
__global__ void __launch_bounds__(128, 6)
s4x_moe_bridge_b128_sm86_kernel(
    const float *__restrict__ H1_rot,
    const int8_t *__restrict__ sign_v128_w1,
    const int8_t *__restrict__ sign_u128_w2,
    int8_t *__restrict__ A2_s8,
    float *__restrict__ s_act2,
    int P, int N1, int K2, float clamp_scale
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_k2 = K2 >> 7;
    if (warp_global >= P * blocks_k2) return;

    const int p = warp_global / blocks_k2;
    const int b = warp_global - p * blocks_k2;
    const int lane = threadIdx.x & 31;

    const int8_t *sv = sign_v128_w1 + lane * 4;
    const int8_t *su = sign_u128_w2 + lane * 4;
    const float sv0 = (float)sv[0], sv1 = (float)sv[1], sv2 = (float)sv[2], sv3 = (float)sv[3];
    const float su0 = (float)su[0], su1 = (float)su[1], su2 = (float)su[2], su3 = (float)su[3];

    const float *h1_row = H1_rot + (size_t)p * N1;
    const int off = b * 128 + lane * 4;
    float v0, v1, v2, v3;
    if constexpr (MOE_ACT == S4X_MOE_ACT_CLAMPED_RELU2) {
        float4 h = *reinterpret_cast<const float4 *>(h1_row + off);
        v0 = h.x; v1 = h.y; v2 = h.z; v3 = h.w;
        warp_fwht128_inreg(v0, v1, v2, v3);
        v0 = apply_clamped_relu2(v0 * sv0, clamp_scale) * su0;
        v1 = apply_clamped_relu2(v1 * sv1, clamp_scale) * su1;
        v2 = apply_clamped_relu2(v2 * sv2, clamp_scale) * su2;
        v3 = apply_clamped_relu2(v3 * sv3, clamp_scale) * su3;
        warp_fwht128_inreg(v0, v1, v2, v3);
    } else {
        float4 g = *reinterpret_cast<const float4 *>(h1_row + off);
        float4 u = *reinterpret_cast<const float4 *>(h1_row + K2 + off);
        float g0 = g.x, g1 = g.y, g2 = g.z, g3 = g.w;
        float u0 = u.x, u1 = u.y, u2 = u.z, u3 = u.w;
        warp_fwht128_inreg(g0, g1, g2, g3);
        warp_fwht128_inreg(u0, u1, u2, u3);
        v0 = apply_silu_mul(g0 * sv0, u0 * sv0) * su0;
        v1 = apply_silu_mul(g1 * sv1, u1 * sv1) * su1;
        v2 = apply_silu_mul(g2 * sv2, u2 * sv2) * su2;
        v3 = apply_silu_mul(g3 * sv3, u3 * sv3) * su3;
        warp_fwht128_inreg(v0, v1, v2, v3);
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) s_act2[(size_t)p * blocks_k2 + b] = scale;
    *reinterpret_cast<uint32_t *>(A2_s8 + (size_t)p * K2 + off) = pack_s8x4_rn(v0, v1, v2, v3, inv_s);
}

// ============================================================================
// 9. Stage 6: Fused Top-K Weighted Reduce + Single Output RHT-128 Unrotation
// ============================================================================

template <typename T_IO>
__global__ void __launch_bounds__(256, 4)
s4x_moe_reduce_unrot_kernel(
    const float *__restrict__ Y2_rot,
    const float *__restrict__ topk_weights,
    const int8_t *__restrict__ sign_v128_w2,
    T_IO *__restrict__ Y_out,
    int M, int top_k, int N2
) {
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = N2 >> 7;
    if (warp_global >= M * blocks_per_row) return;

    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const int n_base = b * 128 + lane * 4;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    const float *w_row = topk_weights + (size_t)m * top_k;
    const float *y_base = Y2_rot + (size_t)m * top_k * N2 + n_base;

    for (int k = 0; k < top_k; ++k) {
        float w = __ldg(w_row + k);
        float4 y = *reinterpret_cast<const float4 *>(y_base + (size_t)k * N2);
        v0 = fmaf(w, y.x, v0);
        v1 = fmaf(w, y.y, v1);
        v2 = fmaf(w, y.z, v2);
        v3 = fmaf(w, y.w, v3);
    }

    warp_fwht128_inreg(v0, v1, v2, v3);

    const int8_t *sv = sign_v128_w2 + lane * 4;
    v0 *= (float)sv[0]; v1 *= (float)sv[1];
    v2 *= (float)sv[2]; v3 *= (float)sv[3];

    store_io4(Y_out + (size_t)m * N2 + n_base, v0, v1, v2, v3);
}

template <typename T_IO>
__global__ void __launch_bounds__(256, 4)
s4x_moe_reduce_direct_kernel(
    const float *__restrict__ Y2_rot,
    const float *__restrict__ topk_weights,
    T_IO *__restrict__ Y_out,
    int M, int top_k, int N2
) {
    const int quad_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int quads_per_row = N2 >> 2;
    if (quad_idx >= M * quads_per_row) return;

    const int m = quad_idx / quads_per_row;
    const int n_base = (quad_idx - m * quads_per_row) * 4;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    const float *w_row = topk_weights + (size_t)m * top_k;
    const float *y_base = Y2_rot + (size_t)m * top_k * N2 + n_base;

    for (int k = 0; k < top_k; ++k) {
        float w = __ldg(w_row + k);
        float4 y = *reinterpret_cast<const float4 *>(y_base + (size_t)k * N2);
        v0 = fmaf(w, y.x, v0);
        v1 = fmaf(w, y.y, v1);
        v2 = fmaf(w, y.z, v2);
        v3 = fmaf(w, y.w, v3);
    }

    store_io4(Y_out + (size_t)m * N2 + n_base, v0, v1, v2, v3);
}

// ============================================================================
// 10. Internal Dispatch Helpers & Workspace Layout
// ============================================================================

static inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

static inline int choose_prefill_bm(int M) {
    return (M <= 512) ? 16 : 32;
}

static inline int compute_max_m_tiles(int M, int E, int top_k, int bm) {
    int P = M * top_k;
    int active_cap = (E < P) ? E : P;
    return (P / bm) + active_cap + 1;
}

template <int K_C, int F_BITS, int N_BINS, int ACT_MODE>
static cudaError_t launch_grouped_gemm_impl(
    const int8_t *d_A,
    const float *d_s_act,
    const uint8_t *d_q_data,
    const float *d_s_row_eff,
    const s4x_v1p1_sm86_tables_t *tbls,
    const int32_t *d_active_experts,
    const int32_t *d_num_active_and_tiles,
    const int32_t *d_expert_counts,
    const int32_t *d_expert_offsets,
    const int32_t *d_tile_expert_id,
    const int32_t *d_tile_pair_start,
    const int32_t *d_tile_pair_count,
    const int32_t *d_src_row_ids,
    const int32_t *d_dst_row_ids,
    float *d_out_f32,
    float *d_ws_sk,
    int M, int E, int P, int N, int K,
    int prefill_bm, int max_m_tiles,
    cudaStream_t stream
) {
    const int8_t *d_tbl = (N_BINS == 256) ? tbls->d_tbl_256 : tbls->d_tbl_1024;
    if (!d_tbl) return cudaErrorInvalidValue;

    if (M <= 16) {
        const int max_active = (E < P) ? E : P;
        const int n_blocks = (N + 31) / 32;
        const int base_ctas = n_blocks * max_active;
        const int max_sk = (K >= 256) ? 2 : 1;
        // On 28-SM RTX 3060, only split-K when base_ctas < 192 (4 waves of 28 SMs); avoids redundant reduce & DRAM traffic!
        const int sk = (M <= 2 && base_ctas <= 320) ? max_sk : 1;
        dim3 grid(n_blocks, max_active, sk);
        dim3 block(64);
        float *target = (sk > 1) ? d_ws_sk : d_out_f32;
        if (M == 1) {
            s4x_moe_decode_gemv_kernel<K_C, F_BITS, N_BINS, 1, ACT_MODE><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl,
                d_active_experts, d_num_active_and_tiles,
                d_expert_counts, d_expert_offsets,
                d_src_row_ids, d_dst_row_ids,
                target, P, N, K, sk
            );
        } else {
            s4x_moe_decode_gemv_kernel<K_C, F_BITS, N_BINS, 4, ACT_MODE><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl,
                d_active_experts, d_num_active_and_tiles,
                d_expert_counts, d_expert_offsets,
                d_src_row_ids, d_dst_row_ids,
                target, P, N, K, sk
            );
        }
        if (sk > 1) {
            int total_elems = P * N;
            int quads = total_elems >> 2;
            s4x_moe_sk2_reduce_f32_kernel<<<(quads + 255) / 256, 256, 0, stream>>>(
                d_ws_sk, d_out_f32, total_elems
            );
        }
        return cudaGetLastError();
    }

    dim3 grid((N + 63) / 64, max_m_tiles);
    dim3 block(128);
    if (prefill_bm == 16) {
        s4x_moe_prefill_tc_kernel<K_C, F_BITS, N_BINS, 16, ACT_MODE><<<grid, block, 0, stream>>>(
            d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl,
            d_num_active_and_tiles + 1,
            d_tile_expert_id, d_tile_pair_start, d_tile_pair_count,
            d_src_row_ids, d_dst_row_ids,
            d_out_f32, N, K
        );
    } else {
        s4x_moe_prefill_tc_kernel<K_C, F_BITS, N_BINS, 32, ACT_MODE><<<grid, block, 0, stream>>>(
            d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl,
            d_num_active_and_tiles + 1,
            d_tile_expert_id, d_tile_pair_start, d_tile_pair_count,
            d_src_row_ids, d_dst_row_ids,
            d_out_f32, N, K
        );
    }
    return cudaGetLastError();
}

static cudaError_t dispatch_grouped_gemm(
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    const int8_t *d_A,
    const float *d_s_act,
    const uint8_t *d_q_data,
    const float *d_s_row_eff,
    const s4x_v1p1_sm86_tables_t *tbls,
    const int32_t *d_active_experts,
    const int32_t *d_num_active_and_tiles,
    const int32_t *d_expert_counts,
    const int32_t *d_expert_offsets,
    const int32_t *d_tile_expert_id,
    const int32_t *d_tile_pair_start,
    const int32_t *d_tile_pair_count,
    const int32_t *d_src_row_ids,
    const int32_t *d_dst_row_ids,
    float *d_out_f32,
    float *d_ws_sk,
    int M, int E, int P, int N, int K,
    int prefill_bm, int max_m_tiles,
    cudaStream_t stream
) {
#define MOE_DISPATCH_RATE(ACT_M) \
    switch (rate) { \
        case S4X_V1P1_RATE_2P5: return launch_grouped_gemm_impl<2, 2,  256, ACT_M>( \
            d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_active_experts, d_num_active_and_tiles, \
            d_expert_counts, d_expert_offsets, d_tile_expert_id, d_tile_pair_start, d_tile_pair_count, \
            d_src_row_ids, d_dst_row_ids, d_out_f32, d_ws_sk, M, E, P, N, K, prefill_bm, max_m_tiles, stream); \
        case S4X_V1P1_RATE_3P0: return launch_grouped_gemm_impl<4, 2,  256, ACT_M>( \
            d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_active_experts, d_num_active_and_tiles, \
            d_expert_counts, d_expert_offsets, d_tile_expert_id, d_tile_pair_start, d_tile_pair_count, \
            d_src_row_ids, d_dst_row_ids, d_out_f32, d_ws_sk, M, E, P, N, K, prefill_bm, max_m_tiles, stream); \
        case S4X_V1P1_RATE_3P5: return launch_grouped_gemm_impl<2, 3,  256, ACT_M>( \
            d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_active_experts, d_num_active_and_tiles, \
            d_expert_counts, d_expert_offsets, d_tile_expert_id, d_tile_pair_start, d_tile_pair_count, \
            d_src_row_ids, d_dst_row_ids, d_out_f32, d_ws_sk, M, E, P, N, K, prefill_bm, max_m_tiles, stream); \
        case S4X_V1P1_RATE_4P0: return launch_grouped_gemm_impl<4, 3, 1024, ACT_M>( \
            d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_active_experts, d_num_active_and_tiles, \
            d_expert_counts, d_expert_offsets, d_tile_expert_id, d_tile_pair_start, d_tile_pair_count, \
            d_src_row_ids, d_dst_row_ids, d_out_f32, d_ws_sk, M, E, P, N, K, prefill_bm, max_m_tiles, stream); \
        default: return cudaErrorInvalidValue; \
    }

    if (act_mode == S4X_V1P1_ACT_TOK) {
        MOE_DISPATCH_RATE(0);
    } else if (act_mode == S4X_V1P1_ACT_B128) {
        MOE_DISPATCH_RATE(1);
    }
    return cudaErrorInvalidValue;
#undef MOE_DISPATCH_RATE
}

static inline bool valid_rate(s4x_v1p1_rate_t r) {
    return r == S4X_V1P1_RATE_2P5 || r == S4X_V1P1_RATE_3P0 ||
           r == S4X_V1P1_RATE_3P5 || r == S4X_V1P1_RATE_4P0;
}

} // anonymous namespace

// ============================================================================
// 11. Public C-ABI Entry Points
// ============================================================================

extern "C" size_t s4x_v1p1_sm86_fused_moe_workspace_bytes(
    int M, int E, int top_k, int N1, int K1, int N2,
    s4x_v1p1_act_mode_t act_mode
) {
    if (M <= 0 || E <= 0 || top_k <= 0 || N1 <= 0 || K1 <= 0 || N2 <= 0) return 0;
    const size_t P = (size_t)M * (size_t)top_k;
    const size_t s1_elems = (act_mode == S4X_V1P1_ACT_TOK) ? (size_t)M : (size_t)M * (size_t)(K1 >> 7);
    const size_t s2_elems = (act_mode == S4X_V1P1_ACT_TOK) ? P : P * (size_t)(N1 >> 7);

    size_t total = 0;
    total += align256((size_t)M * (size_t)K1 * sizeof(int8_t));      // A1_s8
    total += align256(s1_elems * sizeof(float));                      // s_act1
    total += align256((size_t)E * sizeof(int32_t));                   // expert_counts
    total += align256((size_t)(E + 1) * sizeof(int32_t));             // expert_offsets
    total += align256((size_t)E * sizeof(int32_t));                   // active_experts
    total += align256(2u * sizeof(int32_t));                          // num_active_and_tiles
    total += align256(P * sizeof(int32_t));                           // sorted_pair_ids
    total += align256(P * sizeof(int32_t));                           // sorted_tok_ids

    if (M > 16) {
        const int bm = choose_prefill_bm(M);
        const size_t max_tiles = (size_t)compute_max_m_tiles(M, E, top_k, bm);
        total += align256(max_tiles * sizeof(int32_t));               // tile_expert_id
        total += align256(max_tiles * sizeof(int32_t));               // tile_pair_start
        total += align256(max_tiles * sizeof(int32_t));               // tile_pair_count
    }

    total += align256(P * (size_t)N1 * sizeof(float));                // H1_rot
    total += align256(P * (size_t)N1 * sizeof(int8_t));               // A2_s8
    total += align256(s2_elems * sizeof(float));                      // s_act2
    total += align256(P * (size_t)N2 * sizeof(float));                // Y2_rot

    if (M <= 2) {
        const size_t max_n = (size_t)((N1 > N2) ? N1 : N2);
        total += align256(2u * P * max_n * sizeof(float));            // ws_sk (Split-K=2)
    }

    return total;
}

extern "C" cudaError_t s4x_v1p1_sm86_fused_moe(
    const s4x_v1p1_sm86_fused_moe_desc_t *desc,
    cudaStream_t stream
) {
    if (!desc) return cudaErrorInvalidValue;
    if (!desc->d_X || !desc->d_topk_ids || !desc->d_topk_weights || !desc->d_Y ||
        !desc->d_q_w1 || !desc->d_s_row_w1 || !desc->d_q_w2 || !desc->d_s_row_w2 ||
        !desc->tbls || !desc->d_sign_u128_w1 || !desc->d_sign_v128_w1 ||
        !desc->d_sign_u128_w2 || !desc->workspace) {
        return cudaErrorInvalidValue;
    }

    const int M = desc->M;
    const int E = desc->E;
    const int top_k = desc->top_k;
    const int N1 = desc->N1;
    const int K1 = desc->K1;
    const int N2 = desc->N2;

    if (M <= 0 || E <= 0 || E > S4X_MOE_V1P1_MAX_EXPERTS || top_k <= 0) return cudaErrorInvalidValue;
    if (K1 <= 0 || (K1 & 127) != 0) return cudaErrorInvalidValue;
    if (N1 <= 0 || (N1 & 127) != 0) return cudaErrorInvalidValue;
    if (N2 <= 0 || (N2 & 15) != 0) return cudaErrorInvalidValue;
    if (desc->d_sign_v128_w2 != nullptr && (N2 & 127) != 0) return cudaErrorInvalidValue;
    if (!valid_rate(desc->rate_w1) || !valid_rate(desc->rate_w2)) return cudaErrorInvalidValue;
    if (desc->act_mode != S4X_V1P1_ACT_TOK && desc->act_mode != S4X_V1P1_ACT_B128) return cudaErrorInvalidValue;
    if (desc->moe_act != S4X_MOE_ACT_CLAMPED_RELU2 && desc->moe_act != S4X_MOE_ACT_SWIGLU) return cudaErrorInvalidValue;
    if (desc->dtype != S4X_MOE_DTYPE_F16 && desc->dtype != S4X_MOE_DTYPE_BF16) return cudaErrorInvalidValue;

    const int K2 = (desc->moe_act == S4X_MOE_ACT_SWIGLU) ? (N1 >> 1) : N1;
    if (K2 <= 0 || (K2 & 127) != 0) return cudaErrorInvalidValue;

    const size_t req_ws = s4x_v1p1_sm86_fused_moe_workspace_bytes(M, E, top_k, N1, K1, N2, desc->act_mode);
    if (desc->workspace_bytes < req_ws) return cudaErrorInvalidValue;

    // Carve preallocated workspace (256-byte aligned slices, zero dynamic allocation)
    const int P = M * top_k;
    const size_t s1_elems = (desc->act_mode == S4X_V1P1_ACT_TOK) ? (size_t)M : (size_t)M * (size_t)(K1 >> 7);
    const size_t s2_elems = (desc->act_mode == S4X_V1P1_ACT_TOK) ? (size_t)P : (size_t)P * (size_t)(N1 >> 7);

    uint8_t *ws_ptr = reinterpret_cast<uint8_t *>(desc->workspace);
    auto alloc_slice = [&](size_t bytes) -> void * {
        void *p = ws_ptr;
        ws_ptr += align256(bytes);
        return p;
    };

    int8_t  *d_A1_s8                = reinterpret_cast<int8_t  *>(alloc_slice((size_t)M * (size_t)K1 * sizeof(int8_t)));
    float   *d_s_act1               = reinterpret_cast<float   *>(alloc_slice(s1_elems * sizeof(float)));
    int32_t *d_expert_counts        = reinterpret_cast<int32_t *>(alloc_slice((size_t)E * sizeof(int32_t)));
    int32_t *d_expert_offsets       = reinterpret_cast<int32_t *>(alloc_slice((size_t)(E + 1) * sizeof(int32_t)));
    int32_t *d_active_experts       = reinterpret_cast<int32_t *>(alloc_slice((size_t)E * sizeof(int32_t)));
    int32_t *d_num_active_and_tiles = reinterpret_cast<int32_t *>(alloc_slice(2u * sizeof(int32_t)));
    int32_t *d_sorted_pair_ids      = reinterpret_cast<int32_t *>(alloc_slice((size_t)P * sizeof(int32_t)));
    int32_t *d_sorted_tok_ids       = reinterpret_cast<int32_t *>(alloc_slice((size_t)P * sizeof(int32_t)));

    const int prefill_bm = (M > 16) ? choose_prefill_bm(M) : 0;
    const int max_m_tiles = (M > 16) ? compute_max_m_tiles(M, E, top_k, prefill_bm) : 0;
    int32_t *d_tile_expert_id  = nullptr;
    int32_t *d_tile_pair_start = nullptr;
    int32_t *d_tile_pair_count = nullptr;
    if (M > 16) {
        d_tile_expert_id  = reinterpret_cast<int32_t *>(alloc_slice((size_t)max_m_tiles * sizeof(int32_t)));
        d_tile_pair_start = reinterpret_cast<int32_t *>(alloc_slice((size_t)max_m_tiles * sizeof(int32_t)));
        d_tile_pair_count = reinterpret_cast<int32_t *>(alloc_slice((size_t)max_m_tiles * sizeof(int32_t)));
    }

    float  *d_H1_rot = reinterpret_cast<float  *>(alloc_slice((size_t)P * (size_t)N1 * sizeof(float)));
    int8_t *d_A2_s8  = reinterpret_cast<int8_t *>(alloc_slice((size_t)P * (size_t)N1 * sizeof(int8_t)));
    float  *d_s_act2 = reinterpret_cast<float  *>(alloc_slice(s2_elems * sizeof(float)));
    float  *d_Y2_rot = reinterpret_cast<float  *>(alloc_slice((size_t)P * (size_t)N2 * sizeof(float)));
    float  *d_ws_sk  = nullptr;
    if (M <= 2) {
        const size_t max_n = (size_t)((N1 > N2) ? N1 : N2);
        d_ws_sk = reinterpret_cast<float *>(alloc_slice(2u * (size_t)P * max_n * sizeof(float)));
    }

    // ------------------------------------------------------------------------
    // Stage 1 + Stage 2: Fused fast-path for M <= 4 & ACT_B128 (saves 1 kernel launch!)
    // ------------------------------------------------------------------------
    cudaError_t err = cudaSuccess;
    if (M <= 4 && desc->act_mode == S4X_V1P1_ACT_B128) {
        if (desc->dtype == S4X_MOE_DTYPE_F16) {
            s4x_moe_fused_b128_sort_sm86_kernel<__half><<<1, 256, 0, stream>>>(
                reinterpret_cast<const __half *>(desc->d_X), desc->d_sign_u128_w1,
                d_A1_s8, d_s_act1, M, K1,
                desc->d_topk_ids, d_expert_counts, d_expert_offsets, d_active_experts,
                d_num_active_and_tiles, d_sorted_pair_ids, d_sorted_tok_ids, P, E, top_k
            );
        } else {
            s4x_moe_fused_b128_sort_sm86_kernel<__nv_bfloat16><<<1, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(desc->d_X), desc->d_sign_u128_w1,
                d_A1_s8, d_s_act1, M, K1,
                desc->d_topk_ids, d_expert_counts, d_expert_offsets, d_active_experts,
                d_num_active_and_tiles, d_sorted_pair_ids, d_sorted_tok_ids, P, E, top_k
            );
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
    if (desc->act_mode == S4X_V1P1_ACT_B128) {
        int total_blocks = M * (K1 >> 7);
        int grid = (total_blocks + 7) / 8;
        if (desc->dtype == S4X_MOE_DTYPE_F16) {
            s4x_moe_rht128_quant_b128_kernel<__half><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __half *>(desc->d_X), desc->d_sign_u128_w1,
                d_A1_s8, d_s_act1, M, K1
            );
        } else {
            s4x_moe_rht128_quant_b128_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(desc->d_X), desc->d_sign_u128_w1,
                d_A1_s8, d_s_act1, M, K1
            );
        }
    } else {
        if (desc->dtype == S4X_MOE_DTYPE_F16) {
            s4x_moe_rht128_quant_tok_kernel<__half><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __half *>(desc->d_X), desc->d_sign_u128_w1,
                d_A1_s8, d_s_act1, M, K1
            );
        } else {
            s4x_moe_rht128_quant_tok_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(desc->d_X), desc->d_sign_u128_w1,
                d_A1_s8, d_s_act1, M, K1
            );
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    s4x_moe_counting_sort_kernel<<<1, 256, 0, stream>>>(
        desc->d_topk_ids,
        d_expert_counts, d_expert_offsets, d_active_experts, d_num_active_and_tiles,
        d_sorted_pair_ids, d_sorted_tok_ids,
        d_tile_expert_id, d_tile_pair_start, d_tile_pair_count,
        P, E, top_k, prefill_bm
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    }

    // ------------------------------------------------------------------------
    // Stage 3: W1 Grouped S4X-RPQ v1.1 (Decode GEMV or Prefill TC GEMM)
    // ------------------------------------------------------------------------
    err = dispatch_grouped_gemm(
        desc->rate_w1, desc->act_mode,
        d_A1_s8, d_s_act1, desc->d_q_w1, desc->d_s_row_w1, desc->tbls,
        d_active_experts, d_num_active_and_tiles,
        d_expert_counts, d_expert_offsets,
        d_tile_expert_id, d_tile_pair_start, d_tile_pair_count,
        d_sorted_tok_ids, d_sorted_pair_ids,
        d_H1_rot, d_ws_sk,
        M, E, P, N1, K1, prefill_bm, max_m_tiles, stream
    );
    if (err != cudaSuccess) return err;

    // ------------------------------------------------------------------------
    // Stage 4: Fused Intermediate Bridge (V_w1 Unrot -> Act -> U_w2 Rot -> A2_s8)
    // ------------------------------------------------------------------------
    if (desc->moe_act == S4X_MOE_ACT_CLAMPED_RELU2) {
        if (desc->act_mode == S4X_V1P1_ACT_TOK) {
            s4x_moe_bridge_kernel<S4X_MOE_ACT_CLAMPED_RELU2, S4X_V1P1_ACT_TOK><<<P, 256, 0, stream>>>(
                d_H1_rot, desc->d_sign_v128_w1, desc->d_sign_u128_w2,
                d_A2_s8, d_s_act2, P, N1, K2, desc->clamp_scale
            );
        } else {
            int total_blks = P * (K2 >> 7);
            s4x_moe_bridge_b128_sm86_kernel<S4X_MOE_ACT_CLAMPED_RELU2><<<(total_blks + 3) / 4, 128, 0, stream>>>(
                d_H1_rot, desc->d_sign_v128_w1, desc->d_sign_u128_w2,
                d_A2_s8, d_s_act2, P, N1, K2, desc->clamp_scale
            );
        }
    } else {
        if (desc->act_mode == S4X_V1P1_ACT_TOK) {
            s4x_moe_bridge_kernel<S4X_MOE_ACT_SWIGLU, S4X_V1P1_ACT_TOK><<<P, 256, 0, stream>>>(
                d_H1_rot, desc->d_sign_v128_w1, desc->d_sign_u128_w2,
                d_A2_s8, d_s_act2, P, N1, K2, desc->clamp_scale
            );
        } else {
            int total_blks = P * (K2 >> 7);
            s4x_moe_bridge_b128_sm86_kernel<S4X_MOE_ACT_SWIGLU><<<(total_blks + 3) / 4, 128, 0, stream>>>(
                d_H1_rot, desc->d_sign_v128_w1, desc->d_sign_u128_w2,
                d_A2_s8, d_s_act2, P, N1, K2, desc->clamp_scale
            );
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    // ------------------------------------------------------------------------
    // Stage 5: W2 Grouped S4X-RPQ v1.1 (Decode GEMV or Prefill TC GEMM)
    // ------------------------------------------------------------------------
    err = dispatch_grouped_gemm(
        desc->rate_w2, desc->act_mode,
        d_A2_s8, d_s_act2, desc->d_q_w2, desc->d_s_row_w2, desc->tbls,
        d_active_experts, d_num_active_and_tiles,
        d_expert_counts, d_expert_offsets,
        d_tile_expert_id, d_tile_pair_start, d_tile_pair_count,
        d_sorted_pair_ids, d_sorted_pair_ids,
        d_Y2_rot, d_ws_sk,
        M, E, P, N2, K2, prefill_bm, max_m_tiles, stream
    );
    if (err != cudaSuccess) return err;

    // ------------------------------------------------------------------------
    // Stage 6: Fused Top-K Weighted Reduce + Single Output RHT-128 Unrotation
    // ------------------------------------------------------------------------
    if (desc->d_sign_v128_w2 != nullptr) {
        int total_blocks = M * (N2 >> 7);
        int warps_per_cta = (total_blocks <= 28) ? 1 : 8;
        int grid = (total_blocks + warps_per_cta - 1) / warps_per_cta;
        int nthr = warps_per_cta * 32;
        if (desc->dtype == S4X_MOE_DTYPE_F16) {
            s4x_moe_reduce_unrot_kernel<__half><<<grid, nthr, 0, stream>>>(
                d_Y2_rot, desc->d_topk_weights, desc->d_sign_v128_w2,
                reinterpret_cast<__half *>(desc->d_Y), M, top_k, N2
            );
        } else {
            s4x_moe_reduce_unrot_kernel<__nv_bfloat16><<<grid, nthr, 0, stream>>>(
                d_Y2_rot, desc->d_topk_weights, desc->d_sign_v128_w2,
                reinterpret_cast<__nv_bfloat16 *>(desc->d_Y), M, top_k, N2
            );
        }
    } else {
        int total_quads = M * (N2 >> 2);
        int grid = (total_quads + 255) / 256;
        if (desc->dtype == S4X_MOE_DTYPE_F16) {
            s4x_moe_reduce_direct_kernel<__half><<<grid, 256, 0, stream>>>(
                d_Y2_rot, desc->d_topk_weights,
                reinterpret_cast<__half *>(desc->d_Y), M, top_k, N2
            );
        } else {
            s4x_moe_reduce_direct_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
                d_Y2_rot, desc->d_topk_weights,
                reinterpret_cast<__nv_bfloat16 *>(desc->d_Y), M, top_k, N2
            );
        }
    }

    return cudaGetLastError();
}

extern "C" cudaError_t s4x_v1p1_sm86_fused_moe_f16(
    const half *d_X_latent_f16,
    const int32_t *d_topk_ids,
    const float *d_topk_weights,
    const uint8_t *d_q_w1,
    const float *d_s_row_w1,
    const uint8_t *d_q_w2,
    const float *d_s_row_w2,
    const s4x_v1p1_sm86_tables_t *tbls,
    const int8_t *d_sign_u128_w1,
    const int8_t *d_sign_v128_w1,
    const int8_t *d_sign_u128_w2,
    const int8_t *d_sign_v128_w2,
    half *d_Y_latent_f16,
    int M, int E, int top_k, int N1, int K1,
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    s4x_moe_act_t moe_act,
    float clamp_scale,
    void *d_workspace,
    cudaStream_t stream
) {
    s4x_v1p1_sm86_fused_moe_desc_t desc;
    desc.d_X = d_X_latent_f16;
    desc.d_topk_ids = d_topk_ids;
    desc.d_topk_weights = d_topk_weights;
    desc.d_Y = d_Y_latent_f16;
    desc.d_q_w1 = d_q_w1;
    desc.d_s_row_w1 = d_s_row_w1;
    desc.d_q_w2 = d_q_w2;
    desc.d_s_row_w2 = d_s_row_w2;
    desc.tbls = tbls;
    desc.d_sign_u128_w1 = d_sign_u128_w1;
    desc.d_sign_v128_w1 = d_sign_v128_w1;
    desc.d_sign_u128_w2 = d_sign_u128_w2;
    desc.d_sign_v128_w2 = d_sign_v128_w2;
    desc.M = M;
    desc.E = E;
    desc.top_k = top_k;
    desc.N1 = N1;
    desc.K1 = K1;
    desc.N2 = K1;
    desc.rate_w1 = rate;
    desc.rate_w2 = rate;
    desc.act_mode = act_mode;
    desc.moe_act = moe_act;
    desc.dtype = S4X_MOE_DTYPE_F16;
    desc.clamp_scale = clamp_scale;
    desc.workspace = d_workspace;
    desc.workspace_bytes = s4x_v1p1_sm86_fused_moe_workspace_bytes(M, E, top_k, N1, K1, K1, act_mode);
    return s4x_v1p1_sm86_fused_moe(&desc, stream);
}
