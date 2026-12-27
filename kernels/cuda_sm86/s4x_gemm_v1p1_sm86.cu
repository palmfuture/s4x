/*
 * Copyright 2026 palmfuture labs / S4X Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * S4X-RPQ v1.1 High-Performance Inference GEMM/GEMV Kernels for NVIDIA Ampere (sm_86)
 * Normative v1.1 Specification:
 *   - V = 4, L = 14, H1 (1-mul SHA-256 sqrt-prime hash)
 *   - n_bins = 256  (256 B on-chip SMEM exact s8, zero L1 thrashing)   for 2.5 / 3.0 / 3.5 bpw
 *   - n_bins = 1024 (1,024 B on-chip SMEM exact s8, zero L1 thrashing) for 4.0 bpw
 *   - Zero SFU ops, 0 B local spill, <= 49 KiB dynamic SMEM (<< 99 KiB sm_86 limit)
 *   - Mode 1 (Decode M=1..8): Lock-Free Split-K Lean SMEM (coalesced uint4 strip load + lop3 + __dp4a + Fused RHT-128 reduce)
 *   - Mode 2..6 (Prefill M=16..2048): 1-Sync Double-Buffered sA[2]+sW[2] + Preloaded B Fragments +
 *     2-Warp/Strip Coalesced Cooperative Decode (Mode 2/5/6) + FUSED In-Epilogue RHT-128 Unrotation (Mode 3/4/6)
 */

#include "s4x_gemm_v1p1_sm86.h"
#include "s4x_ref_decoder_v1p1.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>

static constexpr uint32_t C0 = 0x6A09E667u;
static constexpr uint32_t C2 = 0x3C6EF373u;
static constexpr uint32_t C3 = 0xA54FF53Bu;

// ============================================================================
// 1. PTX Primitives (sm_86 Ampere)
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

// ============================================================================
// 2. In-Register Warp FWHT-128 Helper (Zero SFU, ~12 cycles)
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

__device__ __forceinline__ void warp_fwht64_inreg(float &v0, float &v1) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    v0 = a0;
    v1 = a1;

    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
        bool hi = (lane & off) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    constexpr float INV_SQRT64 = 0.125f;
    v0 *= INV_SQRT64;
    v1 *= INV_SQRT64;
}

// ============================================================================
// 3. S4X-RPQ v1.1 Decoder Primitives (Stage A3c Coalesced F_BITS==3 + Lean LOP3):
//    - Decode M=1..8: Lean 256 B SMEM (2.5/3.0/3.5b) / 1,024 B SMEM (4.0b) + 1x LDG.128 strip load for F=3
//      (Zero L1 thrashing on real random-entropy weights!)
//    - Prefill M>=16: 256 B / 1,024 B SMEM exact s8 + Coalesced in-flight F=3 loads (1W & 2W) + LOP3/BFE
// ============================================================================

template <int F_BITS, int N_BINS>
__device__ __forceinline__ uint32_t decode_step_smem(
    uint32_t state,
    uint32_t salt,
    uint32_t f_bits_val,
    const int8_t *__restrict__ s_tbl
) {
    uint32_t h = ((state & 0x3FFFu) ^ salt) * C0;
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
        // 100% Coalesced 3 x 128B loads (kept in-flight during ks=0 MMA; routed via shfl in decode_strip_1w)
        const uint32_t *fbase = reinterpret_cast<const uint32_t *>(sp + T_BYTES);
        r.f0 = __ldcs(fbase + lane);
        r.f1 = __ldcs(fbase + 32 + lane);
        r.f2 = __ldcs(fbase + 64 + lane);
    }
    return r;
}

template <int K_C, int F_BITS, int N_BINS, bool UNUSED_PAIR_FLAG>
__device__ __forceinline__ void decode_strip_1w(
    const StripLaneRaw1W<K_C, F_BITS> &raw,
    int lane,
    uint32_t step_base,
    const uint16_t *__restrict__ /*unused*/,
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

    const uint32_t salt_base = step_base * C3;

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
        uint32_t salt = C2 ^ (salt_base + (uint32_t)g * C3);
        return decode_step_smem<F_BITS, N_BINS>(get_state(g), salt, get_f(g), s_tbl);
    };

    w_lo.x = dec_g(0); w_lo.y = dec_g(1); w_lo.z = dec_g(2); w_lo.w = dec_g(3);
    w_hi.x = dec_g(4); w_hi.y = dec_g(5); w_hi.z = dec_g(6); w_hi.w = dec_g(7);
}

// 2-Warp-Per-Strip Cooperative Decode (4 steps = 16 weights = 1 uint4 per lane!)
template <int K_C, int F_BITS>
struct StripLaneRaw2W {
    uint32_t t_cur, t_prv;
    uint32_t f0, f1;
};

template <int K_C, int F_BITS>
__device__ __forceinline__ StripLaneRaw2W<K_C, F_BITS> load_strip_2w(
    const uint8_t *__restrict__ sp, int half_strip, int lane
) {
    constexpr int T_BYTES = (256 * K_C) / 8;
    StripLaneRaw2W<K_C, F_BITS> r;
    const uint32_t *tp = reinterpret_cast<const uint32_t *>(sp);
    if constexpr (K_C == 4) {
        int tw = half_strip * 16 + (lane >> 1);
        r.t_cur = __ldcs(tp + tw);
        r.t_prv = ((lane & 1) == 0) ? __ldcs(tp + ((tw - 1) & 31)) : 0u;
    } else {
        int tw = half_strip * 8 + (lane >> 2);
        r.t_cur = __ldcs(tp + tw);
        r.t_prv = ((lane & 3) < 2) ? __ldcs(tp + ((tw - 1) & 15)) : 0u;
    }
    if constexpr (F_BITS == 2) {
        r.f0 = __ldcs(reinterpret_cast<const uint32_t *>(sp + T_BYTES) + half_strip * 32 + lane);
        r.f1 = 0u;
    } else {
        // 100% Coalesced 192 B (48 uint32_t) load per half-strip (kept in-flight during ks=0 MMA!)
        const uint32_t *fbase = reinterpret_cast<const uint32_t *>(sp + T_BYTES) + half_strip * 48;
        r.f0 = __ldcs(fbase + lane);
        r.f1 = (lane < 16) ? __ldcs(fbase + 32 + lane) : 0u;
    }
    return r;
}

template <int K_C, int F_BITS, int N_BINS>
__device__ __forceinline__ uint4 decode_strip_2w(
    const StripLaneRaw2W<K_C, F_BITS> &raw,
    int lane,
    uint32_t step_base,
    const int8_t *__restrict__ s_tbl
) {
    uint32_t f0 = raw.f0, f1 = raw.f1;
    if constexpr (F_BITS == 3) {
        int p = (3 * lane) >> 1;
        int s0 = p & 31;
        int s1 = (p + 1) & 31;
        uint32_t p0_a = __shfl_sync(0xFFFFFFFFu, raw.f0, s0);
        uint32_t p0_b = __shfl_sync(0xFFFFFFFFu, raw.f1, s0);
        uint32_t wp0 = (p < 32) ? p0_a : p0_b;
        uint32_t p1_a = __shfl_sync(0xFFFFFFFFu, raw.f0, s1);
        uint32_t p1_b = __shfl_sync(0xFFFFFFFFu, raw.f1, s1);
        uint32_t wp1 = (p + 1 < 32) ? p1_a : p1_b;
        f0 = (lane & 1) ? __funnelshift_r(wp0, wp1, 16) : wp0;
        f1 = (lane & 1) ? (wp1 >> 16) : wp1;
    }

    uint32_t win20 = 0u;
    if constexpr (K_C == 2) {
        int sub = lane & 3;
        if (sub == 0) win20 = __funnelshift_r(raw.t_prv, raw.t_cur, 20);
        else if (sub == 1) win20 = __funnelshift_r(raw.t_prv, raw.t_cur, 28);
        else if (sub == 2) win20 = raw.t_cur >> 4;
        else win20 = raw.t_cur >> 12;
    }

    const uint32_t salt_base = step_base * C3;

    auto get_state = [&](int g) -> uint32_t {
        if constexpr (K_C == 4) {
            if ((lane & 1) == 0) {
                return (g < 3) ? __funnelshift_r(raw.t_prv, raw.t_cur, 22 + g * 4) : (raw.t_cur >> 2);
            } else {
                return raw.t_cur >> (6 + g * 4);
            }
        } else {
            return win20 >> (2 * g);
        }
    };

    auto get_f = [&](int g) -> uint32_t {
        if constexpr (F_BITS == 2) {
            return f0 >> (g * 8);
        } else {
            if (g == 0) return f0;
            if (g == 1) return f0 >> 12;
            if (g == 2) return __funnelshift_r(f0, f1, 24);
            return f1 >> 4;
        }
    };

    auto dec_g = [&](int g) -> uint32_t {
        uint32_t salt = C2 ^ (salt_base + (uint32_t)g * C3);
        return decode_step_smem<F_BITS, N_BINS>(get_state(g), salt, get_f(g), s_tbl);
    };

    uint4 w;
    w.x = dec_g(0); w.y = dec_g(1); w.z = dec_g(2); w.w = dec_g(3);
    return w;
}

// ============================================================================
// 4. Mode 1: Lock-Free Split-K Lean SMEM Decode GEMV (M=1..8, WARPS=2, 16 CTAs/SM)
//    - Zero cudaMemsetAsync, Zero atomicAdd (deterministic split-K buffer in L2!)
//    - 2.5/3.0/3.5 bpw: 256 B SMEM exact s8 (zero L1 thrashing on real random weights!)
//    - 4.0 bpw:         1,024 B SMEM exact s8
//    - F_BITS == 3:     1x LDG.128 (uint4) whole-strip coalesced load + 0-bank-conflict SMEM transpose
//    - Fused RHT-128 Unrotation inside deterministic Split-K reduction epilogue!
// ============================================================================

template <int K_C, int F_BITS, int N_BINS, int M_STATIC, int ACT_MODE, bool OUT_S32>
__global__ void __launch_bounds__(64)
s4x_v1p1_decode_gemv_kernel(
    const int8_t *__restrict__ A,
    const float *__restrict__ s_act,
    const uint8_t *__restrict__ q_data,
    const float *__restrict__ s_row_eff,
    const int8_t *__restrict__ g_tbl,
    void *__restrict__ out_ptr,
    float *__restrict__ ws_f32,
    int M_dyn, int N, int K, int split_k
) {
    constexpr int T_BYTES = (256 * K_C) / 8;
    constexpr int F_BYTES = (1024 * F_BITS) / 8;
    constexpr int STRIP_BYTES = T_BYTES + F_BYTES;
    constexpr int STRIP_U4 = STRIP_BYTES / 16;
    constexpr int STRIP_U32 = STRIP_BYTES / 4;
    constexpr int WARPS = 2;

    __shared__ alignas(16) int8_t s_tbl[N_BINS];
    __shared__ alignas(16) uint32_t s_strip[2][WARPS][STRIP_U32];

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

    const int k_tiles = K >> 6;
    const int sk_id = blockIdx.y;
    const int kt_per_split = split_k; // precomputed on host (zero device integer division / Zero SFU!)
    int kt0 = sk_id * kt_per_split;
    int kt1 = min(kt0 + kt_per_split, k_tiles);

    const int row = lane >> 1;
    const int half_k = lane & 1;
    const uint32_t step_base = (uint32_t)((row * 16 + half_k * 8) & 63);
    const uint32_t salt_base = step_base * C3;

    int32_t i_acc[M_STATIC];
    float   f_acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) { i_acc[m] = 0; f_acc[m] = 0.0f; }

    const uint8_t *strip_row_base = q_data + (size_t)nt * (size_t)k_tiles * (size_t)STRIP_BYTES;
    const int k_b128_stride = K >> 7;

    auto issue_strip = [&](int stage, int kt_idx) {
        if (lane < STRIP_U4) {
            const uint8_t *sp = strip_row_base + (size_t)kt_idx * (size_t)STRIP_BYTES;
            cp_async_cg_16(&s_strip[stage][warp][lane * 4], sp + lane * 16);
        }
        cp_async_commit();
    };
    if (kt0 < kt1) issue_strip(0, kt0);
    if (kt0 + 1 < kt1) issue_strip(1, kt0 + 1);

    for (int kt = kt0; kt < kt1; ++kt) {
        const int cur = (kt - kt0) & 1;
        if (kt + 1 < kt1) cp_async_wait<1>();
        else              cp_async_wait<0>();
        __syncwarp();
        const uint32_t *sb = s_strip[cur][warp];
        uint32_t t_cur = (K_C == 4) ? sb[lane] : sb[lane >> 1];
        const uint32_t *fb = sb + (T_BYTES / 4);
        uint32_t f0, f1, f2 = 0u;
        if constexpr (F_BITS == 2) {
            uint2 fv = reinterpret_cast<const uint2 *>(fb)[lane];
            f0 = fv.x; f1 = fv.y;
        } else {
            f0 = fb[lane * 3 + 0];
            f1 = fb[lane * 3 + 1];
            f2 = fb[lane * 3 + 2];
        }
        __syncwarp();
        if (kt + 2 < kt1) issue_strip(cur, kt + 2);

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
            uint32_t salt = C2 ^ (salt_base + (uint32_t)g * C3);
            return decode_step_smem<F_BITS, N_BINS>(st, salt, fv, s_tbl);
        };

        uint4 w_lo, w_hi;
        w_lo.x = dec_g(0); w_lo.y = dec_g(1); w_lo.z = dec_g(2); w_lo.w = dec_g(3);
        w_hi.x = dec_g(4); w_hi.y = dec_g(5); w_hi.z = dec_g(6); w_hi.w = dec_g(7);

        const int k_base = kt * 64 + half_k * 32;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_dyn) {
                const uint4 *ap = reinterpret_cast<const uint4 *>(A + (size_t)m * K + k_base);
                uint4 a0 = __ldg(ap + 0);
                uint4 a1 = __ldg(ap + 1);
                i_acc[m] = __dp4a((int)a0.x, (int)w_lo.x, i_acc[m]);
                i_acc[m] = __dp4a((int)a0.y, (int)w_lo.y, i_acc[m]);
                i_acc[m] = __dp4a((int)a0.z, (int)w_lo.z, i_acc[m]);
                i_acc[m] = __dp4a((int)a0.w, (int)w_lo.w, i_acc[m]);
                i_acc[m] = __dp4a((int)a1.x, (int)w_hi.x, i_acc[m]);
                i_acc[m] = __dp4a((int)a1.y, (int)w_hi.y, i_acc[m]);
                i_acc[m] = __dp4a((int)a1.z, (int)w_hi.z, i_acc[m]);
                i_acc[m] = __dp4a((int)a1.w, (int)w_hi.w, i_acc[m]);
            }
        }

        if constexpr (!OUT_S32 && ACT_MODE == 1) {
            if ((kt & 1) == 1) {
                int kb = kt >> 1;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M_dyn) {
                        float sa = __ldg(s_act + (size_t)m * k_b128_stride + kb);
                        f_acc[m] += (float)i_acc[m] * sa;
                        i_acc[m] = 0;
                    }
                }
            }
        } else if constexpr (!OUT_S32 && ACT_MODE == 2) {
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M_dyn) {
                    float sa = __ldg(s_act + (size_t)m * k_tiles + kt);
                    f_acc[m] += (float)i_acc[m] * sa;
                    i_acc[m] = 0;
                }
            }
        }
    }

    const int out_n = nt * 16 + row;
    if constexpr (OUT_S32) {
        int32_t *C_s32 = reinterpret_cast<int32_t *>(out_ptr);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_dyn) {
                int32_t s = i_acc[m] + __shfl_xor_sync(0xFFFFFFFFu, i_acc[m], 1);
                if (half_k == 0) {
                    if (gridDim.y == 1) C_s32[(size_t)m * N + out_n] = s;
                    else atomicAdd(&C_s32[(size_t)m * N + out_n], s);
                }
            }
        }
    } else {
        float sr = (half_k == 0) ? __ldg(s_row_eff + out_n) : 0.0f;
        half *Y_f16 = reinterpret_cast<half *>(out_ptr);
        const size_t sk_stride = (size_t)M_dyn * (size_t)N;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_dyn) {
                float val;
                if constexpr (ACT_MODE == 0) {
                    int32_t s = i_acc[m] + __shfl_xor_sync(0xFFFFFFFFu, i_acc[m], 1);
                    val = (float)s * __ldg(s_act + m) * sr;
                } else {
                    float s = f_acc[m] + __shfl_xor_sync(0xFFFFFFFFu, f_acc[m], 1);
                    val = s * sr;
                }
                if (half_k == 0) {
                    if (ws_f32 == nullptr) {
                        Y_f16[(size_t)m * N + out_n] = __float2half(val);
                    } else {
                        ws_f32[(size_t)sk_id * sk_stride + (size_t)m * N + out_n] = val;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4b. sm_86 Single-Pass Fused RHT-128 Decode GEMV (8W = 128 N-rows/CTA, sk=1)
//     Direct __ldcs 2-stage register prefetch (F_BITS==2) + cp.async (F_BITS==3)
// ============================================================================

template <int K_C, int F_BITS, int N_BINS, int M_STATIC, int ACT_MODE>
__global__ void __launch_bounds__(256, 4)
s4x_v1p1_decode_fused_rht128_sm86_kernel(
    const int8_t *__restrict__ A,
    const float *__restrict__ s_act,
    const uint8_t *__restrict__ q_data,
    const float *__restrict__ s_row_eff,
    const int8_t *__restrict__ g_tbl,
    const int8_t *__restrict__ sign_v128,
    const half *__restrict__ bias,
    half *__restrict__ Y_f16,
    int M_dyn, int N, int K
) {
    constexpr int T_BYTES = (256 * K_C) / 8;
    constexpr int F_BYTES = (1024 * F_BITS) / 8;
    constexpr int STRIP_BYTES = T_BYTES + F_BYTES;
    constexpr int STRIP_U4 = STRIP_BYTES / 16;
    constexpr int STRIP_U32 = STRIP_BYTES / 4;
    constexpr int WARPS = 8;

    __shared__ alignas(16) int8_t s_tbl[N_BINS];
    __shared__ alignas(16) union {
        uint32_t strip[(F_BITS == 3) ? 2 : 1][(F_BITS == 3) ? WARPS : 1][(F_BITS == 3) ? STRIP_U32 : 1];
        float epi[M_STATIC][128];
    } s_mem;

    const int tid = threadIdx.x;
    for (int j = tid; j < N_BINS / 4; j += WARPS * 32) {
        reinterpret_cast<uint32_t *>(s_tbl)[j] = reinterpret_cast<const uint32_t *>(g_tbl)[j];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cta_n = blockIdx.x * 128;
    const int nt = (cta_n >> 4) + warp;
    const int k_tiles = K >> 6;

    const int row = lane >> 1;
    const int half_k = lane & 1;
    const uint32_t step_base = (uint32_t)((row * 16 + half_k * 8) & 63);
    const uint32_t salt_base = step_base * C3;

    int32_t i_acc[M_STATIC];
    float   f_acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) { i_acc[m] = 0; f_acc[m] = 0.0f; }

    const uint8_t *strip_row_base = q_data + (size_t)nt * (size_t)k_tiles * (size_t)STRIP_BYTES;
    const int k_b128_stride = K >> 7;

    uint32_t p_t_cur = 0u, p_f0 = 0u, p_f1 = 0u;
    if constexpr (F_BITS == 2) {
        if (k_tiles > 0) {
            p_t_cur = (K_C == 4) ? __ldcs(reinterpret_cast<const uint32_t *>(strip_row_base) + lane)
                                 : __ldcs(reinterpret_cast<const uint32_t *>(strip_row_base) + (lane >> 1));
            uint2 fv0 = __ldcs(reinterpret_cast<const uint2 *>(strip_row_base + T_BYTES) + lane);
            p_f0 = fv0.x; p_f1 = fv0.y;
        }
    } else {
        auto issue_strip = [&](int stage, int kt_idx) {
            if (lane < STRIP_U4) {
                const uint8_t *sp = strip_row_base + (size_t)kt_idx * (size_t)STRIP_BYTES;
                cp_async_cg_16(&s_mem.strip[stage][warp][lane * 4], sp + lane * 16);
            }
            cp_async_commit();
        };
        if (k_tiles > 0) issue_strip(0, 0);
        if (k_tiles > 1) issue_strip(1, 1);
    }

    for (int kt = 0; kt < k_tiles; ++kt) {
        uint32_t t_cur, f0, f1, f2 = 0u;
        if constexpr (F_BITS == 2) {
            t_cur = p_t_cur; f0 = p_f0; f1 = p_f1;
            if (kt + 1 < k_tiles) {
                const uint8_t *spn = strip_row_base + (size_t)(kt + 1) * (size_t)STRIP_BYTES;
                p_t_cur = (K_C == 4) ? __ldcs(reinterpret_cast<const uint32_t *>(spn) + lane)
                                     : __ldcs(reinterpret_cast<const uint32_t *>(spn) + (lane >> 1));
                uint2 fvn = __ldcs(reinterpret_cast<const uint2 *>(spn + T_BYTES) + lane);
                p_f0 = fvn.x; p_f1 = fvn.y;
            }
        } else {
            const int cur = kt & 1;
            if (kt + 1 < k_tiles) cp_async_wait<1>();
            else                  cp_async_wait<0>();
            __syncwarp();
            const uint32_t *sb = s_mem.strip[cur][warp];
            t_cur = (K_C == 4) ? sb[lane] : sb[lane >> 1];
            const uint32_t *fb = sb + (T_BYTES / 4);
            f0 = fb[lane * 3 + 0];
            f1 = fb[lane * 3 + 1];
            f2 = fb[lane * 3 + 2];
            __syncwarp();
            if (kt + 2 < k_tiles) {
                if (lane < STRIP_U4) {
                    const uint8_t *sp = strip_row_base + (size_t)(kt + 2) * (size_t)STRIP_BYTES;
                    cp_async_cg_16(&s_mem.strip[cur][warp][lane * 4], sp + lane * 16);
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
            uint32_t salt = C2 ^ (salt_base + (uint32_t)g * C3);
            return decode_step_smem<F_BITS, N_BINS>(st, salt, fv, s_tbl);
        };

        uint4 w_lo, w_hi;
        w_lo.x = dec_g(0); w_lo.y = dec_g(1); w_lo.z = dec_g(2); w_lo.w = dec_g(3);
        w_hi.x = dec_g(4); w_hi.y = dec_g(5); w_hi.z = dec_g(6); w_hi.w = dec_g(7);

        const int k_base = kt * 64 + half_k * 32;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_dyn) {
                const uint4 *ap = reinterpret_cast<const uint4 *>(A + (size_t)m * K + k_base);
                uint4 a0 = __ldg(ap + 0);
                uint4 a1 = __ldg(ap + 1);
                i_acc[m] = __dp4a((int)a0.x, (int)w_lo.x, i_acc[m]);
                i_acc[m] = __dp4a((int)a0.y, (int)w_lo.y, i_acc[m]);
                i_acc[m] = __dp4a((int)a0.z, (int)w_lo.z, i_acc[m]);
                i_acc[m] = __dp4a((int)a0.w, (int)w_lo.w, i_acc[m]);
                i_acc[m] = __dp4a((int)a1.x, (int)w_hi.x, i_acc[m]);
                i_acc[m] = __dp4a((int)a1.y, (int)w_hi.y, i_acc[m]);
                i_acc[m] = __dp4a((int)a1.z, (int)w_hi.z, i_acc[m]);
                i_acc[m] = __dp4a((int)a1.w, (int)w_hi.w, i_acc[m]);
            }
        }

        if constexpr (ACT_MODE == 1) {
            if ((kt & 1) == 1) {
                int kb = kt >> 1;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M_dyn) {
                        float sa = __ldg(s_act + (size_t)m * k_b128_stride + kb);
                        f_acc[m] += (float)i_acc[m] * sa;
                        i_acc[m] = 0;
                    }
                }
            }
        } else if constexpr (ACT_MODE == 2) {
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M_dyn) {
                    float sa = __ldg(s_act + (size_t)m * k_tiles + kt);
                    f_acc[m] += (float)i_acc[m] * sa;
                    i_acc[m] = 0;
                }
            }
        }
    }

    __syncthreads();
    const int local_n = warp * 16 + row;
    const float sr = (half_k == 0) ? __ldg(s_row_eff + cta_n + local_n) : 0.0f;

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M_dyn) {
            float val;
            if constexpr (ACT_MODE == 0) {
                int32_t s = i_acc[m] + __shfl_xor_sync(0xFFFFFFFFu, i_acc[m], 1);
                val = (float)s * __ldg(s_act + m) * sr;
            } else {
                float s = f_acc[m] + __shfl_xor_sync(0xFFFFFFFFu, f_acc[m], 1);
                val = s * sr;
            }
            if (half_k == 0) s_mem.epi[m][local_n] = val;
        }
    }
    __syncthreads();

    if (warp < M_dyn) {
        float4 fv = *reinterpret_cast<const float4 *>(&s_mem.epi[warp][lane * 4]);
        float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
        if (sign_v128 != nullptr) {
            warp_fwht128_inreg(v0, v1, v2, v3);
            const int8_t *sv = sign_v128 + lane * 4;
            v0 *= (float)sv[0]; v1 *= (float)sv[1];
            v2 *= (float)sv[2]; v3 *= (float)sv[3];
        }
        if (bias != nullptr) {
            const half2 *bh2 = reinterpret_cast<const half2 *>(bias + cta_n + lane * 4);
            half2 b01 = bh2[0], b23 = bh2[1];
            v0 += __half2float(__low2half(b01)); v1 += __half2float(__high2half(b01));
            v2 += __half2float(__low2half(b23)); v3 += __half2float(__high2half(b23));
        }
        half2 *dst = reinterpret_cast<half2 *>(Y_f16 + (size_t)warp * N + cta_n + lane * 4);
        dst[0] = __floats2half2_rn(v0, v1);
        dst[1] = __floats2half2_rn(v2, v3);
    }
}

// ============================================================================
// 4c. sm_86 Small-Batch Multi-M Tensor Core Split-K Kernel (M = 2..32)
//     BM=16, BN=64, BK=64, 4W (128 threads), mma.sync.m16n8k32.s8 + Lock-Free Split-K
//     Direct __ldcs in-flight strip loads during ks=0 MMA (0 s_strip SMEM, 10.25 KiB SMEM!)
// ============================================================================

template <int K_C, int F_BITS, int N_BINS, int ACT_MODE, bool OUT_S32>
__global__ void __launch_bounds__(128, 4)
s4x_v1p1_smallm_tc_sm86_kernel(
    const int8_t *__restrict__ A,
    const float *__restrict__ s_act,
    const uint8_t *__restrict__ q_data,
    const float *__restrict__ s_row_eff,
    const int8_t *__restrict__ g_tbl,
    const half *__restrict__ bias,
    void *__restrict__ out_ptr,
    float *__restrict__ ws_f32,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int NWARPS = 4;
    constexpr int NTHREADS = 128;
    constexpr int T_BYTES = (256 * K_C) / 8;
    constexpr int F_BYTES = (1024 * F_BITS) / 8;
    constexpr int STRIP_BYTES = T_BYTES + F_BYTES;
    constexpr int STRIP_U4 = STRIP_BYTES / 16;
    constexpr int STRIP_U32 = STRIP_BYTES / 4;
    constexpr int N_TILES = 2;

    __shared__ alignas(16) int8_t   sA[2][BM][BK];
    __shared__ alignas(16) int8_t   sW[2][BN][BK];
    __shared__ alignas(16) uint32_t s_strip[2][NWARPS][STRIP_U32];
    __shared__ alignas(16) int8_t   s_tbl[N_BINS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int j = tid; j < N_BINS / 4; j += NTHREADS) {
        reinterpret_cast<uint32_t *>(s_tbl)[j] = reinterpret_cast<const uint32_t *>(g_tbl)[j];
    }
    __syncthreads();

    const int cta_n = blockIdx.x * BN;
    const int cta_m = blockIdx.y * BM;
    const int sk_id = blockIdx.z;

    const int k_tiles = K >> 6;
    const int kt_per_split = split_k; // precomputed on host (zero device integer division / Zero SFU!)
    int kt0 = sk_id * kt_per_split;
    int kt1 = min(kt0 + kt_per_split, k_tiles);
    if (kt0 >= kt1) {
        if constexpr (!OUT_S32) {
            if (ws_f32 != nullptr) {
                const int g_id_z = lane >> 2;
                const int t_in_z = lane & 3;
                const int m0_z = cta_m + g_id_z;
                const int m1_z = m0_z + 8;
                const size_t sk_stride = (size_t)M * (size_t)N;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    int n0 = cta_n + warp_id * 16 + ni * 8 + t_in_z * 2;
                    if (n0 + 1 < N) {
                        if (m0_z < M) *reinterpret_cast<float2 *>(&ws_f32[(size_t)sk_id * sk_stride + (size_t)m0_z * N + n0]) = make_float2(0.0f, 0.0f);
                        if (m1_z < M) *reinterpret_cast<float2 *>(&ws_f32[(size_t)sk_id * sk_stride + (size_t)m1_z * N + n0]) = make_float2(0.0f, 0.0f);
                    }
                }
            }
        }
        return;
    }

    const int n_tiles_total = N >> 4;
    const int dec_nt = (cta_n >> 4) + warp_id;
    const bool valid_dec = (dec_nt < n_tiles_total);
    const uint8_t *dec_strip_base = q_data + (size_t)dec_nt * (size_t)k_tiles * (size_t)STRIP_BYTES;

    const int row_in_strip = lane >> 1;
    const int half_k = lane & 1;
    const int qtr_k = half_k * 2;
    const int dec_r_sw = warp_id * 16 + row_in_strip;
    const int dec_c0_phys = qtr_k ^ ((dec_r_sw >> 1) & 3);
    const int dec_c1_phys = (qtr_k + 1) ^ ((dec_r_sw >> 1) & 3);
    const uint32_t sb = (uint32_t)((row_in_strip * 16 + half_k * 8) & 63);
    const uint32_t salt_base = sb * C3;

    auto issue_stage = [&](int stage, int kt_idx) {
        if (tid < 64) {
            int r = tid >> 2;
            int c = tid & 3;
            int gm = cta_m + r;
            int c_phys = c ^ ((r >> 1) & 3);
            void *dst = &sA[stage][r][c_phys * 16];
            if (gm < M) cp_async_cg_16(dst, A + (size_t)gm * K + kt_idx * 64 + c * 16);
            else *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        }
        if (valid_dec && lane < STRIP_U4) {
            const uint8_t *sp = dec_strip_base + (size_t)kt_idx * (size_t)STRIP_BYTES;
            cp_async_cg_16(&s_strip[stage][warp_id][lane * 4], sp + lane * 16);
        }
        cp_async_commit();
    };

    auto decode_from_sstrip = [&](int stage, uint4 &w_lo, uint4 &w_hi) {
        const uint32_t *sb_ptr = s_strip[stage][warp_id];
        uint32_t t_cur = (K_C == 4) ? sb_ptr[lane] : sb_ptr[lane >> 1];
        const uint32_t *fb = sb_ptr + (T_BYTES / 4);
        uint32_t f0, f1, f2 = 0u;
        if constexpr (F_BITS == 2) {
            uint2 fv = reinterpret_cast<const uint2 *>(fb)[lane];
            f0 = fv.x; f1 = fv.y;
        } else {
            f0 = fb[lane * 3 + 0];
            f1 = fb[lane * 3 + 1];
            f2 = fb[lane * 3 + 2];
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
            uint32_t salt = C2 ^ (salt_base + (uint32_t)g * C3);
            return decode_step_smem<F_BITS, N_BINS>(st, salt, fv, s_tbl);
        };
        w_lo.x = dec_g(0); w_lo.y = dec_g(1); w_lo.z = dec_g(2); w_lo.w = dec_g(3);
        w_hi.x = dec_g(4); w_hi.y = dec_g(5); w_hi.z = dec_g(6); w_hi.w = dec_g(7);
    };

    issue_stage(0, kt0);
    cp_async_wait<0>();
    __syncthreads();

    if (valid_dec) {
        uint4 wl, wh;
        decode_from_sstrip(0, wl, wh);
        *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c0_phys * 16]) = wl;
        *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c1_phys * 16]) = wh;
    }
    if (kt0 + 1 < kt1) issue_stage(1, kt0 + 1);
    __syncthreads();

    int32_t acc[N_TILES][4];
    float   facc[(ACT_MODE >= 1 && !OUT_S32) ? N_TILES : 1][4];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        acc[ni][0] = 0; acc[ni][1] = 0; acc[ni][2] = 0; acc[ni][3] = 0;
        if constexpr (ACT_MODE >= 1 && !OUT_S32) {
            facc[ni][0] = 0.0f; facc[ni][1] = 0.0f; facc[ni][2] = 0.0f; facc[ni][3] = 0.0f;
        }
    }

    const int g_id = lane >> 2;
    const int t_in = lane & 3;
    const int k_b128_stride = K >> 7;

    for (int kt = kt0; kt < kt1; ++kt) {
        const int cur = (kt - kt0) & 1;
        const int nxt = cur ^ 1;
        const int nxt_kt = kt + 1;

        uint32_t af0, af1, af2, af3;
        uint32_t bf[N_TILES][2];
        {
            int r_loc = lane & 15;
            int c_p = (lane >> 4) ^ ((r_loc >> 1) & 3);
            ldmatrix_x4(af0, af1, af2, af3, &sA[cur][r_loc][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int r_w = warp_id * 16 + ni * 8 + (lane & 7);
            int c_p = ((lane >> 3) & 1) ^ ((r_w >> 1) & 3);
            ldmatrix_x2(bf[ni][0], bf[ni][1], &sW[cur][r_w][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            mma_m16n8k32_s8(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], af0, af1, af2, af3, bf[ni][0], bf[ni][1]);
        }

        {
            int r_loc = lane & 15;
            int c_p = (2 + (lane >> 4)) ^ ((r_loc >> 1) & 3);
            ldmatrix_x4(af0, af1, af2, af3, &sA[cur][r_loc][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int r_w = warp_id * 16 + ni * 8 + (lane & 7);
            int c_p = (2 + ((lane >> 3) & 1)) ^ ((r_w >> 1) & 3);
            ldmatrix_x2(bf[ni][0], bf[ni][1], &sW[cur][r_w][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            mma_m16n8k32_s8(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], af0, af1, af2, af3, bf[ni][0], bf[ni][1]);
        }

        if constexpr (ACT_MODE == 1 && !OUT_S32) {
            if ((kt & 1) == 1) {
                int kb = kt >> 1;
                int m0 = cta_m + g_id;
                int m1 = m0 + 8;
                float sa0 = (m0 < M) ? __ldg(s_act + (size_t)m0 * k_b128_stride + kb) : 0.0f;
                float sa1 = (m1 < M) ? __ldg(s_act + (size_t)m1 * k_b128_stride + kb) : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    facc[ni][0] += (float)acc[ni][0] * sa0;
                    facc[ni][1] += (float)acc[ni][1] * sa0;
                    facc[ni][2] += (float)acc[ni][2] * sa1;
                    facc[ni][3] += (float)acc[ni][3] * sa1;
                    acc[ni][0] = 0; acc[ni][1] = 0; acc[ni][2] = 0; acc[ni][3] = 0;
                }
            }
        } else if constexpr (ACT_MODE == 2 && !OUT_S32) {
            int m0 = cta_m + g_id;
            int m1 = m0 + 8;
            float sa0 = (m0 < M) ? __ldg(s_act + (size_t)m0 * k_tiles + kt) : 0.0f;
            float sa1 = (m1 < M) ? __ldg(s_act + (size_t)m1 * k_tiles + kt) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                facc[ni][0] += (float)acc[ni][0] * sa0;
                facc[ni][1] += (float)acc[ni][1] * sa0;
                facc[ni][2] += (float)acc[ni][2] * sa1;
                facc[ni][3] += (float)acc[ni][3] * sa1;
                acc[ni][0] = 0; acc[ni][1] = 0; acc[ni][2] = 0; acc[ni][3] = 0;
            }
        }

        if (nxt_kt < kt1) {
            cp_async_wait<0>();
            __syncwarp();
            if (valid_dec) {
                uint4 wl, wh;
                decode_from_sstrip(nxt, wl, wh);
                *reinterpret_cast<uint4 *>(&sW[nxt][dec_r_sw][dec_c0_phys * 16]) = wl;
                *reinterpret_cast<uint4 *>(&sW[nxt][dec_r_sw][dec_c1_phys * 16]) = wh;
            }
            __syncthreads();
            if (kt + 2 < kt1) {
                issue_stage(cur, kt + 2);
            }
        }
    }

    const int m0 = cta_m + g_id;
    const int m1 = m0 + 8;
    if constexpr (OUT_S32) {
        int32_t *C_s32 = reinterpret_cast<int32_t *>(out_ptr);
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int n0 = cta_n + warp_id * 16 + ni * 8 + t_in * 2;
            if (n0 + 1 < N) {
                if (m0 < M) {
                    if (gridDim.z == 1) { C_s32[(size_t)m0 * N + n0] = acc[ni][0]; C_s32[(size_t)m0 * N + n0 + 1] = acc[ni][1]; }
                    else { atomicAdd(&C_s32[(size_t)m0 * N + n0], acc[ni][0]); atomicAdd(&C_s32[(size_t)m0 * N + n0 + 1], acc[ni][1]); }
                }
                if (m1 < M) {
                    if (gridDim.z == 1) { C_s32[(size_t)m1 * N + n0] = acc[ni][2]; C_s32[(size_t)m1 * N + n0 + 1] = acc[ni][3]; }
                    else { atomicAdd(&C_s32[(size_t)m1 * N + n0], acc[ni][2]); atomicAdd(&C_s32[(size_t)m1 * N + n0 + 1], acc[ni][3]); }
                }
            }
        }
    } else {
        float sa0 = 1.0f, sa1 = 1.0f;
        if constexpr (ACT_MODE == 0) {
            sa0 = (m0 < M) ? __ldg(s_act + m0) : 0.0f;
            sa1 = (m1 < M) ? __ldg(s_act + m1) : 0.0f;
        }
        const size_t sk_stride = (size_t)M * (size_t)N;
        half *Y_f16 = reinterpret_cast<half *>(out_ptr);
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int n0 = cta_n + warp_id * 16 + ni * 8 + t_in * 2;
            if (n0 + 1 < N) {
                float sr0 = __ldg(s_row_eff + n0);
                float sr1 = __ldg(s_row_eff + n0 + 1);
                float v00, v01, v10, v11;
                if constexpr (ACT_MODE == 0) {
                    v00 = (float)acc[ni][0] * sa0 * sr0;
                    v01 = (float)acc[ni][1] * sa0 * sr1;
                    v10 = (float)acc[ni][2] * sa1 * sr0;
                    v11 = (float)acc[ni][3] * sa1 * sr1;
                } else {
                    v00 = facc[ni][0] * sr0;
                    v01 = facc[ni][1] * sr1;
                    v10 = facc[ni][2] * sr0;
                    v11 = facc[ni][3] * sr1;
                }
                if (ws_f32 != nullptr) {
                    if (m0 < M) *reinterpret_cast<float2 *>(&ws_f32[(size_t)sk_id * sk_stride + (size_t)m0 * N + n0]) = make_float2(v00, v01);
                    if (m1 < M) *reinterpret_cast<float2 *>(&ws_f32[(size_t)sk_id * sk_stride + (size_t)m1 * N + n0]) = make_float2(v10, v11);
                } else {
                    float b0 = (bias != nullptr) ? __half2float(__ldg(bias + n0)) : 0.0f;
                    float b1 = (bias != nullptr) ? __half2float(__ldg(bias + n0 + 1)) : 0.0f;
                    if (m0 < M) *reinterpret_cast<half2 *>(&Y_f16[(size_t)m0 * N + n0]) = __floats2half2_rn(v00 + b0, v01 + b1);
                    if (m1 < M) *reinterpret_cast<half2 *>(&Y_f16[(size_t)m1 * N + n0]) = __floats2half2_rn(v10 + b0, v11 + b1);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
s4x_v1p1_decode_reduce_f16_kernel(
    const float *__restrict__ ws_f32,
    const int8_t *__restrict__ sign_v128,
    const half *__restrict__ bias,
    half *__restrict__ Y_out,
    int M, int N, int split_k
) {
    const size_t sk_stride = (size_t)M * (size_t)N;
    if (sign_v128 == nullptr) {
        int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
        int total = M * N;
        if (idx + 3 < total) {
            float4 s = *reinterpret_cast<const float4 *>(ws_f32 + idx);
            for (int k = 1; k < split_k; ++k) {
                float4 v = *reinterpret_cast<const float4 *>(ws_f32 + (size_t)k * sk_stride + idx);
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            if (bias != nullptr) {
                int n0 = idx % N;
                const half2 *bh = reinterpret_cast<const half2 *>(bias + n0);
                half2 b0 = bh[0], b1 = bh[1];
                s.x += __half2float(__low2half(b0)); s.y += __half2float(__high2half(b0));
                s.z += __half2float(__low2half(b1)); s.w += __half2float(__high2half(b1));
            }
            half2 *o = reinterpret_cast<half2 *>(Y_out + idx);
            o[0] = __floats2half2_rn(s.x, s.y);
            o[1] = __floats2half2_rn(s.z, s.w);
        }
        return;
    }

    // Fused Deterministic Split-K Sum + Output RHT-128 Unrotation (1 warp per 128-element block)
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = N >> 7;
    if (warp_global >= M * blocks_per_row) return;
    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const int n_base = b * 128 + lane * 4;
    const int base = m * N + n_base;

    float4 s = *reinterpret_cast<const float4 *>(ws_f32 + base);
    for (int k = 1; k < split_k; ++k) {
        float4 v = *reinterpret_cast<const float4 *>(ws_f32 + (size_t)k * sk_stride + base);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    float v0 = s.x, v1 = s.y, v2 = s.z, v3 = s.w;
    warp_fwht128_inreg(v0, v1, v2, v3);

    const int8_t *sv = sign_v128 + lane * 4;
    v0 *= (float)sv[0]; v1 *= (float)sv[1];
    v2 *= (float)sv[2]; v3 *= (float)sv[3];
    if (bias != nullptr) {
        const half2 *bh2 = reinterpret_cast<const half2 *>(bias + n_base);
        half2 b01 = bh2[0], b23 = bh2[1];
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
        v2 += __half2float(__low2half(b23));
        v3 += __half2float(__high2half(b23));
    }
    half2 *out2 = reinterpret_cast<half2 *>(Y_out + base);
    out2[0] = __floats2half2_rn(v0, v1);
    out2[1] = __floats2half2_rn(v2, v3);
}


__global__ void __launch_bounds__(256)
s4x_v1p1_decode_reduce_bf16_kernel(
    const float *__restrict__ ws_f32,
    const int8_t *__restrict__ sign_v128,
    const half *__restrict__ bias,
    __nv_bfloat16 *__restrict__ Y_out,
    int M, int N, int split_k
) {
    const size_t sk_stride = (size_t)M * (size_t)N;
    if (sign_v128 == nullptr) {
        int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
        int total = M * N;
        if (idx + 3 < total) {
            float4 s = *reinterpret_cast<const float4 *>(ws_f32 + idx);
            for (int k = 1; k < split_k; ++k) {
                float4 v = *reinterpret_cast<const float4 *>(ws_f32 + (size_t)k * sk_stride + idx);
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            if (bias != nullptr) {
                int n0 = idx % N;
                const half2 *bh = reinterpret_cast<const half2 *>(bias + n0);
                half2 b0 = bh[0], b1 = bh[1];
                s.x += __half2float(__low2half(b0)); s.y += __half2float(__high2half(b0));
                s.z += __half2float(__low2half(b1)); s.w += __half2float(__high2half(b1));
            }
            __nv_bfloat162 *o = reinterpret_cast<__nv_bfloat162 *>(Y_out + idx);
            o[0] = __floats2bfloat162_rn(s.x, s.y);
            o[1] = __floats2bfloat162_rn(s.z, s.w);
        }
        return;
    }

    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = N >> 7;
    if (warp_global >= M * blocks_per_row) return;
    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const int n_base = b * 128 + lane * 4;
    const int base = m * N + n_base;

    float4 s = *reinterpret_cast<const float4 *>(ws_f32 + base);
    for (int k = 1; k < split_k; ++k) {
        float4 v = *reinterpret_cast<const float4 *>(ws_f32 + (size_t)k * sk_stride + base);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    float v0 = s.x, v1 = s.y, v2 = s.z, v3 = s.w;
    warp_fwht128_inreg(v0, v1, v2, v3);

    const int8_t *sv = sign_v128 + lane * 4;
    v0 *= (float)sv[0]; v1 *= (float)sv[1];
    v2 *= (float)sv[2]; v3 *= (float)sv[3];
    if (bias != nullptr) {
        const half2 *bh2 = reinterpret_cast<const half2 *>(bias + n_base);
        half2 b01 = bh2[0], b23 = bh2[1];
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
        v2 += __half2float(__low2half(b23));
        v3 += __half2float(__high2half(b23));
    }
    __nv_bfloat162 *out2 = reinterpret_cast<__nv_bfloat162 *>(Y_out + base);
    out2[0] = __floats2bfloat162_rn(v0, v1);
    out2[1] = __floats2bfloat162_rn(v2, v3);
}

__global__ void __launch_bounds__(256)
s4x_v1p1_decode_reduce_rht64_f16_kernel(
    const float *__restrict__ ws_f32,
    const int8_t *__restrict__ sign_v64,
    const half *__restrict__ bias,
    half *__restrict__ Y_out,
    int M, int N, int split_k
) {
    const size_t sk_stride = (size_t)M * (size_t)N;
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = N >> 6;
    if (warp_global >= M * blocks_per_row) return;
    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const int n_base = b * 64 + lane * 2;
    const int base = m * N + n_base;

    float2 s = *reinterpret_cast<const float2 *>(ws_f32 + base);
    for (int k = 1; k < split_k; ++k) {
        float2 v = *reinterpret_cast<const float2 *>(ws_f32 + (size_t)k * sk_stride + base);
        s.x += v.x; s.y += v.y;
    }
    float v0 = s.x, v1 = s.y;
    warp_fwht64_inreg(v0, v1);

    const int8_t *sv = sign_v64 + lane * 2;
    v0 *= (float)sv[0];
    v1 *= (float)sv[1];
    if (bias != nullptr) {
        half2 b01 = *reinterpret_cast<const half2 *>(bias + n_base);
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
    }
    *reinterpret_cast<half2 *>(Y_out + base) = __floats2half2_rn(v0, v1);
}

// ============================================================================
// 5. Mode 2..6: Ultra-Fast 1-Sync Double-Buffered Pipelined Prefill Tensor Core GEMM
//    - 256 B / 1024 B SMEM exact s8 LUT (zero L1 thrashing!)
//    - Preloaded B fragments (bf[N_TILES][2]) hiding ldmatrix latency!
//    - 2-Warp/Strip Cooperative Decode (COOP_2W=true) for 0.5 strip/warp!
//    - GM1 N-inner grid order for L2 residency of A!
//    - Fused In-Epilogue RHT-128 Unrotation reusing mainloop dynamic SMEM (0 B extra SMEM!)
// ============================================================================

template <
    int K_C, int F_BITS, int N_BINS,
    int BM, int BN, int WM, int WN, int NWARPS, int MIN_CTAS,
    bool COOP_2W, int ACT_MODE, bool OUT_S32, int FUSE_RHT_OUT
>
__global__ void __launch_bounds__(NWARPS * 32, MIN_CTAS)
s4x_v1p1_prefill_turbo_kernel(
    const int8_t *__restrict__ A,
    const float *__restrict__ s_act,
    const uint8_t *__restrict__ q_data,
    const float *__restrict__ s_row_eff,
    const int8_t *__restrict__ g_tbl,
    const int8_t *__restrict__ sign_v128,
    const half *__restrict__ bias,
    void *__restrict__ out_ptr,
    int M, int N, int K
) {
    static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
    static_assert(FUSE_RHT_OUT != 1 || BN == 128, "Fused RHT-128 output requires BN == 128");
    static_assert(FUSE_RHT_OUT != 2 || (BN == 64 || BN == 128), "Fused RHT-64 output requires BN == 64 or 128");
    constexpr int BK = 64;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int T_BYTES = (256 * K_C) / 8;
    constexpr int F_BYTES = (1024 * F_BITS) / 8;
    constexpr int STRIP_BYTES = T_BYTES + F_BYTES;
    constexpr int STRIPS_PER_CTA = BN / 16;
    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    static_assert(WARPS_M * WARPS_N == NWARPS, "WARPS mismatch");
    constexpr int M_TILES = WM / 16;
    constexpr int N_TILES = WN / 8;

    // Dynamic SMEM: sA[2][BM][64] + sW[2][BN][64] + s_tbl[N_BINS]
    // Reused in Fused RHT-128 Epilogue as float s_epi[WARPS_M][8][132] (<= 16,896 B << mainloop SMEM!)
    extern __shared__ int8_t smem_raw[];
    int8_t (*sA)[BM][BK] = reinterpret_cast<int8_t (*)[BM][BK]>(smem_raw);
    int8_t (*sW)[BN][BK] = reinterpret_cast<int8_t (*)[BN][BK]>(smem_raw + 2 * BM * BK);
    int8_t *s_tbl        = smem_raw + 2 * BM * BK + 2 * BN * BK;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    for (int j = tid; j < N_BINS; j += NTHREADS) s_tbl[j] = g_tbl[j];

    const int cta_n = blockIdx.x * BN;
    const int cta_m = blockIdx.y * BM;
    const int k_tiles = K >> 6;
    const int total_a_chunks = (BM * BK) >> 4;

    const int dec_strip_local = COOP_2W ? (warp_id >> 1) : warp_id;
    const int dec_half_strip  = COOP_2W ? (warp_id & 1) : 0;
    const bool active_dec = (dec_strip_local < STRIPS_PER_CTA);
    const int dec_nt = (cta_n >> 4) + dec_strip_local;
    const uint8_t *dec_strip_base = q_data + (size_t)dec_nt * (size_t)k_tiles * (size_t)STRIP_BYTES;

    const int row_in_strip = COOP_2W ? (dec_half_strip * 8 + (lane >> 2)) : (lane >> 1);
    const int qtr_k = COOP_2W ? (lane & 3) : ((lane & 1) * 2);
    const int dec_r_sw = dec_strip_local * 16 + row_in_strip;
    const int dec_c0_phys = qtr_k ^ ((dec_r_sw >> 1) & 3);
    const int dec_c1_phys = (qtr_k + 1) ^ ((dec_r_sw >> 1) & 3);

    const uint32_t sb = (uint32_t)((row_in_strip * 16 + (COOP_2W ? (lane & 3) * 4 : (lane & 1) * 8)) & 63);
    const bool full_m = (cta_m + BM <= M);

    auto issue_A = [&](int stage, int kt) {
        if (full_m) {
            #pragma unroll
            for (int idx = tid; idx < total_a_chunks; idx += NTHREADS) {
                int r = idx >> 2;
                int c = idx & 3;
                int c_phys = c ^ ((r >> 1) & 3);
                cp_async_cg_16(&sA[stage][r][c_phys * 16], A + (size_t)(cta_m + r) * K + kt * 64 + c * 16);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < total_a_chunks; idx += NTHREADS) {
                int r = idx >> 2;
                int c = idx & 3;
                int gm = cta_m + r;
                int c_phys = c ^ ((r >> 1) & 3);
                void *dst = &sA[stage][r][c_phys * 16];
                if (gm < M) cp_async_cg_16(dst, A + (size_t)gm * K + kt * 64 + c * 16);
                else *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    // Prologue: load sA[0] and decode strip kt=0 into sW[0]
    if (k_tiles > 0) issue_A(0, 0);
    __syncthreads(); // ensures s_tbl is ready

    if (active_dec && k_tiles > 0 && dec_nt < (N >> 4)) {
        if constexpr (COOP_2W) {
            StripLaneRaw2W<K_C, F_BITS> r0 = load_strip_2w<K_C, F_BITS>(dec_strip_base, dec_half_strip, lane);
            *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c0_phys * 16]) =
                decode_strip_2w<K_C, F_BITS, N_BINS>(r0, lane, sb, s_tbl);
        } else {
            StripLaneRaw1W<K_C, F_BITS> r0 = load_strip_1w<K_C, F_BITS>(dec_strip_base, lane);
            uint4 wl, wh;
            decode_strip_1w<K_C, F_BITS, N_BINS, false>(r0, lane, sb, nullptr, s_tbl, wl, wh);
            *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c0_phys * 16]) = wl;
            *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c1_phys * 16]) = wh;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    int32_t acc[M_TILES][N_TILES][4];
    float   facc[(ACT_MODE >= 1 && !OUT_S32) ? M_TILES : 1][(ACT_MODE >= 1 && !OUT_S32) ? N_TILES : 1][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            acc[mi][ni][0] = 0; acc[mi][ni][1] = 0;
            acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
            if constexpr (ACT_MODE >= 1 && !OUT_S32) {
                facc[mi][ni][0] = 0.0f; facc[mi][ni][1] = 0.0f;
                facc[mi][ni][2] = 0.0f; facc[mi][ni][3] = 0.0f;
            }
        }
    }

    const int g_id = lane >> 2;
    const int t_in = lane & 3;
    const int k_b128_stride = K >> 7;

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        int nxt_kt = kt + 1;

        if (nxt_kt < k_tiles) issue_A(nxt, nxt_kt);

        const bool do_dec = active_dec && (nxt_kt < k_tiles) && (dec_nt < (N >> 4));
        StripLaneRaw2W<K_C, F_BITS> r2_nxt;
        StripLaneRaw1W<K_C, F_BITS> r1_nxt;
        if (do_dec) {
            const uint8_t *sp = dec_strip_base + (size_t)nxt_kt * (size_t)STRIP_BYTES;
            if constexpr (COOP_2W) r2_nxt = load_strip_2w<K_C, F_BITS>(sp, dec_half_strip, lane);
            else r1_nxt = load_strip_1w<K_C, F_BITS>(sp, lane);
        }

        // ks = 0: preload ALL A and B fragments before issuing MMA!
        uint32_t af[M_TILES][4];
        uint32_t bf[N_TILES][2];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r_loc = warp_m * WM + mi * 16 + (lane & 15);
            int c_p = (lane >> 4) ^ ((r_loc >> 1) & 3);
            ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sA[cur][r_loc][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int r_w = warp_n * WN + ni * 8 + (lane & 7);
            int c_p = ((lane >> 3) & 1) ^ ((r_w >> 1) & 3);
            ldmatrix_x2(bf[ni][0], bf[ni][1], &sW[cur][r_w][c_p * 16]);
        }
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                mma_m16n8k32_s8(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                    bf[ni][0], bf[ni][1]
                );
            }
        }

        // Decode kt+1 strip in registers between ks=0 and ks=1
        uint4 w_lo_n, w_hi_n;
        if (do_dec) {
            if constexpr (COOP_2W) {
                w_lo_n = decode_strip_2w<K_C, F_BITS, N_BINS>(r2_nxt, lane, sb, s_tbl);
            } else {
                decode_strip_1w<K_C, F_BITS, N_BINS, false>(r1_nxt, lane, sb, nullptr, s_tbl, w_lo_n, w_hi_n);
            }
        }

        // ks = 1: preload ALL A and B fragments before issuing MMA!
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r_loc = warp_m * WM + mi * 16 + (lane & 15);
            int c_p = (2 + (lane >> 4)) ^ ((r_loc >> 1) & 3);
            ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], &sA[cur][r_loc][c_p * 16]);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int r_w = warp_n * WN + ni * 8 + (lane & 7);
            int c_p = (2 + ((lane >> 3) & 1)) ^ ((r_w >> 1) & 3);
            ldmatrix_x2(bf[ni][0], bf[ni][1], &sW[cur][r_w][c_p * 16]);
        }
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                mma_m16n8k32_s8(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                    af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                    bf[ni][0], bf[ni][1]
                );
            }
        }

        // Store decoded kt+1 weights into sW[nxt]
        if (do_dec) {
            *reinterpret_cast<uint4 *>(&sW[nxt][dec_r_sw][dec_c0_phys * 16]) = w_lo_n;
            if constexpr (!COOP_2W) {
                *reinterpret_cast<uint4 *>(&sW[nxt][dec_r_sw][dec_c1_phys * 16]) = w_hi_n;
            }
        }

        if constexpr (ACT_MODE == 1 && !OUT_S32) {
            if ((kt & 1) == 1) {
                int kb = kt >> 1;
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    int m0 = cta_m + warp_m * WM + mi * 16 + g_id;
                    int m1 = m0 + 8;
                    float sa0 = (m0 < M) ? __ldg(s_act + (size_t)m0 * k_b128_stride + kb) : 0.0f;
                    float sa1 = (m1 < M) ? __ldg(s_act + (size_t)m1 * k_b128_stride + kb) : 0.0f;
                    #pragma unroll
                    for (int ni = 0; ni < N_TILES; ++ni) {
                        facc[mi][ni][0] += (float)acc[mi][ni][0] * sa0;
                        facc[mi][ni][1] += (float)acc[mi][ni][1] * sa0;
                        facc[mi][ni][2] += (float)acc[mi][ni][2] * sa1;
                        facc[mi][ni][3] += (float)acc[mi][ni][3] * sa1;
                        acc[mi][ni][0] = 0; acc[mi][ni][1] = 0;
                        acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
                    }
                }
            }
        } else if constexpr (ACT_MODE == 2 && !OUT_S32) {
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int m0 = cta_m + warp_m * WM + mi * 16 + g_id;
                int m1 = m0 + 8;
                float sa0 = (m0 < M) ? __ldg(s_act + (size_t)m0 * k_tiles + kt) : 0.0f;
                float sa1 = (m1 < M) ? __ldg(s_act + (size_t)m1 * k_tiles + kt) : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    facc[mi][ni][0] += (float)acc[mi][ni][0] * sa0;
                    facc[mi][ni][1] += (float)acc[mi][ni][1] * sa0;
                    facc[mi][ni][2] += (float)acc[mi][ni][2] * sa1;
                    facc[mi][ni][3] += (float)acc[mi][ni][3] * sa1;
                    acc[mi][ni][0] = 0; acc[mi][ni][1] = 0;
                    acc[mi][ni][2] = 0; acc[mi][ni][3] = 0;
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();
    }

    // Epilogue
    if constexpr (OUT_S32) {
        int32_t *C_s32 = reinterpret_cast<int32_t *>(out_ptr);
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int m0 = cta_m + warp_m * WM + mi * 16 + g_id;
            int m1 = m0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int n0 = cta_n + warp_n * WN + ni * 8 + t_in * 2;
                if (m0 < M && n0 + 1 < N) {
                    C_s32[(size_t)m0 * N + n0 + 0] = acc[mi][ni][0];
                    C_s32[(size_t)m0 * N + n0 + 1] = acc[mi][ni][1];
                }
                if (m1 < M && n0 + 1 < N) {
                    C_s32[(size_t)m1 * N + n0 + 0] = acc[mi][ni][2];
                    C_s32[(size_t)m1 * N + n0 + 1] = acc[mi][ni][3];
                }
            }
        }
    } else if constexpr (FUSE_RHT_OUT == 1) {
        // Fused In-Epilogue RHT-128 Unrotation (BN == 128): reuses smem_raw (0 B extra SMEM!)
        float (*s_epi)[8][132] = reinterpret_cast<float (*)[8][132]>(smem_raw);
        half *Y_out = reinterpret_cast<half *>(out_ptr);
        const int8_t *sv = sign_v128 + lane * 4;
        float sv0 = (float)sv[0], sv1 = (float)sv[1], sv2 = (float)sv[2], sv3 = (float)sv[3];
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (bias != nullptr && cta_n + lane * 4 + 3 < N) {
            const half2 *bh2 = reinterpret_cast<const half2 *>(bias + cta_n + lane * 4);
            half2 bh01 = bh2[0], bh23 = bh2[1];
            b0 = __half2float(__low2half(bh01)); b1 = __half2float(__high2half(bh01));
            b2 = __half2float(__low2half(bh23)); b3 = __half2float(__high2half(bh23));
        }

        float sr_arr[N_TILES][2];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int n0 = cta_n + warp_n * WN + ni * 8 + t_in * 2;
            sr_arr[ni][0] = (n0 < N) ? __ldg(s_row_eff + n0) : 0.0f;
            sr_arr[ni][1] = (n0 + 1 < N) ? __ldg(s_row_eff + n0 + 1) : 0.0f;
        }

        constexpr int ROWS_PER_WN = 8 / WARPS_N;
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            #pragma unroll
            for (int half_r = 0; half_r < 2; ++half_r) {
                int m_row = cta_m + warp_m * WM + mi * 16 + half_r * 8 + g_id;
                float sa = 1.0f;
                if constexpr (ACT_MODE == 0) {
                    sa = (m_row < M) ? __ldg(s_act + m_row) : 0.0f;
                }
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    int n_local = warp_n * WN + ni * 8 + t_in * 2;
                    float v_a, v_b;
                    if constexpr (ACT_MODE == 0) {
                        v_a = (float)acc[mi][ni][half_r * 2 + 0] * sa * sr_arr[ni][0];
                        v_b = (float)acc[mi][ni][half_r * 2 + 1] * sa * sr_arr[ni][1];
                    } else {
                        v_a = facc[mi][ni][half_r * 2 + 0] * sr_arr[ni][0];
                        v_b = facc[mi][ni][half_r * 2 + 1] * sr_arr[ni][1];
                    }
                    s_epi[warp_m][g_id][n_local + 0] = v_a;
                    s_epi[warp_m][g_id][n_local + 1] = v_b;
                }
                __syncthreads();

                #pragma unroll
                for (int r_i = 0; r_i < ROWS_PER_WN; ++r_i) {
                    int r_local = warp_n * ROWS_PER_WN + r_i;
                    int gm = cta_m + warp_m * WM + mi * 16 + half_r * 8 + r_local;
                    if (gm < M) {
                        float4 fv = *reinterpret_cast<const float4 *>(&s_epi[warp_m][r_local][lane * 4]);
                        float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                        warp_fwht128_inreg(v0, v1, v2, v3);
                        v0 = v0 * sv0 + b0; v1 = v1 * sv1 + b1;
                        v2 = v2 * sv2 + b2; v3 = v3 * sv3 + b3;
                        half2 *dst = reinterpret_cast<half2 *>(Y_out + (size_t)gm * N + cta_n + lane * 4);
                        dst[0] = __floats2half2_rn(v0, v1);
                        dst[1] = __floats2half2_rn(v2, v3);
                    }
                }
                __syncthreads();
            }
        }
    } else if constexpr (FUSE_RHT_OUT == 2) {
        // Fused In-Epilogue RHT-64 Unrotation (BN == 64 or 128): reuses smem_raw (0 B extra SMEM!)
        float (*s_epi)[8][BN + 4] = reinterpret_cast<float (*)[8][BN + 4]>(smem_raw);
        half *Y_out = reinterpret_cast<half *>(out_ptr);
        const int8_t *sv = sign_v128 + lane * 2;
        float sv0 = (float)sv[0], sv1 = (float)sv[1];

        float sr_arr[N_TILES][2];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int n0 = cta_n + warp_n * WN + ni * 8 + t_in * 2;
            sr_arr[ni][0] = (n0 < N) ? __ldg(s_row_eff + n0) : 0.0f;
            sr_arr[ni][1] = (n0 + 1 < N) ? __ldg(s_row_eff + n0 + 1) : 0.0f;
        }

        constexpr int ROWS_PER_WN = 8 / WARPS_N;
        constexpr int N_BLKS64 = BN / 64;
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            #pragma unroll
            for (int half_r = 0; half_r < 2; ++half_r) {
                int m_row = cta_m + warp_m * WM + mi * 16 + half_r * 8 + g_id;
                float sa = 1.0f;
                if constexpr (ACT_MODE == 0) {
                    sa = (m_row < M) ? __ldg(s_act + m_row) : 0.0f;
                }
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    int n_local = warp_n * WN + ni * 8 + t_in * 2;
                    float v_a, v_b;
                    if constexpr (ACT_MODE == 0) {
                        v_a = (float)acc[mi][ni][half_r * 2 + 0] * sa * sr_arr[ni][0];
                        v_b = (float)acc[mi][ni][half_r * 2 + 1] * sa * sr_arr[ni][1];
                    } else {
                        v_a = facc[mi][ni][half_r * 2 + 0] * sr_arr[ni][0];
                        v_b = facc[mi][ni][half_r * 2 + 1] * sr_arr[ni][1];
                    }
                    s_epi[warp_m][g_id][n_local + 0] = v_a;
                    s_epi[warp_m][g_id][n_local + 1] = v_b;
                }
                __syncthreads();

                #pragma unroll
                for (int r_i = 0; r_i < ROWS_PER_WN; ++r_i) {
                    int r_local = warp_n * ROWS_PER_WN + r_i;
                    int gm = cta_m + warp_m * WM + mi * 16 + half_r * 8 + r_local;
                    if (gm < M) {
                        #pragma unroll
                        for (int blk = 0; blk < N_BLKS64; ++blk) {
                            int blk_n = cta_n + blk * 64;
                            if (blk_n < N) {
                                float2 fv = *reinterpret_cast<const float2 *>(&s_epi[warp_m][r_local][blk * 64 + lane * 2]);
                                float v0 = fv.x, v1 = fv.y;
                                warp_fwht64_inreg(v0, v1);
                                v0 *= sv0; v1 *= sv1;
                                if (bias != nullptr) {
                                    half2 b01 = *reinterpret_cast<const half2 *>(bias + blk_n + lane * 2);
                                    v0 += __half2float(__low2half(b01));
                                    v1 += __half2float(__high2half(b01));
                                }
                                *reinterpret_cast<half2 *>(Y_out + (size_t)gm * N + blk_n + lane * 2) = __floats2half2_rn(v0, v1);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        half *Y_f16 = reinterpret_cast<half *>(out_ptr);
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int n0 = cta_n + warp_n * WN + ni * 8 + t_in * 2;
            float sr0 = (n0 < N) ? __ldg(s_row_eff + n0) : 0.0f;
            float sr1 = (n0 + 1 < N) ? __ldg(s_row_eff + n0 + 1) : 0.0f;
            float b0 = (bias != nullptr && n0 < N) ? __half2float(__ldg(bias + n0)) : 0.0f;
            float b1 = (bias != nullptr && n0 + 1 < N) ? __half2float(__ldg(bias + n0 + 1)) : 0.0f;
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int m0 = cta_m + warp_m * WM + mi * 16 + g_id;
                int m1 = m0 + 8;
                if constexpr (ACT_MODE == 0) {
                    float sa0 = (m0 < M) ? __ldg(s_act + m0) : 0.0f;
                    float sa1 = (m1 < M) ? __ldg(s_act + m1) : 0.0f;
                    if (m0 < M && n0 + 1 < N) {
                        *reinterpret_cast<half2 *>(&Y_f16[(size_t)m0 * N + n0]) =
                            __floats2half2_rn((float)acc[mi][ni][0] * sa0 * sr0 + b0, (float)acc[mi][ni][1] * sa0 * sr1 + b1);
                    }
                    if (m1 < M && n0 + 1 < N) {
                        *reinterpret_cast<half2 *>(&Y_f16[(size_t)m1 * N + n0]) =
                            __floats2half2_rn((float)acc[mi][ni][2] * sa1 * sr0 + b0, (float)acc[mi][ni][3] * sa1 * sr1 + b1);
                    }
                } else {
                    if (m0 < M && n0 + 1 < N) {
                        *reinterpret_cast<half2 *>(&Y_f16[(size_t)m0 * N + n0]) =
                            __floats2half2_rn(facc[mi][ni][0] * sr0 + b0, facc[mi][ni][1] * sr1 + b1);
                    }
                    if (m1 < M && n0 + 1 < N) {
                        *reinterpret_cast<half2 *>(&Y_f16[(size_t)m1 * N + n0]) =
                            __floats2half2_rn(facc[mi][ni][2] * sr0 + b0, facc[mi][ni][3] * sr1 + b1);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 6. Fast Vectorized Input RHT-128 + Dynamic A8 Quantization (a8_b128 & a8_tok)
//    and Standalone Output RHT-128 Unrotation
// ============================================================================

__global__ void __launch_bounds__(256, 4)
s4x_v1p1_rht128_quant_b128_kernel(
    const half *__restrict__ X,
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
    const int base = m * K + b * 128 + lane * 4;

    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(X + base));
    half2 h01 = *reinterpret_cast<const half2 *>(&raw.x);
    half2 h23 = *reinterpret_cast<const half2 *>(&raw.y);
    const int8_t *su = sign_u128 + lane * 4;
    float v0 = __half2float(__low2half(h01))  * (float)su[0];
    float v1 = __half2float(__high2half(h01)) * (float)su[1];
    float v2 = __half2float(__low2half(h23))  * (float)su[2];
    float v3 = __half2float(__high2half(h23)) * (float)su[3];

    warp_fwht128_inreg(v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) s_act[warp_global] = scale;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    *reinterpret_cast<uint32_t *>(A_s8 + base) =
        ((uint32_t)(uint8_t)(int8_t)q0)
      | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
      | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
      | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
}

__global__ void __launch_bounds__(256, 4)
s4x_v1p1_rht128_quant_tok_kernel(
    const half *__restrict__ X,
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

    float local_max = 0.0f;
    for (int b = warp; b < blocks_per_row; b += 8) {
        int base = m * K + b * 128 + lane * 4;
        uint2 raw = __ldg(reinterpret_cast<const uint2 *>(X + base));
        half2 h01 = *reinterpret_cast<const half2 *>(&raw.x);
        half2 h23 = *reinterpret_cast<const half2 *>(&raw.y);
        float v0 = __half2float(__low2half(h01))  * s0;
        float v1 = __half2float(__high2half(h01)) * s1;
        float v2 = __half2float(__low2half(h23))  * s2;
        float v3 = __half2float(__high2half(h23)) * s3;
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
        int base = m * K + b * 128 + lane * 4;
        uint2 raw = __ldg(reinterpret_cast<const uint2 *>(X + base));
        half2 h01 = *reinterpret_cast<const half2 *>(&raw.x);
        half2 h23 = *reinterpret_cast<const half2 *>(&raw.y);
        float v0 = __half2float(__low2half(h01))  * s0;
        float v1 = __half2float(__high2half(h01)) * s1;
        float v2 = __half2float(__low2half(h23))  * s2;
        float v3 = __half2float(__high2half(h23)) * s3;
        warp_fwht128_inreg(v0, v1, v2, v3);
        int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
        int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
        int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
        int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
        *reinterpret_cast<uint32_t *>(A_s8 + base) =
            ((uint32_t)(uint8_t)(int8_t)q0)
          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    }
}

__global__ void __launch_bounds__(256, 4)
s4x_v1p1_rht128_unrot_f16_kernel(
    const half *__restrict__ Y_rot,
    const int8_t *__restrict__ sign_v128,
    const half *__restrict__ bias,
    half *__restrict__ Y_out,
    int M, int N
) {
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = N >> 7;
    if (warp_global >= M * blocks_per_row) return;

    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const int n_base = b * 128 + lane * 4;
    const int base = m * N + n_base;

    uint2 raw = __ldg(reinterpret_cast<const uint2 *>(Y_rot + base));
    half2 h01 = *reinterpret_cast<const half2 *>(&raw.x);
    half2 h23 = *reinterpret_cast<const half2 *>(&raw.y);
    float v0 = __half2float(__low2half(h01));
    float v1 = __half2float(__high2half(h01));
    float v2 = __half2float(__low2half(h23));
    float v3 = __half2float(__high2half(h23));

    warp_fwht128_inreg(v0, v1, v2, v3);

    const int8_t *sv = sign_v128 + lane * 4;
    v0 *= (float)sv[0]; v1 *= (float)sv[1];
    v2 *= (float)sv[2]; v3 *= (float)sv[3];
    if (bias != nullptr) {
        const half2 *bh2 = reinterpret_cast<const half2 *>(bias + n_base);
        half2 b01 = bh2[0], b23 = bh2[1];
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
        v2 += __half2float(__low2half(b23));
        v3 += __half2float(__high2half(b23));
    }
    half2 *out2 = reinterpret_cast<half2 *>(Y_out + base);
    out2[0] = __floats2half2_rn(v0, v1);
    out2[1] = __floats2half2_rn(v2, v3);
}

// ============================================================================
// 6b. RHT-64 Fallback Kernels (FORMAT.md §4: K%64==0 / N%64==0)
// ============================================================================

__global__ void __launch_bounds__(256, 4)
s4x_v1p1_rht64_quant_b64_kernel(
    const half *__restrict__ X,
    const int8_t *__restrict__ sign_u64,
    int8_t *__restrict__ A_s8,
    float *__restrict__ s_act,
    int M, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = K >> 6;
    if (warp_global >= M * blocks_per_row) return;

    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const int base = m * K + b * 64 + lane * 2;

    half2 h01 = __ldg(reinterpret_cast<const half2 *>(X + base));
    const int8_t *su = sign_u64 + lane * 2;
    float v0 = __half2float(__low2half(h01))  * (float)su[0];
    float v1 = __half2float(__high2half(h01)) * (float)su[1];

    warp_fwht64_inreg(v0, v1);

    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) s_act[warp_global] = scale;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    *reinterpret_cast<uint16_t *>(A_s8 + base) =
        (uint16_t)(((uint32_t)(uint8_t)(int8_t)q0) | ((uint32_t)(uint8_t)(int8_t)q1 << 8));
}

__global__ void __launch_bounds__(256, 4)
s4x_v1p1_rht64_quant_b128_kernel(
    const half *__restrict__ X,
    const int8_t *__restrict__ sign_u64,
    int8_t *__restrict__ A_s8,
    float *__restrict__ s_act,
    int M, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = K >> 7;
    if (warp_global >= M * blocks_per_row) return;

    const int m = warp_global / blocks_per_row;
    const int kb = warp_global - m * blocks_per_row;
    const int base0 = m * K + kb * 128 + lane * 2;
    const int base1 = base0 + 64;

    const int8_t *su = sign_u64 + lane * 2;
    float s0 = (float)su[0], s1 = (float)su[1];

    half2 h0 = __ldg(reinterpret_cast<const half2 *>(X + base0));
    half2 h1 = __ldg(reinterpret_cast<const half2 *>(X + base1));
    float v0 = __half2float(__low2half(h0)) * s0, v1 = __half2float(__high2half(h0)) * s1;
    float v2 = __half2float(__low2half(h1)) * s0, v3 = __half2float(__high2half(h1)) * s1;

    warp_fwht64_inreg(v0, v1);
    warp_fwht64_inreg(v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) s_act[warp_global] = scale;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    *reinterpret_cast<uint16_t *>(A_s8 + base0) =
        (uint16_t)(((uint32_t)(uint8_t)(int8_t)q0) | ((uint32_t)(uint8_t)(int8_t)q1 << 8));
    *reinterpret_cast<uint16_t *>(A_s8 + base1) =
        (uint16_t)(((uint32_t)(uint8_t)(int8_t)q2) | ((uint32_t)(uint8_t)(int8_t)q3 << 8));
}

__global__ void __launch_bounds__(256, 4)
s4x_v1p1_rht64_quant_tok_kernel(
    const half *__restrict__ X,
    const int8_t *__restrict__ sign_u64,
    int8_t *__restrict__ A_s8,
    float *__restrict__ s_act,
    int M, int K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_per_row = K >> 6;
    __shared__ float s_wmax[8];

    const int8_t *su = sign_u64 + lane * 2;
    float s0 = (float)su[0], s1 = (float)su[1];

    float local_max = 0.0f;
    for (int b = warp; b < blocks_per_row; b += 8) {
        int base = m * K + b * 64 + lane * 2;
        half2 h01 = __ldg(reinterpret_cast<const half2 *>(X + base));
        float v0 = __half2float(__low2half(h01))  * s0;
        float v1 = __half2float(__high2half(h01)) * s1;
        warp_fwht64_inreg(v0, v1);
        local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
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
        int base = m * K + b * 64 + lane * 2;
        half2 h01 = __ldg(reinterpret_cast<const half2 *>(X + base));
        float v0 = __half2float(__low2half(h01))  * s0;
        float v1 = __half2float(__high2half(h01)) * s1;
        warp_fwht64_inreg(v0, v1);
        int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
        int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
        *reinterpret_cast<uint16_t *>(A_s8 + base) =
            (uint16_t)(((uint32_t)(uint8_t)(int8_t)q0) | ((uint32_t)(uint8_t)(int8_t)q1 << 8));
    }
}

__global__ void __launch_bounds__(256, 4)
s4x_v1p1_rht64_unrot_f16_kernel(
    const half *__restrict__ Y_rot,
    const int8_t *__restrict__ sign_v64,
    const half *__restrict__ bias,
    half *__restrict__ Y_out,
    int M, int N
) {
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = N >> 6;
    if (warp_global >= M * blocks_per_row) return;

    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const int n_base = b * 64 + lane * 2;
    const int base = m * N + n_base;

    half2 h01 = __ldg(reinterpret_cast<const half2 *>(Y_rot + base));
    float v0 = __half2float(__low2half(h01));
    float v1 = __half2float(__high2half(h01));

    warp_fwht64_inreg(v0, v1);

    const int8_t *sv = sign_v64 + lane * 2;
    v0 *= (float)sv[0];
    v1 *= (float)sv[1];
    if (bias != nullptr) {
        half2 b01 = *reinterpret_cast<const half2 *>(bias + n_base);
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
    }
    *reinterpret_cast<half2 *>(Y_out + base) = __floats2half2_rn(v0, v1);
}

// ============================================================================
// 7. Host Table Management & Dispatchers
// ============================================================================

extern "C" cudaError_t s4x_v1p1_sm86_init_tables(s4x_v1p1_sm86_tables_t *tbls) {
    if (!tbls) return cudaErrorInvalidValue;
    int8_t h_tbl_256[256], h_tbl_1024[1024];
    s4x_v1p1_init_s8_table_256(h_tbl_256);
    s4x_v1p1_init_s8_table_1024(h_tbl_1024);

    tbls->d_tbl_256 = nullptr;
    tbls->d_tbl_1024 = nullptr;
    cudaError_t err;
    err = cudaMalloc(&tbls->d_tbl_256, 256); if (err != cudaSuccess) return err;
    err = cudaMalloc(&tbls->d_tbl_1024, 1024);
    if (err != cudaSuccess) { cudaFree(tbls->d_tbl_256); tbls->d_tbl_256 = nullptr; return err; }
    err = cudaMemcpy(tbls->d_tbl_256, h_tbl_256, 256, cudaMemcpyHostToDevice); if (err != cudaSuccess) return err;
    err = cudaMemcpy(tbls->d_tbl_1024, h_tbl_1024, 1024, cudaMemcpyHostToDevice); if (err != cudaSuccess) return err;
    return cudaGetLastError();
}

extern "C" cudaError_t s4x_v1p1_sm86_free_tables(s4x_v1p1_sm86_tables_t *tbls) {
    if (!tbls) return cudaSuccess;
    if (tbls->d_tbl_256) cudaFree(tbls->d_tbl_256);
    if (tbls->d_tbl_1024) cudaFree(tbls->d_tbl_1024);
    tbls->d_tbl_256 = nullptr; tbls->d_tbl_1024 = nullptr;
    return cudaSuccess;
}

template <typename KFn>
static inline void launch_prefill_cfg(
    KFn kptr, size_t smem_bytes, int min_ctas, dim3 grid, int nthreads, cudaStream_t stream,
    const int8_t *d_A, const float *d_s_act, const uint8_t *d_q_data,
    const float *d_s_row_eff, const int8_t *d_tbl, const int8_t *d_sign_v128,
    const half *d_bias, void *d_out, int M, int N, int K
) {
    // Cache attribute setup per kernel pointer (zero repeated runtime stalls, 100% CUDA Graph safe)
    static KFn s_last_kptr = nullptr;
    static size_t s_last_smem = 0;
    if (kptr != s_last_kptr || smem_bytes > s_last_smem) {
        if (smem_bytes > 49152) {
            cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            cudaFuncSetAttribute(kptr, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        } else if (min_ctas >= 2 && smem_bytes > 32768) {
            cudaFuncSetAttribute(kptr, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        }
        s_last_kptr = kptr;
        s_last_smem = smem_bytes;
    }
    kptr<<<grid, nthreads, smem_bytes, stream>>>(
        d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v128, d_bias, d_out, M, N, K
    );
}

template <int K_C, int F_BITS, int N_BINS, int ACT_MODE, bool OUT_S32, int RHT_OUT_BLK>
static cudaError_t dispatch_v1p1_impl(
    const int8_t *d_A, const float *d_s_act, const uint8_t *d_q_data,
    const float *d_s_row_eff, const s4x_v1p1_sm86_tables_t *tbls,
    const int8_t *d_sign_v, const half *d_bias,
    void *d_out, float *d_ws,
    int M, int N, int K, int force_mode, int split_k, cudaStream_t stream
) {
    if (!d_A || !d_q_data || !tbls || !d_out) return cudaErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return cudaErrorInvalidValue;
    if constexpr (!OUT_S32) {
        if (!d_s_act || !d_s_row_eff) return cudaErrorInvalidValue;
        if constexpr (ACT_MODE == 1) {
            if ((K & 127) != 0) return cudaErrorInvalidValue;
        }
    }
    if (force_mode < 0 || force_mode > 6) return cudaErrorInvalidValue;
    if (force_mode == 1 && M > 8) return cudaErrorInvalidValue;

    const int8_t *d_tbl = (N_BINS == 256) ? tbls->d_tbl_256 : tbls->d_tbl_1024;
    if (!d_tbl) return cudaErrorInvalidValue;
    const bool want_rht_out = (!OUT_S32 && d_sign_v != nullptr);
    if constexpr (RHT_OUT_BLK == 128) {
        if (want_rht_out && (N & 127) != 0) return cudaErrorInvalidValue;
    } else if constexpr (RHT_OUT_BLK == 64) {
        if (want_rht_out && (N & 63) != 0) return cudaErrorInvalidValue;
    }

    int mode = force_mode;
    if (mode == 0) {
        if (M <= 1) {
            mode = 1;
        } else if (M <= 4) {
            // For skinny N <= 512 (e.g. Muse-Glimmer K/V 128x6656, 256x6656), Mode 8 TC Split-K
            // beats Mode 1 by ~1.5-2.0x; for wide N, Mode 1 GEMV has lower overhead at M <= 4.
            mode = (N <= 512) ? 8 : 1;
        } else if (M <= 32) {
            // sm_86 Small-Batch Multi-M TC Split-K (BM=16, BN=64, 4W) for M=5..32!
            mode = 8;
        } else if (M <= 64) {
            mode = (N <= 512 || (N % 128 != 0)) ? 2 : 3;
        } else if (M >= 256 && (ACT_MODE == 0 || OUT_S32)) {
            if (N <= 512) {
                if (M <= 512) mode = 2;
                else mode = (N <= 128) ? 4 : 6;
            } else if (N % 128 == 0 && !(N <= 4096 && K >= 8192 && M <= 512)) {
                mode = 6;
            } else {
                mode = 5;
            }
        } else {
            mode = (N <= 512) ? 2 : ((N % 128 == 0) ? 4 : 5);
        }
    }
    if constexpr (ACT_MODE >= 1 && !OUT_S32) {
        if (mode == 6) mode = (N % 128 == 0) ? 4 : 5;
    }

    // Mode 1: Decode GEMV (M <= 8) with sm_86 48-SM wave-aligned Split-K & single-pass fused RHT-128
    if (mode == 1) {
        int max_sk = (ACT_MODE == 1 && !OUT_S32) ? (K / 128) : (K / 64);
        if (max_sk < 1) max_sk = 1;

        // Fast single-pass fused RHT-128 path (zero workspace, zero reduce kernel) for M=1 when N/128 >= 96 (2x48 SMs)
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 128) {
            if (false && split_k <= 0 && M == 1 && (N & 127) == 0 && (N / 128) >= 96) {
                dim3 grid(N / 128);
                dim3 block(256);
                s4x_v1p1_decode_fused_rht128_sm86_kernel<K_C, F_BITS, N_BINS, 1, ACT_MODE><<<grid, block, 0, stream>>>(
                    d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, K);
                return cudaGetLastError();
            }
        }

        int sk = split_k;
        if (sk <= 0) {
            int n_ctas = (N + 31) / 32;
            // Empirically optimal 28-SM RTX 3060 Split-K (verified across 128..19968 shapes)
            if (n_ctas <= 16) {
                sk = (224 + n_ctas - 1) / n_ctas;
                if (sk > 24) sk = 24;
            } else if (K >= 16384) {
                sk = 16;
            } else if (n_ctas <= 32) {
                sk = 8;
            } else if (n_ctas <= 128) {
                sk = (M >= 4 && K >= 8192) ? 8 : 6;
            } else {
                sk = (M >= 4 && K <= 6656) ? 4 : 6;
            }
            if constexpr (!OUT_S32) {
                if (d_ws == nullptr) {
                    sk = 1;
                } else {
                    int max_ws_sk = (M > 0) ? (64 / M) : 1;
                    if (max_ws_sk < 1) max_ws_sk = 1;
                    if (sk > max_ws_sk) sk = max_ws_sk;
                }
            }
            if (sk > max_sk) sk = max_sk;
        } else if (sk > max_sk) {
            sk = max_sk;
        }
        bool use_ws = (!OUT_S32) && (sk > 1 || want_rht_out || d_bias != nullptr);
        if (use_ws && d_ws == nullptr) return cudaErrorInvalidValue;
        if constexpr (OUT_S32) {
            if (sk > 1) cudaMemsetAsync(d_out, 0, (size_t)M * N * sizeof(int32_t), stream);
        }
        const int k_tiles_h = K >> 6;
        const int kt_per_split_h = (ACT_MODE == 1 && !OUT_S32)
            ? ((((k_tiles_h >> 1) + sk - 1) / sk) << 1)
            : ((k_tiles_h + sk - 1) / sk);
        sk = (k_tiles_h + kt_per_split_h - 1) / kt_per_split_h;
        dim3 grid((N + 31) / 32, sk);
        dim3 block(64);
        float *ws_arg = use_ws ? d_ws : nullptr;
        if (M <= 1) {
            s4x_v1p1_decode_gemv_kernel<K_C, F_BITS, N_BINS, 1, ACT_MODE, OUT_S32><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_out, ws_arg, M, N, K, kt_per_split_h);
        } else if (M <= 4) {
            s4x_v1p1_decode_gemv_kernel<K_C, F_BITS, N_BINS, 4, ACT_MODE, OUT_S32><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_out, ws_arg, M, N, K, kt_per_split_h);
        } else {
            s4x_v1p1_decode_gemv_kernel<K_C, F_BITS, N_BINS, 8, ACT_MODE, OUT_S32><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_out, ws_arg, M, N, K, kt_per_split_h);
        }
        if constexpr (!OUT_S32) {
            if (use_ws) {
                if (want_rht_out) {
                    if constexpr (RHT_OUT_BLK == 64) {
                        int total_blocks = M * (N >> 6);
                        s4x_v1p1_decode_reduce_rht64_f16_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
                            d_ws, d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, sk);
                    } else {
                        int total_blocks = M * (N >> 7);
                        s4x_v1p1_decode_reduce_f16_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
                            d_ws, d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, sk);
                    }
                } else {
                    int quads = (M * N) >> 2;
                    s4x_v1p1_decode_reduce_f16_kernel<<<(quads + 255) / 256, 256, 0, stream>>>(
                        d_ws, nullptr, d_bias, reinterpret_cast<half *>(d_out), M, N, sk);
                }
            }
        }
        return cudaGetLastError();
    }

    // Mode 8: sm_86 Small-Batch Multi-M Tensor Core Split-K (BM=16, BN=64, 4W) for M = 5..32
    if (mode == 8) {
        int max_sk = (ACT_MODE == 1 && !OUT_S32) ? (K / 128) : (K / 64);
        if (max_sk < 1) max_sk = 1;
        int n_ctas = (N + 63) / 64;
        int m_ctas = (M + 15) / 16;
        int base_ctas = n_ctas * m_ctas;
        int sk = split_k;
        if (sk <= 0) {
            if (d_ws != nullptr && !OUT_S32) {
                if (base_ctas <= 16) {
                    sk = (112 + base_ctas - 1) / base_ctas;
                    if (sk > 16) sk = 16;
                } else if (K >= 16384) {
                    sk = 8;
                } else if (base_ctas <= 168) {
                    sk = (K >= 6144 && M <= 8) ? 6 : 4;
                } else {
                    sk = (K >= 4096) ? 4 : 2;
                }
                if (sk < 1) sk = 1;
                // Strictly obey the C-ABI decode workspace contract: sk * M <= 64 (8 * 8 * N floats).
                int max_ws_sk = (M > 0) ? (64 / M) : 1;
                if (max_ws_sk < 1) max_ws_sk = 1;
                if (sk > max_ws_sk) sk = max_ws_sk;
            } else {
                sk = 1;
            }
        }
        if (sk > max_sk) sk = max_sk;
        bool use_ws = (!OUT_S32) && (d_ws != nullptr) && (sk > 1 || want_rht_out);
        if (!use_ws && !OUT_S32) sk = 1;
        if constexpr (OUT_S32) {
            if (sk > 1) cudaMemsetAsync(d_out, 0, (size_t)M * N * sizeof(int32_t), stream);
        }
        const int k_tiles_h = K >> 6;
        const int kt_per_split_h = (ACT_MODE == 1 && !OUT_S32)
            ? ((((k_tiles_h >> 1) + sk - 1) / sk) << 1)
            : ((k_tiles_h + sk - 1) / sk);
        sk = (k_tiles_h + kt_per_split_h - 1) / kt_per_split_h;
        dim3 grid(n_ctas, m_ctas, sk);
        dim3 block(128);
        const half *dir_bias = (!OUT_S32 && !use_ws && !want_rht_out) ? d_bias : nullptr;
        s4x_v1p1_smallm_tc_sm86_kernel<K_C, F_BITS, N_BINS, ACT_MODE, OUT_S32><<<grid, block, 0, stream>>>(
            d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, dir_bias, d_out, use_ws ? d_ws : nullptr, M, N, K, kt_per_split_h);
        if constexpr (!OUT_S32) {
            if (use_ws) {
                if (want_rht_out) {
                    if constexpr (RHT_OUT_BLK == 64) {
                        int total_blocks = M * (N >> 6);
                        s4x_v1p1_decode_reduce_rht64_f16_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
                            d_ws, d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, sk);
                    } else {
                        int total_blocks = M * (N >> 7);
                        s4x_v1p1_decode_reduce_f16_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
                            d_ws, d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, sk);
                    }
                } else {
                    int quads = (M * N) >> 2;
                    s4x_v1p1_decode_reduce_f16_kernel<<<(quads + 255) / 256, 256, 0, stream>>>(
                        d_ws, nullptr, d_bias, reinterpret_cast<half *>(d_out), M, N, sk);
                }
            } else if (want_rht_out) {
                if constexpr (RHT_OUT_BLK == 64) {
                    return s4x_v1p1_sm86_rht64_unrot_f16(reinterpret_cast<half *>(d_out), d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, stream);
                } else {
                    return s4x_v1p1_sm86_rht128_unrot_f16(reinterpret_cast<half *>(d_out), d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, stream);
                }
            }
        }
        return cudaGetLastError();
    }

    const half *direct_bias = (!OUT_S32 && !want_rht_out) ? d_bias : nullptr;
    constexpr int FUSE_MODE = (RHT_OUT_BLK == 64) ? 2 : 1;

    // Mode 2: 64x64, 8W, COOP_2W, 2 CTAs/SM (Fused RHT-64 Epilogue when RHT_OUT_BLK==64!)
    if (mode == 2) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        size_t sb = (size_t)2 * 64 * 64 + 2 * 64 * 64 + N_BINS;
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 64) {
            if (want_rht_out) {
                launch_prefill_cfg(
                    s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 64, 64, 32, 16, 8, 2, true, ACT_MODE, false, 2>,
                    sb, 2, grid, 256, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K
                );
                return cudaGetLastError();
            }
        }
        launch_prefill_cfg(
            s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 64, 64, 32, 16, 8, 2, true, ACT_MODE, OUT_S32, 0>,
            sb, 2, grid, 256, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K
        );
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 128) {
            if (want_rht_out) {
                return s4x_v1p1_sm86_rht128_unrot_f16(reinterpret_cast<half *>(d_out), d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, stream);
            }
        }
        return cudaGetLastError();
    }

    // Mode 3: 64x128, 8W, 2 CTAs/SM (1 CTA/SM for a8_b64 to guarantee 0-byte spill), Fused RHT-128 / RHT-64 Epilogue
    if (mode == 3) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        size_t sb = (size_t)2 * 64 * 64 + 2 * 128 * 64 + N_BINS;
        constexpr int MC3 = (ACT_MODE == 2 && !OUT_S32) ? 1 : 2;
        if constexpr (!OUT_S32) {
            if (want_rht_out) {
                launch_prefill_cfg(
                    s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 64, 128, 32, 32, 8, MC3, false, ACT_MODE, false, FUSE_MODE>,
                    sb, MC3, grid, 256, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K
                );
                return cudaGetLastError();
            }
        }
        launch_prefill_cfg(
            s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 64, 128, 32, 32, 8, MC3, false, ACT_MODE, OUT_S32, 0>,
            sb, MC3, grid, 256, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K
        );
        return cudaGetLastError();
    }

    // Mode 4: 128x128 (WM=64, WN=32, 8W)
    if (mode == 4) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        size_t sb = (size_t)2 * 128 * 64 + 2 * 128 * 64 + N_BINS;
        constexpr int MC4 = ((ACT_MODE >= 1 && !OUT_S32) || (F_BITS == 3)) ? 1 : 2;
        if constexpr (!OUT_S32) {
            if (want_rht_out) {
                launch_prefill_cfg(
                    s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 128, 128, 64, 32, 8, MC4, false, ACT_MODE, false, FUSE_MODE>,
                    sb, MC4, grid, 256, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K
                );
                return cudaGetLastError();
            }
        }
        launch_prefill_cfg(
            s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 128, 128, 64, 32, 8, MC4, false, ACT_MODE, OUT_S32, 0>,
            sb, MC4, grid, 256, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K
        );
        return cudaGetLastError();
    }

    // Mode 5: 256x64, 8W, COOP_2W
    if (mode == 5) {
        dim3 grid((N + 63) / 64, (M + 255) / 256);
        size_t sb = (size_t)2 * 256 * 64 + 2 * 64 * 64 + N_BINS;
        constexpr int MC5 = (ACT_MODE >= 1 && !OUT_S32) ? 1 : 2;
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 64) {
            if (want_rht_out) {
                launch_prefill_cfg(
                    s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 256, 64, 64, 32, 8, MC5, true, ACT_MODE, false, 2>,
                    sb, MC5, grid, 256, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K
                );
                return cudaGetLastError();
            }
        }
        launch_prefill_cfg(
            s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 256, 64, 64, 32, 8, MC5, true, ACT_MODE, OUT_S32, 0>,
            sb, MC5, grid, 256, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K
        );
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 128) {
            if (want_rht_out) {
                return s4x_v1p1_sm86_rht128_unrot_f16(reinterpret_cast<half *>(d_out), d_sign_v, d_bias, reinterpret_cast<half *>(d_out), M, N, stream);
            }
        }
        return cudaGetLastError();
    }

    // Mode 6: 256x128, 16W (512 threads), COOP_2W, Fused RHT-128 / RHT-64 Epilogue
    if (mode == 6) {
        if constexpr (ACT_MODE == 0 || OUT_S32) {
            dim3 grid((N + 127) / 128, (M + 255) / 256);
            size_t sb = (size_t)2 * 256 * 64 + 2 * 128 * 64 + N_BINS;
            if constexpr (!OUT_S32) {
                if (want_rht_out) {
                    launch_prefill_cfg(
                        s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 256, 128, 64, 32, 16, 1, true, 0, false, FUSE_MODE>,
                        sb, 1, grid, 512, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K
                    );
                    return cudaGetLastError();
                }
            }
            launch_prefill_cfg(
                s4x_v1p1_prefill_turbo_kernel<K_C, F_BITS, N_BINS, 256, 128, 64, 32, 16, 1, true, 0, OUT_S32, 0>,
                sb, 1, grid, 512, stream, d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K
            );
            return cudaGetLastError();
        }
    }

    return cudaErrorInvalidValue;
}

#define DISPATCH_V1P1_RATE(ACT_M, OUT32, RHT_BLK) \
    switch (rate) { \
        case S4X_V1P1_RATE_2P5: return dispatch_v1p1_impl<2, 2,  256, ACT_M, OUT32, RHT_BLK>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v, d_bias, d_out, d_ws, M, N, K, force_mode, split_k, stream); \
        case S4X_V1P1_RATE_3P0: return dispatch_v1p1_impl<4, 2,  256, ACT_M, OUT32, RHT_BLK>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v, d_bias, d_out, d_ws, M, N, K, force_mode, split_k, stream); \
        case S4X_V1P1_RATE_3P5: return dispatch_v1p1_impl<2, 3,  256, ACT_M, OUT32, RHT_BLK>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v, d_bias, d_out, d_ws, M, N, K, force_mode, split_k, stream); \
        case S4X_V1P1_RATE_4P0: return dispatch_v1p1_impl<4, 3, 1024, ACT_M, OUT32, RHT_BLK>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v, d_bias, d_out, d_ws, M, N, K, force_mode, split_k, stream); \
        default: return cudaErrorInvalidValue; \
    }

extern "C" cudaError_t s4x_v1p1_sm86_gemm_s32(
    const int8_t *d_A,
    const uint8_t *d_q_data,
    const s4x_v1p1_sm86_tables_t *tbls,
    int32_t *d_C_s32,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    int force_mode,
    int split_k,
    cudaStream_t stream
) {
    const float *d_s_act = nullptr;
    const float *d_s_row_eff = nullptr;
    const int8_t *d_sign_v = nullptr;
    const half *d_bias = nullptr;
    void *d_out = d_C_s32;
    float *d_ws = nullptr;
    DISPATCH_V1P1_RATE(0, true, 128);
}

extern "C" cudaError_t s4x_v1p1_sm86_gemm_f16(
    const int8_t *d_A,
    const float *d_s_act,
    const uint8_t *d_q_data,
    const float *d_s_row_eff,
    const s4x_v1p1_sm86_tables_t *tbls,
    const int8_t *d_sign_v128,
    const half *d_bias,
    half *d_Y_f16,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    int force_mode,
    int split_k,
    float *d_workspace_f32,
    cudaStream_t stream
) {
    const int8_t *d_sign_v = d_sign_v128;
    void *d_out = d_Y_f16;
    float *d_ws = d_workspace_f32;
    if (act_mode == S4X_V1P1_ACT_TOK) {
        DISPATCH_V1P1_RATE(0, false, 128);
    } else if (act_mode == S4X_V1P1_ACT_B128) {
        DISPATCH_V1P1_RATE(1, false, 128);
    }
    return cudaErrorInvalidValue;
}

extern "C" cudaError_t s4x_v1p1_sm86_gemm_f16_rht64(
    const int8_t *d_A,
    const float *d_s_act,
    const uint8_t *d_q_data,
    const float *d_s_row_eff,
    const s4x_v1p1_sm86_tables_t *tbls,
    const int8_t *d_sign_v64,
    const half *d_bias,
    half *d_Y_f16,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    int force_mode,
    int split_k,
    float *d_workspace_f32,
    cudaStream_t stream
) {
    const int8_t *d_sign_v = d_sign_v64;
    void *d_out = d_Y_f16;
    float *d_ws = d_workspace_f32;
    if (act_mode == S4X_V1P1_ACT_TOK) {
        DISPATCH_V1P1_RATE(0, false, 64);
    } else if (act_mode == S4X_V1P1_ACT_B128) {
        DISPATCH_V1P1_RATE(1, false, 64);
    } else if (act_mode == S4X_V1P1_ACT_B64) {
        DISPATCH_V1P1_RATE(2, false, 64);
    }
    return cudaErrorInvalidValue;
}

extern "C" cudaError_t s4x_v1p1_sm86_fused_rht128_quant_a8(
    const half *d_X_f16,
    const int8_t *d_sign_u128,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    s4x_v1p1_act_mode_t act_mode,
    cudaStream_t stream
) {
    if (!d_X_f16 || !d_sign_u128 || !d_A_s8 || !d_s_act || M <= 0 || K <= 0 || (K & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    if (act_mode == S4X_V1P1_ACT_B128) {
        int total_blocks = M * (K >> 7);
        int grid = (total_blocks + 7) / 8;
        s4x_v1p1_rht128_quant_b128_kernel<<<grid, 256, 0, stream>>>(d_X_f16, d_sign_u128, d_A_s8, d_s_act, M, K);
    } else if (act_mode == S4X_V1P1_ACT_TOK) {
        s4x_v1p1_rht128_quant_tok_kernel<<<M, 256, 0, stream>>>(d_X_f16, d_sign_u128, d_A_s8, d_s_act, M, K);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t s4x_v1p1_sm86_rht128_unrot_f16(
    const half *d_Y_rot,
    const int8_t *d_sign_v128,
    const half *d_bias,
    half *d_Y_out,
    int M, int N,
    cudaStream_t stream
) {
    if (!d_Y_rot || !d_sign_v128 || !d_Y_out || M <= 0 || N <= 0 || (N & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    int total_blocks = M * (N >> 7);
    int grid = (total_blocks + 7) / 8;
    s4x_v1p1_rht128_unrot_f16_kernel<<<grid, 256, 0, stream>>>(d_Y_rot, d_sign_v128, d_bias, d_Y_out, M, N);
    return cudaGetLastError();
}

extern "C" cudaError_t s4x_v1p1_sm86_fused_rht64_quant_a8(
    const half *d_X_f16,
    const int8_t *d_sign_u64,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    s4x_v1p1_act_mode_t act_mode,
    cudaStream_t stream
) {
    if (!d_X_f16 || !d_sign_u64 || !d_A_s8 || !d_s_act || M <= 0 || K <= 0 || (K & 63) != 0) {
        return cudaErrorInvalidValue;
    }
    if (act_mode == S4X_V1P1_ACT_B64) {
        int total_blocks = M * (K >> 6);
        int grid = (total_blocks + 7) / 8;
        s4x_v1p1_rht64_quant_b64_kernel<<<grid, 256, 0, stream>>>(d_X_f16, d_sign_u64, d_A_s8, d_s_act, M, K);
    } else if (act_mode == S4X_V1P1_ACT_B128) {
        if ((K & 127) != 0) return cudaErrorInvalidValue;
        int total_blocks = M * (K >> 7);
        int grid = (total_blocks + 7) / 8;
        s4x_v1p1_rht64_quant_b128_kernel<<<grid, 256, 0, stream>>>(d_X_f16, d_sign_u64, d_A_s8, d_s_act, M, K);
    } else if (act_mode == S4X_V1P1_ACT_TOK) {
        s4x_v1p1_rht64_quant_tok_kernel<<<M, 256, 0, stream>>>(d_X_f16, d_sign_u64, d_A_s8, d_s_act, M, K);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

extern "C" cudaError_t s4x_v1p1_sm86_rht64_unrot_f16(
    const half *d_Y_rot,
    const int8_t *d_sign_v64,
    const half *d_bias,
    half *d_Y_out,
    int M, int N,
    cudaStream_t stream
) {
    if (!d_Y_rot || !d_sign_v64 || !d_Y_out || M <= 0 || N <= 0 || (N & 63) != 0) {
        return cudaErrorInvalidValue;
    }
    int total_blocks = M * (N >> 6);
    int grid = (total_blocks + 7) / 8;
    s4x_v1p1_rht64_unrot_f16_kernel<<<grid, 256, 0, stream>>>(d_Y_rot, d_sign_v64, d_bias, d_Y_out, M, N);
    return cudaGetLastError();
}


template <int K_C, int F_BITS, int N_BINS, int ACT_MODE>
static cudaError_t dispatch_v1p1_bf16_decode_impl(
    const int8_t *d_A, const float *d_s_act, const uint8_t *d_q_data,
    const float *d_s_row_eff, const s4x_v1p1_sm86_tables_t *tbls,
    const int8_t *d_sign_v128, const half *d_bias,
    __nv_bfloat16 *d_Y_bf16, float *d_ws,
    int M, int N, int K, int split_k, cudaStream_t stream
) {
    if (!d_A || !d_s_act || !d_q_data || !d_s_row_eff || !tbls || !d_Y_bf16 || !d_ws) return cudaErrorInvalidValue;
    if (M <= 0 || M > 32 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    const int8_t *d_tbl = (N_BINS == 256) ? tbls->d_tbl_256 : tbls->d_tbl_1024;
    const bool want_rht_out = (d_sign_v128 != nullptr);
    if (want_rht_out && (N & 127) != 0) return cudaErrorInvalidValue;

    int max_sk = (ACT_MODE == 1) ? (K / 128) : (K / 64);
    if (max_sk < 1) max_sk = 1;
    const int k_tiles_h = K >> 6;

    if (M <= 1 || (M <= 4 && N > 512)) {
        int n_ctas = (N + 31) / 32;
        int sk = split_k;
        if (sk <= 0) {
            if (n_ctas <= 16) {
                sk = (224 + n_ctas - 1) / n_ctas;
                if (sk > 24) sk = 24;
            } else if (K >= 16384) {
                sk = 16;
            } else if (n_ctas <= 32) {
                sk = 8;
            } else if (n_ctas <= 128) {
                sk = (M >= 4 && K >= 8192) ? 8 : 6;
            } else {
                sk = (M >= 4 && K <= 6656) ? 4 : 6;
            }
            int max_ws_sk = (M > 0) ? (64 / M) : 1;
            if (max_ws_sk < 1) max_ws_sk = 1;
            if (sk > max_ws_sk) sk = max_ws_sk;
        }
        if (sk > max_sk) sk = max_sk;
        const int kt_per_split_h = (ACT_MODE == 1)
            ? ((((k_tiles_h >> 1) + sk - 1) / sk) << 1)
            : ((k_tiles_h + sk - 1) / sk);
        sk = (k_tiles_h + kt_per_split_h - 1) / kt_per_split_h;
        dim3 grid(n_ctas, sk);
        dim3 block(64);
        if (M <= 1) {
            s4x_v1p1_decode_gemv_kernel<K_C, F_BITS, N_BINS, 1, ACT_MODE, false><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, d_ws, M, N, K, kt_per_split_h);
        } else {
            s4x_v1p1_decode_gemv_kernel<K_C, F_BITS, N_BINS, 4, ACT_MODE, false><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, d_ws, M, N, K, kt_per_split_h);
        }
        if (want_rht_out) {
            int total_blocks = M * (N >> 7);
            s4x_v1p1_decode_reduce_bf16_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
                d_ws, d_sign_v128, d_bias, d_Y_bf16, M, N, sk);
        } else {
            int quads = (M * N) >> 2;
            s4x_v1p1_decode_reduce_bf16_kernel<<<(quads + 255) / 256, 256, 0, stream>>>(
                d_ws, nullptr, d_bias, d_Y_bf16, M, N, sk);
        }
        return cudaGetLastError();
    } else {
        int n_ctas = (N + 63) / 64;
        int m_ctas = (M + 15) / 16;
        int base_ctas = n_ctas * m_ctas;
        int sk = split_k;
        if (sk <= 0) {
            if (base_ctas <= 16) {
                sk = (112 + base_ctas - 1) / base_ctas;
                if (sk > 16) sk = 16;
            } else if (K >= 16384) {
                sk = 8;
            } else if (base_ctas <= 168) {
                sk = (K >= 6144 && M <= 8) ? 6 : 4;
            } else {
                sk = (K >= 4096) ? 4 : 2;
            }
            if (sk < 1) sk = 1;
            int max_ws_sk = 64 / M;
            if (max_ws_sk < 1) max_ws_sk = 1;
            if (sk > max_ws_sk) sk = max_ws_sk;
        }
        if (sk > max_sk) sk = max_sk;
        const int kt_per_split_h = (ACT_MODE == 1)
            ? ((((k_tiles_h >> 1) + sk - 1) / sk) << 1)
            : ((k_tiles_h + sk - 1) / sk);
        sk = (k_tiles_h + kt_per_split_h - 1) / kt_per_split_h;
        dim3 grid(n_ctas, m_ctas, sk);
        dim3 block(128);
        s4x_v1p1_smallm_tc_sm86_kernel<K_C, F_BITS, N_BINS, ACT_MODE, false><<<grid, block, 0, stream>>>(
            d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, nullptr, d_ws, M, N, K, kt_per_split_h);
        if (want_rht_out) {
            int total_blocks = M * (N >> 7);
            s4x_v1p1_decode_reduce_bf16_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
                d_ws, d_sign_v128, d_bias, d_Y_bf16, M, N, sk);
        } else {
            int quads = (M * N) >> 2;
            s4x_v1p1_decode_reduce_bf16_kernel<<<(quads + 255) / 256, 256, 0, stream>>>(
                d_ws, nullptr, d_bias, d_Y_bf16, M, N, sk);
        }
        return cudaGetLastError();
    }
}

extern "C" cudaError_t s4x_v1p1_sm86_gemm_bf16_decode(
    const int8_t *d_A, const float *d_s_act, const uint8_t *d_q_data,
    const float *d_s_row_eff, const s4x_v1p1_sm86_tables_t *tbls,
    const int8_t *d_sign_v128, const half *d_bias, void *d_Y_bf16,
    int M, int N, int K, s4x_v1p1_rate_t rate, s4x_v1p1_act_mode_t act_mode,
    int split_k, float *d_workspace_f32, cudaStream_t stream
) {
    __nv_bfloat16 *y_bf16 = reinterpret_cast<__nv_bfloat16 *>(d_Y_bf16);
    if (act_mode == S4X_V1P1_ACT_TOK) {
        switch (rate) {
            case S4X_V1P1_RATE_2P5: return dispatch_v1p1_bf16_decode_impl<2, 2,  256, 0>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v128, d_bias, y_bf16, d_workspace_f32, M, N, K, split_k, stream);
            case S4X_V1P1_RATE_3P0: return dispatch_v1p1_bf16_decode_impl<4, 2,  256, 0>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v128, d_bias, y_bf16, d_workspace_f32, M, N, K, split_k, stream);
            case S4X_V1P1_RATE_3P5: return dispatch_v1p1_bf16_decode_impl<2, 3,  256, 0>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v128, d_bias, y_bf16, d_workspace_f32, M, N, K, split_k, stream);
            case S4X_V1P1_RATE_4P0: return dispatch_v1p1_bf16_decode_impl<4, 3, 1024, 0>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v128, d_bias, y_bf16, d_workspace_f32, M, N, K, split_k, stream);
            default: return cudaErrorInvalidValue;
        }
    } else if (act_mode == S4X_V1P1_ACT_B128) {
        switch (rate) {
            case S4X_V1P1_RATE_2P5: return dispatch_v1p1_bf16_decode_impl<2, 2,  256, 1>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v128, d_bias, y_bf16, d_workspace_f32, M, N, K, split_k, stream);
            case S4X_V1P1_RATE_3P0: return dispatch_v1p1_bf16_decode_impl<4, 2,  256, 1>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v128, d_bias, y_bf16, d_workspace_f32, M, N, K, split_k, stream);
            case S4X_V1P1_RATE_3P5: return dispatch_v1p1_bf16_decode_impl<2, 3,  256, 1>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v128, d_bias, y_bf16, d_workspace_f32, M, N, K, split_k, stream);
            case S4X_V1P1_RATE_4P0: return dispatch_v1p1_bf16_decode_impl<4, 3, 1024, 1>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v128, d_bias, y_bf16, d_workspace_f32, M, N, K, split_k, stream);
            default: return cudaErrorInvalidValue;
        }
    }
    return cudaErrorInvalidValue;
}
