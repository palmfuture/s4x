/*
 * S4X-RPQ v1.1 High-Performance Inference GEMM/GEMV Kernels for AMD RDNA 4 (gfx1200 / RX 9060 XT)
 * Normative v1.1 Specification:
 *   - V = 4, L = 14, H1 (1-mul SHA-256 sqrt-prime hash)
 *   - n_bins = 256  (256 B LDS exact s8)   for 2.5 / 3.0 / 3.5 bpw
 *   - n_bins = 1024 (1,024 B LDS exact s8) for 4.0 bpw
 *   - Zero SFU ops, 0 B scratch spill, <= 64 KiB LDS per workgroup
 *   - Mode 1 (Decode M=1..8): Lock-Free Split-K Lean LDS + coalesced uint4 strip load + v_dot4_i32_iu8 (sudot4)
 *   - Modes 2..6 (Prefill M=16..4096): Double-Buffered Zero-Bank-Conflict LDS + Register-Prefetched A +
 *     Native RDNA 4 Wave32 WMMA INT8 (16x16x16 iu8, swapped B*A for 128-bit coalesced N-contiguous stores) +
 *     2-Wave/Strip Cooperative Decode + Fused In-Epilogue RHT-128 Unrotation
 */

#include "s4x_gemm_v1p1_gfx1200.h"
#include "s4x_ref_decoder_v1p1.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <stdlib.h>

static constexpr uint32_t C0 = 0x6A09E667u;
static constexpr uint32_t C2 = 0x3C6EF373u;
static constexpr uint32_t C3 = 0xA54FF53Bu;

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

// ============================================================================
// 1. RDNA 4 (gfx1200) Wave32 ISA Primitives
// ============================================================================

__device__ __forceinline__ uint32_t funnelshift_r(uint32_t lo, uint32_t hi, uint32_t shift) {
    return __builtin_amdgcn_alignbit(hi, lo, shift & 31u);
}

__device__ __forceinline__ uint32_t bfe_u32(uint32_t x, uint32_t pos, uint32_t len) {
    return __builtin_amdgcn_ubfe(x, pos, len);
}

__device__ __forceinline__ uint32_t pack_s8x4(uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    uint32_t p01 = __builtin_amdgcn_perm(r1, r0, 0x00000400u);
    uint32_t p23 = __builtin_amdgcn_perm(r3, r2, 0x00000400u);
    return __builtin_amdgcn_perm(p23, p01, 0x05040100u);
}

__device__ __forceinline__ int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, acc, false);
}

__device__ __forceinline__ v8i wmma_i32_16x16x16_s8(v2i a, v2i b, v8i c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

__device__ __forceinline__ uint4 swizzle_u4_for_row(uint4 v, int r) {
    if (r & 8) {
        return make_uint4(v.z, v.w, v.x, v.y);
    }
    return v;
}

// ============================================================================
// 2. In-Register Wave32 FWHT-128 Helper (Zero SFU)
// ============================================================================

__device__ __forceinline__ void warp_fwht128_inreg(float &v0, float &v1, float &v2, float &v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float o0 = __shfl_xor(v0, off, 32);
        float o1 = __shfl_xor(v1, off, 32);
        float o2 = __shfl_xor(v2, off, 32);
        float o3 = __shfl_xor(v3, off, 32);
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
        float o0 = __shfl_xor(v0, off, 32);
        float o1 = __shfl_xor(v1, off, 32);
        bool hi = (lane & off) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    constexpr float INV_SQRT64 = 0.125f;
    v0 *= INV_SQRT64;
    v1 *= INV_SQRT64;
}

// ============================================================================
// 3. S4X-RPQ v1.1 Decoder Primitives (Lean LDS + Coalesced F_BITS==3)
// ============================================================================

template <int F_BITS, int N_BINS>
__device__ __forceinline__ uint32_t decode_step_lds(
    uint32_t state,
    uint32_t salt,
    uint32_t f_bits_val,
    const int8_t *__restrict__ s_tbl
) {
    uint32_t h = ((state & 0x3FFFu) ^ salt) * C0;
    h ^= h >> 16;

    uint32_t b0, b1, b2, b3;
    if constexpr (N_BINS == 256 && F_BITS == 2) {
        b0 = ((f_bits_val << 6) & 0xC0u) | bfe_u32(h,  4, 6);
        b1 = ((f_bits_val << 4) & 0xC0u) | bfe_u32(h, 10, 6);
        b2 = ((f_bits_val << 2) & 0xC0u) | bfe_u32(h, 20, 6);
        b3 = (f_bits_val        & 0xC0u) | (h >> 26);
    } else if constexpr (N_BINS == 256 && F_BITS == 3) {
        b0 = ((f_bits_val << 5) & 0xE0u) | bfe_u32(h,  6, 5);
        b1 = ((f_bits_val << 2) & 0xE0u) | bfe_u32(h, 11, 5);
        b2 = ((f_bits_val >> 1) & 0xE0u) | bfe_u32(h, 22, 5);
        b3 = ((f_bits_val >> 4) & 0xE0u) | (h >> 27);
    } else {
        b0 = ((f_bits_val << 7) & 0x380u) | bfe_u32(h,  4, 7);
        b1 = ((f_bits_val << 4) & 0x380u) | bfe_u32(h, 11, 7);
        b2 = ((f_bits_val << 1) & 0x380u) | bfe_u32(h, 18, 7);
        b3 = ((f_bits_val >> 2) & 0x380u) | (h >> 25);
    }
    uint32_t r0 = (uint8_t)s_tbl[b0];
    uint32_t r1 = (uint8_t)s_tbl[b1];
    uint32_t r2 = (uint8_t)s_tbl[b2];
    uint32_t r3 = (uint8_t)s_tbl[b3];
    return pack_s8x4(r0, r1, r2, r3);
}

// 1-Wave-Per-Strip Decode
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
        r.t_cur = reinterpret_cast<const uint32_t *>(sp)[lane];
    } else {
        r.t_cur = reinterpret_cast<const uint32_t *>(sp)[lane >> 1];
    }
    if constexpr (F_BITS == 2) {
        uint2 fv = reinterpret_cast<const uint2 *>(sp + T_BYTES)[lane];
        r.f0 = fv.x; r.f1 = fv.y; r.f2 = 0u;
    } else {
        const uint32_t *fbase = reinterpret_cast<const uint32_t *>(sp + T_BYTES);
        r.f0 = fbase[lane];
        r.f1 = fbase[32 + lane];
        r.f2 = fbase[64 + lane];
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
        uint32_t a0 = __shfl(raw.f0, s0, 32);
        uint32_t a1 = __shfl(raw.f1, s0, 32);
        uint32_t a2 = __shfl(raw.f2, s0, 32);
        f0 = (lane < 11) ? a0 : ((lane < 22) ? a1 : a2);

        uint32_t b0 = __shfl(raw.f0, s1, 32);
        uint32_t b1 = __shfl(raw.f1, s1, 32);
        uint32_t b2 = __shfl(raw.f2, s1, 32);
        f1 = (lane < 11) ? b0 : ((lane < 21) ? b1 : b2);

        uint32_t c0 = __shfl(raw.f0, s2, 32);
        uint32_t c1 = __shfl(raw.f1, s2, 32);
        uint32_t c2 = __shfl(raw.f2, s2, 32);
        f2 = (lane < 10) ? c0 : ((lane < 21) ? c1 : c2);
    }

    uint32_t t_prv;
    uint32_t win28 = 0u;
    if constexpr (K_C == 4) {
        t_prv = __shfl(raw.t_cur, (lane - 1) & 31, 32);
    } else {
        t_prv = __shfl(raw.t_cur, (lane - 2) & 31, 32);
        win28 = (lane & 1) ? (raw.t_cur >> 4) : funnelshift_r(t_prv, raw.t_cur, 20);
    }

    const uint32_t salt_base = step_base * C3;

    auto get_state = [&](int g) -> uint32_t {
        if constexpr (K_C == 4) {
            return (g < 3) ? funnelshift_r(t_prv, raw.t_cur, 22 + g * 4) : (raw.t_cur >> (g * 4 - 10));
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
                case 2: return funnelshift_r(f0, f1, 24);
                case 3: return f1 >> 4;
                case 4: return f1 >> 16;
                case 5: return funnelshift_r(f1, f2, 28);
                case 6: return f2 >> 8;
                default: return f2 >> 20;
            }
        }
    };

    auto dec_g = [&](int g) -> uint32_t {
        uint32_t salt = C2 ^ (salt_base + (uint32_t)g * C3);
        return decode_step_lds<F_BITS, N_BINS>(get_state(g), salt, get_f(g), s_tbl);
    };

    w_lo.x = dec_g(0); w_lo.y = dec_g(1); w_lo.z = dec_g(2); w_lo.w = dec_g(3);
    w_hi.x = dec_g(4); w_hi.y = dec_g(5); w_hi.z = dec_g(6); w_hi.w = dec_g(7);
}

// 2-Wave-Per-Strip Cooperative Decode (4 steps = 16 weights = 1 uint4 per lane)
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
        r.t_cur = tp[tw];
        r.t_prv = ((lane & 1) == 0) ? tp[(tw - 1) & 31] : 0u;
    } else {
        int tw = half_strip * 8 + (lane >> 2);
        r.t_cur = tp[tw];
        r.t_prv = ((lane & 3) < 2) ? tp[(tw - 1) & 15] : 0u;
    }
    if constexpr (F_BITS == 2) {
        r.f0 = reinterpret_cast<const uint32_t *>(sp + T_BYTES)[half_strip * 32 + lane];
        r.f1 = 0u;
    } else {
        const uint32_t *fbase = reinterpret_cast<const uint32_t *>(sp + T_BYTES) + half_strip * 48;
        r.f0 = fbase[lane];
        r.f1 = (lane < 16) ? fbase[32 + lane] : 0u;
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
        uint32_t p0_a = __shfl(raw.f0, s0, 32);
        uint32_t p0_b = __shfl(raw.f1, s0, 32);
        uint32_t wp0 = (p < 32) ? p0_a : p0_b;
        uint32_t p1_a = __shfl(raw.f0, s1, 32);
        uint32_t p1_b = __shfl(raw.f1, s1, 32);
        uint32_t wp1 = (p + 1 < 32) ? p1_a : p1_b;
        f0 = (lane & 1) ? funnelshift_r(wp0, wp1, 16) : wp0;
        f1 = (lane & 1) ? (wp1 >> 16) : wp1;
    }

    uint32_t win20 = 0u;
    if constexpr (K_C == 2) {
        int sub = lane & 3;
        if (sub == 0) win20 = funnelshift_r(raw.t_prv, raw.t_cur, 20);
        else if (sub == 1) win20 = funnelshift_r(raw.t_prv, raw.t_cur, 28);
        else if (sub == 2) win20 = raw.t_cur >> 4;
        else win20 = raw.t_cur >> 12;
    }

    const uint32_t salt_base = step_base * C3;

    auto get_state = [&](int g) -> uint32_t {
        if constexpr (K_C == 4) {
            if ((lane & 1) == 0) {
                return (g < 3) ? funnelshift_r(raw.t_prv, raw.t_cur, 22 + g * 4) : (raw.t_cur >> 2);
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
            if (g == 2) return funnelshift_r(f0, f1, 24);
            return f1 >> 4;
        }
    };

    auto dec_g = [&](int g) -> uint32_t {
        uint32_t salt = C2 ^ (salt_base + (uint32_t)g * C3);
        return decode_step_lds<F_BITS, N_BINS>(get_state(g), salt, get_f(g), s_tbl);
    };

    uint4 w;
    w.x = dec_g(0); w.y = dec_g(1); w.z = dec_g(2); w.w = dec_g(3);
    return w;
}

// ============================================================================
// 4. Mode 1: Lock-Free Split-K Lean LDS Decode GEMV (M=1..8, WARPS=2, sudot4)
//    - 256 B LDS (2.5/3.0/3.5 bpw) / 1,024 B LDS (4.0 bpw) — ZERO L1 thrashing!
//    - Coalesced uint4 whole-strip load into LDS staging for F_BITS == 3 (0-bank-conflict)
//    - Fused RHT-128 Unrotation inside deterministic Split-K reduction epilogue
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
    __shared__ alignas(16) uint32_t s_strip[(F_BITS == 3) ? WARPS : 1][(F_BITS == 3) ? STRIP_U32 : 1];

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
    int kt_per_split;
    if constexpr (ACT_MODE == 1 && !OUT_S32) {
        kt_per_split = (((k_tiles >> 1) + split_k - 1) / split_k) << 1;
    } else {
        kt_per_split = (k_tiles + split_k - 1) / split_k;
    }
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

    for (int kt = kt0; kt < kt1; ++kt) {
        const uint8_t *sp = strip_row_base + (size_t)kt * (size_t)STRIP_BYTES;
        uint32_t t_cur, f0, f1, f2 = 0u;
        if constexpr (F_BITS == 2) {
            if constexpr (K_C == 4) {
                t_cur = reinterpret_cast<const uint32_t *>(sp)[lane];
            } else {
                t_cur = reinterpret_cast<const uint32_t *>(sp)[lane >> 1];
            }
            uint2 fv = reinterpret_cast<const uint2 *>(sp + T_BYTES)[lane];
            f0 = fv.x; f1 = fv.y;
        } else {
            const uint4 *sp4 = reinterpret_cast<const uint4 *>(sp);
            if (lane < STRIP_U4) {
                reinterpret_cast<uint4 *>(s_strip[warp])[lane] = sp4[lane];
            }
            __builtin_amdgcn_wave_barrier();
            const uint32_t *sb = s_strip[warp];
            t_cur = (K_C == 4) ? sb[lane] : sb[lane >> 1];
            const uint32_t *fb = sb + (T_BYTES / 4);
            f0 = fb[lane * 3 + 0];
            f1 = fb[lane * 3 + 1];
            f2 = fb[lane * 3 + 2];
            __builtin_amdgcn_wave_barrier();
        }

        uint32_t t_prv, win28 = 0u;
        if constexpr (K_C == 4) {
            t_prv = __shfl(t_cur, (lane - 1) & 31, 32);
        } else {
            t_prv = __shfl(t_cur, (lane - 2) & 31, 32);
            win28 = (lane & 1) ? (t_cur >> 4) : funnelshift_r(t_prv, t_cur, 20);
        }

        auto dec_g = [&](int g) -> uint32_t {
            uint32_t st;
            if constexpr (K_C == 4) {
                st = (g < 3) ? funnelshift_r(t_prv, t_cur, 22 + g * 4) : (t_cur >> (g * 4 - 10));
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
                    case 2: fv = funnelshift_r(f0, f1, 24); break;
                    case 3: fv = f1 >> 4; break;
                    case 4: fv = f1 >> 16; break;
                    case 5: fv = funnelshift_r(f1, f2, 28); break;
                    case 6: fv = f2 >> 8; break;
                    default: fv = f2 >> 20; break;
                }
            }
            uint32_t salt = C2 ^ (salt_base + (uint32_t)g * C3);
            return decode_step_lds<F_BITS, N_BINS>(st, salt, fv, s_tbl);
        };

        uint4 w_lo, w_hi;
        w_lo.x = dec_g(0); w_lo.y = dec_g(1); w_lo.z = dec_g(2); w_lo.w = dec_g(3);
        w_hi.x = dec_g(4); w_hi.y = dec_g(5); w_hi.z = dec_g(6); w_hi.w = dec_g(7);

        const int k_base = kt * 64 + half_k * 32;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_dyn) {
                const uint4 *ap = reinterpret_cast<const uint4 *>(A + (size_t)m * K + k_base);
                uint4 a0 = ap[0];
                uint4 a1 = ap[1];
                i_acc[m] = dp4a_s8(a0.x, w_lo.x, i_acc[m]);
                i_acc[m] = dp4a_s8(a0.y, w_lo.y, i_acc[m]);
                i_acc[m] = dp4a_s8(a0.z, w_lo.z, i_acc[m]);
                i_acc[m] = dp4a_s8(a0.w, w_lo.w, i_acc[m]);
                i_acc[m] = dp4a_s8(a1.x, w_hi.x, i_acc[m]);
                i_acc[m] = dp4a_s8(a1.y, w_hi.y, i_acc[m]);
                i_acc[m] = dp4a_s8(a1.z, w_hi.z, i_acc[m]);
                i_acc[m] = dp4a_s8(a1.w, w_hi.w, i_acc[m]);
            }
        }

        if constexpr (!OUT_S32 && ACT_MODE == 1) {
            if ((kt & 1) == 1) {
                int kb = kt >> 1;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M_dyn) {
                        float sa = s_act[(size_t)m * k_b128_stride + kb];
                        f_acc[m] += (float)i_acc[m] * sa;
                        i_acc[m] = 0;
                    }
                }
            }
        } else if constexpr (!OUT_S32 && ACT_MODE == 2) {
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M_dyn) {
                    float sa = s_act[(size_t)m * k_tiles + kt];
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
                int32_t s = i_acc[m] + __shfl_xor(i_acc[m], 1, 32);
                if (half_k == 0) {
                    if (split_k == 1) C_s32[(size_t)m * N + out_n] = s;
                    else atomicAdd(&C_s32[(size_t)m * N + out_n], s);
                }
            }
        }
    } else {
        float sr = (half_k == 0) ? s_row_eff[out_n] : 0.0f;
        __half *Y_f16 = reinterpret_cast<__half *>(out_ptr);
        const size_t sk_stride = (size_t)M_dyn * (size_t)N;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M_dyn) {
                float val;
                if constexpr (ACT_MODE == 0) {
                    int32_t s = i_acc[m] + __shfl_xor(i_acc[m], 1, 32);
                    val = (float)s * s_act[m] * sr;
                } else {
                    float s = f_acc[m] + __shfl_xor(f_acc[m], 1, 32);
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

__global__ void __launch_bounds__(256)
s4x_v1p1_decode_reduce_f16_kernel(
    const float *__restrict__ ws_f32,
    const int8_t *__restrict__ sign_v128,
    const __half *__restrict__ bias,
    __half *__restrict__ Y_out,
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
                const __half2 *bh = reinterpret_cast<const __half2 *>(bias + n0);
                __half2 b0 = bh[0], b1 = bh[1];
                s.x += __half2float(__low2half(b0)); s.y += __half2float(__high2half(b0));
                s.z += __half2float(__low2half(b1)); s.w += __half2float(__high2half(b1));
            }
            __half2 *o = reinterpret_cast<__half2 *>(Y_out + idx);
            o[0] = __floats2half2_rn(s.x, s.y);
            o[1] = __floats2half2_rn(s.z, s.w);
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
        const __half2 *bh2 = reinterpret_cast<const __half2 *>(bias + n_base);
        __half2 b01 = bh2[0], b23 = bh2[1];
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
        v2 += __half2float(__low2half(b23));
        v3 += __half2float(__high2half(b23));
    }
    __half2 *out2 = reinterpret_cast<__half2 *>(Y_out + base);
    out2[0] = __floats2half2_rn(v0, v1);
    out2[1] = __floats2half2_rn(v2, v3);
}

__global__ void __launch_bounds__(256)
s4x_v1p1_decode_reduce_rht64_f16_kernel(
    const float *__restrict__ ws_f32,
    const int8_t *__restrict__ sign_v64,
    const __half *__restrict__ bias,
    __half *__restrict__ Y_out,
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
        __half2 b01 = *reinterpret_cast<const __half2 *>(bias + n_base);
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
    }
    *reinterpret_cast<__half2 *>(Y_out + base) = __floats2half2_rn(v0, v1);
}

// ============================================================================
// 5. Modes 2..6: RDNA 4 Native Wave32 WMMA INT8 (16x16x16 iu8) Pipelined Prefill
//    - Swapped wmma(B, A): lane & 15 = m, lane >> 4 = n_half, vc[0..7] = C[m, n_half*8 + 0..7]
//      -> 128-bit N-contiguous FP16 stores directly from registers!
//    - Zero-bank-conflict 2-level swizzle in sA[2] & sW[2] for both uint4 stores & uint2 WMMA loads
//    - Register-prefetched A overlapping ks=0..3 WMMA + in-flight strip decode
//    - Fused In-Epilogue RHT-128 Unrotation reusing mainloop LDS (0 B extra LDS!)
// ============================================================================

template <
    int K_C, int F_BITS, int N_BINS,
    int BM, int BN, int WM, int WN, int NWARPS,
    bool COOP_2W, int ACT_MODE, bool OUT_S32, int FUSE_RHT_OUT
>
__global__ void __launch_bounds__(NWARPS * 32)
s4x_v1p1_prefill_wmma_kernel(
    const int8_t *__restrict__ A,
    const float *__restrict__ s_act,
    const uint8_t *__restrict__ q_data,
    const float *__restrict__ s_row_eff,
    const int8_t *__restrict__ g_tbl,
    const int8_t *__restrict__ sign_v128,
    const __half *__restrict__ bias,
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
    constexpr int N_TILES = WN / 16;
    constexpr int TOTAL_A_CHUNKS = (BM * BK) / 16;
    constexpr int A_ITERS = TOTAL_A_CHUNKS / NTHREADS;
    static_assert(TOTAL_A_CHUNKS % NTHREADS == 0, "A_CHUNKS must divide NTHREADS");

    // Dynamic LDS: sA[2][BM][64] + sW[2][BN][64] + s_tbl[N_BINS] (<= 49.0 KiB << 64 KiB)
    // Reused in Fused RHT-128 Epilogue as float s_epi[WARPS_M][16][132] (<= 33,792 B)
    extern __shared__ int8_t smem_raw[];
    int8_t (*sA)[BM][BK] = reinterpret_cast<int8_t (*)[BM][BK]>(smem_raw);
    int8_t (*sW)[BN][BK] = reinterpret_cast<int8_t (*)[BN][BK]>(smem_raw + 2 * BM * BK);
    int8_t *s_tbl        = smem_raw + 2 * BM * BK + 2 * BN * BK;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    for (int j = tid; j < N_BINS / 4; j += NTHREADS) {
        reinterpret_cast<uint32_t *>(s_tbl)[j] = reinterpret_cast<const uint32_t *>(g_tbl)[j];
    }

    const int cta_n = blockIdx.x * BN;
    const int cta_m = blockIdx.y * BM;
    const int k_tiles = K >> 6;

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

    auto load_A_regs = [&](int kt, uint4 a_reg[A_ITERS]) {
        if (full_m) {
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int idx = it * NTHREADS + tid;
                int r = idx >> 2;
                int c = idx & 3;
                a_reg[it] = *reinterpret_cast<const uint4 *>(A + (size_t)(cta_m + r) * K + kt * 64 + c * 16);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int idx = it * NTHREADS + tid;
                int r = idx >> 2;
                int c = idx & 3;
                int gm = cta_m + r;
                if (gm < M) a_reg[it] = *reinterpret_cast<const uint4 *>(A + (size_t)gm * K + kt * 64 + c * 16);
                else a_reg[it] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto store_A_lds = [&](int stage, const uint4 a_reg[A_ITERS]) {
        #pragma unroll
        for (int it = 0; it < A_ITERS; ++it) {
            int idx = it * NTHREADS + tid;
            int r = idx >> 2;
            int c = idx & 3;
            int c_phys = c ^ ((r >> 1) & 3);
            *reinterpret_cast<uint4 *>(&sA[stage][r][c_phys * 16]) = swizzle_u4_for_row(a_reg[it], r);
        }
    };

    // Prologue: load kt=0 A into sA[0] and decode kt=0 strip into sW[0]
    uint4 a_pref[A_ITERS];
    if (k_tiles > 0) load_A_regs(0, a_pref);
    __syncthreads(); // ensures s_tbl is ready

    if (k_tiles > 0) {
        store_A_lds(0, a_pref);
        if (active_dec && dec_nt < (N >> 4)) {
            if constexpr (COOP_2W) {
                StripLaneRaw2W<K_C, F_BITS> r0 = load_strip_2w<K_C, F_BITS>(dec_strip_base, dec_half_strip, lane);
                uint4 w0 = decode_strip_2w<K_C, F_BITS, N_BINS>(r0, lane, sb, s_tbl);
                *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c0_phys * 16]) = swizzle_u4_for_row(w0, dec_r_sw);
            } else {
                StripLaneRaw1W<K_C, F_BITS> r0 = load_strip_1w<K_C, F_BITS>(dec_strip_base, lane);
                uint4 wl, wh;
                decode_strip_1w<K_C, F_BITS, N_BINS>(r0, lane, sb, s_tbl, wl, wh);
                *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c0_phys * 16]) = swizzle_u4_for_row(wl, dec_r_sw);
                *reinterpret_cast<uint4 *>(&sW[0][dec_r_sw][dec_c1_phys * 16]) = swizzle_u4_for_row(wh, dec_r_sw);
            }
        }
    }
    __syncthreads();

    v8i acc[M_TILES][N_TILES];
    float facc[(ACT_MODE >= 1 && !OUT_S32) ? M_TILES : 1][(ACT_MODE >= 1 && !OUT_S32) ? N_TILES : 1][8];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            acc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (ACT_MODE >= 1 && !OUT_S32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
            }
        }
    }

    const int lane16 = lane & 15;
    const int kh = lane >> 4;
    const int kh_phys = kh ^ ((lane16 >> 3) & 1);
    const int sw_row_xor = (lane16 >> 1) & 3;
    const int k_b128_stride = K >> 7;

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        int nxt = cur ^ 1;
        int nxt_kt = kt + 1;

        // Issue global loads for kt+1 BEFORE WMMA (overlap memory latency with WMMA!)
        const bool has_nxt = (nxt_kt < k_tiles);
        const bool do_dec = active_dec && has_nxt && (dec_nt < (N >> 4));
        StripLaneRaw2W<K_C, F_BITS> r2_nxt;
        StripLaneRaw1W<K_C, F_BITS> r1_nxt;
        if (has_nxt) {
            load_A_regs(nxt_kt, a_pref);
            if (do_dec) {
                const uint8_t *sp = dec_strip_base + (size_t)nxt_kt * (size_t)STRIP_BYTES;
                if constexpr (COOP_2W) r2_nxt = load_strip_2w<K_C, F_BITS>(sp, dec_half_strip, lane);
                else r1_nxt = load_strip_1w<K_C, F_BITS>(sp, lane);
            }
        }

        // ks = 0, 1: WMMA on sA[cur] and sW[cur]
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int c_p = ks ^ sw_row_xor;
            int col_off = c_p * 16 + kh_phys * 8;
            v2i af[M_TILES];
            v2i bf[N_TILES];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int r_a = warp_m * WM + mi * 16 + lane16;
                uint2 u = *reinterpret_cast<const uint2 *>(&sA[cur][r_a][col_off]);
                af[mi] = {(int)u.x, (int)u.y};
            }
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int r_b = warp_n * WN + ni * 16 + lane16;
                uint2 u = *reinterpret_cast<const uint2 *>(&sW[cur][r_b][col_off]);
                bf[ni] = {(int)u.x, (int)u.y};
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    acc[mi][ni] = wmma_i32_16x16x16_s8(bf[ni], af[mi], acc[mi][ni]);
                }
            }
        }

        // Decode kt+1 strip in registers between ks=1 and ks=2
        uint4 w_lo_n, w_hi_n;
        if (do_dec) {
            if constexpr (COOP_2W) {
                w_lo_n = decode_strip_2w<K_C, F_BITS, N_BINS>(r2_nxt, lane, sb, s_tbl);
            } else {
                decode_strip_1w<K_C, F_BITS, N_BINS>(r1_nxt, lane, sb, s_tbl, w_lo_n, w_hi_n);
            }
        }

        // ks = 2, 3: WMMA on sA[cur] and sW[cur]
        #pragma unroll
        for (int ks = 2; ks < 4; ++ks) {
            int c_p = ks ^ sw_row_xor;
            int col_off = c_p * 16 + kh_phys * 8;
            v2i af[M_TILES];
            v2i bf[N_TILES];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int r_a = warp_m * WM + mi * 16 + lane16;
                uint2 u = *reinterpret_cast<const uint2 *>(&sA[cur][r_a][col_off]);
                af[mi] = {(int)u.x, (int)u.y};
            }
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int r_b = warp_n * WN + ni * 16 + lane16;
                uint2 u = *reinterpret_cast<const uint2 *>(&sW[cur][r_b][col_off]);
                bf[ni] = {(int)u.x, (int)u.y};
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    acc[mi][ni] = wmma_i32_16x16x16_s8(bf[ni], af[mi], acc[mi][ni]);
                }
            }
        }

        // Store kt+1 A and decoded weights into sA[nxt] and sW[nxt]
        if (has_nxt) {
            store_A_lds(nxt, a_pref);
            if (do_dec) {
                *reinterpret_cast<uint4 *>(&sW[nxt][dec_r_sw][dec_c0_phys * 16]) = swizzle_u4_for_row(w_lo_n, dec_r_sw);
                if constexpr (!COOP_2W) {
                    *reinterpret_cast<uint4 *>(&sW[nxt][dec_r_sw][dec_c1_phys * 16]) = swizzle_u4_for_row(w_hi_n, dec_r_sw);
                }
            }
        }

        if constexpr (ACT_MODE == 1 && !OUT_S32) {
            if ((kt & 1) == 1) {
                int kb = kt >> 1;
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    int m_row = cta_m + warp_m * WM + mi * 16 + lane16;
                    float sa = (m_row < M) ? s_act[(size_t)m_row * k_b128_stride + kb] : 0.0f;
                    #pragma unroll
                    for (int ni = 0; ni < N_TILES; ++ni) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            facc[mi][ni][i] += (float)acc[mi][ni][i] * sa;
                        }
                        acc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
                    }
                }
            }
        } else if constexpr (ACT_MODE == 2 && !OUT_S32) {
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int m_row = cta_m + warp_m * WM + mi * 16 + lane16;
                float sa = (m_row < M) ? s_act[(size_t)m_row * k_tiles + kt] : 0.0f;
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        facc[mi][ni][i] += (float)acc[mi][ni][i] * sa;
                    }
                    acc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }

        __syncthreads();
    }

    // Epilogue (swapped B*A: lane16 = m_in_tile, kh = n_half, acc[i] = C[m, n_half*8 + i])
    if constexpr (OUT_S32) {
        int32_t *C_s32 = reinterpret_cast<int32_t *>(out_ptr);
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int gm = cta_m + warp_m * WM + mi * 16 + lane16;
            if (gm < M) {
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    int gn = cta_n + warp_n * WN + ni * 16 + kh * 8;
                    if (gn + 7 < N) {
                        int32_t *dst = C_s32 + (size_t)gm * N + gn;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dst[i] = acc[mi][ni][i];
                    }
                }
            }
        }
    } else if constexpr (FUSE_RHT_OUT == 1) {
        // Fused In-Epilogue RHT-128 Unrotation (BN == 128): reuses smem_raw (0 B extra LDS!)
        // s_epi[WARPS_M][16][132] = WARPS_M * 16 * 132 * 4 B (max 33,792 B for WARPS_M=4 <= 49 KiB!)
        float (*s_epi)[16][132] = reinterpret_cast<float (*)[16][132]>(smem_raw);
        __half *Y_out = reinterpret_cast<__half *>(out_ptr);

        const int8_t *sv = sign_v128 + lane * 4;
        float sv0 = (float)sv[0], sv1 = (float)sv[1], sv2 = (float)sv[2], sv3 = (float)sv[3];
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (bias != nullptr && cta_n + lane * 4 + 3 < N) {
            const __half2 *bh2 = reinterpret_cast<const __half2 *>(bias + cta_n + lane * 4);
            __half2 bh01 = bh2[0], bh23 = bh2[1];
            b0 = __half2float(__low2half(bh01)); b1 = __half2float(__high2half(bh01));
            b2 = __half2float(__low2half(bh23)); b3 = __half2float(__high2half(bh23));
        }

        float sr_arr[N_TILES][8];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int gn = cta_n + warp_n * WN + ni * 16 + kh * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr_arr[ni][i] = (gn + i < N) ? s_row_eff[gn + i] : 0.0f;
            }
        }

        constexpr int ROWS_PER_WN = 16 / WARPS_N;
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int m_row = cta_m + warp_m * WM + mi * 16 + lane16;
            float sa = 1.0f;
            if constexpr (ACT_MODE == 0) {
                sa = (m_row < M) ? s_act[m_row] : 0.0f;
            }
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int n_local = warp_n * WN + ni * 16 + kh * 8;
                float vals[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (ACT_MODE == 0) vals[i] = (float)acc[mi][ni][i] * sa * sr_arr[ni][i];
                    else vals[i] = facc[mi][ni][i] * sr_arr[ni][i];
                }
                *reinterpret_cast<float4 *>(&s_epi[warp_m][lane16][n_local + 0]) = make_float4(vals[0], vals[1], vals[2], vals[3]);
                *reinterpret_cast<float4 *>(&s_epi[warp_m][lane16][n_local + 4]) = make_float4(vals[4], vals[5], vals[6], vals[7]);
            }
            __syncthreads();

            #pragma unroll
            for (int r_i = 0; r_i < ROWS_PER_WN; ++r_i) {
                int r_local = warp_n * ROWS_PER_WN + r_i;
                int gm = cta_m + warp_m * WM + mi * 16 + r_local;
                if (gm < M) {
                    float4 fv = *reinterpret_cast<const float4 *>(&s_epi[warp_m][r_local][lane * 4]);
                    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
                    warp_fwht128_inreg(v0, v1, v2, v3);
                    v0 = v0 * sv0 + b0; v1 = v1 * sv1 + b1;
                    v2 = v2 * sv2 + b2; v3 = v3 * sv3 + b3;
                    __half2 *dst = reinterpret_cast<__half2 *>(Y_out + (size_t)gm * N + cta_n + lane * 4);
                    dst[0] = __floats2half2_rn(v0, v1);
                    dst[1] = __floats2half2_rn(v2, v3);
                }
            }
            __syncthreads();
        }
    } else if constexpr (FUSE_RHT_OUT == 2) {
        // Fused In-Epilogue RHT-64 Unrotation (BN == 64 or 128): reuses smem_raw (0 B extra LDS!)
        float (*s_epi)[16][BN + 4] = reinterpret_cast<float (*)[16][BN + 4]>(smem_raw);
        __half *Y_out = reinterpret_cast<__half *>(out_ptr);

        const int8_t *sv = sign_v128 + lane * 2;
        float sv0 = (float)sv[0], sv1 = (float)sv[1];

        float sr_arr[N_TILES][8];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int gn = cta_n + warp_n * WN + ni * 16 + kh * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr_arr[ni][i] = (gn + i < N) ? s_row_eff[gn + i] : 0.0f;
            }
        }

        constexpr int ROWS_PER_WN = 16 / WARPS_N;
        constexpr int N_BLKS64 = BN / 64;
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int m_row = cta_m + warp_m * WM + mi * 16 + lane16;
            float sa = 1.0f;
            if constexpr (ACT_MODE == 0) {
                sa = (m_row < M) ? s_act[m_row] : 0.0f;
            }
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int n_local = warp_n * WN + ni * 16 + kh * 8;
                float vals[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (ACT_MODE == 0) vals[i] = (float)acc[mi][ni][i] * sa * sr_arr[ni][i];
                    else vals[i] = facc[mi][ni][i] * sr_arr[ni][i];
                }
                *reinterpret_cast<float4 *>(&s_epi[warp_m][lane16][n_local + 0]) = make_float4(vals[0], vals[1], vals[2], vals[3]);
                *reinterpret_cast<float4 *>(&s_epi[warp_m][lane16][n_local + 4]) = make_float4(vals[4], vals[5], vals[6], vals[7]);
            }
            __syncthreads();

            #pragma unroll
            for (int r_i = 0; r_i < ROWS_PER_WN; ++r_i) {
                int r_local = warp_n * ROWS_PER_WN + r_i;
                int gm = cta_m + warp_m * WM + mi * 16 + r_local;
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
                                __half2 b01 = *reinterpret_cast<const __half2 *>(bias + blk_n + lane * 2);
                                v0 += __half2float(__low2half(b01));
                                v1 += __half2float(__high2half(b01));
                            }
                            *reinterpret_cast<__half2 *>(Y_out + (size_t)gm * N + blk_n + lane * 2) = __floats2half2_rn(v0, v1);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        // Direct 128-bit coalesced FP16 store from registers (ZERO LDS epilogue!)
        __half *Y_f16 = reinterpret_cast<__half *>(out_ptr);
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int gn = cta_n + warp_n * WN + ni * 16 + kh * 8;
            float sr[8];
            float bv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr[i] = (gn + i < N) ? s_row_eff[gn + i] : 0.0f;
                bv[i] = (bias != nullptr && gn + i < N) ? __half2float(bias[gn + i]) : 0.0f;
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int gm = cta_m + warp_m * WM + mi * 16 + lane16;
                if (gm < M && gn + 7 < N) {
                    float vals[8];
                    if constexpr (ACT_MODE == 0) {
                        float sa = s_act[gm];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) vals[i] = (float)acc[mi][ni][i] * sa * sr[i] + bv[i];
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) vals[i] = facc[mi][ni][i] * sr[i] + bv[i];
                    }
                    __half2 h0 = __floats2half2_rn(vals[0], vals[1]);
                    __half2 h1 = __floats2half2_rn(vals[2], vals[3]);
                    __half2 h2 = __floats2half2_rn(vals[4], vals[5]);
                    __half2 h3 = __floats2half2_rn(vals[6], vals[7]);
                    uint4 packed;
                    packed.x = *reinterpret_cast<uint32_t *>(&h0);
                    packed.y = *reinterpret_cast<uint32_t *>(&h1);
                    packed.z = *reinterpret_cast<uint32_t *>(&h2);
                    packed.w = *reinterpret_cast<uint32_t *>(&h3);
                    *reinterpret_cast<uint4 *>(Y_f16 + (size_t)gm * N + gn) = packed;
                }
            }
        }
    }
}

// ============================================================================
// 6. Fast Vectorized Input RHT-128 + Dynamic A8 Quantization (a8_b128 & a8_tok)
//    and Standalone Output RHT-128 Unrotation
// ============================================================================

__global__ void __launch_bounds__(256)
s4x_v1p1_rht128_quant_b128_kernel(
    const __half *__restrict__ X,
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

    uint2 raw = *reinterpret_cast<const uint2 *>(X + base);
    __half2 h01 = *reinterpret_cast<const __half2 *>(&raw.x);
    __half2 h23 = *reinterpret_cast<const __half2 *>(&raw.y);
    const int8_t *su = sign_u128 + lane * 4;
    float v0 = __half2float(__low2half(h01))  * (float)su[0];
    float v1 = __half2float(__high2half(h01)) * (float)su[1];
    float v2 = __half2float(__low2half(h23))  * (float)su[2];
    float v3 = __half2float(__high2half(h23)) * (float)su[3];

    warp_fwht128_inreg(v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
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

__global__ void __launch_bounds__(256)
s4x_v1p1_rht128_quant_tok_kernel(
    const __half *__restrict__ X,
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
        uint2 raw = *reinterpret_cast<const uint2 *>(X + base);
        __half2 h01 = *reinterpret_cast<const __half2 *>(&raw.x);
        __half2 h23 = *reinterpret_cast<const __half2 *>(&raw.y);
        float v0 = __half2float(__low2half(h01))  * s0;
        float v1 = __half2float(__high2half(h01)) * s1;
        float v2 = __half2float(__low2half(h23))  * s2;
        float v3 = __half2float(__high2half(h23)) * s3;
        warp_fwht128_inreg(v0, v1, v2, v3);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor(w, off, 32));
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
        uint2 raw = *reinterpret_cast<const uint2 *>(X + base);
        __half2 h01 = *reinterpret_cast<const __half2 *>(&raw.x);
        __half2 h23 = *reinterpret_cast<const __half2 *>(&raw.y);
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

__global__ void __launch_bounds__(256)
s4x_v1p1_rht128_unrot_f16_kernel(
    const __half *__restrict__ Y_rot,
    const int8_t *__restrict__ sign_v128,
    const __half *__restrict__ bias,
    __half *__restrict__ Y_out,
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

    uint2 raw = *reinterpret_cast<const uint2 *>(Y_rot + base);
    __half2 h01 = *reinterpret_cast<const __half2 *>(&raw.x);
    __half2 h23 = *reinterpret_cast<const __half2 *>(&raw.y);
    float v0 = __half2float(__low2half(h01));
    float v1 = __half2float(__high2half(h01));
    float v2 = __half2float(__low2half(h23));
    float v3 = __half2float(__high2half(h23));

    warp_fwht128_inreg(v0, v1, v2, v3);

    const int8_t *sv = sign_v128 + lane * 4;
    v0 *= (float)sv[0]; v1 *= (float)sv[1];
    v2 *= (float)sv[2]; v3 *= (float)sv[3];
    if (bias != nullptr) {
        const __half2 *bh2 = reinterpret_cast<const __half2 *>(bias + n_base);
        __half2 b01 = bh2[0], b23 = bh2[1];
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
        v2 += __half2float(__low2half(b23));
        v3 += __half2float(__high2half(b23));
    }
    __half2 *out2 = reinterpret_cast<__half2 *>(Y_out + base);
    out2[0] = __floats2half2_rn(v0, v1);
    out2[1] = __floats2half2_rn(v2, v3);
}

// ============================================================================
// 6b. RHT-64 Fallback Kernels (FORMAT.md §4: K%64==0 / N%64==0)
// ============================================================================

__global__ void __launch_bounds__(256)
s4x_v1p1_rht64_quant_b64_kernel(
    const __half *__restrict__ X,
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

    __half2 h01 = *reinterpret_cast<const __half2 *>(X + base);
    const int8_t *su = sign_u64 + lane * 2;
    float v0 = __half2float(__low2half(h01))  * (float)su[0];
    float v1 = __half2float(__high2half(h01)) * (float)su[1];

    warp_fwht64_inreg(v0, v1);

    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) s_act[warp_global] = scale;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    *reinterpret_cast<uint16_t *>(A_s8 + base) =
        (uint16_t)(((uint32_t)(uint8_t)(int8_t)q0) | ((uint32_t)(uint8_t)(int8_t)q1 << 8));
}

__global__ void __launch_bounds__(256)
s4x_v1p1_rht64_quant_b128_kernel(
    const __half *__restrict__ X,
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

    __half2 h0 = *reinterpret_cast<const __half2 *>(X + base0);
    __half2 h1 = *reinterpret_cast<const __half2 *>(X + base1);
    float v0 = __half2float(__low2half(h0)) * s0, v1 = __half2float(__high2half(h0)) * s1;
    float v2 = __half2float(__low2half(h1)) * s0, v3 = __half2float(__high2half(h1)) * s1;

    warp_fwht64_inreg(v0, v1);
    warp_fwht64_inreg(v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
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

__global__ void __launch_bounds__(256)
s4x_v1p1_rht64_quant_tok_kernel(
    const __half *__restrict__ X,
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
        __half2 h01 = *reinterpret_cast<const __half2 *>(X + base);
        float v0 = __half2float(__low2half(h01))  * s0;
        float v1 = __half2float(__high2half(h01)) * s1;
        warp_fwht64_inreg(v0, v1);
        local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor(w, off, 32));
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
        __half2 h01 = *reinterpret_cast<const __half2 *>(X + base);
        float v0 = __half2float(__low2half(h01))  * s0;
        float v1 = __half2float(__high2half(h01)) * s1;
        warp_fwht64_inreg(v0, v1);
        int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
        int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
        *reinterpret_cast<uint16_t *>(A_s8 + base) =
            (uint16_t)(((uint32_t)(uint8_t)(int8_t)q0) | ((uint32_t)(uint8_t)(int8_t)q1 << 8));
    }
}

__global__ void __launch_bounds__(256)
s4x_v1p1_rht64_unrot_f16_kernel(
    const __half *__restrict__ Y_rot,
    const int8_t *__restrict__ sign_v64,
    const __half *__restrict__ bias,
    __half *__restrict__ Y_out,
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

    __half2 h01 = *reinterpret_cast<const __half2 *>(Y_rot + base);
    float v0 = __half2float(__low2half(h01));
    float v1 = __half2float(__high2half(h01));

    warp_fwht64_inreg(v0, v1);

    const int8_t *sv = sign_v64 + lane * 2;
    v0 *= (float)sv[0];
    v1 *= (float)sv[1];
    if (bias != nullptr) {
        __half2 b01 = *reinterpret_cast<const __half2 *>(bias + n_base);
        v0 += __half2float(__low2half(b01));
        v1 += __half2float(__high2half(b01));
    }
    *reinterpret_cast<__half2 *>(Y_out + base) = __floats2half2_rn(v0, v1);
}

// ============================================================================
// 7. Host Table Management & Dispatchers
// ============================================================================

extern "C" hipError_t s4x_v1p1_gfx1200_init_tables(s4x_v1p1_gfx1200_tables_t *tbls) {
    if (!tbls) return hipErrorInvalidValue;
    int8_t h_tbl_256[256], h_tbl_1024[1024];
    s4x_v1p1_init_s8_table_256(h_tbl_256);
    s4x_v1p1_init_s8_table_1024(h_tbl_1024);

    tbls->d_tbl_256 = nullptr;
    tbls->d_tbl_1024 = nullptr;
    hipError_t err;
    err = hipMalloc(&tbls->d_tbl_256, 256); if (err != hipSuccess) return err;
    err = hipMalloc(&tbls->d_tbl_1024, 1024);
    if (err != hipSuccess) { (void)hipFree(tbls->d_tbl_256); tbls->d_tbl_256 = nullptr; return err; }
    err = hipMemcpy(tbls->d_tbl_256, h_tbl_256, 256, hipMemcpyHostToDevice); if (err != hipSuccess) return err;
    err = hipMemcpy(tbls->d_tbl_1024, h_tbl_1024, 1024, hipMemcpyHostToDevice); if (err != hipSuccess) return err;
    return hipGetLastError();
}

extern "C" hipError_t s4x_v1p1_gfx1200_free_tables(s4x_v1p1_gfx1200_tables_t *tbls) {
    if (!tbls) return hipSuccess;
    if (tbls->d_tbl_256) (void)hipFree(tbls->d_tbl_256);
    if (tbls->d_tbl_1024) (void)hipFree(tbls->d_tbl_1024);
    tbls->d_tbl_256 = nullptr; tbls->d_tbl_1024 = nullptr;
    return hipSuccess;
}

template <int K_C, int F_BITS, int N_BINS, int ACT_MODE, bool OUT_S32, int RHT_OUT_BLK>
static hipError_t dispatch_v1p1_impl(
    const int8_t *d_A, const float *d_s_act, const uint8_t *d_q_data,
    const float *d_s_row_eff, const s4x_v1p1_gfx1200_tables_t *tbls,
    const int8_t *d_sign_v, const __half *d_bias,
    void *d_out, float *d_ws,
    int M, int N, int K, int force_mode, int split_k, hipStream_t stream
) {
    if (!d_A || !d_q_data || !tbls || !d_out) return hipErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 63) != 0) return hipErrorInvalidValue;
    if constexpr (!OUT_S32) {
        if (!d_s_act || !d_s_row_eff) return hipErrorInvalidValue;
        if constexpr (ACT_MODE == 1) {
            if ((K & 127) != 0) return hipErrorInvalidValue;
        }
    }
    if (force_mode < 0 || force_mode > 6) return hipErrorInvalidValue;
    if (force_mode == 1 && M > 8) return hipErrorInvalidValue;

    const int8_t *d_tbl = (N_BINS == 256) ? tbls->d_tbl_256 : tbls->d_tbl_1024;
    if (!d_tbl) return hipErrorInvalidValue;
    const bool want_rht_out = (!OUT_S32 && d_sign_v != nullptr);
    if constexpr (RHT_OUT_BLK == 128) {
        if (want_rht_out && (N & 127) != 0) return hipErrorInvalidValue;
    } else if constexpr (RHT_OUT_BLK == 64) {
        if (want_rht_out && (N & 63) != 0) return hipErrorInvalidValue;
    }

    int mode = force_mode;
    if (mode == 0) {
        if (M <= 8) mode = 1;
        else if (M <= 64) mode = (N % 128 == 0) ? 3 : 2;
        else if (M >= 256 && N % 128 == 0 && (ACT_MODE == 0 || OUT_S32)) mode = 6;
        else if (M >= 256 && (ACT_MODE == 0 || OUT_S32)) mode = 5;
        else mode = (N % 128 == 0) ? 4 : 5;
    }
    if constexpr (ACT_MODE >= 1 && !OUT_S32) {
        if (mode == 6) mode = (N % 128 == 0) ? 4 : 5;
    }

    if (mode == 1) {
        int max_sk = (ACT_MODE == 1 && !OUT_S32) ? (K / 128) : (K / 64);
        if (max_sk < 1) max_sk = 1;
        int sk = split_k;
        if (sk <= 0) {
            // Tuned gfx1200 split-K heuristic matching silicon sweep winners
            int target_sk;
            if (N <= 4096) {
                target_sk = 8;
            } else if constexpr (F_BITS == 2) {
                target_sk = (N >= 15360 && K_C == 4) ? 8 : 6;
            } else {
                target_sk = (N <= 12288) ? 6 : 4;
            }
            sk = (max_sk >= target_sk) ? target_sk : max_sk;
            if constexpr (!OUT_S32) {
                if (d_ws == nullptr) sk = 1;
            }
        } else if (sk > max_sk) {
            sk = max_sk;
        }
        bool use_ws = (!OUT_S32) && (sk > 1 || want_rht_out || d_bias != nullptr);
        if (use_ws && d_ws == nullptr) return hipErrorInvalidValue;
        if constexpr (OUT_S32) {
            if (sk > 1) (void)hipMemsetAsync(d_out, 0, (size_t)M * N * sizeof(int32_t), stream);
        }
        dim3 grid((N + 31) / 32, sk);
        dim3 block(64);
        float *ws_arg = use_ws ? d_ws : nullptr;
        if (M <= 1) {
            s4x_v1p1_decode_gemv_kernel<K_C, F_BITS, N_BINS, 1, ACT_MODE, OUT_S32><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_out, ws_arg, M, N, K, sk);
        } else if (M <= 4) {
            s4x_v1p1_decode_gemv_kernel<K_C, F_BITS, N_BINS, 4, ACT_MODE, OUT_S32><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_out, ws_arg, M, N, K, sk);
        } else {
            s4x_v1p1_decode_gemv_kernel<K_C, F_BITS, N_BINS, 8, ACT_MODE, OUT_S32><<<grid, block, 0, stream>>>(
                d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_out, ws_arg, M, N, K, sk);
        }
        if constexpr (!OUT_S32) {
            if (use_ws) {
                if (want_rht_out) {
                    if constexpr (RHT_OUT_BLK == 64) {
                        int total_blocks = M * (N >> 6);
                        s4x_v1p1_decode_reduce_rht64_f16_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
                            d_ws, d_sign_v, d_bias, reinterpret_cast<__half *>(d_out), M, N, sk);
                    } else {
                        int total_blocks = M * (N >> 7);
                        s4x_v1p1_decode_reduce_f16_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
                            d_ws, d_sign_v, d_bias, reinterpret_cast<__half *>(d_out), M, N, sk);
                    }
                } else {
                    int quads = (M * N) >> 2;
                    s4x_v1p1_decode_reduce_f16_kernel<<<(quads + 255) / 256, 256, 0, stream>>>(
                        d_ws, nullptr, d_bias, reinterpret_cast<__half *>(d_out), M, N, sk);
                }
            }
        }
        return hipGetLastError();
    }

    const __half *direct_bias = (!OUT_S32 && !want_rht_out) ? d_bias : nullptr;
    constexpr int FUSE_MODE = (RHT_OUT_BLK == 64) ? 2 : 1;

    // Mode 2: 64x64, 8W (256 threads), COOP_2W, LDS = 17 KiB (Fused RHT-64 when RHT_OUT_BLK==64!)
    if (mode == 2) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        size_t sb = (size_t)2 * 64 * 64 + 2 * 64 * 64 + N_BINS;
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 64) {
            if (want_rht_out) {
                s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 64, 64, 32, 16, 8, true, ACT_MODE, false, 2>
                    <<<grid, 256, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K);
                return hipGetLastError();
            }
        }
        s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 64, 64, 32, 16, 8, true, ACT_MODE, OUT_S32, 0>
            <<<grid, 256, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K);
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 128) {
            if (want_rht_out) {
                return s4x_v1p1_gfx1200_rht128_unrot_f16(reinterpret_cast<__half *>(d_out), d_sign_v, d_bias, reinterpret_cast<__half *>(d_out), M, N, stream);
            }
        }
        return hipGetLastError();
    }

    // Mode 3: 64x128, 8W (256 threads), LDS = 25 KiB, Fused RHT-128 / RHT-64 Epilogue
    if (mode == 3) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        size_t sb = (size_t)2 * 64 * 64 + 2 * 128 * 64 + N_BINS;
        if constexpr (!OUT_S32) {
            if (want_rht_out) {
                s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 64, 128, 32, 32, 8, false, ACT_MODE, false, FUSE_MODE>
                    <<<grid, 256, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K);
                return hipGetLastError();
            }
        }
        s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 64, 128, 32, 32, 8, false, ACT_MODE, OUT_S32, 0>
            <<<grid, 256, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K);
        return hipGetLastError();
    }

    // Mode 4: 128x128, 16W (512 threads, WM=32, WN=32), COOP_2W, LDS = 33.0 KiB, Fused RHT-128 / RHT-64 Epilogue
    if (mode == 4) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        size_t sb = (size_t)2 * 128 * 64 + 2 * 128 * 64 + N_BINS;
        if constexpr (!OUT_S32) {
            if (want_rht_out) {
                size_t sb_epi = (size_t)4 * 16 * 132 * sizeof(float);
                size_t sb_use = (sb_epi > sb) ? sb_epi : sb;
                s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 128, 128, 32, 32, 16, true, ACT_MODE, false, FUSE_MODE>
                    <<<grid, 512, sb_use, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K);
                return hipGetLastError();
            }
        }
        s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 128, 128, 32, 32, 16, true, ACT_MODE, OUT_S32, 0>
            <<<grid, 512, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K);
        return hipGetLastError();
    }

    // Mode 5: 256x64, 8W (256 threads, WM=64, WN=32), COOP_2W, LDS = 41 KiB (Fused RHT-64 when RHT_OUT_BLK==64!)
    if (mode == 5) {
        dim3 grid((N + 63) / 64, (M + 255) / 256);
        size_t sb = (size_t)2 * 256 * 64 + 2 * 64 * 64 + N_BINS;
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 64) {
            if (want_rht_out) {
                s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 256, 64, 64, 32, 8, true, ACT_MODE, false, 2>
                    <<<grid, 256, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K);
                return hipGetLastError();
            }
        }
        s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 256, 64, 64, 32, 8, true, ACT_MODE, OUT_S32, 0>
            <<<grid, 256, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K);
        if constexpr (!OUT_S32 && RHT_OUT_BLK == 128) {
            if (want_rht_out) {
                return s4x_v1p1_gfx1200_rht128_unrot_f16(reinterpret_cast<__half *>(d_out), d_sign_v, d_bias, reinterpret_cast<__half *>(d_out), M, N, stream);
            }
        }
        return hipGetLastError();
    }

    // Mode 6: 256x128, 16W (512 threads, WM=64, WN=32), COOP_2W, LDS = 49 KiB, Fused RHT-128 / RHT-64 Epilogue
    if (mode == 6) {
        if constexpr (ACT_MODE == 0 || OUT_S32) {
            dim3 grid((N + 127) / 128, (M + 255) / 256);
            size_t sb = (size_t)2 * 256 * 64 + 2 * 128 * 64 + N_BINS;
            if constexpr (!OUT_S32) {
                if (want_rht_out) {
                    s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 256, 128, 64, 32, 16, true, 0, false, FUSE_MODE>
                        <<<grid, 512, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, d_sign_v, d_bias, d_out, M, N, K);
                    return hipGetLastError();
                }
            }
            s4x_v1p1_prefill_wmma_kernel<K_C, F_BITS, N_BINS, 256, 128, 64, 32, 16, true, 0, OUT_S32, 0>
                <<<grid, 512, sb, stream>>>(d_A, d_s_act, d_q_data, d_s_row_eff, d_tbl, nullptr, direct_bias, d_out, M, N, K);
            return hipGetLastError();
        }
    }
    return hipErrorInvalidValue;
}

#define DISPATCH_V1P1_RATE(ACT_M, OUT32, RHT_BLK) \
    switch (rate) { \
        case S4X_V1P1_RATE_2P5: return dispatch_v1p1_impl<2, 2,  256, ACT_M, OUT32, RHT_BLK>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v, d_bias, d_out, d_ws, M, N, K, force_mode, split_k, stream); \
        case S4X_V1P1_RATE_3P0: return dispatch_v1p1_impl<4, 2,  256, ACT_M, OUT32, RHT_BLK>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v, d_bias, d_out, d_ws, M, N, K, force_mode, split_k, stream); \
        case S4X_V1P1_RATE_3P5: return dispatch_v1p1_impl<2, 3,  256, ACT_M, OUT32, RHT_BLK>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v, d_bias, d_out, d_ws, M, N, K, force_mode, split_k, stream); \
        case S4X_V1P1_RATE_4P0: return dispatch_v1p1_impl<4, 3, 1024, ACT_M, OUT32, RHT_BLK>(d_A, d_s_act, d_q_data, d_s_row_eff, tbls, d_sign_v, d_bias, d_out, d_ws, M, N, K, force_mode, split_k, stream); \
        default: return hipErrorInvalidValue; \
    }

extern "C" hipError_t s4x_v1p1_gfx1200_gemm_s32(
    const int8_t *d_A,
    const uint8_t *d_q_data,
    const s4x_v1p1_gfx1200_tables_t *tbls,
    int32_t *d_C_s32,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    int force_mode,
    int split_k,
    hipStream_t stream
) {
    const float *d_s_act = nullptr;
    const float *d_s_row_eff = nullptr;
    const int8_t *d_sign_v = nullptr;
    const __half *d_bias = nullptr;
    void *d_out = d_C_s32;
    float *d_ws = nullptr;
    DISPATCH_V1P1_RATE(0, true, 128);
}

extern "C" hipError_t s4x_v1p1_gfx1200_gemm_f16(
    const int8_t *d_A,
    const float *d_s_act,
    const uint8_t *d_q_data,
    const float *d_s_row_eff,
    const s4x_v1p1_gfx1200_tables_t *tbls,
    const int8_t *d_sign_v128,
    const __half *d_bias,
    __half *d_Y_f16,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    int force_mode,
    int split_k,
    float *d_workspace_f32,
    hipStream_t stream
) {
    const int8_t *d_sign_v = d_sign_v128;
    void *d_out = d_Y_f16;
    float *d_ws = d_workspace_f32;
    if (act_mode == S4X_V1P1_ACT_TOK) {
        DISPATCH_V1P1_RATE(0, false, 128);
    } else if (act_mode == S4X_V1P1_ACT_B128) {
        DISPATCH_V1P1_RATE(1, false, 128);
    }
    return hipErrorInvalidValue;
}

extern "C" hipError_t s4x_v1p1_gfx1200_gemm_f16_rht64(
    const int8_t *d_A,
    const float *d_s_act,
    const uint8_t *d_q_data,
    const float *d_s_row_eff,
    const s4x_v1p1_gfx1200_tables_t *tbls,
    const int8_t *d_sign_v64,
    const __half *d_bias,
    __half *d_Y_f16,
    int M, int N, int K,
    s4x_v1p1_rate_t rate,
    s4x_v1p1_act_mode_t act_mode,
    int force_mode,
    int split_k,
    float *d_workspace_f32,
    hipStream_t stream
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
    return hipErrorInvalidValue;
}

extern "C" hipError_t s4x_v1p1_gfx1200_fused_rht128_quant_a8(
    const __half *d_X_f16,
    const int8_t *d_sign_u128,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    s4x_v1p1_act_mode_t act_mode,
    hipStream_t stream
) {
    if (!d_X_f16 || !d_sign_u128 || !d_A_s8 || !d_s_act || M <= 0 || K <= 0 || (K & 127) != 0) {
        return hipErrorInvalidValue;
    }
    if (act_mode == S4X_V1P1_ACT_B128) {
        int total_blocks = M * (K >> 7);
        int grid = (total_blocks + 7) / 8;
        s4x_v1p1_rht128_quant_b128_kernel<<<grid, 256, 0, stream>>>(d_X_f16, d_sign_u128, d_A_s8, d_s_act, M, K);
    } else if (act_mode == S4X_V1P1_ACT_TOK) {
        s4x_v1p1_rht128_quant_tok_kernel<<<M, 256, 0, stream>>>(d_X_f16, d_sign_u128, d_A_s8, d_s_act, M, K);
    } else {
        return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

extern "C" hipError_t s4x_v1p1_gfx1200_rht128_unrot_f16(
    const __half *d_Y_rot,
    const int8_t *d_sign_v128,
    const __half *d_bias,
    __half *d_Y_out,
    int M, int N,
    hipStream_t stream
) {
    if (!d_Y_rot || !d_sign_v128 || !d_Y_out || M <= 0 || N <= 0 || (N & 127) != 0) {
        return hipErrorInvalidValue;
    }
    int total_blocks = M * (N >> 7);
    int grid = (total_blocks + 7) / 8;
    s4x_v1p1_rht128_unrot_f16_kernel<<<grid, 256, 0, stream>>>(d_Y_rot, d_sign_v128, d_bias, d_Y_out, M, N);
    return hipGetLastError();
}

extern "C" hipError_t s4x_v1p1_gfx1200_fused_rht64_quant_a8(
    const __half *d_X_f16,
    const int8_t *d_sign_u64,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    s4x_v1p1_act_mode_t act_mode,
    hipStream_t stream
) {
    if (!d_X_f16 || !d_sign_u64 || !d_A_s8 || !d_s_act || M <= 0 || K <= 0 || (K & 63) != 0) {
        return hipErrorInvalidValue;
    }
    if (act_mode == S4X_V1P1_ACT_B64) {
        int total_blocks = M * (K >> 6);
        int grid = (total_blocks + 7) / 8;
        s4x_v1p1_rht64_quant_b64_kernel<<<grid, 256, 0, stream>>>(d_X_f16, d_sign_u64, d_A_s8, d_s_act, M, K);
    } else if (act_mode == S4X_V1P1_ACT_B128) {
        if ((K & 127) != 0) return hipErrorInvalidValue;
        int total_blocks = M * (K >> 7);
        int grid = (total_blocks + 7) / 8;
        s4x_v1p1_rht64_quant_b128_kernel<<<grid, 256, 0, stream>>>(d_X_f16, d_sign_u64, d_A_s8, d_s_act, M, K);
    } else if (act_mode == S4X_V1P1_ACT_TOK) {
        s4x_v1p1_rht64_quant_tok_kernel<<<M, 256, 0, stream>>>(d_X_f16, d_sign_u64, d_A_s8, d_s_act, M, K);
    } else {
        return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

extern "C" hipError_t s4x_v1p1_gfx1200_rht64_unrot_f16(
    const __half *d_Y_rot,
    const int8_t *d_sign_v64,
    const __half *d_bias,
    __half *d_Y_out,
    int M, int N,
    hipStream_t stream
) {
    if (!d_Y_rot || !d_sign_v64 || !d_Y_out || M <= 0 || N <= 0 || (N & 63) != 0) {
        return hipErrorInvalidValue;
    }
    int total_blocks = M * (N >> 6);
    int grid = (total_blocks + 7) / 8;
    s4x_v1p1_rht64_unrot_f16_kernel<<<grid, 256, 0, stream>>>(d_Y_rot, d_sign_v64, d_bias, d_Y_out, M, N);
    return hipGetLastError();
}
