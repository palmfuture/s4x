/*
 * S4X-KV v1 Dynamic Sparse Attention (DSA) CUDA Kernels for NVIDIA Ampere (sm_86)
 * License: Apache-2.0
 *
 * Implements:
 *   1. Deterministic, zero-atomic, CUDA-Graph-safe GPU mask builder
 *      (topk_token_ids -> deduplicated physical pages + 64-bit slot masks + tail slots)
 *   2. High-bandwidth MQA/GQA Sparse Decode Attention over normative S4X-KV v1 pages:
 *      - R64^T linearity K dot product (1 FWHT-64 per touched page)
 *      - Exact masked online softmax (-INFINITY on unselected slots)
 *      - Sparse V DRAM skip (iterates set bits via __ffsll; coalesced fast-path for ~0ULL)
 *      - MQA/GQA head-group sharing (4..8 query heads per single KV DRAM pass)
 *      - Balanced Split-KV parallelism across SMs + FP32 log-sum-exp combine
 *      - Optional unquantized FP16/BF16 tail (dense or sparse selected slots)
 *      - Single end-of-attention V unrotation (or skipped when v_skip_unrot == 1)
 */

#include "s4x_kv_v1_dsa_sm86.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t dsa_smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void dsa_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = dsa_smem_u32addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void dsa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void dsa_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void dsa_mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}


/* ---------- Type Conversion Helpers ---------- */

template <typename T>
__device__ __forceinline__ float dsa_load_f32(const T* ptr);

template <>
__device__ __forceinline__ float dsa_load_f32<__half>(const __half* ptr) {
    return __half2float(__ldg(ptr));
}

template <>
__device__ __forceinline__ float dsa_load_f32<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    return __bfloat162float(__ldg(ptr));
}

template <typename T>
__device__ __forceinline__ float dsa_to_f32(T x);

template <>
__device__ __forceinline__ float dsa_to_f32<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float dsa_to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <typename T>
__device__ __forceinline__ T dsa_from_f32(float x);

template <>
__device__ __forceinline__ __half dsa_from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <>
__device__ __forceinline__ __nv_bfloat16 dsa_from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

/* ---------- Device Normative Tables & Warp Transforms ---------- */

__device__ __forceinline__ float dsa_lm4_centroid(uint32_t idx) {
    static const float c[16] = {
        -2.7359414f, -2.0729091f, -1.6221353f, -1.2602135f,
        -0.9459190f, -0.6596904f, -0.3900546f, -0.1291219f,
        +0.1291219f, +0.3900546f, +0.6596904f, +0.9459190f,
        +1.2602135f, +1.6221353f, +2.0729091f, +2.7359414f
    };
    return c[idx & 15u];
}

__device__ __forceinline__ float dsa_mask64_sign(uint64_t mask, int idx) {
    return ((mask >> idx) & 1ULL) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void dsa_fwht64_warp_2elem(float& x0, float& x1, int lane) {
    {
        float u = x0, v = x1;
        x0 = u + v;
        x1 = u - v;
    }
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

__device__ __forceinline__ void dsa_rht64_fwd_warp(float& x0, float& x1, uint64_t sign_mask, int lane) {
    x0 *= dsa_mask64_sign(sign_mask, 2 * lane + 0);
    x1 *= dsa_mask64_sign(sign_mask, 2 * lane + 1);
    dsa_fwht64_warp_2elem(x0, x1, lane);
}

__device__ __forceinline__ void dsa_rht64_inv_warp(float& x0, float& x1, uint64_t sign_mask, int lane) {
    dsa_fwht64_warp_2elem(x0, x1, lane);
    x0 *= dsa_mask64_sign(sign_mask, 2 * lane + 0);
    x1 *= dsa_mask64_sign(sign_mask, 2 * lane + 1);
}

__device__ __forceinline__ void dsa_fwht128_warp_4elem(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    {
        float a = v0, b = v1, c = v2, d = v3;
        v0 = a + b; v1 = a - b;
        v2 = c + d; v3 = c - d;
    }
    {
        float a = v0, b = v2, c = v1, d = v3;
        v0 = a + b; v2 = a - b;
        v1 = c + d; v3 = c - d;
    }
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
    const float inv_sqrt128 = __fdiv_rn(1.0f, __fsqrt_rn(128.0f));
    v0 *= inv_sqrt128;
    v1 *= inv_sqrt128;
    v2 *= inv_sqrt128;
    v3 *= inv_sqrt128;
}

__device__ __forceinline__ void dsa_rht128_fwd_warp(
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
    dsa_fwht128_warp_4elem(v0, v1, v2, v3, lane);
}

__device__ __forceinline__ void dsa_rht128_inv_warp(
    float& v0, float& v1, float& v2, float& v3,
    uint64_t mask_lo, uint64_t mask_hi, int lane
) {
    dsa_fwht128_warp_4elem(v0, v1, v2, v3, lane);
    int base = 4 * lane;
    uint64_t m = (base < 64) ? mask_lo : mask_hi;
    int sh = base & 63;
    v0 *= ((m >> (sh + 0)) & 1ULL) ? 1.0f : -1.0f;
    v1 *= ((m >> (sh + 1)) & 1ULL) ? 1.0f : -1.0f;
    v2 *= ((m >> (sh + 2)) & 1ULL) ? 1.0f : -1.0f;
    v3 *= ((m >> (sh + 3)) & 1ULL) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float dsa_warp_sum_f32(float val) {
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, delta);
    }
    return val;
}

__device__ __forceinline__ float dsa_warp_max_f32(float val) {
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, delta));
    }
    return val;
}

__device__ __forceinline__ int32_t dsa_warp_inclusive_scan_i32(int32_t val, int lane) {
    #pragma unroll
    for (int delta = 1; delta <= 16; delta <<= 1) {
        int32_t prev = __shfl_up_sync(0xFFFFFFFFu, val, delta);
        if (lane >= delta) val += prev;
    }
    return val;
}

/* ============================================================================
 * 1. Deterministic Sparse Mask Builder (Zero-Atomic, Bitonic Sort + Scan)
 * ============================================================================
 * Grid:  (batch_size, 1, 1)
 * Block: (256, 1, 1)  (8 warps)
 * SMEM:  32,904 B (~32.1 KiB static SMEM, <= 48 KiB limit)
 */
static constexpr int MASK_THREADS = 256;
static constexpr int MASK_WARPS   = 8;

__device__ __forceinline__ void dsa_build_masks_impl(
    const int32_t* __restrict__ topk_token_ids,
    const int32_t* __restrict__ num_topk,
    int32_t                     max_topk,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ num_sealed_pages,
    int32_t                     max_pages,
    int32_t                     num_sink_tokens,
    int32_t                     batch_size,
    int32_t* __restrict__       out_page_ids,
    uint64_t* __restrict__      out_slot_masks,
    int32_t* __restrict__       out_num_touched_pages,
    int32_t* __restrict__       out_tail_slots,
    int32_t* __restrict__       out_num_tail_selected,
    int32_t                     max_touched_pages
) {
    const int32_t b = (int32_t)blockIdx.x;
    if (b >= batch_size) return;

    const int tid     = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    int32_t k_len = (num_topk != nullptr) ? num_topk[b] : max_topk;
    if (k_len < 0) k_len = 0;
    if (k_len > max_topk) k_len = max_topk;
    if (k_len > S4X_KV_V1_DSA_MAX_TOPK_SUPPORTED) k_len = S4X_KV_V1_DSA_MAX_TOPK_SUPPORTED;

    if (k_len == 0) {
        if (tid == 0) {
            if (out_num_touched_pages != nullptr) out_num_touched_pages[b] = 0;
            if (out_num_tail_selected != nullptr) out_num_tail_selected[b] = 0;
        }
        return;
    }

    int32_t n_sealed = (max_pages > 0 && block_tables != nullptr && num_sealed_pages != nullptr)
        ? num_sealed_pages[b]
        : 0;
    if (n_sealed < 0) n_sealed = 0;
    if (n_sealed > max_pages) n_sealed = max_pages;

    const int64_t sink_i64   = (int64_t)num_sink_tokens;
    const int64_t sealed_end = sink_i64 + (int64_t)n_sealed * 64LL;

    const int32_t* topk_seq = topk_token_ids + (size_t)b * (size_t)max_topk;
    const int32_t* bt_seq   = (n_sealed > 0) ? (block_tables + (size_t)b * (size_t)max_pages) : nullptr;

    __shared__ int32_t s_pos[S4X_KV_V1_DSA_MAX_TOPK_SUPPORTED];
    __shared__ int32_t s_warp_page_tot[MASK_WARPS];
    __shared__ int32_t s_warp_tail_tot[MASK_WARPS];
    __shared__ int32_t s_warp_page_off[MASK_WARPS];
    __shared__ int32_t s_warp_tail_off[MASK_WARPS];
    __shared__ int32_t s_total_pages;
    __shared__ int32_t s_total_tail;

    int32_t n_pad = 2;
    while (n_pad < k_len) n_pad <<= 1;

    /* 1. Load logical token IDs; map invalid/-1/unmapped entries to INT_MAX */
    for (int i = tid; i < n_pad; i += MASK_THREADS) {
        int32_t p = INT_MAX;
        if (i < k_len) {
            int32_t raw = __ldg(topk_seq + i);
            if (raw >= 0) {
                int64_t raw64 = (int64_t)raw;
                if (raw64 >= sink_i64 && raw64 < sealed_end) {
                    int32_t lpage = (int32_t)((raw64 - sink_i64) >> 6);
                    int32_t pid   = __ldg(bt_seq + lpage);
                    if (pid >= 0) p = raw;
                } else {
                    p = raw;
                }
            }
        }
        s_pos[i] = p;
    }
    __syncthreads();

    /* 2. Deterministic in-SMEM ascending bitonic sort over s_pos[0..n_pad-1] */
    const int half_n = n_pad >> 1;
    for (int k = 2; k <= n_pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int j_mask = j - 1;
            for (int pair = tid; pair < half_n; pair += MASK_THREADS) {
                const int lo = ((pair & ~j_mask) << 1) | (pair & j_mask);
                const int hi = lo | j;
                const int32_t a = s_pos[lo];
                const int32_t c = s_pos[hi];
                const bool asc  = ((lo & k) == 0);
                if ((a > c) == asc) {
                    s_pos[lo] = c;
                    s_pos[hi] = a;
                }
            }
            __syncthreads();
        }
    }

    /* 3. Count unique page heads & unique tail tokens per contiguous thread slice */
    const int chunk = (k_len + MASK_THREADS - 1) / MASK_THREADS;
    const int start = tid * chunk;
    const int end   = (start + chunk < k_len) ? (start + chunk) : k_len;

    int32_t my_pages = 0;
    int32_t my_tails = 0;
    for (int i = start; i < end; ++i) {
        const int32_t p = s_pos[i];
        if (p == INT_MAX) break;
        const int64_t p64 = (int64_t)p;
        if (p64 >= sink_i64 && p64 < sealed_end) {
            const int32_t lp = (int32_t)((p64 - sink_i64) >> 6);
            bool is_head = true;
            if (i > 0) {
                const int64_t prev64 = (int64_t)s_pos[i - 1];
                if (prev64 >= sink_i64 && prev64 < sealed_end &&
                    (int32_t)((prev64 - sink_i64) >> 6) == lp) {
                    is_head = false;
                }
            }
            if (is_head) ++my_pages;
        } else {
            bool is_head = (i == 0) || (s_pos[i - 1] != p);
            if (is_head) ++my_tails;
        }
    }

    /* 4. Deterministic block-wide exclusive prefix sum (2x 8-warp scans) */
    const int32_t warp_p_inc = dsa_warp_inclusive_scan_i32(my_pages, lane);
    const int32_t warp_t_inc = dsa_warp_inclusive_scan_i32(my_tails, lane);
    const int32_t my_p_in_warp = warp_p_inc - my_pages;
    const int32_t my_t_in_warp = warp_t_inc - my_tails;

    if (lane == 31) {
        s_warp_page_tot[warp_id] = warp_p_inc;
        s_warp_tail_tot[warp_id] = warp_t_inc;
    }
    __syncthreads();

    if (warp_id == 0) {
        int32_t wp = (lane < MASK_WARPS) ? s_warp_page_tot[lane] : 0;
        int32_t wt = (lane < MASK_WARPS) ? s_warp_tail_tot[lane] : 0;
        int32_t wp_inc = dsa_warp_inclusive_scan_i32(wp, lane);
        int32_t wt_inc = dsa_warp_inclusive_scan_i32(wt, lane);
        if (lane < MASK_WARPS) {
            s_warp_page_off[lane] = wp_inc - wp;
            s_warp_tail_off[lane] = wt_inc - wt;
        }
        if (lane == MASK_WARPS - 1) {
            s_total_pages = wp_inc;
            s_total_tail  = wt_inc;
        }
    }
    __syncthreads();

    /* 5. Emit deduplicated (phys_page, slot_mask) and tail_slot entries */
    int32_t page_out_idx = s_warp_page_off[warp_id] + my_p_in_warp;
    int32_t tail_out_idx = s_warp_tail_off[warp_id] + my_t_in_warp;

    int32_t*  dst_pids  = (max_touched_pages > 0 && out_page_ids != nullptr)
        ? (out_page_ids + (size_t)b * (size_t)max_touched_pages) : nullptr;
    uint64_t* dst_masks = (max_touched_pages > 0 && out_slot_masks != nullptr)
        ? (out_slot_masks + (size_t)b * (size_t)max_touched_pages) : nullptr;
    int32_t*  dst_tails = (out_tail_slots != nullptr)
        ? (out_tail_slots + (size_t)b * (size_t)max_topk) : nullptr;

    for (int i = start; i < end; ++i) {
        const int32_t p = s_pos[i];
        if (p == INT_MAX) break;
        const int64_t p64 = (int64_t)p;
        if (p64 >= sink_i64 && p64 < sealed_end) {
            const int32_t lp = (int32_t)((p64 - sink_i64) >> 6);
            bool is_head = true;
            if (i > 0) {
                const int64_t prev64 = (int64_t)s_pos[i - 1];
                if (prev64 >= sink_i64 && prev64 < sealed_end &&
                    (int32_t)((prev64 - sink_i64) >> 6) == lp) {
                    is_head = false;
                }
            }
            if (is_head) {
                if (page_out_idx < max_touched_pages && dst_pids != nullptr && dst_masks != nullptr) {
                    uint64_t mask = 0ULL;
                    for (int j = i; j < k_len; ++j) {
                        const int32_t pj = s_pos[j];
                        if (pj == INT_MAX) break;
                        const int64_t pj64 = (int64_t)pj;
                        if (pj64 >= sealed_end) break;
                        const int32_t lpj = (int32_t)((pj64 - sink_i64) >> 6);
                        if (lpj != lp) break;
                        const int32_t bit = (int32_t)((pj64 - sink_i64) & 63LL);
                        mask |= (1ULL << bit);
                    }
                    dst_pids[page_out_idx]  = __ldg(bt_seq + lp);
                    dst_masks[page_out_idx] = mask;
                }
                ++page_out_idx;
            }
        } else {
            bool is_head = (i == 0) || (s_pos[i - 1] != p);
            if (is_head) {
                if (dst_tails != nullptr && tail_out_idx < max_topk) {
                    const int32_t tslot = (p64 < sink_i64)
                        ? p
                        : (int32_t)(p64 - (int64_t)n_sealed * 64LL);
                    dst_tails[tail_out_idx] = tslot;
                }
                ++tail_out_idx;
            }
        }
    }

    if (tid == 0) {
        if (out_num_touched_pages != nullptr) {
            int32_t np = s_total_pages;
            if (np > max_touched_pages) np = max_touched_pages;
            out_num_touched_pages[b] = np;
        }
        if (out_num_tail_selected != nullptr) {
            int32_t nt = s_total_tail;
            if (nt > max_topk) nt = max_topk;
            out_num_tail_selected[b] = nt;
        }
    }
}

/* ============================================================================
 * 2. Sparse Decode Attention Device Implementation (Templated on T, D, G_TILE)
 * ============================================================================
 * Grid:
 *   blockIdx.x = split_idx in [0, num_splits)
 *   blockIdx.y = kv_h * q_tiles_per_kv + q_tile
 *   blockIdx.z = batch_idx in [0, batch_size)
 * Block: 128 threads (4 warps)
 */
static constexpr int DSA_NUM_WARPS = 4;

template <int HEAD_DIM>
__device__ __forceinline__ void dsa_apply_v_transform_warp(
    float* o_lane, bool forward, int lane
) {
    if constexpr (HEAD_DIM == 64) {
        if (forward) dsa_rht64_fwd_warp(o_lane[0], o_lane[1], S4X_KV_V1_SIGN_V64, lane);
        else         dsa_rht64_inv_warp(o_lane[0], o_lane[1], S4X_KV_V1_SIGN_V64, lane);
    } else {
        constexpr int N_GROUPS = HEAD_DIM / 128;
        #pragma unroll
        for (int grp = 0; grp < N_GROUPS; ++grp) {
            float& v0 = o_lane[grp * 4 + 0];
            float& v1 = o_lane[grp * 4 + 1];
            float& v2 = o_lane[grp * 4 + 2];
            float& v3 = o_lane[grp * 4 + 3];
            if (forward) dsa_rht128_fwd_warp(v0, v1, v2, v3, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI, lane);
            else         dsa_rht128_inv_warp(v0, v1, v2, v3, S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI, lane);
        }
    }
}

template <typename T, int HEAD_DIM, int G_TILE>
__device__ __forceinline__ void dsa_process_tail_tokens(
    const T* __restrict__       k_tail_seq,
    const T* __restrict__       v_tail_seq,
    int32_t                     n_tail,
    const int32_t* __restrict__ tail_slots_seq,
    int32_t                     n_tail_sel,
    int32_t                     kv_h,
    int32_t                     num_kv_heads,
    int32_t                     g_count,
    float                       sm_scale,
    const float                 (&s_q)[G_TILE][HEAD_DIM],
    float                       (&m_st)[G_TILE],
    float                       (&l_st)[G_TILE],
    float                       (&o_st)[G_TILE][HEAD_DIM / 32],
    int                         warp_id,
    int                         lane
) {
    constexpr int ELEMS = HEAD_DIM / 32;
    const size_t tok_stride = (size_t)num_kv_heads * (size_t)HEAD_DIM;
    const int32_t count = (tail_slots_seq != nullptr) ? n_tail_sel : n_tail;

    for (int32_t idx = warp_id; idx < count; idx += DSA_NUM_WARPS) {
        const int32_t slot = (tail_slots_seq != nullptr) ? __ldg(tail_slots_seq + idx) : idx;
        if (slot < 0 || slot >= n_tail) continue;

        const T* kt_row = k_tail_seq + (size_t)slot * tok_stride + (size_t)kv_h * (size_t)HEAD_DIM;
        const T* vt_row = v_tail_seq + (size_t)slot * tok_stride + (size_t)kv_h * (size_t)HEAD_DIM;

        float k_reg[ELEMS];
        if constexpr (HEAD_DIM == 64) {
            uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(kt_row) + lane);
            const T* e = reinterpret_cast<const T*>(&raw);
            k_reg[0] = dsa_to_f32<T>(e[0]);
            k_reg[1] = dsa_to_f32<T>(e[1]);
        } else {
            constexpr int N_GROUPS = HEAD_DIM / 128;
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                uint2 raw = __ldg(reinterpret_cast<const uint2*>(kt_row + grp * 128) + lane);
                const T* e = reinterpret_cast<const T*>(&raw);
                k_reg[grp * 4 + 0] = dsa_to_f32<T>(e[0]);
                k_reg[grp * 4 + 1] = dsa_to_f32<T>(e[1]);
                k_reg[grp * 4 + 2] = dsa_to_f32<T>(e[2]);
                k_reg[grp * 4 + 3] = dsa_to_f32<T>(e[3]);
            }
        }

        float v_reg[ELEMS];
        if constexpr (HEAD_DIM == 64) {
            uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(vt_row) + lane);
            const T* e = reinterpret_cast<const T*>(&raw);
            v_reg[0] = dsa_to_f32<T>(e[0]);
            v_reg[1] = dsa_to_f32<T>(e[1]);
        } else {
            constexpr int N_GROUPS = HEAD_DIM / 128;
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                uint2 raw = __ldg(reinterpret_cast<const uint2*>(vt_row + grp * 128) + lane);
                const T* e = reinterpret_cast<const T*>(&raw);
                v_reg[grp * 4 + 0] = dsa_to_f32<T>(e[0]);
                v_reg[grp * 4 + 1] = dsa_to_f32<T>(e[1]);
                v_reg[grp * 4 + 2] = dsa_to_f32<T>(e[2]);
                v_reg[grp * 4 + 3] = dsa_to_f32<T>(e[3]);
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
            float sc = dsa_warp_sum_f32(dot) * sm_scale;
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
struct DsaWarpScratch {
    union {
        float krms[HEAD_DIM];
        float w[G_TILE][64];
    };
};

template <int HEAD_DIM, int G_TILE>
__device__ __forceinline__ void dsa_process_sparse_pages(
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    const int32_t* __restrict__  page_ids,
    const uint64_t* __restrict__ slot_masks,
    int32_t                      p_start,
    int32_t                      p_end,
    int32_t                      pool_num_pages,
    int32_t                      kv_h,
    int32_t                      num_kv_heads,
    int32_t                      g_count,
    float                        sm_scale,
    const float2* __restrict__   s_lut256,
    const float                  (&s_q)[G_TILE][HEAD_DIM],
    DsaWarpScratch<HEAD_DIM, G_TILE>& w_scratch,
    float                        (&m_st)[G_TILE],
    float                        (&l_st)[G_TILE],
    float                        (&o_st)[G_TILE][HEAD_DIM / 32],
    int                          lane
) {
    constexpr int ROT_V    = (HEAD_DIM % 128 == 0) ? 128 : 64;
    constexpr int N_GROUPS = HEAD_DIM / ROT_V;
    constexpr int ELEMS    = HEAD_DIM / 32;
    const float neg_inf    = -__int_as_float(0x7f800000);

    for (int32_t pi = p_start + (int32_t)(threadIdx.x >> 5); pi < p_end; pi += DSA_NUM_WARPS) {
        const int32_t pid = __ldg(page_ids + pi);
        if (pid < 0 || pid >= pool_num_pages) continue;

        const uint64_t mask = (slot_masks != nullptr) ? __ldg(slot_masks + pi) : ~0ULL;
        if (mask == 0ULL) continue;

        const size_t head_base = (size_t)pid * (size_t)num_kv_heads + (size_t)kv_h;
        const uint8_t*  kq   = k_q_pool   + head_base * (size_t)HEAD_DIM * 32u;
        const uint16_t* kmu  = k_mu_pool  + head_base * (size_t)HEAD_DIM;
        const uint16_t* krms = k_rms_pool + head_base * (size_t)HEAD_DIM;

        /* 1. Coalesced load of k_mu & k_rms; compute bias[g] and cache fp32 k_rms in SMEM */
        float bias_part[G_TILE];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) bias_part[g] = 0.0f;

        #pragma unroll
        for (int d0 = 0; d0 < HEAD_DIM; d0 += 32) {
            const int d = d0 + lane;
            const float mu_f   = __half2float(__ushort_as_half(__ldg(kmu + d)));
            const float krms_f = __half2float(__ushort_as_half(__ldg(krms + d)));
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
            bias[g] = (g < g_count) ? dsa_warp_sum_f32(bias_part[g]) : 0.0f;
        }

        /* 2. Accumulate rotated QK projection (4 channels/iter via LDS.128 + 256-entry float2 LUT) */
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

        /* 3. R64^T Linearity: ONE FWHT-64 per page per query head + Exact Masked Online Softmax */
        const uint16_t* vrms = v_rms_pool + head_base * 64u * (size_t)N_GROUPS;
        float vr0_g0 = 1.0f, vr1_g0 = 1.0f;
        if constexpr (N_GROUPS == 1) {
            const uint32_t vr_pair = __ldg(reinterpret_cast<const uint32_t*>(vrms) + lane);
            vr0_g0 = __half2float(__ushort_as_half((uint16_t)(vr_pair & 0xFFFFu)));
            vr1_g0 = __half2float(__ushort_as_half((uint16_t)(vr_pair >> 16)));
        }

        const bool valid0 = ((mask >> (2 * lane + 0)) & 1ULL) != 0ULL;
        const bool valid1 = ((mask >> (2 * lane + 1)) & 1ULL) != 0ULL;

        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            if (g >= g_count) break;
            dsa_rht64_inv_warp(acc0[g], acc1[g], S4X_KV_V1_SIGN_K64, lane);
            const float s0 = valid0 ? ((acc0[g] + bias[g]) * sm_scale) : neg_inf;
            const float s1 = valid1 ? ((acc1[g] + bias[g]) * sm_scale) : neg_inf;

            const float page_max = dsa_warp_max_f32(fmaxf(s0, s1));
            float m_new, rescale;
            if (l_st[g] == 0.0f) {
                m_new = page_max;
                rescale = 0.0f;
            } else {
                m_new = fmaxf(m_st[g], page_max);
                rescale = expf(m_st[g] - m_new);
            }

            const float w0 = valid0 ? expf(s0 - m_new) : 0.0f;
            const float w1 = valid1 ? expf(s1 - m_new) : 0.0f;
            const float page_l = dsa_warp_sum_f32(w0 + w1);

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

        /* 4. Accumulate V in V-rotated basis:
         *    - Full-page fast path (mask == ~0ULL): vectorized coalesced loads
         *    - Sparse-token path   (mask != ~0ULL): skip unselected tokens in DRAM via __ffsll
         */
        const uint8_t* vq = v_q_pool + head_base * 64u * (size_t)(HEAD_DIM >> 1);

        if (mask == ~0ULL) {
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
                /* HEAD_DIM == 256 (N_GROUPS == 2) */
                const uint16_t* vq16   = reinterpret_cast<const uint16_t*>(vq);
                const uint32_t* vrms32 = reinterpret_cast<const uint32_t*>(vrms);
                for (int t = 0; t < 64; ++t) {
                    const uint32_t vr_pair = __ldg(vrms32 + t);
                    const float vr0 = __half2float(__ushort_as_half((uint16_t)(vr_pair & 0xFFFFu)));
                    const float vr1 = __half2float(__ushort_as_half((uint16_t)(vr_pair >> 16)));
                    const uint16_t p0 = __ldg(vq16 + (t * 2 + 0) * 32 + lane);
                    const uint16_t p1 = __ldg(vq16 + (t * 2 + 1) * 32 + lane);
                    const float2 v0_01 = s_lut256[p0 & 0xFFu];
                    const float2 v0_23 = s_lut256[p0 >> 8];
                    const float2 v1_01 = s_lut256[p1 & 0xFFu];
                    const float2 v1_23 = s_lut256[p1 >> 8];
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (g < g_count) {
                            const float wt = w_scratch.w[g][t];
                            const float w0 = wt * vr0;
                            const float w1 = wt * vr1;
                            o_st[g][0] = fmaf(w0, v0_01.x, o_st[g][0]);
                            o_st[g][1] = fmaf(w0, v0_01.y, o_st[g][1]);
                            o_st[g][2] = fmaf(w0, v0_23.x, o_st[g][2]);
                            o_st[g][3] = fmaf(w0, v0_23.y, o_st[g][3]);
                            o_st[g][4] = fmaf(w1, v1_01.x, o_st[g][4]);
                            o_st[g][5] = fmaf(w1, v1_01.y, o_st[g][5]);
                            o_st[g][6] = fmaf(w1, v1_23.x, o_st[g][6]);
                            o_st[g][7] = fmaf(w1, v1_23.y, o_st[g][7]);
                        }
                    }
                }
            }
        } else {
            /* Sparse-token V accumulation: read DRAM ONLY for set bits in mask (warp-uniform!) */
            uint64_t m = mask;
            if constexpr (HEAD_DIM == 64) {
                while (m != 0ULL) {
                    const int t = __ffsll(static_cast<long long>(m)) - 1;
                    m &= (m - 1ULL);
                    const float2 v01 = s_lut256[__ldg(vq + t * 32 + lane)];
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (g < g_count) {
                            const float wr = w_scratch.w[g][t];
                            o_st[g][0] = fmaf(wr, v01.x, o_st[g][0]);
                            o_st[g][1] = fmaf(wr, v01.y, o_st[g][1]);
                        }
                    }
                }
            } else if constexpr (HEAD_DIM == 128) {
                const uint16_t* vq16 = reinterpret_cast<const uint16_t*>(vq);
                while (m != 0ULL) {
                    const int t = __ffsll(static_cast<long long>(m)) - 1;
                    m &= (m - 1ULL);
                    const uint16_t p0 = __ldg(vq16 + t * 32 + lane);
                    const float2 v01 = s_lut256[p0 & 0xFFu];
                    const float2 v23 = s_lut256[p0 >> 8];
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (g < g_count) {
                            const float wr = w_scratch.w[g][t];
                            o_st[g][0] = fmaf(wr, v01.x, o_st[g][0]);
                            o_st[g][1] = fmaf(wr, v01.y, o_st[g][1]);
                            o_st[g][2] = fmaf(wr, v23.x, o_st[g][2]);
                            o_st[g][3] = fmaf(wr, v23.y, o_st[g][3]);
                        }
                    }
                }
            } else {
                /* HEAD_DIM == 256 (N_GROUPS == 2) */
                const uint16_t* vq16   = reinterpret_cast<const uint16_t*>(vq);
                const uint32_t* vrms32 = reinterpret_cast<const uint32_t*>(vrms);
                while (m != 0ULL) {
                    const int t = __ffsll(static_cast<long long>(m)) - 1;
                    m &= (m - 1ULL);
                    const uint32_t vr_pair = __ldg(vrms32 + t);
                    const float vr0 = __half2float(__ushort_as_half((uint16_t)(vr_pair & 0xFFFFu)));
                    const float vr1 = __half2float(__ushort_as_half((uint16_t)(vr_pair >> 16)));
                    const uint16_t p0 = __ldg(vq16 + (t * 2 + 0) * 32 + lane);
                    const uint16_t p1 = __ldg(vq16 + (t * 2 + 1) * 32 + lane);
                    const float2 v0_01 = s_lut256[p0 & 0xFFu];
                    const float2 v0_23 = s_lut256[p0 >> 8];
                    const float2 v1_01 = s_lut256[p1 & 0xFFu];
                    const float2 v1_23 = s_lut256[p1 >> 8];
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (g < g_count) {
                            const float wt = w_scratch.w[g][t];
                            const float w0 = wt * vr0;
                            const float w1 = wt * vr1;
                            o_st[g][0] = fmaf(w0, v0_01.x, o_st[g][0]);
                            o_st[g][1] = fmaf(w0, v0_01.y, o_st[g][1]);
                            o_st[g][2] = fmaf(w0, v0_23.x, o_st[g][2]);
                            o_st[g][3] = fmaf(w0, v0_23.y, o_st[g][3]);
                            o_st[g][4] = fmaf(w1, v1_01.x, o_st[g][4]);
                            o_st[g][5] = fmaf(w1, v1_01.y, o_st[g][5]);
                            o_st[g][6] = fmaf(w1, v1_23.x, o_st[g][6]);
                            o_st[g][7] = fmaf(w1, v1_23.y, o_st[g][7]);
                        }
                    }
                }
            }
        }
        __syncwarp();
    }
}

template <typename T, int HEAD_DIM, int G_TILE>
__device__ __forceinline__ void dsa_sparse_decode_cta_impl(
    const T* __restrict__        q,
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    int32_t                      pool_num_pages,
    int32_t                      num_kv_heads,
    const int32_t* __restrict__  sparse_page_ids,
    const uint64_t* __restrict__ sparse_slot_masks,
    const int32_t* __restrict__  num_touched_pages,
    int32_t                      max_touched_pages,
    const T* __restrict__        k_tail,
    const T* __restrict__        v_tail,
    const int32_t* __restrict__  num_tail_tokens,
    int32_t                      max_tail,
    const int32_t* __restrict__  tail_slot_ids,
    const int32_t* __restrict__  num_tail_selected,
    int32_t                      max_tail_selected,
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

    const int warp_id = (int)(threadIdx.x >> 5);
    const int lane    = (int)(threadIdx.x & 31);

    __shared__ float2 s_lut256[256];
    __shared__ float  s_q[G_TILE][HEAD_DIM];
    __shared__ union {
        DsaWarpScratch<HEAD_DIM, G_TILE> warp[DSA_NUM_WARPS];
        float red_o[DSA_NUM_WARPS][HEAD_DIM];
    } s_work;
    __shared__ float s_red_m[DSA_NUM_WARPS][G_TILE];
    __shared__ float s_red_l[DSA_NUM_WARPS][G_TILE];

    /* Populate 256-entry exact FP32 pair LUT */
    for (int b_idx = (int)threadIdx.x; b_idx < 256; b_idx += (int)blockDim.x) {
        s_lut256[b_idx] = make_float2(
            dsa_lm4_centroid((uint32_t)(b_idx & 0x0F)),
            dsa_lm4_centroid((uint32_t)(b_idx >> 4))
        );
    }

    /* Load Q tile into SMEM */
    for (int idx = (int)threadIdx.x; idx < g_count * HEAD_DIM; idx += (int)blockDim.x) {
        const int g = idx / HEAD_DIM;
        const int d = idx % HEAD_DIM;
        const int32_t q_h = kv_h * gqa_ratio + g_base + g;
        s_q[g][d] = dsa_load_f32<T>(q + ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)HEAD_DIM + d);
    }
    __syncthreads();

    /* Balanced Split-KV page range for this split */
    int32_t n_pages = 0;
    if (max_touched_pages > 0 && sparse_page_ids != nullptr) {
        n_pages = (num_touched_pages != nullptr) ? num_touched_pages[b] : max_touched_pages;
        if (n_pages < 0) n_pages = 0;
        if (n_pages > max_touched_pages) n_pages = max_touched_pages;
    }

    const int32_t base_p  = n_pages / num_splits;
    const int32_t rem_p   = n_pages % num_splits;
    const int32_t p_start = split_idx * base_p + ((split_idx < rem_p) ? split_idx : rem_p);
    const int32_t p_end   = p_start + base_p + ((split_idx < rem_p) ? 1 : 0);

    /* Unquantized tail handled on split 0 */
    int32_t n_tail = 0;
    if (max_tail > 0 && split_idx == 0 && k_tail != nullptr && v_tail != nullptr && num_tail_tokens != nullptr) {
        n_tail = num_tail_tokens[b];
        if (n_tail < 0) n_tail = 0;
        if (n_tail > max_tail) n_tail = max_tail;
    }

    const int32_t* tail_slots_seq = nullptr;
    int32_t n_tail_sel = n_tail;
    if (n_tail > 0 && tail_slot_ids != nullptr && max_tail_selected > 0) {
        tail_slots_seq = tail_slot_ids + (size_t)b * (size_t)max_tail_selected;
        n_tail_sel = (num_tail_selected != nullptr) ? num_tail_selected[b] : max_tail_selected;
        if (n_tail_sel < 0) n_tail_sel = 0;
        if (n_tail_sel > max_tail_selected) n_tail_sel = max_tail_selected;
    }

    const int32_t*  page_ids_seq   = (p_start < p_end) ? (sparse_page_ids + (size_t)b * (size_t)max_touched_pages) : nullptr;
    const uint64_t* slot_masks_seq = (p_start < p_end && sparse_slot_masks != nullptr)
        ? (sparse_slot_masks + (size_t)b * (size_t)max_touched_pages)
        : nullptr;
    const T* k_tail_seq = (n_tail > 0 && n_tail_sel > 0)
        ? (k_tail + (size_t)b * (size_t)max_tail * (size_t)num_kv_heads * (size_t)HEAD_DIM)
        : nullptr;
    const T* v_tail_seq = (n_tail > 0 && n_tail_sel > 0)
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

    /* Basis-consistent ordering:
     *   - v_skip_unrot == 1: tail -> R_v fwd -> sealed sparse pages (V-rotated basis)
     *   - v_skip_unrot == 0: sealed sparse pages -> R_v^T inv -> tail (standard basis)
     */
    if (v_skip_unrot != 0 && k_tail_seq != nullptr) {
        dsa_process_tail_tokens<T, HEAD_DIM, G_TILE>(
            k_tail_seq, v_tail_seq, n_tail, tail_slots_seq, n_tail_sel,
            kv_h, num_kv_heads, g_count, sm_scale, s_q, m_st, l_st, o_st, warp_id, lane
        );
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            if (g < g_count && l_st[g] > 0.0f) {
                dsa_apply_v_transform_warp<HEAD_DIM>(o_st[g], true, lane);
            }
        }
    }

    if (page_ids_seq != nullptr) {
        dsa_process_sparse_pages<HEAD_DIM, G_TILE>(
            k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
            page_ids_seq, slot_masks_seq, p_start, p_end, pool_num_pages,
            kv_h, num_kv_heads, g_count, sm_scale, s_lut256, s_q,
            s_work.warp[warp_id], m_st, l_st, o_st, lane
        );
        if (v_skip_unrot == 0) {
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g < g_count && l_st[g] > 0.0f) {
                    dsa_apply_v_transform_warp<HEAD_DIM>(o_st[g], false, lane);
                }
            }
        }
    }

    if (v_skip_unrot == 0 && k_tail_seq != nullptr) {
        dsa_process_tail_tokens<T, HEAD_DIM, G_TILE>(
            k_tail_seq, v_tail_seq, n_tail, tail_slots_seq, n_tail_sel,
            kv_h, num_kv_heads, g_count, sm_scale, s_q, m_st, l_st, o_st, warp_id, lane
        );
    }

    /* Cross-warp merge (1 head at a time) */
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (g >= g_count) break;
        if (lane == 0) {
            s_red_m[warp_id][g] = m_st[g];
            s_red_l[warp_id][g] = l_st[g];
        }
    }

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (g >= g_count) break;
        __syncthreads();
        if constexpr (HEAD_DIM == 64) {
            s_work.red_o[warp_id][2 * lane + 0] = o_st[g][0];
            s_work.red_o[warp_id][2 * lane + 1] = o_st[g][1];
        } else {
            constexpr int N_GROUPS = HEAD_DIM / 128;
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                const int base = grp * 128 + 4 * lane;
                s_work.red_o[warp_id][base + 0] = o_st[g][grp * 4 + 0];
                s_work.red_o[warp_id][base + 1] = o_st[g][grp * 4 + 1];
                s_work.red_o[warp_id][base + 2] = o_st[g][grp * 4 + 2];
                s_work.red_o[warp_id][base + 3] = o_st[g][grp * 4 + 3];
            }
        }
        __syncthreads();

        for (int d = (int)threadIdx.x; d < HEAD_DIM; d += (int)blockDim.x) {
            float m_max = -3.402823466e+38f;
            bool any = false;
            #pragma unroll
            for (int w = 0; w < DSA_NUM_WARPS; ++w) {
                if (s_red_l[w][g] > 0.0f) {
                    m_max = any ? fmaxf(m_max, s_red_m[w][g]) : s_red_m[w][g];
                    any = true;
                }
            }

            float l_tot = 0.0f;
            float o_tot = 0.0f;
            if (any) {
                #pragma unroll
                for (int w = 0; w < DSA_NUM_WARPS; ++w) {
                    const float lw = s_red_l[w][g];
                    if (lw > 0.0f) {
                        const float alpha = expf(s_red_m[w][g] - m_max);
                        l_tot += lw * alpha;
                        o_tot = fmaf(s_work.red_o[w][d], alpha, o_tot);
                    }
                }
            }

            const int32_t q_h = kv_h * gqa_ratio + g_base + g;
            if (num_splits == 1) {
                const float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
                out[((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)HEAD_DIM + d] = dsa_from_f32<T>(val);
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

template <typename T, int HEAD_DIM, int G_TILE>
__global__ void s4x_kv_v1_dsa_sparse_decode_tmpl_kernel(
    const T* __restrict__        q,
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    int32_t                      pool_num_pages,
    int32_t                      num_kv_heads,
    const int32_t* __restrict__  sparse_page_ids,
    const uint64_t* __restrict__ sparse_slot_masks,
    const int32_t* __restrict__  num_touched_pages,
    int32_t                      max_touched_pages,
    const T* __restrict__        k_tail,
    const T* __restrict__        v_tail,
    const int32_t* __restrict__  num_tail_tokens,
    int32_t                      max_tail,
    const int32_t* __restrict__  tail_slot_ids,
    const int32_t* __restrict__  num_tail_selected,
    int32_t                      max_tail_selected,
    int32_t                      batch_size,
    int32_t                      num_q_heads,
    float                        sm_scale,
    int32_t                      v_skip_unrot,
    int32_t                      num_splits,
    T* __restrict__              out,
    float2* __restrict__         ws_ml,
    float* __restrict__          ws_o
) {
    dsa_sparse_decode_cta_impl<T, HEAD_DIM, G_TILE>(
        q, k_q_pool, k_mu_pool, k_rms_pool, v_q_pool, v_rms_pool,
        pool_num_pages, num_kv_heads,
        sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
        k_tail, v_tail, num_tail_tokens, max_tail,
        tail_slot_ids, num_tail_selected, max_tail_selected,
        batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits,
        out, ws_ml, ws_o
    );
}

/* ---------- Split-KV Stage 2 FP32 Log-Sum-Exp Combine ---------- */

template <typename T>
__device__ __forceinline__ void dsa_sparse_decode_reduce_impl(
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
            const float2 ml = ml_base[s];
            if (ml.y > 0.0f) {
                m_max = any ? fmaxf(m_max, ml.x) : ml.x;
                any = true;
            }
        }
        float l_tot = 0.0f;
        if (any) {
            for (int32_t s = 0; s < num_splits; ++s) {
                const float2 ml = ml_base[s];
                if (ml.y > 0.0f) {
                    const float a = expf(ml.x - m_max);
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
            const float a = s_alpha[s];
            if (a != 0.0f) {
                acc = fmaf(o_base[(size_t)s * (size_t)head_dim + d], a, acc);
            }
        }
        out[(size_t)bh * (size_t)head_dim + d] = dsa_from_f32<T>(acc * inv_l);
    }
}

/* ---------- Host Helpers ---------- */

static inline size_t dsa_align256(size_t n) {
    return (n + 255u) & ~(size_t)255u;
}

static inline bool dsa_is_valid_pool(const s4x_kv_v1_pool_t* pool) {
    if (!pool) return false;
    if (!pool->k_q || !pool->k_mu || !pool->k_rms || !pool->v_q || !pool->v_rms) return false;
    if (pool->num_pages <= 0 || pool->num_kv_heads <= 0) return false;
    if (pool->head_dim != 64 && pool->head_dim != 128 && pool->head_dim != 256) return false;
    if (pool->rot_v != s4x_kv_v1_rot_v_for_dim(pool->head_dim)) return false;
    return true;
}

static inline int32_t select_dsa_g_tile(int32_t head_dim, int32_t gqa_ratio) {
    (void)head_dim;
    if (gqa_ratio >= 8) return 8;
    if (gqa_ratio >= 4) return 4;
    if (gqa_ratio >= 2) return 2;
    return 1;
}

static inline size_t dsa_mask_scratch_bytes(
    int32_t batch_size,
    int32_t max_topk,
    int32_t eff_touched_pages
) {
    if (batch_size <= 0 || max_topk <= 0) return 0;
    const size_t b = (size_t)batch_size;
    const size_t p = (size_t)((eff_touched_pages > 0) ? eff_touched_pages : max_topk);
    const size_t k = (size_t)max_topk;
    return dsa_align256(b * p * sizeof(int32_t))
         + dsa_align256(b * p * sizeof(uint64_t))
         + dsa_align256(b * sizeof(int32_t))
         + dsa_align256(b * k * sizeof(int32_t))
         + dsa_align256(b * sizeof(int32_t));
}

static inline size_t dsa_split_scratch_bytes(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t num_splits
) {
    if (batch_size <= 0 || num_q_heads <= 0 || head_dim <= 0 || num_splits <= 1) return 0;
    const size_t slots = (size_t)batch_size * (size_t)num_q_heads * (size_t)num_splits;
    return dsa_align256(slots * sizeof(float2))
         + dsa_align256(slots * (size_t)head_dim * sizeof(float));
}


/* ============================================================================
 * 2b. sm_121 Blackwell 4-Warp Head-Partitioned Cooperative uint4 Sparse Decode
 *     - 4 warps (128 threads) share ONE coalesced uint4 cp.async DRAM pass over K & V
 *     - Supports MQA D=256 Hq=16 (G_PER_WARP=4 -> 16 heads/CTA, 1x KV read!)
 *     - Preserves exact masked softmax (-inf on unselected slots) + sparse V DRAM skip
 *     - 0 B stack frame, 0 B spill
 * ============================================================================ */
template <typename T, int HEAD_DIM, int G_PER_WARP>
__global__ void __launch_bounds__(128)
s4x_kv_v1_dsa_coop_sm121_kernel(
    const T* __restrict__        q,
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    int32_t                      pool_num_pages,
    int32_t                      num_kv_heads,
    const int32_t* __restrict__  sparse_page_ids,
    const uint64_t* __restrict__ sparse_slot_masks,
    const int32_t* __restrict__  num_touched_pages,
    int32_t                      max_touched_pages,
    const T* __restrict__        k_tail,
    const T* __restrict__        v_tail,
    const int32_t* __restrict__  num_tail_tokens,
    int32_t                      max_tail,
    const int32_t* __restrict__  tail_slot_ids,
    const int32_t* __restrict__  num_tail_selected,
    int32_t                      max_tail_selected,
    int32_t                      batch_size,
    int32_t                      num_q_heads,
    float                        sm_scale,
    int32_t                      v_skip_unrot,
    int32_t                      num_splits,
    T* __restrict__              out,
    float2* __restrict__         ws_ml,
    float* __restrict__          ws_o
) {
    static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "coop DSA supports D=128 or D=256");
    constexpr int G_CTA      = 4 * G_PER_WARP;
    constexpr int ROT_V      = 128;
    constexpr int N_GROUPS   = HEAD_DIM / ROT_V;
    constexpr int ELEMS      = HEAD_DIM / 32;
    constexpr int PAGE_BYTES = HEAD_DIM * 32;
    constexpr int PAGE_U4    = PAGE_BYTES / 16;
    const float neg_inf      = -__int_as_float(0x7f800000);

    const int32_t split_idx = (int32_t)blockIdx.x;
    const int32_t b         = (int32_t)blockIdx.z;
    if (b >= batch_size || split_idx >= num_splits) return;

    const int32_t gqa_ratio      = num_q_heads / num_kv_heads;
    const int32_t q_tiles_per_kv = (gqa_ratio + G_CTA - 1) / G_CTA;
    const int32_t kv_h           = (int32_t)blockIdx.y / q_tiles_per_kv;
    const int32_t q_tile         = (int32_t)blockIdx.y % q_tiles_per_kv;
    if (kv_h >= num_kv_heads) return;

    const int tid     = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int32_t g_cta_base  = q_tile * G_CTA;
    const int32_t g_warp_base = g_cta_base + warp_id * G_PER_WARP;
    const int32_t g_warp_cnt  = max(0, min(G_PER_WARP, gqa_ratio - g_warp_base));

    __shared__ alignas(16) float2  s_lut256[256];
    __shared__ alignas(16) float   s_q[4][G_PER_WARP][HEAD_DIM];
    __shared__ alignas(16) uint8_t s_buf[2][PAGE_BYTES];
    __shared__ alignas(16) float   s_kmu[HEAD_DIM];
    __shared__ alignas(16) float   s_krms[HEAD_DIM];
    __shared__ alignas(16) float   s_vrms[64 * N_GROUPS];
    __shared__ alignas(16) float   s_w[4][G_PER_WARP][64];

    for (int i = tid; i < 256; i += 128) {
        s_lut256[i] = make_float2(
            dsa_lm4_centroid((uint32_t)(i & 0x0F)),
            dsa_lm4_centroid((uint32_t)(i >> 4))
        );
    }

    const int32_t g_cta_cnt = max(0, min(G_CTA, gqa_ratio - g_cta_base));
    for (int idx = tid; idx < g_cta_cnt * HEAD_DIM; idx += 128) {
        int gc = idx / HEAD_DIM;
        int d  = idx % HEAD_DIM;
        int w  = gc / G_PER_WARP;
        int gl = gc % G_PER_WARP;
        int32_t q_h = kv_h * gqa_ratio + g_cta_base + gc;
        s_q[w][gl][d] = dsa_load_f32<T>(q + ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)HEAD_DIM + d);
    }
    __syncthreads();

    int32_t n_pages = 0;
    if (max_touched_pages > 0 && sparse_page_ids != nullptr) {
        n_pages = (num_touched_pages != nullptr) ? num_touched_pages[b] : max_touched_pages;
        if (n_pages < 0) n_pages = 0;
        if (n_pages > max_touched_pages) n_pages = max_touched_pages;
    }

    const int32_t base_p = n_pages / num_splits;
    const int32_t rem_p  = n_pages % num_splits;
    const int32_t p_start = split_idx * base_p + ((split_idx < rem_p) ? split_idx : rem_p);
    const int32_t p_end   = p_start + base_p + ((split_idx < rem_p) ? 1 : 0);

    int32_t n_tail = (max_tail > 0 && split_idx == 0 && num_tail_tokens != nullptr) ? num_tail_tokens[b] : 0;
    if (n_tail < 0) n_tail = 0;
    if (n_tail > max_tail) n_tail = max_tail;

    const int32_t* tail_slots_seq = nullptr;
    int32_t n_tail_sel = 0;
    if (n_tail > 0 && tail_slot_ids != nullptr && max_tail_selected > 0) {
        tail_slots_seq = tail_slot_ids + (size_t)b * (size_t)max_tail_selected;
        n_tail_sel = (num_tail_selected != nullptr) ? num_tail_selected[b] : max_tail_selected;
        if (n_tail_sel < 0) n_tail_sel = 0;
        if (n_tail_sel > max_tail_selected) n_tail_sel = max_tail_selected;
    }

    const int32_t* page_ids_seq = (n_pages > 0)
        ? (sparse_page_ids + (size_t)b * (size_t)max_touched_pages) : nullptr;
    const uint64_t* slot_masks_seq = (n_pages > 0 && sparse_slot_masks != nullptr)
        ? (sparse_slot_masks + (size_t)b * (size_t)max_touched_pages) : nullptr;
    const T* k_tail_seq = (n_tail > 0 && k_tail != nullptr)
        ? (k_tail + (size_t)b * (size_t)max_tail * (size_t)num_kv_heads * (size_t)HEAD_DIM) : nullptr;
    const T* v_tail_seq = (n_tail > 0 && v_tail != nullptr)
        ? (v_tail + (size_t)b * (size_t)max_tail * (size_t)num_kv_heads * (size_t)HEAD_DIM) : nullptr;

    float m_st[G_PER_WARP];
    float l_st[G_PER_WARP];
    float o_st[G_PER_WARP][ELEMS];
    #pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
        m_st[g] = -3.402823466e+38f;
        l_st[g] = 0.0f;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) o_st[g][e] = 0.0f;
    }

    auto run_tail = [&]() {
        if (g_warp_cnt <= 0 || n_tail <= 0 || !k_tail_seq || !v_tail_seq) return;
        const size_t tok_stride = (size_t)num_kv_heads * (size_t)HEAD_DIM;
        const int32_t count = (tail_slots_seq != nullptr) ? n_tail_sel : n_tail;
        for (int32_t idx = 0; idx < count; ++idx) {
            const int32_t slot = (tail_slots_seq != nullptr) ? __ldg(tail_slots_seq + idx) : idx;
            if (slot < 0 || slot >= n_tail) continue;
            const T* kt_row = k_tail_seq + (size_t)slot * tok_stride + (size_t)kv_h * (size_t)HEAD_DIM;
            const T* vt_row = v_tail_seq + (size_t)slot * tok_stride + (size_t)kv_h * (size_t)HEAD_DIM;
            float k_reg[ELEMS], v_reg[ELEMS];
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                uint2 kr = __ldg(reinterpret_cast<const uint2*>(kt_row + grp * 128) + lane);
                const T* ke = reinterpret_cast<const T*>(&kr);
                k_reg[grp * 4 + 0] = dsa_to_f32<T>(ke[0]);
                k_reg[grp * 4 + 1] = dsa_to_f32<T>(ke[1]);
                k_reg[grp * 4 + 2] = dsa_to_f32<T>(ke[2]);
                k_reg[grp * 4 + 3] = dsa_to_f32<T>(ke[3]);

                uint2 vr = __ldg(reinterpret_cast<const uint2*>(vt_row + grp * 128) + lane);
                const T* ve = reinterpret_cast<const T*>(&vr);
                v_reg[grp * 4 + 0] = dsa_to_f32<T>(ve[0]);
                v_reg[grp * 4 + 1] = dsa_to_f32<T>(ve[1]);
                v_reg[grp * 4 + 2] = dsa_to_f32<T>(ve[2]);
                v_reg[grp * 4 + 3] = dsa_to_f32<T>(ve[3]);
            }
            #pragma unroll
            for (int g = 0; g < G_PER_WARP; ++g) {
                if (g >= g_warp_cnt) break;
                float dot = 0.0f;
                #pragma unroll
                for (int grp = 0; grp < N_GROUPS; ++grp) {
                    int base = grp * 128 + 4 * lane;
                    dot = fmaf(s_q[warp_id][g][base + 0], k_reg[grp * 4 + 0], dot);
                    dot = fmaf(s_q[warp_id][g][base + 1], k_reg[grp * 4 + 1], dot);
                    dot = fmaf(s_q[warp_id][g][base + 2], k_reg[grp * 4 + 2], dot);
                    dot = fmaf(s_q[warp_id][g][base + 3], k_reg[grp * 4 + 3], dot);
                }
                float sc = dsa_warp_sum_f32(dot) * sm_scale;
                float m_new, rescale, w;
                if (l_st[g] == 0.0f) { m_new = sc; rescale = 0.0f; w = 1.0f; }
                else { m_new = fmaxf(m_st[g], sc); rescale = expf(m_st[g] - m_new); w = expf(sc - m_new); }
                l_st[g] = l_st[g] * rescale + w;
                m_st[g] = m_new;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) o_st[g][e] = fmaf(w, v_reg[e], o_st[g][e] * rescale);
            }
        }
    };

    if (v_skip_unrot != 0 && n_tail > 0) {
        run_tail();
        #pragma unroll
        for (int g = 0; g < G_PER_WARP; ++g) {
            if (g < g_warp_cnt && l_st[g] > 0.0f) dsa_apply_v_transform_warp<HEAD_DIM>(o_st[g], true, lane);
        }
    }

    auto issue_page_buf = [&](int stage, const uint8_t* gptr) {
        #pragma unroll
        for (int i = tid; i < PAGE_U4; i += 128) {
            dsa_cp_async_cg_16(s_buf[stage] + i * 16, gptr + i * 16);
        }
        dsa_cp_async_commit();
    };

    if (p_start < p_end && page_ids_seq != nullptr) {
        // Prefetch k_q for p_start into s_buf[0]
        {
            int32_t pid0 = __ldg(page_ids_seq + p_start);
            uint64_t m0 = (slot_masks_seq != nullptr) ? __ldg(slot_masks_seq + p_start) : ~0ULL;
            if (pid0 >= 0 && pid0 < pool_num_pages && m0 != 0ULL) {
                size_t hb0 = (size_t)pid0 * (size_t)num_kv_heads + (size_t)kv_h;
                issue_page_buf(0, k_q_pool + hb0 * (size_t)PAGE_BYTES);
            } else {
                dsa_cp_async_commit();
            }
        }

        for (int32_t pi = p_start; pi < p_end; ++pi) {
            const int32_t pid = __ldg(page_ids_seq + pi);
            const uint64_t mask = (slot_masks_seq != nullptr) ? __ldg(slot_masks_seq + pi) : ~0ULL;
            const bool valid = (pid >= 0 && pid < pool_num_pages && mask != 0ULL);
            const size_t head_base = valid ? ((size_t)pid * (size_t)num_kv_heads + (size_t)kv_h) : 0;
            const bool dense_v = valid && (mask == ~0ULL || __popcll(static_cast<long long>(mask)) >= 32);

            dsa_cp_async_wait<0>();
            __syncthreads();

            // Overlap dense V load into s_buf[1] while we compute K!
            if (dense_v) {
                issue_page_buf(1, v_q_pool + head_base * (size_t)PAGE_BYTES);
            } else {
                dsa_cp_async_commit();
            }

            if (valid) {
                const uint16_t* kmu  = k_mu_pool  + head_base * (size_t)HEAD_DIM;
                const uint16_t* krms = k_rms_pool + head_base * (size_t)HEAD_DIM;
                const uint16_t* vrms = v_rms_pool + head_base * 64u * (size_t)N_GROUPS;
                #pragma unroll
                for (int d = tid; d < HEAD_DIM; d += 128) {
                    s_kmu[d]  = __half2float(__ushort_as_half(__ldg(kmu + d)));
                    s_krms[d] = __half2float(__ushort_as_half(__ldg(krms + d)));
                }
                if constexpr (N_GROUPS == 1) {
                    if (tid < 64) s_vrms[tid] = __half2float(__ushort_as_half(__ldg(vrms + tid)));
                } else {
                    s_vrms[tid] = __half2float(__ushort_as_half(__ldg(vrms + tid)));
                }
            }
            __syncthreads();

            if (valid && g_warp_cnt > 0) {
                float bias_part[G_PER_WARP];
                #pragma unroll
                for (int g = 0; g < G_PER_WARP; ++g) bias_part[g] = 0.0f;
                #pragma unroll
                for (int d0 = 0; d0 < HEAD_DIM; d0 += 32) {
                    int d = d0 + lane;
                    float mu_f = s_kmu[d];
                    #pragma unroll
                    for (int g = 0; g < G_PER_WARP; ++g) {
                        if (g < g_warp_cnt) bias_part[g] = fmaf(s_q[warp_id][g][d], mu_f, bias_part[g]);
                    }
                }
                float bias[G_PER_WARP];
                #pragma unroll
                for (int g = 0; g < G_PER_WARP; ++g) bias[g] = (g < g_warp_cnt) ? dsa_warp_sum_f32(bias_part[g]) : 0.0f;

                float acc0[G_PER_WARP], acc1[G_PER_WARP];
                #pragma unroll
                for (int g = 0; g < G_PER_WARP; ++g) { acc0[g] = 0.0f; acc1[g] = 0.0f; }

                const uint8_t* s_kq = s_buf[0];
                for (int d4 = 0; d4 < HEAD_DIM / 4; ++d4) {
                    const int d = d4 * 4;
                    const float4 kr4 = reinterpret_cast<const float4*>(s_krms)[d4];
                    const float2 c0 = s_lut256[s_kq[(d + 0) * 32 + lane]];
                    const float2 c1 = s_lut256[s_kq[(d + 1) * 32 + lane]];
                    const float2 c2 = s_lut256[s_kq[(d + 2) * 32 + lane]];
                    const float2 c3 = s_lut256[s_kq[(d + 3) * 32 + lane]];
                    #pragma unroll
                    for (int g = 0; g < G_PER_WARP; ++g) {
                        if (g < g_warp_cnt) {
                            const float4 q4 = reinterpret_cast<const float4*>(s_q[warp_id][g])[d4];
                            const float qr0 = q4.x * kr4.x;
                            const float qr1 = q4.y * kr4.y;
                            const float qr2 = q4.z * kr4.z;
                            const float qr3 = q4.w * kr4.w;
                            acc0[g] = fmaf(qr0, c0.x, acc0[g]); acc1[g] = fmaf(qr0, c0.y, acc1[g]);
                            acc0[g] = fmaf(qr1, c1.x, acc0[g]); acc1[g] = fmaf(qr1, c1.y, acc1[g]);
                            acc0[g] = fmaf(qr2, c2.x, acc0[g]); acc1[g] = fmaf(qr2, c2.y, acc1[g]);
                            acc0[g] = fmaf(qr3, c3.x, acc0[g]); acc1[g] = fmaf(qr3, c3.y, acc1[g]);
                        }
                    }
                }

                float vr0_g0 = 1.0f, vr1_g0 = 1.0f;
                if constexpr (N_GROUPS == 1) {
                    vr0_g0 = s_vrms[2 * lane + 0];
                    vr1_g0 = s_vrms[2 * lane + 1];
                }
                const bool valid0 = ((mask >> (2 * lane + 0)) & 1ULL) != 0ULL;
                const bool valid1 = ((mask >> (2 * lane + 1)) & 1ULL) != 0ULL;

                #pragma unroll
                for (int g = 0; g < G_PER_WARP; ++g) {
                    if (g >= g_warp_cnt) break;
                    dsa_rht64_inv_warp(acc0[g], acc1[g], S4X_KV_V1_SIGN_K64, lane);
                    const float s0 = valid0 ? ((acc0[g] + bias[g]) * sm_scale) : neg_inf;
                    const float s1 = valid1 ? ((acc1[g] + bias[g]) * sm_scale) : neg_inf;
                    const float page_max = dsa_warp_max_f32(fmaxf(s0, s1));
                    float m_new, rescale;
                    if (l_st[g] == 0.0f) { m_new = page_max; rescale = 0.0f; }
                    else { m_new = fmaxf(m_st[g], page_max); rescale = expf(m_st[g] - m_new); }
                    const float w0 = valid0 ? expf(s0 - m_new) : 0.0f;
                    const float w1 = valid1 ? expf(s1 - m_new) : 0.0f;
                    const float page_l = dsa_warp_sum_f32(w0 + w1);
                    l_st[g] = l_st[g] * rescale + page_l;
                    m_st[g] = m_new;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) o_st[g][e] *= rescale;
                    if constexpr (N_GROUPS == 1) {
                        s_w[warp_id][g][2 * lane + 0] = w0 * vr0_g0;
                        s_w[warp_id][g][2 * lane + 1] = w1 * vr1_g0;
                    } else {
                        s_w[warp_id][g][2 * lane + 0] = w0;
                        s_w[warp_id][g][2 * lane + 1] = w1;
                    }
                }
            }

            dsa_cp_async_wait<0>();
            __syncthreads();

            // Overlap NEXT page K load into s_buf[0] while we compute V!
            if (pi + 1 < p_end) {
                int32_t pid_n = __ldg(page_ids_seq + pi + 1);
                uint64_t mn = (slot_masks_seq != nullptr) ? __ldg(slot_masks_seq + pi + 1) : ~0ULL;
                if (pid_n >= 0 && pid_n < pool_num_pages && mn != 0ULL) {
                    size_t hb_n = (size_t)pid_n * (size_t)num_kv_heads + (size_t)kv_h;
                    issue_page_buf(0, k_q_pool + hb_n * (size_t)PAGE_BYTES);
                } else {
                    dsa_cp_async_commit();
                }
            }

            if (valid && g_warp_cnt > 0) {
                if (dense_v) {
                    const uint16_t* s_vq16 = reinterpret_cast<const uint16_t*>(s_buf[1]);
                    if constexpr (HEAD_DIM == 128) {
                        for (int t2 = 0; t2 < 32; ++t2) {
                            const int t = t2 * 2;
                            const uint16_t p0 = s_vq16[(t + 0) * 32 + lane];
                            const uint16_t p1 = s_vq16[(t + 1) * 32 + lane];
                            const float2 a01 = s_lut256[p0 & 0xFFu];
                            const float2 a23 = s_lut256[p0 >> 8];
                            const float2 b01 = s_lut256[p1 & 0xFFu];
                            const float2 b23 = s_lut256[p1 >> 8];
                            #pragma unroll
                            for (int g = 0; g < G_PER_WARP; ++g) {
                                if (g < g_warp_cnt) {
                                    const float2 w2 = reinterpret_cast<const float2*>(s_w[warp_id][g])[t2];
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
                        const float2* s_vr2 = reinterpret_cast<const float2*>(s_vrms);
                        for (int t = 0; t < 64; ++t) {
                            const float2 vr = s_vr2[t];
                            const uint16_t p0 = s_vq16[(t * 2 + 0) * 32 + lane];
                            const uint16_t p1 = s_vq16[(t * 2 + 1) * 32 + lane];
                            const float2 v0_01 = s_lut256[p0 & 0xFFu];
                            const float2 v0_23 = s_lut256[p0 >> 8];
                            const float2 v1_01 = s_lut256[p1 & 0xFFu];
                            const float2 v1_23 = s_lut256[p1 >> 8];
                            #pragma unroll
                            for (int g = 0; g < G_PER_WARP; ++g) {
                                if (g < g_warp_cnt) {
                                    const float wt = s_w[warp_id][g][t];
                                    const float w0 = wt * vr.x;
                                    const float w1 = wt * vr.y;
                                    o_st[g][0] = fmaf(w0, v0_01.x, o_st[g][0]);
                                    o_st[g][1] = fmaf(w0, v0_01.y, o_st[g][1]);
                                    o_st[g][2] = fmaf(w0, v0_23.x, o_st[g][2]);
                                    o_st[g][3] = fmaf(w0, v0_23.y, o_st[g][3]);
                                    o_st[g][4] = fmaf(w1, v1_01.x, o_st[g][4]);
                                    o_st[g][5] = fmaf(w1, v1_01.y, o_st[g][5]);
                                    o_st[g][6] = fmaf(w1, v1_23.x, o_st[g][6]);
                                    o_st[g][7] = fmaf(w1, v1_23.y, o_st[g][7]);
                                }
                            }
                        }
                    }
                } else {
                    // Sparse V DRAM skip: read ONLY set bits in mask (cached in L1/L2 across 4 warps!)
                    const uint16_t* vq16 = reinterpret_cast<const uint16_t*>(v_q_pool + head_base * (size_t)PAGE_BYTES);
                    uint64_t m = mask;
                    if constexpr (HEAD_DIM == 128) {
                        while (m != 0ULL) {
                            const int t = __ffsll(static_cast<long long>(m)) - 1;
                            m &= (m - 1ULL);
                            const uint16_t p0 = __ldg(vq16 + t * 32 + lane);
                            const float2 v01 = s_lut256[p0 & 0xFFu];
                            const float2 v23 = s_lut256[p0 >> 8];
                            #pragma unroll
                            for (int g = 0; g < G_PER_WARP; ++g) {
                                if (g < g_warp_cnt) {
                                    const float wr = s_w[warp_id][g][t];
                                    o_st[g][0] = fmaf(wr, v01.x, o_st[g][0]);
                                    o_st[g][1] = fmaf(wr, v01.y, o_st[g][1]);
                                    o_st[g][2] = fmaf(wr, v23.x, o_st[g][2]);
                                    o_st[g][3] = fmaf(wr, v23.y, o_st[g][3]);
                                }
                            }
                        }
                    } else {
                        const float2* s_vr2 = reinterpret_cast<const float2*>(s_vrms);
                        while (m != 0ULL) {
                            const int t = __ffsll(static_cast<long long>(m)) - 1;
                            m &= (m - 1ULL);
                            const float2 vr = s_vr2[t];
                            const uint16_t p0 = __ldg(vq16 + (t * 2 + 0) * 32 + lane);
                            const uint16_t p1 = __ldg(vq16 + (t * 2 + 1) * 32 + lane);
                            const float2 v0_01 = s_lut256[p0 & 0xFFu];
                            const float2 v0_23 = s_lut256[p0 >> 8];
                            const float2 v1_01 = s_lut256[p1 & 0xFFu];
                            const float2 v1_23 = s_lut256[p1 >> 8];
                            #pragma unroll
                            for (int g = 0; g < G_PER_WARP; ++g) {
                                if (g < g_warp_cnt) {
                                    const float wt = s_w[warp_id][g][t];
                                    const float w0 = wt * vr.x;
                                    const float w1 = wt * vr.y;
                                    o_st[g][0] = fmaf(w0, v0_01.x, o_st[g][0]);
                                    o_st[g][1] = fmaf(w0, v0_01.y, o_st[g][1]);
                                    o_st[g][2] = fmaf(w0, v0_23.x, o_st[g][2]);
                                    o_st[g][3] = fmaf(w0, v0_23.y, o_st[g][3]);
                                    o_st[g][4] = fmaf(w1, v1_01.x, o_st[g][4]);
                                    o_st[g][5] = fmaf(w1, v1_01.y, o_st[g][5]);
                                    o_st[g][6] = fmaf(w1, v1_23.x, o_st[g][6]);
                                    o_st[g][7] = fmaf(w1, v1_23.y, o_st[g][7]);
                                }
                            }
                        }
                    }
                }
            }
        }

        if (v_skip_unrot == 0 && g_warp_cnt > 0) {
            #pragma unroll
            for (int g = 0; g < G_PER_WARP; ++g) {
                if (g < g_warp_cnt && l_st[g] > 0.0f) dsa_apply_v_transform_warp<HEAD_DIM>(o_st[g], false, lane);
            }
        }
    }

    if (v_skip_unrot == 0 && n_tail > 0) {
        run_tail();
    }

    #pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
        if (g >= g_warp_cnt) break;
        const int32_t q_h = kv_h * gqa_ratio + g_warp_base + g;
        if (num_splits == 1) {
            float inv_l = (l_st[g] > 0.0f) ? (1.0f / l_st[g]) : 0.0f;
            T* dst = out + ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)HEAD_DIM;
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                int base = grp * 128 + 4 * lane;
                dst[base + 0] = dsa_from_f32<T>(o_st[g][grp * 4 + 0] * inv_l);
                dst[base + 1] = dsa_from_f32<T>(o_st[g][grp * 4 + 1] * inv_l);
                dst[base + 2] = dsa_from_f32<T>(o_st[g][grp * 4 + 2] * inv_l);
                dst[base + 3] = dsa_from_f32<T>(o_st[g][grp * 4 + 3] * inv_l);
            }
        } else {
            const size_t slot = ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)num_splits + (size_t)split_idx;
            float* dst = ws_o + slot * (size_t)HEAD_DIM;
            #pragma unroll
            for (int grp = 0; grp < N_GROUPS; ++grp) {
                int base = grp * 128 + 4 * lane;
                *reinterpret_cast<float4*>(dst + base) = make_float4(
                    o_st[g][grp * 4 + 0], o_st[g][grp * 4 + 1],
                    o_st[g][grp * 4 + 2], o_st[g][grp * 4 + 3]
                );
            }
            if (lane == 0) ws_ml[slot] = make_float2(m_st[g], l_st[g]);
        }
    }
}


/* ============================================================================
 * 2c. sm_121 Blackwell FP16 Tensor Core DSA MQA D=256 (16 Q-heads/CTA) Kernel
 *     - Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for BOTH K and V!
 *     - Exact masked softmax (-inf on unselected bits) + sparse V skip when sparse
 *     - 4 warps (128 threads), 1x KV read across all 16 Q heads, 30 KiB SMEM, 0 B spill
 * ============================================================================ */
template <typename T>
__global__ void __launch_bounds__(128)
s4x_kv_v1_dsa_tc_mqa256_sm121_kernel(
    const T* __restrict__        q,
    const uint8_t* __restrict__  k_q_pool,
    const uint16_t* __restrict__ k_mu_pool,
    const uint16_t* __restrict__ k_rms_pool,
    const uint8_t* __restrict__  v_q_pool,
    const uint16_t* __restrict__ v_rms_pool,
    int32_t                      pool_num_pages,
    int32_t                      num_kv_heads,
    const int32_t* __restrict__  sparse_page_ids,
    const uint64_t* __restrict__ sparse_slot_masks,
    const int32_t* __restrict__  num_touched_pages,
    int32_t                      max_touched_pages,
    const T* __restrict__        k_tail,
    const T* __restrict__        v_tail,
    const int32_t* __restrict__  num_tail_tokens,
    int32_t                      max_tail,
    const int32_t* __restrict__  tail_slot_ids,
    const int32_t* __restrict__  num_tail_selected,
    int32_t                      max_tail_selected,
    int32_t                      batch_size,
    int32_t                      num_q_heads,
    float                        sm_scale,
    int32_t                      v_skip_unrot,
    int32_t                      num_splits,
    T* __restrict__              out,
    float2* __restrict__         ws_ml,
    float* __restrict__          ws_o
) {
    constexpr int PAGE_BYTES = 8192;
    constexpr int PAGE_U4    = 512;
    const float neg_inf      = -__int_as_float(0x7f800000);

    const int32_t split_idx = (int32_t)blockIdx.x;
    const int32_t b         = (int32_t)blockIdx.z;
    if (b >= batch_size || split_idx >= num_splits) return;

    const int32_t gqa_ratio      = num_q_heads / num_kv_heads;
    const int32_t q_tiles_per_kv = gqa_ratio / 16;
    const int32_t kv_h           = (int32_t)blockIdx.y / q_tiles_per_kv;
    const int32_t q_tile         = (int32_t)blockIdx.y % q_tiles_per_kv;
    if (kv_h >= num_kv_heads) return;

    const int tid     = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g_id    = lane >> 2;
    const int t_in    = lane & 3;
    const int32_t g_cta_base = q_tile * 16;

    const uint32_t lut_h = (uint32_t)__half_as_ushort(__float2half_rn(dsa_lm4_centroid((uint32_t)(lane & 15))));

    __shared__ alignas(16) __half   s_q16[16][256];
    __shared__ alignas(16) union {
        uint8_t buf[2][8192];
        float   o_epi[16][256];
    } s_kv;
    __shared__ alignas(16) union {
        float  scores[16][64];
        __half w16[2][16][64];
    } s_sw;
    __shared__ alignas(16) uint16_t s_kmu_h[2][256];
    __shared__ alignas(16) uint16_t s_krms_h[2][256];
    __shared__ alignas(16) uint16_t s_vrms_h[2][128];
    __shared__ alignas(16) float    s_bias[16];
    __shared__ alignas(16) float    s_rescale[16];

    for (int idx = tid; idx < 16 * 256; idx += 128) {
        int h = idx >> 8;
        int d = idx & 255;
        int32_t q_h = kv_h * gqa_ratio + g_cta_base + h;
        float qf = dsa_load_f32<T>(q + ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * 256u + d);
        s_q16[h][d] = __float2half_rn(qf);
    }
    __syncthreads();

    int32_t n_pages = 0;
    if (max_touched_pages > 0 && sparse_page_ids != nullptr) {
        n_pages = (num_touched_pages != nullptr) ? num_touched_pages[b] : max_touched_pages;
        if (n_pages < 0) n_pages = 0;
        if (n_pages > max_touched_pages) n_pages = max_touched_pages;
    }

    const int32_t base_p  = n_pages / num_splits;
    const int32_t rem_p   = n_pages % num_splits;
    const int32_t p_start = split_idx * base_p + ((split_idx < rem_p) ? split_idx : rem_p);
    const int32_t p_end   = p_start + base_p + ((split_idx < rem_p) ? 1 : 0);

    int32_t n_tail = (max_tail > 0 && split_idx == 0 && num_tail_tokens != nullptr) ? num_tail_tokens[b] : 0;
    if (n_tail < 0) n_tail = 0;
    if (n_tail > max_tail) n_tail = max_tail;

    const int32_t* tail_slots_seq = nullptr;
    int32_t n_tail_sel = 0;
    if (n_tail > 0 && tail_slot_ids != nullptr && max_tail_selected > 0) {
        tail_slots_seq = tail_slot_ids + (size_t)b * (size_t)max_tail_selected;
        n_tail_sel = (num_tail_selected != nullptr) ? num_tail_selected[b] : max_tail_selected;
        if (n_tail_sel < 0) n_tail_sel = 0;
        if (n_tail_sel > max_tail_selected) n_tail_sel = max_tail_selected;
    }

    const int32_t* page_ids_seq = (n_pages > 0)
        ? (sparse_page_ids + (size_t)b * (size_t)max_touched_pages) : nullptr;
    const uint64_t* slot_masks_seq = (n_pages > 0 && sparse_slot_masks != nullptr)
        ? (sparse_slot_masks + (size_t)b * (size_t)max_touched_pages) : nullptr;
    const T* k_tail_seq = (n_tail > 0 && k_tail != nullptr)
        ? (k_tail + (size_t)b * (size_t)max_tail * (size_t)num_kv_heads * 256u) : nullptr;
    const T* v_tail_seq = (n_tail > 0 && v_tail != nullptr)
        ? (v_tail + (size_t)b * (size_t)max_tail * (size_t)num_kv_heads * 256u) : nullptr;

    float m_head[4], l_head[4];
    #pragma unroll
    for (int gh = 0; gh < 4; ++gh) { m_head[gh] = -3.402823466e+38f; l_head[gh] = 0.0f; }

    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f; o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
    }

    auto run_tail_into_olane = [&](float (&o_lane)[4][8]) {
        const size_t tok_stride = (size_t)num_kv_heads * 256u;
        const int32_t count = (tail_slots_seq != nullptr) ? n_tail_sel : n_tail;
        for (int32_t idx = 0; idx < count; ++idx) {
            const int32_t slot = (tail_slots_seq != nullptr) ? __ldg(tail_slots_seq + idx) : idx;
            if (slot < 0 || slot >= n_tail) continue;
            const T* kt_row = k_tail_seq + (size_t)slot * tok_stride + (size_t)kv_h * 256u;
            const T* vt_row = v_tail_seq + (size_t)slot * tok_stride + (size_t)kv_h * 256u;
            float k_reg[8], v_reg[8];
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                uint2 kr = __ldg(reinterpret_cast<const uint2*>(kt_row + grp * 128) + lane);
                const T* ke = reinterpret_cast<const T*>(&kr);
                k_reg[grp * 4 + 0] = dsa_to_f32<T>(ke[0]); k_reg[grp * 4 + 1] = dsa_to_f32<T>(ke[1]);
                k_reg[grp * 4 + 2] = dsa_to_f32<T>(ke[2]); k_reg[grp * 4 + 3] = dsa_to_f32<T>(ke[3]);
                uint2 vr = __ldg(reinterpret_cast<const uint2*>(vt_row + grp * 128) + lane);
                const T* ve = reinterpret_cast<const T*>(&vr);
                v_reg[grp * 4 + 0] = dsa_to_f32<T>(ve[0]); v_reg[grp * 4 + 1] = dsa_to_f32<T>(ve[1]);
                v_reg[grp * 4 + 2] = dsa_to_f32<T>(ve[2]); v_reg[grp * 4 + 3] = dsa_to_f32<T>(ve[3]);
            }
            #pragma unroll
            for (int gh = 0; gh < 4; ++gh) {
                int h = warp_id * 4 + gh;
                float dot = 0.0f;
                #pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    int base = grp * 128 + 4 * lane;
                    dot = fmaf(__half2float(s_q16[h][base + 0]), k_reg[grp * 4 + 0], dot);
                    dot = fmaf(__half2float(s_q16[h][base + 1]), k_reg[grp * 4 + 1], dot);
                    dot = fmaf(__half2float(s_q16[h][base + 2]), k_reg[grp * 4 + 2], dot);
                    dot = fmaf(__half2float(s_q16[h][base + 3]), k_reg[grp * 4 + 3], dot);
                }
                float sc = dsa_warp_sum_f32(dot) * sm_scale;
                float m_new, rescale, w;
                if (l_head[gh] == 0.0f) { m_new = sc; rescale = 0.0f; w = 1.0f; }
                else { m_new = fmaxf(m_head[gh], sc); rescale = expf(m_head[gh] - m_new); w = expf(sc - m_new); }
                l_head[gh] = l_head[gh] * rescale + w;
                m_head[gh] = m_new;
                #pragma unroll
                for (int e = 0; e < 8; ++e) o_lane[gh][e] = fmaf(w, v_reg[e], o_lane[gh][e] * rescale);
            }
        }
    };

    if (v_skip_unrot != 0 && n_tail > 0 && k_tail_seq && v_tail_seq) {
        float o_lane[4][8];
        #pragma unroll
        for (int gh = 0; gh < 4; ++gh)
            #pragma unroll
            for (int e = 0; e < 8; ++e) o_lane[gh][e] = 0.0f;
        run_tail_into_olane(o_lane);
        #pragma unroll
        for (int gh = 0; gh < 4; ++gh) {
            if (l_head[gh] > 0.0f) dsa_apply_v_transform_warp<256>(o_lane[gh], true, lane);
            int h = warp_id * 4 + gh;
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                int base = grp * 128 + 4 * lane;
                s_kv.o_epi[h][base + 0] = o_lane[gh][grp * 4 + 0];
                s_kv.o_epi[h][base + 1] = o_lane[gh][grp * 4 + 1];
                s_kv.o_epi[h][base + 2] = o_lane[gh][grp * 4 + 2];
                s_kv.o_epi[h][base + 3] = o_lane[gh][grp * 4 + 3];
            }
        }
        __syncthreads();
        const int d_base = warp_id * 64;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int d0 = d_base + ni * 8 + t_in * 2;
            o_acc[ni][0] = s_kv.o_epi[g_id    ][d0 + 0];
            o_acc[ni][1] = s_kv.o_epi[g_id    ][d0 + 1];
            o_acc[ni][2] = s_kv.o_epi[g_id + 8][d0 + 0];
            o_acc[ni][3] = s_kv.o_epi[g_id + 8][d0 + 1];
        }
        __syncthreads();
    }

    auto issue_k_and_meta = [&](int mstage, size_t hb) {
        const uint8_t* kptr = k_q_pool + hb * (size_t)PAGE_BYTES;
        #pragma unroll
        for (int i = tid; i < PAGE_U4; i += 128) {
            dsa_cp_async_cg_16(s_kv.buf[0] + i * 16, kptr + i * 16);
        }
        if (tid < 32) {
            dsa_cp_async_cg_16(&s_kmu_h[mstage][tid * 8], k_mu_pool + hb * 256u + tid * 8);
        } else if (tid < 64) {
            int j = tid - 32;
            dsa_cp_async_cg_16(&s_krms_h[mstage][j * 8], k_rms_pool + hb * 256u + j * 8);
        } else if (tid < 80) {
            int j = tid - 64;
            dsa_cp_async_cg_16(&s_vrms_h[mstage][j * 8], v_rms_pool + hb * 128u + j * 8);
        }
        dsa_cp_async_commit();
    };
    auto issue_v_buf = [&](size_t hb) {
        const uint8_t* vptr = v_q_pool + hb * (size_t)PAGE_BYTES;
        #pragma unroll
        for (int i = tid; i < PAGE_U4; i += 128) {
            dsa_cp_async_cg_16(s_kv.buf[1] + i * 16, vptr + i * 16);
        }
        dsa_cp_async_commit();
    };

    if (p_start < p_end && page_ids_seq != nullptr) {
        {
            int32_t pid0 = __ldg(page_ids_seq + p_start);
            uint64_t m0 = (slot_masks_seq != nullptr) ? __ldg(slot_masks_seq + p_start) : ~0ULL;
            if (pid0 >= 0 && pid0 < pool_num_pages && m0 != 0ULL) {
                issue_k_and_meta(0, (size_t)pid0 * (size_t)num_kv_heads + (size_t)kv_h);
            } else {
                dsa_cp_async_commit();
            }
        }

        const int tok_base = warp_id * 16;
        const int d_base   = warp_id * 64;
        const int v_grp    = warp_id >> 1;

        for (int32_t pi = p_start; pi < p_end; ++pi) {
            const int mcur = (pi - p_start) & 1;
            const int mnxt = mcur ^ 1;
            const int32_t pid = __ldg(page_ids_seq + pi);
            const uint64_t mask = (slot_masks_seq != nullptr) ? __ldg(slot_masks_seq + pi) : ~0ULL;
            const bool valid = (pid >= 0 && pid < pool_num_pages && mask != 0ULL);
            const size_t head_base = valid ? ((size_t)pid * (size_t)num_kv_heads + (size_t)kv_h) : 0;

            dsa_cp_async_wait<0>();
            __syncthreads();

            if (valid) issue_v_buf(head_base);
            else       dsa_cp_async_commit();

            if (valid) {
                float b_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int d0 = 0; d0 < 256; d0 += 32) {
                    int d = d0 + lane;
                    float mu_f = __half2float(__ushort_as_half(s_kmu_h[mcur][d]));
                    #pragma unroll
                    for (int gh = 0; gh < 4; ++gh) {
                        b_part[gh] = fmaf(__half2float(s_q16[warp_id * 4 + gh][d]), mu_f, b_part[gh]);
                    }
                }
                #pragma unroll
                for (int gh = 0; gh < 4; ++gh) {
                    float bs = dsa_warp_sum_f32(b_part[gh]);
                    if (lane == 0) s_bias[warp_id * 4 + gh] = bs;
                }

                float s_acc[2][4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
                const uint8_t* s_kq = s_kv.buf[0];
                const int tok0 = tok_base + g_id;
                const int tok1 = tok_base + 8 + g_id;
                const int bc0 = tok0 >> 1, sh0 = (tok0 & 1) << 2;
                const int bc1 = tok1 >> 1, sh1 = (tok1 & 1) << 2;

                #pragma unroll 4
                for (int d0 = 0; d0 < 256; d0 += 16) {
                    const int k0 = d0 + t_in * 2;
                    const int k1 = k0 + 8;
                    const __half2 kr0 = *reinterpret_cast<const __half2*>(&s_krms_h[mcur][k0]);
                    const __half2 kr1 = *reinterpret_cast<const __half2*>(&s_krms_h[mcur][k1]);
                    const __half2 qa0 = __hmul2(*reinterpret_cast<const __half2*>(&s_q16[g_id    ][k0]), kr0);
                    const __half2 qa1 = __hmul2(*reinterpret_cast<const __half2*>(&s_q16[g_id + 8][k0]), kr0);
                    const __half2 qa2 = __hmul2(*reinterpret_cast<const __half2*>(&s_q16[g_id    ][k1]), kr1);
                    const __half2 qa3 = __hmul2(*reinterpret_cast<const __half2*>(&s_q16[g_id + 8][k1]), kr1);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&qa0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&qa1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&qa2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&qa3);

                    {
                        uint32_t h0 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_kq[(k0 + 0) * 32 + bc0] >> sh0) & 15u);
                        uint32_t h1 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_kq[(k0 + 1) * 32 + bc0] >> sh0) & 15u);
                        uint32_t h2 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_kq[(k1 + 0) * 32 + bc0] >> sh0) & 15u);
                        uint32_t h3 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_kq[(k1 + 1) * 32 + bc0] >> sh0) & 15u);
                        dsa_mma_m16n8k16_f16_f32(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
                                                 a0, a1, a2, a3, (h0 & 0xFFFFu) | (h1 << 16), (h2 & 0xFFFFu) | (h3 << 16));
                    }
                    {
                        uint32_t h0 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_kq[(k0 + 0) * 32 + bc1] >> sh1) & 15u);
                        uint32_t h1 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_kq[(k0 + 1) * 32 + bc1] >> sh1) & 15u);
                        uint32_t h2 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_kq[(k1 + 0) * 32 + bc1] >> sh1) & 15u);
                        uint32_t h3 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_kq[(k1 + 1) * 32 + bc1] >> sh1) & 15u);
                        dsa_mma_m16n8k16_f16_f32(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
                                                 a0, a1, a2, a3, (h0 & 0xFFFFu) | (h1 << 16), (h2 & 0xFFFFu) | (h3 << 16));
                    }
                }

                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int tc = tok_base + ni * 8 + t_in * 2;
                    s_sw.scores[g_id    ][tc + 0] = s_acc[ni][0];
                    s_sw.scores[g_id    ][tc + 1] = s_acc[ni][1];
                    s_sw.scores[g_id + 8][tc + 0] = s_acc[ni][2];
                    s_sw.scores[g_id + 8][tc + 1] = s_acc[ni][3];
                }
            }
            __syncthreads();

            float w0_reg[4], w1_reg[4];
            if (valid) {
                const bool valid0 = ((mask >> (2 * lane + 0)) & 1ULL) != 0ULL;
                const bool valid1 = ((mask >> (2 * lane + 1)) & 1ULL) != 0ULL;
                #pragma unroll
                for (int gh = 0; gh < 4; ++gh) {
                    int h = warp_id * 4 + gh;
                    float x0 = s_sw.scores[h][2 * lane + 0];
                    float x1 = s_sw.scores[h][2 * lane + 1];
                    dsa_rht64_inv_warp(x0, x1, S4X_KV_V1_SIGN_K64, lane);
                    float bh = s_bias[h];
                    const float s0 = valid0 ? ((x0 + bh) * sm_scale) : neg_inf;
                    const float s1 = valid1 ? ((x1 + bh) * sm_scale) : neg_inf;
                    const float page_max = dsa_warp_max_f32(fmaxf(s0, s1));
                    float m_new, rescale;
                    if (l_head[gh] == 0.0f) { m_new = page_max; rescale = 0.0f; }
                    else { m_new = fmaxf(m_head[gh], page_max); rescale = expf(m_head[gh] - m_new); }
                    const float w0 = valid0 ? expf(s0 - m_new) : 0.0f;
                    const float w1 = valid1 ? expf(s1 - m_new) : 0.0f;
                    const float page_l = dsa_warp_sum_f32(w0 + w1);
                    l_head[gh] = l_head[gh] * rescale + page_l;
                    m_head[gh] = m_new;
                    if (lane == 0) s_rescale[h] = rescale;
                    w0_reg[gh] = w0;
                    w1_reg[gh] = w1;
                }
            }

            dsa_cp_async_wait<0>();
            __syncthreads();

            if (pi + 1 < p_end) {
                int32_t pid_n = __ldg(page_ids_seq + pi + 1);
                uint64_t mn = (slot_masks_seq != nullptr) ? __ldg(slot_masks_seq + pi + 1) : ~0ULL;
                if (pid_n >= 0 && pid_n < pool_num_pages && mn != 0ULL) {
                    issue_k_and_meta(mnxt, (size_t)pid_n * (size_t)num_kv_heads + (size_t)kv_h);
                } else {
                    dsa_cp_async_commit();
                }
            }

            if (valid) {
                const __half2 vr0 = *reinterpret_cast<const __half2*>(&s_vrms_h[mcur][(2 * lane + 0) * 2]);
                const __half2 vr1 = *reinterpret_cast<const __half2*>(&s_vrms_h[mcur][(2 * lane + 1) * 2]);
                const float vr0_g0 = __half2float(__low2half(vr0)), vr0_g1 = __half2float(__high2half(vr0));
                const float vr1_g0 = __half2float(__low2half(vr1)), vr1_g1 = __half2float(__high2half(vr1));
                #pragma unroll
                for (int gh = 0; gh < 4; ++gh) {
                    int h = warp_id * 4 + gh;
                    *reinterpret_cast<__half2*>(&s_sw.w16[0][h][2 * lane]) = __floats2half2_rn(w0_reg[gh] * vr0_g0, w1_reg[gh] * vr1_g0);
                    *reinterpret_cast<__half2*>(&s_sw.w16[1][h][2 * lane]) = __floats2half2_rn(w0_reg[gh] * vr0_g1, w1_reg[gh] * vr1_g1);
                }
            }
            __syncthreads();

            if (valid) {
                const float r0 = s_rescale[g_id];
                const float r1 = s_rescale[g_id + 8];
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    o_acc[ni][0] *= r0; o_acc[ni][1] *= r0;
                    o_acc[ni][2] *= r1; o_acc[ni][3] *= r1;
                }

                const uint8_t* s_vq = s_kv.buf[1];
                #pragma unroll
                for (int t0 = 0; t0 < 64; t0 += 16) {
                    // Skip 16-token chunk entirely if mask has 0 bits in [t0, t0+15]!
                    if (((mask >> t0) & 0xFFFFULL) == 0ULL) continue;
                    const int k0 = t0 + t_in * 2;
                    const int k1 = k0 + 8;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_sw.w16[v_grp][g_id    ][k0]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_sw.w16[v_grp][g_id + 8][k0]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_sw.w16[v_grp][g_id    ][k1]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_sw.w16[v_grp][g_id + 8][k1]);

                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int d = d_base + ni * 8 + g_id;
                        const int bc = d >> 1;
                        const int sh = (d & 1) << 2;
                        uint32_t h0 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_vq[(k0 + 0) * 128 + bc] >> sh) & 15u);
                        uint32_t h1 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_vq[(k0 + 1) * 128 + bc] >> sh) & 15u);
                        uint32_t h2 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_vq[(k1 + 0) * 128 + bc] >> sh) & 15u);
                        uint32_t h3 = __shfl_sync(0xFFFFFFFFu, lut_h, (s_vq[(k1 + 1) * 128 + bc] >> sh) & 15u);
                        dsa_mma_m16n8k16_f16_f32(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                                 a0, a1, a2, a3, (h0 & 0xFFFFu) | (h1 << 16), (h2 & 0xFFFFu) | (h3 << 16));
                    }
                }
            }
        }
    }

    __syncthreads();
    const int d_base = warp_id * 64;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int d0 = d_base + ni * 8 + t_in * 2;
        s_kv.o_epi[g_id    ][d0 + 0] = o_acc[ni][0];
        s_kv.o_epi[g_id    ][d0 + 1] = o_acc[ni][1];
        s_kv.o_epi[g_id + 8][d0 + 0] = o_acc[ni][2];
        s_kv.o_epi[g_id + 8][d0 + 1] = o_acc[ni][3];
    }
    __syncthreads();

    float o_lane[4][8];
    #pragma unroll
    for (int gh = 0; gh < 4; ++gh) {
        int h = warp_id * 4 + gh;
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            int base = grp * 128 + 4 * lane;
            float4 fv = *reinterpret_cast<const float4*>(&s_kv.o_epi[h][base]);
            o_lane[gh][grp * 4 + 0] = fv.x; o_lane[gh][grp * 4 + 1] = fv.y;
            o_lane[gh][grp * 4 + 2] = fv.z; o_lane[gh][grp * 4 + 3] = fv.w;
        }
        if (v_skip_unrot == 0 && l_head[gh] > 0.0f) {
            dsa_apply_v_transform_warp<256>(o_lane[gh], false, lane);
        }
    }

    if (v_skip_unrot == 0 && n_tail > 0 && k_tail_seq && v_tail_seq) {
        run_tail_into_olane(o_lane);
    }

    #pragma unroll
    for (int gh = 0; gh < 4; ++gh) {
        const int32_t q_h = kv_h * gqa_ratio + g_cta_base + warp_id * 4 + gh;
        if (num_splits == 1) {
            float inv_l = (l_head[gh] > 0.0f) ? (1.0f / l_head[gh]) : 0.0f;
            T* dst = out + ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * 256u;
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                int base = grp * 128 + 4 * lane;
                dst[base + 0] = dsa_from_f32<T>(o_lane[gh][grp * 4 + 0] * inv_l);
                dst[base + 1] = dsa_from_f32<T>(o_lane[gh][grp * 4 + 1] * inv_l);
                dst[base + 2] = dsa_from_f32<T>(o_lane[gh][grp * 4 + 2] * inv_l);
                dst[base + 3] = dsa_from_f32<T>(o_lane[gh][grp * 4 + 3] * inv_l);
            }
        } else {
            const size_t slot = ((size_t)b * (size_t)num_q_heads + (size_t)q_h) * (size_t)num_splits + (size_t)split_idx;
            float* dst = ws_o + slot * 256u;
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                int base = grp * 128 + 4 * lane;
                *reinterpret_cast<float4*>(dst + base) = make_float4(
                    o_lane[gh][grp * 4 + 0], o_lane[gh][grp * 4 + 1],
                    o_lane[gh][grp * 4 + 2], o_lane[gh][grp * 4 + 3]
                );
            }
            if (lane == 0) ws_ml[slot] = make_float2(m_head[gh], l_head[gh]);
        }
    }
}

static inline int32_t sm121_dsa_coop_gpw(int32_t head_dim, int32_t gqa_ratio) {
    if (head_dim == 128) {
        if ((gqa_ratio % 8) == 0) return 2;
        if ((gqa_ratio % 4) == 0) return 1;
    } else if (head_dim == 256) {
        if ((gqa_ratio % 16) == 0) return 4;
        if ((gqa_ratio % 8) == 0) return 2;
        if ((gqa_ratio % 4) == 0) return 1;
    }
    return 0;
}

template <typename T, int HEAD_DIM>
static cudaError_t launch_dsa_decode_for_dim(
    const T*                q,
    const s4x_kv_v1_pool_t* pool,
    const int32_t*          sparse_page_ids,
    const uint64_t*         sparse_slot_masks,
    const int32_t*          num_touched_pages,
    int32_t                 max_touched_pages,
    const T*                k_tail,
    const T*                v_tail,
    const int32_t*          num_tail_tokens,
    int32_t                 max_tail,
    const int32_t*          tail_slot_ids,
    const int32_t*          num_tail_selected,
    int32_t                 max_tail_selected,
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
    const int32_t gpw       = sm121_dsa_coop_gpw(HEAD_DIM, gqa_ratio);
    if constexpr (HEAD_DIM == 128 || HEAD_DIM == 256) {
        if (gpw > 0) {
            const int32_t g_cta   = 4 * gpw;
            const int32_t q_tiles = (gqa_ratio + g_cta - 1) / g_cta;
            const dim3 cgrid((unsigned)num_splits, (unsigned)(pool->num_kv_heads * q_tiles), (unsigned)batch_size);
            const dim3 cblock(128u);
            if constexpr (HEAD_DIM == 128) {
                if (gpw == 2) {
                    s4x_kv_v1_dsa_coop_sm121_kernel<T, 128, 2><<<cgrid, cblock, 0, stream>>>(
                        q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                        pool->num_pages, pool->num_kv_heads,
                        sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
                        k_tail, v_tail, num_tail_tokens, max_tail,
                        tail_slot_ids, num_tail_selected, max_tail_selected,
                        batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o);
                } else {
                    s4x_kv_v1_dsa_coop_sm121_kernel<T, 128, 1><<<cgrid, cblock, 0, stream>>>(
                        q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                        pool->num_pages, pool->num_kv_heads,
                        sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
                        k_tail, v_tail, num_tail_tokens, max_tail,
                        tail_slot_ids, num_tail_selected, max_tail_selected,
                        batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o);
                }
            } else {
                if (gpw == 4) {
                    s4x_kv_v1_dsa_tc_mqa256_sm121_kernel<T><<<cgrid, cblock, 0, stream>>>(
                        q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                        pool->num_pages, pool->num_kv_heads,
                        sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
                        k_tail, v_tail, num_tail_tokens, max_tail,
                        tail_slot_ids, num_tail_selected, max_tail_selected,
                        batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o);
                } else if (gpw == 2) {
                    s4x_kv_v1_dsa_coop_sm121_kernel<T, 256, 2><<<cgrid, cblock, 0, stream>>>(
                        q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                        pool->num_pages, pool->num_kv_heads,
                        sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
                        k_tail, v_tail, num_tail_tokens, max_tail,
                        tail_slot_ids, num_tail_selected, max_tail_selected,
                        batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o);
                } else {
                    s4x_kv_v1_dsa_coop_sm121_kernel<T, 256, 1><<<cgrid, cblock, 0, stream>>>(
                        q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
                        pool->num_pages, pool->num_kv_heads,
                        sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
                        k_tail, v_tail, num_tail_tokens, max_tail,
                        tail_slot_ids, num_tail_selected, max_tail_selected,
                        batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits, out, ws_ml, ws_o);
                }
            }
            return cudaGetLastError();
        }
    }
    const int32_t g_tile    = select_dsa_g_tile(HEAD_DIM, gqa_ratio);
    const int32_t q_tiles   = (gqa_ratio + g_tile - 1) / g_tile;

    const dim3 grid((unsigned)num_splits, (unsigned)(pool->num_kv_heads * q_tiles), (unsigned)batch_size);
    const dim3 block((unsigned)(DSA_NUM_WARPS * 32));

    if (g_tile == 8) {
        s4x_kv_v1_dsa_sparse_decode_tmpl_kernel<T, HEAD_DIM, 8><<<grid, block, 0, stream>>>(
            q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            pool->num_pages, pool->num_kv_heads,
            sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
            k_tail, v_tail, num_tail_tokens, max_tail,
            tail_slot_ids, num_tail_selected, max_tail_selected,
            batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits,
            out, ws_ml, ws_o
        );
    } else if (g_tile == 4) {
        s4x_kv_v1_dsa_sparse_decode_tmpl_kernel<T, HEAD_DIM, 4><<<grid, block, 0, stream>>>(
            q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            pool->num_pages, pool->num_kv_heads,
            sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
            k_tail, v_tail, num_tail_tokens, max_tail,
            tail_slot_ids, num_tail_selected, max_tail_selected,
            batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits,
            out, ws_ml, ws_o
        );
    } else if (g_tile == 2) {
        s4x_kv_v1_dsa_sparse_decode_tmpl_kernel<T, HEAD_DIM, 2><<<grid, block, 0, stream>>>(
            q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            pool->num_pages, pool->num_kv_heads,
            sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
            k_tail, v_tail, num_tail_tokens, max_tail,
            tail_slot_ids, num_tail_selected, max_tail_selected,
            batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits,
            out, ws_ml, ws_o
        );
    } else {
        s4x_kv_v1_dsa_sparse_decode_tmpl_kernel<T, HEAD_DIM, 1><<<grid, block, 0, stream>>>(
            q, pool->k_q, pool->k_mu, pool->k_rms, pool->v_q, pool->v_rms,
            pool->num_pages, pool->num_kv_heads,
            sparse_page_ids, sparse_slot_masks, num_touched_pages, max_touched_pages,
            k_tail, v_tail, num_tail_tokens, max_tail,
            tail_slot_ids, num_tail_selected, max_tail_selected,
            batch_size, num_q_heads, sm_scale, v_skip_unrot, num_splits,
            out, ws_ml, ws_o
        );
    }
    return cudaGetLastError();
}

} /* anonymous namespace */

/* ============================================================================
 * 3. Unmangled extern "C" __global__ Entrypoints
 * ============================================================================ */

extern "C" __global__ void s4x_kv_v1_dsa_build_masks_kernel(
    const int32_t* __restrict__ topk_token_ids,
    const int32_t* __restrict__ num_topk,
    int32_t                     max_topk,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ num_sealed_pages,
    int32_t                     max_pages,
    int32_t                     num_sink_tokens,
    int32_t                     batch_size,
    int32_t* __restrict__       out_page_ids,
    uint64_t* __restrict__      out_slot_masks,
    int32_t* __restrict__       out_num_touched_pages,
    int32_t* __restrict__       out_tail_slots,
    int32_t* __restrict__       out_num_tail_selected,
    int32_t                     max_touched_pages
) {
    dsa_build_masks_impl(
        topk_token_ids, num_topk, max_topk,
        block_tables, num_sealed_pages, max_pages,
        num_sink_tokens, batch_size,
        out_page_ids, out_slot_masks, out_num_touched_pages,
        out_tail_slots, out_num_tail_selected, max_touched_pages
    );
}

extern "C" __global__ void s4x_kv_v1_dsa_sparse_decode_reduce_f16(
    const float2* __restrict__ ws_ml,
    const float* __restrict__  ws_o,
    int32_t                    batch_size,
    int32_t                    num_q_heads,
    int32_t                    head_dim,
    int32_t                    num_splits,
    __half* __restrict__       out
) {
    dsa_sparse_decode_reduce_impl<__half>(
        ws_ml, ws_o, batch_size, num_q_heads, head_dim, num_splits, out
    );
}

extern "C" __global__ void s4x_kv_v1_dsa_sparse_decode_reduce_bf16(
    const float2* __restrict__  ws_ml,
    const float* __restrict__   ws_o,
    int32_t                     batch_size,
    int32_t                     num_q_heads,
    int32_t                     head_dim,
    int32_t                     num_splits,
    __nv_bfloat16* __restrict__ out
) {
    dsa_sparse_decode_reduce_impl<__nv_bfloat16>(
        ws_ml, ws_o, batch_size, num_q_heads, head_dim, num_splits, out
    );
}

/* ============================================================================
 * 4. Pure C-ABI Host Launchers
 * ============================================================================ */

extern "C" int32_t s4x_kv_v1_sm86_dsa_num_splits(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_touched_pages
) {
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || (num_q_heads % num_kv_heads) != 0 || max_touched_pages < 2) {
        return 1;
    }
    const int32_t gqa_ratio = num_q_heads / num_kv_heads;
    const int32_t gpw       = sm121_dsa_coop_gpw(head_dim, gqa_ratio);
    const int32_t g_cta     = (gpw > 0) ? (4 * gpw) : select_dsa_g_tile(head_dim, gqa_ratio);
    const int32_t q_tiles   = (gqa_ratio + g_cta - 1) / g_cta;
    const int32_t base_ctas = batch_size * num_kv_heads * q_tiles;

    /* GB10 sm_121 has 48 SMs: target 96 CTAs (2 waves of 48 SMs) for high-occupancy overlap */
    if (base_ctas >= 96) return 1;
    const int32_t target_ctas = (base_ctas <= 2) ? 48 : 144;
    int32_t want = (target_ctas + base_ctas - 1) / base_ctas;
    if (want < 1) want = 1;
    if (want > 64) want = 64;

    int32_t cap = (base_ctas <= 2) ? max_touched_pages : ((max_touched_pages + 1) / 2);
    if (cap < 1) cap = 1;
    int32_t splits = (want < cap) ? want : cap;
    if (splits > 64) splits = 64;
    if (splits < 1) splits = 1;
    return splits;
}

extern "C" size_t s4x_kv_v1_sm86_dsa_workspace_bytes(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_topk,
    int32_t max_touched_pages
) {
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return 0;
    }
    if (max_topk < 0 || max_touched_pages < 0) return 0;

    const int32_t eff_touched = (max_touched_pages > 0) ? max_touched_pages : max_topk;
    const size_t mask_bytes   = dsa_mask_scratch_bytes(batch_size, max_topk, eff_touched);
    const int32_t splits      = s4x_kv_v1_sm86_dsa_num_splits(
        batch_size, num_q_heads, num_kv_heads, head_dim, eff_touched
    );
    const size_t split_bytes  = dsa_split_scratch_bytes(batch_size, num_q_heads, head_dim, splits);
    return mask_bytes + split_bytes;
}

extern "C" cudaError_t s4x_kv_v1_sm86_dsa_build_masks(
    const int32_t* topk_token_ids,
    const int32_t* num_topk,
    int32_t        max_topk,
    const int32_t* block_tables,
    const int32_t* num_sealed_pages,
    int32_t        max_pages,
    int32_t        num_sink_tokens,
    int32_t        batch_size,
    int32_t*       out_page_ids,
    uint64_t*      out_slot_masks,
    int32_t*       out_num_touched_pages,
    int32_t*       out_tail_slots,
    int32_t*       out_num_tail_selected,
    int32_t        max_touched_pages,
    cudaStream_t   stream
) {
    if (batch_size <= 0 || max_topk < 0 || max_topk > S4X_KV_V1_DSA_MAX_TOPK_SUPPORTED) {
        return cudaErrorInvalidValue;
    }
    if (max_pages < 0 || num_sink_tokens < 0 || max_touched_pages < 0) {
        return cudaErrorInvalidValue;
    }
    if (max_topk > 0 && !topk_token_ids) return cudaErrorInvalidValue;
    if (max_pages > 0 && (!block_tables || !num_sealed_pages)) return cudaErrorInvalidValue;
    if (max_touched_pages > 0 && (!out_page_ids || !out_slot_masks || !out_num_touched_pages)) {
        return cudaErrorInvalidValue;
    }

    const dim3 grid((unsigned)batch_size, 1u, 1u);
    const dim3 block((unsigned)MASK_THREADS, 1u, 1u);

    s4x_kv_v1_dsa_build_masks_kernel<<<grid, block, 0, stream>>>(
        topk_token_ids, num_topk, max_topk,
        block_tables, num_sealed_pages, max_pages,
        num_sink_tokens, batch_size,
        out_page_ids, out_slot_masks, out_num_touched_pages,
        out_tail_slots, out_num_tail_selected, max_touched_pages
    );
    return cudaGetLastError();
}

extern "C" cudaError_t s4x_kv_v1_sm86_dsa_sparse_decode(
    const s4x_kv_v1_sm86_dsa_desc_t* desc,
    cudaStream_t                     stream
) {
    if (!desc || !desc->q || !desc->out || !dsa_is_valid_pool(desc->pool)) {
        return cudaErrorInvalidValue;
    }
    const s4x_kv_v1_pool_t* pool = desc->pool;
    if (desc->batch_size <= 0 || desc->num_q_heads <= 0) return cudaErrorInvalidValue;
    if ((desc->num_q_heads % pool->num_kv_heads) != 0) return cudaErrorInvalidValue;
    if (desc->dtype != S4X_KV_DTYPE_F16 && desc->dtype != S4X_KV_DTYPE_BF16) {
        return cudaErrorInvalidValue;
    }
    if (desc->v_skip_unrot != 0 && desc->v_skip_unrot != 1) return cudaErrorInvalidValue;
    if (!isfinite(desc->sm_scale)) return cudaErrorInvalidValue;
    if (desc->max_tail < 0) return cudaErrorInvalidValue;
    if (desc->max_tail > 0 && (!desc->k_tail || !desc->v_tail || !desc->num_tail_tokens)) {
        return cudaErrorInvalidValue;
    }
    if (desc->force_num_splits < 0 || desc->force_num_splits > 64) {
        return cudaErrorInvalidValue;
    }

    const int32_t B  = desc->batch_size;
    const int32_t Hq = desc->num_q_heads;
    const int32_t D  = pool->head_dim;

    const int32_t*  eff_page_ids      = desc->sparse_page_ids;
    const uint64_t* eff_slot_masks    = desc->sparse_slot_masks;
    const int32_t*  eff_num_touched   = desc->num_touched_pages;
    int32_t         eff_max_touched   = desc->max_touched_pages;
    const int32_t*  eff_tail_slots    = desc->tail_slot_ids;
    const int32_t*  eff_num_tail_sel  = desc->num_tail_selected;
    int32_t         eff_max_tail_sel  = desc->max_tail_selected;

    uint8_t* ws_cur = static_cast<uint8_t*>(desc->workspace);
    size_t   ws_rem = desc->workspace_bytes;

    /* Mode A: Build masks from topk_token_ids into workspace scratch */
    if (desc->topk_token_ids != nullptr) {
        if (desc->max_topk < 0 || desc->max_topk > S4X_KV_V1_DSA_MAX_TOPK_SUPPORTED) {
            return cudaErrorInvalidValue;
        }
        if (desc->max_pages < 0 || desc->num_sink_tokens < 0) {
            return cudaErrorInvalidValue;
        }
        if (desc->max_pages > 0 && (!desc->block_tables || !desc->num_sealed_pages)) {
            return cudaErrorInvalidValue;
        }

        eff_max_touched = (desc->max_touched_pages > 0) ? desc->max_touched_pages : desc->max_topk;
        const size_t need_mask = dsa_mask_scratch_bytes(B, desc->max_topk, eff_max_touched);
        if (need_mask > 0 && (!ws_cur || ws_rem < need_mask)) {
            return cudaErrorInvalidValue;
        }

        int32_t*  ws_pids      = nullptr;
        uint64_t* ws_masks     = nullptr;
        int32_t*  ws_ntouched  = nullptr;
        int32_t*  ws_tslots    = nullptr;
        int32_t*  ws_ntail_sel = nullptr;

        if (need_mask > 0) {
            const size_t sz_pids   = dsa_align256((size_t)B * (size_t)eff_max_touched * sizeof(int32_t));
            const size_t sz_masks  = dsa_align256((size_t)B * (size_t)eff_max_touched * sizeof(uint64_t));
            const size_t sz_ntouch = dsa_align256((size_t)B * sizeof(int32_t));
            const size_t sz_tslots = dsa_align256((size_t)B * (size_t)desc->max_topk * sizeof(int32_t));
            const size_t sz_ntsel  = dsa_align256((size_t)B * sizeof(int32_t));

            ws_pids      = reinterpret_cast<int32_t*>(ws_cur);  ws_cur += sz_pids;
            ws_masks     = reinterpret_cast<uint64_t*>(ws_cur); ws_cur += sz_masks;
            ws_ntouched  = reinterpret_cast<int32_t*>(ws_cur);  ws_cur += sz_ntouch;
            ws_tslots    = reinterpret_cast<int32_t*>(ws_cur);  ws_cur += sz_tslots;
            ws_ntail_sel = reinterpret_cast<int32_t*>(ws_cur);  ws_cur += sz_ntsel;
            ws_rem      -= need_mask;

            cudaError_t merr = s4x_kv_v1_sm86_dsa_build_masks(
                desc->topk_token_ids, desc->num_topk, desc->max_topk,
                desc->block_tables, desc->num_sealed_pages, desc->max_pages,
                desc->num_sink_tokens, B,
                ws_pids, ws_masks, ws_ntouched,
                ws_tslots, ws_ntail_sel, eff_max_touched,
                stream
            );
            if (merr != cudaSuccess) return merr;
        }

        eff_page_ids    = ws_pids;
        eff_slot_masks  = ws_masks;
        eff_num_touched = ws_ntouched;

        if (desc->attend_all_tail == 0 && desc->max_topk > 0) {
            eff_tail_slots   = ws_tslots;
            eff_num_tail_sel = ws_ntail_sel;
            eff_max_tail_sel = desc->max_topk;
        } else {
            eff_tail_slots   = nullptr;
            eff_num_tail_sel = nullptr;
            eff_max_tail_sel = 0;
        }
    } else {
        /* Mode B validation */
        if (eff_max_touched < 0) return cudaErrorInvalidValue;
        if (eff_max_touched > 0 && !eff_page_ids) return cudaErrorInvalidValue;
        if (desc->attend_all_tail != 0) {
            eff_tail_slots   = nullptr;
            eff_num_tail_sel = nullptr;
            eff_max_tail_sel = 0;
        }
    }

    /* Select Split-KV configuration */
    int32_t num_splits = (desc->force_num_splits > 0)
        ? desc->force_num_splits
        : s4x_kv_v1_sm86_dsa_num_splits(B, Hq, pool->num_kv_heads, D, eff_max_touched);

    size_t need_split = dsa_split_scratch_bytes(B, Hq, D, num_splits);
    float2* ws_ml = nullptr;
    float*  ws_o  = nullptr;
    if (num_splits > 1 && ws_cur != nullptr && ws_rem >= need_split) {
        const size_t slots    = (size_t)B * (size_t)Hq * (size_t)num_splits;
        const size_t ml_bytes = dsa_align256(slots * sizeof(float2));
        ws_ml = reinterpret_cast<float2*>(ws_cur);
        ws_o  = reinterpret_cast<float*>(ws_cur + ml_bytes);
    } else {
        num_splits = 1;
    }

    cudaError_t err = cudaSuccess;
    if (desc->dtype == S4X_KV_DTYPE_F16) {
        const __half* q_t  = static_cast<const __half*>(desc->q);
        const __half* kt_t = static_cast<const __half*>(desc->k_tail);
        const __half* vt_t = static_cast<const __half*>(desc->v_tail);
        __half*       o_t  = static_cast<__half*>(desc->out);

        if (D == 64) {
            err = launch_dsa_decode_for_dim<__half, 64>(
                q_t, pool, eff_page_ids, eff_slot_masks, eff_num_touched, eff_max_touched,
                kt_t, vt_t, desc->num_tail_tokens, desc->max_tail,
                eff_tail_slots, eff_num_tail_sel, eff_max_tail_sel,
                B, Hq, desc->sm_scale, desc->v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else if (D == 128) {
            err = launch_dsa_decode_for_dim<__half, 128>(
                q_t, pool, eff_page_ids, eff_slot_masks, eff_num_touched, eff_max_touched,
                kt_t, vt_t, desc->num_tail_tokens, desc->max_tail,
                eff_tail_slots, eff_num_tail_sel, eff_max_tail_sel,
                B, Hq, desc->sm_scale, desc->v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else {
            err = launch_dsa_decode_for_dim<__half, 256>(
                q_t, pool, eff_page_ids, eff_slot_masks, eff_num_touched, eff_max_touched,
                kt_t, vt_t, desc->num_tail_tokens, desc->max_tail,
                eff_tail_slots, eff_num_tail_sel, eff_max_tail_sel,
                B, Hq, desc->sm_scale, desc->v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        }

        if (err == cudaSuccess && num_splits > 1) {
            const unsigned red_threads = (D <= 128) ? 128u : 256u;
            s4x_kv_v1_dsa_sparse_decode_reduce_f16<<<(unsigned)(B * Hq), red_threads, 0, stream>>>(
                ws_ml, ws_o, B, Hq, D, num_splits, o_t
            );
            err = cudaGetLastError();
        }
    } else {
        const __nv_bfloat16* q_t  = static_cast<const __nv_bfloat16*>(desc->q);
        const __nv_bfloat16* kt_t = static_cast<const __nv_bfloat16*>(desc->k_tail);
        const __nv_bfloat16* vt_t = static_cast<const __nv_bfloat16*>(desc->v_tail);
        __nv_bfloat16*       o_t  = static_cast<__nv_bfloat16*>(desc->out);

        if (D == 64) {
            err = launch_dsa_decode_for_dim<__nv_bfloat16, 64>(
                q_t, pool, eff_page_ids, eff_slot_masks, eff_num_touched, eff_max_touched,
                kt_t, vt_t, desc->num_tail_tokens, desc->max_tail,
                eff_tail_slots, eff_num_tail_sel, eff_max_tail_sel,
                B, Hq, desc->sm_scale, desc->v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else if (D == 128) {
            err = launch_dsa_decode_for_dim<__nv_bfloat16, 128>(
                q_t, pool, eff_page_ids, eff_slot_masks, eff_num_touched, eff_max_touched,
                kt_t, vt_t, desc->num_tail_tokens, desc->max_tail,
                eff_tail_slots, eff_num_tail_sel, eff_max_tail_sel,
                B, Hq, desc->sm_scale, desc->v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        } else {
            err = launch_dsa_decode_for_dim<__nv_bfloat16, 256>(
                q_t, pool, eff_page_ids, eff_slot_masks, eff_num_touched, eff_max_touched,
                kt_t, vt_t, desc->num_tail_tokens, desc->max_tail,
                eff_tail_slots, eff_num_tail_sel, eff_max_tail_sel,
                B, Hq, desc->sm_scale, desc->v_skip_unrot, num_splits, o_t, ws_ml, ws_o, stream
            );
        }

        if (err == cudaSuccess && num_splits > 1) {
            const unsigned red_threads = (D <= 128) ? 128u : 256u;
            s4x_kv_v1_dsa_sparse_decode_reduce_bf16<<<(unsigned)(B * Hq), red_threads, 0, stream>>>(
                ws_ml, ws_o, B, Hq, D, num_splits, o_t
            );
            err = cudaGetLastError();
        }
    }

    return err;
}
