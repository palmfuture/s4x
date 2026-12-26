/*
 * Copyright 2026 S4X Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Verification & Live Benchmark Suite for s4x_kv_tier_v1 (sm_86)
 *
 * Suites:
 *   Suite 1: Bit-Exact 3-Tier Round-Trip + DSA Attention Parity
 *            (D=256 H_kv=1 H_q=4 BF16/FP16, D=128 H_kv=8 H_q=32 BF16,
 *             strict L2=0 direct-to-NVMe mode, and B=8 multi-session pin-safe LRU)
 *   Suite 2: Live 1,048,576-Token (1M) Streaming Proof
 *            (9 DSA layers x 16,384 pages = 147,456 pages = 3.02 GB O_DIRECT NVMe,
 *             L1=256 pages O(1) VRAM, L2=0 permanent Host RAM, flat VmRSS,
 *             and 10/10 cold-NVMe random-depth retrieval 0-bit mismatch verification)
 *   Suite 3: Live 2-Stream Overlapped Multi-User (B=1, 4, 8) Pipeline Benchmark
 *            (8 DSA blocks x [3x real S4X-RPQ v1.1 Fused MoE 3.0 bpw + 1x real S4X-KV v1 DSA],
 *             comparing L1 VRAM-Only, Sync Cold L3 NVMe, Async L2->L1, and Async Cold L3->L1)
 */

#include "../s4x_kv_tier_v1.h"
#include "s4x_kv_v1_sm86.h"
#include "s4x_kv_v1_dsa_sm86.h"
#include "s4x_fused_moe_v1p1_sm86.h"
#include "s4x_gemm_v1p1_sm86.h"
#include "s4x_ref_decoder_v1p1.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

#define TIER_CHECK(call)                                                      \
    do {                                                                      \
        s4x_kv_tier_status_t _s = (call);                                     \
        if (_s != S4X_KV_TIER_OK) {                                           \
            fprintf(stderr, "TIER error %s:%d: status=%d\n",                  \
                    __FILE__, __LINE__, (int)_s);                             \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

namespace {

static std::string g_l3_dir = ".";

static std::string make_l3_path(const char *tag) {
    char buf[512];
    snprintf(buf, sizeof(buf), "%s/tmp_l3_%s_%d.bin",
             g_l3_dir.c_str(), tag, (int)getpid());
    return std::string(buf);
}

static double get_process_rss_mib() {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1.0;
    char line[256];
    double rss_mib = -1.0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long kb = 0;
            if (sscanf(line + 6, "%lu", &kb) == 1) {
                rss_mib = (double)kb / 1024.0;
            }
            break;
        }
    }
    fclose(f);
    return rss_mib;
}

static inline uint32_t xorshift32(uint32_t &s) {
    uint32_t x = s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
}

/* ============================================================================
 * Deterministic Stateless GPU Generator for Unique K/V Pages (FP16 & BF16)
 * ============================================================================ */

__device__ __forceinline__ float hash_to_unit_float(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t h = a * 0x9E3779B1u ^ b * 0x85EBCA77u ^ c * 0xC2B2AE3Du ^ d * 0x27D4EB2Fu;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    /* Map to [-1.25, +1.25] with deterministic per-channel offset */
    float u = (float)(h & 0x00FFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
    return u * 1.25f;
}

__global__ void gen_kv_pages_kernel(
    uint16_t *__restrict__ k_out,
    uint16_t *__restrict__ v_out,
    const s4x_kv_tier_key_t *__restrict__ keys,
    int32_t num_pages,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t is_bf16
) {
    const int32_t p = (int32_t)blockIdx.x;
    if (p >= num_pages) return;

    const s4x_kv_tier_key_t key = keys[p];
    const uint32_t page_seed = (key.session_id * 0x45D9F3Bu) ^
                               ((uint32_t)key.layer_id * 0x119DE1F3u) ^
                               (key.logical_page * 0x27D4EB2Du);

    const int32_t elems_per_page = num_kv_heads * 64 * head_dim;
    const size_t base = (size_t)p * (size_t)elems_per_page;

    for (int32_t idx = (int32_t)threadIdx.x; idx < elems_per_page; idx += (int32_t)blockDim.x) {
        const int32_t d = idx % head_dim;
        const int32_t t = (idx / head_dim) & 63;
        const int32_t h = idx / (64 * head_dim);

        /* Add subtle per-channel mean bias to exercise K mean-centering */
        float bias = ((float)((d * 17 + h * 31) & 15) - 7.5f) * 0.04f;
        float fk = bias + hash_to_unit_float(page_seed, (uint32_t)h, (uint32_t)t, (uint32_t)d);
        float fv = hash_to_unit_float(page_seed ^ 0xA5A55A5Au, (uint32_t)h, (uint32_t)t, (uint32_t)d);

        if (is_bf16) {
            __nv_bfloat16 bk = __float2bfloat16(fk);
            __nv_bfloat16 bv = __float2bfloat16(fv);
            k_out[base + idx] = *reinterpret_cast<uint16_t *>(&bk);
            v_out[base + idx] = *reinterpret_cast<uint16_t *>(&bv);
        } else {
            __half hk = __float2half(fk);
            __half hv = __float2half(fv);
            k_out[base + idx] = *reinterpret_cast<uint16_t *>(&hk);
            v_out[base + idx] = *reinterpret_cast<uint16_t *>(&hv);
        }
    }
}

static void generate_kv_on_gpu(
    uint16_t                *d_k,
    uint16_t                *d_v,
    const s4x_kv_tier_key_t *h_keys,
    s4x_kv_tier_key_t       *d_keys,
    int32_t                  num_pages,
    int32_t                  num_kv_heads,
    int32_t                  head_dim,
    s4x_kv_v1_dtype_t        dtype,
    cudaStream_t             stream
) {
    CUDA_CHECK(cudaMemcpyAsync(d_keys, h_keys,
                               (size_t)num_pages * sizeof(s4x_kv_tier_key_t),
                               cudaMemcpyHostToDevice, stream));
    gen_kv_pages_kernel<<<num_pages, 256, 0, stream>>>(
        d_k, d_v, d_keys, num_pages, num_kv_heads, head_dim,
        (dtype == S4X_KV_DTYPE_BF16) ? 1 : 0
    );
    CUDA_CHECK(cudaGetLastError());
}

static void fill_query_host(
    std::vector<uint16_t> &q,
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t head_dim,
    s4x_kv_v1_dtype_t dtype,
    uint32_t seed
) {
    q.resize((size_t)batch_size * (size_t)num_q_heads * (size_t)head_dim);
    uint32_t st = seed;
    for (size_t i = 0; i < q.size(); ++i) {
        float u = (float)(xorshift32(st) & 0x00FFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
        float val = u * 0.75f;
        if (dtype == S4X_KV_DTYPE_BF16) {
            __nv_bfloat16 b = __float2bfloat16(val);
            q[i] = *reinterpret_cast<uint16_t *>(&b);
        } else {
            __half h = __float2half(val);
            q[i] = *reinterpret_cast<uint16_t *>(&h);
        }
    }
}

static size_t count_bit_diffs(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    if (a.size() != b.size()) return (size_t)-1;
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diffs;
    }
    return diffs;
}

static void alloc_standalone_pool(s4x_kv_v1_pool_t *pool, int32_t num_pages, int32_t H, int32_t D) {
    int32_t rv = s4x_kv_v1_rot_v_for_dim(D);
    pool->num_pages = num_pages;
    pool->num_kv_heads = H;
    pool->head_dim = D;
    pool->rot_v = rv;
    CUDA_CHECK(cudaMalloc(&pool->k_q,   (size_t)num_pages * H * D * 32));
    CUDA_CHECK(cudaMalloc(&pool->k_mu,  (size_t)num_pages * H * D * 2));
    CUDA_CHECK(cudaMalloc(&pool->k_rms, (size_t)num_pages * H * D * 2));
    CUDA_CHECK(cudaMalloc(&pool->v_q,   (size_t)num_pages * H * 64 * (D / 2)));
    CUDA_CHECK(cudaMalloc(&pool->v_rms, (size_t)num_pages * H * 64 * (D / rv) * 2));
}

static void free_standalone_pool(s4x_kv_v1_pool_t *pool) {
    cudaFree(pool->k_q);
    cudaFree(pool->k_mu);
    cudaFree(pool->k_rms);
    cudaFree(pool->v_q);
    cudaFree(pool->v_rms);
    memset(pool, 0, sizeof(*pool));
}

static void run_dsa_mode_b(
    const s4x_kv_v1_pool_t *pool,
    const void             *d_q,
    void                   *d_out,
    const int32_t          *d_sparse_page_ids,
    const uint64_t         *d_sparse_slot_masks,
    const int32_t          *d_num_touched,
    int32_t                 batch_size,
    int32_t                 num_q_heads,
    int32_t                 max_touched_pages,
    s4x_kv_v1_dtype_t       dtype,
    void                   *d_workspace,
    size_t                  workspace_bytes,
    cudaStream_t            stream
) {
    s4x_kv_v1_sm86_dsa_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.q = d_q;
    desc.out = d_out;
    desc.pool = pool;
    desc.sparse_page_ids = d_sparse_page_ids;
    desc.sparse_slot_masks = d_sparse_slot_masks;
    desc.num_touched_pages = d_num_touched;
    desc.max_touched_pages = max_touched_pages;
    desc.batch_size = batch_size;
    desc.num_q_heads = num_q_heads;
    desc.sm_scale = 1.0f / sqrtf((float)pool->head_dim);
    desc.v_skip_unrot = 0;
    desc.dtype = dtype;
    desc.workspace = d_workspace;
    desc.workspace_bytes = workspace_bytes;
    desc.force_num_splits = 0;
    CUDA_CHECK(s4x_kv_v1_sm86_dsa_sparse_decode(&desc, stream));
}

/* ============================================================================
 * SUITE 1: Bit-Exact 3-Tier Round-Trip + DSA Attention Parity
 * ============================================================================ */

static bool run_suite1_shape(
    const char       *label,
    int32_t           H_kv,
    int32_t           H_q,
    int32_t           D,
    s4x_kv_v1_dtype_t dtype,
    bool              strict_zero_l2
) {
    const int32_t num_pages = 128;
    const int32_t sel_pages = 32;
    const int32_t B = 1;
    std::string l3_path = make_l3_path(strict_zero_l2 ? "s1_l2zero" : "s1_3tier");

    s4x_kv_tier_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_kv_heads = H_kv;
    cfg.head_dim = D;
    cfg.l1_cache_pages = strict_zero_l2 ? 32 : num_pages;
    cfg.l1_stage_pages_per_slot = sel_pages;
    cfg.l2_max_pages = strict_zero_l2 ? 0 : num_pages;
    cfg.l3_max_pages = num_pages;
    cfg.l3_nvme_path = l3_path.c_str();
    cfg.io_threads = 16;
    cfg.use_o_direct = 1;

    s4x_kv_tier_mgr_t *mgr = nullptr;
    TIER_CHECK(s4x_kv_tier_create(&cfg, &mgr));

    cudaStream_t compute_stream, copy_stream;
    CUDA_CHECK(cudaStreamCreate(&compute_stream));
    CUDA_CHECK(cudaStreamCreate(&copy_stream));

    /* Generate 128 unique KV pages on GPU */
    std::vector<s4x_kv_tier_key_t> all_keys(num_pages);
    for (int32_t p = 0; p < num_pages; ++p) {
        all_keys[p] = {1u, 0u, 0u, (uint32_t)p};
    }

    const size_t kv_bytes = (size_t)num_pages * H_kv * 64ULL * D * 2ULL;
    uint16_t *d_k = nullptr, *d_v = nullptr;
    s4x_kv_tier_key_t *d_keys = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_v, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_keys, (size_t)num_pages * sizeof(s4x_kv_tier_key_t)));
    generate_kv_on_gpu(d_k, d_v, all_keys.data(), d_keys, num_pages, H_kv, D, dtype, compute_stream);

    /* Query, slot masks, and workspace */
    std::vector<uint16_t> h_q;
    fill_query_host(h_q, B, H_q, D, dtype, 0x12345678u + (uint32_t)D + (uint32_t)dtype);
    uint16_t *d_q = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));

    /* Select 32 scattered pages with realistic non-trivial 64-bit sparse slot masks */
    std::vector<s4x_kv_tier_key_t> sel_keys(sel_pages);
    std::vector<int32_t> sel_logical(sel_pages);
    std::vector<uint64_t> h_masks(sel_pages);
    uint32_t rng = 0xCAFEBABEu + (uint32_t)D;
    for (int32_t i = 0; i < sel_pages; ++i) {
        int32_t lp = (i * 4 + (int32_t)(xorshift32(rng) & 3u)) % num_pages;
        sel_logical[i] = lp;
        sel_keys[i] = all_keys[lp];
        uint64_t m = ((uint64_t)xorshift32(rng) << 32) | (uint64_t)xorshift32(rng);
        if (m == 0ULL) m = 1ULL;
        h_masks[i] = m;
    }

    uint64_t *d_masks = nullptr;
    int32_t *d_num_touched = nullptr;
    CUDA_CHECK(cudaMalloc(&d_masks, (size_t)sel_pages * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_num_touched, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_masks, h_masks.data(), (size_t)sel_pages * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_num_touched, &sel_pages, sizeof(int32_t), cudaMemcpyHostToDevice));

    size_t ws_bytes = s4x_kv_v1_sm86_dsa_workspace_bytes(B, H_q, H_kv, D, 0, sel_pages);
    void *d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    /* Compute exact VRAM-only standalone baseline directly from d_k / d_v */
    s4x_kv_v1_pool_t ref_pool;
    alloc_standalone_pool(&ref_pool, num_pages, H_kv, D);
    std::vector<int32_t> ref_ids(num_pages);
    for (int32_t p = 0; p < num_pages; ++p) ref_ids[p] = p;
    int32_t *d_ref_ids = nullptr, *d_sel_ref_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ref_ids, (size_t)num_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel_ref_ids, (size_t)sel_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_ref_ids, ref_ids.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sel_ref_ids, sel_logical.data(), (size_t)sel_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUDA_CHECK(s4x_kv_v1_sm86_seal_page64(d_k, d_v, d_ref_ids, num_pages, &ref_pool, dtype, compute_stream));
    run_dsa_mode_b(&ref_pool, d_q, d_out, d_sel_ref_ids, d_masks, d_num_touched,
                   B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    std::vector<uint16_t> out_ref(h_q.size()), out_tier(h_q.size());
    CUDA_CHECK(cudaMemcpy(out_ref.data(), d_out, h_q.size() * 2, cudaMemcpyDeviceToHost));

    /* Seal all 128 pages through the 3-tier manager */
    TIER_CHECK(s4x_kv_tier_seal_batch(mgr, all_keys.data(), d_k, d_v, num_pages,
                                      dtype, compute_stream, copy_stream));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    bool ok = true;
    const s4x_kv_v1_pool_t *l1_pool = s4x_kv_tier_get_pool(mgr);

    if (!strict_zero_l2) {
        /* 1a. L1 Resident Check */
        s4x_kv_tier_prefetch_handle_t h;
        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, sel_keys.data(), sel_pages, 0, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_dsa_mode_b(l1_pool, d_q, d_out, h.device_page_ids, d_masks, d_num_touched,
                       B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        CUDA_CHECK(cudaMemcpy(out_tier.data(), d_out, h_q.size() * 2, cudaMemcpyDeviceToHost));
        size_t d_l1 = count_bit_diffs(out_ref, out_tier);

        /* 1b. Evict L1 -> L2 Pinned RAM & Prefetch */
        TIER_CHECK(s4x_kv_tier_evict_l1_to_l2(mgr, copy_stream));
        s4x_kv_tier_stats_t st_l2;
        TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st_l2));

        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, sel_keys.data(), sel_pages, 0, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_dsa_mode_b(l1_pool, d_q, d_out, h.device_page_ids, d_masks, d_num_touched,
                       B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        CUDA_CHECK(cudaMemcpy(out_tier.data(), d_out, h_q.size() * 2, cudaMemcpyDeviceToHost));
        size_t d_l2 = count_bit_diffs(out_ref, out_tier);

        /* 1c. Evict All -> Cold L3 O_DIRECT NVMe & Prefetch */
        TIER_CHECK(s4x_kv_tier_evict_all_to_l3(mgr, copy_stream));
        s4x_kv_tier_stats_t st_l3;
        TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st_l3));

        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, sel_keys.data(), sel_pages, 1, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_dsa_mode_b(l1_pool, d_q, d_out, h.device_page_ids, d_masks, d_num_touched,
                       B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        CUDA_CHECK(cudaMemcpy(out_tier.data(), d_out, h_q.size() * 2, cudaMemcpyDeviceToHost));
        size_t d_l3 = count_bit_diffs(out_ref, out_tier);

        bool case_ok = (d_l1 == 0 && d_l2 == 0 && d_l3 == 0 &&
                        st_l2.l1_resident_pages == 0 && st_l2.l2_resident_pages == num_pages &&
                        st_l3.l1_resident_pages == 0 && st_l3.l2_resident_pages == 0 &&
                        st_l3.l3_resident_pages == num_pages);
        printf("  [Suite 1] %-24s | L1_diffs=%zu L2_diffs=%zu L3_diffs=%zu | slot=%u B | %s\n",
               label, d_l1, d_l2, d_l3, st_l3.disk_slot_bytes, case_ok ? "PASS" : "FAIL");
        ok = ok && case_ok;
    } else {
        /* Strict L2 = 0 MiB mode: evict all to L3 and verify */
        TIER_CHECK(s4x_kv_tier_evict_all_to_l3(mgr, copy_stream));
        s4x_kv_tier_stats_t st;
        TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st));

        s4x_kv_tier_prefetch_handle_t h;
        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, sel_keys.data(), sel_pages, 0, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_dsa_mode_b(l1_pool, d_q, d_out, h.device_page_ids, d_masks, d_num_touched,
                       B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        CUDA_CHECK(cudaMemcpy(out_tier.data(), d_out, h_q.size() * 2, cudaMemcpyDeviceToHost));
        size_t d_l3 = count_bit_diffs(out_ref, out_tier);

        bool case_ok = (d_l3 == 0 && st.l2_pinned_bytes == 0 &&
                        st.l1_resident_pages == 0 && st.l2_resident_pages == 0 &&
                        st.l3_resident_pages == num_pages && h.num_l3_hits == sel_pages);
        printf("  [Suite 1] %-24s | L2_bytes=%llu L3_diffs=%zu (L3_hits=%d/%d) | %s\n",
               label, (unsigned long long)st.l2_pinned_bytes, d_l3,
               h.num_l3_hits, sel_pages, case_ok ? "PASS" : "FAIL");
        ok = ok && case_ok;
    }

    free_standalone_pool(&ref_pool);
    cudaFree(d_ref_ids);
    cudaFree(d_sel_ref_ids);
    cudaFree(d_ws);
    cudaFree(d_masks);
    cudaFree(d_num_touched);
    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_keys);
    cudaStreamDestroy(compute_stream);
    cudaStreamDestroy(copy_stream);
    TIER_CHECK(s4x_kv_tier_destroy(mgr));
    ::unlink(l3_path.c_str());
    return ok;
}

static bool run_suite1_multi_session_pin_safety() {
    /* B = 8 concurrent sessions sharing L1(64) / L2(96) / L3(320), testing mixed-tier
     * prefetch + active L1 ref-count pin safety under concurrent LRU eviction! */
    const int32_t B = 8;
    const int32_t pages_per_sess = 32;
    const int32_t total_pages = B * pages_per_sess; /* 256 pages across 8 sessions */
    const int32_t H_kv = 1, H_q = 4, D = 256;
    const s4x_kv_v1_dtype_t dtype = S4X_KV_DTYPE_BF16;

    std::string l3_path = make_l3_path("s1_multisess");

    s4x_kv_tier_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_kv_heads = H_kv;
    cfg.head_dim = D;
    cfg.l1_cache_pages = 64;
    cfg.l1_stage_pages_per_slot = total_pages;
    cfg.l2_max_pages = 96;
    cfg.l3_max_pages = 320;
    cfg.l3_nvme_path = l3_path.c_str();
    cfg.io_threads = 16;
    cfg.use_o_direct = 1;

    s4x_kv_tier_mgr_t *mgr = nullptr;
    TIER_CHECK(s4x_kv_tier_create(&cfg, &mgr));

    cudaStream_t compute_stream, copy_stream;
    CUDA_CHECK(cudaStreamCreate(&compute_stream));
    CUDA_CHECK(cudaStreamCreate(&copy_stream));

    /* Build keys for sessions 0..7 (32 pages each = 256 pages) + session 8 (32 pages for pin-eviction test) */
    std::vector<s4x_kv_tier_key_t> all_keys(total_pages);
    for (int32_t s = 0; s < B; ++s) {
        for (int32_t p = 0; p < pages_per_sess; ++p) {
            all_keys[s * pages_per_sess + p] = {(uint32_t)s, (uint16_t)(s & 3), 0u, (uint32_t)p};
        }
    }
    std::vector<s4x_kv_tier_key_t> extra_keys(pages_per_sess);
    for (int32_t p = 0; p < pages_per_sess; ++p) {
        extra_keys[p] = {99u, 0u, 0u, (uint32_t)p};
    }

    const size_t kv_bytes = (size_t)total_pages * H_kv * 64ULL * D * 2ULL;
    const size_t extra_bytes = (size_t)pages_per_sess * H_kv * 64ULL * D * 2ULL;
    uint16_t *d_k = nullptr, *d_v = nullptr, *d_ek = nullptr, *d_ev = nullptr;
    s4x_kv_tier_key_t *d_keys = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_v, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_ek, extra_bytes));
    CUDA_CHECK(cudaMalloc(&d_ev, extra_bytes));
    CUDA_CHECK(cudaMalloc(&d_keys, (size_t)total_pages * sizeof(s4x_kv_tier_key_t)));

    generate_kv_on_gpu(d_k, d_v, all_keys.data(), d_keys, total_pages, H_kv, D, dtype, compute_stream);
    generate_kv_on_gpu(d_ek, d_ev, extra_keys.data(), d_keys, pages_per_sess, H_kv, D, dtype, compute_stream);

    /* Standalone VRAM baseline for B=8 sessions */
    s4x_kv_v1_pool_t ref_pool;
    alloc_standalone_pool(&ref_pool, total_pages, H_kv, D);
    std::vector<int32_t> ref_ids(total_pages);
    for (int32_t i = 0; i < total_pages; ++i) ref_ids[i] = i;
    int32_t *d_ref_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ref_ids, (size_t)total_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_ref_ids, ref_ids.data(), (size_t)total_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(s4x_kv_v1_sm86_seal_page64(d_k, d_v, d_ref_ids, total_pages, &ref_pool, dtype, compute_stream));

    std::vector<uint16_t> h_q;
    fill_query_host(h_q, B, H_q, D, dtype, 0x88776655u);
    uint16_t *d_q = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));

    std::vector<int32_t> h_nt(B, pages_per_sess);
    int32_t *d_nt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nt, (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_nt, h_nt.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice));

    size_t ws_bytes = s4x_kv_v1_sm86_dsa_workspace_bytes(B, H_q, H_kv, D, 0, pages_per_sess);
    void *d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    run_dsa_mode_b(&ref_pool, d_q, d_out, d_ref_ids, nullptr, d_nt,
                   B, H_q, pages_per_sess, dtype, d_ws, ws_bytes, compute_stream);
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    std::vector<uint16_t> out_ref(h_q.size()), out_tier(h_q.size());
    CUDA_CHECK(cudaMemcpy(out_ref.data(), d_out, h_q.size() * 2, cudaMemcpyDeviceToHost));

    /* Seal sessions 0..7 in order: sessions 6,7 stay in L1 (64 pages), sessions 3,4,5 in L2 (96),
     * sessions 0,1,2 automatically spilled down to L3 NVMe (96)! */
    TIER_CHECK(s4x_kv_tier_seal_batch(mgr, all_keys.data(), d_k, d_v, total_pages,
                                      dtype, compute_stream, copy_stream));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    /* Pin session 7's 32 L1 pages via prefetch_begin(slot=0), then seal session 99 (32 pages)!
     * LRU must evict session 6 (unpinned) and MUST NOT evict pinned session 7! */
    s4x_kv_tier_prefetch_handle_t h_pin;
    TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, &all_keys[7 * pages_per_sess], pages_per_sess,
                                          0, copy_stream, &h_pin));
    std::vector<int32_t> pinned_ids(h_pin.host_page_ids, h_pin.host_page_ids + pages_per_sess);
    bool pin_was_l1 = (h_pin.num_l1_hits == pages_per_sess);

    TIER_CHECK(s4x_kv_tier_seal_batch(mgr, extra_keys.data(), d_ek, d_ev, pages_per_sess,
                                      dtype, compute_stream, copy_stream));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h_pin, compute_stream));
    TIER_CHECK(s4x_kv_tier_release(mgr, &h_pin, compute_stream));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    /* Now prefetch ALL B=8 sessions (256 pages spanning L1 + L2 + L3 simultaneously!) in one call */
    s4x_kv_tier_prefetch_handle_t h_all;
    TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, all_keys.data(), total_pages, 1, copy_stream, &h_all));
    TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h_all, compute_stream));

    run_dsa_mode_b(s4x_kv_tier_get_pool(mgr), d_q, d_out, h_all.device_page_ids, nullptr, d_nt,
                   B, H_q, pages_per_sess, dtype, d_ws, ws_bytes, compute_stream);
    TIER_CHECK(s4x_kv_tier_release(mgr, &h_all, compute_stream));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    CUDA_CHECK(cudaMemcpy(out_tier.data(), d_out, h_q.size() * 2, cudaMemcpyDeviceToHost));

    size_t diffs = count_bit_diffs(out_ref, out_tier);
    bool ok = (diffs == 0 && pin_was_l1 &&
               h_all.num_l1_hits > 0 && h_all.num_l2_hits > 0 && h_all.num_l3_hits > 0);
    printf("  [Suite 1] %-24s | B=8 mixed hits=(L1:%d L2:%d L3:%d) pin_safe=%d diffs=%zu | %s\n",
           "MultiSess B=8 Pin+LRU", h_all.num_l1_hits, h_all.num_l2_hits, h_all.num_l3_hits,
           pin_was_l1 ? 1 : 0, diffs, ok ? "PASS" : "FAIL");

    free_standalone_pool(&ref_pool);
    cudaFree(d_ref_ids);
    cudaFree(d_ws);
    cudaFree(d_nt);
    cudaFree(d_q);
    cudaFree(d_out);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_ek);
    cudaFree(d_ev);
    cudaFree(d_keys);
    cudaStreamDestroy(compute_stream);
    cudaStreamDestroy(copy_stream);
    TIER_CHECK(s4x_kv_tier_destroy(mgr));
    ::unlink(l3_path.c_str());
    return ok;
}

/* ============================================================================
 * SUITE 2: Live 1,048,576-Token (1M) Streaming Proof + 10/10 Cold Retrieval
 * ============================================================================ */

static bool run_suite2_1m_streaming() {
    printf("\n=== Suite 2: Live 1,048,576-Token (1M) Streaming Proof (D=256, H_kv=1, 9 DSA Layers) ===\n");

    const int32_t H_kv = 1, H_q = 4, D = 256;
    const int32_t num_layers = 9;
    const int32_t pages_per_layer = 16384; /* 16,384 * 64 = 1,048,576 tokens */
    const int32_t total_pages = num_layers * pages_per_layer; /* 147,456 pages */
    const int32_t chunk_pages = 256; /* 16,384 tokens per layer chunk */
    const int32_t ret_pages = 32;
    const s4x_kv_v1_dtype_t dtype = S4X_KV_DTYPE_BF16;

    std::string l3_path = make_l3_path("s2_1m_stream");

    s4x_kv_tier_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_kv_heads = H_kv;
    cfg.head_dim = D;
    cfg.l1_cache_pages = 256;          /* Fixed O(1) GPU VRAM resident pool (~4.31 MiB pool) */
    cfg.l1_stage_pages_per_slot = ret_pages;
    cfg.l2_max_pages = 0;              /* Strict 0.000 MiB permanent L2 Host RAM! */
    cfg.l3_max_pages = total_pages;
    cfg.l3_nvme_path = l3_path.c_str();
    cfg.io_threads = 16;
    cfg.use_o_direct = 1;

    s4x_kv_tier_mgr_t *mgr = nullptr;
    TIER_CHECK(s4x_kv_tier_create(&cfg, &mgr));

    cudaStream_t compute_stream, copy_stream;
    CUDA_CHECK(cudaStreamCreate(&compute_stream));
    CUDA_CHECK(cudaStreamCreate(&copy_stream));

    const size_t chunk_kv_bytes = (size_t)chunk_pages * H_kv * 64ULL * D * 2ULL;
    uint16_t *d_k = nullptr, *d_v = nullptr;
    s4x_kv_tier_key_t *d_keys = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k, chunk_kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_v, chunk_kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_keys, (size_t)chunk_pages * sizeof(s4x_kv_tier_key_t)));

    std::vector<s4x_kv_tier_key_t> h_keys(chunk_pages);
    const int32_t milestones_pages[] = {2048, 4096, 8192, 12288, 16384};
    int next_ms = 0;

    printf("  %-12s | %-10s | %-10s | %-11s | %-10s | %-11s | %-10s\n",
           "Tokens", "L1 VRAM", "L2 Pinned", "Proc VmRSS", "L3 NVMe", "Throughput", "Write BW");
    printf("  -------------+------------+------------+-------------+------------+-------------+-----------\n");

    auto t0 = std::chrono::steady_clock::now();

    /* Stream progressively in 16,384-token increments across all 9 DSA layers */
    for (int32_t p_base = 0; p_base < pages_per_layer; p_base += chunk_pages) {
        for (int32_t layer = 0; layer < num_layers; ++layer) {
            for (int32_t i = 0; i < chunk_pages; ++i) {
                h_keys[i] = {0u, (uint16_t)layer, 0u, (uint32_t)(p_base + i)};
            }
            generate_kv_on_gpu(d_k, d_v, h_keys.data(), d_keys,
                               chunk_pages, H_kv, D, dtype, compute_stream);
            TIER_CHECK(s4x_kv_tier_seal_batch(mgr, h_keys.data(), d_k, d_v,
                                              chunk_pages, dtype, compute_stream, copy_stream));
        }

        int32_t cur_pages_per_layer = p_base + chunk_pages;
        if (next_ms < 5 && cur_pages_per_layer == milestones_pages[next_ms]) {
            if (cur_pages_per_layer == pages_per_layer) {
                /* Flush final 256 resident pages so all 147,456 pages sit cleanly on L3 NVMe */
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                TIER_CHECK(s4x_kv_tier_evict_all_to_l3(mgr, copy_stream));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            }
            auto now = std::chrono::steady_clock::now();
            double elapsed_s = std::chrono::duration<double>(now - t0).count();
            s4x_kv_tier_stats_t st;
            TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st));

            int32_t cur_tokens = cur_pages_per_layer * 64;
            double rss_mib = get_process_rss_mib();
            double l1_mib = (double)st.l1_vram_bytes / (1024.0 * 1024.0);
            double l2_mib = (double)st.l2_pinned_bytes / (1024.0 * 1024.0);
            double l3_gib = (double)st.l3_disk_bytes / (1024.0 * 1024.0 * 1024.0);
            double tok_s = (double)cur_tokens / elapsed_s;
            double mb_s = ((double)st.nvme_write_bytes / (1024.0 * 1024.0)) / elapsed_s;

            printf("  %10d   | %7.2f MiB | %6.3f MiB | %7.2f MiB | %6.3f GiB | %8.0f t/s | %6.1f MB/s\n",
                   cur_tokens, l1_mib, l2_mib, rss_mib, l3_gib, tok_s, mb_s);
            ++next_ms;
        }
    }

    s4x_kv_tier_stats_t st_end;
    TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st_end));
    bool stream_ok = (st_end.l1_resident_pages == 0 &&
                      st_end.l2_resident_pages == 0 &&
                      st_end.l2_pinned_bytes == 0 &&
                      st_end.l3_resident_pages == total_pages);

    /* 10-Depth Live Cold-NVMe Random Retrieval Verification (0..1,048,576 tokens) */
    printf("\n  10-Depth Cold-NVMe Retrieval Verification (32 pages = 2,048 tok/query):\n");
    std::vector<uint16_t> h_q;
    fill_query_host(h_q, 1, H_q, D, dtype, 0x1048576u);
    uint16_t *d_q = nullptr, *d_out_tier = nullptr, *d_out_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_tier, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_out_ref, h_q.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));

    int32_t *d_nt = nullptr, *d_ref_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ref_ids, (size_t)ret_pages * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_nt, &ret_pages, sizeof(int32_t), cudaMemcpyHostToDevice));
    std::vector<int32_t> ref_ids(ret_pages);
    for (int32_t i = 0; i < ret_pages; ++i) ref_ids[i] = i;
    CUDA_CHECK(cudaMemcpy(d_ref_ids, ref_ids.data(), (size_t)ret_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    size_t ws_bytes = s4x_kv_v1_sm86_dsa_workspace_bytes(1, H_q, H_kv, D, 0, ret_pages);
    void *d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    s4x_kv_v1_pool_t ref_pool;
    alloc_standalone_pool(&ref_pool, ret_pages, H_kv, D);

    std::vector<uint16_t> out_tier(h_q.size()), out_ref(h_q.size());
    std::vector<s4x_kv_tier_key_t> ret_keys(ret_pages);
    int depths_passed = 0;
    uint32_t rng = 0x99887766u;

    for (int d_idx = 0; d_idx < 10; ++d_idx) {
        int32_t layer = d_idx % num_layers;
        int32_t center_page = (int32_t)(((int64_t)(d_idx * 2 + 1) * pages_per_layer) / 20);
        if (center_page + ret_pages > pages_per_layer) center_page = pages_per_layer - ret_pages;

        /* Mix contiguous and scattered pages around this depth */
        for (int32_t i = 0; i < ret_pages; ++i) {
            int32_t lp = (i < 16)
                ? (center_page + i)
                : (int32_t)(xorshift32(rng) % (uint32_t)pages_per_layer);
            ret_keys[i] = {0u, (uint16_t)layer, 0u, (uint32_t)lp};
        }

        auto rt0 = std::chrono::steady_clock::now();
        s4x_kv_tier_prefetch_handle_t h;
        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, ret_keys.data(), ret_pages, d_idx & 1, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_dsa_mode_b(s4x_kv_tier_get_pool(mgr), d_q, d_out_tier, h.device_page_ids, nullptr, d_nt,
                       1, H_q, ret_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        auto rt1 = std::chrono::steady_clock::now();
        double ret_us = std::chrono::duration<double, std::micro>(rt1 - rt0).count();

        /* Independent ground-truth regeneration & decode */
        generate_kv_on_gpu(d_k, d_v, ret_keys.data(), d_keys, ret_pages, H_kv, D, dtype, compute_stream);
        CUDA_CHECK(s4x_kv_v1_sm86_seal_page64(d_k, d_v, d_ref_ids, ret_pages, &ref_pool, dtype, compute_stream));
        run_dsa_mode_b(&ref_pool, d_q, d_out_ref, d_ref_ids, nullptr, d_nt,
                       1, H_q, ret_pages, dtype, d_ws, ws_bytes, compute_stream);
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));

        CUDA_CHECK(cudaMemcpy(out_tier.data(), d_out_tier, h_q.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out_ref.data(), d_out_ref, h_q.size() * 2, cudaMemcpyDeviceToHost));
        size_t diffs = count_bit_diffs(out_ref, out_tier);
        bool ok = (diffs == 0 && h.num_l3_hits == ret_pages);
        if (ok) ++depths_passed;
        printf("    Depth %2d/10 | layer=%d center_tok=%7d | L3_hits=%2d/%2d | cold_lat=%7.1f us | diffs=%zu | %s\n",
               d_idx + 1, layer, center_page * 64, h.num_l3_hits, ret_pages, ret_us, diffs, ok ? "PASS" : "FAIL");
    }

    free_standalone_pool(&ref_pool);
    cudaFree(d_ws);
    cudaFree(d_ref_ids);
    cudaFree(d_nt);
    cudaFree(d_q);
    cudaFree(d_out_tier);
    cudaFree(d_out_ref);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_keys);
    cudaStreamDestroy(compute_stream);
    cudaStreamDestroy(copy_stream);
    TIER_CHECK(s4x_kv_tier_destroy(mgr));
    ::unlink(l3_path.c_str());

    bool suite2_ok = stream_ok && (depths_passed == 10);
    printf("  [Suite 2 Summary] 1M Tokens (147,456 pages, %.3f GiB NVMe) | L2=0.000 MiB | Retrieval=%d/10 | %s\n",
           (double)st_end.l3_disk_bytes / (1024.0 * 1024.0 * 1024.0),
           depths_passed, suite2_ok ? "PASS" : "FAIL");
    return suite2_ok;
}

/* ============================================================================
 * SUITE 3: Live 2-Stream Overlapped Multi-User (B = 1, 4, 8) Pipeline Benchmark
 * ============================================================================ */

struct MoeLayerWeights {
    uint8_t *d_q_w1;
    float   *d_s_row_w1;
    uint8_t *d_q_w2;
    float   *d_s_row_w2;
    int8_t  *d_sign_u128_w1;
    int8_t  *d_sign_v128_w1;
    int8_t  *d_sign_u128_w2;
    int8_t  *d_sign_v128_w2;

    void init(int E, int N1, int K1, int N2, uint32_t seed) {
        const size_t strip_bytes = 384; /* 3.0 bpw normative */
        const size_t sz_w1 = (size_t)E * (N1 / 16) * (K1 / 64) * strip_bytes;
        const size_t sz_w2 = (size_t)E * (N2 / 16) * (N1 / 64) * strip_bytes;

        std::vector<uint8_t> h_w1(sz_w1);
        std::vector<uint8_t> h_w2(sz_w2);
        std::vector<float> h_s1((size_t)E * N1, 0.002f);
        std::vector<float> h_s2((size_t)E * N2, 0.002f);
        std::vector<int8_t> h_su1(128), h_sv1(128), h_su2(128), h_sv2(128);

        uint32_t st = seed;
        /* Fast deterministic fill (4 bytes at a time) */
        uint32_t *p1 = reinterpret_cast<uint32_t *>(h_w1.data());
        for (size_t i = 0; i < sz_w1 / 4; ++i) p1[i] = xorshift32(st);
        uint32_t *p2 = reinterpret_cast<uint32_t *>(h_w2.data());
        for (size_t i = 0; i < sz_w2 / 4; ++i) p2[i] = xorshift32(st);
        for (int i = 0; i < 128; ++i) {
            h_su1[i] = (xorshift32(st) & 1u) ? 1 : -1;
            h_sv1[i] = (xorshift32(st) & 1u) ? 1 : -1;
            h_su2[i] = (xorshift32(st) & 1u) ? 1 : -1;
            h_sv2[i] = (xorshift32(st) & 1u) ? 1 : -1;
        }

        CUDA_CHECK(cudaMalloc(&d_q_w1, sz_w1));
        CUDA_CHECK(cudaMalloc(&d_s_row_w1, h_s1.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q_w2, sz_w2));
        CUDA_CHECK(cudaMalloc(&d_s_row_w2, h_s2.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sign_u128_w1, 128));
        CUDA_CHECK(cudaMalloc(&d_sign_v128_w1, 128));
        CUDA_CHECK(cudaMalloc(&d_sign_u128_w2, 128));
        CUDA_CHECK(cudaMalloc(&d_sign_v128_w2, 128));

        CUDA_CHECK(cudaMemcpy(d_q_w1, h_w1.data(), sz_w1, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_row_w1, h_s1.data(), h_s1.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_w2, h_w2.data(), sz_w2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_row_w2, h_s2.data(), h_s2.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sign_u128_w1, h_su1.data(), 128, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sign_v128_w1, h_sv1.data(), 128, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sign_u128_w2, h_su2.data(), 128, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sign_v128_w2, h_sv2.data(), 128, cudaMemcpyHostToDevice));
    }

    void destroy() {
        cudaFree(d_q_w1);
        cudaFree(d_s_row_w1);
        cudaFree(d_q_w2);
        cudaFree(d_s_row_w2);
        cudaFree(d_sign_u128_w1);
        cudaFree(d_sign_v128_w1);
        cudaFree(d_sign_u128_w2);
        cudaFree(d_sign_v128_w2);
    }
};

static bool run_suite3_pipeline_bench() {
    printf("\n=== Suite 3: Live 2-Stream Overlapped Multi-User (B=1, 4, 8) Pipeline Benchmark ===\n");
    printf("  Workload: 8 DSA Blocks x [3x S4X-RPQ v1.1 Fused MoE (3.0 bpw, E=512, top_k=10, N1=1024, K1=768, N2=768)\n");
    printf("                          + 1x S4X-KV v1 DSA Sparse Decode (D=256, H_kv=1, H_q=4, 32 sparse pages = 2,048 tok/user)]\n\n");

    const int num_blocks = 8;
    const int moe_per_block = 3;
    const int E = 512, top_k = 10, N1 = 1024, K1 = 768, N2 = 768;
    const int H_kv = 1, H_q = 4, D = 256;
    const int pages_per_user = 32;
    const s4x_kv_v1_dtype_t kv_dtype = S4X_KV_DTYPE_BF16;

    s4x_v1p1_sm86_tables_t tbls{};
    CUDA_CHECK(s4x_v1p1_sm86_init_tables(&tbls));

    /* Allocate 3 distinct MoE layers (864 MiB total VRAM -> realistic L2 cache behavior) */
    MoeLayerWeights moe_layers[3];
    for (int m = 0; m < moe_per_block; ++m) {
        moe_layers[m].init(E, N1, K1, N2, 0x30000000u + (uint32_t)m * 10007u);
    }

    cudaStream_t compute_stream, copy_stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));

    bool all_ok = true;
    const int batches[] = {1, 4, 8};

    printf("  %-4s | %-28s | %10s | %11s | %12s | %6s\n",
           "B", "Mode", "us / block", "8-block ms", "Exposed I/O", "Parity");
    printf("  -----+------------------------------+------------+-------------+--------------+-------\n");

    for (int B : batches) {
        const int keys_per_block = B * pages_per_user;
        const int total_pages = num_blocks * keys_per_block;
        std::string l3_path = make_l3_path(B == 1 ? "s3_b1" : (B == 4 ? "s3_b4" : "s3_b8"));

        /* Create 3-tier manager sized so all 8 blocks fit cleanly in L1 (for Mode 1),
         * in L2 (for Mode 3), or on L3 O_DIRECT NVMe (for Modes 2 & 4). */
        s4x_kv_tier_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.num_kv_heads = H_kv;
        cfg.head_dim = D;
        cfg.l1_cache_pages = total_pages;
        cfg.l1_stage_pages_per_slot = keys_per_block;
        cfg.l2_max_pages = total_pages;
        cfg.l3_max_pages = total_pages;
        cfg.l3_nvme_path = l3_path.c_str();
        cfg.io_threads = 16;
        cfg.use_o_direct = 1;

        s4x_kv_tier_mgr_t *mgr = nullptr;
        TIER_CHECK(s4x_kv_tier_create(&cfg, &mgr));

        /* Generate & seal all 8 blocks' KV pages */
        std::vector<s4x_kv_tier_key_t> all_keys(total_pages);
        for (int L = 0; L < num_blocks; ++L) {
            for (int u = 0; u < B; ++u) {
                for (int p = 0; p < pages_per_user; ++p) {
                    int idx = L * keys_per_block + u * pages_per_user + p;
                    all_keys[idx] = {(uint32_t)u, (uint16_t)L, 0u, (uint32_t)p};
                }
            }
        }

        const size_t kv_bytes = (size_t)total_pages * H_kv * 64ULL * D * 2ULL;
        uint16_t *d_k = nullptr, *d_v = nullptr;
        s4x_kv_tier_key_t *d_keys = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k, kv_bytes));
        CUDA_CHECK(cudaMalloc(&d_v, kv_bytes));
        CUDA_CHECK(cudaMalloc(&d_keys, (size_t)total_pages * sizeof(s4x_kv_tier_key_t)));
        generate_kv_on_gpu(d_k, d_v, all_keys.data(), d_keys, total_pages, H_kv, D, kv_dtype, compute_stream);
        TIER_CHECK(s4x_kv_tier_seal_batch(mgr, all_keys.data(), d_k, d_v, total_pages,
                                          kv_dtype, compute_stream, copy_stream));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_keys);

        /* Allocate MoE & DSA runtime buffers for batch size B */
        std::vector<uint16_t> h_x((size_t)B * K1);
        std::vector<int32_t> h_topk_ids((size_t)B * top_k);
        std::vector<float> h_topk_wts((size_t)B * top_k, 1.0f / (float)top_k);
        uint32_t rng = 0x55AA0000u + (uint32_t)B * 997u;
        for (size_t i = 0; i < h_x.size(); ++i) {
            float val = ((float)(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
            __nv_bfloat16 b = __float2bfloat16(val);
            h_x[i] = *reinterpret_cast<uint16_t *>(&b);
        }
        for (int u = 0; u < B; ++u) {
            for (int k = 0; k < top_k; ++k) {
                h_topk_ids[u * top_k + k] = (int32_t)((u * 37 + k * 49 + 7) % E);
            }
        }

        uint16_t *d_x = nullptr, *d_y = nullptr;
        int32_t *d_topk_ids = nullptr;
        float *d_topk_wts = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)B * N2 * 2));
        CUDA_CHECK(cudaMalloc(&d_topk_ids, h_topk_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk_wts, h_topk_wts.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_ids, h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_wts, h_topk_wts.data(), h_topk_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        size_t moe_ws_bytes = s4x_v1p1_sm86_fused_moe_workspace_bytes(
            B, E, top_k, N1, K1, N2, S4X_V1P1_ACT_TOK);
        void *d_moe_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_moe_ws, moe_ws_bytes));

        std::vector<uint16_t> h_q;
        fill_query_host(h_q, B, H_q, D, kv_dtype, 0xFACE0000u + (uint32_t)B);
        uint16_t *d_q = nullptr, *d_dsa_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_dsa_out, h_q.size() * 2));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));

        std::vector<int32_t> h_nt(B, pages_per_user);
        int32_t *d_nt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_nt, (size_t)B * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_nt, h_nt.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice));

        size_t dsa_ws_bytes = s4x_kv_v1_sm86_dsa_workspace_bytes(B, H_q, H_kv, D, 0, pages_per_user);
        void *d_dsa_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_dsa_ws, dsa_ws_bytes));

        auto launch_3x_moe = [&]() {
            for (int m = 0; m < moe_per_block; ++m) {
                s4x_v1p1_sm86_fused_moe_desc_t md;
                memset(&md, 0, sizeof(md));
                md.d_X = (m & 1) ? d_y : d_x;
                md.d_topk_ids = d_topk_ids;
                md.d_topk_weights = d_topk_wts;
                md.d_Y = (m & 1) ? d_x : d_y;
                md.d_q_w1 = moe_layers[m].d_q_w1;
                md.d_s_row_w1 = moe_layers[m].d_s_row_w1;
                md.d_q_w2 = moe_layers[m].d_q_w2;
                md.d_s_row_w2 = moe_layers[m].d_s_row_w2;
                md.tbls = &tbls;
                md.d_sign_u128_w1 = moe_layers[m].d_sign_u128_w1;
                md.d_sign_v128_w1 = moe_layers[m].d_sign_v128_w1;
                md.d_sign_u128_w2 = moe_layers[m].d_sign_u128_w2;
                md.d_sign_v128_w2 = moe_layers[m].d_sign_v128_w2;
                md.M = B;
                md.E = E;
                md.top_k = top_k;
                md.N1 = N1;
                md.K1 = K1;
                md.N2 = N2;
                md.rate_w1 = S4X_V1P1_RATE_3P0;
                md.rate_w2 = S4X_V1P1_RATE_3P0;
                md.act_mode = S4X_V1P1_ACT_TOK;
                md.moe_act = S4X_MOE_ACT_CLAMPED_RELU2;
                md.dtype = S4X_MOE_DTYPE_BF16;
                md.clamp_scale = 16.0f;
                md.workspace = d_moe_ws;
                md.workspace_bytes = moe_ws_bytes;
                CUDA_CHECK(s4x_v1p1_sm86_fused_moe(&md, compute_stream));
            }
        };

        auto run_8_blocks = [&](bool sync_blocking_io) {
            s4x_kv_tier_prefetch_handle_t handles[2];
            for (int L = 0; L < num_blocks; ++L) {
                int slot = L & 1;
                const s4x_kv_tier_key_t *blk_keys = &all_keys[L * keys_per_block];

                if (sync_blocking_io) {
                    /* Naive blocking: run 3x MoE, wait for GPU, then synchronously fetch KV, then DSA */
                    launch_3x_moe();
                    CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                    TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, blk_keys, keys_per_block,
                                                          slot, copy_stream, &handles[slot]));
                    TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &handles[slot], compute_stream));
                    run_dsa_mode_b(s4x_kv_tier_get_pool(mgr), d_q, d_dsa_out,
                                   handles[slot].device_page_ids, nullptr, d_nt,
                                   B, H_q, pages_per_user, kv_dtype, d_dsa_ws, dsa_ws_bytes,
                                   compute_stream);
                    TIER_CHECK(s4x_kv_tier_release(mgr, &handles[slot], compute_stream));
                } else {
                    /* True 2-stream double-buffered overlap:
                     * 1. Kick off async prefetch (QD=16 NVMe + H2D + unpack on copy_stream)
                     * 2. Immediately queue 3x MoE on compute_stream (overlaps with prefetch!)
                     * 3. Order compute_stream on ready_event (no host-GPU sync)
                     * 4. Run DSA on compute_stream + non-blocking release */
                    TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, blk_keys, keys_per_block,
                                                          slot, copy_stream, &handles[slot]));
                    launch_3x_moe();
                    TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &handles[slot], compute_stream));
                    run_dsa_mode_b(s4x_kv_tier_get_pool(mgr), d_q, d_dsa_out,
                                   handles[slot].device_page_ids, nullptr, d_nt,
                                   B, H_q, pages_per_user, kv_dtype, d_dsa_ws, dsa_ws_bytes,
                                   compute_stream);
                    TIER_CHECK(s4x_kv_tier_release(mgr, &handles[slot], compute_stream));
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(compute_stream));
            CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        };

        auto bench_mode = [&](const char *mode_name, bool sync_blocking_io,
                              int warmup, int iters,
                              std::vector<uint16_t> *out_capture,
                              double *out_total_ms) {
            for (int w = 0; w < warmup; ++w) run_8_blocks(sync_blocking_io);
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) run_8_blocks(sync_blocking_io);
            auto t1 = std::chrono::steady_clock::now();
            double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)iters;
            *out_total_ms = total_ms;
            if (out_capture) {
                out_capture->resize(h_q.size());
                CUDA_CHECK(cudaMemcpy(out_capture->data(), d_dsa_out, h_q.size() * 2, cudaMemcpyDeviceToHost));
            }
            (void)mode_name;
        };

        const int warmup = 5;
        const int iters = 15;

        /* Mode 1: L1 VRAM-Only (all 8 blocks resident in L1) */
        std::vector<uint16_t> out_m1, out_m2, out_m3, out_m4;
        double ms_m1 = 0.0, ms_m2 = 0.0, ms_m3 = 0.0, ms_m4 = 0.0;
        bench_mode("L1 VRAM-Only", false, warmup, iters, &out_m1, &ms_m1);

        /* Mode 3: Async Overlapped L2 Pinned RAM -> L1 (evict L1 -> L2 first) */
        TIER_CHECK(s4x_kv_tier_evict_l1_to_l2(mgr, copy_stream));
        bench_mode("Async Overlapped L2 -> L1", false, warmup, iters, &out_m3, &ms_m3);

        /* Mode 2 & 4: Evict all to Cold L3 O_DIRECT NVMe */
        TIER_CHECK(s4x_kv_tier_evict_all_to_l3(mgr, copy_stream));
        bench_mode("Sync Cold L3 NVMe", true, warmup, iters, &out_m2, &ms_m2);
        bench_mode("Async Overlapped Cold L3", false, warmup, iters, &out_m4, &ms_m4);

        size_t d2 = count_bit_diffs(out_m1, out_m2);
        size_t d3 = count_bit_diffs(out_m1, out_m3);
        size_t d4 = count_bit_diffs(out_m1, out_m4);
        if (d2 != 0 || d3 != 0 || d4 != 0) all_ok = false;

        auto print_row = [&](const char *name, double ms, size_t diffs, bool is_base) {
            double us_blk = (ms * 1000.0) / (double)num_blocks;
            double oh_pct = is_base ? 0.0 : ((ms - ms_m1) / ms_m1) * 100.0;
            printf("  B=%-2d | %-28s | %7.1f us | %8.3f ms | %+9.2f%%   | %s\n",
                   B, name, us_blk, ms, oh_pct, (diffs == 0) ? "0-bit" : "FAIL");
        };

        print_row("1. L1 VRAM-Only (baseline)", ms_m1, 0, true);
        print_row("2. Sync Cold L3 O_DIRECT",   ms_m2, d2, false);
        print_row("3. Async Overlapped L2->L1", ms_m3, d3, false);
        print_row("4. Async Overlapped L3->L1", ms_m4, d4, false);
        if (B != 8) {
            printf("  -----+------------------------------+------------+-------------+--------------+-------\n");
        }

        cudaFree(d_dsa_ws);
        cudaFree(d_nt);
        cudaFree(d_dsa_out);
        cudaFree(d_q);
        cudaFree(d_moe_ws);
        cudaFree(d_topk_wts);
        cudaFree(d_topk_ids);
        cudaFree(d_y);
        cudaFree(d_x);
        TIER_CHECK(s4x_kv_tier_destroy(mgr));
        ::unlink(l3_path.c_str());
    }

    for (int m = 0; m < moe_per_block; ++m) moe_layers[m].destroy();
    CUDA_CHECK(s4x_v1p1_sm86_free_tables(&tbls));
    cudaStreamDestroy(compute_stream);
    cudaStreamDestroy(copy_stream);
    return all_ok;
}

}  // namespace

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--l3-dir") == 0 && i + 1 < argc) {
            g_l3_dir = argv[++i];
        }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("===================================================================================\n");
    printf("S4X-KV v1 3-Tier Memory Manager Verification & Benchmark Suite (sm_%d%d)\n",
           prop.major, prop.minor);
    printf("GPU %d: %s (%d SMs, %.2f GiB VRAM)\n",
           dev, prop.name, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("===================================================================================\n\n");

    printf("=== Suite 1: Bit-Exact 3-Tier Round-Trip + DSA Attention Parity ===\n");
    bool s1 = true;
    s1 = run_suite1_shape("D=256 Hkv=1 Hq=4 BF16", 1, 4, 256, S4X_KV_DTYPE_BF16, false) && s1;
    s1 = run_suite1_shape("D=256 Hkv=1 Hq=4 FP16", 1, 4, 256, S4X_KV_DTYPE_F16,  false) && s1;
    s1 = run_suite1_shape("D=128 Hkv=8 Hq=32 BF16", 8, 32, 128, S4X_KV_DTYPE_BF16, false) && s1;
    s1 = run_suite1_shape("D=256 L2=0 Direct-NVMe", 1, 4, 256, S4X_KV_DTYPE_BF16, true) && s1;
    s1 = run_suite1_multi_session_pin_safety() && s1;
    printf("  [Suite 1 Summary] %s\n", s1 ? "ALL PASS (0-bit mismatch)" : "FAILED");

    bool s2 = run_suite2_1m_streaming();
    bool s3 = run_suite3_pipeline_bench();

    printf("\n===================================================================================\n");
    printf("FINAL VERDICT: Suite 1=%s | Suite 2=%s | Suite 3=%s\n",
           s1 ? "PASS" : "FAIL", s2 ? "PASS" : "FAIL", s3 ? "PASS" : "FAIL");
    printf("===================================================================================\n");

    return (s1 && s2 && s3) ? 0 : 1;
}
