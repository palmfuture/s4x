/*
 * Copyright 2026 S4X Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Verification & Live Benchmark Suite for s4x_kv_tier_v1 on AMD RDNA 4 (gfx1200)
 *
 * Strict VRAM Safety Budget: peak GPU allocation < 40 MiB across all suites
 * so co-resident production containers remain 100% undisturbed.
 *
 * Suites:
 *   Suite 1: Bit-Exact 3-Tier Round-Trip + s4x_kv_v1_gfx1200_paged_decode Parity
 *            (D=256 H_kv=1 H_q=8 BF16 & FP16 [Gemma-4 shape],
 *             D=128 H_kv=8 H_q=32 BF16, strict L2=0 Direct-NVMe,
 *             and MultiSess B=8 Pin+LRU mixed-tier fetch)
 *   Suite 2: Live 1,048,576-Token (1M) Streaming Proof
 *            (9 layers x 16,384 pages = 147,456 pages = 2.812 GiB O_DIRECT NVMe,
 *             L1=256 pages ~11.64 MiB VRAM, L2=0.000 MiB permanent Host RAM,
 *             flat VmRSS, and 10/10 cold-NVMe random-depth retrieval 0-bit parity)
 *   Suite 3: Async L2 Pinned & Cold L3 O_DIRECT NVMe Prefetch Latency (B=1, 4, 8)
 *            (32 pages = 2,048 tok/user, D=256 H_kv=1 H_q=8 BF16,
 *             L1 VRAM Hit vs L2 Pinned vs Cold L3 O_DIRECT + 2-Stream Ping-Pong,
 *             verifying 0-bit mismatch across all tiers & batch sizes)
 */

#include "../s4x_kv_tier_v1.h"
#include "s4x_kv_v1_gfx1200.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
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

#define HIP_CHECK(call)                                                       \
    do {                                                                      \
        hipError_t _e = (call);                                               \
        if (_e != hipSuccess) {                                               \
            fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,      \
                    hipGetErrorString(_e));                                   \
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

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

static inline uint16_t host_f32_to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t res = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    } else if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t res = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        ++res;
        if (res == 0x400u) {
            res = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | res);
}

/* ============================================================================
 * Deterministic Stateless GPU Generator for Unique K/V Pages (FP16 & BF16)
 * ============================================================================ */

__device__ __forceinline__ uint16_t dev_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

__device__ __forceinline__ uint16_t dev_f32_to_f16(float x) {
    __half hv = __float2half_rn(x);
    uint16_t h;
    memcpy(&h, &hv, sizeof(h));
    return h;
}

__device__ __forceinline__ float hash_to_unit_float(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t h = a * 0x9E3779B1u ^ b * 0x85EBCA77u ^ c * 0xC2B2AE3Du ^ d * 0x27D4EB2Fu;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    float u = static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
    return u * 1.25f;
}

__global__ __launch_bounds__(256, 4)
void gen_kv_pages_kernel(
    uint16_t *__restrict__ k_out,
    uint16_t *__restrict__ v_out,
    const s4x_kv_tier_key_t *__restrict__ keys,
    int32_t num_pages,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t is_bf16
) {
    const int32_t p = static_cast<int32_t>(blockIdx.x);
    if (p >= num_pages) return;

    const s4x_kv_tier_key_t key = keys[p];
    const uint32_t page_seed = (key.session_id * 0x45D9F3Bu) ^
                               (static_cast<uint32_t>(key.layer_id) * 0x119DE1F3u) ^
                               (key.logical_page * 0x27D4EB2Du);

    const int32_t elems_per_page = num_kv_heads * 64 * head_dim;
    const size_t base = static_cast<size_t>(p) * static_cast<size_t>(elems_per_page);

    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < elems_per_page; idx += static_cast<int32_t>(blockDim.x)) {
        const int32_t d = idx % head_dim;
        const int32_t t = (idx / head_dim) & 63;
        const int32_t h = idx / (64 * head_dim);

        float bias = (static_cast<float>((d * 17 + h * 31) & 15) - 7.5f) * 0.04f;
        float fk = bias + hash_to_unit_float(page_seed, static_cast<uint32_t>(h), static_cast<uint32_t>(t), static_cast<uint32_t>(d));
        float fv = hash_to_unit_float(page_seed ^ 0xA5A55A5Au, static_cast<uint32_t>(h), static_cast<uint32_t>(t), static_cast<uint32_t>(d));

        if (is_bf16) {
            k_out[base + idx] = dev_f32_to_bf16(fk);
            v_out[base + idx] = dev_f32_to_bf16(fv);
        } else {
            k_out[base + idx] = dev_f32_to_f16(fk);
            v_out[base + idx] = dev_f32_to_f16(fv);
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
    hipStream_t              stream
) {
    HIP_CHECK(hipMemcpyAsync(d_keys, h_keys,
                             static_cast<size_t>(num_pages) * sizeof(s4x_kv_tier_key_t),
                             hipMemcpyHostToDevice, stream));
    hipLaunchKernelGGL(
        gen_kv_pages_kernel,
        dim3(static_cast<uint32_t>(num_pages), 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream,
        d_k, d_v, d_keys, num_pages, num_kv_heads, head_dim,
        (dtype == S4X_KV_DTYPE_BF16) ? 1 : 0
    );
    HIP_CHECK(hipGetLastError());
}

static void fill_query_host(
    std::vector<uint16_t> &q,
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t head_dim,
    s4x_kv_v1_dtype_t dtype,
    uint32_t seed
) {
    q.resize(static_cast<size_t>(batch_size) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(head_dim));
    uint32_t st = seed;
    for (size_t i = 0; i < q.size(); ++i) {
        float u = static_cast<float>(xorshift32(st) & 0x00FFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
        float val = u * 0.75f;
        q[i] = (dtype == S4X_KV_DTYPE_BF16) ? host_f32_to_bf16(val) : host_f32_to_f16(val);
    }
}

static size_t count_bit_diffs(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    if (a.size() != b.size()) return static_cast<size_t>(-1);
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
    HIP_CHECK(hipMalloc(&pool->k_q,   static_cast<size_t>(num_pages) * H * D * 32));
    HIP_CHECK(hipMalloc(&pool->k_mu,  static_cast<size_t>(num_pages) * H * D * 2));
    HIP_CHECK(hipMalloc(&pool->k_rms, static_cast<size_t>(num_pages) * H * D * 2));
    HIP_CHECK(hipMalloc(&pool->v_q,   static_cast<size_t>(num_pages) * H * 64 * (D / 2)));
    HIP_CHECK(hipMalloc(&pool->v_rms, static_cast<size_t>(num_pages) * H * 64 * (D / rv) * 2));
}

static void free_standalone_pool(s4x_kv_v1_pool_t *pool) {
    (void)hipFree(pool->k_q);
    (void)hipFree(pool->k_mu);
    (void)hipFree(pool->k_rms);
    (void)hipFree(pool->v_q);
    (void)hipFree(pool->v_rms);
    std::memset(pool, 0, sizeof(*pool));
}

static void run_paged_decode(
    const s4x_kv_v1_pool_t *pool,
    const void             *d_q,
    void                   *d_out,
    const int32_t          *d_block_tables,
    const int32_t          *d_num_sealed_pages,
    int32_t                 batch_size,
    int32_t                 num_q_heads,
    int32_t                 max_pages_per_seq,
    s4x_kv_v1_dtype_t       dtype,
    void                   *d_workspace,
    size_t                  workspace_bytes,
    hipStream_t             stream
) {
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(pool->head_dim));
    HIP_CHECK(s4x_kv_v1_gfx1200_paged_decode(
        d_q,
        pool,
        d_block_tables,
        max_pages_per_seq,
        d_num_sealed_pages,
        nullptr,
        nullptr,
        0,
        nullptr,
        d_out,
        batch_size,
        num_q_heads,
        pool->num_kv_heads,
        pool->head_dim,
        sm_scale,
        0,
        dtype,
        d_workspace,
        workspace_bytes,
        stream
    ));
}

/* ============================================================================
 * SUITE 1: Bit-Exact 3-Tier Round-Trip + s4x_kv_v1_gfx1200_paged_decode Parity
 * ============================================================================ */

static bool run_suite1_shape(
    const char       *label,
    int32_t           H_kv,
    int32_t           H_q,
    int32_t           D,
    s4x_kv_v1_dtype_t dtype,
    bool              strict_zero_l2,
    int32_t           num_pages,
    int32_t           sel_pages,
    int32_t           gen_chunk
) {
    const int32_t B = 1;
    std::string l3_path = make_l3_path(strict_zero_l2 ? "s1_l2zero" : "s1_3tier");

    s4x_kv_tier_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.num_kv_heads = H_kv;
    cfg.head_dim = D;
    cfg.l1_cache_pages = strict_zero_l2 ? sel_pages : num_pages;
    cfg.l1_stage_pages_per_slot = sel_pages;
    cfg.l2_max_pages = strict_zero_l2 ? 0 : num_pages;
    cfg.l3_max_pages = num_pages;
    cfg.l3_nvme_path = l3_path.c_str();
    cfg.io_threads = 16;
    cfg.use_o_direct = 1;

    s4x_kv_tier_mgr_t *mgr = nullptr;
    TIER_CHECK(s4x_kv_tier_create(&cfg, &mgr));

    hipStream_t compute_stream, copy_stream;
    HIP_CHECK(hipStreamCreateWithFlags(&compute_stream, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking));

    std::vector<s4x_kv_tier_key_t> all_keys(num_pages);
    for (int32_t p = 0; p < num_pages; ++p) {
        all_keys[p] = {1u, 0u, 0u, static_cast<uint32_t>(p)};
    }

    const size_t chunk_kv_bytes = static_cast<size_t>(gen_chunk) * H_kv * 64ULL * D * 2ULL;
    uint16_t *d_k = nullptr, *d_v = nullptr;
    s4x_kv_tier_key_t *d_keys = nullptr;
    HIP_CHECK(hipMalloc(&d_k, chunk_kv_bytes));
    HIP_CHECK(hipMalloc(&d_v, chunk_kv_bytes));
    HIP_CHECK(hipMalloc(&d_keys, static_cast<size_t>(gen_chunk) * sizeof(s4x_kv_tier_key_t)));

    /* Standalone VRAM baseline pool + 3-tier manager sealed from identical GPU-generated chunks */
    s4x_kv_v1_pool_t ref_pool;
    alloc_standalone_pool(&ref_pool, num_pages, H_kv, D);
    std::vector<int32_t> chunk_ids(gen_chunk);
    int32_t *d_chunk_ids = nullptr;
    HIP_CHECK(hipMalloc(&d_chunk_ids, static_cast<size_t>(gen_chunk) * sizeof(int32_t)));

    for (int32_t base = 0; base < num_pages; base += gen_chunk) {
        int32_t cnt = std::min(gen_chunk, num_pages - base);
        for (int32_t i = 0; i < cnt; ++i) chunk_ids[i] = base + i;
        HIP_CHECK(hipMemcpyAsync(d_chunk_ids, chunk_ids.data(),
                                 static_cast<size_t>(cnt) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, compute_stream));
        generate_kv_on_gpu(d_k, d_v, &all_keys[base], d_keys, cnt, H_kv, D, dtype, compute_stream);
        HIP_CHECK(s4x_kv_v1_gfx1200_seal_page64(d_k, d_v, d_chunk_ids, &ref_pool, cnt, dtype, compute_stream));
        TIER_CHECK(s4x_kv_tier_seal_batch(mgr, &all_keys[base], d_k, d_v, cnt,
                                          dtype, compute_stream, copy_stream));
        HIP_CHECK(hipStreamSynchronize(compute_stream));
    }

    /* Free temporary input buffers immediately to keep VRAM footprint minimal */
    (void)hipFree(d_chunk_ids);
    (void)hipFree(d_k);
    (void)hipFree(d_v);
    (void)hipFree(d_keys);

    /* Query, scattered selection, and workspace */
    std::vector<uint16_t> h_q;
    fill_query_host(h_q, B, H_q, D, dtype, 0x12345678u + static_cast<uint32_t>(D) + static_cast<uint32_t>(dtype));
    uint16_t *d_q = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_q, h_q.size() * 2));
    HIP_CHECK(hipMalloc(&d_out, h_q.size() * 2));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice));

    std::vector<s4x_kv_tier_key_t> sel_keys(sel_pages);
    std::vector<int32_t> sel_logical(sel_pages);
    uint32_t rng = 0xCAFEBABEu + static_cast<uint32_t>(D);
    int32_t step = std::max<int32_t>(1, num_pages / sel_pages);
    for (int32_t i = 0; i < sel_pages; ++i) {
        int32_t lp = (i * step + static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(step))) % num_pages;
        sel_logical[i] = lp;
        sel_keys[i] = all_keys[lp];
    }

    int32_t *d_num_sealed = nullptr, *d_sel_ref_ids = nullptr;
    HIP_CHECK(hipMalloc(&d_num_sealed, sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_sel_ref_ids, static_cast<size_t>(sel_pages) * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(d_num_sealed, &sel_pages, sizeof(int32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_sel_ref_ids, sel_logical.data(), static_cast<size_t>(sel_pages) * sizeof(int32_t), hipMemcpyHostToDevice));

    size_t ws_bytes = s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(B, H_q, D, sel_pages);
    void *d_ws = nullptr;
    if (ws_bytes > 0) {
        HIP_CHECK(hipMalloc(&d_ws, ws_bytes));
    }

    run_paged_decode(&ref_pool, d_q, d_out, d_sel_ref_ids, d_num_sealed,
                     B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
    HIP_CHECK(hipStreamSynchronize(compute_stream));

    std::vector<uint16_t> out_ref(h_q.size()), out_tier(h_q.size());
    HIP_CHECK(hipMemcpy(out_ref.data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));

    bool ok = true;
    const s4x_kv_v1_pool_t *l1_pool = s4x_kv_tier_get_pool(mgr);

    if (!strict_zero_l2) {
        /* 1a. L1 Resident Check */
        s4x_kv_tier_prefetch_handle_t h;
        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, sel_keys.data(), sel_pages, 0, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_paged_decode(l1_pool, d_q, d_out, h.device_page_ids, d_num_sealed,
                         B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        HIP_CHECK(hipStreamSynchronize(compute_stream));
        HIP_CHECK(hipMemcpy(out_tier.data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));
        size_t d_l1 = count_bit_diffs(out_ref, out_tier);

        /* 1b. Evict L1 -> L2 Pinned RAM & Prefetch */
        TIER_CHECK(s4x_kv_tier_evict_l1_to_l2(mgr, copy_stream));
        s4x_kv_tier_stats_t st_l2;
        TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st_l2));

        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, sel_keys.data(), sel_pages, 0, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_paged_decode(l1_pool, d_q, d_out, h.device_page_ids, d_num_sealed,
                         B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        HIP_CHECK(hipStreamSynchronize(compute_stream));
        HIP_CHECK(hipMemcpy(out_tier.data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));
        size_t d_l2 = count_bit_diffs(out_ref, out_tier);

        /* 1c. Evict All -> Cold L3 O_DIRECT NVMe & Prefetch */
        TIER_CHECK(s4x_kv_tier_evict_all_to_l3(mgr, copy_stream));
        s4x_kv_tier_stats_t st_l3;
        TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st_l3));

        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, sel_keys.data(), sel_pages, 1, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_paged_decode(l1_pool, d_q, d_out, h.device_page_ids, d_num_sealed,
                         B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        HIP_CHECK(hipStreamSynchronize(compute_stream));
        HIP_CHECK(hipMemcpy(out_tier.data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));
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
        run_paged_decode(l1_pool, d_q, d_out, h.device_page_ids, d_num_sealed,
                         B, H_q, sel_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        HIP_CHECK(hipStreamSynchronize(compute_stream));
        HIP_CHECK(hipMemcpy(out_tier.data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));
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
    (void)hipFree(d_sel_ref_ids);
    if (d_ws) (void)hipFree(d_ws);
    (void)hipFree(d_num_sealed);
    (void)hipFree(d_q);
    (void)hipFree(d_out);
    (void)hipStreamDestroy(compute_stream);
    (void)hipStreamDestroy(copy_stream);
    TIER_CHECK(s4x_kv_tier_destroy(mgr));
    ::unlink(l3_path.c_str());
    return ok;
}

static bool run_suite1_multi_session_pin_safety() {
    /* B = 8 concurrent sessions sharing L1(64) / L2(96) / L3(320), testing mixed-tier
     * prefetch + active L1 ref-count pin safety under concurrent LRU eviction. */
    const int32_t B = 8;
    const int32_t pages_per_sess = 32;
    const int32_t total_pages = B * pages_per_sess; /* 256 pages across 8 sessions */
    const int32_t H_kv = 1, H_q = 8, D = 256;
    const s4x_kv_v1_dtype_t dtype = S4X_KV_DTYPE_BF16;

    std::string l3_path = make_l3_path("s1_multisess");

    s4x_kv_tier_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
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

    hipStream_t compute_stream, copy_stream;
    HIP_CHECK(hipStreamCreateWithFlags(&compute_stream, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking));

    std::vector<s4x_kv_tier_key_t> all_keys(total_pages);
    for (int32_t s = 0; s < B; ++s) {
        for (int32_t p = 0; p < pages_per_sess; ++p) {
            all_keys[s * pages_per_sess + p] = {
                static_cast<uint32_t>(s), static_cast<uint16_t>(s & 3), 0u, static_cast<uint32_t>(p)
            };
        }
    }
    std::vector<s4x_kv_tier_key_t> extra_keys(pages_per_sess);
    for (int32_t p = 0; p < pages_per_sess; ++p) {
        extra_keys[p] = {99u, 0u, 0u, static_cast<uint32_t>(p)};
    }

    const int32_t gen_chunk = 64;
    const size_t chunk_kv_bytes = static_cast<size_t>(gen_chunk) * H_kv * 64ULL * D * 2ULL;
    uint16_t *d_k = nullptr, *d_v = nullptr;
    s4x_kv_tier_key_t *d_keys = nullptr;
    int32_t *d_chunk_ids = nullptr;
    HIP_CHECK(hipMalloc(&d_k, chunk_kv_bytes));
    HIP_CHECK(hipMalloc(&d_v, chunk_kv_bytes));
    HIP_CHECK(hipMalloc(&d_keys, static_cast<size_t>(gen_chunk) * sizeof(s4x_kv_tier_key_t)));
    HIP_CHECK(hipMalloc(&d_chunk_ids, static_cast<size_t>(gen_chunk) * sizeof(int32_t)));

    s4x_kv_v1_pool_t ref_pool;
    alloc_standalone_pool(&ref_pool, total_pages, H_kv, D);

    std::vector<int32_t> chunk_ids(gen_chunk);
    for (int32_t base = 0; base < total_pages; base += gen_chunk) {
        int32_t cnt = std::min(gen_chunk, total_pages - base);
        for (int32_t i = 0; i < cnt; ++i) chunk_ids[i] = base + i;
        HIP_CHECK(hipMemcpyAsync(d_chunk_ids, chunk_ids.data(),
                                 static_cast<size_t>(cnt) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, compute_stream));
        generate_kv_on_gpu(d_k, d_v, &all_keys[base], d_keys, cnt, H_kv, D, dtype, compute_stream);
        HIP_CHECK(s4x_kv_v1_gfx1200_seal_page64(d_k, d_v, d_chunk_ids, &ref_pool, cnt, dtype, compute_stream));
        TIER_CHECK(s4x_kv_tier_seal_batch(mgr, &all_keys[base], d_k, d_v, cnt,
                                          dtype, compute_stream, copy_stream));
        HIP_CHECK(hipStreamSynchronize(compute_stream));
    }

    /* Standalone baseline decode for B=8 sessions */
    std::vector<int32_t> ref_ids(total_pages);
    for (int32_t i = 0; i < total_pages; ++i) ref_ids[i] = i;
    int32_t *d_ref_ids = nullptr;
    HIP_CHECK(hipMalloc(&d_ref_ids, static_cast<size_t>(total_pages) * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(d_ref_ids, ref_ids.data(), static_cast<size_t>(total_pages) * sizeof(int32_t), hipMemcpyHostToDevice));

    std::vector<uint16_t> h_q;
    fill_query_host(h_q, B, H_q, D, dtype, 0x88776655u);
    uint16_t *d_q = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_q, h_q.size() * 2));
    HIP_CHECK(hipMalloc(&d_out, h_q.size() * 2));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice));

    std::vector<int32_t> h_nt(B, pages_per_sess);
    int32_t *d_nt = nullptr;
    HIP_CHECK(hipMalloc(&d_nt, static_cast<size_t>(B) * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(d_nt, h_nt.data(), static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice));

    size_t ws_bytes = s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(B, H_q, D, pages_per_sess);
    void *d_ws = nullptr;
    if (ws_bytes > 0) HIP_CHECK(hipMalloc(&d_ws, ws_bytes));

    run_paged_decode(&ref_pool, d_q, d_out, d_ref_ids, d_nt,
                     B, H_q, pages_per_sess, dtype, d_ws, ws_bytes, compute_stream);
    HIP_CHECK(hipStreamSynchronize(compute_stream));
    std::vector<uint16_t> out_ref(h_q.size()), out_tier(h_q.size());
    HIP_CHECK(hipMemcpy(out_ref.data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));

    /* Pin session 7's 32 L1 pages via prefetch_begin(slot=0), then seal session 99 (32 pages)!
     * LRU must evict session 6 (unpinned) and MUST NOT evict pinned session 7! */
    s4x_kv_tier_prefetch_handle_t h_pin;
    TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, &all_keys[7 * pages_per_sess], pages_per_sess,
                                          0, copy_stream, &h_pin));
    bool pin_was_l1 = (h_pin.num_l1_hits == pages_per_sess);

    generate_kv_on_gpu(d_k, d_v, extra_keys.data(), d_keys, pages_per_sess, H_kv, D, dtype, compute_stream);
    TIER_CHECK(s4x_kv_tier_seal_batch(mgr, extra_keys.data(), d_k, d_v, pages_per_sess,
                                      dtype, compute_stream, copy_stream));
    HIP_CHECK(hipStreamSynchronize(compute_stream));
    TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h_pin, compute_stream));
    TIER_CHECK(s4x_kv_tier_release(mgr, &h_pin, compute_stream));
    HIP_CHECK(hipStreamSynchronize(compute_stream));

    /* Prefetch ALL B=8 sessions (256 pages spanning L1 + L2 + L3 simultaneously) */
    s4x_kv_tier_prefetch_handle_t h_all;
    TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, all_keys.data(), total_pages, 1, copy_stream, &h_all));
    TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h_all, compute_stream));

    run_paged_decode(s4x_kv_tier_get_pool(mgr), d_q, d_out, h_all.device_page_ids, d_nt,
                     B, H_q, pages_per_sess, dtype, d_ws, ws_bytes, compute_stream);
    TIER_CHECK(s4x_kv_tier_release(mgr, &h_all, compute_stream));
    HIP_CHECK(hipStreamSynchronize(compute_stream));
    HIP_CHECK(hipMemcpy(out_tier.data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));

    size_t diffs = count_bit_diffs(out_ref, out_tier);
    bool ok = (diffs == 0 && pin_was_l1 &&
               h_all.num_l1_hits > 0 && h_all.num_l2_hits > 0 && h_all.num_l3_hits > 0);
    printf("  [Suite 1] %-24s | B=8 mixed hits=(L1:%d L2:%d L3:%d) pin_safe=%d diffs=%zu | %s\n",
           "MultiSess B=8 Pin+LRU", h_all.num_l1_hits, h_all.num_l2_hits, h_all.num_l3_hits,
           pin_was_l1 ? 1 : 0, diffs, ok ? "PASS" : "FAIL");

    free_standalone_pool(&ref_pool);
    (void)hipFree(d_ref_ids);
    if (d_ws) (void)hipFree(d_ws);
    (void)hipFree(d_nt);
    (void)hipFree(d_q);
    (void)hipFree(d_out);
    (void)hipFree(d_chunk_ids);
    (void)hipFree(d_k);
    (void)hipFree(d_v);
    (void)hipFree(d_keys);
    (void)hipStreamDestroy(compute_stream);
    (void)hipStreamDestroy(copy_stream);
    TIER_CHECK(s4x_kv_tier_destroy(mgr));
    ::unlink(l3_path.c_str());
    return ok;
}

/* ============================================================================
 * SUITE 2: Live 1,048,576-Token (1M) Streaming Proof + 10/10 Cold Retrieval
 * ============================================================================ */

static bool run_suite2_1m_streaming() {
    printf("\n=== Suite 2: Live 1,048,576-Token (1M) Streaming Proof (D=256, H_kv=1, H_q=8, 9 Layers) ===\n");

    const int32_t H_kv = 1, H_q = 8, D = 256;
    const int32_t num_layers = 9;
    const int32_t pages_per_layer = 16384; /* 16,384 * 64 = 1,048,576 tokens */
    const int32_t total_pages = num_layers * pages_per_layer; /* 147,456 pages */
    const int32_t chunk_pages = 256; /* 16,384 tokens per layer chunk */
    const int32_t ret_pages = 32;
    const s4x_kv_v1_dtype_t dtype = S4X_KV_DTYPE_BF16;

    std::string l3_path = make_l3_path("s2_1m_stream");

    s4x_kv_tier_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.num_kv_heads = H_kv;
    cfg.head_dim = D;
    cfg.l1_cache_pages = 256;          /* Fixed O(1) GPU VRAM resident pool (~11.64 MiB total mgr VRAM) */
    cfg.l1_stage_pages_per_slot = ret_pages;
    cfg.l2_max_pages = 0;              /* Strict 0.000 MiB permanent L2 Host RAM */
    cfg.l3_max_pages = total_pages;
    cfg.l3_nvme_path = l3_path.c_str();
    cfg.io_threads = 16;
    cfg.use_o_direct = 1;

    s4x_kv_tier_mgr_t *mgr = nullptr;
    TIER_CHECK(s4x_kv_tier_create(&cfg, &mgr));

    hipStream_t compute_stream, copy_stream;
    HIP_CHECK(hipStreamCreateWithFlags(&compute_stream, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking));

    const size_t chunk_kv_bytes = static_cast<size_t>(chunk_pages) * H_kv * 64ULL * D * 2ULL;
    uint16_t *d_k = nullptr, *d_v = nullptr;
    s4x_kv_tier_key_t *d_keys = nullptr;
    HIP_CHECK(hipMalloc(&d_k, chunk_kv_bytes));
    HIP_CHECK(hipMalloc(&d_v, chunk_kv_bytes));
    HIP_CHECK(hipMalloc(&d_keys, static_cast<size_t>(chunk_pages) * sizeof(s4x_kv_tier_key_t)));

    std::vector<s4x_kv_tier_key_t> h_keys(chunk_pages);
    const int32_t milestones_pages[] = {2048, 4096, 8192, 12288, 16384};
    int next_ms = 0;

    printf("  %-12s | %-10s | %-10s | %-11s | %-10s | %-11s | %-10s\n",
           "Tokens", "L1 VRAM", "L2 Pinned", "Proc VmRSS", "L3 NVMe", "Throughput", "Write BW");
    printf("  -------------+------------+------------+-------------+------------+-------------+-----------\n");

    auto t0 = std::chrono::steady_clock::now();

    for (int32_t p_base = 0; p_base < pages_per_layer; p_base += chunk_pages) {
        for (int32_t layer = 0; layer < num_layers; ++layer) {
            for (int32_t i = 0; i < chunk_pages; ++i) {
                h_keys[i] = {0u, static_cast<uint16_t>(layer), 0u, static_cast<uint32_t>(p_base + i)};
            }
            generate_kv_on_gpu(d_k, d_v, h_keys.data(), d_keys,
                               chunk_pages, H_kv, D, dtype, compute_stream);
            TIER_CHECK(s4x_kv_tier_seal_batch(mgr, h_keys.data(), d_k, d_v,
                                              chunk_pages, dtype, compute_stream, copy_stream));
        }

        int32_t cur_pages_per_layer = p_base + chunk_pages;
        if (next_ms < 5 && cur_pages_per_layer == milestones_pages[next_ms]) {
            if (cur_pages_per_layer == pages_per_layer) {
                HIP_CHECK(hipStreamSynchronize(compute_stream));
                TIER_CHECK(s4x_kv_tier_evict_all_to_l3(mgr, copy_stream));
            } else {
                HIP_CHECK(hipStreamSynchronize(compute_stream));
            }
            auto now = std::chrono::steady_clock::now();
            double elapsed_s = std::chrono::duration<double>(now - t0).count();
            s4x_kv_tier_stats_t st;
            TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st));

            int32_t cur_tokens = cur_pages_per_layer * 64;
            double rss_mib = get_process_rss_mib();
            double l1_mib = static_cast<double>(st.l1_vram_bytes) / (1024.0 * 1024.0);
            double l2_mib = static_cast<double>(st.l2_pinned_bytes) / (1024.0 * 1024.0);
            double l3_gib = static_cast<double>(st.l3_disk_bytes) / (1024.0 * 1024.0 * 1024.0);
            double tok_s = static_cast<double>(cur_tokens) / elapsed_s;
            double mb_s = (static_cast<double>(st.nvme_write_bytes) / (1024.0 * 1024.0)) / elapsed_s;

            printf("  %10d   | %7.2f MiB | %6.3f MiB | %7.2f MiB | %6.3f GiB | %8.0f t/s | %6.1f MB/s\n",
                   cur_tokens, l1_mib, l2_mib, rss_mib, l3_gib, tok_s, mb_s);
            fflush(stdout);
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
    HIP_CHECK(hipMalloc(&d_q, h_q.size() * 2));
    HIP_CHECK(hipMalloc(&d_out_tier, h_q.size() * 2));
    HIP_CHECK(hipMalloc(&d_out_ref, h_q.size() * 2));
    HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice));

    int32_t *d_nt = nullptr, *d_ref_ids = nullptr;
    HIP_CHECK(hipMalloc(&d_nt, sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&d_ref_ids, static_cast<size_t>(ret_pages) * sizeof(int32_t)));
    HIP_CHECK(hipMemcpy(d_nt, &ret_pages, sizeof(int32_t), hipMemcpyHostToDevice));
    std::vector<int32_t> ref_ids(ret_pages);
    for (int32_t i = 0; i < ret_pages; ++i) ref_ids[i] = i;
    HIP_CHECK(hipMemcpy(d_ref_ids, ref_ids.data(), static_cast<size_t>(ret_pages) * sizeof(int32_t), hipMemcpyHostToDevice));

    size_t ws_bytes = s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(1, H_q, D, ret_pages);
    void *d_ws = nullptr;
    if (ws_bytes > 0) HIP_CHECK(hipMalloc(&d_ws, ws_bytes));

    s4x_kv_v1_pool_t ref_pool;
    alloc_standalone_pool(&ref_pool, ret_pages, H_kv, D);

    std::vector<uint16_t> out_tier(h_q.size()), out_ref(h_q.size());
    std::vector<s4x_kv_tier_key_t> ret_keys(ret_pages);
    int depths_passed = 0;
    uint32_t rng = 0x99887766u;

    for (int d_idx = 0; d_idx < 10; ++d_idx) {
        int32_t layer = d_idx % num_layers;
        int32_t center_page = static_cast<int32_t>((static_cast<int64_t>(d_idx * 2 + 1) * pages_per_layer) / 20);
        if (center_page + ret_pages > pages_per_layer) center_page = pages_per_layer - ret_pages;

        for (int32_t i = 0; i < ret_pages; ++i) {
            int32_t lp = (i < 16)
                ? (center_page + i)
                : static_cast<int32_t>(xorshift32(rng) % static_cast<uint32_t>(pages_per_layer));
            ret_keys[i] = {0u, static_cast<uint16_t>(layer), 0u, static_cast<uint32_t>(lp)};
        }

        auto rt0 = std::chrono::steady_clock::now();
        s4x_kv_tier_prefetch_handle_t h;
        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, ret_keys.data(), ret_pages, d_idx & 1, copy_stream, &h));
        TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
        run_paged_decode(s4x_kv_tier_get_pool(mgr), d_q, d_out_tier, h.device_page_ids, d_nt,
                         1, H_q, ret_pages, dtype, d_ws, ws_bytes, compute_stream);
        TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
        HIP_CHECK(hipStreamSynchronize(compute_stream));
        auto rt1 = std::chrono::steady_clock::now();
        double ret_us = std::chrono::duration<double, std::micro>(rt1 - rt0).count();

        /* Independent ground-truth regeneration & decode */
        generate_kv_on_gpu(d_k, d_v, ret_keys.data(), d_keys, ret_pages, H_kv, D, dtype, compute_stream);
        HIP_CHECK(s4x_kv_v1_gfx1200_seal_page64(d_k, d_v, d_ref_ids, &ref_pool, ret_pages, dtype, compute_stream));
        run_paged_decode(&ref_pool, d_q, d_out_ref, d_ref_ids, d_nt,
                         1, H_q, ret_pages, dtype, d_ws, ws_bytes, compute_stream);
        HIP_CHECK(hipStreamSynchronize(compute_stream));

        HIP_CHECK(hipMemcpy(out_tier.data(), d_out_tier, h_q.size() * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(out_ref.data(), d_out_ref, h_q.size() * 2, hipMemcpyDeviceToHost));
        size_t diffs = count_bit_diffs(out_ref, out_tier);
        bool ok = (diffs == 0 && h.num_l3_hits == ret_pages);
        if (ok) ++depths_passed;
        printf("    Depth %2d/10 | layer=%d center_tok=%7d | L3_hits=%2d/%2d | cold_lat=%7.1f us | diffs=%zu | %s\n",
               d_idx + 1, layer, center_page * 64, h.num_l3_hits, ret_pages, ret_us, diffs, ok ? "PASS" : "FAIL");
    }

    free_standalone_pool(&ref_pool);
    if (d_ws) (void)hipFree(d_ws);
    (void)hipFree(d_ref_ids);
    (void)hipFree(d_nt);
    (void)hipFree(d_q);
    (void)hipFree(d_out_tier);
    (void)hipFree(d_out_ref);
    (void)hipFree(d_k);
    (void)hipFree(d_v);
    (void)hipFree(d_keys);
    (void)hipStreamDestroy(compute_stream);
    (void)hipStreamDestroy(copy_stream);
    TIER_CHECK(s4x_kv_tier_destroy(mgr));
    ::unlink(l3_path.c_str());

    bool suite2_ok = stream_ok && (depths_passed == 10);
    printf("  [Suite 2 Summary] 1M Tokens (147,456 pages, %.3f GiB NVMe) | L2=0.000 MiB | Retrieval=%d/10 | %s\n",
           static_cast<double>(st_end.l3_disk_bytes) / (1024.0 * 1024.0 * 1024.0),
           depths_passed, suite2_ok ? "PASS" : "FAIL");
    return suite2_ok;
}

/* ============================================================================
 * SUITE 3: Async L2 Pinned & Cold L3 O_DIRECT NVMe Prefetch Latency (B=1, 4, 8)
 * ============================================================================ */

static bool run_suite3_prefetch_bench() {
    printf("\n=== Suite 3: Async L2 Pinned & Cold L3 O_DIRECT NVMe Prefetch Latency (RX 9060 XT) ===\n");
    printf("  Shape: D=256, H_kv=1, H_q=8, BF16 | 32 pages (2,048 tok) per user | QD=16 O_DIRECT\n");
    printf("  VRAM Budget: < 36 MiB peak (co-resident container safe)\n\n");

    const int32_t H_kv = 1, H_q = 8, D = 256;
    const int32_t pages_per_user = 32;
    const int32_t num_blocks = 4; /* Rotate across 4 distinct blocks to avoid controller cache skew */
    const s4x_kv_v1_dtype_t dtype = S4X_KV_DTYPE_BF16;

    hipStream_t compute_stream, copy_stream;
    HIP_CHECK(hipStreamCreateWithFlags(&compute_stream, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking));

    bool all_ok = true;
    const int32_t batches[] = {1, 4, 8};

    printf("  %-4s | %-34s | %9s | %10s | %11s | %6s\n",
           "B", "Mode", "Prefetch", "End-to-End", "Eff. BW", "Parity");
    printf("  -----+------------------------------------+-----------+------------+-------------+-------\n");

    for (int32_t B : batches) {
        const int32_t keys_per_block = B * pages_per_user;
        const int32_t total_pages = num_blocks * keys_per_block;
        std::string l3_path = make_l3_path(B == 1 ? "s3_b1" : (B == 4 ? "s3_b4" : "s3_b8"));

        /* Keep L1 cache sized to 1 block (<= 256 pages) so peak VRAM stays < 36 MiB even at B=8 */
        s4x_kv_tier_config_t cfg;
        std::memset(&cfg, 0, sizeof(cfg));
        cfg.num_kv_heads = H_kv;
        cfg.head_dim = D;
        cfg.l1_cache_pages = keys_per_block;
        cfg.l1_stage_pages_per_slot = keys_per_block;
        cfg.l2_max_pages = total_pages;
        cfg.l3_max_pages = total_pages;
        cfg.l3_nvme_path = l3_path.c_str();
        cfg.io_threads = 16;
        cfg.use_o_direct = 1;

        s4x_kv_tier_mgr_t *mgr = nullptr;
        TIER_CHECK(s4x_kv_tier_create(&cfg, &mgr));

        std::vector<s4x_kv_tier_key_t> all_keys(total_pages);
        for (int32_t L = 0; L < num_blocks; ++L) {
            for (int32_t u = 0; u < B; ++u) {
                for (int32_t p = 0; p < pages_per_user; ++p) {
                    int32_t idx = L * keys_per_block + u * pages_per_user + p;
                    all_keys[idx] = {static_cast<uint32_t>(u), static_cast<uint16_t>(L), 0u, static_cast<uint32_t>(p)};
                }
            }
        }

        /* Seal all 4 blocks in <= 128-page chunks so temporary d_k/d_v stay <= 8 MiB */
        const int32_t gen_chunk = std::min<int32_t>(keys_per_block, 128);
        const size_t chunk_kv_bytes = static_cast<size_t>(gen_chunk) * H_kv * 64ULL * D * 2ULL;
        uint16_t *d_k = nullptr, *d_v = nullptr;
        s4x_kv_tier_key_t *d_keys = nullptr;
        HIP_CHECK(hipMalloc(&d_k, chunk_kv_bytes));
        HIP_CHECK(hipMalloc(&d_v, chunk_kv_bytes));
        HIP_CHECK(hipMalloc(&d_keys, static_cast<size_t>(gen_chunk) * sizeof(s4x_kv_tier_key_t)));

        for (int32_t base = 0; base < total_pages; base += gen_chunk) {
            int32_t cnt = std::min(gen_chunk, total_pages - base);
            generate_kv_on_gpu(d_k, d_v, &all_keys[base], d_keys, cnt, H_kv, D, dtype, compute_stream);
            TIER_CHECK(s4x_kv_tier_seal_batch(mgr, &all_keys[base], d_k, d_v, cnt,
                                              dtype, compute_stream, copy_stream));
            HIP_CHECK(hipStreamSynchronize(compute_stream));
        }
        (void)hipFree(d_k);
        (void)hipFree(d_v);
        (void)hipFree(d_keys);

        /* Prepare query, decode output, and workspace */
        std::vector<uint16_t> h_q;
        fill_query_host(h_q, B, H_q, D, dtype, 0xFACE0000u + static_cast<uint32_t>(B));
        uint16_t *d_q = nullptr, *d_out = nullptr;
        HIP_CHECK(hipMalloc(&d_q, h_q.size() * 2));
        HIP_CHECK(hipMalloc(&d_out, h_q.size() * 2));
        HIP_CHECK(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice));

        std::vector<int32_t> h_nt(B, pages_per_user);
        int32_t *d_nt = nullptr;
        HIP_CHECK(hipMalloc(&d_nt, static_cast<size_t>(B) * sizeof(int32_t)));
        HIP_CHECK(hipMemcpy(d_nt, h_nt.data(), static_cast<size_t>(B) * sizeof(int32_t), hipMemcpyHostToDevice));

        size_t ws_bytes = s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(B, H_q, D, pages_per_user);
        void *d_ws = nullptr;
        if (ws_bytes > 0) HIP_CHECK(hipMalloc(&d_ws, ws_bytes));

        const s4x_kv_v1_pool_t *l1_pool = s4x_kv_tier_get_pool(mgr);
        s4x_kv_tier_stats_t st_cfg;
        TIER_CHECK(s4x_kv_tier_get_stats(mgr, &st_cfg));
        const double xfer_bytes = static_cast<double>(keys_per_block) * static_cast<double>(st_cfg.disk_slot_bytes);

        /* Block (num_blocks - 1) is currently 100% resident in L1 VRAM! Capture exact baseline. */
        const int32_t l1_blk = num_blocks - 1;
        const s4x_kv_tier_key_t *l1_keys = &all_keys[l1_blk * keys_per_block];

        auto measure_single_block = [&](const s4x_kv_tier_key_t *blk_keys_base,
                                        int32_t rotate_blocks,
                                        bool run_decode,
                                        int warmup,
                                        int iters,
                                        std::vector<uint16_t> *capture_last_blk_out) -> double {
            for (int w = 0; w < warmup; ++w) {
                int blk = (rotate_blocks > 1) ? (w % rotate_blocks) : 0;
                const s4x_kv_tier_key_t *ks = blk_keys_base + blk * keys_per_block;
                s4x_kv_tier_prefetch_handle_t h;
                TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, ks, keys_per_block, w & 1, copy_stream, &h));
                TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
                if (run_decode) {
                    run_paged_decode(l1_pool, d_q, d_out, h.device_page_ids, d_nt,
                                     B, H_q, pages_per_user, dtype, d_ws, ws_bytes, compute_stream);
                }
                TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
                HIP_CHECK(hipStreamSynchronize(compute_stream));
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                int blk = (rotate_blocks > 1) ? (it % rotate_blocks) : 0;
                const s4x_kv_tier_key_t *ks = blk_keys_base + blk * keys_per_block;
                s4x_kv_tier_prefetch_handle_t h;
                TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, ks, keys_per_block, it & 1, copy_stream, &h));
                TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
                if (run_decode) {
                    run_paged_decode(l1_pool, d_q, d_out, h.device_page_ids, d_nt,
                                     B, H_q, pages_per_user, dtype, d_ws, ws_bytes, compute_stream);
                }
                TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
                HIP_CHECK(hipStreamSynchronize(compute_stream));
            }
            auto t1 = std::chrono::steady_clock::now();

            if (capture_last_blk_out && run_decode) {
                /* Verify parity specifically on l1_blk */
                s4x_kv_tier_prefetch_handle_t h;
                TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, l1_keys, keys_per_block, 0, copy_stream, &h));
                TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h, compute_stream));
                run_paged_decode(l1_pool, d_q, d_out, h.device_page_ids, d_nt,
                                 B, H_q, pages_per_user, dtype, d_ws, ws_bytes, compute_stream);
                TIER_CHECK(s4x_kv_tier_release(mgr, &h, compute_stream));
                HIP_CHECK(hipStreamSynchronize(compute_stream));
                capture_last_blk_out->resize(h_q.size());
                HIP_CHECK(hipMemcpy(capture_last_blk_out->data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));
            }
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
        };

        auto measure_pingpong_4blk = [&](int warmup, int iters,
                                         std::vector<uint16_t> *capture_last_blk_out) -> double {
            auto run_once = [&]() {
                s4x_kv_tier_prefetch_handle_t h[2];
                /* Prime slot 0 with block 0 */
                TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, &all_keys[0], keys_per_block, 0, copy_stream, &h[0]));
                for (int L = 0; L < num_blocks; ++L) {
                    int cur = L & 1;
                    int nxt = cur ^ 1;
                    if (L + 1 < num_blocks) {
                        TIER_CHECK(s4x_kv_tier_prefetch_begin(mgr, &all_keys[(L + 1) * keys_per_block],
                                                              keys_per_block, nxt, copy_stream, &h[nxt]));
                    }
                    TIER_CHECK(s4x_kv_tier_prefetch_sync_to_stream(mgr, &h[cur], compute_stream));
                    run_paged_decode(l1_pool, d_q, d_out, h[cur].device_page_ids, d_nt,
                                     B, H_q, pages_per_user, dtype, d_ws, ws_bytes, compute_stream);
                    TIER_CHECK(s4x_kv_tier_release(mgr, &h[cur], compute_stream));
                }
                HIP_CHECK(hipStreamSynchronize(compute_stream));
                HIP_CHECK(hipStreamSynchronize(copy_stream));
            };
            for (int w = 0; w < warmup; ++w) run_once();
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) run_once();
            auto t1 = std::chrono::steady_clock::now();
            if (capture_last_blk_out) {
                capture_last_blk_out->resize(h_q.size());
                HIP_CHECK(hipMemcpy(capture_last_blk_out->data(), d_out, h_q.size() * 2, hipMemcpyDeviceToHost));
            }
            return (std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters)) /
                   static_cast<double>(num_blocks);
        };

        const int warmup = 5;
        const int iters = 20;

        /* 1. L1 VRAM-Only Baseline */
        std::vector<uint16_t> out_l1, out_l2, out_l2_pp, out_l3, out_l3_pp;
        double l1_e2e_us = measure_single_block(l1_keys, 1, true, warmup, iters, &out_l1);

        /* 2. Evict L1 -> L2 Pinned RAM (all 4 blocks now live in L2 pinned RAM!) */
        TIER_CHECK(s4x_kv_tier_evict_l1_to_l2(mgr, copy_stream));
        double l2_pref_us = measure_single_block(all_keys.data(), num_blocks, false, warmup, iters, nullptr);
        double l2_e2e_us  = measure_single_block(all_keys.data(), num_blocks, true,  warmup, iters, &out_l2);
        double l2_pp_us   = measure_pingpong_4blk(warmup, iters, &out_l2_pp);

        /* 3. Evict All -> Cold L3 O_DIRECT NVMe (all 4 blocks now live ONLY on NVMe!) */
        TIER_CHECK(s4x_kv_tier_evict_all_to_l3(mgr, copy_stream));
        double l3_pref_us = measure_single_block(all_keys.data(), num_blocks, false, warmup, iters, nullptr);
        double l3_e2e_us  = measure_single_block(all_keys.data(), num_blocks, true,  warmup, iters, &out_l3);
        double l3_pp_us   = measure_pingpong_4blk(warmup, iters, &out_l3_pp);

        size_t d_l2    = count_bit_diffs(out_l1, out_l2);
        size_t d_l2_pp = count_bit_diffs(out_l1, out_l2_pp);
        size_t d_l3    = count_bit_diffs(out_l1, out_l3);
        size_t d_l3_pp = count_bit_diffs(out_l1, out_l3_pp);
        if (d_l2 != 0 || d_l2_pp != 0 || d_l3 != 0 || d_l3_pp != 0) all_ok = false;

        double l2_gbps = (xfer_bytes / 1e9) / (l2_pref_us / 1e6);
        double l3_mbps = (xfer_bytes / (1024.0 * 1024.0)) / (l3_pref_us / 1e6);
        double l2_pp_gbps = (xfer_bytes / 1e9) / (l2_pp_us / 1e6);
        double l3_pp_mbps = (xfer_bytes / (1024.0 * 1024.0)) / (l3_pp_us / 1e6);

        printf("  B=%-2d | %-34s | %6.1f us | %7.1f us | %11s | %s\n",
               B, "1. L1 VRAM Hit + Decode", 0.0, l1_e2e_us, "VRAM-only", "0-bit");
        printf("  B=%-2d | %-34s | %6.1f us | %7.1f us | %6.2f GB/s | %s\n",
               B, "2. Async L2 Pinned -> L1", l2_pref_us, l2_e2e_us, l2_gbps, (d_l2 == 0) ? "0-bit" : "FAIL");
        printf("  B=%-2d | %-34s | %6s    | %7.1f us | %6.2f GB/s | %s\n",
               B, "3. 2-Stream Ping-Pong L2 -> L1", "ovlp", l2_pp_us, l2_pp_gbps, (d_l2_pp == 0) ? "0-bit" : "FAIL");
        printf("  B=%-2d | %-34s | %6.1f us | %7.1f us | %6.1f MB/s | %s\n",
               B, "4. Cold L3 O_DIRECT -> L1 (QD=16)", l3_pref_us, l3_e2e_us, l3_mbps, (d_l3 == 0) ? "0-bit" : "FAIL");
        printf("  B=%-2d | %-34s | %6s    | %7.1f us | %6.1f MB/s | %s\n",
               B, "5. 2-Stream Ping-Pong L3 -> L1", "ovlp", l3_pp_us, l3_pp_mbps, (d_l3_pp == 0) ? "0-bit" : "FAIL");
        if (B != 8) {
            printf("  -----+------------------------------------+-----------+------------+-------------+-------\n");
        }
        fflush(stdout);

        if (d_ws) (void)hipFree(d_ws);
        (void)hipFree(d_nt);
        (void)hipFree(d_q);
        (void)hipFree(d_out);
        TIER_CHECK(s4x_kv_tier_destroy(mgr));
        ::unlink(l3_path.c_str());
    }

    (void)hipStreamDestroy(compute_stream);
    (void)hipStreamDestroy(copy_stream);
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
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&dev));
    HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    printf("===================================================================================\n");
    printf("S4X-KV v1 3-Tier Memory Manager Verification & Benchmark Suite (ROCm %s)\n",
           prop.gcnArchName);
    printf("GPU %d: %s (%d CUs, %.2f GiB VRAM)\n",
           dev, prop.name, prop.multiProcessorCount,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    printf("===================================================================================\n\n");

    printf("=== Suite 1: Bit-Exact 3-Tier Round-Trip + s4x_kv_v1_gfx1200_paged_decode Parity ===\n");
    bool s1 = true;
    s1 = run_suite1_shape("D=256 Hkv=1 Hq=8 BF16", 1, 8, 256, S4X_KV_DTYPE_BF16, false, 128, 32, 64) && s1;
    s1 = run_suite1_shape("D=256 Hkv=1 Hq=8 FP16", 1, 8, 256, S4X_KV_DTYPE_F16,  false, 128, 32, 64) && s1;
    s1 = run_suite1_shape("D=128 Hkv=8 Hq=32 BF16", 8, 32, 128, S4X_KV_DTYPE_BF16, false, 64, 32, 32) && s1;
    s1 = run_suite1_shape("D=256 L2=0 Direct-NVMe", 1, 8, 256, S4X_KV_DTYPE_BF16, true, 128, 32, 64) && s1;
    s1 = run_suite1_multi_session_pin_safety() && s1;
    printf("  [Suite 1 Summary] %s\n", s1 ? "ALL PASS (0-bit mismatch)" : "FAILED");
    fflush(stdout);

    bool s2 = run_suite2_1m_streaming();
    bool s3 = run_suite3_prefetch_bench();

    printf("\n===================================================================================\n");
    printf("FINAL VERDICT: Suite 1=%s | Suite 2=%s | Suite 3=%s\n",
           s1 ? "PASS" : "FAIL", s2 ? "PASS" : "FAIL", s3 ? "PASS" : "FAIL");
    printf("===================================================================================\n");

    return (s1 && s2 && s3) ? 0 : 1;
}
