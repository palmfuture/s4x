/*
 * Copyright 2026 S4X Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * S4X-KV v1 3-Tier Paged Memory Manager Header (Pure C11 Backend-Neutral ABI)
 *
 * Architecture:
 *   L1: Fixed O(1) GPU VRAM LRU resident pool + double-buffered (2-slot)
 *       ping-pong staging slots inside the normative s4x_kv_v1_pool_t layout.
 *   L2: Fixed O(1) 4096-byte-aligned GPU-pinned Host RAM LRU pool
 *       (supports l2_max_pages == 0 for strict 0-MiB L2 direct-to-NVMe mode).
 *   L3: 4096-byte-aligned O_DIRECT NVMe backing file driven by an async
 *       POSIX worker thread pool (default QD=16 parallel pread/pwrite).
 *
 * Zero external runtime dependencies (no Python, no PyTorch, no third-party libs).
 */

#ifndef S4X_KV_TIER_V1_H
#define S4X_KV_TIER_V1_H

#if defined(__has_include)
#  if __has_include("s4x_kv_v1_common.h")
#    include "s4x_kv_v1_common.h"
#  else
#    include "../s4x_kv_v1_common.h"
#  endif
#else
#  include "s4x_kv_v1_common.h"
#endif

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Opaque GPU stream handle, ABI-identical to:
 *   - hipStream_t  (`typedef struct ihipStream_t *hipStream_t;`) on AMD ROCm HIP
 *   - cudaStream_t (`typedef struct CUstream_st *cudaStream_t;`) on NVIDIA CUDA
 *   - void *       in backend-neutral pure C11 translation units
 *
 * All three have identical pointer-sized C ABI while accepting native stream
 * handles without casts on both CUDA and ROCm HIP.
 */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
struct ihipStream_t;
typedef struct ihipStream_t *s4x_kv_tier_stream_t;
#elif defined(__CUDACC__) || defined(CUDA_VERSION)
struct CUstream_st;
typedef struct CUstream_st *s4x_kv_tier_stream_t;
#else
typedef void *s4x_kv_tier_stream_t;
#endif

typedef struct s4x_kv_tier_mgr_s s4x_kv_tier_mgr_t;

typedef enum {
    S4X_KV_TIER_OK                   = 0,
    S4X_KV_TIER_ERR_INVALID_ARG      = 1,
    S4X_KV_TIER_ERR_OOM              = 2,
    S4X_KV_TIER_ERR_CUDA             = 3,
    S4X_KV_TIER_ERR_GPU              = 3,
    S4X_KV_TIER_ERR_IO               = 4,
    S4X_KV_TIER_ERR_NOT_FOUND        = 5,
    S4X_KV_TIER_ERR_CAPACITY         = 6,
    S4X_KV_TIER_ERR_PINNED_EXHAUSTED = 7,
    S4X_KV_TIER_ERR_INTERNAL         = 8
} s4x_kv_tier_status_t;

/* Multi-session, multi-layer logical KV page key. */
typedef struct {
    uint32_t session_id;
    uint16_t layer_id;
    uint16_t reserved;
    uint32_t logical_page;
} s4x_kv_tier_key_t;

/* 3-Tier manager configuration. */
typedef struct {
    int32_t     num_kv_heads;
    int32_t     head_dim;                /* Supported: 64, 128, 256 (and 512 on ROCm) */
    int32_t     l1_cache_pages;          /* Fixed O(1) GPU VRAM LRU resident pool (> 0) */
    int32_t     l1_stage_pages_per_slot; /* Per-slot pages for 2-slot ping-pong staging (>= 0) */
    int32_t     l2_max_pages;            /* Fixed O(1) 4K-aligned pinned Host RAM LRU (0 allowed) */
    int32_t     l3_max_pages;            /* Max pages in L3 NVMe file (0 when l3_nvme_path == NULL) */
    const char *l3_nvme_path;            /* NULL disables L3; non-NULL opens O_RDWR|O_CREAT */
    int32_t     io_threads;              /* Async I/O worker thread count (<= 0 defaults to 16) */
    int32_t     use_o_direct;            /* 1 = strict O_DIRECT (zero OS page cache), 0 = buffered */
} s4x_kv_tier_config_t;

/* Live telemetry and memory accounting counters. */
typedef struct {
    uint64_t l1_hits;
    uint64_t l2_hits;
    uint64_t l3_hits;
    uint64_t l1_evictions;
    uint64_t l2_evictions;
    uint64_t l3_writes;
    uint64_t l3_reads;
    uint64_t nvme_read_bytes;
    uint64_t nvme_write_bytes;
    uint64_t l1_vram_bytes;
    uint64_t l2_pinned_bytes;
    uint64_t l3_disk_bytes;
    uint32_t disk_slot_bytes;
    uint32_t raw_page_bytes;
    int32_t  l1_resident_pages;
    int32_t  l2_resident_pages;
    int32_t  l3_resident_pages;
} s4x_kv_tier_stats_t;

/* Handle returned by s4x_kv_tier_prefetch_begin and consumed by sync/release. */
typedef struct {
    int32_t        stage_slot;       /* 0 or 1 */
    int32_t        num_keys;         /* Number of requested logical keys */
    int32_t        num_l1_hits;      /* Resolved directly in resident L1 cache */
    int32_t        num_l2_hits;      /* Fetched from pinned L2 host RAM */
    int32_t        num_l3_hits;      /* Fetched from L3 NVMe backing store */
    const int32_t *host_page_ids;    /* [num_keys] physical page IDs in L1 pool (host) */
    const int32_t *device_page_ids;  /* [num_keys] physical page IDs in L1 pool (GPU) */
    void          *internal;         /* Opaque manager-owned slot reference */
} s4x_kv_tier_prefetch_handle_t;

#if defined(__GNUC__) || defined(__clang__)
#  define S4X_KV_TIER_INLINE static inline __attribute__((unused))
#else
#  define S4X_KV_TIER_INLINE static inline
#endif

/* Exact raw S4X-KV v1 payload bytes per 64-token page across all kv heads. */
S4X_KV_TIER_INLINE uint32_t s4x_kv_tier_raw_page_bytes(int32_t num_kv_heads, int32_t head_dim) {
    return (uint32_t)num_kv_heads *
           (s4x_kv_v1_k_page_bytes(head_dim) + s4x_kv_v1_v_page_bytes(head_dim));
}

/* 4096-byte aligned disk/DMA slot size per 64-token page. */
S4X_KV_TIER_INLINE uint32_t s4x_kv_tier_disk_slot_bytes(int32_t num_kv_heads, int32_t head_dim) {
    uint32_t raw = s4x_kv_tier_raw_page_bytes(num_kv_heads, head_dim);
    return (raw + 4095u) & ~4095u;
}

/* Create and destroy a 3-tier paged S4X-KV v1 memory manager. */
s4x_kv_tier_status_t s4x_kv_tier_create(
    const s4x_kv_tier_config_t *cfg,
    s4x_kv_tier_mgr_t         **out_mgr
);

s4x_kv_tier_status_t s4x_kv_tier_destroy(s4x_kv_tier_mgr_t *mgr);

/* Return descriptor for the unified L1 GPU VRAM pool (resident cache + 2 staging slots). */
const s4x_kv_v1_pool_t *s4x_kv_tier_get_pool(const s4x_kv_tier_mgr_t *mgr);

/*
 * Seal num_pages 64-token pages on GPU into L1 via the backend seal_page64 kernel.
 * Automatically evicts unpinned LRU L1 pages -> L2 pinned RAM -> L3 O_DIRECT NVMe
 * in batched GPU-packed transfers whenever L1 is full.
 *
 *   keys:           [num_pages] host array of logical page keys
 *   d_k_in:         [num_pages, num_kv_heads, 64, head_dim] fp16/bf16 on GPU
 *   d_v_in:         [num_pages, num_kv_heads, 64, head_dim] fp16/bf16 on GPU
 *   num_pages:      number of 64-token pages to seal (>= 0; may exceed l1_cache_pages)
 *   dtype:          S4X_KV_DTYPE_F16 or S4X_KV_DTYPE_BF16
 *   compute_stream: stream on which seal_page64 executes
 *   copy_stream:    stream on which eviction pack + D2H executes (may equal compute_stream)
 */
s4x_kv_tier_status_t s4x_kv_tier_seal_batch(
    s4x_kv_tier_mgr_t       *mgr,
    const s4x_kv_tier_key_t *keys,
    const void              *d_k_in,
    const void              *d_v_in,
    int32_t                  num_pages,
    s4x_kv_v1_dtype_t        dtype,
    s4x_kv_tier_stream_t     compute_stream,
    s4x_kv_tier_stream_t     copy_stream
);

/* Flush all unpinned L1 pages down to L2 pinned Host RAM (requires l2_max_pages > 0). */
s4x_kv_tier_status_t s4x_kv_tier_evict_l1_to_l2(
    s4x_kv_tier_mgr_t    *mgr,
    s4x_kv_tier_stream_t  copy_stream
);

/* Flush all unpinned L1 and L2 pages down to L3 NVMe (requires l3_nvme_path != NULL). */
s4x_kv_tier_status_t s4x_kv_tier_evict_all_to_l3(
    s4x_kv_tier_mgr_t    *mgr,
    s4x_kv_tier_stream_t  copy_stream
);

/*
 * Begin an asynchronous prefetch of n_keys pages into GPU VRAM using staging slot
 * `stage_slot` in {0, 1}.
 *
 *   - L1 hits are pinned in place with zero DMA/NVMe traffic.
 *   - L2/L3 misses are staged directly into 4096-byte-aligned GPU-pinned host
 *     slabs via QD=io_threads parallel O_DIRECT preads (zero host memcpy for L3),
 *     then transferred via contiguous H2D async DMA + fused GPU unpack onto
 *     `copy_stream`.
 *   - Non-blocking on the caller thread so GPU compute on `compute_stream` runs
 *     concurrently with NVMe reads and PCIe H2D transfers.
 */
s4x_kv_tier_status_t s4x_kv_tier_prefetch_begin(
    s4x_kv_tier_mgr_t             *mgr,
    const s4x_kv_tier_key_t       *keys,
    int32_t                        n_keys,
    int32_t                        stage_slot,
    s4x_kv_tier_stream_t           copy_stream,
    s4x_kv_tier_prefetch_handle_t *out_handle
);

/*
 * Order `compute_stream` to wait on the prefetched pages' GPU readiness event.
 * Waits on the host only until background I/O completes and the async H2D+unpack
 * event is enqueued onto `copy_stream` (no host-GPU synchronization).
 */
s4x_kv_tier_status_t s4x_kv_tier_prefetch_sync_to_stream(
    s4x_kv_tier_mgr_t             *mgr,
    s4x_kv_tier_prefetch_handle_t *handle,
    s4x_kv_tier_stream_t           compute_stream
);

/*
 * Release a prefetched handle after `compute_stream` work referencing its pages
 * has been enqueued. Records a non-blocking stream event so neither staging slots
 * nor pinned L1/L2 pages can be overwritten before `compute_stream` completes.
 */
s4x_kv_tier_status_t s4x_kv_tier_release(
    s4x_kv_tier_mgr_t             *mgr,
    s4x_kv_tier_prefetch_handle_t *handle,
    s4x_kv_tier_stream_t           compute_stream
);

/* Query or reset live telemetry counters. */
s4x_kv_tier_status_t s4x_kv_tier_get_stats(
    const s4x_kv_tier_mgr_t *mgr,
    s4x_kv_tier_stats_t     *out_stats
);

s4x_kv_tier_status_t s4x_kv_tier_reset_stats(s4x_kv_tier_mgr_t *mgr);

#ifdef __cplusplus
}
#endif

#endif /* S4X_KV_TIER_V1_H */
