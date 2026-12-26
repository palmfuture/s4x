/*
 * Copyright 2026 S4X Authors
 * SPDX-License-Identifier: Apache-2.0
 *
 * S4X-KV v1 3-Tier Paged Memory Manager Implementation for AMD RDNA 4 (gfx1200)
 *
 * Features:
 *   - Vectorized uint4 GPU pack/unpack kernels (0 B scratch, 0 VGPR/SGPR spill)
 *   - Preallocated O(1) linear-probing hash table (zero hot-path malloc)
 *   - Intrusive O(1) doubly-linked LRU lists for L1 GPU VRAM and L2 Pinned RAM
 *   - 4096-byte-aligned hipHostRegister zero-copy staging slabs
 *   - QD=16 (configurable) POSIX async I/O worker pool with strict O_DIRECT
 *   - Double-buffered 2-slot ping-pong prefetch with async background DMA enqueue
 *     and GPU-side event ordering (zero host-GPU stalls in overlapped decode)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../s4x_kv_tier_v1.h"
#include "s4x_kv_v1_gfx1200.h"

#include <hip/hip_runtime.h>

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kNumStageSlots = 2;
constexpr int32_t kDefaultIoThreads = 16;
constexpr int32_t kEmptyBucket = -1;

static inline uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static inline uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    --v;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static inline bool keys_equal(const s4x_kv_tier_key_t &a, const s4x_kv_tier_key_t &b) {
    return a.session_id == b.session_id &&
           a.layer_id == b.layer_id &&
           a.reserved == b.reserved &&
           a.logical_page == b.logical_page;
}

static inline uint64_t hash_key(const s4x_kv_tier_key_t &k) {
    uint64_t x = ((uint64_t)k.session_id << 32) |
                 ((uint64_t)k.layer_id << 16) |
                 (uint64_t)k.reserved;
    uint64_t y = (uint64_t)k.logical_page * 0x9E3779B97F4A7C15ULL;
    x ^= y + 0xBF58476D1CE4E5B9ULL + (x << 6) + (x >> 2);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static int pread_full(int fd, void *buf, size_t count, off_t offset) {
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < count) {
        ssize_t n = ::pread(fd, p + done, count - done, offset + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) {
            return -EIO;
        }
        done += static_cast<size_t>(n);
    }
    return 0;
}

static int pwrite_full(int fd, const void *buf, size_t count, off_t offset) {
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    size_t done = 0;
    while (done < count) {
        ssize_t n = ::pwrite(fd, p + done, count - done, offset + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) {
            return -EIO;
        }
        done += static_cast<size_t>(n);
    }
    return 0;
}

static s4x_kv_tier_status_t alloc_pinned_4k(size_t bytes, void **out_ptr) {
    *out_ptr = nullptr;
    size_t aligned = align_up_sz(bytes == 0 ? 4096u : bytes, 4096u);
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 4096u, aligned) != 0 || ptr == nullptr) {
        return S4X_KV_TIER_ERR_OOM;
    }
    std::memset(ptr, 0, aligned);
    hipError_t err = hipHostRegister(ptr, aligned, hipHostRegisterDefault);
    if (err != hipSuccess) {
        std::free(ptr);
        return S4X_KV_TIER_ERR_GPU;
    }
    *out_ptr = ptr;
    return S4X_KV_TIER_OK;
}

static void free_pinned_4k(void *ptr) {
    if (ptr != nullptr) {
        (void)hipHostUnregister(ptr);
        std::free(ptr);
    }
}

}  // namespace

/* ============================================================================
 * Vectorized uint4 GPU Pack / Unpack Kernels (0 B scratch, 0 VGPR/SGPR spill)
 * ============================================================================ */

extern "C" __global__ __launch_bounds__(256, 4)
void s4x_kv_tier_pack_batch_kernel(
    const uint4 *__restrict__ k_q,
    const uint4 *__restrict__ k_mu,
    const uint4 *__restrict__ k_rms,
    const uint4 *__restrict__ v_q,
    const uint4 *__restrict__ v_rms,
    const int32_t *__restrict__ src_page_ids,
    uint4 *__restrict__ dst_blobs,
    uint32_t u4_kq,
    uint32_t u4_kmu,
    uint32_t u4_krms,
    uint32_t u4_vq,
    uint32_t u4_vrms,
    uint32_t u4_slot_stride,
    int32_t  num_pages
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= num_pages) return;

    const size_t phys = static_cast<size_t>(src_page_ids[b]);
    uint4 *dst = dst_blobs + static_cast<size_t>(b) * static_cast<size_t>(u4_slot_stride);

    const uint4 *src_kq = k_q + phys * static_cast<size_t>(u4_kq);
    for (uint32_t i = threadIdx.x; i < u4_kq; i += blockDim.x) {
        dst[i] = src_kq[i];
    }
    dst += u4_kq;

    const uint4 *src_kmu = k_mu + phys * static_cast<size_t>(u4_kmu);
    for (uint32_t i = threadIdx.x; i < u4_kmu; i += blockDim.x) {
        dst[i] = src_kmu[i];
    }
    dst += u4_kmu;

    const uint4 *src_krms = k_rms + phys * static_cast<size_t>(u4_krms);
    for (uint32_t i = threadIdx.x; i < u4_krms; i += blockDim.x) {
        dst[i] = src_krms[i];
    }
    dst += u4_krms;

    const uint4 *src_vq = v_q + phys * static_cast<size_t>(u4_vq);
    for (uint32_t i = threadIdx.x; i < u4_vq; i += blockDim.x) {
        dst[i] = src_vq[i];
    }
    dst += u4_vq;

    const uint4 *src_vrms = v_rms + phys * static_cast<size_t>(u4_vrms);
    for (uint32_t i = threadIdx.x; i < u4_vrms; i += blockDim.x) {
        dst[i] = src_vrms[i];
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void s4x_kv_tier_unpack_batch_kernel(
    const uint4 *__restrict__ src_blobs,
    const int32_t *__restrict__ dst_page_ids,
    uint4 *__restrict__ k_q,
    uint4 *__restrict__ k_mu,
    uint4 *__restrict__ k_rms,
    uint4 *__restrict__ v_q,
    uint4 *__restrict__ v_rms,
    uint32_t u4_kq,
    uint32_t u4_kmu,
    uint32_t u4_krms,
    uint32_t u4_vq,
    uint32_t u4_vrms,
    uint32_t u4_slot_stride,
    int32_t  num_pages
) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= num_pages) return;

    const size_t phys = static_cast<size_t>(dst_page_ids[b]);
    const uint4 *src = src_blobs + static_cast<size_t>(b) * static_cast<size_t>(u4_slot_stride);

    uint4 *dst_kq = k_q + phys * static_cast<size_t>(u4_kq);
    for (uint32_t i = threadIdx.x; i < u4_kq; i += blockDim.x) {
        dst_kq[i] = src[i];
    }
    src += u4_kq;

    uint4 *dst_kmu = k_mu + phys * static_cast<size_t>(u4_kmu);
    for (uint32_t i = threadIdx.x; i < u4_kmu; i += blockDim.x) {
        dst_kmu[i] = src[i];
    }
    src += u4_kmu;

    uint4 *dst_krms = k_rms + phys * static_cast<size_t>(u4_krms);
    for (uint32_t i = threadIdx.x; i < u4_krms; i += blockDim.x) {
        dst_krms[i] = src[i];
    }
    src += u4_krms;

    uint4 *dst_vq = v_q + phys * static_cast<size_t>(u4_vq);
    for (uint32_t i = threadIdx.x; i < u4_vq; i += blockDim.x) {
        dst_vq[i] = src[i];
    }
    src += u4_vq;

    uint4 *dst_vrms = v_rms + phys * static_cast<size_t>(u4_vrms);
    for (uint32_t i = threadIdx.x; i < u4_vrms; i += blockDim.x) {
        dst_vrms[i] = src[i];
    }
}

/* ============================================================================
 * Internal Data Structures
 * ============================================================================ */

struct PageEntry {
    s4x_kv_tier_key_t key;
    int32_t           l1_slot;
    int32_t           l2_slot;
    int32_t           l3_slot;
    int32_t           l1_pin;
    int32_t           l2_pin;
    int32_t           l1_prev;
    int32_t           l1_next;
    int32_t           l2_prev;
    int32_t           l2_next;
    uint32_t          inflight_batch_id;
    int32_t           inflight_phys_page;
    uint8_t           l1_dirty;
    uint8_t           l2_dirty;
    uint8_t           in_use;
    uint8_t           pad;
};

struct SyncBatchState {
    std::mutex              mu;
    std::condition_variable cv;
    int32_t                 remaining;
    int                     error;
};

enum class IoOpKind : uint8_t {
    L3_PREAD_TO_STAGE = 0,
    L2_COPY_TO_STAGE  = 1,
    L3_PWRITE_SYNC    = 2
};

struct IoWorkItem {
    IoOpKind        kind;
    int32_t         slot_idx;     /* for prefetch ops */
    void           *host_buf;     /* destination (pread/copy) or source (pwrite) */
    const void     *src_buf;      /* source for L2_COPY_TO_STAGE */
    size_t          nbytes;
    off_t           file_offset;
    SyncBatchState *sync_batch;   /* non-null for L3_PWRITE_SYNC */
};

struct StageSlotState {
    uint8_t  *h_stage_blob;       /* 4K-aligned GPU-pinned [l1_stage_pages_per_slot * disk_slot_bytes] */
    uint8_t  *d_stage_blob;       /* GPU [l1_stage_pages_per_slot * disk_slot_bytes] */
    int32_t  *h_stage_dst_pages;  /* Pinned [l1_stage_pages_per_slot] */
    int32_t  *d_stage_dst_pages;  /* GPU [l1_stage_pages_per_slot] */
    int32_t  *h_out_page_ids;     /* Pinned [max_prefetch_keys] */
    int32_t  *d_out_page_ids;     /* GPU [max_prefetch_keys] */

    hipEvent_t h2d_done_event;
    hipEvent_t ready_event;
    hipEvent_t released_event;

    bool has_h2d_event;
    bool has_release_event;
    bool active;
    bool released;
    bool needs_ready_event;

    int32_t     num_keys;
    int32_t     num_misses;
    hipStream_t copy_stream;

    std::vector<int32_t> pinned_l1_entries;
    std::vector<int32_t> pinned_l2_entries;

    std::mutex              mu;
    std::condition_variable done_cv;
    std::atomic<int32_t>    pending_io;
    bool                    dma_submitted;
    int                     io_error;
    hipError_t              hip_error;
};

struct s4x_kv_tier_mgr_s {
    s4x_kv_tier_config_t cfg;
    int                  hip_device;
    s4x_kv_v1_pool_t     pool;

    /* Per-page geometry */
    uint32_t raw_page_bytes;
    uint32_t disk_slot_bytes;
    uint32_t u4_kq;
    uint32_t u4_kmu;
    uint32_t u4_krms;
    uint32_t u4_vq;
    uint32_t u4_vrms;
    uint32_t u4_slot_stride;

    int32_t total_l1_pool_pages;
    int32_t max_prefetch_keys;
    int32_t evict_batch_cap;

    /* Preallocated O(1) entry pool & open-addressing hash table */
    int32_t                max_entries;
    uint32_t               bucket_mask;
    std::vector<PageEntry> entries;
    std::vector<int32_t>   buckets;
    std::vector<int32_t>   free_entries;

    /* L1 & L2 free slot stacks and intrusive LRU heads/tails */
    std::vector<int32_t> l1_free_slots;
    int32_t              l1_lru_head;
    int32_t              l1_lru_tail;
    int32_t              l1_resident_count;

    uint8_t             *h_l2_slab;
    std::vector<int32_t> l2_free_slots;
    int32_t              l2_lru_head;
    int32_t              l2_lru_tail;
    int32_t              l2_resident_count;

    /* L3 NVMe backing store */
    int                  l3_fd;
    int32_t              l3_next_slot;
    std::vector<int32_t> l3_free_slots;
    int32_t              l3_resident_count;

    /* Eviction & sealing staging buffers */
    uint8_t   *h_evict_blob;
    uint8_t   *d_evict_blob;
    int32_t   *h_evict_src_pages;
    int32_t   *d_evict_src_pages;
    int32_t   *h_seal_page_ids;
    int32_t   *d_seal_page_ids;
    hipEvent_t evict_sync_event;

    /* Double-buffered 2-slot prefetch state */
    StageSlotState slots[kNumStageSlots];
    uint32_t       batch_seq;

    /* Thread pool for parallel QD=16 pread/pwrite & parallel L2 gather */
    std::vector<std::thread> workers;
    std::mutex               queue_mu;
    std::condition_variable  queue_cv;
    std::deque<IoWorkItem>   work_queue;
    bool                     stop_workers;

    /* Serializes HIP enqueue calls onto copy_stream from worker/caller threads */
    std::mutex copy_stream_mu;

    /* Telemetry counters */
    s4x_kv_tier_stats_t stats;
};

/* ============================================================================
 * O(1) Hash Table & Intrusive LRU Helpers
 * ============================================================================ */

static int32_t ht_find(const s4x_kv_tier_mgr_t *mgr, const s4x_kv_tier_key_t &key) {
    uint32_t idx = static_cast<uint32_t>(hash_key(key)) & mgr->bucket_mask;
    while (true) {
        int32_t ei = mgr->buckets[idx];
        if (ei == kEmptyBucket) return -1;
        if (keys_equal(mgr->entries[ei].key, key)) return ei;
        idx = (idx + 1u) & mgr->bucket_mask;
    }
}

static int32_t ht_insert(s4x_kv_tier_mgr_t *mgr, const s4x_kv_tier_key_t &key) {
    if (mgr->free_entries.empty()) return -1;
    int32_t ei = mgr->free_entries.back();
    mgr->free_entries.pop_back();

    PageEntry &e = mgr->entries[ei];
    e.key = key;
    e.l1_slot = -1;
    e.l2_slot = -1;
    e.l3_slot = -1;
    e.l1_pin = 0;
    e.l2_pin = 0;
    e.l1_prev = -1;
    e.l1_next = -1;
    e.l2_prev = -1;
    e.l2_next = -1;
    e.inflight_batch_id = 0;
    e.inflight_phys_page = -1;
    e.l1_dirty = 0;
    e.l2_dirty = 0;
    e.in_use = 1;

    uint32_t idx = static_cast<uint32_t>(hash_key(key)) & mgr->bucket_mask;
    while (mgr->buckets[idx] != kEmptyBucket) {
        idx = (idx + 1u) & mgr->bucket_mask;
    }
    mgr->buckets[idx] = ei;
    return ei;
}

static void l1_lru_remove(s4x_kv_tier_mgr_t *mgr, int32_t ei) {
    PageEntry &e = mgr->entries[ei];
    if (e.l1_prev >= 0) mgr->entries[e.l1_prev].l1_next = e.l1_next;
    else if (mgr->l1_lru_head == ei) mgr->l1_lru_head = e.l1_next;

    if (e.l1_next >= 0) mgr->entries[e.l1_next].l1_prev = e.l1_prev;
    else if (mgr->l1_lru_tail == ei) mgr->l1_lru_tail = e.l1_prev;

    e.l1_prev = -1;
    e.l1_next = -1;
}

static void l1_lru_push_front(s4x_kv_tier_mgr_t *mgr, int32_t ei) {
    PageEntry &e = mgr->entries[ei];
    e.l1_prev = -1;
    e.l1_next = mgr->l1_lru_head;
    if (mgr->l1_lru_head >= 0) {
        mgr->entries[mgr->l1_lru_head].l1_prev = ei;
    } else {
        mgr->l1_lru_tail = ei;
    }
    mgr->l1_lru_head = ei;
}

static void l1_lru_touch(s4x_kv_tier_mgr_t *mgr, int32_t ei) {
    if (mgr->l1_lru_head == ei) return;
    l1_lru_remove(mgr, ei);
    l1_lru_push_front(mgr, ei);
}

static void l2_lru_remove(s4x_kv_tier_mgr_t *mgr, int32_t ei) {
    PageEntry &e = mgr->entries[ei];
    if (e.l2_prev >= 0) mgr->entries[e.l2_prev].l2_next = e.l2_next;
    else if (mgr->l2_lru_head == ei) mgr->l2_lru_head = e.l2_next;

    if (e.l2_next >= 0) mgr->entries[e.l2_next].l2_prev = e.l2_prev;
    else if (mgr->l2_lru_tail == ei) mgr->l2_lru_tail = e.l2_prev;

    e.l2_prev = -1;
    e.l2_next = -1;
}

static void l2_lru_push_front(s4x_kv_tier_mgr_t *mgr, int32_t ei) {
    PageEntry &e = mgr->entries[ei];
    e.l2_prev = -1;
    e.l2_next = mgr->l2_lru_head;
    if (mgr->l2_lru_head >= 0) {
        mgr->entries[mgr->l2_lru_head].l2_prev = ei;
    } else {
        mgr->l2_lru_tail = ei;
    }
    mgr->l2_lru_head = ei;
}

static void l2_lru_touch(s4x_kv_tier_mgr_t *mgr, int32_t ei) {
    if (mgr->l2_lru_head == ei) return;
    l2_lru_remove(mgr, ei);
    l2_lru_push_front(mgr, ei);
}

/* ============================================================================
 * GPU Pack / Unpack & Async DMA Submission Helpers
 * ============================================================================ */

static hipError_t launch_pack_batch(
    const s4x_kv_tier_mgr_t *mgr,
    const int32_t           *d_src_page_ids,
    uint8_t                 *d_dst_blobs,
    int32_t                  num_pages,
    hipStream_t              stream
) {
    if (num_pages <= 0) return hipSuccess;
    hipLaunchKernelGGL(
        s4x_kv_tier_pack_batch_kernel,
        dim3(static_cast<uint32_t>(num_pages), 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream,
        reinterpret_cast<const uint4 *>(mgr->pool.k_q),
        reinterpret_cast<const uint4 *>(mgr->pool.k_mu),
        reinterpret_cast<const uint4 *>(mgr->pool.k_rms),
        reinterpret_cast<const uint4 *>(mgr->pool.v_q),
        reinterpret_cast<const uint4 *>(mgr->pool.v_rms),
        d_src_page_ids,
        reinterpret_cast<uint4 *>(d_dst_blobs),
        mgr->u4_kq,
        mgr->u4_kmu,
        mgr->u4_krms,
        mgr->u4_vq,
        mgr->u4_vrms,
        mgr->u4_slot_stride,
        num_pages
    );
    return hipGetLastError();
}

static hipError_t launch_unpack_batch(
    const s4x_kv_tier_mgr_t *mgr,
    const uint8_t           *d_src_blobs,
    const int32_t           *d_dst_page_ids,
    int32_t                  num_pages,
    hipStream_t              stream
) {
    if (num_pages <= 0) return hipSuccess;
    hipLaunchKernelGGL(
        s4x_kv_tier_unpack_batch_kernel,
        dim3(static_cast<uint32_t>(num_pages), 1u, 1u),
        dim3(256u, 1u, 1u),
        0,
        stream,
        reinterpret_cast<const uint4 *>(d_src_blobs),
        d_dst_page_ids,
        reinterpret_cast<uint4 *>(mgr->pool.k_q),
        reinterpret_cast<uint4 *>(mgr->pool.k_mu),
        reinterpret_cast<uint4 *>(mgr->pool.k_rms),
        reinterpret_cast<uint4 *>(mgr->pool.v_q),
        reinterpret_cast<uint4 *>(mgr->pool.v_rms),
        mgr->u4_kq,
        mgr->u4_kmu,
        mgr->u4_krms,
        mgr->u4_vq,
        mgr->u4_vrms,
        mgr->u4_slot_stride,
        num_pages
    );
    return hipGetLastError();
}

static void submit_stage_dma_from_worker(s4x_kv_tier_mgr_t *mgr, int32_t slot_idx) {
    StageSlotState &st = mgr->slots[slot_idx];
    hipError_t herr = hipSuccess;

    if (st.io_error == 0 && st.num_misses > 0) {
        std::lock_guard<std::mutex> stream_lk(mgr->copy_stream_mu);
        hipStream_t cs = st.copy_stream;

        if (st.has_release_event) {
            herr = hipStreamWaitEvent(cs, st.released_event, 0);
        }
        if (herr == hipSuccess) {
            size_t blob_bytes = static_cast<size_t>(st.num_misses) *
                                static_cast<size_t>(mgr->disk_slot_bytes);
            herr = hipMemcpyAsync(st.d_stage_blob, st.h_stage_blob, blob_bytes,
                                  hipMemcpyHostToDevice, cs);
        }
        if (herr == hipSuccess) {
            herr = hipMemcpyAsync(st.d_stage_dst_pages, st.h_stage_dst_pages,
                                  static_cast<size_t>(st.num_misses) * sizeof(int32_t),
                                  hipMemcpyHostToDevice, cs);
        }
        if (herr == hipSuccess) {
            herr = hipMemcpyAsync(st.d_out_page_ids, st.h_out_page_ids,
                                  static_cast<size_t>(st.num_keys) * sizeof(int32_t),
                                  hipMemcpyHostToDevice, cs);
        }
        if (herr == hipSuccess) {
            herr = hipEventRecord(st.h2d_done_event, cs);
            if (herr == hipSuccess) st.has_h2d_event = true;
        }
        if (herr == hipSuccess) {
            herr = launch_unpack_batch(mgr, st.d_stage_blob, st.d_stage_dst_pages,
                                       st.num_misses, cs);
        }
        if (herr == hipSuccess) {
            herr = hipEventRecord(st.ready_event, cs);
        }
    }

    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.hip_error = herr;
        st.dma_submitted = true;
    }
    st.done_cv.notify_all();
}

static void worker_loop(s4x_kv_tier_mgr_t *mgr) {
    (void)hipSetDevice(mgr->hip_device);
    while (true) {
        IoWorkItem item;
        {
            std::unique_lock<std::mutex> lk(mgr->queue_mu);
            mgr->queue_cv.wait(lk, [&]() {
                return mgr->stop_workers || !mgr->work_queue.empty();
            });
            if (mgr->stop_workers && mgr->work_queue.empty()) {
                return;
            }
            item = mgr->work_queue.front();
            mgr->work_queue.pop_front();
        }

        if (item.kind == IoOpKind::L3_PREAD_TO_STAGE) {
            int rc = pread_full(mgr->l3_fd, item.host_buf, item.nbytes, item.file_offset);
            StageSlotState &st = mgr->slots[item.slot_idx];
            if (rc != 0) {
                std::lock_guard<std::mutex> lk(st.mu);
                if (st.io_error == 0) st.io_error = rc;
            }
            if (st.pending_io.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                submit_stage_dma_from_worker(mgr, item.slot_idx);
            }
        } else if (item.kind == IoOpKind::L2_COPY_TO_STAGE) {
            std::memcpy(item.host_buf, item.src_buf, item.nbytes);
            StageSlotState &st = mgr->slots[item.slot_idx];
            if (st.pending_io.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                submit_stage_dma_from_worker(mgr, item.slot_idx);
            }
        } else if (item.kind == IoOpKind::L3_PWRITE_SYNC) {
            int rc = pwrite_full(mgr->l3_fd, item.host_buf, item.nbytes, item.file_offset);
            SyncBatchState *sb = item.sync_batch;
            std::lock_guard<std::mutex> lk(sb->mu);
            if (rc != 0 && sb->error == 0) sb->error = rc;
            sb->remaining -= 1;
            if (sb->remaining == 0) {
                sb->cv.notify_all();
            }
        }
    }
}

/* ============================================================================
 * Parallel Coalesced L3 Write Helper
 * ============================================================================ */

struct WriteSpan {
    const uint8_t *buf;
    int32_t        l3_start;
    int32_t        count;
};

static s4x_kv_tier_status_t write_l3_parallel(
    s4x_kv_tier_mgr_t            *mgr,
    const std::vector<WriteSpan> &raw_spans
) {
    if (raw_spans.empty()) return S4X_KV_TIER_OK;
    if (mgr->l3_fd < 0) return S4X_KV_TIER_ERR_IO;

    const int32_t nthreads = static_cast<int32_t>(mgr->workers.size());
    const size_t slot_bytes = static_cast<size_t>(mgr->disk_slot_bytes);
    const int32_t min_pages_per_chunk = std::max<int32_t>(
        1, static_cast<int32_t>((131072u + mgr->disk_slot_bytes - 1u) / mgr->disk_slot_bytes));

    /* Split any large contiguous span across worker threads to saturate NVMe QD
     * while keeping each O_DIRECT transfer >= ~128 KiB for peak NVMe efficiency. */
    std::vector<IoWorkItem> items;
    items.reserve(raw_spans.size() + static_cast<size_t>(nthreads));

    for (const auto &sp : raw_spans) {
        if (raw_spans.size() < static_cast<size_t>(nthreads) && sp.count > min_pages_per_chunk) {
            int32_t chunks = std::min(nthreads, std::max<int32_t>(1, sp.count / min_pages_per_chunk));
            int32_t base = sp.count / chunks;
            int32_t rem = sp.count % chunks;
            int32_t off = 0;
            for (int32_t c = 0; c < chunks; ++c) {
                int32_t len = base + (c < rem ? 1 : 0);
                IoWorkItem it;
                it.kind = IoOpKind::L3_PWRITE_SYNC;
                it.slot_idx = -1;
                it.host_buf = const_cast<uint8_t *>(sp.buf + static_cast<size_t>(off) * slot_bytes);
                it.src_buf = nullptr;
                it.nbytes = static_cast<size_t>(len) * slot_bytes;
                it.file_offset = static_cast<off_t>(sp.l3_start + off) * static_cast<off_t>(slot_bytes);
                it.sync_batch = nullptr;
                items.push_back(it);
                off += len;
            }
        } else {
            IoWorkItem it;
            it.kind = IoOpKind::L3_PWRITE_SYNC;
            it.slot_idx = -1;
            it.host_buf = const_cast<uint8_t *>(sp.buf);
            it.src_buf = nullptr;
            it.nbytes = static_cast<size_t>(sp.count) * slot_bytes;
            it.file_offset = static_cast<off_t>(sp.l3_start) * static_cast<off_t>(slot_bytes);
            it.sync_batch = nullptr;
            items.push_back(it);
        }
    }

    SyncBatchState sb;
    sb.remaining = static_cast<int32_t>(items.size());
    sb.error = 0;
    for (auto &it : items) it.sync_batch = &sb;

    {
        std::lock_guard<std::mutex> lk(mgr->queue_mu);
        for (const auto &it : items) {
            mgr->work_queue.push_back(it);
        }
    }
    mgr->queue_cv.notify_all();

    {
        std::unique_lock<std::mutex> lk(sb.mu);
        sb.cv.wait(lk, [&]() { return sb.remaining == 0; });
    }
    return (sb.error == 0) ? S4X_KV_TIER_OK : S4X_KV_TIER_ERR_IO;
}

/* ============================================================================
 * Pin Reclamation & Tier Eviction Helpers
 * ============================================================================ */

static void reclaim_slot_pins(s4x_kv_tier_mgr_t *mgr, int32_t slot_idx, bool wait_events) {
    StageSlotState &st = mgr->slots[slot_idx];
    if (!st.released) return;

    if (!st.pinned_l1_entries.empty()) {
        bool ready = true;
        if (st.has_release_event) {
            if (wait_events) {
                (void)hipEventSynchronize(st.released_event);
            } else {
                ready = (hipEventQuery(st.released_event) == hipSuccess);
            }
        }
        if (ready) {
            for (int32_t ei : st.pinned_l1_entries) {
                if (mgr->entries[ei].l1_pin > 0) mgr->entries[ei].l1_pin -= 1;
            }
            st.pinned_l1_entries.clear();
        }
    }

    if (!st.pinned_l2_entries.empty()) {
        bool ready = true;
        if (st.has_h2d_event) {
            if (wait_events) {
                (void)hipEventSynchronize(st.h2d_done_event);
            } else {
                ready = (hipEventQuery(st.h2d_done_event) == hipSuccess);
            }
        }
        if (ready) {
            for (int32_t ei : st.pinned_l2_entries) {
                if (mgr->entries[ei].l2_pin > 0) mgr->entries[ei].l2_pin -= 1;
            }
            st.pinned_l2_entries.clear();
        }
    }

    if (st.pinned_l1_entries.empty() && st.pinned_l2_entries.empty()) {
        st.active = false;
    }
}

static void reclaim_all_released_pins(s4x_kv_tier_mgr_t *mgr, bool wait_events) {
    for (int32_t s = 0; s < kNumStageSlots; ++s) {
        reclaim_slot_pins(mgr, s, wait_events);
    }
}

static int32_t alloc_l3_slot(s4x_kv_tier_mgr_t *mgr) {
    if (!mgr->l3_free_slots.empty()) {
        int32_t slot = mgr->l3_free_slots.back();
        mgr->l3_free_slots.pop_back();
        return slot;
    }
    if (mgr->l3_next_slot < mgr->cfg.l3_max_pages) {
        return mgr->l3_next_slot++;
    }
    return -1;
}

static s4x_kv_tier_status_t evict_l2_victims_to_l3(
    s4x_kv_tier_mgr_t          *mgr,
    const std::vector<int32_t> &victims
) {
    if (victims.empty()) return S4X_KV_TIER_OK;
    if (mgr->l3_fd < 0) return S4X_KV_TIER_ERR_CAPACITY;

    const size_t slot_bytes = static_cast<size_t>(mgr->disk_slot_bytes);
    std::vector<int32_t> dirty_entries;
    dirty_entries.reserve(victims.size());

    for (int32_t ei : victims) {
        PageEntry &e = mgr->entries[ei];
        if (e.l2_dirty || e.l3_slot < 0) {
            if (e.l3_slot < 0) {
                int32_t s3 = alloc_l3_slot(mgr);
                if (s3 < 0) return S4X_KV_TIER_ERR_CAPACITY;
                e.l3_slot = s3;
                mgr->l3_resident_count += 1;
            }
            dirty_entries.push_back(ei);
        }
    }

    if (!dirty_entries.empty()) {
        /* Coalesce runs that are contiguous in BOTH L2 host RAM and L3 disk slots */
        std::vector<WriteSpan> spans;
        spans.reserve(dirty_entries.size());
        size_t i = 0;
        while (i < dirty_entries.size()) {
            int32_t ei0 = dirty_entries[i];
            int32_t l2_0 = mgr->entries[ei0].l2_slot;
            int32_t l3_0 = mgr->entries[ei0].l3_slot;
            int32_t cnt = 1;
            while (i + static_cast<size_t>(cnt) < dirty_entries.size()) {
                int32_t ein = dirty_entries[i + static_cast<size_t>(cnt)];
                if (mgr->entries[ein].l2_slot == l2_0 + cnt &&
                    mgr->entries[ein].l3_slot == l3_0 + cnt) {
                    ++cnt;
                } else {
                    break;
                }
            }
            spans.push_back({mgr->h_l2_slab + static_cast<size_t>(l2_0) * slot_bytes, l3_0, cnt});
            i += static_cast<size_t>(cnt);
        }

        s4x_kv_tier_status_t st = write_l3_parallel(mgr, spans);
        if (st != S4X_KV_TIER_OK) return st;

        mgr->stats.l3_writes += dirty_entries.size();
        mgr->stats.nvme_write_bytes += dirty_entries.size() * slot_bytes;
    }

    for (int32_t ei : victims) {
        PageEntry &e = mgr->entries[ei];
        l2_lru_remove(mgr, ei);
        mgr->l2_free_slots.push_back(e.l2_slot);
        e.l2_slot = -1;
        e.l2_dirty = 0;
        mgr->l2_resident_count -= 1;
        mgr->stats.l2_evictions += 1;
    }
    return S4X_KV_TIER_OK;
}

static s4x_kv_tier_status_t ensure_l2_free_slots(s4x_kv_tier_mgr_t *mgr, int32_t needed) {
    if (static_cast<int32_t>(mgr->l2_free_slots.size()) >= needed) {
        return S4X_KV_TIER_OK;
    }
    reclaim_all_released_pins(mgr, false);
    int32_t deficit = needed - static_cast<int32_t>(mgr->l2_free_slots.size());
    if (deficit <= 0) return S4X_KV_TIER_OK;

    std::vector<int32_t> victims;
    victims.reserve(static_cast<size_t>(deficit));
    for (int32_t cur = mgr->l2_lru_tail;
         cur >= 0 && static_cast<int32_t>(victims.size()) < deficit;
         cur = mgr->entries[cur].l2_prev) {
        if (mgr->entries[cur].l2_pin == 0) {
            victims.push_back(cur);
        }
    }

    if (static_cast<int32_t>(victims.size()) < deficit) {
        reclaim_all_released_pins(mgr, true);
        victims.clear();
        for (int32_t cur = mgr->l2_lru_tail;
             cur >= 0 && static_cast<int32_t>(victims.size()) < deficit;
             cur = mgr->entries[cur].l2_prev) {
            if (mgr->entries[cur].l2_pin == 0) {
                victims.push_back(cur);
            }
        }
    }

    if (static_cast<int32_t>(victims.size()) < deficit) {
        return S4X_KV_TIER_ERR_PINNED_EXHAUSTED;
    }
    return evict_l2_victims_to_l3(mgr, victims);
}

/*
 * Evict a list of unpinned L1 entries.
 * If force_direct_to_l3 == true (or l2_max_pages == 0), dirty pages bypass L2
 * and write directly from the 4K-aligned pinned eviction buffer to L3 NVMe.
 */
static s4x_kv_tier_status_t evict_l1_victims(
    s4x_kv_tier_mgr_t          *mgr,
    const std::vector<int32_t> &victims,
    bool                        force_direct_to_l3,
    hipStream_t                 compute_stream,
    hipStream_t                 copy_stream
) {
    if (victims.empty()) return S4X_KV_TIER_OK;

    const bool use_l2 = (!force_direct_to_l3 && mgr->cfg.l2_max_pages > 0);
    if (!use_l2 && mgr->l3_fd < 0) {
        return S4X_KV_TIER_ERR_CAPACITY;
    }

    std::vector<int32_t> dirty;
    dirty.reserve(victims.size());

    for (int32_t ei : victims) {
        PageEntry &e = mgr->entries[ei];
        const bool already_backed = force_direct_to_l3
            ? (!e.l1_dirty && e.l3_slot >= 0)
            : (!e.l1_dirty && (e.l2_slot >= 0 || e.l3_slot >= 0));
        if (already_backed) {
            l1_lru_remove(mgr, ei);
            mgr->l1_free_slots.push_back(e.l1_slot);
            e.l1_slot = -1;
            mgr->l1_resident_count -= 1;
            mgr->stats.l1_evictions += 1;
        } else {
            dirty.push_back(ei);
        }
    }

    if (dirty.empty()) return S4X_KV_TIER_OK;

    /* Ensure compute_stream (e.g. seal_page64) finished writing before copy_stream packs */
    if (compute_stream != copy_stream) {
        std::lock_guard<std::mutex> stream_lk(mgr->copy_stream_mu);
        if (hipEventRecord(mgr->evict_sync_event, compute_stream) != hipSuccess ||
            hipStreamWaitEvent(copy_stream, mgr->evict_sync_event, 0) != hipSuccess) {
            return S4X_KV_TIER_ERR_GPU;
        }
    }

    const size_t slot_bytes = static_cast<size_t>(mgr->disk_slot_bytes);
    const int32_t cap = mgr->evict_batch_cap;
    size_t offset = 0;

    while (offset < dirty.size()) {
        int32_t chunk = static_cast<int32_t>(
            std::min<size_t>(dirty.size() - offset, static_cast<size_t>(cap))
        );

        for (int32_t i = 0; i < chunk; ++i) {
            mgr->h_evict_src_pages[i] = mgr->entries[dirty[offset + static_cast<size_t>(i)]].l1_slot;
        }

        {
            std::lock_guard<std::mutex> stream_lk(mgr->copy_stream_mu);
            if (hipMemcpyAsync(mgr->d_evict_src_pages, mgr->h_evict_src_pages,
                               static_cast<size_t>(chunk) * sizeof(int32_t),
                               hipMemcpyHostToDevice, copy_stream) != hipSuccess ||
                launch_pack_batch(mgr, mgr->d_evict_src_pages, mgr->d_evict_blob,
                                  chunk, copy_stream) != hipSuccess ||
                hipMemcpyAsync(mgr->h_evict_blob, mgr->d_evict_blob,
                               static_cast<size_t>(chunk) * slot_bytes,
                               hipMemcpyDeviceToHost, copy_stream) != hipSuccess ||
                hipStreamSynchronize(copy_stream) != hipSuccess) {
                return S4X_KV_TIER_ERR_GPU;
            }
        }

        if (use_l2) {
            /* Count how many entries need a brand-new L2 slot */
            int32_t need_l2 = 0;
            for (int32_t i = 0; i < chunk; ++i) {
                if (mgr->entries[dirty[offset + static_cast<size_t>(i)]].l2_slot < 0) {
                    ++need_l2;
                }
            }
            if (need_l2 > 0) {
                s4x_kv_tier_status_t st = ensure_l2_free_slots(mgr, need_l2);
                if (st != S4X_KV_TIER_OK) return st;
            }
            for (int32_t i = 0; i < chunk; ++i) {
                int32_t ei = dirty[offset + static_cast<size_t>(i)];
                PageEntry &e = mgr->entries[ei];
                if (e.l2_slot < 0) {
                    e.l2_slot = mgr->l2_free_slots.back();
                    mgr->l2_free_slots.pop_back();
                    mgr->l2_resident_count += 1;
                    l2_lru_push_front(mgr, ei);
                } else {
                    l2_lru_touch(mgr, ei);
                }
                std::memcpy(mgr->h_l2_slab + static_cast<size_t>(e.l2_slot) * slot_bytes,
                            mgr->h_evict_blob + static_cast<size_t>(i) * slot_bytes,
                            slot_bytes);
                e.l2_dirty = 1;
            }
        } else {
            /* Direct L1 -> L3 O_DIRECT NVMe write (zero extra host memcpy) */
            for (int32_t i = 0; i < chunk; ++i) {
                int32_t ei = dirty[offset + static_cast<size_t>(i)];
                PageEntry &e = mgr->entries[ei];
                if (e.l3_slot < 0) {
                    int32_t s3 = alloc_l3_slot(mgr);
                    if (s3 < 0) return S4X_KV_TIER_ERR_CAPACITY;
                    e.l3_slot = s3;
                    mgr->l3_resident_count += 1;
                }
            }

            /* Coalesce contiguous L3 disk slot runs in h_evict_blob */
            std::vector<WriteSpan> spans;
            spans.reserve(static_cast<size_t>(chunk));
            int32_t i = 0;
            while (i < chunk) {
                int32_t l3_0 = mgr->entries[dirty[offset + static_cast<size_t>(i)]].l3_slot;
                int32_t cnt = 1;
                while (i + cnt < chunk &&
                       mgr->entries[dirty[offset + static_cast<size_t>(i + cnt)]].l3_slot == l3_0 + cnt) {
                    ++cnt;
                }
                spans.push_back({mgr->h_evict_blob + static_cast<size_t>(i) * slot_bytes, l3_0, cnt});
                i += cnt;
            }

            s4x_kv_tier_status_t st = write_l3_parallel(mgr, spans);
            if (st != S4X_KV_TIER_OK) return st;

            mgr->stats.l3_writes += static_cast<uint64_t>(chunk);
            mgr->stats.nvme_write_bytes += static_cast<uint64_t>(chunk) * slot_bytes;
            for (int32_t i = 0; i < chunk; ++i) {
                mgr->entries[dirty[offset + static_cast<size_t>(i)]].l2_dirty = 0;
            }
        }

        for (int32_t i = 0; i < chunk; ++i) {
            int32_t ei = dirty[offset + static_cast<size_t>(i)];
            PageEntry &e = mgr->entries[ei];
            l1_lru_remove(mgr, ei);
            mgr->l1_free_slots.push_back(e.l1_slot);
            e.l1_slot = -1;
            e.l1_dirty = 0;
            mgr->l1_resident_count -= 1;
            mgr->stats.l1_evictions += 1;
        }

        offset += static_cast<size_t>(chunk);
    }

    return S4X_KV_TIER_OK;
}

static s4x_kv_tier_status_t ensure_l1_free_slots(
    s4x_kv_tier_mgr_t *mgr,
    int32_t            needed,
    hipStream_t        compute_stream,
    hipStream_t        copy_stream
) {
    if (static_cast<int32_t>(mgr->l1_free_slots.size()) >= needed) {
        return S4X_KV_TIER_OK;
    }
    reclaim_all_released_pins(mgr, false);
    int32_t deficit = needed - static_cast<int32_t>(mgr->l1_free_slots.size());
    if (deficit <= 0) return S4X_KV_TIER_OK;

    /* Batch eviction slightly aggressively when L1 is full during streaming */
    int32_t target = std::min(std::max(deficit, mgr->evict_batch_cap), mgr->l1_resident_count);

    std::vector<int32_t> victims;
    victims.reserve(static_cast<size_t>(target));
    for (int32_t cur = mgr->l1_lru_tail;
         cur >= 0 && static_cast<int32_t>(victims.size()) < target;
         cur = mgr->entries[cur].l1_prev) {
        if (mgr->entries[cur].l1_pin == 0) {
            victims.push_back(cur);
        }
    }

    if (static_cast<int32_t>(victims.size()) < deficit) {
        reclaim_all_released_pins(mgr, true);
        victims.clear();
        for (int32_t cur = mgr->l1_lru_tail;
             cur >= 0 && static_cast<int32_t>(victims.size()) < target;
             cur = mgr->entries[cur].l1_prev) {
            if (mgr->entries[cur].l1_pin == 0) {
                victims.push_back(cur);
            }
        }
    }

    if (static_cast<int32_t>(victims.size()) < deficit) {
        return S4X_KV_TIER_ERR_PINNED_EXHAUSTED;
    }

    return evict_l1_victims(mgr, victims, false, compute_stream, copy_stream);
}

/* ============================================================================
 * Public C-ABI Implementation
 * ============================================================================ */

extern "C" s4x_kv_tier_status_t s4x_kv_tier_create(
    const s4x_kv_tier_config_t *cfg,
    s4x_kv_tier_mgr_t         **out_mgr
) {
    (void)S4X_KV_V1_LM4_CENTROIDS[0];
    (void)S4X_KV_V1_LM4_MIDPOINTS[0];

    if (cfg == nullptr || out_mgr == nullptr) return S4X_KV_TIER_ERR_INVALID_ARG;
    *out_mgr = nullptr;

    if (cfg->num_kv_heads <= 0) return S4X_KV_TIER_ERR_INVALID_ARG;
    if (cfg->head_dim != 64 && cfg->head_dim != 128 &&
        cfg->head_dim != 256 && cfg->head_dim != 512) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }
    if (cfg->l1_cache_pages <= 0 || cfg->l1_stage_pages_per_slot < 0) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }
    if (cfg->l2_max_pages < 0 || cfg->l3_max_pages < 0) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }
    if (cfg->l3_nvme_path != nullptr && cfg->l3_max_pages <= 0) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }

    s4x_kv_tier_mgr_t *mgr = new (std::nothrow) s4x_kv_tier_mgr_t();
    if (mgr == nullptr) return S4X_KV_TIER_ERR_OOM;

    mgr->cfg = *cfg;
    if (mgr->cfg.io_threads <= 0) mgr->cfg.io_threads = kDefaultIoThreads;
    mgr->l3_fd = -1;
    mgr->h_l2_slab = nullptr;
    mgr->h_evict_blob = nullptr;
    mgr->d_evict_blob = nullptr;
    mgr->h_evict_src_pages = nullptr;
    mgr->d_evict_src_pages = nullptr;
    mgr->h_seal_page_ids = nullptr;
    mgr->d_seal_page_ids = nullptr;
    mgr->evict_sync_event = nullptr;
    mgr->stop_workers = false;
    mgr->batch_seq = 1u;
    std::memset(&mgr->pool, 0, sizeof(mgr->pool));
    std::memset(&mgr->stats, 0, sizeof(mgr->stats));
    for (int32_t s = 0; s < kNumStageSlots; ++s) {
        StageSlotState &st = mgr->slots[s];
        st.h_stage_blob = nullptr;
        st.d_stage_blob = nullptr;
        st.h_stage_dst_pages = nullptr;
        st.d_stage_dst_pages = nullptr;
        st.h_out_page_ids = nullptr;
        st.d_out_page_ids = nullptr;
        st.h2d_done_event = nullptr;
        st.ready_event = nullptr;
        st.released_event = nullptr;
        st.has_h2d_event = false;
        st.has_release_event = false;
        st.active = false;
        st.released = false;
        st.needs_ready_event = false;
        st.num_keys = 0;
        st.num_misses = 0;
        st.copy_stream = nullptr;
        st.pending_io.store(0, std::memory_order_relaxed);
        st.dma_submitted = true;
        st.io_error = 0;
        st.hip_error = hipSuccess;
    }

    if (hipGetDevice(&mgr->hip_device) != hipSuccess) {
        delete mgr;
        return S4X_KV_TIER_ERR_GPU;
    }

    const int32_t H = cfg->num_kv_heads;
    const int32_t D = cfg->head_dim;
    const int32_t rot_v = s4x_kv_v1_rot_v_for_dim(D);

    const uint32_t k_q_bytes = static_cast<uint32_t>(32 * D * H);
    const uint32_t k_mu_bytes = static_cast<uint32_t>(2 * D * H);
    const uint32_t k_rms_bytes = static_cast<uint32_t>(2 * D * H);
    const uint32_t v_q_bytes = static_cast<uint32_t>(32 * D * H);
    const uint32_t v_rms_bytes = static_cast<uint32_t>(128 * (D / rot_v) * H);

    mgr->raw_page_bytes = k_q_bytes + k_mu_bytes + k_rms_bytes + v_q_bytes + v_rms_bytes;
    mgr->disk_slot_bytes = align_up_u32(mgr->raw_page_bytes, 4096u);
    mgr->u4_kq = k_q_bytes / 16u;
    mgr->u4_kmu = k_mu_bytes / 16u;
    mgr->u4_krms = k_rms_bytes / 16u;
    mgr->u4_vq = v_q_bytes / 16u;
    mgr->u4_vrms = v_rms_bytes / 16u;
    mgr->u4_slot_stride = mgr->disk_slot_bytes / 16u;

    mgr->total_l1_pool_pages = cfg->l1_cache_pages + kNumStageSlots * cfg->l1_stage_pages_per_slot;
    mgr->max_prefetch_keys = std::max(cfg->l1_cache_pages, cfg->l1_stage_pages_per_slot);
    if (mgr->max_prefetch_keys < 256) mgr->max_prefetch_keys = 256;
    mgr->evict_batch_cap = std::min(cfg->l1_cache_pages, 256);
    if (mgr->evict_batch_cap < 1) mgr->evict_batch_cap = 1;

    /* 1. Allocate unified L1 GPU VRAM SoA pool (256-byte aligned per tensor) */
    const size_t total_pages_sz = static_cast<size_t>(mgr->total_l1_pool_pages);
    const size_t sz_kq = total_pages_sz * static_cast<size_t>(k_q_bytes);
    const size_t sz_kmu = total_pages_sz * static_cast<size_t>(k_mu_bytes);
    const size_t sz_krms = total_pages_sz * static_cast<size_t>(k_rms_bytes);
    const size_t sz_vq = total_pages_sz * static_cast<size_t>(v_q_bytes);
    const size_t sz_vrms = total_pages_sz * static_cast<size_t>(v_rms_bytes);

    mgr->pool.num_pages = mgr->total_l1_pool_pages;
    mgr->pool.num_kv_heads = H;
    mgr->pool.head_dim = D;
    mgr->pool.rot_v = rot_v;

    if (hipMalloc(&mgr->pool.k_q, sz_kq) != hipSuccess ||
        hipMalloc(&mgr->pool.k_mu, sz_kmu) != hipSuccess ||
        hipMalloc(&mgr->pool.k_rms, sz_krms) != hipSuccess ||
        hipMalloc(&mgr->pool.v_q, sz_vq) != hipSuccess ||
        hipMalloc(&mgr->pool.v_rms, sz_vrms) != hipSuccess) {
        (void)s4x_kv_tier_destroy(mgr);
        return S4X_KV_TIER_ERR_GPU;
    }

    uint64_t l1_vram_bytes = sz_kq + sz_kmu + sz_krms + sz_vq + sz_vrms;

    /* 2. Allocate eviction & sealing staging buffers */
    const size_t evict_blob_bytes = static_cast<size_t>(mgr->evict_batch_cap) *
                                    static_cast<size_t>(mgr->disk_slot_bytes);
    void *evict_h_ptr = nullptr;
    if (alloc_pinned_4k(evict_blob_bytes, &evict_h_ptr) != S4X_KV_TIER_OK) {
        (void)s4x_kv_tier_destroy(mgr);
        return S4X_KV_TIER_ERR_OOM;
    }
    mgr->h_evict_blob = static_cast<uint8_t *>(evict_h_ptr);

    if (hipMalloc(&mgr->d_evict_blob, evict_blob_bytes) != hipSuccess ||
        hipMemset(mgr->d_evict_blob, 0, evict_blob_bytes) != hipSuccess ||
        hipHostMalloc(&mgr->h_evict_src_pages, static_cast<size_t>(mgr->evict_batch_cap) * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
        hipMalloc(&mgr->d_evict_src_pages, static_cast<size_t>(mgr->evict_batch_cap) * sizeof(int32_t)) != hipSuccess ||
        hipHostMalloc(&mgr->h_seal_page_ids, static_cast<size_t>(cfg->l1_cache_pages) * sizeof(int32_t), hipHostMallocDefault) != hipSuccess ||
        hipMalloc(&mgr->d_seal_page_ids, static_cast<size_t>(cfg->l1_cache_pages) * sizeof(int32_t)) != hipSuccess ||
        hipEventCreateWithFlags(&mgr->evict_sync_event, hipEventDisableTiming) != hipSuccess) {
        (void)s4x_kv_tier_destroy(mgr);
        return S4X_KV_TIER_ERR_GPU;
    }
    l1_vram_bytes += evict_blob_bytes +
                     static_cast<size_t>(mgr->evict_batch_cap) * sizeof(int32_t) +
                     static_cast<size_t>(cfg->l1_cache_pages) * sizeof(int32_t);

    /* 3. Allocate 2-slot ping-pong staging buffers and events */
    for (int32_t s = 0; s < kNumStageSlots; ++s) {
        StageSlotState &st = mgr->slots[s];
        if (cfg->l1_stage_pages_per_slot > 0) {
            size_t st_blob_bytes = static_cast<size_t>(cfg->l1_stage_pages_per_slot) *
                                   static_cast<size_t>(mgr->disk_slot_bytes);
            void *h_ptr = nullptr;
            if (alloc_pinned_4k(st_blob_bytes, &h_ptr) != S4X_KV_TIER_OK) {
                (void)s4x_kv_tier_destroy(mgr);
                return S4X_KV_TIER_ERR_OOM;
            }
            st.h_stage_blob = static_cast<uint8_t *>(h_ptr);
            if (hipMalloc(&st.d_stage_blob, st_blob_bytes) != hipSuccess ||
                hipHostMalloc(&st.h_stage_dst_pages,
                              static_cast<size_t>(cfg->l1_stage_pages_per_slot) * sizeof(int32_t),
                              hipHostMallocDefault) != hipSuccess ||
                hipMalloc(&st.d_stage_dst_pages,
                          static_cast<size_t>(cfg->l1_stage_pages_per_slot) * sizeof(int32_t)) != hipSuccess) {
                (void)s4x_kv_tier_destroy(mgr);
                return S4X_KV_TIER_ERR_GPU;
            }
            l1_vram_bytes += st_blob_bytes +
                             static_cast<size_t>(cfg->l1_stage_pages_per_slot) * sizeof(int32_t);
        }

        size_t out_ids_bytes = static_cast<size_t>(mgr->max_prefetch_keys) * sizeof(int32_t);
        if (hipHostMalloc(&st.h_out_page_ids, out_ids_bytes, hipHostMallocDefault) != hipSuccess ||
            hipMalloc(&st.d_out_page_ids, out_ids_bytes) != hipSuccess ||
            hipEventCreateWithFlags(&st.h2d_done_event, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&st.ready_event, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&st.released_event, hipEventDisableTiming) != hipSuccess) {
            (void)s4x_kv_tier_destroy(mgr);
            return S4X_KV_TIER_ERR_GPU;
        }
        l1_vram_bytes += out_ids_bytes;
        st.pinned_l1_entries.reserve(static_cast<size_t>(mgr->max_prefetch_keys));
        st.pinned_l2_entries.reserve(static_cast<size_t>(mgr->max_prefetch_keys));
    }

    /* 4. Allocate L2 4096-byte-aligned GPU-pinned Host RAM slab (strict 0 B when l2_max_pages == 0) */
    uint64_t l2_pinned_bytes = 0;
    if (cfg->l2_max_pages > 0) {
        size_t l2_bytes = static_cast<size_t>(cfg->l2_max_pages) *
                          static_cast<size_t>(mgr->disk_slot_bytes);
        void *l2_ptr = nullptr;
        s4x_kv_tier_status_t st = alloc_pinned_4k(l2_bytes, &l2_ptr);
        if (st != S4X_KV_TIER_OK) {
            (void)s4x_kv_tier_destroy(mgr);
            return st;
        }
        mgr->h_l2_slab = static_cast<uint8_t *>(l2_ptr);
        l2_pinned_bytes = l2_bytes;
    }

    /* 5. Open L3 NVMe backing file (O_DIRECT when requested) */
    if (cfg->l3_nvme_path != nullptr) {
        int flags = O_RDWR | O_CREAT | O_TRUNC;
#ifdef O_DIRECT
        if (cfg->use_o_direct) flags |= O_DIRECT;
#endif
        mgr->l3_fd = ::open(cfg->l3_nvme_path, flags, 0644);
        if (mgr->l3_fd < 0) {
            (void)s4x_kv_tier_destroy(mgr);
            return S4X_KV_TIER_ERR_IO;
        }
        const off_t total_disk = static_cast<off_t>(cfg->l3_max_pages) *
                                 static_cast<off_t>(mgr->disk_slot_bytes);
#ifdef __linux__
        if (::fallocate(mgr->l3_fd, 0, 0, total_disk) != 0) {
            if (::ftruncate(mgr->l3_fd, total_disk) != 0) {
                (void)s4x_kv_tier_destroy(mgr);
                return S4X_KV_TIER_ERR_IO;
            }
        }
#else
        if (::ftruncate(mgr->l3_fd, total_disk) != 0) {
            (void)s4x_kv_tier_destroy(mgr);
            return S4X_KV_TIER_ERR_IO;
        }
#endif
    }

    /* 6. Preallocate O(1) page metadata, hash buckets, and free slot stacks */
    int64_t sum_pages = static_cast<int64_t>(cfg->l1_cache_pages) +
                        static_cast<int64_t>(cfg->l2_max_pages) +
                        static_cast<int64_t>(cfg->l3_max_pages) + 64;
    mgr->max_entries = static_cast<int32_t>(sum_pages);
    uint32_t nbuckets = next_pow2_u32(static_cast<uint32_t>(mgr->max_entries) * 2u);
    mgr->bucket_mask = nbuckets - 1u;

    try {
        mgr->entries.resize(static_cast<size_t>(mgr->max_entries));
        mgr->buckets.assign(nbuckets, kEmptyBucket);
        mgr->free_entries.resize(static_cast<size_t>(mgr->max_entries));
        for (int32_t i = 0; i < mgr->max_entries; ++i) {
            mgr->free_entries[static_cast<size_t>(i)] = mgr->max_entries - 1 - i;
        }

        mgr->l1_free_slots.resize(static_cast<size_t>(cfg->l1_cache_pages));
        for (int32_t i = 0; i < cfg->l1_cache_pages; ++i) {
            mgr->l1_free_slots[static_cast<size_t>(i)] = cfg->l1_cache_pages - 1 - i;
        }
        mgr->l1_lru_head = -1;
        mgr->l1_lru_tail = -1;
        mgr->l1_resident_count = 0;

        mgr->l2_free_slots.resize(static_cast<size_t>(cfg->l2_max_pages));
        for (int32_t i = 0; i < cfg->l2_max_pages; ++i) {
            mgr->l2_free_slots[static_cast<size_t>(i)] = cfg->l2_max_pages - 1 - i;
        }
        mgr->l2_lru_head = -1;
        mgr->l2_lru_tail = -1;
        mgr->l2_resident_count = 0;

        mgr->l3_next_slot = 0;
        mgr->l3_resident_count = 0;

        /* 7. Spawn async I/O worker pool */
        mgr->workers.reserve(static_cast<size_t>(mgr->cfg.io_threads));
        for (int32_t t = 0; t < mgr->cfg.io_threads; ++t) {
            mgr->workers.emplace_back(worker_loop, mgr);
        }
    } catch (...) {
        (void)s4x_kv_tier_destroy(mgr);
        return S4X_KV_TIER_ERR_OOM;
    }

    mgr->stats.l1_vram_bytes = l1_vram_bytes;
    mgr->stats.l2_pinned_bytes = l2_pinned_bytes;
    mgr->stats.disk_slot_bytes = mgr->disk_slot_bytes;
    mgr->stats.raw_page_bytes = mgr->raw_page_bytes;

    *out_mgr = mgr;
    return S4X_KV_TIER_OK;
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_destroy(s4x_kv_tier_mgr_t *mgr) {
    if (mgr == nullptr) return S4X_KV_TIER_OK;

    /* Wait for any in-flight prefetch DMA submissions to finish before stopping workers */
    for (int32_t s = 0; s < kNumStageSlots; ++s) {
        StageSlotState &st = mgr->slots[s];
        std::unique_lock<std::mutex> lk(st.mu);
        st.done_cv.wait(lk, [&]() { return st.dma_submitted; });
    }

    if (!mgr->workers.empty()) {
        {
            std::lock_guard<std::mutex> lk(mgr->queue_mu);
            mgr->stop_workers = true;
        }
        mgr->queue_cv.notify_all();
        for (auto &th : mgr->workers) {
            if (th.joinable()) th.join();
        }
        mgr->workers.clear();
    }

    (void)hipDeviceSynchronize();

    for (int32_t s = 0; s < kNumStageSlots; ++s) {
        StageSlotState &st = mgr->slots[s];
        free_pinned_4k(st.h_stage_blob);
        if (st.d_stage_blob) (void)hipFree(st.d_stage_blob);
        if (st.h_stage_dst_pages) (void)hipHostFree(st.h_stage_dst_pages);
        if (st.d_stage_dst_pages) (void)hipFree(st.d_stage_dst_pages);
        if (st.h_out_page_ids) (void)hipHostFree(st.h_out_page_ids);
        if (st.d_out_page_ids) (void)hipFree(st.d_out_page_ids);
        if (st.h2d_done_event) (void)hipEventDestroy(st.h2d_done_event);
        if (st.ready_event) (void)hipEventDestroy(st.ready_event);
        if (st.released_event) (void)hipEventDestroy(st.released_event);
    }

    free_pinned_4k(mgr->h_l2_slab);
    free_pinned_4k(mgr->h_evict_blob);
    if (mgr->d_evict_blob) (void)hipFree(mgr->d_evict_blob);
    if (mgr->h_evict_src_pages) (void)hipHostFree(mgr->h_evict_src_pages);
    if (mgr->d_evict_src_pages) (void)hipFree(mgr->d_evict_src_pages);
    if (mgr->h_seal_page_ids) (void)hipHostFree(mgr->h_seal_page_ids);
    if (mgr->d_seal_page_ids) (void)hipFree(mgr->d_seal_page_ids);
    if (mgr->evict_sync_event) (void)hipEventDestroy(mgr->evict_sync_event);

    if (mgr->pool.k_q) (void)hipFree(mgr->pool.k_q);
    if (mgr->pool.k_mu) (void)hipFree(mgr->pool.k_mu);
    if (mgr->pool.k_rms) (void)hipFree(mgr->pool.k_rms);
    if (mgr->pool.v_q) (void)hipFree(mgr->pool.v_q);
    if (mgr->pool.v_rms) (void)hipFree(mgr->pool.v_rms);

    if (mgr->l3_fd >= 0) {
        ::close(mgr->l3_fd);
        mgr->l3_fd = -1;
    }

    delete mgr;
    return S4X_KV_TIER_OK;
}

extern "C" const s4x_kv_v1_pool_t *s4x_kv_tier_get_pool(const s4x_kv_tier_mgr_t *mgr) {
    if (mgr == nullptr) return nullptr;
    return &mgr->pool;
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_seal_batch(
    s4x_kv_tier_mgr_t       *mgr,
    const s4x_kv_tier_key_t *keys,
    const void              *d_k_in,
    const void              *d_v_in,
    int32_t                  num_pages,
    s4x_kv_v1_dtype_t        dtype,
    s4x_kv_tier_stream_t     compute_stream,
    s4x_kv_tier_stream_t     copy_stream
) {
    if (mgr == nullptr) return S4X_KV_TIER_ERR_INVALID_ARG;
    if (num_pages < 0) return S4X_KV_TIER_ERR_INVALID_ARG;
    if (num_pages == 0) return S4X_KV_TIER_OK;
    if (keys == nullptr || d_k_in == nullptr || d_v_in == nullptr) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }

    const size_t page_in_bytes = static_cast<size_t>(mgr->cfg.num_kv_heads) * 64ULL *
                                 static_cast<size_t>(mgr->cfg.head_dim) * 2ULL;
    const uint8_t *k_bytes = static_cast<const uint8_t *>(d_k_in);
    const uint8_t *v_bytes = static_cast<const uint8_t *>(d_v_in);

    int32_t done = 0;
    while (done < num_pages) {
        int32_t chunk = std::min(num_pages - done, mgr->cfg.l1_cache_pages);

        /* Count how many keys in this chunk need new L1 slots */
        int32_t need_slots = 0;
        for (int32_t i = 0; i < chunk; ++i) {
            int32_t ei = ht_find(mgr, keys[done + i]);
            if (ei < 0 || mgr->entries[ei].l1_slot < 0) {
                ++need_slots;
            }
        }

        if (need_slots > 0) {
            s4x_kv_tier_status_t st = ensure_l1_free_slots(mgr, need_slots, compute_stream, copy_stream);
            if (st != S4X_KV_TIER_OK) return st;
        }

        /* Ensure previous chunk's H2D copy of h_seal_page_ids completed before overwriting */
        if (done > 0) {
            if (hipStreamSynchronize(compute_stream) != hipSuccess) {
                return S4X_KV_TIER_ERR_GPU;
            }
        }

        for (int32_t i = 0; i < chunk; ++i) {
            const s4x_kv_tier_key_t &k = keys[done + i];
            int32_t ei = ht_find(mgr, k);
            if (ei < 0) {
                ei = ht_insert(mgr, k);
                if (ei < 0) return S4X_KV_TIER_ERR_CAPACITY;
            }
            PageEntry &e = mgr->entries[ei];
            if (e.l1_slot < 0) {
                e.l1_slot = mgr->l1_free_slots.back();
                mgr->l1_free_slots.pop_back();
                mgr->l1_resident_count += 1;
                l1_lru_push_front(mgr, ei);
            } else {
                l1_lru_touch(mgr, ei);
            }
            e.l1_dirty = 1;
            /* Invalidate stale L2 copy on overwrite (if unpinned) */
            if (e.l2_slot >= 0 && e.l2_pin == 0) {
                l2_lru_remove(mgr, ei);
                mgr->l2_free_slots.push_back(e.l2_slot);
                e.l2_slot = -1;
                e.l2_dirty = 0;
                mgr->l2_resident_count -= 1;
            }
            mgr->h_seal_page_ids[i] = e.l1_slot;
        }

        if (hipMemcpyAsync(mgr->d_seal_page_ids, mgr->h_seal_page_ids,
                           static_cast<size_t>(chunk) * sizeof(int32_t),
                           hipMemcpyHostToDevice, compute_stream) != hipSuccess) {
            return S4X_KV_TIER_ERR_GPU;
        }

        /* Note gfx1200 signature: (&mgr->pool, chunk) */
        hipError_t herr = s4x_kv_v1_gfx1200_seal_page64(
            k_bytes + static_cast<size_t>(done) * page_in_bytes,
            v_bytes + static_cast<size_t>(done) * page_in_bytes,
            mgr->d_seal_page_ids,
            &mgr->pool,
            chunk,
            dtype,
            compute_stream
        );
        if (herr != hipSuccess) return S4X_KV_TIER_ERR_GPU;

        done += chunk;
    }

    return S4X_KV_TIER_OK;
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_evict_l1_to_l2(
    s4x_kv_tier_mgr_t   *mgr,
    s4x_kv_tier_stream_t copy_stream
) {
    if (mgr == nullptr) return S4X_KV_TIER_ERR_INVALID_ARG;
    if (mgr->cfg.l2_max_pages <= 0) return S4X_KV_TIER_ERR_INVALID_ARG;

    reclaim_all_released_pins(mgr, true);

    std::vector<int32_t> victims;
    victims.reserve(static_cast<size_t>(mgr->l1_resident_count));
    for (int32_t cur = mgr->l1_lru_tail; cur >= 0; cur = mgr->entries[cur].l1_prev) {
        if (mgr->entries[cur].l1_pin == 0) {
            victims.push_back(cur);
        }
    }

    return evict_l1_victims(mgr, victims, false, copy_stream, copy_stream);
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_evict_all_to_l3(
    s4x_kv_tier_mgr_t   *mgr,
    s4x_kv_tier_stream_t copy_stream
) {
    if (mgr == nullptr) return S4X_KV_TIER_ERR_INVALID_ARG;
    if (mgr->l3_fd < 0) return S4X_KV_TIER_ERR_INVALID_ARG;

    /* Wait for any in-flight prefetch jobs and reclaim all released pins */
    for (int32_t s = 0; s < kNumStageSlots; ++s) {
        StageSlotState &st = mgr->slots[s];
        std::unique_lock<std::mutex> lk(st.mu);
        st.done_cv.wait(lk, [&]() { return st.dma_submitted; });
    }
    reclaim_all_released_pins(mgr, true);

    /* 1. Evict all unpinned L1 pages directly to L3 */
    std::vector<int32_t> l1_victims;
    l1_victims.reserve(static_cast<size_t>(mgr->l1_resident_count));
    for (int32_t cur = mgr->l1_lru_tail; cur >= 0; cur = mgr->entries[cur].l1_prev) {
        if (mgr->entries[cur].l1_pin == 0) {
            l1_victims.push_back(cur);
        }
    }
    s4x_kv_tier_status_t st = evict_l1_victims(mgr, l1_victims, true, copy_stream, copy_stream);
    if (st != S4X_KV_TIER_OK) return st;

    /* 2. Evict all unpinned L2 pages to L3 */
    std::vector<int32_t> l2_victims;
    l2_victims.reserve(static_cast<size_t>(mgr->l2_resident_count));
    for (int32_t cur = mgr->l2_lru_tail; cur >= 0; cur = mgr->entries[cur].l2_prev) {
        if (mgr->entries[cur].l2_pin == 0) {
            l2_victims.push_back(cur);
        }
    }
    return evict_l2_victims_to_l3(mgr, l2_victims);
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_prefetch_begin(
    s4x_kv_tier_mgr_t             *mgr,
    const s4x_kv_tier_key_t       *keys,
    int32_t                        n_keys,
    int32_t                        stage_slot,
    s4x_kv_tier_stream_t           copy_stream,
    s4x_kv_tier_prefetch_handle_t *out_handle
) {
    if (mgr == nullptr || out_handle == nullptr || n_keys < 0) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }
    if (stage_slot < 0 || stage_slot >= kNumStageSlots) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }
    if (n_keys > 0 && keys == nullptr) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }
    if (n_keys > mgr->max_prefetch_keys) {
        return S4X_KV_TIER_ERR_CAPACITY;
    }

    std::memset(out_handle, 0, sizeof(*out_handle));
    StageSlotState &st = mgr->slots[stage_slot];

    /* Wait for any previous async submission on this same slot */
    {
        std::unique_lock<std::mutex> lk(st.mu);
        st.done_cv.wait(lk, [&]() { return st.dma_submitted; });
    }

    /* Ensure host staging buffer from previous use of this slot is free before overwriting */
    if (st.has_h2d_event) {
        if (hipEventSynchronize(st.h2d_done_event) != hipSuccess) {
            return S4X_KV_TIER_ERR_GPU;
        }
        st.has_h2d_event = false;
    }

    /* Reclaim pins from previous released use of this slot */
    reclaim_slot_pins(mgr, stage_slot, true);
    if (st.active) {
        /* Slot was not released by caller before reuse */
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }

    const int32_t stage_base = mgr->cfg.l1_cache_pages +
                               stage_slot * mgr->cfg.l1_stage_pages_per_slot;
    uint32_t cur_batch = ++mgr->batch_seq;
    if (cur_batch == 0u) {
        for (auto &e : mgr->entries) e.inflight_batch_id = 0u;
        cur_batch = ++mgr->batch_seq;
    }

    struct L2Task {
        int32_t l2_slot;
        int32_t miss_idx;
    };
    struct L3Task {
        int32_t l3_slot;
        int32_t miss_idx;
    };

    std::vector<L2Task> l2_tasks;
    std::vector<L3Task> l3_tasks;
    l2_tasks.reserve(static_cast<size_t>(n_keys));
    l3_tasks.reserve(static_cast<size_t>(n_keys));

    st.pinned_l1_entries.clear();
    st.pinned_l2_entries.clear();

    int32_t n_l1 = 0;
    int32_t n_l2 = 0;
    int32_t n_l3 = 0;
    int32_t n_miss = 0;

    auto rollback_pins = [&]() {
        for (int32_t ei : st.pinned_l1_entries) mgr->entries[ei].l1_pin -= 1;
        for (int32_t ei : st.pinned_l2_entries) mgr->entries[ei].l2_pin -= 1;
        st.pinned_l1_entries.clear();
        st.pinned_l2_entries.clear();
    };

    for (int32_t i = 0; i < n_keys; ++i) {
        int32_t ei = ht_find(mgr, keys[i]);
        if (ei < 0) {
            rollback_pins();
            return S4X_KV_TIER_ERR_NOT_FOUND;
        }
        PageEntry &e = mgr->entries[ei];
        if (e.l1_slot >= 0) {
            e.l1_pin += 1;
            l1_lru_touch(mgr, ei);
            st.pinned_l1_entries.push_back(ei);
            st.h_out_page_ids[i] = e.l1_slot;
            ++n_l1;
        } else if (e.inflight_batch_id == cur_batch) {
            /* Duplicate miss key inside the same prefetch batch: reuse staging page */
            st.h_out_page_ids[i] = e.inflight_phys_page;
            if (e.l2_slot >= 0) ++n_l2;
            else ++n_l3;
        } else if (e.l2_slot >= 0) {
            if (n_miss >= mgr->cfg.l1_stage_pages_per_slot) {
                rollback_pins();
                return S4X_KV_TIER_ERR_CAPACITY;
            }
            int32_t phys = stage_base + n_miss;
            e.l2_pin += 1;
            l2_lru_touch(mgr, ei);
            st.pinned_l2_entries.push_back(ei);
            e.inflight_batch_id = cur_batch;
            e.inflight_phys_page = phys;
            st.h_stage_dst_pages[n_miss] = phys;
            st.h_out_page_ids[i] = phys;
            l2_tasks.push_back({e.l2_slot, n_miss});
            ++n_miss;
            ++n_l2;
        } else if (e.l3_slot >= 0) {
            if (n_miss >= mgr->cfg.l1_stage_pages_per_slot) {
                rollback_pins();
                return S4X_KV_TIER_ERR_CAPACITY;
            }
            int32_t phys = stage_base + n_miss;
            e.inflight_batch_id = cur_batch;
            e.inflight_phys_page = phys;
            st.h_stage_dst_pages[n_miss] = phys;
            st.h_out_page_ids[i] = phys;
            l3_tasks.push_back({e.l3_slot, n_miss});
            ++n_miss;
            ++n_l3;
        } else {
            rollback_pins();
            return S4X_KV_TIER_ERR_NOT_FOUND;
        }
    }

    mgr->stats.l1_hits += static_cast<uint64_t>(n_l1);
    mgr->stats.l2_hits += static_cast<uint64_t>(n_l2);
    mgr->stats.l3_hits += static_cast<uint64_t>(n_l3);

    st.active = true;
    st.released = false;
    st.num_keys = n_keys;
    st.num_misses = n_miss;
    st.copy_stream = copy_stream;
    st.io_error = 0;
    st.hip_error = hipSuccess;

    out_handle->stage_slot = stage_slot;
    out_handle->num_keys = n_keys;
    out_handle->num_l1_hits = n_l1;
    out_handle->num_l2_hits = n_l2;
    out_handle->num_l3_hits = n_l3;
    out_handle->host_page_ids = st.h_out_page_ids;
    out_handle->device_page_ids = st.d_out_page_ids;
    out_handle->internal = &st;

    const size_t slot_bytes = static_cast<size_t>(mgr->disk_slot_bytes);

    /* Case A: 100% L1 VRAM hit (zero copy_stream DMA, zero NVMe) */
    if (n_miss == 0) {
        st.needs_ready_event = false;
        st.dma_submitted = true;
        return S4X_KV_TIER_OK;
    }

    st.needs_ready_event = true;

    /* Case B: 100% L2 Pinned RAM hit -> try zero-memcpy direct H2D runs */
    if (l3_tasks.empty() && !l2_tasks.empty()) {
        struct L2Run {
            int32_t l2_start;
            int32_t miss_start;
            int32_t count;
        };
        std::vector<L2Run> runs;
        runs.reserve(l2_tasks.size());
        size_t i = 0;
        while (i < l2_tasks.size()) {
            int32_t l2_0 = l2_tasks[i].l2_slot;
            int32_t m_0 = l2_tasks[i].miss_idx;
            int32_t cnt = 1;
            while (i + static_cast<size_t>(cnt) < l2_tasks.size() &&
                   l2_tasks[i + static_cast<size_t>(cnt)].l2_slot == l2_0 + cnt &&
                   l2_tasks[i + static_cast<size_t>(cnt)].miss_idx == m_0 + cnt) {
                ++cnt;
            }
            runs.push_back({l2_0, m_0, cnt});
            i += static_cast<size_t>(cnt);
        }

        if (runs.size() <= 16u) {
            std::lock_guard<std::mutex> stream_lk(mgr->copy_stream_mu);
            hipError_t herr = hipSuccess;
            if (st.has_release_event) {
                herr = hipStreamWaitEvent(copy_stream, st.released_event, 0);
            }
            for (const auto &r : runs) {
                if (herr != hipSuccess) break;
                herr = hipMemcpyAsync(
                    st.d_stage_blob + static_cast<size_t>(r.miss_start) * slot_bytes,
                    mgr->h_l2_slab + static_cast<size_t>(r.l2_start) * slot_bytes,
                    static_cast<size_t>(r.count) * slot_bytes,
                    hipMemcpyHostToDevice,
                    copy_stream
                );
            }
            if (herr == hipSuccess) {
                herr = hipMemcpyAsync(st.d_stage_dst_pages, st.h_stage_dst_pages,
                                      static_cast<size_t>(n_miss) * sizeof(int32_t),
                                      hipMemcpyHostToDevice, copy_stream);
            }
            if (herr == hipSuccess) {
                herr = hipMemcpyAsync(st.d_out_page_ids, st.h_out_page_ids,
                                      static_cast<size_t>(n_keys) * sizeof(int32_t),
                                      hipMemcpyHostToDevice, copy_stream);
            }
            if (herr == hipSuccess) {
                herr = hipEventRecord(st.h2d_done_event, copy_stream);
                if (herr == hipSuccess) st.has_h2d_event = true;
            }
            if (herr == hipSuccess) {
                herr = launch_unpack_batch(mgr, st.d_stage_blob, st.d_stage_dst_pages,
                                           n_miss, copy_stream);
            }
            if (herr == hipSuccess) {
                herr = hipEventRecord(st.ready_event, copy_stream);
            }
            st.hip_error = herr;
            st.dma_submitted = true;
            return (herr == hipSuccess) ? S4X_KV_TIER_OK : S4X_KV_TIER_ERR_GPU;
        }
    }

    /* Case C: Async QD=io_threads L3 O_DIRECT pread (+ parallel L2 gather if any) */
    std::vector<IoWorkItem> items;
    items.reserve(l3_tasks.size() + l2_tasks.size());

    /* Coalesce adjacent L3 reads while keeping parallelism across all io_threads */
    if (!l3_tasks.empty()) {
        struct L3Run {
            int32_t l3_start;
            int32_t miss_start;
            int32_t count;
        };
        std::vector<L3Run> runs;
        runs.reserve(l3_tasks.size());
        size_t i = 0;
        while (i < l3_tasks.size()) {
            int32_t l3_0 = l3_tasks[i].l3_slot;
            int32_t m_0 = l3_tasks[i].miss_idx;
            int32_t cnt = 1;
            while (i + static_cast<size_t>(cnt) < l3_tasks.size() &&
                   l3_tasks[i + static_cast<size_t>(cnt)].l3_slot == l3_0 + cnt &&
                   l3_tasks[i + static_cast<size_t>(cnt)].miss_idx == m_0 + cnt) {
                ++cnt;
            }
            runs.push_back({l3_0, m_0, cnt});
            i += static_cast<size_t>(cnt);
        }

        const int32_t nthreads = static_cast<int32_t>(mgr->workers.size());
        const int32_t min_pages_per_chunk = std::max<int32_t>(
            1, static_cast<int32_t>((131072u + mgr->disk_slot_bytes - 1u) / mgr->disk_slot_bytes));
        for (const auto &r : runs) {
            if (runs.size() < static_cast<size_t>(nthreads) && r.count > min_pages_per_chunk) {
                int32_t chunks = std::min(nthreads, std::max<int32_t>(1, r.count / min_pages_per_chunk));
                int32_t base = r.count / chunks;
                int32_t rem = r.count % chunks;
                int32_t off = 0;
                for (int32_t c = 0; c < chunks; ++c) {
                    int32_t len = base + (c < rem ? 1 : 0);
                    IoWorkItem it;
                    it.kind = IoOpKind::L3_PREAD_TO_STAGE;
                    it.slot_idx = stage_slot;
                    it.host_buf = st.h_stage_blob + static_cast<size_t>(r.miss_start + off) * slot_bytes;
                    it.src_buf = nullptr;
                    it.nbytes = static_cast<size_t>(len) * slot_bytes;
                    it.file_offset = static_cast<off_t>(r.l3_start + off) * static_cast<off_t>(slot_bytes);
                    it.sync_batch = nullptr;
                    items.push_back(it);
                    off += len;
                }
            } else {
                IoWorkItem it;
                it.kind = IoOpKind::L3_PREAD_TO_STAGE;
                it.slot_idx = stage_slot;
                it.host_buf = st.h_stage_blob + static_cast<size_t>(r.miss_start) * slot_bytes;
                it.src_buf = nullptr;
                it.nbytes = static_cast<size_t>(r.count) * slot_bytes;
                it.file_offset = static_cast<off_t>(r.l3_start) * static_cast<off_t>(slot_bytes);
                it.sync_batch = nullptr;
                items.push_back(it);
            }
        }

        mgr->stats.l3_reads += l3_tasks.size();
        mgr->stats.nvme_read_bytes += l3_tasks.size() * slot_bytes;
    }

    for (const auto &t : l2_tasks) {
        IoWorkItem it;
        it.kind = IoOpKind::L2_COPY_TO_STAGE;
        it.slot_idx = stage_slot;
        it.host_buf = st.h_stage_blob + static_cast<size_t>(t.miss_idx) * slot_bytes;
        it.src_buf = mgr->h_l2_slab + static_cast<size_t>(t.l2_slot) * slot_bytes;
        it.nbytes = slot_bytes;
        it.file_offset = 0;
        it.sync_batch = nullptr;
        items.push_back(it);
    }

    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.dma_submitted = false;
        st.pending_io.store(static_cast<int32_t>(items.size()), std::memory_order_release);
    }

    {
        std::lock_guard<std::mutex> lk(mgr->queue_mu);
        for (const auto &it : items) {
            mgr->work_queue.push_back(it);
        }
    }
    mgr->queue_cv.notify_all();

    return S4X_KV_TIER_OK;
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_prefetch_sync_to_stream(
    s4x_kv_tier_mgr_t             *mgr,
    s4x_kv_tier_prefetch_handle_t *handle,
    s4x_kv_tier_stream_t           compute_stream
) {
    if (mgr == nullptr || handle == nullptr || handle->internal == nullptr) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }
    StageSlotState &st = *static_cast<StageSlotState *>(handle->internal);

    {
        std::unique_lock<std::mutex> lk(st.mu);
        st.done_cv.wait(lk, [&]() { return st.dma_submitted; });
    }

    if (st.io_error != 0) return S4X_KV_TIER_ERR_IO;
    if (st.hip_error != hipSuccess) return S4X_KV_TIER_ERR_GPU;

    if (st.needs_ready_event) {
        if (hipStreamWaitEvent(compute_stream, st.ready_event, 0) != hipSuccess) {
            return S4X_KV_TIER_ERR_GPU;
        }
    } else if (st.num_keys > 0) {
        /* 100% L1 hit: upload page IDs directly on compute_stream (zero cross-stream sync) */
        if (hipMemcpyAsync(st.d_out_page_ids, st.h_out_page_ids,
                           static_cast<size_t>(st.num_keys) * sizeof(int32_t),
                           hipMemcpyHostToDevice, compute_stream) != hipSuccess) {
            return S4X_KV_TIER_ERR_GPU;
        }
    }

    return S4X_KV_TIER_OK;
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_release(
    s4x_kv_tier_mgr_t             *mgr,
    s4x_kv_tier_prefetch_handle_t *handle,
    s4x_kv_tier_stream_t           compute_stream
) {
    if (mgr == nullptr || handle == nullptr || handle->internal == nullptr) {
        return S4X_KV_TIER_ERR_INVALID_ARG;
    }
    StageSlotState &st = *static_cast<StageSlotState *>(handle->internal);

    if (hipEventRecord(st.released_event, compute_stream) != hipSuccess) {
        return S4X_KV_TIER_ERR_GPU;
    }
    st.has_release_event = true;
    st.released = true;

    /* Opportunistic non-blocking pin reclaim if stream already completed */
    reclaim_slot_pins(mgr, handle->stage_slot, false);
    handle->internal = nullptr;
    return S4X_KV_TIER_OK;
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_get_stats(
    const s4x_kv_tier_mgr_t *mgr,
    s4x_kv_tier_stats_t     *out_stats
) {
    if (mgr == nullptr || out_stats == nullptr) return S4X_KV_TIER_ERR_INVALID_ARG;
    *out_stats = mgr->stats;
    out_stats->l1_resident_pages = mgr->l1_resident_count;
    out_stats->l2_resident_pages = mgr->l2_resident_count;
    out_stats->l3_resident_pages = mgr->l3_resident_count;
    out_stats->l3_disk_bytes = static_cast<uint64_t>(mgr->l3_resident_count) *
                               static_cast<uint64_t>(mgr->disk_slot_bytes);
    return S4X_KV_TIER_OK;
}

extern "C" s4x_kv_tier_status_t s4x_kv_tier_reset_stats(s4x_kv_tier_mgr_t *mgr) {
    if (mgr == nullptr) return S4X_KV_TIER_ERR_INVALID_ARG;
    mgr->stats.l1_hits = 0;
    mgr->stats.l2_hits = 0;
    mgr->stats.l3_hits = 0;
    mgr->stats.l1_evictions = 0;
    mgr->stats.l2_evictions = 0;
    mgr->stats.l3_writes = 0;
    mgr->stats.l3_reads = 0;
    mgr->stats.nvme_read_bytes = 0;
    mgr->stats.nvme_write_bytes = 0;
    return S4X_KV_TIER_OK;
}
