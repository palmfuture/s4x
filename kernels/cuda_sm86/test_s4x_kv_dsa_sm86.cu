/*
 * S4X-KV v1 Dynamic Sparse Attention (DSA) Unit Test & Optional Benchmark Suite (sm_86)
 * License: Apache-2.0
 *
 * Verifies:
 *   1. Bit-exact GPU mask builder (s4x_kv_v1_sm86_dsa_build_masks) across 32K & 256K
 *      logical contexts with duplicates, -1 padding, sink tokens, and recent window tail.
 *   2. Exact numerical parity vs CPU FP64 oracle (s4x_kv_v1_ref_unseal_page64 + exact
 *      masked attention) across D in {64, 128, 256}, H_kv=1..2, H_q=4..16, B in {1, 2, 4},
 *      FP16 & BF16, Mode A (scattered token-sparse topk=2048 over 32K & 128K) & Mode B
 *      (page-sparse mask=~0ULL), with/without sink+window tail, and v_skip_unrot in {0, 1}.
 *   3. Split-KV (workspace != NULL) vs single-pass (workspace == NULL / force_num_splits=1).
 *   4. CUDA Graph capture + replay bit-exact parity (diff == 0.0 vs eager) on B=1 & B=4.
 *   5. Optional --bench mode comparing S4X-KV DSA vs BF16 and INT8 sparse decode baselines.
 */

#include "s4x_kv_v1_dsa_sm86.h"
#include "s4x_kv_ref_v1.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                         \
    do {                                                                         \
        cudaError_t _e = (call);                                                 \
        if (_e != cudaSuccess) {                                                 \
            fprintf(stderr, "CUDA error %s:%d: %s (%d)\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(_e), (int)_e);                            \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

/* ---------- Deterministic PRNG & Host Conversions ---------- */

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float next_normal() {
        double u1 = ((double)(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
    }
    int32_t next_int(int32_t hi) {
        return (int32_t)(next_u64() % (uint64_t)hi);
    }
};

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

static inline uint16_t host_f32_to_dtype(float x, s4x_kv_v1_dtype_t dtype) {
    return (dtype == S4X_KV_DTYPE_F16) ? s4x_kv_f32_to_f16(x) : host_f32_to_bf16(x);
}

static inline float host_dtype_to_f32(uint16_t v, s4x_kv_v1_dtype_t dtype) {
    return (dtype == S4X_KV_DTYPE_F16) ? s4x_kv_f16_to_f32(v) : host_bf16_to_f32(v);
}

struct ErrorStats {
    double max_abs;
    double max_rel;
    double cosine;
};

static ErrorStats compute_error_stats(const float* ref, const float* got, size_t n) {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i];
        double g = (double)got[i];
        double d = std::fabs(r - g);
        if (d > max_abs) max_abs = d;
        if (std::fabs(r) > max_ref) max_ref = std::fabs(r);
        dot += r * g;
        nr  += r * r;
        ng  += g * g;
    }
    double max_rel = (max_ref > 1e-12) ? (max_abs / max_ref) : max_abs;
    double denom   = std::sqrt(nr * ng);
    double cos_sim = (denom > 1e-20) ? (dot / denom) : 1.0;
    return {max_abs, max_rel, cos_sim};
}

/* ---------- CPU Reference Mask Builder ---------- */

struct CpuMasks {
    std::vector<int32_t>  page_ids;
    std::vector<uint64_t> slot_masks;
    std::vector<int32_t>  tail_slots;
};

static CpuMasks cpu_ref_build_masks_one(
    const int32_t* topk_seq,
    int32_t        k_len,
    const int32_t* bt_seq,
    int32_t        n_sealed,
    int32_t        num_sink_tokens,
    int32_t        max_touched_pages
) {
    CpuMasks res;
    std::map<int32_t, uint64_t> page_map; /* sorted by ascending logical page */
    std::set<int32_t> tail_set;           /* sorted by ascending tail slot */
    const int64_t sink_i64   = (int64_t)num_sink_tokens;
    const int64_t sealed_end = sink_i64 + (int64_t)n_sealed * 64LL;

    for (int32_t i = 0; i < k_len; ++i) {
        int32_t p = topk_seq[i];
        if (p < 0) continue;
        int64_t p64 = (int64_t)p;
        if (p64 >= sink_i64 && p64 < sealed_end) {
            int32_t lp  = (int32_t)((p64 - sink_i64) >> 6);
            int32_t bit = (int32_t)((p64 - sink_i64) & 63LL);
            int32_t pid = bt_seq[lp];
            if (pid < 0) continue;
            page_map[lp] |= (1ULL << bit);
        } else {
            int32_t tslot = (p64 < sink_i64) ? p : (int32_t)(p64 - (int64_t)n_sealed * 64LL);
            tail_set.insert(tslot);
        }
    }

    for (const auto& kv : page_map) {
        if ((int32_t)res.page_ids.size() >= max_touched_pages) break;
        res.page_ids.push_back(bt_seq[kv.first]);
        res.slot_masks.push_back(kv.second);
    }
    for (int32_t ts : tail_set) {
        res.tail_slots.push_back(ts);
    }
    return res;
}

/* ---------- CPU FP64 Exact Reference Sparse Attention (via s4x_kv_v1_ref_unseal_page64) ---------- */

static void cpu_ref_sparse_decode_head(
    const float*            q,
    const s4x_kv_v1_pool_t* host_pool,
    int32_t                 kv_h,
    const int32_t*          page_ids,
    const uint64_t*         slot_masks,
    int32_t                 n_pages,
    const float*            k_tail_head, /* [n_tail, D] or NULL */
    const float*            v_tail_head, /* [n_tail, D] or NULL */
    int32_t                 n_tail,
    const int32_t*          tail_slots,  /* NULL => attend all n_tail */
    int32_t                 n_tail_sel,
    float                   sm_scale,
    int32_t                 v_skip_unrot,
    float*                  out
) {
    const int32_t D = host_pool->head_dim;
    const int32_t H = host_pool->num_kv_heads;
    const int32_t rot_v = host_pool->rot_v;
    const int32_t n_groups = D / rot_v;

    std::vector<double> scores;
    std::vector<float>  vals; /* packed [N_active, D] */

    std::vector<float> k_page(64 * D);
    std::vector<float> v_page(64 * D);

    for (int32_t pi = 0; pi < n_pages; ++pi) {
        int32_t pid = page_ids[pi];
        if (pid < 0 || pid >= host_pool->num_pages) continue;
        uint64_t mask = (slot_masks != nullptr) ? slot_masks[pi] : ~0ULL;
        if (mask == 0ULL) continue;

        size_t head_base = (size_t)pid * (size_t)H + (size_t)kv_h;
        const uint8_t*  kq   = host_pool->k_q   + head_base * (size_t)D * 32u;
        const uint16_t* kmu  = host_pool->k_mu  + head_base * (size_t)D;
        const uint16_t* krms = host_pool->k_rms + head_base * (size_t)D;
        const uint8_t*  vq   = host_pool->v_q   + head_base * 64u * (size_t)(D / 2);
        const uint16_t* vrms = host_pool->v_rms + head_base * 64u * (size_t)n_groups;

        int rc = s4x_kv_v1_ref_unseal_page64(kq, kmu, krms, vq, vrms, D, k_page.data(), v_page.data());
        if (rc != S4X_KV_OK) {
            fprintf(stderr, "s4x_kv_v1_ref_unseal_page64 failed: %d\n", rc);
            exit(1);
        }

        for (int t = 0; t < 64; ++t) {
            if (!((mask >> t) & 1ULL)) continue;
            double dot = 0.0;
            const float* kr = k_page.data() + (size_t)t * (size_t)D;
            const float* vr = v_page.data() + (size_t)t * (size_t)D;
            for (int d = 0; d < D; ++d) dot += (double)q[d] * (double)kr[d];
            scores.push_back(dot * (double)sm_scale);
            vals.insert(vals.end(), vr, vr + D);
        }
    }

    if (k_tail_head != nullptr && v_tail_head != nullptr && n_tail > 0) {
        int32_t cnt = (tail_slots != nullptr) ? n_tail_sel : n_tail;
        for (int32_t i = 0; i < cnt; ++i) {
            int32_t slot = (tail_slots != nullptr) ? tail_slots[i] : i;
            if (slot < 0 || slot >= n_tail) continue;
            const float* kr = k_tail_head + (size_t)slot * (size_t)D;
            const float* vr = v_tail_head + (size_t)slot * (size_t)D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += (double)q[d] * (double)kr[d];
            scores.push_back(dot * (double)sm_scale);
            vals.insert(vals.end(), vr, vr + D);
        }
    }

    const size_t n_act = scores.size();
    if (n_act == 0) {
        std::memset(out, 0, (size_t)D * sizeof(float));
        return;
    }

    double m = -1e300;
    for (double s : scores) if (s > m) m = s;
    double l = 0.0;
    for (double& s : scores) {
        s = std::exp(s - m);
        l += s;
    }
    double inv_l = 1.0 / l;
    std::vector<double> acc(D, 0.0);
    for (size_t i = 0; i < n_act; ++i) {
        double w = scores[i] * inv_l;
        const float* vr = vals.data() + i * (size_t)D;
        for (int d = 0; d < D; ++d) acc[d] += w * (double)vr[d];
    }

    std::vector<float> std_out(D);
    for (int d = 0; d < D; ++d) std_out[d] = (float)acc[d];

    if (v_skip_unrot) {
        for (int g = 0; g < n_groups; ++g) {
            if (rot_v == 128) {
                s4x_kv_rht128_fwd(std_out.data() + g * 128, out + g * 128,
                                  S4X_KV_V1_SIGN_V128_LO, S4X_KV_V1_SIGN_V128_HI);
            } else {
                s4x_kv_rht64_fwd(std_out.data() + g * 64, out + g * 64, S4X_KV_V1_SIGN_V64);
            }
        }
    } else {
        std::memcpy(out, std_out.data(), (size_t)D * sizeof(float));
    }
}

/* ---------- Managed Device + Host S4X-KV Pool Helper ---------- */

struct DualPool {
    s4x_kv_v1_pool_t dev{};
    s4x_kv_v1_pool_t host{};
    std::vector<uint8_t>  h_kq, h_vq;
    std::vector<uint16_t> h_kmu, h_krms, h_vrms;

    void init_and_seal(int32_t num_pages, int32_t num_kv_heads, int32_t head_dim,
                       s4x_kv_v1_dtype_t dtype, uint64_t seed) {
        const int32_t rot_v    = s4x_kv_v1_rot_v_for_dim(head_dim);
        const int32_t n_groups = head_dim / rot_v;
        const size_t  ph       = (size_t)num_pages * (size_t)num_kv_heads;

        const size_t sz_kq   = ph * (size_t)head_dim * 32u;
        const size_t sz_kmu  = ph * (size_t)head_dim;
        const size_t sz_krms = ph * (size_t)head_dim;
        const size_t sz_vq   = ph * 64u * (size_t)(head_dim / 2);
        const size_t sz_vrms = ph * 64u * (size_t)n_groups;

        dev.num_pages = host.num_pages = num_pages;
        dev.num_kv_heads = host.num_kv_heads = num_kv_heads;
        dev.head_dim = host.head_dim = head_dim;
        dev.rot_v = host.rot_v = rot_v;

        CUDA_CHECK(cudaMalloc(&dev.k_q,   sz_kq * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&dev.k_mu,  sz_kmu * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dev.k_rms, sz_krms * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&dev.v_q,   sz_vq * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&dev.v_rms, sz_vrms * sizeof(uint16_t)));

        /* Seal pages in chunks of up to 256 pages to keep host/device temp RAM lean */
        SplitMix64 rng(seed);
        const int32_t chunk_pages = 256;
        std::vector<uint16_t> h_k((size_t)chunk_pages * num_kv_heads * 64u * head_dim);
        std::vector<uint16_t> h_v((size_t)chunk_pages * num_kv_heads * 64u * head_dim);
        std::vector<int32_t>  h_pids(chunk_pages);

        uint16_t* d_k = nullptr;
        uint16_t* d_v = nullptr;
        int32_t*  d_pids = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k,    h_k.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_v,    h_v.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_pids, (size_t)chunk_pages * sizeof(int32_t)));

        for (int32_t p0 = 0; p0 < num_pages; p0 += chunk_pages) {
            int32_t cnt = std::min(chunk_pages, num_pages - p0);
            size_t elems = (size_t)cnt * num_kv_heads * 64u * head_dim;
            for (size_t i = 0; i < elems; ++i) {
                /* Mix realistic channel mean + Gaussian variation */
                float dc = (float)((i % (size_t)head_dim) % 7) * 0.15f - 0.45f;
                h_k[i] = host_f32_to_dtype(dc + rng.next_normal() * 0.7f, dtype);
                h_v[i] = host_f32_to_dtype(rng.next_normal() * 0.6f, dtype);
            }
            for (int32_t i = 0; i < cnt; ++i) h_pids[i] = p0 + i;

            CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pids, h_pids.data(), (size_t)cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(s4x_kv_v1_sm86_seal_page64(d_k, d_v, d_pids, cnt, &dev, dtype, 0));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_pids));

        /* Mirror sealed pool to host for CPU FP64 oracle */
        h_kq.resize(sz_kq);
        h_kmu.resize(sz_kmu);
        h_krms.resize(sz_krms);
        h_vq.resize(sz_vq);
        h_vrms.resize(sz_vrms);

        CUDA_CHECK(cudaMemcpy(h_kq.data(),   dev.k_q,   sz_kq * sizeof(uint8_t),   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_kmu.data(),  dev.k_mu,  sz_kmu * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_krms.data(), dev.k_rms, sz_krms * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vq.data(),   dev.v_q,   sz_vq * sizeof(uint8_t),   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_vrms.data(), dev.v_rms, sz_vrms * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        host.k_q   = h_kq.data();
        host.k_mu  = h_kmu.data();
        host.k_rms = h_krms.data();
        host.v_q   = h_vq.data();
        host.v_rms = h_vrms.data();
    }

    void destroy() {
        if (dev.k_q)   cudaFree(dev.k_q);
        if (dev.k_mu)  cudaFree(dev.k_mu);
        if (dev.k_rms) cudaFree(dev.k_rms);
        if (dev.v_q)   cudaFree(dev.v_q);
        if (dev.v_rms) cudaFree(dev.v_rms);
        dev = {};
    }
};

/* ============================================================================
 * Test 1: Bit-Exact Mask Builder Verification
 * ============================================================================ */

static bool run_mask_builder_test(const char* name, int32_t B, int32_t max_pages,
                                  int32_t num_sink, int32_t recent_win, int32_t max_topk,
                                  bool edge_case_mode, uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<int32_t> h_bt((size_t)B * max_pages);
    std::vector<int32_t> h_nsealed(B);
    std::vector<int32_t> h_topk((size_t)B * max_topk, -1);
    std::vector<int32_t> h_ntopk(B);

    for (int32_t b = 0; b < B; ++b) {
        h_nsealed[b] = edge_case_mode && (b == 0) ? 0 : max_pages;
        /* Randomized non-trivial logical -> physical permutation */
        for (int32_t p = 0; p < max_pages; ++p) h_bt[(size_t)b * max_pages + p] = p;
        for (int32_t p = max_pages - 1; p > 0; --p) {
            int32_t j = rng.next_int(p + 1);
            std::swap(h_bt[(size_t)b * max_pages + p], h_bt[(size_t)b * max_pages + j]);
        }

        int32_t sealed_toks = h_nsealed[b] * 64;
        int32_t total_ctx   = num_sink + sealed_toks + recent_win;

        if (edge_case_mode) {
            if (b == 0) {
                /* All -1 padding */
                h_ntopk[b] = max_topk;
                std::fill(h_topk.begin() + (size_t)b * max_topk,
                          h_topk.begin() + (size_t)(b + 1) * max_topk, -1);
            } else if (b == 1) {
                /* Zero active topk */
                h_ntopk[b] = 0;
            } else if (b == 2) {
                /* Full single page (all 64 tokens) + heavy duplicates */
                h_ntopk[b] = max_topk;
                int32_t page_base = num_sink + 7 * 64;
                for (int32_t i = 0; i < max_topk; ++i) {
                    h_topk[(size_t)b * max_topk + i] = page_base + (i & 63);
                }
            } else {
                /* Boundary stress: sinks, first/last sealed, recent, duplicates, -1 */
                h_ntopk[b] = max_topk;
                for (int32_t i = 0; i < max_topk; ++i) {
                    int32_t r = i % 10;
                    if (r == 0)      h_topk[(size_t)b * max_topk + i] = -1;
                    else if (r == 1) h_topk[(size_t)b * max_topk + i] = rng.next_int(std::max(1, num_sink));
                    else if (r == 2) h_topk[(size_t)b * max_topk + i] = num_sink + sealed_toks + rng.next_int(std::max(1, recent_win));
                    else if (r == 3) h_topk[(size_t)b * max_topk + i] = num_sink + sealed_toks - 1;
                    else             h_topk[(size_t)b * max_topk + i] = rng.next_int(total_ctx);
                }
            }
        } else {
            h_ntopk[b] = max_topk;
            for (int32_t i = 0; i < max_topk; ++i) {
                int32_t r = rng.next_int(100);
                if (r < 5) {
                    h_topk[(size_t)b * max_topk + i] = -1; /* -1 padding */
                } else if (r < 10 && num_sink > 0) {
                    h_topk[(size_t)b * max_topk + i] = rng.next_int(num_sink); /* sink */
                } else if (r < 18 && recent_win > 0) {
                    h_topk[(size_t)b * max_topk + i] = num_sink + sealed_toks + rng.next_int(recent_win); /* recent */
                } else if (r < 28 && i > 0) {
                    h_topk[(size_t)b * max_topk + i] = h_topk[(size_t)b * max_topk + rng.next_int(i)]; /* intentional dup */
                } else {
                    h_topk[(size_t)b * max_topk + i] = rng.next_int(total_ctx); /* arbitrary scattered */
                }
            }
        }
    }

    const int32_t max_touched = max_topk;
    int32_t *d_topk = nullptr, *d_ntopk = nullptr, *d_bt = nullptr, *d_nsealed = nullptr;
    int32_t *d_out_pids = nullptr, *d_out_ntouched = nullptr, *d_out_tslots = nullptr, *d_out_ntsel = nullptr;
    uint64_t* d_out_masks = nullptr;

    CUDA_CHECK(cudaMalloc(&d_topk,         h_topk.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ntopk,        (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bt,           h_bt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nsealed,      (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_pids,     (size_t)B * max_touched * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_masks,    (size_t)B * max_touched * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_out_ntouched, (size_t)B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_tslots,   (size_t)B * max_topk * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_ntsel,    (size_t)B * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_topk,    h_topk.data(),    h_topk.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ntopk,   h_ntopk.data(),   (size_t)B * sizeof(int32_t),        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bt,      h_bt.data(),      h_bt.size() * sizeof(int32_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nsealed, h_nsealed.data(), (size_t)B * sizeof(int32_t),        cudaMemcpyHostToDevice));

    CUDA_CHECK(s4x_kv_v1_sm86_dsa_build_masks(
        d_topk, d_ntopk, max_topk, d_bt, d_nsealed, max_pages, num_sink, B,
        d_out_pids, d_out_masks, d_out_ntouched, d_out_tslots, d_out_ntsel, max_touched, 0
    ));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t>  g_pids((size_t)B * max_touched);
    std::vector<uint64_t> g_masks((size_t)B * max_touched);
    std::vector<int32_t>  g_ntouched(B);
    std::vector<int32_t>  g_tslots((size_t)B * max_topk);
    std::vector<int32_t>  g_ntsel(B);

    CUDA_CHECK(cudaMemcpy(g_pids.data(),     d_out_pids,     g_pids.size() * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_masks.data(),    d_out_masks,    g_masks.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_ntouched.data(), d_out_ntouched, (size_t)B * sizeof(int32_t),      cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_tslots.data(),   d_out_tslots,   g_tslots.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_ntsel.data(),    d_out_ntsel,    (size_t)B * sizeof(int32_t),      cudaMemcpyDeviceToHost));

    bool ok = true;
    int32_t total_touched = 0, total_tail_sel = 0;
    for (int32_t b = 0; b < B; ++b) {
        CpuMasks ref = cpu_ref_build_masks_one(
            h_topk.data() + (size_t)b * max_topk, h_ntopk[b],
            h_bt.data() + (size_t)b * max_pages, h_nsealed[b],
            num_sink, max_touched
        );
        if (g_ntouched[b] != (int32_t)ref.page_ids.size()) {
            fprintf(stderr, "[FAIL] %s b=%d: num_touched got=%d ref=%zu\n",
                    name, b, g_ntouched[b], ref.page_ids.size());
            ok = false;
        }
        if (g_ntsel[b] != (int32_t)ref.tail_slots.size()) {
            fprintf(stderr, "[FAIL] %s b=%d: num_tail_sel got=%d ref=%zu\n",
                    name, b, g_ntsel[b], ref.tail_slots.size());
            ok = false;
        }
        for (size_t i = 0; ok && i < ref.page_ids.size(); ++i) {
            int32_t  gp = g_pids[(size_t)b * max_touched + i];
            uint64_t gm = g_masks[(size_t)b * max_touched + i];
            if (gp != ref.page_ids[i] || gm != ref.slot_masks[i]) {
                fprintf(stderr, "[FAIL] %s b=%d idx=%zu: got=(%d, 0x%016llx) ref=(%d, 0x%016llx)\n",
                        name, b, i, gp, (unsigned long long)gm,
                        ref.page_ids[i], (unsigned long long)ref.slot_masks[i]);
                ok = false;
            }
        }
        for (size_t i = 0; ok && i < ref.tail_slots.size(); ++i) {
            int32_t gt = g_tslots[(size_t)b * max_topk + i];
            if (gt != ref.tail_slots[i]) {
                fprintf(stderr, "[FAIL] %s b=%d tail_idx=%zu: got=%d ref=%d\n",
                        name, b, i, gt, ref.tail_slots[i]);
                ok = false;
            }
        }
        total_touched  += g_ntouched[b];
        total_tail_sel += g_ntsel[b];
    }

    CUDA_CHECK(cudaFree(d_topk));
    CUDA_CHECK(cudaFree(d_ntopk));
    CUDA_CHECK(cudaFree(d_bt));
    CUDA_CHECK(cudaFree(d_nsealed));
    CUDA_CHECK(cudaFree(d_out_pids));
    CUDA_CHECK(cudaFree(d_out_masks));
    CUDA_CHECK(cudaFree(d_out_ntouched));
    CUDA_CHECK(cudaFree(d_out_tslots));
    CUDA_CHECK(cudaFree(d_out_ntsel));

    printf("[%s] MaskBuilder %-36s B=%d ctx=%dK topk=%d touched=%d tail_sel=%d (bit-exact)\n",
           ok ? "PASS" : "FAIL", name, B, (max_pages * 64) / 1024, max_topk, total_touched, total_tail_sel);
    return ok;
}

/* ============================================================================
 * Test 2: Full Numerical Parity (Mode A & Mode B, Split-KV, CUDA Graph)
 * ============================================================================ */

struct DecodeCaseCfg {
    const char*       name;
    int32_t           B;
    int32_t           H_q;
    int32_t           H_kv;
    int32_t           D;
    int32_t           num_pool_pages;
    int32_t           topk;
    int32_t           num_sink;
    int32_t           recent_win;
    bool              mode_a;          /* true = Mode A (topk_token_ids), false = Mode B (page-sparse) */
    bool              full_page_mask;  /* Mode B: true => sparse_slot_masks == NULL (~0ULL) */
    int32_t           attend_all_tail;
    int32_t           v_skip_unrot;
    s4x_kv_v1_dtype_t dtype;
    bool              check_split_vs_single;
    bool              check_cuda_graph;
    uint64_t          seed;
};

static bool run_decode_case(const DecodeCaseCfg& cfg, const DualPool& pool) {
    SplitMix64 rng(cfg.seed);
    const int32_t B = cfg.B, H_q = cfg.H_q, H_kv = cfg.H_kv, D = cfg.D;
    const int32_t gqa = H_q / H_kv;
    const float sm_scale = 1.0f / std::sqrt((float)D);
    const int32_t max_tail = cfg.num_sink + cfg.recent_win;

    /* Prepare Q */
    std::vector<uint16_t> h_q((size_t)B * H_q * D);
    std::vector<float>    h_q_f32((size_t)B * H_q * D);
    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i]     = host_f32_to_dtype(rng.next_normal() * 0.5f, cfg.dtype);
        h_q_f32[i] = host_dtype_to_f32(h_q[i], cfg.dtype);
    }

    /* Prepare Tail (if any) */
    std::vector<uint16_t> h_kt, h_vt;
    std::vector<float>    h_kt_f32, h_vt_f32;
    std::vector<int32_t>  h_ntail(B, max_tail);
    if (max_tail > 0) {
        h_kt.resize((size_t)B * max_tail * H_kv * D);
        h_vt.resize((size_t)B * max_tail * H_kv * D);
        h_kt_f32.resize(h_kt.size());
        h_vt_f32.resize(h_vt.size());
        for (size_t i = 0; i < h_kt.size(); ++i) {
            h_kt[i]     = host_f32_to_dtype(rng.next_normal() * 0.7f, cfg.dtype);
            h_vt[i]     = host_f32_to_dtype(rng.next_normal() * 0.6f, cfg.dtype);
            h_kt_f32[i] = host_dtype_to_f32(h_kt[i], cfg.dtype);
            h_vt_f32[i] = host_dtype_to_f32(h_vt[i], cfg.dtype);
        }
    }

    /* Prepare Mode A or Mode B inputs */
    const int32_t max_pages = cfg.num_pool_pages;
    std::vector<int32_t>  h_bt((size_t)B * max_pages);
    std::vector<int32_t>  h_nsealed(B, max_pages);
    std::vector<int32_t>  h_topk;
    std::vector<int32_t>  h_ntopk(B, cfg.topk);
    std::vector<int32_t>  h_sp_pids;
    std::vector<uint64_t> h_sp_masks;
    std::vector<int32_t>  h_sp_ntouched(B);

    int32_t max_touched_pages = 0;
    std::vector<CpuMasks> cpu_masks(B);

    if (cfg.mode_a) {
        max_touched_pages = cfg.topk;
        h_topk.resize((size_t)B * cfg.topk, -1);
        for (int32_t b = 0; b < B; ++b) {
            for (int32_t p = 0; p < max_pages; ++p) h_bt[(size_t)b * max_pages + p] = p;
            for (int32_t p = max_pages - 1; p > 0; --p) {
                int32_t j = rng.next_int(p + 1);
                std::swap(h_bt[(size_t)b * max_pages + p], h_bt[(size_t)b * max_pages + j]);
            }
            const int32_t sealed_toks = max_pages * 64;
            const int32_t total_ctx   = cfg.num_sink + sealed_toks + cfg.recent_win;
            for (int32_t i = 0; i < cfg.topk; ++i) {
                int32_t r = rng.next_int(100);
                if (r < 3) {
                    h_topk[(size_t)b * cfg.topk + i] = -1;
                } else if (r < 8 && cfg.num_sink > 0) {
                    h_topk[(size_t)b * cfg.topk + i] = rng.next_int(cfg.num_sink);
                } else if (r < 16 && cfg.recent_win > 0) {
                    h_topk[(size_t)b * cfg.topk + i] = cfg.num_sink + sealed_toks + rng.next_int(cfg.recent_win);
                } else if (r < 22 && i > 0) {
                    h_topk[(size_t)b * cfg.topk + i] = h_topk[(size_t)b * cfg.topk + rng.next_int(i)];
                } else {
                    h_topk[(size_t)b * cfg.topk + i] = rng.next_int(total_ctx);
                }
            }
            cpu_masks[b] = cpu_ref_build_masks_one(
                h_topk.data() + (size_t)b * cfg.topk, cfg.topk,
                h_bt.data() + (size_t)b * max_pages, max_pages,
                cfg.num_sink, max_touched_pages
            );
        }
    } else {
        /* Mode B: Pre-masked page-sparse (e.g., 32 pages = 2048 tokens) */
        max_touched_pages = cfg.topk / 64;
        h_sp_pids.resize((size_t)B * max_touched_pages);
        h_sp_masks.resize((size_t)B * max_touched_pages, ~0ULL);
        for (int32_t b = 0; b < B; ++b) {
            std::vector<int32_t> perm(max_pages);
            for (int32_t p = 0; p < max_pages; ++p) perm[p] = p;
            for (int32_t p = max_pages - 1; p > 0; --p) {
                int32_t j = rng.next_int(p + 1);
                std::swap(perm[p], perm[j]);
            }
            h_sp_ntouched[b] = max_touched_pages;
            for (int32_t i = 0; i < max_touched_pages; ++i) {
                h_sp_pids[(size_t)b * max_touched_pages + i] = perm[i];
                uint64_t m = cfg.full_page_mask ? ~0ULL : (rng.next_u64() | 1ULL);
                h_sp_masks[(size_t)b * max_touched_pages + i] = m;
                cpu_masks[b].page_ids.push_back(perm[i]);
                cpu_masks[b].slot_masks.push_back(m);
            }
        }
    }

    /* Compute CPU FP64 Reference Output */
    std::vector<float> h_ref((size_t)B * H_q * D, 0.0f);
    for (int32_t b = 0; b < B; ++b) {
        std::vector<float> kt_h, vt_h;
        for (int32_t kv_h = 0; kv_h < H_kv; ++kv_h) {
            if (max_tail > 0) {
                kt_h.resize((size_t)max_tail * D);
                vt_h.resize((size_t)max_tail * D);
                for (int32_t t = 0; t < max_tail; ++t) {
                    const float* ks = h_kt_f32.data() + (((size_t)b * max_tail + t) * H_kv + kv_h) * D;
                    const float* vs = h_vt_f32.data() + (((size_t)b * max_tail + t) * H_kv + kv_h) * D;
                    std::memcpy(kt_h.data() + (size_t)t * D, ks, (size_t)D * sizeof(float));
                    std::memcpy(vt_h.data() + (size_t)t * D, vs, (size_t)D * sizeof(float));
                }
            }
            const int32_t* tslots = (cfg.mode_a && cfg.attend_all_tail == 0) ? cpu_masks[b].tail_slots.data() : nullptr;
            const int32_t  ntsel  = (cfg.mode_a && cfg.attend_all_tail == 0) ? (int32_t)cpu_masks[b].tail_slots.size() : max_tail;
            for (int32_t g = 0; g < gqa; ++g) {
                int32_t qh = kv_h * gqa + g;
                cpu_ref_sparse_decode_head(
                    h_q_f32.data() + ((size_t)b * H_q + qh) * D,
                    &pool.host, kv_h,
                    cpu_masks[b].page_ids.data(),
                    cpu_masks[b].slot_masks.data(),
                    (int32_t)cpu_masks[b].page_ids.size(),
                    max_tail > 0 ? kt_h.data() : nullptr,
                    max_tail > 0 ? vt_h.data() : nullptr,
                    max_tail, tslots, ntsel,
                    sm_scale, cfg.v_skip_unrot,
                    h_ref.data() + ((size_t)b * H_q + qh) * D
                );
            }
        }
    }

    /* Upload Device Inputs */
    uint16_t *d_q = nullptr, *d_out = nullptr, *d_out2 = nullptr, *d_kt = nullptr, *d_vt = nullptr;
    int32_t  *d_bt = nullptr, *d_nsealed = nullptr, *d_topk = nullptr, *d_ntopk = nullptr, *d_ntail = nullptr;
    int32_t  *d_sp_pids = nullptr, *d_sp_ntouched = nullptr;
    uint64_t *d_sp_masks = nullptr;
    void     *d_ws = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q,    h_q.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_out,  h_q.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_out2, h_q.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    if (max_tail > 0) {
        CUDA_CHECK(cudaMalloc(&d_kt,    h_kt.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_vt,    h_vt.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_ntail, (size_t)B * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_kt,    h_kt.data(),    h_kt.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vt,    h_vt.data(),    h_vt.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ntail, h_ntail.data(), (size_t)B * sizeof(int32_t),    cudaMemcpyHostToDevice));
    }

    if (cfg.mode_a) {
        CUDA_CHECK(cudaMalloc(&d_bt,      h_bt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_nsealed, (size_t)B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk,    h_topk.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ntopk,   (size_t)B * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_bt,      h_bt.data(),      h_bt.size() * sizeof(int32_t),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nsealed, h_nsealed.data(), (size_t)B * sizeof(int32_t),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk,    h_topk.data(),    h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ntopk,   h_ntopk.data(),   (size_t)B * sizeof(int32_t),     cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMalloc(&d_sp_pids,     h_sp_pids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sp_ntouched, (size_t)B * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_sp_pids,     h_sp_pids.data(),     h_sp_pids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sp_ntouched, h_sp_ntouched.data(), (size_t)B * sizeof(int32_t),        cudaMemcpyHostToDevice));
        if (!cfg.full_page_mask) {
            CUDA_CHECK(cudaMalloc(&d_sp_masks, h_sp_masks.size() * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpy(d_sp_masks, h_sp_masks.data(), h_sp_masks.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        }
    }

    const size_t ws_bytes = s4x_kv_v1_sm86_dsa_workspace_bytes(
        B, H_q, H_kv, D, cfg.mode_a ? cfg.topk : 0, max_touched_pages
    );
    if (ws_bytes > 0) CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    s4x_kv_v1_sm86_dsa_desc_t desc{};
    desc.q                 = d_q;
    desc.out               = d_out;
    desc.pool              = &pool.dev;
    desc.topk_token_ids    = d_topk;
    desc.num_topk          = d_ntopk;
    desc.max_topk          = cfg.mode_a ? cfg.topk : 0;
    desc.block_tables      = d_bt;
    desc.num_sealed_pages  = d_nsealed;
    desc.max_pages         = cfg.mode_a ? max_pages : 0;
    desc.num_sink_tokens   = cfg.num_sink;
    desc.sparse_page_ids   = d_sp_pids;
    desc.sparse_slot_masks = d_sp_masks;
    desc.num_touched_pages = d_sp_ntouched;
    desc.max_touched_pages = max_touched_pages;
    desc.k_tail            = d_kt;
    desc.v_tail            = d_vt;
    desc.num_tail_tokens   = d_ntail;
    desc.max_tail          = max_tail;
    desc.attend_all_tail   = cfg.attend_all_tail;
    desc.batch_size        = B;
    desc.num_q_heads       = H_q;
    desc.sm_scale          = sm_scale;
    desc.v_skip_unrot      = cfg.v_skip_unrot;
    desc.dtype             = cfg.dtype;
    desc.workspace         = d_ws;
    desc.workspace_bytes   = ws_bytes;
    desc.force_num_splits  = 0;

    CUDA_CHECK(s4x_kv_v1_sm86_dsa_sparse_decode(&desc, 0));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_got_raw(h_q.size());
    std::vector<float>    h_got(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_got_raw.data(), d_out, h_got_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_got.size(); ++i) h_got[i] = host_dtype_to_f32(h_got_raw[i], cfg.dtype);

    ErrorStats st = compute_error_stats(h_ref.data(), h_got.data(), h_ref.size());
    const double abs_tol = (cfg.dtype == S4X_KV_DTYPE_F16) ? 1.5e-3 : 8.0e-3;
    const double cos_tol = (cfg.dtype == S4X_KV_DTYPE_F16) ? 0.99999 : 0.9999;
    bool ok = (st.max_abs <= abs_tol) && (st.cosine >= cos_tol);

    printf("[%s] %-44s (%s, B=%d, Hq=%d, Hkv=%d, D=%d, unrot=%d) max_abs=%.2e max_rel=%.2e cos=%.7f\n",
           ok ? "PASS" : "FAIL", cfg.name,
           cfg.dtype == S4X_KV_DTYPE_F16 ? "FP16" : "BF16",
           B, H_q, H_kv, D, cfg.v_skip_unrot, st.max_abs, st.max_rel, st.cosine);

    /* Optional Split-KV vs Single-Pass Parity */
    if (cfg.check_split_vs_single) {
        s4x_kv_v1_sm86_dsa_desc_t desc_sp = desc;
        desc_sp.out = d_out2;
        if (!cfg.mode_a) {
            desc_sp.workspace       = nullptr;
            desc_sp.workspace_bytes = 0;
        } else {
            desc_sp.force_num_splits = 1;
        }
        CUDA_CHECK(s4x_kv_v1_sm86_dsa_sparse_decode(&desc_sp, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> h_sp_raw(h_q.size());
        std::vector<float>    h_sp(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_sp_raw.data(), d_out2, h_sp_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_sp.size(); ++i) h_sp[i] = host_dtype_to_f32(h_sp_raw[i], cfg.dtype);

        ErrorStats sp_st = compute_error_stats(h_got.data(), h_sp.data(), h_got.size());
        const double sp_tol = (cfg.dtype == S4X_KV_DTYPE_F16) ? 1e-4 : 1e-4;
        /* Note: if BF16 rounds across an exact midpoint, 1 ULP can be ~1e-3; check strictly < 1e-4 first */
        bool sp_ok = (sp_st.max_abs < sp_tol) ||
                     (cfg.dtype == S4X_KV_DTYPE_BF16 && sp_st.max_abs < 5e-3 && sp_st.cosine > 0.999999);
        if (!sp_ok) ok = false;
        printf("[%s]   Split-KV vs Single-Pass %-28s (%s) max_abs=%.2e max_rel=%.2e cos=%.7f\n",
               sp_ok ? "PASS" : "FAIL", cfg.name,
               cfg.dtype == S4X_KV_DTYPE_F16 ? "FP16" : "BF16",
               sp_st.max_abs, sp_st.max_rel, sp_st.cosine);
    }

    /* Optional CUDA Graph Capture + Replay (Bit-Exact Parity: diff == 0.0) */
    if (cfg.check_cuda_graph) {
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaMemsetAsync(d_out2, 0, h_q.size() * sizeof(uint16_t), stream));

        s4x_kv_v1_sm86_dsa_desc_t desc_g = desc;
        desc_g.out = d_out2;

        cudaGraph_t graph;
        cudaGraphExec_t graph_exec;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(s4x_kv_v1_sm86_dsa_sparse_decode(&desc_g, stream));
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        for (int r = 0; r < 3; ++r) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint16_t> h_gr_raw(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_gr_raw.data(), d_out2, h_gr_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        int bit_diffs = 0;
        double max_diff = 0.0;
        for (size_t i = 0; i < h_gr_raw.size(); ++i) {
            if (h_gr_raw[i] != h_got_raw[i]) {
                ++bit_diffs;
                double d = std::fabs((double)host_dtype_to_f32(h_gr_raw[i], cfg.dtype) - (double)h_got[i]);
                if (d > max_diff) max_diff = d;
            }
        }
        bool gr_ok = (bit_diffs == 0 && max_diff == 0.0);
        if (!gr_ok) ok = false;
        printf("[%s]   CUDA Graph Replay vs Eager %-25s (%s) bit_diffs=%d max_diff=%.2e\n",
               gr_ok ? "PASS" : "FAIL", cfg.name,
               cfg.dtype == S4X_KV_DTYPE_F16 ? "FP16" : "BF16",
               bit_diffs, max_diff);

        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(stream));
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out2));
    if (d_kt)          CUDA_CHECK(cudaFree(d_kt));
    if (d_vt)          CUDA_CHECK(cudaFree(d_vt));
    if (d_ntail)       CUDA_CHECK(cudaFree(d_ntail));
    if (d_bt)          CUDA_CHECK(cudaFree(d_bt));
    if (d_nsealed)     CUDA_CHECK(cudaFree(d_nsealed));
    if (d_topk)        CUDA_CHECK(cudaFree(d_topk));
    if (d_ntopk)       CUDA_CHECK(cudaFree(d_ntopk));
    if (d_sp_pids)     CUDA_CHECK(cudaFree(d_sp_pids));
    if (d_sp_masks)    CUDA_CHECK(cudaFree(d_sp_masks));
    if (d_sp_ntouched) CUDA_CHECK(cudaFree(d_sp_ntouched));
    if (d_ws)          CUDA_CHECK(cudaFree(d_ws));
    return ok;
}

/* ============================================================================
 * Optional --bench Mode: S4X-KV DSA vs BF16 & INT8 Sparse Baselines
 * ============================================================================ */

__global__ void bench_bf16_sparse_decode_kernel(
    const __nv_bfloat16* __restrict__ q,       /* [B, Hq, 256] */
    const __nv_bfloat16* __restrict__ k_cache, /* [N_tok, 256] */
    const __nv_bfloat16* __restrict__ v_cache, /* [N_tok, 256] */
    const int32_t* __restrict__       tok_ids, /* [B, topk] */
    int32_t                           topk,
    int32_t                           H_q,
    int32_t                           num_splits,
    float                             sm_scale,
    float2* __restrict__              ws_ml,
    float* __restrict__               ws_o
) {
    const int split_idx = (int)blockIdx.x;
    const int b         = (int)blockIdx.z;
    const int warp_id   = (int)(threadIdx.x >> 5);
    const int lane      = (int)(threadIdx.x & 31);

    __shared__ float s_q[4][256];
    __shared__ float s_red_o[4][256];
    __shared__ float s_red_m[4][4];
    __shared__ float s_red_l[4][4];

    for (int i = (int)threadIdx.x; i < H_q * 256; i += (int)blockDim.x) {
        int g = i >> 8;
        int d = i & 255;
        s_q[g][d] = __bfloat162float(__ldg(q + ((size_t)b * H_q + g) * 256 + d));
    }
    __syncthreads();

    int base_t = topk / num_splits;
    int rem_t  = topk % num_splits;
    int t_start = split_idx * base_t + (split_idx < rem_t ? split_idx : rem_t);
    int t_end   = t_start + base_t + (split_idx < rem_t ? 1 : 0);

    float m[4], l[4], o[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        m[g] = -3.402823466e+38f;
        l[g] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) o[g][e] = 0.0f;
    }

    const int32_t* ids = tok_ids + (size_t)b * topk;
    for (int ti = t_start + warp_id; ti < t_end; ti += 4) {
        int32_t pos = __ldg(ids + ti);
        const __nv_bfloat16* kr = k_cache + (size_t)pos * 256;
        const __nv_bfloat16* vr = v_cache + (size_t)pos * 256;

        float k_reg[8], v_reg[8];
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint2 rk = __ldg(reinterpret_cast<const uint2*>(kr + grp * 128) + lane);
            uint2 rv = __ldg(reinterpret_cast<const uint2*>(vr + grp * 128) + lane);
            const __nv_bfloat16* ek = reinterpret_cast<const __nv_bfloat16*>(&rk);
            const __nv_bfloat16* ev = reinterpret_cast<const __nv_bfloat16*>(&rv);
            k_reg[grp * 4 + 0] = __bfloat162float(ek[0]);
            k_reg[grp * 4 + 1] = __bfloat162float(ek[1]);
            k_reg[grp * 4 + 2] = __bfloat162float(ek[2]);
            k_reg[grp * 4 + 3] = __bfloat162float(ek[3]);
            v_reg[grp * 4 + 0] = __bfloat162float(ev[0]);
            v_reg[grp * 4 + 1] = __bfloat162float(ev[1]);
            v_reg[grp * 4 + 2] = __bfloat162float(ev[2]);
            v_reg[grp * 4 + 3] = __bfloat162float(ev[3]);
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g >= H_q) break;
            float dot = 0.0f;
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                int base = grp * 128 + lane * 4;
                dot = fmaf(s_q[g][base + 0], k_reg[grp * 4 + 0], dot);
                dot = fmaf(s_q[g][base + 1], k_reg[grp * 4 + 1], dot);
                dot = fmaf(s_q[g][base + 2], k_reg[grp * 4 + 2], dot);
                dot = fmaf(s_q[g][base + 3], k_reg[grp * 4 + 3], dot);
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
            float sc = dot * sm_scale;
            float mn = (l[g] == 0.0f) ? sc : fmaxf(m[g], sc);
            float rs = (l[g] == 0.0f) ? 0.0f : expf(m[g] - mn);
            float w  = expf(sc - mn);
            l[g] = l[g] * rs + w;
            m[g] = mn;
            #pragma unroll
            for (int e = 0; e < 8; ++e) o[g][e] = fmaf(w, v_reg[e], o[g][e] * rs);
        }
    }

    for (int g = 0; g < H_q; ++g) {
        if (lane == 0) {
            s_red_m[warp_id][g] = m[g];
            s_red_l[warp_id][g] = l[g];
        }
    }
    for (int g = 0; g < H_q; ++g) {
        __syncthreads();
        for (int grp = 0; grp < 2; ++grp) {
            int base = grp * 128 + lane * 4;
            s_red_o[warp_id][base + 0] = o[g][grp * 4 + 0];
            s_red_o[warp_id][base + 1] = o[g][grp * 4 + 1];
            s_red_o[warp_id][base + 2] = o[g][grp * 4 + 2];
            s_red_o[warp_id][base + 3] = o[g][grp * 4 + 3];
        }
        __syncthreads();
        for (int d = (int)threadIdx.x; d < 256; d += (int)blockDim.x) {
            float mm = -3.402823466e+38f;
            bool any = false;
            for (int w = 0; w < 4; ++w) {
                if (s_red_l[w][g] > 0.0f) {
                    mm = any ? fmaxf(mm, s_red_m[w][g]) : s_red_m[w][g];
                    any = true;
                }
            }
            float lt = 0.0f, ot = 0.0f;
            if (any) {
                for (int w = 0; w < 4; ++w) {
                    if (s_red_l[w][g] > 0.0f) {
                        float a = expf(s_red_m[w][g] - mm);
                        lt += s_red_l[w][g] * a;
                        ot = fmaf(s_red_o[w][d], a, ot);
                    }
                }
            }
            size_t slot = ((size_t)b * H_q + g) * num_splits + split_idx;
            ws_o[slot * 256 + d] = ot;
            if (d == 0) ws_ml[slot] = make_float2(mm, lt);
        }
    }
}

__global__ void bench_int8_sparse_decode_kernel(
    const __nv_bfloat16* __restrict__ q,       /* [B, Hq, 256] */
    const int8_t* __restrict__        k_q,     /* [N_tok, 256] */
    const __half* __restrict__        k_sc,    /* [N_tok] */
    const int8_t* __restrict__        v_q,     /* [N_tok, 256] */
    const __half* __restrict__        v_sc,    /* [N_tok] */
    const int32_t* __restrict__       tok_ids, /* [B, topk] */
    int32_t                           topk,
    int32_t                           H_q,
    int32_t                           num_splits,
    float                             sm_scale,
    float2* __restrict__              ws_ml,
    float* __restrict__               ws_o
) {
    const int split_idx = (int)blockIdx.x;
    const int b         = (int)blockIdx.z;
    const int warp_id   = (int)(threadIdx.x >> 5);
    const int lane      = (int)(threadIdx.x & 31);

    __shared__ float s_q[4][256];
    __shared__ float s_red_o[4][256];
    __shared__ float s_red_m[4][4];
    __shared__ float s_red_l[4][4];

    for (int i = (int)threadIdx.x; i < H_q * 256; i += (int)blockDim.x) {
        int g = i >> 8;
        int d = i & 255;
        s_q[g][d] = __bfloat162float(__ldg(q + ((size_t)b * H_q + g) * 256 + d));
    }
    __syncthreads();

    int base_t = topk / num_splits;
    int rem_t  = topk % num_splits;
    int t_start = split_idx * base_t + (split_idx < rem_t ? split_idx : rem_t);
    int t_end   = t_start + base_t + (split_idx < rem_t ? 1 : 0);

    float m[4], l[4], o[4][8];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        m[g] = -3.402823466e+38f;
        l[g] = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) o[g][e] = 0.0f;
    }

    const int32_t* ids = tok_ids + (size_t)b * topk;
    for (int ti = t_start + warp_id; ti < t_end; ti += 4) {
        int32_t pos = __ldg(ids + ti);
        const float ks = __half2float(__ldg(k_sc + pos));
        const float vs = __half2float(__ldg(v_sc + pos));
        const int8_t* kr = k_q + (size_t)pos * 256;
        const int8_t* vr = v_q + (size_t)pos * 256;

        float k_reg[8], v_reg[8];
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint32_t rk = __ldg(reinterpret_cast<const uint32_t*>(kr + grp * 128) + lane);
            uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(vr + grp * 128) + lane);
            const int8_t* ek = reinterpret_cast<const int8_t*>(&rk);
            const int8_t* ev = reinterpret_cast<const int8_t*>(&rv);
            k_reg[grp * 4 + 0] = (float)ek[0] * ks;
            k_reg[grp * 4 + 1] = (float)ek[1] * ks;
            k_reg[grp * 4 + 2] = (float)ek[2] * ks;
            k_reg[grp * 4 + 3] = (float)ek[3] * ks;
            v_reg[grp * 4 + 0] = (float)ev[0] * vs;
            v_reg[grp * 4 + 1] = (float)ev[1] * vs;
            v_reg[grp * 4 + 2] = (float)ev[2] * vs;
            v_reg[grp * 4 + 3] = (float)ev[3] * vs;
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g >= H_q) break;
            float dot = 0.0f;
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                int base = grp * 128 + lane * 4;
                dot = fmaf(s_q[g][base + 0], k_reg[grp * 4 + 0], dot);
                dot = fmaf(s_q[g][base + 1], k_reg[grp * 4 + 1], dot);
                dot = fmaf(s_q[g][base + 2], k_reg[grp * 4 + 2], dot);
                dot = fmaf(s_q[g][base + 3], k_reg[grp * 4 + 3], dot);
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, d);
            float sc = dot * sm_scale;
            float mn = (l[g] == 0.0f) ? sc : fmaxf(m[g], sc);
            float rs = (l[g] == 0.0f) ? 0.0f : expf(m[g] - mn);
            float w  = expf(sc - mn);
            l[g] = l[g] * rs + w;
            m[g] = mn;
            #pragma unroll
            for (int e = 0; e < 8; ++e) o[g][e] = fmaf(w, v_reg[e], o[g][e] * rs);
        }
    }

    for (int g = 0; g < H_q; ++g) {
        if (lane == 0) {
            s_red_m[warp_id][g] = m[g];
            s_red_l[warp_id][g] = l[g];
        }
    }
    for (int g = 0; g < H_q; ++g) {
        __syncthreads();
        for (int grp = 0; grp < 2; ++grp) {
            int base = grp * 128 + lane * 4;
            s_red_o[warp_id][base + 0] = o[g][grp * 4 + 0];
            s_red_o[warp_id][base + 1] = o[g][grp * 4 + 1];
            s_red_o[warp_id][base + 2] = o[g][grp * 4 + 2];
            s_red_o[warp_id][base + 3] = o[g][grp * 4 + 3];
        }
        __syncthreads();
        for (int d = (int)threadIdx.x; d < 256; d += (int)blockDim.x) {
            float mm = -3.402823466e+38f;
            bool any = false;
            for (int w = 0; w < 4; ++w) {
                if (s_red_l[w][g] > 0.0f) {
                    mm = any ? fmaxf(mm, s_red_m[w][g]) : s_red_m[w][g];
                    any = true;
                }
            }
            float lt = 0.0f, ot = 0.0f;
            if (any) {
                for (int w = 0; w < 4; ++w) {
                    if (s_red_l[w][g] > 0.0f) {
                        float a = expf(s_red_m[w][g] - mm);
                        lt += s_red_l[w][g] * a;
                        ot = fmaf(s_red_o[w][d], a, ot);
                    }
                }
            }
            size_t slot = ((size_t)b * H_q + g) * num_splits + split_idx;
            ws_o[slot * 256 + d] = ot;
            if (d == 0) ws_ml[slot] = make_float2(mm, lt);
        }
    }
}

extern "C" __global__ void s4x_kv_v1_dsa_sparse_decode_reduce_bf16(
    const float2* __restrict__ ws_ml,
    const float* __restrict__  ws_o,
    int32_t batch_size, int32_t num_q_heads, int32_t head_dim, int32_t num_splits,
    __nv_bfloat16* __restrict__ out
);

static void run_benchmarks() {
    printf("\n=== S4X-KV v1 DSA Benchmark (D=256, H_kv=1, H_q=4, BF16) ===\n");
    printf("Memory Footprint per token per layer (D=256, H_kv=1):\n");
    const double s4x_bpt  = (double)(s4x_kv_v1_k_page_bytes(256) + s4x_kv_v1_v_page_bytes(256)) / 64.0;
    const double bf16_bpt = 2.0 * 256.0 * 2.0; /* 1024 B/tok */
    const double int8_bpt = 2.0 * 256.0 * 1.0 + 4.0; /* 516 B/tok (2B K scale + 2B V scale) */
    printf("  BF16 KV:   %.1f B/tok  (1.00x)\n", bf16_bpt);
    printf("  INT8 KV:   %.1f B/tok  (%.2fx vs BF16)\n", int8_bpt, bf16_bpt / int8_bpt);
    printf("  S4X-KV v1: %.1f B/tok  (%.2fx vs BF16, %.2fx vs INT8)\n\n",
           s4x_bpt, bf16_bpt / s4x_bpt, int8_bpt / s4x_bpt);

    const int32_t D = 256, H_kv = 1, H_q = 4;
    const int32_t pool_pages = 2048; /* 128K tokens */
    const int32_t total_toks = pool_pages * 64;
    const float sm_scale = 1.0f / std::sqrt((float)D);

    DualPool pool;
    pool.init_and_seal(pool_pages, H_kv, D, S4X_KV_DTYPE_BF16, 0xBEEFCAFEULL);

    /* Allocate BF16 & INT8 reference caches for 128K tokens */
    __nv_bfloat16 *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    int8_t *d_k_i8 = nullptr, *d_v_i8 = nullptr;
    __half *d_ks_i8 = nullptr, *d_vs_i8 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_k_bf16, (size_t)total_toks * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v_bf16, (size_t)total_toks * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k_i8,   (size_t)total_toks * D * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_v_i8,   (size_t)total_toks * D * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_ks_i8,  (size_t)total_toks * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_vs_i8,  (size_t)total_toks * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_k_bf16, 0x3C, (size_t)total_toks * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_v_bf16, 0x3C, (size_t)total_toks * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_k_i8,   1,    (size_t)total_toks * D * sizeof(int8_t)));
    CUDA_CHECK(cudaMemset(d_v_i8,   1,    (size_t)total_toks * D * sizeof(int8_t)));
    CUDA_CHECK(cudaMemset(d_ks_i8,  0x3C, (size_t)total_toks * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_vs_i8,  0x3C, (size_t)total_toks * sizeof(__half)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const int batches[3] = {1, 4, 8};
    const int warmup = 20, iters = 100;

    printf("%-28s %3s | %10s %10s %10s | %8s %8s\n",
           "Workload", "B", "S4X (us)", "BF16 (us)", "INT8 (us)", "vs BF16", "vs INT8");
    printf("----------------------------------------------------------------------------------------\n");

    for (int bi = 0; bi < 3; ++bi) {
        const int32_t B = batches[bi];
        __nv_bfloat16 *d_q = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q,   (size_t)B * H_q * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)B * H_q * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_q, 0x3C, (size_t)B * H_q * D * sizeof(__nv_bfloat16)));

        /* Workspace large enough for all cases */
        const size_t ws_bytes = s4x_kv_v1_sm86_dsa_workspace_bytes(B, H_q, H_kv, D, 2048, 2048);
        void* d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

        float2* d_ref_ml = nullptr;
        float*  d_ref_o  = nullptr;
        const int32_t ref_splits = 28 / B < 1 ? 1 : (56 / B);
        CUDA_CHECK(cudaMalloc(&d_ref_ml, (size_t)B * H_q * ref_splits * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_ref_o,  (size_t)B * H_q * ref_splits * D * sizeof(float)));

        struct BenchSpec {
            const char* label;
            int32_t     n_pages;
            int32_t     topk;
            bool        full_mask;
            bool        scattered_256;
        };
        const BenchSpec specs[4] = {
            {"Page-Sparse 32p (2048t)",   32,   2048,  true,  false},
            {"Token-Sparse 256p (2048t)", 256,  2048,  false, true},
            {"Dense 32K (512p)",          512,  32768, true,  false},
            {"Dense 128K (2048p)",        2048, 131072, true, false}
        };

        for (int si = 0; si < 4; ++si) {
            const BenchSpec& sp = specs[si];
            std::vector<int32_t>  h_pids((size_t)B * sp.n_pages);
            std::vector<uint64_t> h_masks((size_t)B * sp.n_pages, ~0ULL);
            std::vector<int32_t>  h_nt(B, sp.n_pages);
            std::vector<int32_t>  h_tok_ids((size_t)B * sp.topk);

            for (int32_t b = 0; b < B; ++b) {
                for (int32_t p = 0; p < sp.n_pages; ++p) {
                    int32_t pid = (p * 7 + b * 13) % pool_pages;
                    h_pids[(size_t)b * sp.n_pages + p] = pid;
                    if (sp.scattered_256) {
                        /* 8 set bits per page across 256 pages = 2048 tokens */
                        h_masks[(size_t)b * sp.n_pages + p] = 0x0101010101010101ULL;
                        for (int k = 0; k < 8; ++k) {
                            h_tok_ids[(size_t)b * sp.topk + p * 8 + k] = pid * 64 + k * 8;
                        }
                    } else {
                        for (int k = 0; k < 64; ++k) {
                            h_tok_ids[(size_t)b * sp.topk + p * 64 + k] = pid * 64 + k;
                        }
                    }
                }
            }

            int32_t *d_pids = nullptr, *d_nt = nullptr, *d_toks = nullptr;
            uint64_t* d_masks = nullptr;
            CUDA_CHECK(cudaMalloc(&d_pids, h_pids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_nt,   (size_t)B * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_toks, h_tok_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_pids, h_pids.data(),    h_pids.size() * sizeof(int32_t),    cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_nt,   h_nt.data(),      (size_t)B * sizeof(int32_t),        cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_toks, h_tok_ids.data(), h_tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            if (!sp.full_mask) {
                CUDA_CHECK(cudaMalloc(&d_masks, h_masks.size() * sizeof(uint64_t)));
                CUDA_CHECK(cudaMemcpy(d_masks, h_masks.data(), h_masks.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
            }

            s4x_kv_v1_sm86_dsa_desc_t desc{};
            desc.q                 = d_q;
            desc.out               = d_out;
            desc.pool              = &pool.dev;
            desc.sparse_page_ids   = d_pids;
            desc.sparse_slot_masks = d_masks;
            desc.num_touched_pages = d_nt;
            desc.max_touched_pages = sp.n_pages;
            desc.batch_size        = B;
            desc.num_q_heads       = H_q;
            desc.sm_scale          = sm_scale;
            desc.v_skip_unrot      = 0;
            desc.dtype             = S4X_KV_DTYPE_BF16;
            desc.workspace         = d_ws;
            desc.workspace_bytes   = ws_bytes;

            for (int w = 0; w < warmup; ++w) CUDA_CHECK(s4x_kv_v1_sm86_dsa_sparse_decode(&desc, 0));
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) CUDA_CHECK(s4x_kv_v1_sm86_dsa_sparse_decode(&desc, 0));
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_s4x = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_s4x, ev0, ev1));
            float us_s4x = (ms_s4x * 1000.0f) / (float)iters;

            dim3 rgrid((unsigned)ref_splits, 1u, (unsigned)B);
            for (int w = 0; w < warmup; ++w) {
                bench_bf16_sparse_decode_kernel<<<rgrid, 128>>>(
                    d_q, d_k_bf16, d_v_bf16, d_toks, sp.topk, H_q, ref_splits, sm_scale, d_ref_ml, d_ref_o);
                s4x_kv_v1_dsa_sparse_decode_reduce_bf16<<<(unsigned)(B * H_q), 256>>>(
                    d_ref_ml, d_ref_o, B, H_q, D, ref_splits, d_out);
            }
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                bench_bf16_sparse_decode_kernel<<<rgrid, 128>>>(
                    d_q, d_k_bf16, d_v_bf16, d_toks, sp.topk, H_q, ref_splits, sm_scale, d_ref_ml, d_ref_o);
                s4x_kv_v1_dsa_sparse_decode_reduce_bf16<<<(unsigned)(B * H_q), 256>>>(
                    d_ref_ml, d_ref_o, B, H_q, D, ref_splits, d_out);
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_bf16 = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_bf16, ev0, ev1));
            float us_bf16 = (ms_bf16 * 1000.0f) / (float)iters;

            for (int w = 0; w < warmup; ++w) {
                bench_int8_sparse_decode_kernel<<<rgrid, 128>>>(
                    d_q, d_k_i8, d_ks_i8, d_v_i8, d_vs_i8, d_toks, sp.topk, H_q, ref_splits, sm_scale, d_ref_ml, d_ref_o);
                s4x_kv_v1_dsa_sparse_decode_reduce_bf16<<<(unsigned)(B * H_q), 256>>>(
                    d_ref_ml, d_ref_o, B, H_q, D, ref_splits, d_out);
            }
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                bench_int8_sparse_decode_kernel<<<rgrid, 128>>>(
                    d_q, d_k_i8, d_ks_i8, d_v_i8, d_vs_i8, d_toks, sp.topk, H_q, ref_splits, sm_scale, d_ref_ml, d_ref_o);
                s4x_kv_v1_dsa_sparse_decode_reduce_bf16<<<(unsigned)(B * H_q), 256>>>(
                    d_ref_ml, d_ref_o, B, H_q, D, ref_splits, d_out);
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_i8 = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_i8, ev0, ev1));
            float us_i8 = (ms_i8 * 1000.0f) / (float)iters;

            printf("%-28s %3d | %10.2f %10.2f %10.2f | %7.2fx %7.2fx\n",
                   sp.label, B, us_s4x, us_bf16, us_i8, us_bf16 / us_s4x, us_i8 / us_s4x);

            CUDA_CHECK(cudaFree(d_pids));
            CUDA_CHECK(cudaFree(d_nt));
            CUDA_CHECK(cudaFree(d_toks));
            if (d_masks) CUDA_CHECK(cudaFree(d_masks));
        }

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_ws));
        CUDA_CHECK(cudaFree(d_ref_ml));
        CUDA_CHECK(cudaFree(d_ref_o));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_k_bf16));
    CUDA_CHECK(cudaFree(d_v_bf16));
    CUDA_CHECK(cudaFree(d_k_i8));
    CUDA_CHECK(cudaFree(d_v_i8));
    CUDA_CHECK(cudaFree(d_ks_i8));
    CUDA_CHECK(cudaFree(d_vs_i8));
    pool.destroy();
}

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("S4X-KV v1 DSA Unit Test Suite on %s (SM %d.%d, %d SMs)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    bool all_ok = true;

    /* 1. Bit-Exact Mask Builder Tests */
    printf("--- 1. Mask Builder Bit-Exact Verification ---\n");
    all_ok &= run_mask_builder_test("Scattered topk=2048 over 32K ctx",  4, 512,  4, 128, 2048, false, 1001ULL);
    all_ok &= run_mask_builder_test("Scattered topk=2048 over 256K ctx", 2, 4096, 4, 128, 2048, false, 1002ULL);
    all_ok &= run_mask_builder_test("Edge cases (all -1, 0, full page)", 4, 512,  4, 128, 2048, true,  1003ULL);

    /* 2. D=256, H_kv=1, H_q=4..16 (32K & 128K Contexts) */
    printf("\n--- 2. D=256 MQA/GQA Sparse Attention Numerical Parity ---\n");
    {
        DualPool pool32k_f16, pool32k_bf16;
        pool32k_f16.init_and_seal(512, 1, 256, S4X_KV_DTYPE_F16, 2001ULL);
        pool32k_bf16.init_and_seal(512, 1, 256, S4X_KV_DTYPE_BF16, 2002ULL);

        /* Scattered token-sparse topk=2048, B=1, no tail, unrot=0/1 */
        all_ok &= run_decode_case({"ModeA 32K topk=2048 no-tail", 1, 4, 1, 256, 512, 2048, 0, 0, true, false, 0, 0, S4X_KV_DTYPE_F16,  true, true, 3001ULL}, pool32k_f16);
        all_ok &= run_decode_case({"ModeA 32K topk=2048 no-tail", 1, 4, 1, 256, 512, 2048, 0, 0, true, false, 0, 1, S4X_KV_DTYPE_F16,  false, false, 3002ULL}, pool32k_f16);
        all_ok &= run_decode_case({"ModeA 32K topk=2048 no-tail", 1, 4, 1, 256, 512, 2048, 0, 0, true, false, 0, 0, S4X_KV_DTYPE_BF16, true, true, 3003ULL}, pool32k_bf16);
        all_ok &= run_decode_case({"ModeA 32K topk=2048 no-tail", 1, 4, 1, 256, 512, 2048, 0, 0, true, false, 0, 1, S4X_KV_DTYPE_BF16, false, false, 3004ULL}, pool32k_bf16);

        /* Scattered token-sparse topk=2048, B=4, sink+window tail (selected & all), unrot=0/1 */
        all_ok &= run_decode_case({"ModeA 32K topk=2048 +sel-tail", 4, 4, 1, 256, 512, 2048, 4, 128, true, false, 0, 0, S4X_KV_DTYPE_F16,  true, true, 3005ULL}, pool32k_f16);
        all_ok &= run_decode_case({"ModeA 32K topk=2048 +sel-tail", 4, 4, 1, 256, 512, 2048, 4, 128, true, false, 0, 1, S4X_KV_DTYPE_F16,  false, false, 3006ULL}, pool32k_f16);
        all_ok &= run_decode_case({"ModeA 32K topk=2048 +all-tail", 4, 4, 1, 256, 512, 2048, 4, 128, true, false, 1, 0, S4X_KV_DTYPE_BF16, true, true, 3007ULL}, pool32k_bf16);
        all_ok &= run_decode_case({"ModeA 32K topk=2048 +sel-tail", 4, 4, 1, 256, 512, 2048, 4, 128, true, false, 0, 1, S4X_KV_DTYPE_BF16, false, false, 3008ULL}, pool32k_bf16);

        /* Page-sparse Mode B (mask==NULL => ~0ULL), 32 pages = 2048 tokens */
        all_ok &= run_decode_case({"ModeB 32p full-mask no-tail",   1, 4, 1, 256, 512, 2048, 0, 0,   false, true,  0, 0, S4X_KV_DTYPE_F16,  true, true, 3009ULL}, pool32k_f16);
        all_ok &= run_decode_case({"ModeB 32p full-mask +tail",     4, 4, 1, 256, 512, 2048, 4, 128, false, true,  1, 1, S4X_KV_DTYPE_BF16, true, true, 3010ULL}, pool32k_bf16);
        all_ok &= run_decode_case({"ModeB 32p custom-mask +tail",   4, 4, 1, 256, 512, 2048, 4, 128, false, false, 1, 0, S4X_KV_DTYPE_F16,  true, false, 3011ULL}, pool32k_f16);

        /* MQA/GQA sharing H_q=8 & H_q=16 over H_kv=1 */
        all_ok &= run_decode_case({"ModeA 32K Hq=8/Hkv=1 +tail",    2, 8,  1, 256, 512, 2048, 4, 128, true, false, 0, 0, S4X_KV_DTYPE_F16,  true, false, 3012ULL}, pool32k_f16);
        all_ok &= run_decode_case({"ModeA 32K Hq=16/Hkv=1 +tail",   2, 16, 1, 256, 512, 2048, 4, 128, true, false, 0, 0, S4X_KV_DTYPE_BF16, true, false, 3013ULL}, pool32k_bf16);

        pool32k_f16.destroy();
        pool32k_bf16.destroy();
    }

    /* 3. 128K Context Scattered DSA (2,048 sealed pages) */
    printf("\n--- 3. 128K Logical Context (2,048 Sealed Pages) Scattered DSA ---\n");
    {
        DualPool pool128k_f16, pool128k_bf16;
        pool128k_f16.init_and_seal(2048, 1, 256, S4X_KV_DTYPE_F16, 4001ULL);
        pool128k_bf16.init_and_seal(2048, 1, 256, S4X_KV_DTYPE_BF16, 4002ULL);

        all_ok &= run_decode_case({"ModeA 128K topk=2048 +sel-tail", 1, 4, 1, 256, 2048, 2048, 4, 128, true, false, 0, 0, S4X_KV_DTYPE_F16,  true, true, 4003ULL}, pool128k_f16);
        all_ok &= run_decode_case({"ModeA 128K topk=2048 +sel-tail", 1, 4, 1, 256, 2048, 2048, 4, 128, true, false, 0, 0, S4X_KV_DTYPE_BF16, true, true, 4004ULL}, pool128k_bf16);

        pool128k_f16.destroy();
        pool128k_bf16.destroy();
    }

    /* 4. General GQA Compatibility: D=128 (H_kv=2, H_q=16) & D=64 (H_kv=2, H_q=8) */
    printf("\n--- 4. General GQA Compatibility (D=128 & D=64) ---\n");
    {
        DualPool pool128_f16, pool128_bf16;
        pool128_f16.init_and_seal(256, 2, 128, S4X_KV_DTYPE_F16, 5001ULL);
        pool128_bf16.init_and_seal(256, 2, 128, S4X_KV_DTYPE_BF16, 5002ULL);

        all_ok &= run_decode_case({"ModeA D=128 Hq=16/Hkv=2 +tail", 2, 16, 2, 128, 256, 2048, 4, 64, true,  false, 0, 0, S4X_KV_DTYPE_F16,  true, true, 5003ULL}, pool128_f16);
        all_ok &= run_decode_case({"ModeA D=128 Hq=16/Hkv=2 unrot1", 2, 16, 2, 128, 256, 2048, 4, 64, true, false, 0, 1, S4X_KV_DTYPE_BF16, true, false, 5004ULL}, pool128_bf16);
        all_ok &= run_decode_case({"ModeB D=128 32p full-mask",      2, 16, 2, 128, 256, 2048, 4, 64, false, true, 1, 0, S4X_KV_DTYPE_F16,  true, false, 5005ULL}, pool128_f16);

        pool128_f16.destroy();
        pool128_bf16.destroy();

        DualPool pool64_f16;
        pool64_f16.init_and_seal(256, 2, 64, S4X_KV_DTYPE_F16, 6001ULL);
        all_ok &= run_decode_case({"ModeA D=64 Hq=8/Hkv=2 +tail",    2, 8, 2, 64, 256, 1024, 4, 32, true, false, 0, 0, S4X_KV_DTYPE_F16, true, false, 6002ULL}, pool64_f16);
        all_ok &= run_decode_case({"ModeB D=64 16p full-mask unrot1", 2, 8, 2, 64, 256, 1024, 4, 32, false, true, 1, 1, S4X_KV_DTYPE_F16, true, false, 6003ULL}, pool64_f16);
        pool64_f16.destroy();
    }

    printf("\n============================================================\n");
    printf("OVERALL CORRECTNESS: %s\n", all_ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    printf("============================================================\n");

    if (do_bench && all_ok) {
        run_benchmarks();
    }

    return all_ok ? 0 : 1;
}
