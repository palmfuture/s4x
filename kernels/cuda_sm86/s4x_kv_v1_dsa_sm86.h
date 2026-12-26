/*
 * S4X-KV v1 Dynamic Sparse Attention (DSA) CUDA Kernels Header for NVIDIA Ampere (sm_86)
 * License: Apache-2.0
 *
 * Pure C-ABI descriptor API over the normative S4X-KV v1 paged memory pool
 * (4.3125 bpw core = 276 B/token/layer at D=256, H_kv=1).
 *
 * Supports two sparse attention modes:
 *   Mode A (Token-Level Sparse DSA):
 *     Consumes arbitrary scattered logical token IDs topk_token_ids[batch, max_topk]
 *     (up to 1M+ logical tokens / 16,384+ pages), deduplicates physical pages and
 *     builds 64-bit slot masks on GPU (100% CUDA Graph safe), and automatically
 *     routes tokens in [0, num_sink_tokens) and [num_sink_tokens + 64*n_sealed, ...)
 *     into the unquantized FP16/BF16 tail buffer.
 *   Mode B (Pre-Masked Page-Sparse / QSA):
 *     Consumes pre-built sparse_page_ids[batch, max_touched_pages] and optional
 *     sparse_slot_masks[batch, max_touched_pages] (NULL defaults to ~0ULL full pages).
 *
 * Key algorithmic properties:
 *   - R64^T linearity factorization for K dot products (1 FWHT-64 per touched page)
 *   - Exact masked online softmax (-inf on unselected bits)
 *   - Sparse V DRAM skipping: loads v_q / v_rms ONLY for set bits in slot_mask
 *   - MQA/GQA head-group sharing (single DRAM pass per touched page across heads)
 *   - Balanced Split-KV parallelism across SMs + FP32 log-sum-exp combine
 *   - Optional V unrotation skip (v_skip_unrot=1) for direct o_proj fusion
 */

#ifndef S4X_KV_V1_DSA_SM86_H
#define S4X_KV_V1_DSA_SM86_H

#if defined(__has_include)
#  if __has_include("s4x_kv_v1_common.h")
#    include "s4x_kv_v1_common.h"
#  else
#    include "../s4x_kv_v1_common.h"
#  endif
#else
#  include "s4x_kv_v1_common.h"
#endif

#include "s4x_kv_v1_sm86.h"

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define S4X_KV_V1_DSA_MAX_TOPK_SUPPORTED 8192

/*
 * Descriptor for S4X-KV v1 Dynamic Sparse Attention (DSA) decode.
 * Zero-initialize unused fields (e.g., memset(&desc, 0, sizeof(desc))).
 */
typedef struct {
    /* Query & Output tensors */
    const void*             q;                  /* [batch_size, num_q_heads, head_dim] fp16 or bf16 */
    void*                   out;                /* [batch_size, num_q_heads, head_dim] fp16 or bf16 */

    /* Normative S4X-KV v1 paged memory pool */
    const s4x_kv_v1_pool_t* pool;

    /* Mode A: Token-Level Sparse DSA (active when topk_token_ids != NULL) */
    const int32_t*          topk_token_ids;     /* [batch_size, max_topk] logical token positions (-1 padded) */
    const int32_t*          num_topk;           /* [batch_size] active top-k count (NULL => max_topk) */
    int32_t                 max_topk;           /* stride of topk_token_ids (0..8192) */
    const int32_t*          block_tables;       /* [batch_size, max_pages] logical->physical page IDs */
    const int32_t*          num_sealed_pages;   /* [batch_size] active sealed page count per batch item */
    int32_t                 max_pages;          /* stride of block_tables (>= 0) */
    int32_t                 num_sink_tokens;    /* count of unquantized sink tokens at logical [0, num_sink_tokens) */

    /* Mode B: Pre-Masked Page-Sparse / QSA (active when topk_token_ids == NULL) */
    const int32_t*          sparse_page_ids;    /* [batch_size, max_touched_pages] physical page IDs */
    const uint64_t*         sparse_slot_masks;  /* [batch_size, max_touched_pages] 64-bit masks (NULL => ~0ULL) */
    const int32_t*          num_touched_pages;  /* [batch_size] active touched page count (NULL => max_touched_pages) */
    int32_t                 max_touched_pages;  /* stride / max unique pages per batch item */

    /* Optional Unquantized FP16/BF16 Tail (sink tokens followed by recent window tokens) */
    const void*             k_tail;             /* [batch_size, max_tail, num_kv_heads, head_dim] or NULL */
    const void*             v_tail;             /* [batch_size, max_tail, num_kv_heads, head_dim] or NULL */
    const int32_t*          num_tail_tokens;    /* [batch_size] valid tail tokens in k_tail / v_tail */
    int32_t                 max_tail;           /* stride of k_tail / v_tail (>= 0) */
    const int32_t*          tail_slot_ids;      /* Mode B optional [batch_size, max_tail_selected] selected tail slots */
    const int32_t*          num_tail_selected;  /* Mode B optional [batch_size] selected tail slot counts */
    int32_t                 max_tail_selected;  /* Mode B stride of tail_slot_ids (0 => attend all num_tail_tokens) */
    int32_t                 attend_all_tail;    /* Mode A: 0 = only tail slots in topk_token_ids; 1 = all num_tail_tokens */

    /* Problem Dimensions & Options */
    int32_t                 batch_size;
    int32_t                 num_q_heads;
    float                   sm_scale;           /* typically 1.0f / sqrtf((float)head_dim) */
    int32_t                 v_skip_unrot;       /* 0 = standard output basis, 1 = leave in V-rotated basis */
    s4x_kv_v1_dtype_t       dtype;

    /* Workspace & Split-KV Control */
    void*                   workspace;          /* device scratch (Mode A mask buffers + Split-KV partials) */
    size_t                  workspace_bytes;    /* size of workspace in bytes */
    int32_t                 force_num_splits;   /* 0 = automatic adaptive Split-KV, 1 = force single-pass */
} s4x_kv_v1_sm86_dsa_desc_t;

/*
 * Recommended adaptive Split-KV split count for sm_86 DSA decode.
 * Pure host calculation (CUDA Graph capture safe).
 */
int32_t s4x_kv_v1_sm86_dsa_num_splits(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_touched_pages
);

/*
 * Required device workspace size in bytes for s4x_kv_v1_sm86_dsa_sparse_decode.
 * Covers both Mode A mask-builder scratch (when max_topk > 0) and Split-KV partials.
 * Pass max_topk = 0 in Mode B to size only Split-KV buffers.
 */
size_t s4x_kv_v1_sm86_dsa_workspace_bytes(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_topk,
    int32_t max_touched_pages
);

/*
 * Build deduplicated physical page IDs, 64-bit slot masks, and unquantized tail
 * slot indices from arbitrary scattered logical topk_token_ids on GPU.
 *
 *   - 100% CUDA Graph safe (zero host sync, zero dynamic allocation)
 *   - Bit-for-bit deterministic (ascending logical page & tail slot order)
 *   - Safely ignores negative (-1) padded entries and deduplicates repeated indices
 *   - Routes logical pos < num_sink_tokens -> tail_slot = pos
 *   - Routes logical pos in [num_sink_tokens, num_sink_tokens + 64 * num_sealed_pages[b])
 *     -> (block_tables[b, (pos - S) >> 6], 1ULL << ((pos - S) & 63))
 *   - Routes logical pos >= num_sink_tokens + 64 * num_sealed_pages[b]
 *     -> tail_slot = pos - 64 * num_sealed_pages[b]
 */
cudaError_t s4x_kv_v1_sm86_dsa_build_masks(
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
);

/*
 * Execute S4X-KV v1 Dynamic Sparse Attention (DSA) decode on sm_86.
 * Supports head_dim in {64, 128, 256}, FP16 & BF16 I/O, Mode A & Mode B,
 * optional unquantized tail, v_skip_unrot in {0, 1}, and CUDA Graph capture.
 */
cudaError_t s4x_kv_v1_sm86_dsa_sparse_decode(
    const s4x_kv_v1_sm86_dsa_desc_t* desc,
    cudaStream_t                     stream
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_KV_V1_DSA_SM86_H */
