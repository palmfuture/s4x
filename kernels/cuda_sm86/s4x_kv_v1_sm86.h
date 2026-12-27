/*
 * S4X-KV v1 CUDA Kernels Header for NVIDIA Ampere (sm_86)
 * License: Apache-2.0
 *
 * Exports:
 *   1. Clean C-ABI host launchers:
 *      - s4x_kv_v1_sm86_seal_page64(...)
 *      - s4x_kv_v1_sm86_seal_page64_refit(...)  [recommended +0 B empirical IP scale refit]
 *      - s4x_kv_v1_sm86_decode_num_splits(...)
 *      - s4x_kv_v1_sm86_decode_workspace_bytes(...)
 *      - s4x_kv_v1_sm86_paged_decode(...)
 *   2. Unmangled extern "C" __global__ PTX entrypoints (in s4x_kv_v1_sm86.cu)
 *      for direct CUDA Driver API launch (cuModuleGetFunction / cuLaunchKernel):
 *      - s4x_kv_v1_seal_page64_f16 / s4x_kv_v1_seal_page64_refit_f16
 *      - s4x_kv_v1_seal_page64_bf16 / s4x_kv_v1_seal_page64_refit_bf16
 *      - s4x_kv_v1_paged_decode_f16
 *      - s4x_kv_v1_paged_decode_bf16
 *      - s4x_kv_v1_paged_decode_reduce_f16
 *      - s4x_kv_v1_paged_decode_reduce_bf16
 */

#ifndef S4X_KV_V1_SM86_H
#define S4X_KV_V1_SM86_H

#include "../s4x_kv_v1_common.h"
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Seal a batch of 64-token KV pages into an S4X-KV v1 paged pool.
 *
 *   k_in:           [num_seal_pages, num_kv_heads, 64, head_dim] fp16 or bf16
 *   v_in:           [num_seal_pages, num_kv_heads, 64, head_dim] fp16 or bf16
 *   page_ids:       [num_seal_pages] int32 physical page indices in pool
 *   num_seal_pages: number of 64-token pages to seal (>= 0)
 *   pool:           target S4X-KV v1 paged memory pool descriptor
 *   dtype:          S4X_KV_DTYPE_F16 or S4X_KV_DTYPE_BF16
 *   stream:         CUDA stream
 */
cudaError_t s4x_kv_v1_sm86_seal_page64(
    const void*             k_in,
    const void*             v_in,
    const int32_t*          page_ids,
    int32_t                 num_seal_pages,
    const s4x_kv_v1_pool_t* pool,
    s4x_kv_v1_dtype_t       dtype,
    cudaStream_t            stream
);

/*
 * Recommended +0 B drop-in seal (S4X-KV v1 + Refit):
 * Identical wire format and decode kernels as s4x_kv_v1_sm86_seal_page64,
 * with empirical inner-product scale refit folded into FP16 k_rms / v_rms.
 */
cudaError_t s4x_kv_v1_sm86_seal_page64_refit(
    const void*             k_in,
    const void*             v_in,
    const int32_t*          page_ids,
    int32_t                 num_seal_pages,
    const s4x_kv_v1_pool_t* pool,
    s4x_kv_v1_dtype_t       dtype,
    cudaStream_t            stream
);

/*
 * Recommended Split-KV split count and workspace size (bytes) for paged decode.
 * Determined purely from host shape arguments (CUDA Graph capture safe).
 */
int32_t s4x_kv_v1_sm86_decode_num_splits(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_pages
);

size_t s4x_kv_v1_sm86_decode_workspace_bytes(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t max_pages
);

/*
 * GQA Paged Decode Attention over S4X-KV v1 sealed 64-token pages + optional
 * unquantized FP16/BF16 tail tokens (e.g., 4 attention sinks + 128 recent window).
 *
 * Uses R64^T linearity factorization (1 FWHT-64 per page, not D FWHT-64s),
 * online FlashDecoding softmax, Split-KV parallelism across SMs, and single
 * end-of-attention V unrotation (or skipped when v_skip_unrot == 1).
 *
 *   q:                [batch_size, num_q_heads, head_dim] fp16 or bf16
 *   pool:             S4X-KV v1 paged pool descriptor
 *   block_tables:     [batch_size, max_pages] int32 page IDs (nullable if max_pages == 0)
 *   num_sealed_pages: [batch_size] int32 active sealed page counts (nullable if max_pages == 0)
 *   max_pages:        block_tables stride along page axis (>= 0)
 *   k_tail:           optional [batch_size, max_tail, num_kv_heads, head_dim] fp16 or bf16
 *   v_tail:           optional [batch_size, max_tail, num_kv_heads, head_dim] fp16 or bf16
 *   num_tail_tokens:  optional [batch_size] int32 active tail token counts
 *   max_tail:         tail buffer stride along token axis (>= 0)
 *   batch_size:       number of decode sequences (> 0)
 *   num_q_heads:      number of query heads (> 0, multiple of pool->num_kv_heads)
 *   sm_scale:         softmax scale (typically 1 / sqrt(head_dim))
 *   v_skip_unrot:     0 = standard output basis, 1 = leave output in V-rotated basis
 *   dtype:            S4X_KV_DTYPE_F16 or S4X_KV_DTYPE_BF16
 *   out:              [batch_size, num_q_heads, head_dim] fp16 or bf16
 *   workspace:        optional device workspace for Split-KV (NULL => single-pass decode)
 *   workspace_bytes:  size of workspace in bytes
 *   stream:           CUDA stream
 */
cudaError_t s4x_kv_v1_sm86_paged_decode(
    const void*             q,
    const s4x_kv_v1_pool_t* pool,
    const int32_t*          block_tables,
    const int32_t*          num_sealed_pages,
    int32_t                 max_pages,
    const void*             k_tail,
    const void*             v_tail,
    const int32_t*          num_tail_tokens,
    int32_t                 max_tail,
    int32_t                 batch_size,
    int32_t                 num_q_heads,
    float                   sm_scale,
    int32_t                 v_skip_unrot,
    s4x_kv_v1_dtype_t       dtype,
    void*                   out,
    void*                   workspace,
    size_t                  workspace_bytes,
    cudaStream_t            stream
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_KV_V1_SM86_H */
