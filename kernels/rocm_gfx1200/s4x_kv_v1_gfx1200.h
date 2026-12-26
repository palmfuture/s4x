/*
 * S4X-KV v1 ROCm HIP Kernel Header for AMD RDNA 4 (gfx1200 / RX 9060 XT)
 * License: Apache-2.0
 *
 * Clean-room, Wave32-native implementation of S4X-KV v1:
 *   - s4x_kv_v1_gfx1200_seal_page64:   Bit-exact page-64 K/V encoder (FP16 / BF16)
 *   - s4x_kv_v1_gfx1200_paged_decode:  GQA Split-K FlashDecoding with R64^T linearity
 *                                      factorization (1 FWHT-64 per page) and single
 *                                      end-of-decode R_v^T unrotation (or skip when
 *                                      v_skip_unrot == 1).
 */

#ifndef S4X_KV_V1_GFX1200_H
#define S4X_KV_V1_GFX1200_H

#include "s4x_kv_v1_common.h"
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Seal `num_seal_pages` completed 64-token KV pages into an S4X-KV v1 pool.
 *
 * Input layout:
 *   d_k_in:         [num_seal_pages, pool->num_kv_heads, 64, pool->head_dim] (FP16 or BF16)
 *   d_v_in:         [num_seal_pages, pool->num_kv_heads, 64, pool->head_dim] (FP16 or BF16)
 *   d_dst_page_ids: [num_seal_pages] int32 destination page IDs in `pool`
 *                   (nullable: when NULL, writes sequentially to pages 0..num_seal_pages-1)
 *
 * Supported head_dim: 64, 128, 256, 512.
 * Returns hipErrorInvalidValue on invalid arguments.
 */
hipError_t s4x_kv_v1_gfx1200_seal_page64(
    const void *d_k_in,
    const void *d_v_in,
    const int32_t *d_dst_page_ids,
    const s4x_kv_v1_pool_t *pool,
    int32_t num_seal_pages,
    s4x_kv_v1_dtype_t dtype,
    hipStream_t stream
);

/*
 * Query workspace size (in bytes) needed by s4x_kv_v1_gfx1200_paged_decode
 * for full Split-K FlashDecoding parallelism across all 32 CUs on gfx1200.
 * Returns 0 on invalid arguments or when Split-K is not required.
 */
size_t s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t max_pages_per_seq
);

/*
 * GQA Paged Decode Attention over S4X-KV v1 sealed 64-token pages + optional
 * unquantized FP16/BF16 tail tokens (sink + recent window).
 *
 * Tensor layouts:
 *   d_q:                [batch_size, num_q_heads, head_dim] (FP16 or BF16)
 *   d_block_tables:     [batch_size, max_pages_per_seq] int32 (nullable iff max_pages_per_seq == 0)
 *   d_num_sealed_pages: [batch_size] int32 (nullable iff max_pages_per_seq == 0)
 *   d_k_tail:           [batch_size, num_kv_heads, max_tail_tokens, head_dim] (nullable iff max_tail_tokens == 0)
 *   d_v_tail:           [batch_size, num_kv_heads, max_tail_tokens, head_dim] (nullable iff max_tail_tokens == 0)
 *   d_num_tail_tokens:  [batch_size] int32 (nullable iff max_tail_tokens == 0)
 *   d_out:              [batch_size, num_q_heads, head_dim] (FP16 or BF16)
 *   d_workspace:        optional scratch buffer sized via workspace_bytes();
 *                       when NULL (with workspace_bytes == 0), executes single-split path.
 *
 * Parameters:
 *   head_dim:     64, 128, 256, or 512 (must match pool->head_dim)
 *   sm_scale:     positive finite softmax scale (typically 1 / sqrt(head_dim))
 *   v_skip_unrot: 0 = unrotate V output once into standard basis;
 *                 1 = leave output in V-rotated basis for fused downstream projection.
 *   dtype:        S4X_KV_DTYPE_F16 or S4X_KV_DTYPE_BF16
 *
 * Returns hipErrorInvalidValue on invalid arguments.
 */
hipError_t s4x_kv_v1_gfx1200_paged_decode(
    const void *d_q,
    const s4x_kv_v1_pool_t *pool,
    const int32_t *d_block_tables,
    int32_t max_pages_per_seq,
    const int32_t *d_num_sealed_pages,
    const void *d_k_tail,
    const void *d_v_tail,
    int32_t max_tail_tokens,
    const int32_t *d_num_tail_tokens,
    void *d_out,
    int32_t batch_size,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float sm_scale,
    int32_t v_skip_unrot,
    s4x_kv_v1_dtype_t dtype,
    void *d_workspace,
    size_t workspace_bytes,
    hipStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_KV_V1_GFX1200_H */
