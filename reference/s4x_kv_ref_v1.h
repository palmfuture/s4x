/*
 * S4X-KV v1 Normative C99 Reference Encoder, Decoder, and Paged Decode Oracle
 * License: Apache-2.0
 */

#ifndef S4X_KV_REF_V1_H
#define S4X_KV_REF_V1_H

#include <stdint.h>
#include "../kernels/s4x_kv_v1_common.h"

#ifdef __cplusplus
extern "C" {
#endif

uint16_t s4x_kv_f32_to_f16(float x);
float    s4x_kv_f16_to_f32(uint16_t h);
uint8_t  s4x_kv_snap_lm4(float xn);

/* Forward & inverse signed Walsh-Hadamard transforms (n in {64, 128}) */
void s4x_kv_rht64_fwd(const float* in, float* out, uint64_t sign_mask);
void s4x_kv_rht64_inv(const float* in, float* out, uint64_t sign_mask);
void s4x_kv_rht128_fwd(const float* in, float* out, uint64_t mask_lo, uint64_t mask_hi);
void s4x_kv_rht128_inv(const float* in, float* out, uint64_t mask_lo, uint64_t mask_hi);

/*
 * Seal one 64-token KV page for a single KV head.
 *   k_in:  [64, head_dim] float32 (row-major: token t, channel d)
 *   v_in:  [64, head_dim] float32 (row-major: token t, channel d)
 *   k_q:   [head_dim, 32] uint8
 *   k_mu:  [head_dim] uint16 (IEEE-754 fp16)
 *   k_rms: [head_dim] uint16 (IEEE-754 fp16)
 *   v_q:   [64, head_dim / 2] uint8
 *   v_rms: [64, head_dim / rot_v] uint16 (IEEE-754 fp16)
 */
int s4x_kv_v1_ref_seal_page64(
    const float* k_in,
    const float* v_in,
    int32_t head_dim,
    uint8_t* k_q,
    uint16_t* k_mu,
    uint16_t* k_rms,
    uint8_t* v_q,
    uint16_t* v_rms
);

/*
 * Recommended +0 B drop-in upgrade (S4X-KV v1 + Refit):
 * Identical wire layout, nibble indices, and decode kernels as s4x_kv_v1_ref_seal_page64,
 * but refits the stored FP16 k_rms / v_rms scales using empirical inner-product preservation:
 *   s_ip = clamp(||x||^2 / <x, c>, 0.95 * rms_raw, 1.08 * rms_raw).
 */
int s4x_kv_v1_ref_seal_page64_refit(
    const float* k_in,
    const float* v_in,
    int32_t head_dim,
    uint8_t* k_q,
    uint16_t* k_mu,
    uint16_t* k_rms,
    uint8_t* v_q,
    uint16_t* v_rms
);

/* Unseal one 64-token KV page back to [64, head_dim] float32 K and V. */
int s4x_kv_v1_ref_unseal_page64(
    const uint8_t* k_q,
    const uint16_t* k_mu,
    const uint16_t* k_rms,
    const uint8_t* v_q,
    const uint16_t* v_rms,
    int32_t head_dim,
    float* k_out,
    float* v_out
);

/*
 * Exact FP64 single-query paged decode attention oracle across:
 *   - num_sealed_pages sealed 64-token pages (via page_ids[0..num_sealed_pages-1])
 *   - optional unquantized extra tokens (sink + recent window: k_tail, v_tail [num_tail_tokens, head_dim])
 * Supports v_skip_unrot (0 = standard output basis, 1 = leave output in V-rotated basis for direct o_proj fusion).
 */
int s4x_kv_v1_ref_paged_decode_head(
    const float* q,               /* [head_dim] */
    const s4x_kv_v1_pool_t* pool,
    int32_t kv_head_idx,
    const int32_t* page_ids,      /* [num_sealed_pages] */
    int32_t num_sealed_pages,
    const float* k_tail,          /* [num_tail_tokens, head_dim] or NULL */
    const float* v_tail,          /* [num_tail_tokens, head_dim] or NULL */
    int32_t num_tail_tokens,
    float sm_scale,
    int32_t v_skip_unrot,
    float* out                    /* [head_dim] */
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_KV_REF_V1_H */
