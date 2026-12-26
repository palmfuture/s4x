#ifndef S4X_FAST_OPS_SM86_H
#define S4X_FAST_OPS_SM86_H

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fused 1-pass W8A16 Linear (lm_head / int8_per_row) on CUDA sm_86:
 *   out[m, n] = (sum_k x[m, k] * (float)weight_i8[n, k]) * scale_f32[n] + bias[n]
 * dtype_is_bf16: 1 for bfloat16 x/bias/out, 0 for float16 x/bias/out.
 * Requires K % 16 == 0.
 */
cudaError_t s4x_fast_int8_linear_sm86(
    const void *d_x,
    const int8_t *d_weight_i8,
    const float *d_scale_f32,
    const void *d_bias,
    void *d_out,
    int M, int N, int K,
    int dtype_is_bf16,
    cudaStream_t stream
);

/* Native BF16 Fused Input RHT-128 + Dynamic INT8 Quantization (zero bf16->fp16 cast).
 * act_mode: 0 = a8_tok, 1 = a8_b128. Requires K % 128 == 0.
 */
cudaError_t s4x_fast_rht128_quant_bf16_a8_sm86(
    const uint16_t *d_X_bf16,
    const int8_t *d_sign_u128,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    int act_mode,
    cudaStream_t stream
);

/* Vectorized FP16 -> BF16 conversion (8 elements per thread, round-to-nearest-even). */
cudaError_t s4x_fast_f16_to_bf16_vec_sm86(
    const half *d_in_f16,
    uint16_t *d_out_bf16,
    int64_t numel,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif /* S4X_FAST_OPS_SM86_H */
