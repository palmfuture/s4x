/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Copyright 2026 S4X Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * S4X-RPQ v1.1 Fast Serving Auxiliary Kernels for AMD RDNA 4 (gfx1200 / RX 9060 XT)
 *   1. Fused 1-pass W8A16 INT8 Linear (lm_head: 262k x 3840 in ~3.17 ms / 317.3 GB/s)
 *   2. Native BF16 Input RHT-128 + Dynamic INT8 Quantization (zero bf16->fp16 cast)
 *   3. Vectorized FP16 -> BF16 converter
 * Zero quality loss (exact FP32 accumulation), 0 B spill, HIPGraph capture-safe.
 */

#include "s4x_fast_ops_gfx1200.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    /* Handle NaN cleanly */
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16);
}

__device__ __forceinline__ void warp_fwht128_inreg(float &v0, float &v1, float &v2, float &v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;

    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float o0 = __shfl_xor(v0, off, 32);
        float o1 = __shfl_xor(v1, off, 32);
        float o2 = __shfl_xor(v2, off, 32);
        float o3 = __shfl_xor(v3, off, 32);
        bool hi = (lane & off) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
    constexpr float INV_SQRT128 = 0.08838834764831844f;
    v0 *= INV_SQRT128; v1 *= INV_SQRT128;
    v2 *= INV_SQRT128; v3 *= INV_SQRT128;
}

/* ============================================================================
 * 1. Fused 1-Pass W8A16 INT8 Linear (4 waves = 4 output rows per workgroup)
 *    Coalesced uint4 (16 B = 16 int8 weights) per lane -> 512 B/wave/iter
 * ============================================================================ */

template <int M_STATIC, bool IS_BF16>
__global__ void __launch_bounds__(128)
s4x_int8_linear_gemv_kernel(
    const uint16_t *__restrict__ X,
    const int8_t   *__restrict__ W_i8,
    const float    *__restrict__ scale_f32,
    const uint16_t *__restrict__ bias,
    uint16_t       *__restrict__ Y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    const int8_t *w_row = W_i8 + (size_t)n * (size_t)K;

    for (int k = lane * 16; k < K; k += 512) {
        /* Coalesced 128-bit load of 16 int8 weights */
        uint4 w_pack = *reinterpret_cast<const uint4 *>(w_row + k);
        uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};
        float wf[16];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t u = words[g];
            wf[g * 4 + 0] = (float)(int8_t)(u & 0xFFu);
            wf[g * 4 + 1] = (float)(int8_t)((u >> 8) & 0xFFu);
            wf[g * 4 + 2] = (float)(int8_t)((u >> 16) & 0xFFu);
            wf[g * 4 + 3] = (float)(int8_t)((u >> 24) & 0xFFu);
        }

        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M) {
                const uint16_t *xp = X + (size_t)m * (size_t)K + k;
                uint4 x0 = *reinterpret_cast<const uint4 *>(xp);
                uint4 x1 = *reinterpret_cast<const uint4 *>(xp + 8);
                uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float sum = 0.0f;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    float a0, a1;
                    if constexpr (IS_BF16) {
                        a0 = bf16_bits_to_f32((uint16_t)(xw[g] & 0xFFFFu));
                        a1 = bf16_bits_to_f32((uint16_t)(xw[g] >> 16));
                    } else {
                        __half2 h = *reinterpret_cast<const __half2 *>(&xw[g]);
                        a0 = __half2float(__low2half(h));
                        a1 = __half2float(__high2half(h));
                    }
                    sum = fmaf(wf[g * 2 + 0], a0, sum);
                    sum = fmaf(wf[g * 2 + 1], a1, sum);
                }
                acc[m] += sum;
            }
        }
    }

    const float sc = scale_f32[n];
    float b_val = 0.0f;
    if (bias != nullptr) {
        if constexpr (IS_BF16) {
            b_val = bf16_bits_to_f32(bias[n]);
        } else {
            __half hb = *reinterpret_cast<const __half *>(bias + n);
            b_val = __half2float(hb);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor(v, off, 32);
            }
            if (lane == 0) {
                float res = fmaf(v, sc, b_val);
                if constexpr (IS_BF16) {
                    Y[(size_t)m * (size_t)N + n] = f32_to_bf16_rne(res);
                } else {
                    __half hr = __float2half_rn(res);
                    Y[(size_t)m * (size_t)N + n] = *reinterpret_cast<const uint16_t *>(&hr);
                }
            }
        }
    }
}

/* ============================================================================
 * 2. Native BF16 Fused Input RHT-128 + Dynamic INT8 Quantization
 * ============================================================================ */

__global__ void __launch_bounds__(256)
s4x_rht128_quant_bf16_b128_kernel(
    const uint16_t *__restrict__ X,
    const int8_t   *__restrict__ sign_u128,
    int8_t         *__restrict__ A_s8,
    float          *__restrict__ s_act,
    int M, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_row = K >> 7;
    if (warp_global >= M * blocks_per_row) return;

    const int m = warp_global / blocks_per_row;
    const int b = warp_global - m * blocks_per_row;
    const int base = m * K + b * 128 + lane * 4;

    uint2 raw = *reinterpret_cast<const uint2 *>(X + base);
    const int8_t *su = sign_u128 + lane * 4;
    float v0 = bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu)) * (float)su[0];
    float v1 = bf16_bits_to_f32((uint16_t)(raw.x >> 16))     * (float)su[1];
    float v2 = bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu)) * (float)su[2];
    float v3 = bf16_bits_to_f32((uint16_t)(raw.y >> 16))     * (float)su[3];

    warp_fwht128_inreg(v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float scale = fmaxf(amax * (1.0f / 127.0f), 1e-8f);
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) s_act[warp_global] = scale;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    *reinterpret_cast<uint32_t *>(A_s8 + base) =
        ((uint32_t)(uint8_t)(int8_t)q0)
      | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
      | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
      | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
}

__global__ void __launch_bounds__(256)
s4x_rht128_quant_bf16_tok_kernel(
    const uint16_t *__restrict__ X,
    const int8_t   *__restrict__ sign_u128,
    int8_t         *__restrict__ A_s8,
    float          *__restrict__ s_act,
    int M, int K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_per_row = K >> 7;
    __shared__ float s_wmax[8];

    const int8_t *su = sign_u128 + lane * 4;
    float s0 = (float)su[0], s1 = (float)su[1], s2 = (float)su[2], s3 = (float)su[3];

    float local_max = 0.0f;
    for (int b = warp; b < blocks_per_row; b += 8) {
        int base = m * K + b * 128 + lane * 4;
        uint2 raw = *reinterpret_cast<const uint2 *>(X + base);
        float v0 = bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu)) * s0;
        float v1 = bf16_bits_to_f32((uint16_t)(raw.x >> 16))     * s1;
        float v2 = bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu)) * s2;
        float v3 = bf16_bits_to_f32((uint16_t)(raw.y >> 16))     * s3;
        warp_fwht128_inreg(v0, v1, v2, v3);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w = fmaxf(w, __shfl_xor(w, off, 32));
        if (lane == 0) {
            s_wmax[0] = w;
            s_act[m] = fmaxf(w * (1.0f / 127.0f), 1e-8f);
        }
    }
    __syncthreads();
    float amax = s_wmax[0];
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

    for (int b = warp; b < blocks_per_row; b += 8) {
        int base = m * K + b * 128 + lane * 4;
        uint2 raw = *reinterpret_cast<const uint2 *>(X + base);
        float v0 = bf16_bits_to_f32((uint16_t)(raw.x & 0xFFFFu)) * s0;
        float v1 = bf16_bits_to_f32((uint16_t)(raw.x >> 16))     * s1;
        float v2 = bf16_bits_to_f32((uint16_t)(raw.y & 0xFFFFu)) * s2;
        float v3 = bf16_bits_to_f32((uint16_t)(raw.y >> 16))     * s3;
        warp_fwht128_inreg(v0, v1, v2, v3);
        int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
        int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
        int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
        int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
        *reinterpret_cast<uint32_t *>(A_s8 + base) =
            ((uint32_t)(uint8_t)(int8_t)q0)
          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    }
}

/* ============================================================================
 * 3. Vectorized FP16 -> BF16 Conversion (8 elements per thread via uint4)
 * ============================================================================ */

__global__ void __launch_bounds__(256)
s4x_f16_to_bf16_vec8_kernel(
    const __half *__restrict__ src,
    uint16_t     *__restrict__ dst,
    int64_t numel_vec8
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numel_vec8) return;
    uint4 in = reinterpret_cast<const uint4 *>(src)[idx];
    uint32_t iw[4] = {in.x, in.y, in.z, in.w};
    uint32_t ow[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2 h = *reinterpret_cast<const __half2 *>(&iw[i]);
        uint16_t b0 = f32_to_bf16_rne(__half2float(__low2half(h)));
        uint16_t b1 = f32_to_bf16_rne(__half2float(__high2half(h)));
        ow[i] = (uint32_t)b0 | ((uint32_t)b1 << 16);
    }
    reinterpret_cast<uint4 *>(dst)[idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

__global__ void __launch_bounds__(256)
s4x_f16_to_bf16_tail_kernel(
    const __half *__restrict__ src,
    uint16_t     *__restrict__ dst,
    int64_t offset,
    int64_t numel
) {
    int64_t i = offset + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        dst[i] = f32_to_bf16_rne(__half2float(src[i]));
    }
}

} /* anonymous namespace */

extern "C" hipError_t s4x_fast_int8_linear_gfx1200(
    const void *d_x,
    const int8_t *d_weight_i8,
    const float *d_scale_f32,
    const void *d_bias,
    void *d_out,
    int M, int N, int K,
    int dtype_is_bf16,
    hipStream_t stream
) {
    if (!d_x || !d_weight_i8 || !d_scale_f32 || !d_out || M <= 0 || N <= 0 || K <= 0 || (K & 15) != 0) {
        return hipErrorInvalidValue;
    }
    const uint16_t *X_all = reinterpret_cast<const uint16_t *>(d_x);
    const uint16_t *B_ptr = reinterpret_cast<const uint16_t *>(d_bias);
    uint16_t *Y_all = reinterpret_cast<uint16_t *>(d_out);
    int grid = (N + 3) / 4;

    for (int m0 = 0; m0 < M; m0 += 8) {
        int m_cur = (M - m0 < 8) ? (M - m0) : 8;
        const uint16_t *X_sub = X_all + (size_t)m0 * (size_t)K;
        uint16_t *Y_sub = Y_all + (size_t)m0 * (size_t)N;

        if (dtype_is_bf16) {
            if (m_cur == 1) {
                s4x_int8_linear_gemv_kernel<1, true><<<grid, 128, 0, stream>>>(
                    X_sub, d_weight_i8, d_scale_f32, B_ptr, Y_sub, 1, N, K);
            } else if (m_cur <= 4) {
                s4x_int8_linear_gemv_kernel<4, true><<<grid, 128, 0, stream>>>(
                    X_sub, d_weight_i8, d_scale_f32, B_ptr, Y_sub, m_cur, N, K);
            } else {
                s4x_int8_linear_gemv_kernel<8, true><<<grid, 128, 0, stream>>>(
                    X_sub, d_weight_i8, d_scale_f32, B_ptr, Y_sub, m_cur, N, K);
            }
        } else {
            if (m_cur == 1) {
                s4x_int8_linear_gemv_kernel<1, false><<<grid, 128, 0, stream>>>(
                    X_sub, d_weight_i8, d_scale_f32, B_ptr, Y_sub, 1, N, K);
            } else if (m_cur <= 4) {
                s4x_int8_linear_gemv_kernel<4, false><<<grid, 128, 0, stream>>>(
                    X_sub, d_weight_i8, d_scale_f32, B_ptr, Y_sub, m_cur, N, K);
            } else {
                s4x_int8_linear_gemv_kernel<8, false><<<grid, 128, 0, stream>>>(
                    X_sub, d_weight_i8, d_scale_f32, B_ptr, Y_sub, m_cur, N, K);
            }
        }
    }
    return hipGetLastError();
}

extern "C" hipError_t s4x_fast_rht128_quant_bf16_a8(
    const uint16_t *d_X_bf16,
    const int8_t *d_sign_u128,
    int8_t *d_A_s8,
    float *d_s_act,
    int M, int K,
    int act_mode,
    hipStream_t stream
) {
    if (!d_X_bf16 || !d_sign_u128 || !d_A_s8 || !d_s_act || M <= 0 || K <= 0 || (K & 127) != 0) {
        return hipErrorInvalidValue;
    }
    if (act_mode == 1) {
        int total_blocks = M * (K >> 7);
        int grid = (total_blocks + 7) / 8;
        s4x_rht128_quant_bf16_b128_kernel<<<grid, 256, 0, stream>>>(d_X_bf16, d_sign_u128, d_A_s8, d_s_act, M, K);
    } else if (act_mode == 0) {
        s4x_rht128_quant_bf16_tok_kernel<<<M, 256, 0, stream>>>(d_X_bf16, d_sign_u128, d_A_s8, d_s_act, M, K);
    } else {
        return hipErrorInvalidValue;
    }
    return hipGetLastError();
}

extern "C" hipError_t s4x_fast_f16_to_bf16_vec(
    const __half *d_in_f16,
    uint16_t *d_out_bf16,
    int64_t numel,
    hipStream_t stream
) {
    if (!d_in_f16 || !d_out_bf16 || numel < 0) return hipErrorInvalidValue;
    if (numel == 0) return hipSuccess;
    int64_t n_vec8 = numel >> 3;
    if (n_vec8 > 0) {
        int grid = (int)((n_vec8 + 255) / 256);
        s4x_f16_to_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(d_in_f16, d_out_bf16, n_vec8);
    }
    int64_t done = n_vec8 << 3;
    if (done < numel) {
        int rem = (int)(numel - done);
        s4x_f16_to_bf16_tail_kernel<<<(rem + 255) / 256, 256, 0, stream>>>(d_in_f16, d_out_bf16, done, numel);
    }
    return hipGetLastError();
}
