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
 * S4X-RPQ v1.1 PyTorch Custom Op Extension for AMD RDNA 4 (gfx1200 / RX 9060 XT)
 * Registers:
 *   - torch.ops.s4x.linear_v1p1  (native BF16/FP16, static HIPGraph-safe scratch, SymInt Meta)
 *   - torch.ops.s4x.int8_linear  (fused 1-pass W8A16 lm_head, native BF16/FP16, SymInt Meta)
 * Clean-Room 100%, Zero Spec Change vs FORMAT_v1p1.md.
 */

#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "s4x_gemm_v1p1_gfx1200.h"
#include "s4x_fast_ops_gfx1200.h"

namespace {

std::mutex g_dev_mu;
std::unordered_map<int, s4x_v1p1_gfx1200_tables_t> g_device_tables;

/* Fixed-address per-device scratch arena (pre-allocated once, HIPGraph capture-safe) */
struct DeviceScratch {
    int8_t  *d_a_s8   = nullptr;
    size_t   cap_a_s8 = 0;         /* bytes (default 32 MiB = 2048 * 16384) */
    float   *d_s_act  = nullptr;
    size_t   cap_s_act = 0;        /* floats (default 262144 = 1 MiB) */
    __half  *d_y_f16  = nullptr;
    size_t   cap_y_f16 = 0;        /* halfs (default 33554432 = 64 MiB) */
    float   *d_ws_f32 = nullptr;
    size_t   cap_ws_f32 = 0;       /* floats (default 2097152 = 8 MiB) */
};
std::unordered_map<int, DeviceScratch> g_device_scratch;

const s4x_v1p1_gfx1200_tables_t *get_tables_for_device(int dev_idx) {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    auto it = g_device_tables.find(dev_idx);
    if (it != g_device_tables.end()) {
        return &it->second;
    }
    s4x_v1p1_gfx1200_tables_t tbls{};
    hipError_t err = s4x_v1p1_gfx1200_init_tables(&tbls);
    TORCH_CHECK(err == hipSuccess, "s4x_v1p1_gfx1200_init_tables failed: ", hipGetErrorString(err));
    auto res = g_device_tables.emplace(dev_idx, tbls);
    return &res.first->second;
}

const DeviceScratch *get_scratch_for_device(int dev_idx) {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    auto it = g_device_scratch.find(dev_idx);
    if (it != g_device_scratch.end()) {
        return &it->second;
    }
    DeviceScratch sc{};
    sc.cap_a_s8   = 32ull * 1024ull * 1024ull;  /* 32 MiB */
    sc.cap_s_act  = 256ull * 1024ull;           /* 1 MiB */
    sc.cap_y_f16  = 32ull * 1024ull * 1024ull;  /* 64 MiB */
    sc.cap_ws_f32 = 2ull * 1024ull * 1024ull;   /* 8 MiB (covers sk=8, M=8, N=32768) */
    TORCH_CHECK(hipMalloc(&sc.d_a_s8,   sc.cap_a_s8)                    == hipSuccess, "hipMalloc a_s8 failed");
    TORCH_CHECK(hipMalloc(&sc.d_s_act,  sc.cap_s_act * sizeof(float))   == hipSuccess, "hipMalloc s_act failed");
    TORCH_CHECK(hipMalloc(&sc.d_y_f16,  sc.cap_y_f16 * sizeof(__half))  == hipSuccess, "hipMalloc y_f16 failed");
    TORCH_CHECK(hipMalloc(&sc.d_ws_f32, sc.cap_ws_f32 * sizeof(float))  == hipSuccess, "hipMalloc ws_f32 failed");
    auto res = g_device_scratch.emplace(dev_idx, sc);
    return &res.first->second;
}

static inline int expected_strip_bytes(int rate) {
    switch (rate) {
        case S4X_V1P1_RATE_2P5: return 320;
        case S4X_V1P1_RATE_3P0: return 384;
        case S4X_V1P1_RATE_3P5: return 448;
        case S4X_V1P1_RATE_4P0: return 512;
        default: return -1;
    }
}

torch::Tensor s4x_linear_v1p1_cuda(
    const torch::Tensor &x,
    const torch::Tensor &q_data,
    const torch::Tensor &s_row_eff,
    const torch::Tensor &sign_u128,
    const c10::optional<torch::Tensor> &sign_v128_opt,
    const c10::optional<torch::Tensor> &bias_opt,
    int64_t rate_i64,
    int64_t act_mode_i64,
    int64_t force_mode_i64,
    int64_t split_k_i64
) {
    TORCH_CHECK(x.is_cuda(), "s4x::linear_v1p1 expects GPU tensor x");
    TORCH_CHECK(q_data.is_cuda() && q_data.scalar_type() == torch::kUInt8,
                "s4x::linear_v1p1 expects uint8 GPU tensor q_data");
    TORCH_CHECK(s_row_eff.is_cuda() && s_row_eff.scalar_type() == torch::kFloat32,
                "s4x::linear_v1p1 expects float32 GPU tensor s_row_eff");
    TORCH_CHECK(sign_u128.is_cuda() && sign_u128.scalar_type() == torch::kInt8 && sign_u128.numel() == 128,
                "s4x::linear_v1p1 expects int8[128] GPU tensor sign_u128");
    TORCH_CHECK(q_data.dim() == 3, "q_data must be [N/16, K/64, STRIP_BYTES]");

    const int rate = static_cast<int>(rate_i64);
    const int exp_sb = expected_strip_bytes(rate);
    TORCH_CHECK(exp_sb > 0, "Invalid S4X-RPQ v1.1 rate enum: ", rate);

    const int64_t N = q_data.size(0) * 16;
    const int64_t K = q_data.size(1) * 64;
    TORCH_CHECK(q_data.size(2) == exp_sb, "q_data strip_bytes mismatch");
    TORCH_CHECK(K % 128 == 0, "K must be divisible by 128 for RHT-128, got ", K);
    TORCH_CHECK(N % 128 == 0 || !sign_v128_opt.has_value(),
                "N must be divisible by 128 when output RHT-128 is enabled, got ", N);
    TORCH_CHECK(s_row_eff.numel() == N, "s_row_eff length mismatch");
    TORCH_CHECK(x.size(-1) == K, "x last dim != K");

    const auto orig_dtype = x.scalar_type();
    const bool is_bf16 = (orig_dtype == torch::kBFloat16);
    TORCH_CHECK(orig_dtype == torch::kFloat16 || is_bf16,
                "s4x::linear_v1p1 expects float16 or bfloat16 activation x");

    std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end());
    out_shape.back() = N;

    const int64_t M = x.numel() / K;
    if (M == 0) {
        return torch::empty(out_shape, x.options());
    }

    c10::DeviceGuard device_guard(x.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    const int dev_idx = x.get_device();
    const s4x_v1p1_gfx1200_tables_t *tbls = get_tables_for_device(dev_idx);
    const DeviceScratch *sc = get_scratch_for_device(dev_idx);

    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor q_c = q_data.is_contiguous() ? q_data : q_data.contiguous();
    torch::Tensor s_c = s_row_eff.is_contiguous() ? s_row_eff : s_row_eff.contiguous();
    torch::Tensor su_c = sign_u128.is_contiguous() ? sign_u128 : sign_u128.contiguous();

    const int8_t *d_sign_v128 = nullptr;
    torch::Tensor sv_c;
    if (sign_v128_opt.has_value() && sign_v128_opt->defined()) {
        TORCH_CHECK(sign_v128_opt->is_cuda() && sign_v128_opt->scalar_type() == torch::kInt8 && sign_v128_opt->numel() == 128,
                    "sign_v128 must be int8[128] GPU tensor");
        sv_c = sign_v128_opt->is_contiguous() ? *sign_v128_opt : sign_v128_opt->contiguous();
        d_sign_v128 = sv_c.data_ptr<int8_t>();
    }

    const __half *d_bias = nullptr;
    torch::Tensor bias_f16;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->numel() == N, "bias must have N elements on GPU");
        bias_f16 = (bias_opt->scalar_type() == torch::kFloat16)
            ? (bias_opt->is_contiguous() ? *bias_opt : bias_opt->contiguous())
            : bias_opt->to(torch::kFloat16).contiguous();
        d_bias = reinterpret_cast<const __half *>(bias_f16.data_ptr<at::Half>());
    }

    const auto act_mode = static_cast<s4x_v1p1_act_mode_t>(act_mode_i64);
    const size_t need_a = (size_t)M * (size_t)K;
    const size_t need_s = (act_mode == S4X_V1P1_ACT_TOK) ? (size_t)M : (size_t)M * (size_t)(K / 128);

    torch::Tensor a_fallback, s_fallback;
    int8_t *d_A_s8 = nullptr;
    float  *d_s_act = nullptr;
    if (need_a <= sc->cap_a_s8) {
        d_A_s8 = sc->d_a_s8;
    } else {
        a_fallback = torch::empty({(int64_t)need_a}, x.options().dtype(torch::kInt8));
        d_A_s8 = a_fallback.data_ptr<int8_t>();
    }
    if (need_s <= sc->cap_s_act) {
        d_s_act = sc->d_s_act;
    } else {
        s_fallback = torch::empty({(int64_t)need_s}, x.options().dtype(torch::kFloat32));
        d_s_act = s_fallback.data_ptr<float>();
    }

    hipError_t err;
    if (is_bf16) {
        err = s4x_fast_rht128_quant_bf16_a8(
            reinterpret_cast<const uint16_t *>(x_c.data_ptr<at::BFloat16>()),
            su_c.data_ptr<int8_t>(),
            d_A_s8,
            d_s_act,
            static_cast<int>(M),
            static_cast<int>(K),
            static_cast<int>(act_mode),
            stream
        );
    } else {
        err = s4x_v1p1_gfx1200_fused_rht128_quant_a8(
            reinterpret_cast<const __half *>(x_c.data_ptr<at::Half>()),
            su_c.data_ptr<int8_t>(),
            d_A_s8,
            d_s_act,
            static_cast<int>(M),
            static_cast<int>(K),
            act_mode,
            stream
        );
    }
    TORCH_CHECK(err == hipSuccess, "s4x input RHT-128 quant failed: ", hipGetErrorString(err));

    const int force_mode = static_cast<int>(force_mode_i64);
    const int split_k    = static_cast<int>(split_k_i64);
    float *d_ws = nullptr;
    torch::Tensor ws_fallback;
    if (M <= 8 || force_mode == 1) {
        int max_sk = std::max(1, static_cast<int>(K / 128));
        int sk_alloc = (split_k > 0) ? std::min(split_k, max_sk) : std::min(8, max_sk);
        size_t need_ws = (size_t)sk_alloc * (size_t)M * (size_t)N;
        if (need_ws <= sc->cap_ws_f32) {
            d_ws = sc->d_ws_f32;
        } else {
            ws_fallback = torch::empty({(int64_t)need_ws}, x.options().dtype(torch::kFloat32));
            d_ws = ws_fallback.data_ptr<float>();
        }
    }

    torch::Tensor out = torch::empty(out_shape, x.options());
    torch::Tensor yf16_fallback;
    __half *d_Y_f16 = nullptr;
    if (!is_bf16) {
        d_Y_f16 = reinterpret_cast<__half *>(out.data_ptr<at::Half>());
    } else {
        size_t need_y = (size_t)M * (size_t)N;
        if (need_y <= sc->cap_y_f16) {
            d_Y_f16 = sc->d_y_f16;
        } else {
            yf16_fallback = torch::empty({M, N}, x.options().dtype(torch::kFloat16));
            d_Y_f16 = reinterpret_cast<__half *>(yf16_fallback.data_ptr<at::Half>());
        }
    }

    err = s4x_v1p1_gfx1200_gemm_f16(
        d_A_s8,
        d_s_act,
        q_c.data_ptr<uint8_t>(),
        s_c.data_ptr<float>(),
        tbls,
        d_sign_v128,
        d_bias,
        d_Y_f16,
        static_cast<int>(M),
        static_cast<int>(N),
        static_cast<int>(K),
        static_cast<s4x_v1p1_rate_t>(rate),
        act_mode,
        force_mode,
        split_k,
        d_ws,
        stream
    );
    TORCH_CHECK(err == hipSuccess, "s4x_v1p1_gfx1200_gemm_f16 failed: ", hipGetErrorString(err));

    if (is_bf16) {
        err = s4x_fast_f16_to_bf16_vec(
            d_Y_f16,
            reinterpret_cast<uint16_t *>(out.data_ptr<at::BFloat16>()),
            M * N,
            stream
        );
        TORCH_CHECK(err == hipSuccess, "s4x_fast_f16_to_bf16_vec failed: ", hipGetErrorString(err));
    }

    return out;
}

torch::Tensor s4x_int8_linear_cuda(
    const torch::Tensor &x,
    const torch::Tensor &weight_i8,
    const torch::Tensor &scale_f32,
    const c10::optional<torch::Tensor> &bias_opt
) {
    TORCH_CHECK(x.is_cuda() && weight_i8.is_cuda() && scale_f32.is_cuda(),
                "s4x::int8_linear expects GPU tensors");
    TORCH_CHECK(weight_i8.scalar_type() == torch::kInt8 && weight_i8.dim() == 2,
                "s4x::int8_linear expects int8[N, K] weight_i8");
    TORCH_CHECK(scale_f32.scalar_type() == torch::kFloat32 && scale_f32.numel() == weight_i8.size(0),
                "s4x::int8_linear expects float32[N] scale_f32");

    const int64_t N = weight_i8.size(0);
    const int64_t K = weight_i8.size(1);
    TORCH_CHECK(x.size(-1) == K && (K % 16) == 0,
                "s4x::int8_linear requires x.size(-1) == K and K % 16 == 0");

    const auto dt = x.scalar_type();
    const bool is_bf16 = (dt == torch::kBFloat16);
    TORCH_CHECK(dt == torch::kFloat16 || is_bf16,
                "s4x::int8_linear expects float16 or bfloat16 activation");

    std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end());
    out_shape.back() = N;
    const int64_t M = x.numel() / K;
    torch::Tensor out = torch::empty(out_shape, x.options());
    if (M == 0) return out;

    c10::DeviceGuard device_guard(x.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor w_c = weight_i8.is_contiguous() ? weight_i8 : weight_i8.contiguous();
    torch::Tensor sc_c = scale_f32.is_contiguous() ? scale_f32 : scale_f32.contiguous();

    const void *d_bias = nullptr;
    torch::Tensor b_c;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->numel() == N, "bias mismatch");
        b_c = (bias_opt->scalar_type() == dt)
            ? (bias_opt->is_contiguous() ? *bias_opt : bias_opt->contiguous())
            : bias_opt->to(dt).contiguous();
        d_bias = b_c.data_ptr();
    }

    hipError_t err = s4x_fast_int8_linear_gfx1200(
        x_c.data_ptr(),
        w_c.data_ptr<int8_t>(),
        sc_c.data_ptr<float>(),
        d_bias,
        out.data_ptr(),
        static_cast<int>(M),
        static_cast<int>(N),
        static_cast<int>(K),
        is_bf16 ? 1 : 0,
        stream
    );
    TORCH_CHECK(err == hipSuccess, "s4x_fast_int8_linear_gfx1200 failed: ", hipGetErrorString(err));
    return out;
}

/* ---------- Dynamic SymInt Meta Implementations (torch.compile + HIPGraph safe) ---------- */

torch::Tensor s4x_linear_v1p1_meta(
    const torch::Tensor &x,
    const torch::Tensor &q_data,
    const torch::Tensor &s_row_eff,
    const torch::Tensor &sign_u128,
    const c10::optional<torch::Tensor> &sign_v128_opt,
    const c10::optional<torch::Tensor> &bias_opt,
    int64_t rate_i64,
    int64_t act_mode_i64,
    int64_t force_mode_i64,
    int64_t split_k_i64
) {
    (void)s_row_eff; (void)sign_u128; (void)sign_v128_opt; (void)bias_opt;
    (void)rate_i64; (void)act_mode_i64; (void)force_mode_i64; (void)split_k_i64;
    auto out_shape = x.sym_sizes().vec();
    out_shape.back() = q_data.sym_size(0) * 16;
    return at::empty_symint(out_shape, x.options());
}

torch::Tensor s4x_int8_linear_meta(
    const torch::Tensor &x,
    const torch::Tensor &weight_i8,
    const torch::Tensor &scale_f32,
    const c10::optional<torch::Tensor> &bias_opt
) {
    (void)scale_f32; (void)bias_opt;
    auto out_shape = x.sym_sizes().vec();
    out_shape.back() = weight_i8.sym_size(0);
    return at::empty_symint(out_shape, x.options());
}

} // namespace

TORCH_LIBRARY(s4x, m) {
    m.def(
        "linear_v1p1("
        "Tensor x, Tensor q_data, Tensor s_row_eff, Tensor sign_u128, "
        "Tensor? sign_v128=None, Tensor? bias=None, "
        "int rate=1, int act_mode=0, int force_mode=0, int split_k=0"
        ") -> Tensor"
    );
    m.def(
        "int8_linear("
        "Tensor x, Tensor weight_i8, Tensor scale_f32, Tensor? bias=None"
        ") -> Tensor"
    );
}

TORCH_LIBRARY_IMPL(s4x, CUDA, m) {
    m.impl("linear_v1p1", &s4x_linear_v1p1_cuda);
    m.impl("int8_linear", &s4x_int8_linear_cuda);
}

TORCH_LIBRARY_IMPL(s4x, Meta, m) {
    m.impl("linear_v1p1", &s4x_linear_v1p1_meta);
    m.impl("int8_linear", &s4x_int8_linear_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "S4X-RPQ v1.1 ROCm/gfx1200 PyTorch custom ops (tuned)";
}
