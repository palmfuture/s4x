/*
 * S4X-RPQ v1.1 PyTorch Custom Op Extension for NVIDIA Ampere (sm_86) — Full ROCm Parity
 * Registers:
 *   - torch.ops.s4x.linear_v1p1  (native BF16/FP16, fixed-address CUDAGraph-safe static scratch, SymInt Meta)
 *   - torch.ops.s4x.int8_linear  (fused 1-pass W8A16 lm_head, native BF16/FP16, SymInt Meta)
 *   - torch.ops.s4x_v1p1.gemm_sm86 (backward-compatible alias -> linear_v1p1)
 * Clean-Room 100%, Zero Spec Change vs FORMAT_v1p1.md.
 */

#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "s4x_gemm_v1p1_sm86.h"
#include "s4x_fused_moe_v1p1_sm86.h"
#include "s4x_fast_ops_sm86.h"

namespace {

std::mutex g_dev_mu;
std::unordered_map<int, s4x_v1p1_sm86_tables_t> g_device_tables;

/* Fixed-address per-device scratch arena (pre-allocated once, CUDAGraph capture-safe!) */
struct DeviceScratch {
    int8_t  *d_a_s8    = nullptr;
    size_t   cap_a_s8  = 0;        /* bytes  (default 32 MiB = 2048 * 16384) */
    float   *d_s_act   = nullptr;
    size_t   cap_s_act = 0;        /* floats (default 262144 = 1 MiB) */
    half    *d_y_f16   = nullptr;
    size_t   cap_y_f16 = 0;        /* halfs  (default 33554432 = 64 MiB) */
    float   *d_ws_f32  = nullptr;
    size_t   cap_ws_f32 = 0;       /* floats (default 2097152 = 8 MiB) */
    void    *d_moe_ws  = nullptr;
    size_t   cap_moe_ws = 0;       /* bytes  (default 32 MiB, CUDAGraph-safe) */
};
std::unordered_map<int, DeviceScratch> g_device_scratch;

const s4x_v1p1_sm86_tables_t *get_tables_for_device(int dev_idx) {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    auto it = g_device_tables.find(dev_idx);
    if (it != g_device_tables.end()) {
        return &it->second;
    }
    c10::DeviceGuard guard(c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
    s4x_v1p1_sm86_tables_t tbls{};
    cudaError_t err = s4x_v1p1_sm86_init_tables(&tbls);
    TORCH_CHECK(err == cudaSuccess, "s4x_v1p1_sm86_init_tables failed: ", cudaGetErrorString(err));
    auto res = g_device_tables.emplace(dev_idx, tbls);
    return &res.first->second;
}

const DeviceScratch *get_scratch_for_device(int dev_idx) {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    auto it = g_device_scratch.find(dev_idx);
    if (it != g_device_scratch.end()) {
        return &it->second;
    }
    c10::DeviceGuard guard(c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(dev_idx)));
    DeviceScratch sc{};
    sc.cap_a_s8   = 32ull * 1024ull * 1024ull;  /* 32 MiB */
    sc.cap_s_act  = 256ull * 1024ull;           /* 1 MiB */
    sc.cap_y_f16  = 32ull * 1024ull * 1024ull;  /* 64 MiB */
    sc.cap_ws_f32 = 2ull * 1024ull * 1024ull;   /* 8 MiB */
    sc.cap_moe_ws = 32ull * 1024ull * 1024ull;  /* 32 MiB */
    TORCH_CHECK(cudaMalloc(&sc.d_a_s8,   sc.cap_a_s8)                  == cudaSuccess, "cudaMalloc a_s8 failed");
    TORCH_CHECK(cudaMalloc(&sc.d_s_act,  sc.cap_s_act * sizeof(float)) == cudaSuccess, "cudaMalloc s_act failed");
    TORCH_CHECK(cudaMalloc(&sc.d_y_f16,  sc.cap_y_f16 * sizeof(half))  == cudaSuccess, "cudaMalloc y_f16 failed");
    TORCH_CHECK(cudaMalloc(&sc.d_ws_f32, sc.cap_ws_f32 * sizeof(float))== cudaSuccess, "cudaMalloc ws_f32 failed");
    TORCH_CHECK(cudaMalloc(&sc.d_moe_ws, sc.cap_moe_ws)                == cudaSuccess, "cudaMalloc moe_ws failed");
    auto res = g_device_scratch.emplace(dev_idx, sc);
    return &res.first->second;
}

void init_tables_for_device(int64_t dev_idx) {
    int dev = (dev_idx < 0) ? static_cast<int>(c10::cuda::current_device())
                            : static_cast<int>(dev_idx);
    (void)get_tables_for_device(dev);
    (void)get_scratch_for_device(dev);
}

void free_all_tables() {
    std::lock_guard<std::mutex> lk(g_dev_mu);
    for (auto &kv : g_device_scratch) {
        c10::DeviceGuard guard(c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(kv.first)));
        if (kv.second.d_a_s8)   cudaFree(kv.second.d_a_s8);
        if (kv.second.d_s_act)  cudaFree(kv.second.d_s_act);
        if (kv.second.d_y_f16)  cudaFree(kv.second.d_y_f16);
        if (kv.second.d_ws_f32) cudaFree(kv.second.d_ws_f32);
        if (kv.second.d_moe_ws) cudaFree(kv.second.d_moe_ws);
    }
    g_device_scratch.clear();
    for (auto &kv : g_device_tables) {
        c10::DeviceGuard guard(c10::Device(c10::kCUDA, static_cast<c10::DeviceIndex>(kv.first)));
        (void)s4x_v1p1_sm86_free_tables(&kv.second);
    }
    g_device_tables.clear();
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
    TORCH_CHECK(x.is_cuda(), "s4x::linear_v1p1 expects CUDA tensor x");
    TORCH_CHECK(q_data.is_cuda() && q_data.scalar_type() == torch::kUInt8,
                "s4x::linear_v1p1 expects uint8 CUDA tensor q_data");
    TORCH_CHECK(s_row_eff.is_cuda() && s_row_eff.scalar_type() == torch::kFloat32,
                "s4x::linear_v1p1 expects float32 CUDA tensor s_row_eff");
    TORCH_CHECK(sign_u128.is_cuda() && sign_u128.scalar_type() == torch::kInt8 && sign_u128.numel() == 128,
                "s4x::linear_v1p1 expects int8[128] CUDA tensor sign_u128");
    TORCH_CHECK(q_data.dim() == 3, "q_data must be [N/16, K/64, STRIP_BYTES]");

    const int rate = static_cast<int>(rate_i64);
    const int exp_sb = expected_strip_bytes(rate);
    TORCH_CHECK(exp_sb > 0, "Invalid S4X-RPQ v1.1 rate enum: ", rate);
    TORCH_CHECK(act_mode_i64 == S4X_V1P1_ACT_TOK || act_mode_i64 == S4X_V1P1_ACT_B128,
                "Invalid S4X-RPQ v1.1 act_mode enum: ", act_mode_i64);
    TORCH_CHECK(force_mode_i64 >= 0 && force_mode_i64 <= 6, "Invalid force_mode: ", force_mode_i64);
    TORCH_CHECK(split_k_i64 >= 0, "split_k must be >= 0, got ", split_k_i64);

    const int64_t N = q_data.size(0) * 16;
    const int64_t K = q_data.size(1) * 64;
    TORCH_CHECK(q_data.size(2) == exp_sb, "q_data strip_bytes mismatch");
    TORCH_CHECK(K > 0 && (K % 128 == 0), "K must be divisible by 128 for RHT-128, got ", K);
    const bool has_sign_v = sign_v128_opt.has_value() && sign_v128_opt->defined();
    TORCH_CHECK(!has_sign_v || (N % 128 == 0),
                "N must be divisible by 128 when output RHT-128 is enabled, got ", N);
    TORCH_CHECK(s_row_eff.numel() == N, "s_row_eff length mismatch");
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) == K, "x last dim != K");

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
    const int dev_idx = x.get_device();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
    const s4x_v1p1_sm86_tables_t *tbls = get_tables_for_device(dev_idx);
    const DeviceScratch *sc = get_scratch_for_device(dev_idx);

    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor q_c = q_data.is_contiguous() ? q_data : q_data.contiguous();
    torch::Tensor s_c = s_row_eff.is_contiguous() ? s_row_eff : s_row_eff.contiguous();
    torch::Tensor su_c = sign_u128.is_contiguous() ? sign_u128 : sign_u128.contiguous();

    const int8_t *d_sign_v128 = nullptr;
    torch::Tensor sv_c;
    if (has_sign_v) {
        TORCH_CHECK(sign_v128_opt->is_cuda() && sign_v128_opt->scalar_type() == torch::kInt8 && sign_v128_opt->numel() == 128,
                    "sign_v128 must be int8[128] CUDA tensor");
        sv_c = sign_v128_opt->is_contiguous() ? *sign_v128_opt : sign_v128_opt->contiguous();
        d_sign_v128 = sv_c.data_ptr<int8_t>();
    }

    const half *d_bias = nullptr;
    torch::Tensor bias_f16;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->numel() == N, "bias must have N elements on CUDA");
        bias_f16 = (bias_opt->scalar_type() == torch::kFloat16)
            ? (bias_opt->is_contiguous() ? *bias_opt : bias_opt->contiguous())
            : bias_opt->to(torch::kFloat16).contiguous();
        d_bias = reinterpret_cast<const half *>(bias_f16.data_ptr<at::Half>());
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

    cudaError_t err;
    if (is_bf16) {
        err = s4x_fast_rht128_quant_bf16_a8_sm86(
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
        err = s4x_v1p1_sm86_fused_rht128_quant_a8(
            reinterpret_cast<const half *>(x_c.data_ptr<at::Half>()),
            su_c.data_ptr<int8_t>(),
            d_A_s8,
            d_s_act,
            static_cast<int>(M),
            static_cast<int>(K),
            act_mode,
            stream
        );
    }
    TORCH_CHECK(err == cudaSuccess, "s4x input RHT-128 quant failed: ", cudaGetErrorString(err));

    const int force_mode = static_cast<int>(force_mode_i64);
    const int split_k    = static_cast<int>(split_k_i64);
    float *d_ws = nullptr;
    torch::Tensor ws_fallback;
    if (M <= 32 || force_mode == 1) {
        const int max_sk = (act_mode == S4X_V1P1_ACT_B128)
            ? std::max(1, static_cast<int>(K / 128))
            : std::max(1, static_cast<int>(K / 64));
        const int auto_max_sk = std::min(24, std::max(1, 64 / static_cast<int>(M)));
        const int sk_alloc = (split_k > 0)
            ? std::min(split_k, max_sk)
            : std::min(auto_max_sk, max_sk);
        size_t need_ws = (size_t)sk_alloc * (size_t)M * (size_t)N;
        if (need_ws <= sc->cap_ws_f32) {
            d_ws = sc->d_ws_f32;
        } else {
            ws_fallback = torch::empty({(int64_t)need_ws}, x.options().dtype(torch::kFloat32));
            d_ws = ws_fallback.data_ptr<float>();
        }
    }

    torch::Tensor out = torch::empty(out_shape, x.options());

    // Fast Native BF16 Decode Path (M <= 32, force_mode == 0):
    // Eliminates 200 separate f16_to_bf16 kernel launches + 200 HBM round-trips per token!
    if (is_bf16 && force_mode == 0 && M <= 32 && d_ws != nullptr && (K % 128 == 0)) {
        err = s4x_v1p1_sm86_gemm_bf16_decode(
            d_A_s8,
            d_s_act,
            q_c.data_ptr<uint8_t>(),
            s_c.data_ptr<float>(),
            tbls,
            d_sign_v128,
            d_bias,
            out.data_ptr<at::BFloat16>(),
            static_cast<int>(M),
            static_cast<int>(N),
            static_cast<int>(K),
            static_cast<s4x_v1p1_rate_t>(rate),
            act_mode,
            split_k,
            d_ws,
            stream
        );
        TORCH_CHECK(err == cudaSuccess, "s4x_v1p1_sm86_gemm_bf16_decode failed: ", cudaGetErrorString(err));
        return out;
    }

    torch::Tensor yf16_fallback;
    half *d_Y_f16 = nullptr;
    if (!is_bf16) {
        d_Y_f16 = reinterpret_cast<half *>(out.data_ptr<at::Half>());
    } else {
        size_t need_y = (size_t)M * (size_t)N;
        if (need_y <= sc->cap_y_f16) {
            d_Y_f16 = sc->d_y_f16;
        } else {
            yf16_fallback = torch::empty({M, N}, x.options().dtype(torch::kFloat16));
            d_Y_f16 = reinterpret_cast<half *>(yf16_fallback.data_ptr<at::Half>());
        }
    }

    err = s4x_v1p1_sm86_gemm_f16(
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
    TORCH_CHECK(err == cudaSuccess, "s4x_v1p1_sm86_gemm_f16 failed: ", cudaGetErrorString(err));

    if (is_bf16) {
        err = s4x_fast_f16_to_bf16_vec_sm86(
            d_Y_f16,
            reinterpret_cast<uint16_t *>(out.data_ptr<at::BFloat16>()),
            M * N,
            stream
        );
        TORCH_CHECK(err == cudaSuccess, "s4x_fast_f16_to_bf16_vec_sm86 failed: ", cudaGetErrorString(err));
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
                "s4x::int8_linear expects CUDA tensors");
    TORCH_CHECK(weight_i8.scalar_type() == torch::kInt8 && weight_i8.dim() == 2,
                "s4x::int8_linear expects int8[N, K] weight_i8");
    TORCH_CHECK(scale_f32.scalar_type() == torch::kFloat32 && scale_f32.numel() == weight_i8.size(0),
                "s4x::int8_linear expects float32[N] scale_f32");

    const int64_t N = weight_i8.size(0);
    const int64_t K = weight_i8.size(1);
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) == K && (K % 16) == 0,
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
    const int dev_idx = x.get_device();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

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

    cudaError_t err = s4x_fast_int8_linear_sm86(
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
    TORCH_CHECK(err == cudaSuccess, "s4x_fast_int8_linear_sm86 failed: ", cudaGetErrorString(err));
    return out;
}

torch::Tensor s4x_fused_moe_v1p1_cuda(
    const torch::Tensor &x,
    const torch::Tensor &topk_ids,
    const torch::Tensor &topk_weights,
    const torch::Tensor &q_w1,
    const torch::Tensor &s_row_w1,
    const torch::Tensor &q_w2,
    const torch::Tensor &s_row_w2,
    const torch::Tensor &sign_u128_w1,
    const torch::Tensor &sign_v128_w1,
    const torch::Tensor &sign_u128_w2,
    const c10::optional<torch::Tensor> &sign_v128_w2_opt,
    int64_t rate_w1_i64,
    int64_t rate_w2_i64,
    int64_t act_mode_i64,
    int64_t moe_act_i64,
    double clamp_scale
) {
    TORCH_CHECK(x.is_cuda() && q_w1.is_cuda() && q_w2.is_cuda(),
                "s4x::fused_moe_v1p1 expects CUDA tensors");
    TORCH_CHECK(q_w1.dim() == 4 && q_w2.dim() == 4,
                "q_w1/q_w2 must be 4D [E, N/16, K/64, strip_bytes]");
    TORCH_CHECK(q_w1.scalar_type() == torch::kUInt8 && q_w2.scalar_type() == torch::kUInt8,
                "q_w1/q_w2 must be uint8");
    TORCH_CHECK(s_row_w1.scalar_type() == torch::kFloat32 && s_row_w2.scalar_type() == torch::kFloat32,
                "s_row_w1/s_row_w2 must be float32");

    const int E = static_cast<int>(q_w1.size(0));
    const int N1 = static_cast<int>(q_w1.size(1) * 16);
    const int K1 = static_cast<int>(q_w1.size(2) * 64);
    const int N2 = static_cast<int>(q_w2.size(1) * 16);
    const int K2 = static_cast<int>(q_w2.size(2) * 64);
    TORCH_CHECK(q_w2.size(0) == E, "E mismatch between q_w1 and q_w2");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == K1, "x must be [M, K1]");
    const int M = static_cast<int>(x.size(0));
    const int top_k = static_cast<int>(topk_ids.size(1));
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == M, "topk_ids must be [M, top_k]");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == M && topk_weights.size(1) == top_k,
                "topk_weights must be [M, top_k]");
    TORCH_CHECK(moe_act_i64 == S4X_MOE_ACT_CLAMPED_RELU2 ? (K2 == N1) : (N1 == 2 * K2),
                "K2/N1 mismatch for moe_act");

    const auto orig_dtype = x.scalar_type();
    const bool is_bf16 = (orig_dtype == torch::kBFloat16);
    TORCH_CHECK(orig_dtype == torch::kFloat16 || is_bf16,
                "s4x::fused_moe_v1p1 expects float16 or bfloat16 activation");

    torch::Tensor out = torch::empty({M, N2}, x.options());
    if (M == 0) return out;

    c10::DeviceGuard device_guard(x.device());
    const int dev_idx = x.get_device();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
    const s4x_v1p1_sm86_tables_t *tbls = get_tables_for_device(dev_idx);
    const DeviceScratch *sc = get_scratch_for_device(dev_idx);

    torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor ids_c = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
        ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    torch::Tensor wts_c = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
        ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();
    torch::Tensor qw1_c = q_w1.is_contiguous() ? q_w1 : q_w1.contiguous();
    torch::Tensor sw1_c = s_row_w1.is_contiguous() ? s_row_w1 : s_row_w1.contiguous();
    torch::Tensor qw2_c = q_w2.is_contiguous() ? q_w2 : q_w2.contiguous();
    torch::Tensor sw2_c = s_row_w2.is_contiguous() ? s_row_w2 : s_row_w2.contiguous();
    torch::Tensor su1_c = sign_u128_w1.is_contiguous() ? sign_u128_w1 : sign_u128_w1.contiguous();
    torch::Tensor sv1_c = sign_v128_w1.is_contiguous() ? sign_v128_w1 : sign_v128_w1.contiguous();
    torch::Tensor su2_c = sign_u128_w2.is_contiguous() ? sign_u128_w2 : sign_u128_w2.contiguous();
    torch::Tensor sv2_c;
    const int8_t *d_sv2 = nullptr;
    if (sign_v128_w2_opt.has_value() && sign_v128_w2_opt->defined()) {
        sv2_c = sign_v128_w2_opt->is_contiguous() ? *sign_v128_w2_opt : sign_v128_w2_opt->contiguous();
        d_sv2 = sv2_c.data_ptr<int8_t>();
    }

    const auto act_mode = static_cast<s4x_v1p1_act_mode_t>(act_mode_i64);
    const size_t need_ws = s4x_v1p1_sm86_fused_moe_workspace_bytes(M, E, top_k, N1, K1, N2, act_mode);
    void *d_ws = nullptr;
    size_t ws_bytes = 0;
    torch::Tensor ws_fallback;
    if (need_ws <= sc->cap_moe_ws) {
        d_ws = sc->d_moe_ws;
        ws_bytes = sc->cap_moe_ws;
    } else {
        ws_fallback = torch::empty({static_cast<int64_t>(need_ws)}, x.options().dtype(torch::kUInt8));
        d_ws = ws_fallback.data_ptr();
        ws_bytes = need_ws;
    }

    s4x_v1p1_sm86_fused_moe_desc_t desc{};
    desc.d_X             = x_c.data_ptr();
    desc.d_topk_ids      = ids_c.data_ptr<int32_t>();
    desc.d_topk_weights  = wts_c.data_ptr<float>();
    desc.d_Y             = out.data_ptr();
    desc.d_q_w1          = qw1_c.data_ptr<uint8_t>();
    desc.d_s_row_w1      = sw1_c.data_ptr<float>();
    desc.d_q_w2          = qw2_c.data_ptr<uint8_t>();
    desc.d_s_row_w2      = sw2_c.data_ptr<float>();
    desc.tbls            = tbls;
    desc.d_sign_u128_w1  = su1_c.data_ptr<int8_t>();
    desc.d_sign_v128_w1  = sv1_c.data_ptr<int8_t>();
    desc.d_sign_u128_w2  = su2_c.data_ptr<int8_t>();
    desc.d_sign_v128_w2  = d_sv2;
    desc.M               = M;
    desc.E               = E;
    desc.top_k           = top_k;
    desc.N1              = N1;
    desc.K1              = K1;
    desc.N2              = N2;
    desc.rate_w1         = static_cast<s4x_v1p1_rate_t>(rate_w1_i64);
    desc.rate_w2         = static_cast<s4x_v1p1_rate_t>(rate_w2_i64);
    desc.act_mode        = act_mode;
    desc.moe_act         = static_cast<s4x_moe_act_t>(moe_act_i64);
    desc.dtype           = is_bf16 ? S4X_MOE_DTYPE_BF16 : S4X_MOE_DTYPE_F16;
    desc.clamp_scale     = static_cast<float>(clamp_scale);
    desc.workspace       = d_ws;
    desc.workspace_bytes = ws_bytes;

    cudaError_t err = s4x_v1p1_sm86_fused_moe(&desc, stream);
    TORCH_CHECK(err == cudaSuccess, "s4x_v1p1_sm86_fused_moe failed: ", cudaGetErrorString(err));
    return out;
}

/* ---------- Dynamic SymInt Meta Implementations (torch.compile + CUDAGraph safe) ---------- */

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

torch::Tensor s4x_fused_moe_v1p1_meta(
    const torch::Tensor &x,
    const torch::Tensor &topk_ids,
    const torch::Tensor &topk_weights,
    const torch::Tensor &q_w1,
    const torch::Tensor &s_row_w1,
    const torch::Tensor &q_w2,
    const torch::Tensor &s_row_w2,
    const torch::Tensor &sign_u128_w1,
    const torch::Tensor &sign_v128_w1,
    const torch::Tensor &sign_u128_w2,
    const c10::optional<torch::Tensor> &sign_v128_w2_opt,
    int64_t rate_w1_i64,
    int64_t rate_w2_i64,
    int64_t act_mode_i64,
    int64_t moe_act_i64,
    double clamp_scale
) {
    (void)topk_ids; (void)topk_weights; (void)q_w1; (void)s_row_w1; (void)s_row_w2;
    (void)sign_u128_w1; (void)sign_v128_w1; (void)sign_u128_w2; (void)sign_v128_w2_opt;
    (void)rate_w1_i64; (void)rate_w2_i64; (void)act_mode_i64; (void)moe_act_i64; (void)clamp_scale;
    return at::empty_symint({x.sym_size(0), q_w2.sym_size(1) * 16}, x.options());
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
    m.def(
        "fused_moe_v1p1("
        "Tensor x, Tensor topk_ids, Tensor topk_weights, "
        "Tensor q_w1, Tensor s_row_w1, Tensor q_w2, Tensor s_row_w2, "
        "Tensor sign_u128_w1, Tensor sign_v128_w1, Tensor sign_u128_w2, "
        "Tensor? sign_v128_w2=None, "
        "int rate_w1=1, int rate_w2=1, int act_mode=1, int moe_act=0, float clamp_scale=16.0"
        ") -> Tensor"
    );
}

TORCH_LIBRARY_IMPL(s4x, CUDA, m) {
    m.impl("linear_v1p1", &s4x_linear_v1p1_cuda);
    m.impl("int8_linear", &s4x_int8_linear_cuda);
    m.impl("fused_moe_v1p1", &s4x_fused_moe_v1p1_cuda);
}

TORCH_LIBRARY_IMPL(s4x, Meta, m) {
    m.impl("linear_v1p1", &s4x_linear_v1p1_meta);
    m.impl("int8_linear", &s4x_int8_linear_meta);
    m.impl("fused_moe_v1p1", &s4x_fused_moe_v1p1_meta);
}

/* Backward-compatible alias for earlier CUDA sm_86 scripts */
TORCH_LIBRARY(s4x_v1p1, m) {
    m.def(
        "gemm_sm86("
        "Tensor x, Tensor q_data, Tensor s_row_eff, Tensor sign_u128, "
        "Tensor? sign_v128=None, Tensor? bias=None, "
        "int rate=1, int act_mode=0, int force_mode=0, int split_k=0"
        ") -> Tensor"
    );
}

TORCH_LIBRARY_IMPL(s4x_v1p1, CUDA, m) {
    m.impl("gemm_sm86", &s4x_linear_v1p1_cuda);
}

TORCH_LIBRARY_IMPL(s4x_v1p1, Meta, m) {
    m.impl("gemm_sm86", &s4x_linear_v1p1_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "S4X-RPQ v1.1 NVIDIA Ampere (sm_86) PyTorch custom ops (ROCm-parity tuned)";
    m.def("init_tables", &init_tables_for_device,
          py::arg("device") = -1,
          "Eagerly allocate S4X-RPQ v1.1 LUTs and static CUDAGraph-safe scratch arena");
    m.def("free_tables", &free_all_tables,
          "Free cached S4X-RPQ v1.1 lookup tables and static scratch arenas");
}
