/*
 * S4X-KV v1 PyTorch Custom Ops (CUDA + Dynamic SymInt Meta)
 * License: Apache-2.0
 *
 * Exposes:
 *   - torch.ops.s4x_kv_v1.seal_page64
 *   - torch.ops.s4x_kv_v1.paged_decode
 *
 * Designed for torch.compile(fullgraph=True, dynamic=True) and CUDA Graph safety.
 */

#include <ATen/ATen.h>
#include <torch/library.h>

#ifdef S4X_KV_USE_ROCM
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include "s4x_kv_v1_common.h"
#include "s4x_kv_v1_gfx1200.h"
#else
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include "s4x_kv_v1_common.h"
#include "s4x_kv_v1_sm86.h"
#endif

namespace {

static inline s4x_kv_v1_dtype_t to_s4x_dtype(at::ScalarType st) {
    if (st == at::kHalf) return S4X_KV_DTYPE_F16;
    if (st == at::kBFloat16) return S4X_KV_DTYPE_BF16;
    TORCH_CHECK(false, "s4x_kv_v1: expected float16 or bfloat16 tensor, got ", st);
}

static inline s4x_kv_v1_pool_t make_pool_view(
    const at::Tensor& k_q,
    const at::Tensor& k_mu,
    const at::Tensor& k_rms,
    const at::Tensor& v_q,
    const at::Tensor& v_rms
) {
    TORCH_CHECK(k_q.is_cuda() && k_mu.is_cuda() && k_rms.is_cuda() &&
                v_q.is_cuda() && v_rms.is_cuda(),
                "s4x_kv_v1: pool tensors must reside on CUDA");
    TORCH_CHECK(k_q.is_contiguous() && k_mu.is_contiguous() && k_rms.is_contiguous() &&
                v_q.is_contiguous() && v_rms.is_contiguous(),
                "s4x_kv_v1: pool tensors must be contiguous");
    TORCH_CHECK(k_q.scalar_type() == at::kByte && v_q.scalar_type() == at::kByte,
                "s4x_kv_v1: k_q and v_q must have dtype uint8");
    TORCH_CHECK(k_mu.scalar_type() == at::kHalf && k_rms.scalar_type() == at::kHalf &&
                v_rms.scalar_type() == at::kHalf,
                "s4x_kv_v1: k_mu, k_rms, v_rms must have dtype float16");

    TORCH_CHECK(k_q.dim() == 4 && k_mu.dim() == 3 && k_rms.dim() == 3 &&
                v_q.dim() == 4 && v_rms.dim() == 4,
                "s4x_kv_v1: invalid pool tensor ranks");

    const int64_t num_pages    = k_q.size(0);
    const int64_t num_kv_heads = k_q.size(1);
    const int64_t head_dim     = k_q.size(2);
    TORCH_CHECK(k_q.size(3) == 32, "s4x_kv_v1: k_q.size(3) must be 32");
    TORCH_CHECK(head_dim > 0 && (head_dim % 64) == 0,
                "s4x_kv_v1: head_dim must be a positive multiple of 64");

    const int32_t rot_v = s4x_kv_v1_rot_v_for_dim((int32_t)head_dim);
    const int64_t n_groups = head_dim / rot_v;

    TORCH_CHECK(k_mu.size(0) == num_pages && k_mu.size(1) == num_kv_heads && k_mu.size(2) == head_dim,
                "s4x_kv_v1: k_mu shape mismatch");
    TORCH_CHECK(k_rms.size(0) == num_pages && k_rms.size(1) == num_kv_heads && k_rms.size(2) == head_dim,
                "s4x_kv_v1: k_rms shape mismatch");
    TORCH_CHECK(v_q.size(0) == num_pages && v_q.size(1) == num_kv_heads &&
                v_q.size(2) == 64 && v_q.size(3) == head_dim / 2,
                "s4x_kv_v1: v_q shape mismatch");
    TORCH_CHECK(v_rms.size(0) == num_pages && v_rms.size(1) == num_kv_heads &&
                v_rms.size(2) == 64 && v_rms.size(3) == n_groups,
                "s4x_kv_v1: v_rms shape mismatch");

    s4x_kv_v1_pool_t pool{};
    pool.k_q          = k_q.data_ptr<uint8_t>();
    pool.k_mu         = reinterpret_cast<uint16_t*>(k_mu.data_ptr<at::Half>());
    pool.k_rms        = reinterpret_cast<uint16_t*>(k_rms.data_ptr<at::Half>());
    pool.v_q          = v_q.data_ptr<uint8_t>();
    pool.v_rms        = reinterpret_cast<uint16_t*>(v_rms.data_ptr<at::Half>());
    pool.num_pages    = (int32_t)num_pages;
    pool.num_kv_heads = (int32_t)num_kv_heads;
    pool.head_dim     = (int32_t)head_dim;
    pool.rot_v        = rot_v;
    return pool;
}

/* ---------- CUDA Implementations ---------- */

void seal_page64_cuda(
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const at::Tensor& page_ids,
    at::Tensor&       k_q,
    at::Tensor&       k_mu,
    at::Tensor&       k_rms,
    at::Tensor&       v_q,
    at::Tensor&       v_rms
) {
    TORCH_CHECK(k_in.is_cuda() && v_in.is_cuda() && page_ids.is_cuda(),
                "s4x_kv_v1.seal_page64: inputs must be CUDA tensors");
    TORCH_CHECK(k_in.is_contiguous() && v_in.is_contiguous() && page_ids.is_contiguous(),
                "s4x_kv_v1.seal_page64: inputs must be contiguous");
    TORCH_CHECK(k_in.scalar_type() == v_in.scalar_type(),
                "s4x_kv_v1.seal_page64: k_in and v_in dtypes must match");
    TORCH_CHECK(page_ids.scalar_type() == at::kInt,
                "s4x_kv_v1.seal_page64: page_ids must be int32");
    TORCH_CHECK(k_in.dim() == 4 && v_in.dim() == 4 && page_ids.dim() == 1,
                "s4x_kv_v1.seal_page64: expected k_in/v_in [P_s, H_kv, 64, D] and page_ids [P_s]");

    const s4x_kv_v1_dtype_t dt = to_s4x_dtype(k_in.scalar_type());
    s4x_kv_v1_pool_t pool = make_pool_view(k_q, k_mu, k_rms, v_q, v_rms);

    const int64_t num_seal_pages = k_in.size(0);
    TORCH_CHECK(v_in.sizes() == k_in.sizes(), "s4x_kv_v1.seal_page64: k_in and v_in shapes must match");
    TORCH_CHECK(page_ids.size(0) == num_seal_pages, "s4x_kv_v1.seal_page64: page_ids length mismatch");
    TORCH_CHECK(k_in.size(1) == pool.num_kv_heads && k_in.size(2) == 64 && k_in.size(3) == pool.head_dim,
                "s4x_kv_v1.seal_page64: k_in shape does not match pool");

    if (num_seal_pages == 0) return;

#ifdef S4X_KV_USE_ROCM
    const c10::DeviceGuard device_guard(k_in.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream(k_in.device().index()).stream();

    hipError_t err = s4x_kv_v1_gfx1200_seal_page64(
        k_in.data_ptr(),
        v_in.data_ptr(),
        page_ids.data_ptr<int32_t>(),
        &pool,
        (int32_t)num_seal_pages,
        dt,
        stream
    );
    TORCH_CHECK(err == hipSuccess,
                "s4x_kv_v1.seal_page64 HIP error: ", hipGetErrorString(err));
#else
    const c10::cuda::CUDAGuard device_guard(k_in.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(k_in.device().index()).stream();

    cudaError_t err = s4x_kv_v1_sm86_seal_page64(
        k_in.data_ptr(),
        v_in.data_ptr(),
        page_ids.data_ptr<int32_t>(),
        (int32_t)num_seal_pages,
        &pool,
        dt,
        stream
    );
    TORCH_CHECK(err == cudaSuccess,
                "s4x_kv_v1.seal_page64 CUDA error: ", cudaGetErrorString(err));
#endif
}

at::Tensor paged_decode_cuda(
    const at::Tensor&                q,
    const at::Tensor&                k_q,
    const at::Tensor&                k_mu,
    const at::Tensor&                k_rms,
    const at::Tensor&                v_q,
    const at::Tensor&                v_rms,
    const at::Tensor&                block_tables,
    const at::Tensor&                num_sealed_pages,
    const c10::optional<at::Tensor>& k_tail_opt,
    const c10::optional<at::Tensor>& v_tail_opt,
    const c10::optional<at::Tensor>& num_tail_tokens_opt,
    double                           sm_scale,
    int64_t                          v_skip_unrot
) {
    TORCH_CHECK(q.is_cuda() && block_tables.is_cuda() && num_sealed_pages.is_cuda(),
                "s4x_kv_v1.paged_decode: q, block_tables, num_sealed_pages must be CUDA tensors");
    TORCH_CHECK(q.is_contiguous() && block_tables.is_contiguous() && num_sealed_pages.is_contiguous(),
                "s4x_kv_v1.paged_decode: inputs must be contiguous");
    TORCH_CHECK(q.dim() == 3, "s4x_kv_v1.paged_decode: q must be [B, H_q, D]");
    TORCH_CHECK(block_tables.dim() == 2 && block_tables.scalar_type() == at::kInt,
                "s4x_kv_v1.paged_decode: block_tables must be [B, max_pages] int32");
    TORCH_CHECK(num_sealed_pages.dim() == 1 && num_sealed_pages.scalar_type() == at::kInt,
                "s4x_kv_v1.paged_decode: num_sealed_pages must be [B] int32");

    const s4x_kv_v1_dtype_t dt = to_s4x_dtype(q.scalar_type());
    s4x_kv_v1_pool_t pool = make_pool_view(k_q, k_mu, k_rms, v_q, v_rms);

    const int64_t B         = q.size(0);
    const int64_t H_q       = q.size(1);
    const int64_t D         = q.size(2);
    const int64_t max_pages = block_tables.size(1);

    TORCH_CHECK(D == pool.head_dim, "s4x_kv_v1.paged_decode: q head_dim != pool.head_dim");
    TORCH_CHECK(block_tables.size(0) == B && num_sealed_pages.size(0) == B,
                "s4x_kv_v1.paged_decode: batch size mismatch");
    TORCH_CHECK(H_q > 0 && (H_q % pool.num_kv_heads) == 0,
                "s4x_kv_v1.paged_decode: num_q_heads must be divisible by num_kv_heads");
    TORCH_CHECK(v_skip_unrot == 0 || v_skip_unrot == 1,
                "s4x_kv_v1.paged_decode: v_skip_unrot must be 0 or 1");

    const void*    k_tail_ptr = nullptr;
    const void*    v_tail_ptr = nullptr;
    const int32_t* n_tail_ptr = nullptr;
    int32_t        max_tail   = 0;
#ifdef S4X_KV_USE_ROCM
    at::Tensor kt_bhtd, vt_bhtd;
#endif

    if (k_tail_opt.has_value() || v_tail_opt.has_value() || num_tail_tokens_opt.has_value()) {
        TORCH_CHECK(k_tail_opt.has_value() && v_tail_opt.has_value() && num_tail_tokens_opt.has_value(),
                    "s4x_kv_v1.paged_decode: k_tail, v_tail, and num_tail_tokens must all be provided together");
        const at::Tensor& kt = *k_tail_opt;
        const at::Tensor& vt = *v_tail_opt;
        const at::Tensor& nt = *num_tail_tokens_opt;
        TORCH_CHECK(kt.is_cuda() && vt.is_cuda() && nt.is_cuda(),
                    "s4x_kv_v1.paged_decode: tail tensors must be GPU tensors");
        TORCH_CHECK(kt.is_contiguous() && vt.is_contiguous() && nt.is_contiguous(),
                    "s4x_kv_v1.paged_decode: tail tensors must be contiguous");
        TORCH_CHECK(kt.scalar_type() == q.scalar_type() && vt.scalar_type() == q.scalar_type(),
                    "s4x_kv_v1.paged_decode: tail dtype must match q");
        TORCH_CHECK(nt.scalar_type() == at::kInt && nt.dim() == 1 && nt.size(0) == B,
                    "s4x_kv_v1.paged_decode: num_tail_tokens must be [B] int32");
        TORCH_CHECK(kt.dim() == 4 && vt.sizes() == kt.sizes(),
                    "s4x_kv_v1.paged_decode: k_tail/v_tail must be [B, max_tail, H_kv, D]");
        TORCH_CHECK(kt.size(0) == B && kt.size(2) == pool.num_kv_heads && kt.size(3) == D,
                    "s4x_kv_v1.paged_decode: k_tail/v_tail shape mismatch");
        max_tail = (int32_t)kt.size(1);
        if (max_tail > 0) {
#ifdef S4X_KV_USE_ROCM
            /* gfx1200 kernel expects [B, H_kv, max_tail, D] */
            kt_bhtd = kt.transpose(1, 2).contiguous();
            vt_bhtd = vt.transpose(1, 2).contiguous();
            k_tail_ptr = kt_bhtd.data_ptr();
            v_tail_ptr = vt_bhtd.data_ptr();
#else
            k_tail_ptr = kt.data_ptr();
            v_tail_ptr = vt.data_ptr();
#endif
            n_tail_ptr = nt.data_ptr<int32_t>();
        }
    }

#ifdef S4X_KV_USE_ROCM
    const c10::DeviceGuard device_guard(q.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream(q.device().index()).stream();

    at::Tensor out = at::empty(q.sizes(), q.options());

    size_t ws_bytes = s4x_kv_v1_gfx1200_paged_decode_workspace_bytes(
        (int32_t)B, (int32_t)H_q, pool.head_dim, (int32_t)max_pages
    );
    at::Tensor ws_tensor;
    void* ws_ptr = nullptr;
    if (ws_bytes > 0) {
        ws_tensor = at::empty({(int64_t)ws_bytes}, q.options().dtype(at::kByte));
        ws_ptr = ws_tensor.data_ptr();
    }

    hipError_t err = s4x_kv_v1_gfx1200_paged_decode(
        q.data_ptr(),
        &pool,
        (max_pages > 0) ? block_tables.data_ptr<int32_t>() : nullptr,
        (int32_t)max_pages,
        (max_pages > 0) ? num_sealed_pages.data_ptr<int32_t>() : nullptr,
        k_tail_ptr,
        v_tail_ptr,
        max_tail,
        n_tail_ptr,
        out.data_ptr(),
        (int32_t)B,
        (int32_t)H_q,
        pool.num_kv_heads,
        pool.head_dim,
        (float)sm_scale,
        (int32_t)v_skip_unrot,
        dt,
        ws_ptr,
        ws_bytes,
        stream
    );
    TORCH_CHECK(err == hipSuccess,
                "s4x_kv_v1.paged_decode HIP error: ", hipGetErrorString(err));
    return out;
#else
    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

    at::Tensor out = at::empty(q.sizes(), q.options());

    size_t ws_bytes = s4x_kv_v1_sm86_decode_workspace_bytes(
        (int32_t)B, (int32_t)H_q, pool.num_kv_heads, pool.head_dim, (int32_t)max_pages
    );
    at::Tensor ws_tensor;
    void* ws_ptr = nullptr;
    if (ws_bytes > 0) {
        ws_tensor = at::empty({(int64_t)ws_bytes}, q.options().dtype(at::kByte));
        ws_ptr = ws_tensor.data_ptr();
    }

    cudaError_t err = s4x_kv_v1_sm86_paged_decode(
        q.data_ptr(),
        &pool,
        (max_pages > 0) ? block_tables.data_ptr<int32_t>() : nullptr,
        (max_pages > 0) ? num_sealed_pages.data_ptr<int32_t>() : nullptr,
        (int32_t)max_pages,
        k_tail_ptr,
        v_tail_ptr,
        n_tail_ptr,
        max_tail,
        (int32_t)B,
        (int32_t)H_q,
        (float)sm_scale,
        (int32_t)v_skip_unrot,
        dt,
        out.data_ptr(),
        ws_ptr,
        ws_bytes,
        stream
    );
    TORCH_CHECK(err == cudaSuccess,
                "s4x_kv_v1.paged_decode CUDA error: ", cudaGetErrorString(err));
    return out;
#endif
}

/* ---------- Dynamic SymInt Meta Implementations (torch.compile safe) ---------- */

void seal_page64_meta(
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const at::Tensor& page_ids,
    at::Tensor&       k_q,
    at::Tensor&       k_mu,
    at::Tensor&       k_rms,
    at::Tensor&       v_q,
    at::Tensor&       v_rms
) {
    TORCH_CHECK(k_in.dim() == 4 && v_in.dim() == 4 && page_ids.dim() == 1,
                "s4x_kv_v1.seal_page64: invalid tensor ranks");
    TORCH_CHECK(k_q.dim() == 4 && k_mu.dim() == 3 && k_rms.dim() == 3 &&
                v_q.dim() == 4 && v_rms.dim() == 4,
                "s4x_kv_v1.seal_page64: invalid pool ranks");
}

at::Tensor paged_decode_meta(
    const at::Tensor&                q,
    const at::Tensor&                k_q,
    const at::Tensor&                k_mu,
    const at::Tensor&                k_rms,
    const at::Tensor&                v_q,
    const at::Tensor&                v_rms,
    const at::Tensor&                block_tables,
    const at::Tensor&                num_sealed_pages,
    const c10::optional<at::Tensor>& k_tail_opt,
    const c10::optional<at::Tensor>& v_tail_opt,
    const c10::optional<at::Tensor>& num_tail_tokens_opt,
    double                           sm_scale,
    int64_t                          v_skip_unrot
) {
    (void)k_q; (void)k_mu; (void)k_rms; (void)v_q; (void)v_rms;
    (void)k_tail_opt; (void)v_tail_opt; (void)num_tail_tokens_opt;
    (void)sm_scale; (void)v_skip_unrot;
    TORCH_CHECK(q.dim() == 3, "s4x_kv_v1.paged_decode: q must be 3D [B, H_q, D]");
    TORCH_CHECK(block_tables.dim() == 2 && num_sealed_pages.dim() == 1,
                "s4x_kv_v1.paged_decode: invalid block_tables/num_sealed_pages rank");
    return at::empty_symint(q.sym_sizes(), q.options());
}

} /* anonymous namespace */

TORCH_LIBRARY(s4x_kv_v1, m) {
    m.def(
        "seal_page64(Tensor k_in, Tensor v_in, Tensor page_ids, "
        "Tensor(a!) k_q, Tensor(b!) k_mu, Tensor(c!) k_rms, "
        "Tensor(d!) v_q, Tensor(e!) v_rms) -> ()"
    );
    m.def(
        "paged_decode(Tensor q, Tensor k_q, Tensor k_mu, Tensor k_rms, "
        "Tensor v_q, Tensor v_rms, Tensor block_tables, Tensor num_sealed_pages, "
        "Tensor? k_tail=None, Tensor? v_tail=None, Tensor? num_tail_tokens=None, "
        "float sm_scale=1.0, int v_skip_unrot=0) -> Tensor"
    );
}

TORCH_LIBRARY_IMPL(s4x_kv_v1, CUDA, m) {
    m.impl("seal_page64", &seal_page64_cuda);
    m.impl("paged_decode", &paged_decode_cuda);
}

TORCH_LIBRARY_IMPL(s4x_kv_v1, Meta, m) {
    m.impl("seal_page64", &seal_page64_meta);
    m.impl("paged_decode", &paged_decode_meta);
}
