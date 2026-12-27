# S4X-KV v1 Normative Specification

**Version:** `s4x-kv-v1` (Clean-Room, Apache-2.0)  
**Target:** Online 4-bit Paged KV Cache Compression matching or exceeding 8-bit (`FP8` / `INT8`) quality with zero Viterbi, zero SFU, and zero FP8/FP4 hardware requirements.

---

## 1. Design Summary

Transformer Key tensors exhibit strong **channel-wise DC biases and outliers**, while Value tensors exhibit **token-wise variance**. Applying channel-axis rotation directly to uncentered Keys smears outlier noise into low-magnitude semantic channels.

**S4X-KV v1** resolves this cleanly at the native PagedAttention page granularity (`PAGE_TOKENS = 64`):

1. **Keys (`K`, per-channel across 64 tokens):** Subtract per-channel page mean (`k_mu`), rotate along the **64-token axis** with signed Walsh-Hadamard transform `RHT-64`, scale by per-channel RMS (`k_rms`), and snap in 1 pass to exact 16-level Gaussian `N(0,1)` Lloyd-Max (`4.50 bpw`).
2. **Values (`V`, per-token across head dimension):** Rotate along the **head-dim axis** with `RHT-128` (or `RHT-64` when `head_dim == 64`), scale by per-block RMS (`v_rms`), and snap in 1 pass to exact 16-level Gaussian `N(0,1)` Lloyd-Max (`4.125 bpw`).
3. **Hybrid Sink + Recent Window:** Keep the first `4` attention-sink tokens and the most recent `128` active tokens in `FP16`/`BF16`; seal every completed 64-token page immutably into `S4X-KV v1` (compatible with prefix caching).
4. **`R64^T` Linearity Decode Factorization (`128x` less rotation compute):** During decode attention over a sealed 64-token page:
   $$s_{0..63} = \langle q, \mu_K \rangle \cdot \mathbf{1}_{64} + R_{64}^T \left( \sum_{d=0}^{D-1} q_d \cdot \hat{K}_{r}[d, 0..63] \right)$$
   Only **one** 64-point inverse Walsh-Hadamard transform is executed per 64-token page (rather than `D` separate transforms).
5. **Value Basis Fusion:** Value outputs accumulate in the `V`-rotated basis across all pages and unrotate **once** at the end (`v_skip_unrot = 0`), or skip unrotation completely (`v_skip_unrot = 1`) when feeding directly into an `S4X-RPQ` `o_proj` linear layer sharing the same rotation basis.

---

## 2. Normative Constants (`kernels/s4x_kv_v1_common.h`)

- `PAGE_TOKENS = 64`
- Supported `head_dim`: any positive multiple of `64` (`64, 128, 256, 512`).
- Value rotation block: `rot_v = 128` if `head_dim % 128 == 0`, else `64`.
- Sign masks (bit `i = (mask >> i) & 1`: `1 -> +1.0f`, `0 -> -1.0f`):
  - `SIGN_K64 = 0x44a5a749a05fe493ULL`
  - `SIGN_V64 = 0x036df10c74a991e2ULL`
  - `SIGN_V128_LO = 0x561361169951af8bULL`, `SIGN_V128_HI = 0xdac3b5633bc507e7ULL`
- Forward `RHT-N(x)`: multiply by `diag(sign)` first, then apply normalized Sylvester Walsh-Hadamard transform `H_N / sqrt(N)`.
- Inverse `RHT-N^T(z)`: apply normalized `H_N / sqrt(N)` first, then multiply by `diag(sign)`.
- 16-level symmetric `N(0,1)` Lloyd-Max centroids (`LM4_CENTROIDS[16]`) and exact midpoints (`LM4_MIDPOINTS[15]`) are locked in `kernels/s4x_kv_v1_common.h`.

---

## 3. Binary Page Layout & Memory Footprint

Stored as 5 separate, naturally coalesced, 256 B-aligned pool tensors (`s4x_kv_v1_pool_t`):

| Tensor | Shape | Dtype | Packing | Bytes / Head / 64-tok Page (`D=128`) |
|---|---|---|---|---:|
| `k_q` | `[P, H_kv, D, 32]` | `uint8` | Even `t` in low nibble, odd `t` in high nibble | `4,096 B` |
| `k_mu` | `[P, H_kv, D]` | `fp16` | Per-channel page mean | `256 B` |
| `k_rms` | `[P, H_kv, D]` | `fp16` | Per-channel RHT-64 RMS scale (`>= 1e-6`) | `256 B` |
| `v_q` | `[P, H_kv, 64, D/2]` | `uint8` | Even `d` in low nibble, odd `d` in high nibble | `4,096 B` |
| `v_rms` | `[P, H_kv, 64, D/rot_v]` | `fp16` | Per-token per-block RMS scale (`>= 1e-6`) | `128 B` |
| **Total** | | | **`4.3125 bpw` core (`4.41 bpw` @16K w/ sink+win)** | **`8,832 B` (`3.71x` vs BF16 `32,768 B`)** |

---

## 4. Measured Quality Gate (`Qwen/Qwen3-1.7B`, BF16 Weights, 3K Prefill + 512 Eval + 4K NIAH)

| Method | Eff. bpw @16K | Compression | KL ↓ | Top-1 ↑ | NIAH 4K |
|---|---:|---:|---:|---:|---:|
| `BF16` (Lossless) | `16.00b` | `1.00x` | `0.000000` | `100.00%` | `3/3` |
| `FP8_E4M3` (8-bit) | `8.12b` | `1.97x` | `0.002110` | `98.17%` | `3/3` |
| `INT8_g128` (8-bit) | `8.12b` | `1.97x` | `0.003693` | `97.98%` | `3/3` |
| `NVFP4_b16` (4.5-bit) | `4.50b` | `3.56x` | `0.053824` | `91.52%` | `3/3` |
| **`S4X-KV v1` (No Sink)** | **`4.31b`** | **`3.71x`** | **`0.007860`** | **`97.65%`** | **`3/3`** |
| **`S4X-KV v1` (+4 Sink, 128 Win)** | **`4.41b`** | **`3.63x`** | **`0.001553`** | **`98.56%`** | **`3/3`** |

---

## 5. Engine Integration Contracts

- **vLLM (`adapters/vllm/s4x_kv_vllm/`):** Custom `vllm.v1.attention.backend.AttentionBackend` (`block_size = 64`), `torch.ops.s4x_kv_v1.{seal_page64, paged_decode}` with dynamic `SymInt` Meta kernels for `torch.compile` and CUDA Graph safety. Prefill runs native FlashAttention/SDPA and seals completed 64-token pages via `seal_page64`; decode dispatches `paged_decode`.
- **TensorFold (`adapters/tensorfold/`):** Exports both `extern "C"` C-ABI shared library (`libs4x_kv_v1_sm86.so`) and unmangled `extern "C" __global__` PTX/CUBIN entrypoints (`s4x_kv_v1_seal_page64_kernel`, `s4x_kv_v1_paged_decode_kernel`) with a Zig CUDA Driver FFI wrapper (`s4x_kv_v1_tf.zig`).

---

## 6. `S4X-KV4` (`D = 256` Sparse MQA Variant — Distinct From `S4X-KV v1`)

`S4X-KV4` (implemented in `adapters/vllm/s4x_rpq_cuda/s4x_vllm_cuda/s4x_kv_sparse_mqa.py`) is a **per-token, self-contained 4-bit row variant** designed specifically for `D = 256, H_kv = 1` Dynamic Sparse Attention / SparseMQA architectures (such as Mistral 5 / NemoChonk) in `vLLM` where sparse top-k attention gathers arbitrary non-contiguous tokens rather than full 64-token pages:

| Property | `S4X-KV v1` (`s4x_kv_v1_*`) | `S4X-KV4` (`s4x_kv_sparse_mqa.py`) |
|---|---|---|
| **Target Architecture** | Standard GQA / MHA (`K` and `V` separate) | SparseMQA (`D = 256, H_kv = 1`, `K` and `V` packed per token) |
| **Compression Granularity** | Completed `64`-token pages (`PAGE_TOKENS = 64`) | Immediate **per-token** row write (no unsealed tail buffer) |
| **Transform** | `K`: `k_mu` + `RHT-64` along time; `V`: `RHT-128`/`64` along dim | Two independent `RHT-128` halves (`[0..127]`, `[128..255]`) on both `K` and `V` |
| **Codebook / LUT** | 16-level `N(0,1)` Lloyd-Max (`LM4_CENTROIDS`) | 16-level `N(0,1)` Lloyd-Max (`_LLOYD_MAX_16`) |
| **Scale Storage** | `k_mu` + `k_rms` (per-channel) + `v_rms` (per-token) | `4 × FP16` RMS scales for `K` + `4 × FP16` RMS scales for `V` (`16 B`, group=64) |
| **Bytes / Token / Head** | `276 B` (`K+V` @ `D=256`, `4.3125 bpw` core) | `272 B` (`128 B` K + `128 B` V + `16 B` scales, `4.25 bpw`, `3.76x` vs BF16) |

Because `S4X-KV4` rotates each token along the head dimension (`RHT-128`), queries are rotated once (`dot(RHT(q), RHT(k)) == dot(q, k)`), outputs are accumulated in the rotated basis and unrotated once, and arbitrary sparse token subsets (`topk = 2048`) support bit-exact Prefix Caching, Chunked Prefill, CUDA Graphs, and 3-Tier Offload.
