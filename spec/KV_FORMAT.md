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

## 4. Measured Quality Gate & Decisive Long-Context Showdown (`N = 8,192` Scored Tokens)

### 4.1 Recommended `+0 B` Drop-In Upgrade: `S4X-KV v1 + Refit` (`seal_page64_refit`)
Without changing the wire format, nibble indices, or any decode kernel, refitting the stored FP16 `k_rms` / `v_rms` scale at seal time via empirical inner-product preservation (`s_ip = clamp(||x||^2 / <x, c>, 0.95 * rms_raw, 1.08 * rms_raw)`) reduces KL consistently across every architecture and context length (`-6.5%` to `-28.9%` KL at **`+0 B` / `0 µs` decode overhead**).

### 4.2 Preserved High-Quality Tier (Roadmap): `S4X-KV v1.1 K5V4` (`4.8125 bpw` core, `3.32x`)
Upgrading Keys from 4-bit `LM4` to 5-bit symmetric Gaussian Lloyd-Max (`LM5`: 1 sign bit + 16 positive magnitudes — still decodable with a single 16-lane `__shfl_sync` LUT + 1-cycle sign XOR) while keeping Values at 4-bit `LM4` closes **`70–83%`** of the KL gap to `FP8_E4M3` at **`40%` less VRAM** (`4.81b` vs `8.12b`) and matches `FP8_E4M3` statistically on Top-1 (`p = 0.258–0.719` on `Qwen3-1.7B`).

### 4.3 Multi-Model Paired Showdown (`T = 16,384`, `16` Non-Repeating EN/Code/TH Docs, `8,192` Scored Tokens)

Raw JSON sources: [`benchmarks/data/kv_decisive_showdown_qwen3_1p7b.json`](../benchmarks/data/kv_decisive_showdown_qwen3_1p7b.json), [`benchmarks/data/kv_decisive_showdown_muse_glimmer.json`](../benchmarks/data/kv_decisive_showdown_muse_glimmer.json) (`eval/s4x_kv_decisive_showdown.py`).

| Model / Panel | Method | Eff. bpw | Compression | KL ↓ | `ΔKL vs FP8` (`95% CI` doc) | Ratio vs FP8 | Top-1 (`McNemar p vs FP8`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3-1.7B`** (pure RoPE, `pure 0s/0w`) | `FP8_E4M3` | `8.16` | `1.96x` | `0.001677` | `0.000000` | `1.000x` | `98.36%` (`1.000`) |
| `Qwen/Qwen3-1.7B` (`pure 0s/0w`) | `S4X-KV v1` (`K4V4`) | `4.36` | `3.67x` | `0.008581` | `+0.006904 [+0.005029, +0.008977]` | `5.118x` | `96.47%` (`<0.0001`) |
| `Qwen/Qwen3-1.7B` (`pure 0s/0w`) | **`S4X-KV v1 + Refit`** | **`4.36`** | **`3.67x`** | **`0.006103`** | `+0.004426 [+0.003272, +0.005663]` | **`3.640x`** | `97.20%` (`<0.0001`) |
| `Qwen/Qwen3-1.7B` (`pure 0s/0w`) | **`S4X-KV v1.1 K5V4`** | **`4.86`** | **`3.29x`** | **`0.002861`** | `+0.001185 [+0.000846, +0.001577]` | **`1.706x`** | **`98.17%`** (`0.2581`) |
| **`Qwen/Qwen3-1.7B`** (`hybrid 16s/128w`) | `FP8_E4M3` | `8.22` | `1.95x` | `0.001059` | `0.000000` | `1.000x` | `98.71%` (`1.000`) |
| `Qwen/Qwen3-1.7B` (`hybrid 16s/128w`) | `S4X-KV v1` (`K4V4`) | `4.45` | `3.59x` | `0.002219` | `+0.001160 [+0.000792, +0.001593]` | `2.095x` | `98.28%` (`0.0068`) |
| `Qwen/Qwen3-1.7B` (`hybrid 16s/128w`) | **`S4X-KV v1 + Refit`** | **`4.45`** | **`3.59x`** | **`0.001925`** | `+0.000866 [+0.000575, +0.001185]` | **`1.817x`** | `98.39%` (`0.0422`) |
| `Qwen/Qwen3-1.7B` (`hybrid 16s/128w`) | **`S4X-KV v1.1 K5V4`** | **`4.95`** | **`3.23x`** | **`0.001259`** | `+0.000200 [+0.000104, +0.000307]` | **`1.189x`** | **`98.65%`** (`0.7185`) |
| **`Muse-Glimmer-1.5-30B`** (SWA+NoPE, `hybrid 16s/128w`) | `FP8_E4M3` | `8.22` | `1.95x` | `0.000621` | `0.000000` | `1.000x` | `99.24%` (`1.000`) |
| `Muse-Glimmer-1.5-30B` (`hybrid 16s/128w`) | `S4X-KV v1` (`K4V4`) | `4.45` | `3.59x` | `0.001219` | `+0.000598 [+0.000459, +0.000745]` | `1.963x` | `98.73%` (`0.0001`) |
| `Muse-Glimmer-1.5-30B` (`hybrid 16s/128w`) | **`S4X-KV v1 + Refit`** | **`4.45`** | **`3.59x`** | **`0.001111`** | `+0.000490 [+0.000362, +0.000624]` | **`1.789x`** | `98.67%` (`<0.0001`) |
| `Muse-Glimmer-1.5-30B` (`hybrid 16s/128w`) | **`S4X-KV v1.1 K5V4`** | **`4.95`** | **`3.23x`** | **`0.000849`** | `+0.000227 [+0.000153, +0.000309]` | **`1.366x`** | `98.94%` (`0.0115`) |

*(Ablation note: `K4V5` at the identical `4.86–4.95b` budget lost to `K5V4` in 8/8 conditions — e.g. `0.001981` vs `0.001259` on Qwen3-1.7B 16K hybrid — confirming Keys remain the dominant softmax bottleneck.)*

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
