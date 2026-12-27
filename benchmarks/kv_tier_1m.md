# S4X Fused MoE, Sparse DSA KV & 3-Tier `1M`-Token Offload Benchmarks (`sm_86` & `gfx1200`)

All kernels below are **Pure C11 ABI** (zero PyTorch/Python/framework dependencies, ready for `vLLM`, `TensorFold`, or custom C/Rust runtimes), compiled with **`0` warnings** and **`0 B` stack/register/scratch spill**, and verified **`0-bit mismatch`** across CUDA Graph replay and 3-tier NVMe round-trips. Raw machine-readable metrics: [`data/kv_tier_1m_sm86_gfx1200.json`](data/kv_tier_1m_sm86_gfx1200.json).

---

## 1. `s4x_fused_moe_v1p1_sm86` — Pure C-ABI Fused MoE (`RTX 3060 sm_86`)

- **Source:** [`kernels/cuda_sm86/s4x_fused_moe_v1p1_sm86.{h,cu}`](../kernels/cuda_sm86/s4x_fused_moe_v1p1_sm86.h)
- **Pipeline:** Shared Input `RHT-128` + `A8` quant (once per token) -> CUDA-Graph-safe `E<=1024` counting sort -> Grouped `W1` Decode (`M<=16`) / Tensor Core Prefill (`M>=32`) -> Fused Intermediate Bridge (`V_w1` unrot + `CLAMPED_RELU2` / `SWIGLU` + `U_w2` rot & `A8` quant, zero DRAM round-trip) -> Grouped `W2` -> Fused Top-K Weighted Reduce + Single `V_w2` Output Unrotation (nullable for `w2 <-> up_proj` cancellation).
- **Verification:** **`155 / 155 PASS`** across `2.5–4.0 bpw`, `FP16`/`BF16`, `a8_tok`/`a8_b128`, `CLAMPED_RELU2`/`SWIGLU`, `46/46` kernels **`0 B` stack/spill** (`<= 13.25 KiB` SMEM), `cos = 0.99999998`, CUDA Graph **`bit_diffs = 0`**.

| Rate | Regime (`E=512, top_k=10, N1=1024, K1=768, N2=768`) | Unique Experts | Latency / Layer | 28-Layer Total | Eff. BW (`%MBU`) |
|---|---|---:|---:|---:|---:|
| **`2.5 bpw`** | Decode `M = 1` | `10` | **`51.36 µs`** | **`1.44 ms`** | `97.1 GB/s (27.0%)` |
| **`3.0 bpw`** | Decode `M = 1` | `10` | **`52.20 µs`** | **`1.46 ms`** | `114.4 GB/s (31.8%)` |
| **`2.5 bpw`** | MTP-3 Verify `M = 4` | `39` | **`143.72 µs`** | **`4.02 ms`** | `135.3 GB/s (37.6%)` |
| **`3.0 bpw`** | MTP-3 Verify `M = 4` | `39` | **`146.57 µs`** | **`4.10 ms`** | **`158.8 GB/s (44.1%)`** |
| **`2.5 / 3.0 bpw`** | Decode `M = 16` | `138` | `507.4 / 538.1 µs` | — | `135.6 / 153.1 GB/s` |

---

## 2. `s4x_kv_v1_dsa_sm86` — Dynamic Sparse Attention S4X-KV (`D = 256, H_kv = 1, H_q = 4`)

- **Source:** [`kernels/cuda_sm86/s4x_kv_v1_dsa_sm86.{h,cu}`](../kernels/cuda_sm86/s4x_kv_v1_dsa_sm86.h)
- **Footprint (`D=256, H_kv=1`):** **`276 B/tok/layer`** (`3.71x` smaller than `BF16` `1,024 B`, `1.87x` smaller than `INT8` `516 B`).
- **Verification:** **`48 / 48 PASS`** (`32K`/`128K`/`256K` bit-exact mask builder, token-sparse `topk=2048`, page-sparse `32p`, sink+window tail, `D=256/128/64`, `27/27` kernels **`0 B` stack/spill**, `cos = 1.0000000`, CUDA Graph **`bit_diffs = 0`**).

| Workload (`RTX 3060 sm_86`, `D=256, H_kv=1, H_q=4, BF16`) | Batch | `S4X-KV v1` (Initial -> Tuned `tc_mqa256`) | `BF16 KV` | `INT8 KV` | Tuned Speedup vs `BF16` / `INT8` |
|---|---:|---:|---:|---:|---|
| **Dense `32K` (`512p`)** | `B = 8` | **`1,031.4 µs`** | `2,537.9 µs` | `3,141.6 µs` | **`2.46x`** / **`3.05x`** |
| **Dense `128K` (`2048p`)** | `B = 4` | **`1,891.0 µs`** | `5,892.6 µs` | `4,740.2 µs` | **`3.12x`** / **`2.51x`** |
| **Page-Sparse `32p` (`2,048` tok, ModeB)** | `B = 1` | `94.8–98.1 µs` -> **`27.65 µs`** (`3.55x`) | `57.8 µs` | `57.2 µs` | **`2.09x`** / **`2.07x`** *(3.71x less VRAM)* |
| **Page-Sparse `32p` (`2,048` tok, ModeB)** | `B = 8` | `263.4–315.8 µs` -> **`77.82 µs`** (`4.06x`) | `232.6 µs` | `260.3 µs` | **`2.99x`** / **`3.34x`** *(3.71x less VRAM)* |

*(Tuned Split-KV `tc_mqa256` ModeB raw Cold-L2 JSON: [`data/rtx3060_sm86_perf_tuning.json`](data/rtx3060_sm86_perf_tuning.json); on DGX Spark GB10 `sm_121`, tuned ModeB `B=8` reaches **`43.87 µs`** (`7.93x` vs baseline) in [`data/gb10_sm121_perf_tuning.json`](data/gb10_sm121_perf_tuning.json).)*

---

## 3. `s4x_kv_tier_v1` — 3-Tier `O(1)` `1M`-Token Offload (`L1 VRAM` / `L2 Pinned RAM` / `L3 O_DIRECT NVMe`)

- **Sources:** Unified Pure C11 header [`kernels/s4x_kv_tier_v1.h`](../kernels/s4x_kv_tier_v1.h), CUDA backend [`kernels/cuda_sm86/s4x_kv_tier_v1_sm86.cu`](../kernels/cuda_sm86/s4x_kv_tier_v1_sm86.cu) (`22 regs`, `0 B` spill), ROCm HIP backend [`kernels/rocm_gfx1200/s4x_kv_tier_v1_gfx1200.hip`](../kernels/rocm_gfx1200/s4x_kv_tier_v1_gfx1200.hip) (`9 VGPRs`, `0 B` scratch/spill, `16 waves/SIMD`).
- **Design:** Vectorized `uint4` GPU pack/unpack into `4,096 B`-aligned immutable 64-token page slabs (`20,480 B` at `D=256, H_kv=1`), zero-copy `posix_memalign(4096)` + `cudaHostRegister`/`hipHostRegister` pinned buffers, `QD=16` `O_DIRECT` async POSIX worker pool, and 2-slot double-buffered ping-pong DMA overlapping GPU compute.

### 3.1 Live `1,048,576`-Token (`1M`) Streaming Proof (`9` DSA Layers = `147,456` Pages, `L2 = 0 MiB`)

| Platform (GPU + NVMe) | L1 GPU VRAM (`O(1)`) | L2 Host RAM | OS `VmRSS` Drift (`128K -> 1M`) | L3 `O_DIRECT` NVMe | Sustained Write Speed | `10`-Depth Cold Retrieval |
|---|---:|---:|---:|---:|---:|---|
| **`RTX 3060` (`sm_86`)** + WD SN570 | **`11.64 MiB`** (`988x` vs BF16) | `0.000 MiB` | **`+0.06 MiB`** (`130.86 -> 130.92`) | **`2.812 GiB`** (`3.02 GB`) | **`338,480 tok/s`** (`929.7 MB/s`) | **`10/10 PASS` (`0-bit`)** |
| **`RX 9060 XT` (`gfx1200`)** + NVMe | **`11.64 MiB`** (`988x` vs BF16) | `0.000 MiB` | **`+0.00 MiB`** (`284.40 -> 284.40`) | **`2.812 GiB`** (`3.02 GB`) | **`553,720 tok/s`** (`1,520.8 MB/s`) | **`10/10 PASS` (`0-bit`, `0.73–1.09 ms`)** |

### 3.2 Live 2-Stream Overlapped Multi-User Pipeline (`RTX 3060 sm_86` + WD SN570 NVMe)

Workload: `8` blocks × (`3×` real `s4x_fused_moe_v1p1_sm86` `3.0 bpw` + `1×` real `s4x_kv_v1_sm86_dsa_sparse_decode` `32p = 2,048 tok/user`), **`0-bit` parity** vs L1 VRAM-only baseline:

| Batch | L1 VRAM-Only | Async Overlapped L2 Pinned -> L1 | Async Overlapped Cold L3 `O_DIRECT` -> L1 | Naive Sync Cold L3 | Hidden Cold NVMe Latency |
|---|---:|---:|---:|---:|---:|
| **`B = 1`** | `514.0 µs` | **`515.6 µs` (`+0.31%`)** | **`1,065.7 µs`** (`2.63x` vs sync) | `2,798.1 µs` (`+444.3%`) | `75.8%` *(full 72L block hides ~100%)* |
| **`B = 4`** | `1,452.5 µs` | **`1,462.0 µs` (`+0.65%`)** | **`1,473.0 µs` (`+1.41%`)** | `3,153.6 µs` (`+117.1%`) | **`98.8%` hidden** |
| **`B = 8`** | `2,157.4 µs` | **`2,180.9 µs` (`+1.09%`)** | **`2,473.1 µs` (`+14.63%`)** | `3,940.5 µs` (`+82.7%`) | **`82.3%` hidden** (`5.0 MiB/block`) |

On **`RX 9060 XT` (`gfx1200`)**, 2-stream ping-pong prefetch reaches **`1,264.9 MB/s`** (`B=1`, `494 µs`), **`2,029.9 MB/s`** (`B=4`, `1,232 µs`), and **`2,297.8 MB/s`** (`B=8`, `2,176 µs`) from cold `O_DIRECT` NVMe, and **`6.71–9.03 GB/s`** from L2 Pinned RAM (`0-bit` parity across all suites).
