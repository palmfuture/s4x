# S4X-KV v1 Benchmark Report (Quality, RTX 3060 `sm_86`, RX 9060 XT `gfx1200`)

**Format:** `s4x-kv-v1` (Clean-Room, Apache-2.0, `spec/KV_FORMAT.md`)  
**Core Footprint:** `4.3125 bpw` (`4.41 bpw` effective @16K with `4` sink + `128` window = **`3.63x` vs BF16**, **`1.84x` vs FP8/INT8**)

---

## 1. Real-Model Long-Context Quality (`Qwen/Qwen3-1.7B`, BF16 Weights)

Evaluated on `3,072`-token prefill + `512`-token chunked continuation across **English (`wikitext-2`)**, **Code (`python_alpaca`)**, and **Thai (`wikipedia.th`)**, plus **Needle-in-a-Haystack (NIAH)** exact 6-digit retrieval at `3,840` tokens (`15%`, `50%`, `85%` depth). Raw data: [`data/kv_quality_qwen3_1p7b.json`](data/kv_quality_qwen3_1p7b.json).

| Method | Eff. bpw @16K (Comp.) | K / V SQNR (dB) | **KL ↓** | **Top-1 ↑** | EN / Code / TH Top-1 | PPL ↓ | NIAH 4K |
|---|---:|---:|---:|---:|---|---:|---:|
| `BF16` (Baseline) | `16.00b` (`1.00x`) | `inf / inf` | `0.000000` | `100.00%` | `100.0 / 100.0 / 100.0%` | `6.3071` | `3/3` |
| `FP8_E4M3` (8-bit) | `8.12b` (`1.97x`) | `37.7 / 31.8` | `0.002110` | `98.17%` | `98.0 / 98.8 / 97.7%` | `6.3058` | `3/3` |
| `INT8_g128` (8-bit) | `8.12b` (`1.97x`) | `33.1 / 42.8` | `0.003693` | `97.98%` | `98.0 / 98.8 / 97.1%` | `6.2088` | `3/3` |
| `NVFP4_b16` (4.5-bit) | `4.50b` (`3.56x`) | `23.1 / 20.5` | `0.053824` | `91.52%` | `90.6 / 95.5 / 88.5%` | `6.6110` | `3/3` |
| `S4X-KV v1` (No Sink) | `4.31b` (`3.71x`) | `29.7 / 20.3` | `0.007860` | `97.65%` | `96.7 / 98.2 / 98.0%` | `6.4121` | `3/3` |
| **`S4X-KV v1` (+4 Sink, 128 Win)** | **`4.41b` (`3.63x`)** | **`29.7 / 20.3`** | **`0.001553`** | **`98.56%`** | **`99.0 / 99.6 / 97.1%`** | **`6.3284`** | **`3/3`** |
| `S4X-KV v1` (5b K + 4b V + Sink) | `4.90b` (`3.26x`) | `35.5 / 20.3` | `0.000917` | `98.56%` | `98.4 / 99.2 / 98.0%` | `6.3094` | `3/3` |

- **Key Ablation:** Per-channel page-64 Keys *without* `RHT-64` along the token axis scored `KL = 2.03778` (`Top-1 = 65.17%`); enabling `RHT-64` dropped KL by **`259x`** to `0.00786` (`97.65%`) without sinks, and to **`0.001553` (`98.56%`)** with `4` sinks + `128` window — beating both `FP8` and `INT8` at nearly half the memory.

### Extended Long-Context Verification (`4K` & `16K` Continuation + 5-Depth NIAH, `Qwen/Qwen3-1.7B`)

Evaluated on a mixed English / Code / Thai corpus at `4,096` and `15,872` prefill tokens (`+512` chunked eval) plus 5-depth NIAH (`10%, 30%, 50%, 70%, 90%`) at `4,096` and `16,384` tokens using exact normative `s4x-kv-v1` constants. Raw data: [`data/kv_longctx_4k_16k_qwen3_1p7b.json`](data/kv_longctx_4k_16k_qwen3_1p7b.json).

| Method | `4K` Eff. bpw | `4K` **KL ↓** | `4K` **Top-1 ↑** | `16K` Eff. bpw | `16K` **KL ↓** | `16K` **Top-1 ↑** | `16K` **PPL ↓** | NIAH `4K` / `16K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16` | `16.00b` (`1.00x`) | `0.000000` | `100.00%` | `16.00b` (`1.00x`) | `0.000000` | `100.00%` | `2.9442` | `5/5` / `5/5` |
| `FP8_E4M3` | `8.12b` (`1.97x`) | `0.002273` | `98.04%` | `8.12b` (`1.97x`) | `0.002493` | `98.24%` | `2.9538` | `5/5` / `5/5` |
| `NVFP4_b16` | `4.50b` (`3.56x`) | `0.044636` | `92.76%` | `4.50b` (`3.56x`) | `0.038740` | `95.69%` | `3.1827` | `5/5` / `5/5` |
| **`S4X-KV v1`** | **`4.69b` (`3.41x`)** | **`0.004470`** | **`97.65%`** | **`4.41b` (`3.63x`)** | **`0.006177`** | **`97.46%`** | **`2.9552`** | **`5/5` / `5/5`** |

---

## 2. Real-Silicon Decode Speed (`H_q = 32`, `H_kv = 8`, `D = 128`, `BF16` Q/Out)

*Note: `compression_ratio = 3.71x` (`4.3125 bpw`) in the microbenchmark JSONs measures core sealed 64-token pages (`8,832 B` vs `32,768 B` BF16); adding the `4`-sink + `128`-window BF16 tail yields `4.41 bpw` (`3.63x`) effective at `16K`.*

### NVIDIA GeForce RTX 3060 (`sm_86`, 120 W Cap)
Raw data: [`data/kv_bench_sm86.json`](data/kv_bench_sm86.json). Verification: `42/42 PASS`, strict `0-bit mismatch` on `seal_page64`, `0 B` register spill across `20/20` kernels, `0` warnings.

| `bs` | Context `T` | Pages | `S4X-KV` (µs) | `S4X-KV` (GB/s) | `BF16` (µs) | `BF16` (GB/s) | Speedup vs `BF16` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `2,048` | `32` | **`36.84`** | `61.8` | `85.25` | `98.6` | **`2.31x`** |
| `1` | `8,192` | `128` | **`76.30`** | `118.7` | `179.36` | `187.2` | **`2.35x`** |
| `1` | `16,384` | `256` | **`139.00`** | `130.2` | `345.81` | `194.1` | **`2.49x`** |
| `1` | `32,768` | `512` | **`254.84`** | `142.0` | `660.89` | `203.1` | **`2.59x`** |
| `8` | `2,048` | `32` | **`133.83`** | `136.1` | `331.66` | `202.7` | **`2.48x`** |
| `8` | `8,192` | `128` | **`490.60`** | `147.7` | `1,310.36` | `205.0` | **`2.67x`** |
| `8` | `16,384` | `256` | **`965.93`** | `149.9` | `2,612.92` | `205.5` | **`2.71x`** |
| `8` | `32,768` | `512` | **`1,951.53`** | `148.4` | `5,244.24` | `204.8` | **`2.69x`** |

- **`seal_page64` (`H_kv = 8, D = 128, BF16`):** `1` page = **`24.89 µs`** (`0.39 µs/tok`), `8` pages = **`101.17 µs`**, `64` pages = **`651.86 µs`**.

### AMD Radeon RX 9060 XT (`gfx1200`, RDNA 4, `320 GB/s`)
Raw data: [`data/kv_bench_gfx1200.json`](data/kv_bench_gfx1200.json). Verification: `49/49 PASS`, strict `0-bit mismatch` on `seal_page64`, `0 B` scratch spill / `0` VGPR & SGPR spill across `52/52` kernels (`16 waves/SIMD`), `0` warnings.

| `bs` | Context `T` | Pages | `S4X-KV` (µs) | `S4X-KV` (GB/s) | `BF16` (µs) | `BF16` (GB/s) | Speedup vs `BF16` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `2,048` | `32` | **`25.21`** | `89.7` | `56.93` | `147.3` | **`2.26x`** |
| `1` | `8,192` | `128` | **`54.99`** | `164.5` | `110.67` | `303.2` | **`2.01x`** |
| `1` | `16,384` | `256` | **`87.14`** | `207.6` | `277.11` | `242.2` | **`3.18x`** |
| `1` | `32,768` | `512` | **`158.70`** | `228.0` | `504.01` | `266.3` | **`3.18x`** |
| `8` | `2,048` | `32` | **`76.77`** | `235.6` | `275.51` | `243.6` | **`3.59x`** |
| `8` | `8,192` | `128` | **`277.33`** | `260.9` | `925.38` | `290.1` | **`3.34x`** |
| `8` | `16,384` | `256` | **`559.79`** | `258.5` | `1,797.19` | `298.7` | **`3.21x`** |
| `8` | `32,768` | `512` | **`1,106.31`** | **`261.6`** | `3,517.07` | `305.3` | **`3.18x`** |

- **`seal_page64` (`H_kv = 8, D = 128, BF16`):** `1` page = **`6.85 µs`** (`0.11 µs/tok`), `8` pages = **`24.96 µs`**, `64` pages = **`163.08 µs`**.

---

## 3. Engine Adapters Verified

- **vLLM V1 CUDA (`adapters/vllm/s4x_kv_vllm/`):** Tested inside `vllm/vllm-openai:v0.34.0` (`PyTorch 2.14.0+cu130`) on `RTX 3060` (`sm_86`):
  - `torch.ops.s4x_kv_v1.{seal_page64, paged_decode}` accuracy `<= 0.000122` (`FP16` & `BF16`, `D = 64/128/256`).
  - `torch.compile(fullgraph=True, dynamic=True)` and `torch.cuda.CUDAGraph` replay: **`0.000000`** diff vs eager.
  - Registered `AttentionBackendEnum.S4X_KV_V1` (`block_size = 64`); 70-step autoregressive decode with live mid-decode page sealing passed (`max_err_vs_ref = 0.000122`, `min_cos_vs_bf16 = 0.99698`).
- **vLLM V1 ROCm (`adapters/vllm/s4x_kv_vllm/`):** Built with `0` warnings (`python3 build_kv_ops.py gfx1200`) and verified inside `vllm/vllm-openai-rocm:v0.35.0-rocm101` on `RX 9060 XT` (`gfx1200`):
  - `torch.ops.s4x_kv_v1.{seal_page64, paged_decode}` accuracy: `0.000000` (`BF16 D=128/256`), `<= 0.000061` (`FP16 D=64/128`).
  - `torch.compile(fullgraph=True, dynamic=True)` and HIP/CUDA Graph capture/replay: **`0.000000`** diff vs eager.
  - Registered `AttentionBackendEnum.S4X_KV_V1` (`block_size = 64`); 70-step autoregressive decode with live page sealing passed (`max_err_vs_ref = 0.000122`, `min_cos_vs_bf16 = 0.99691`).
- **TensorFold (`adapters/tensorfold/`):**
  - Clean PTX verified on both `-arch=sm_86` and `-arch=sm_120` exposing all 6 `extern "C"` kernel symbols (`s4x_kv_v1_{seal_page64, paged_decode, paged_decode_reduce}_{f16, bf16}`).
  - `zig test adapters/tensorfold/s4x_kv_v1_tf.zig`: **2/2 PASS** on Zig `0.17.0`.
