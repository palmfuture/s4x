# S4X (`S4X-RPQ` Weights & `S4X-KV` Cache)

**Stratified Random-Phase Vector Trellis Quantization, 4-bit Rotated KV Cache & Zero-SFU GPU Inference Kernels**

> **Status:** Early preview. Tested on NVIDIA RTX 30 (`sm_86`), GB10 (`sm_121`), and AMD RDNA 4 (`gfx1200`). Benchmarks and APIs may change.

`S4X` is a clean-room LLM compression and GPU kernel family combining:
- **`S4X-RPQ` (`s4x-rpq-v1.1`):** Sub-4-bit (`2.5–4.0 bpw`) weight quantization with **0 SFU instructions** and hardware-native `INT8` Tensor Core / WMMA execution.
- **`S4X-KV` (`s4x-kv-v1`):** Online **`4.41 bpw` (`3.63x` vs BF16 @16K; `4.3125 bpw` / `3.71x` core sealed pages)** Paged KV Cache compression that beats `FP8`/`INT8` on 3K multi-domain eval (`KL 0.00155` vs `0.00211`, `Top-1 98.56%` vs `98.17%`), while on longer `4K–16K` contexts `FP8` leads on KL (`4K: 0.00447` vs `0.00227`; `16K: 0.00618` vs `0.00249`) and `S4X-KV` matches `FP8`/`BF16` perplexity (`2.9552` vs `2.9538`/`2.9442`) with `6.3x–10.0x` lower KL than `NVFP4_b16` at nearly half the memory of `FP8`. Runs **`2.0x – 3.6x` faster than `BF16` decode in isolated kernel microbenchmarks** on NVIDIA and AMD GPUs (E2E throughput requires CUDA/HIP Graphs; eager dispatch is slower), with adapters for **`vLLM V1`** and **`TensorFold`** (plus the distinct per-token `D=256` SparseMQA variant **`S4X-KV4`** in [`spec/KV_FORMAT.md`](spec/KV_FORMAT.md#6-s4x-kv4-d--256-sparse-mqa-variant--distinct-from-s4x-kv-v1)).

---

## Highlights

- **Zero SFU Instructions:** Both the Viterbi quantizer and GPU inference decoder use `0` Special Function Unit ops (`logf`, `expf`, `sqrtf`, `fdiv`). All Gaussian quantile mappings use compact precomputed symmetric `int8` tables (`256 B` for `2.5–3.5 bpw`, `1,024 B` for `4.0 bpw`).
- **4D Tail-Biting Vector Trellis (`V = 4`, `L = 14`, `0`-bit tail overhead):** Each 1,024-weight (`16 × 64`) strip supports `O(1)` parallel warp decoding via a single-multiply SHA-256 fractional sqrt-prime mixer (`H1`) and coalesced `uint4` loads.
- **Two-Sided Orthogonal Rotation (`RHT-128`) with Fused Epilogue:** Input rotation + dynamic `INT8` quantization (`a8_tok` / `a8_b128`) and in-register output unrotation cut end-to-end rotation overhead to **`+1.3% – 5.7%`** on large GEMMs.
- **Single Checkpoint Across GPUs & Tensor Parallelism:** `256 B`-aligned `.safetensors` layout slices cleanly across `TP = 1, 2, 4` and targets NVIDIA Ampere (`sm_86`), NVIDIA Blackwell (`sm_121` / DGX Spark GB10), and AMD RDNA 4 (`gfx1200`) from the same quantized weights.
- **Standalone C-ABI Kernel Library:** `libs4x_gemm_v1p1_sm86.so` has zero framework dependencies and wraps cleanly into `vLLM`, `SGLang`, or custom C++/Rust runtimes.

---

## Verified Silicon Performance (`RTX 3060 sm_86`, 120 W Cap)

Measured on **high-entropy random payloads** with **16 MiB L2 flush**, `0` INT32 mismatch across `144/144` test configs, and **`0 B` register spill** across `116/116` compiled kernels (see [`benchmarks/rtx3060_120w_sm86.md`](benchmarks/rtx3060_120w_sm86.md)):

<p align="center">
  <img src="assets/chart_prefill_sm86.svg" alt="Prefill Throughput on RTX 3060 120W" width="780" />
</p>

<p align="center">
  <img src="assets/chart_decode_sm86.svg" alt="Decode Latency on RTX 3060 120W" width="780" />
</p>

| Bitrate (`12B_TP1_up 15360×3840`) | Decode `M = 1` GEMM (E2E) | vs `cuBLAS FP16` | Prefill `M = 2048` GEMM | Prefill E2E `%OH` | Prefill vs `FP16` / `Marlin W4A16` |
|---|---:|---:|---:|---:|---|
| **`2.5 bpw`** (`rpq_2p5`) | **`104.8 µs`** (`112.7 µs`) | **`3.41x`** | **`57.82 TOPS`** | `+11.7%` | **`1.15x`** / **`1.52x`** |
| **`3.0 bpw`** (`rpq_3p0`) | **`109.6 µs`** (`115.8 µs`) | **`3.26x`** | **`59.99 TOPS`** | **`+2.5%`** | **`1.19x`** / **`1.57x`** |
| **`3.5 bpw`** (`rpq_3p5`) | **`116.3 µs`** (`125.0 µs`) | **`3.07x`** | **`55.11 TOPS`** | `+11.4%` | **`1.10x`** / **`1.45x`** |
| **`4.0 bpw`** (`rpq_4p0`) | **`149.5 µs`** (`158.1 µs`) | **`2.39x`** | **`55.69 TOPS`** | **`+1.3%`** | **`1.11x`** / **`1.46x`** |

---

## Verified Silicon Performance (`AMD RX 9060 XT gfx1200`, RDNA 4)

Measured on real **AMD Radeon RX 9060 XT 16 GB (`gfx1200`, Wave32 `WMMA INT8`)** with **high-entropy random payloads**, **32 MiB cache flush**, `0` INT32 mismatch across `144/144` test configs, and **`0 B` scratch spill** across `116/116` compiled kernels (see [`benchmarks/rx9060xt_gfx1200.md`](benchmarks/rx9060xt_gfx1200.md)):

<p align="center">
  <img src="assets/chart_prefill_gfx1200.svg" alt="Prefill Throughput on AMD RX 9060 XT gfx1200" width="780" />
</p>

<p align="center">
  <img src="assets/chart_decode_gfx1200.svg" alt="Decode Latency on AMD RX 9060 XT gfx1200" width="780" />
</p>

| Bitrate (`12B_mlp_up 15360×3840`) | Decode `M = 1` GEMM (E2E) | Decode BW (`%MBU`) | vs `FP8` / `BF16` | Prefill `M = 4096` GEMM | Prefill vs `BF16` |
|---|---:|---:|---|---:|---:|
| **`2.5 bpw`** (`rpq_2p5`) | **`94.9 µs`** (`101.8 µs`) | `194.5 GB/s (60.8%)` | **`3.75x`** / **`4.95x`** | **`97.60 TOPS`** | **`1.27x`** |
| **`3.0 bpw`** (`rpq_3p0`) | **`94.9 µs`** (`102.0 µs`) | **`233.4 GB/s (72.9%)`** | **`3.75x`** / **`4.95x`** | **`96.64 TOPS`** | **`1.26x`** |
| **`3.5 bpw`** (`rpq_3p5`) | `119.1 µs` (`137.3 µs`) | `217.0 GB/s (67.8%)` | **`2.99x`** / **`3.95x`** | **`94.14 TOPS`** | **`1.22x`** |
| **`4.0 bpw`** (`rpq_4p0`) | `168.6 µs` (`179.6 µs`) | `175.1 GB/s (54.7%)` | **`2.11x`** / **`2.79x`** | **`89.43 TOPS`** | **`1.16x`** |

*(Best-of-dispatch sweep across modes & split-K; default auto-dispatch is tuned to match these winners. On `12288×4096` MLP up-projection, `3.5 bpw` Decode reaches **`84.5 µs` / `260.9 GB/s` (`81.5% MBU`)**, and `3.0 bpw` reaches **`82.3 µs` / `229.8 GB/s` (`71.8% MBU`)**.)*

---

## End-to-End `vLLM` Dual-Model Serving (`21B` Combined on Single `16 GB` RX 9060 XT)

Measured live with **`vLLM 0.35.0 ROCm`** + [`adapters/vllm/s4x_rpq_vllm/`](adapters/vllm/s4x_rpq_vllm/) running **two models concurrently on one `15.92 GiB` consumer GPU** (`FP8` KV cache, `speculative_config=None`):
- **Model A (`9B` Hybrid Classifier, `4.0 bpw`):** `5.42 GiB` weights, `32K` max context, `S4X_ACT_MODE=a8_tok` (`Mode 6: 256×128 WMMA`), `37/37 (100%)` 10-category classification parity (`0` flips vs BF16, `mean_delta = 0.00739`).
- **Model B (`Gemma-4-12B Instruct`, `3.0 bpw`):** `5.34 GiB` weights, `16K` max context, fused `317.3 GB/s` W8A16 `lm_head` (`70.25 ms -> 3.17 ms`, `22.2x` speedup, `cos = 1.0000000`), `VLLM_COMPILE` + `PIECEWISE` HIPGraph `[1, 2, 4, 8]`.

<p align="center">
  <img src="assets/chart_e2e_rx9060xt.svg" alt="End-to-End vLLM Dual-Model Serving on AMD RX 9060 XT 16 GB" width="780" />
</p>

| Metric (`RX 9060 XT 16 GB`, Dual-Serve) | Eager Baseline | Tuned v2 (`VLLM_COMPILE` + HIPGraph + Fused `lm_head`) | Gain |
|---|---:|---:|---:|
| **Peak Combined VRAM (9B + 12B)** | `15.91 GiB (99.9%)` | **`15.39 GiB (96.7%)`** | Zero GTT spill |
| **Gemma-4-12B `C=1` Warm Decode** | `10.63 tok/s` (`124 ms` TTFT) | **`43.74 – 43.98 tok/s`** (`51 ms` TTFT) | **`4.13x`** |
| **Gemma-4-12B `C=8` Solo Aggregate** | `57.3 tok/s` (`7.36`/user) | **`173.9 tok/s`** (`23.25`/user) | **`3.03x`** |
| **9B Hybrid Classifier (`C=8` / 10-Cat `p50`)** | `2.08 req/s` / `1,174.6 ms` | **`3.33 req/s`** / **`792.2 ms`** (`0/37` flips) | **`1.60x`** / **`1.48x`** |
| **Simultaneous Dual-Load (`C=4` Each)** | `30.6 tok/s` + `1.04 req/s` | **`82.7 tok/s` + `2.75 req/s`** | **`2.70x` / `2.64x`** |
| **+ MTP `K=2` Co-Resident (`9B 3.0b` + `12B 3.0b`)** | `15.22 GiB` (`GTT 0.23 GiB`) | **`67.5–82.0 tok/s` (`C=1`) / `284.5 tok/s` (`C=8`) / `120.3 tok/s` Dual** | **`1.54x–1.88x` vs v2** |

*(Full methodology, MTP draft A/B, and raw JSON: [`benchmarks/e2e_vllm_rx9060xt.md`](benchmarks/e2e_vllm_rx9060xt.md).)*

---

## Hardware-Ceiling Kernel Tuning (`sm_86` RTX 3060 & `sm_121` GB10) + E2E `95B` on `4× RTX 3060`

Both **`kernels/cuda_sm86/`** (338/338 kernels, `0 B` stack/spill, `342.22 GB/s` empirical GDDR6 ceiling) and **`kernels/cuda_sm121/`** (344/344 kernels, `0 B` stack/spill, `243.5 GB/s` empirical LPDDR5X ceiling on DGX Spark GB10) add `smallm_tc` (`M=5..32`), `RHT-64` fallback (`S4X_V1P1_ACT_B64`), fused Stage 1+2 MoE, and Tensor-Core `tc_mqa256` Split-KV DSA attention (`Native BF16 Decode` epilogue is currently implemented in `kernels/cuda_sm86/` only).

**DGX Spark GB10 (`sm_121`) Decode Headline (`12288×4096, M=1`):** On bandwidth-bound unified LPDDR5X (`243.5 GB/s` empirical ceiling), `S4X-RPQ` reaches up to **`94.6%` of empirical memory bandwidth** (`4096×12288 4.0 bpw`: `109.4 µs`, `230.4 GB/s`) and at `12288×4096` `3.0 bpw` runs in **`88.9 µs`** (`213.1 GB/s`, `87.5%` ceiling) — **`6.56x` faster than `cuBLAS BF16` (`583.4 µs`)** and **`2.44x` faster than `cuBLAS INT8` (`216.9 µs`)**.

| Kernel Family (Cold-L2 Tuned vs Pre-Tuned S4X Baseline) | `RTX 3060` (`sm_86`, 28 SMs) | `DGX Spark GB10` (`sm_121`, 48 SMs) |
|---|---|---|
| **Decode `M=1` vs `cuBLAS BF16` / `INT8`** | `2.39x – 3.41x` vs FP16 (`15360×3840`) | **`6.56x` vs BF16 / `2.44x` vs INT8** (`12288×4096 3.0b`: **`88.9 µs`**, up to **`94.6%` BW**) |
| **Linear `M=8..16` (`smallm_tc` vs baseline)** | **`1.16x – 2.26x`** (`4096×12288 3.0b M=16`: `319.5 -> 149.5 µs`) | **`0.98x – 1.89x`** (`12288×4096 2.5b M=8`: `150.7 -> 89.95 µs`) |
| **Fused MoE `512E top-10` (`M=1`)** | **`52.2–52.9 µs`** (`TP=4`), `139.3 µs` (`1GPU`) | **`0 B` spill**, up to `95.6%` BW (`M=16`), `155/155` parity + CUDAGraph |
| **S4X-KV `MQA_D256_16x1` (vs pre-tuned S4X-KV)** | **`1.51x – 3.14x`** (`B=4 16K`: `639.0 -> 203.8 µs`) | **`2.17x – 7.17x`** (`B=8 16K`: `1423.2 -> 198.6 µs`, `75.1%` BW) |
| **S4X-KV DSA Sparse (`D=256`, vs pre-tuned S4X-KV)** | **`2.33x – 4.06x`** (`ModeB B=1`: `98.1 -> 27.65 µs`) | **`2.56x – 7.93x`** (`ModeB B=8`: `348.0 -> 43.87 µs`) |

*(All `sm_121` KV speedups above compare tuned `tc_mqa256` against the pre-tuned S4X-KV baseline, not BF16 KV. Known `sm_121` issue: `4096×4096 4.0 bpw M=2048` regressed `679.7 -> 940.9 µs` (`0.72x`) due to Mode 6 vs Mode 4 auto-dispatch selection; raw Cold-L2 JSON: [`benchmarks/data/rtx3060_sm86_perf_tuning.json`](benchmarks/data/rtx3060_sm86_perf_tuning.json), [`benchmarks/data/gb10_sm121_perf_tuning.json`](benchmarks/data/gb10_sm121_perf_tuning.json).)*

### End-to-End `NemoChonk-95B-A7B` (`3.0 bpw` S4X-RPQ + S4X-KV4 + 3-Tier NVMe) on `4× RTX 3060` (`48 GiB`)

Measured live with **`vLLM 0.36`** + [`adapters/vllm/s4x_rpq_cuda/`](adapters/vllm/s4x_rpq_cuda/) (`TP=4`, `p2plib` PCIe IPC, Fused Zero-Copy INT8 Indexer, `MAX_MODEL_LEN=384K`, `MAX_NUM_SEQS=4`, `9.01 GiB/GPU` weights, `0.07 GiB` CUDA Graph capture, `0` OOM, raw JSON [`benchmarks/data/e2e_nemochonk_95b_4x3060_vllm.json`](benchmarks/data/e2e_nemochonk_95b_4x3060_vllm.json)):

| Stage (`4× RTX 3060`, `TP=4`) | Context / KV Pool | `C=1` Decode | `C=4` Aggregate | Peak VRAM / GPU |
|---|---|---:|---:|---:|
| **Eager Baseline (BF16 KV)** | `32K` (`132K` L1) | `10.74 tok/s` | `40.97 tok/s` | — |
| **CUDA Graphs + `p2plib` (BF16 KV)** | `32K` (`101K` L1) | `96.18 tok/s` | `190.84 tok/s` | — |
| **`S4X-KV4` `128K` (`MAX_NUM_SEQS=8`)** | `128K` (`420K` L1, `3.21x`) | `98.86 tok/s` | `197.57 tok/s` (`C=8`: `306.6`) | `11,787 MiB` |
| **`S4X-KV4` `384K` + 3-Tier (Pre-Tuned)** | `384K` (`460K` L1 / `2.63M` 3-Tier) | `96.14 tok/s` | `161.10 tok/s` (`49.55`/user) | `11,765 MiB` |
| **`S4X-KV4` `384K` + 3-Tier (`vLLM` Tuned `sm_86`)** | **`384K` (`462K` L1 / `2.64M` 3-Tier)** | **`97.51 tok/s`** | **`174.10 tok/s` (`55.12`/user, `+11.2%`)** | **`11,765 MiB`** |

*(vLLM `384K`: 75%-depth Needle `4K`/`16K`/`32K` **3/3 PASS**, cold prefill `1,914`/`2,258`/`2,043 tok/s`, warm prefix cache speedup **`12.3x`/`35.9x`/`64.3x`** (`192`/`222`/`274 ms` TTFT), `0` OOM, raw JSON [`benchmarks/data/e2e_nemochonk_95b_4x3060_vllm.json`](benchmarks/data/e2e_nemochonk_95b_4x3060_vllm.json).)*

---

## Model Quality (`Gemma-4-E2B-it` Multilingual Eval)

<p align="center">
  <img src="assets/chart_quality_e2b.svg" alt="Gemma-4-E2B-it KL Divergence vs BF16" width="780" />
</p>

---

## `S4X-KV v1` — 4.41 bpw KV Cache (`2.0x–3.6x` Kernel Decode Speedup vs BF16)

`S4X-KV v1` (`spec/KV_FORMAT.md`) compresses completed `64`-token pages with **zero Viterbi, zero SFU, and zero FP8/FP4 hardware dependencies** (`4.3125 bpw` / `3.71x` core sealed-page ratio in microbench JSONs; `4.41 bpw` / `3.63x` effective @16K including `4` BF16 sink + `128` BF16 recent window tokens). On `Qwen3-1.7B`, `S4X-KV v1` beats `FP8_E4M3` at `3K` (`KL 0.00155` vs `0.00211`), while `FP8_E4M3` retains lower KL at `4K` (`0.00227` vs `0.00447`) and `16K` (`0.00249` vs `0.00618`) with matching perplexity (`2.9538` vs `2.9552`, `BF16: 2.9442`) and `6.3x–10.0x` lower KL than `NVFP4_b16` (`0.03874` at `16K`) at half the KV footprint of `FP8`:
- **Keys (`4.50 bpw`):** Per-channel mean centering (`k_mu`) + `RHT-64` along the 64-token page + 4-bit `N(0,1)` Gaussian Lloyd-Max. Decode uses **`R64^T` linearity** (`1` FWHT-64 per 64-token page instead of `D` transforms).
- **Values (`4.125 bpw`):** Per-token `RHT-128` (`RHT-64` for `D=64`) + 4-bit Gaussian Lloyd-Max, with optional `v_skip_unrot=1` to feed `S4X-RPQ` `o_proj` directly without runtime unrotation.
- **Engine Support:** Verified **`vLLM V1`** `AttentionBackend` (`block_size=64`, `torch.compile` + `CUDAGraph` `0.0` diff) and **`TensorFold`** Zig CUDA Driver + `sm_86`/`sm_120` PTX bindings (`zig test` 2/2 pass).

<p align="center">
  <img src="assets/chart_kv_v1.svg" alt="S4X-KV v1 Quality and Real-Silicon Decode Speedup" width="780" />
</p>

| Metric (`H_q=32, H_kv=8, D=128`, `BF16` Q/Out) | `RTX 3060` (`sm_86`) | `RX 9060 XT` (`gfx1200`) |
|---|---|---|
| **Verification (`--verify`)** | `42/42 PASS`, `0-bit` seal mismatch, `0 B` spill | `49/49 PASS`, `0-bit` seal mismatch, `0 B` scratch spill |
| **Decode `bs=1, T=16K / 32K`** | **`139.0 µs` (`2.49x`)** / **`254.8 µs` (`2.59x`)** | **`87.1 µs` (`3.18x`)** / **`158.7 µs` (`3.18x`)** |
| **Decode `bs=8, T=2K / 32K`** | **`133.8 µs` (`2.48x`)** / **`1.95 ms` (`2.69x`)** | **`76.8 µs` (`3.59x`)** / **`1.11 ms` (`3.18x`, `261.6 GB/s`)** |
| **Write (`seal_page64`, `1` page = 64 tok)** | **`24.89 µs`** (`0.39 µs/tok`) | **`6.85 µs`** (`0.11 µs/tok`) |

*(Full 3K and 4K–16K quality, NIAH, and GPU latency tables: [`benchmarks/kv_cache_v1.md`](benchmarks/kv_cache_v1.md). For Pure C11 **`s4x_fused_moe_v1p1_sm86`** (`51.4–52.2 µs/layer` on `512E top-10`), **`s4x_kv_v1_dsa_sm86`** (`D=256` sparse MQA), and **`s4x_kv_tier_v1`** 3-Tier `O(1)` **`1M`-token NVMe offload** (`11.64 MiB` L1 VRAM, `0.00 MiB` L2 RAM, `98.8%` hidden Cold NVMe latency at `B=4`), see [`benchmarks/kv_tier_1m.md`](benchmarks/kv_tier_1m.md).)*

---

## Repository Layout

```text
s4x/
├── spec/
│   ├── FORMAT.md                       # Normative S4X-RPQ v1.1 weight specification
│   ├── KV_FORMAT.md                    # Normative S4X-KV v1 paged KV cache specification
│   ├── test_vectors_v1p1.json          # Deterministic weight test vectors (2.5–4.0 bpw)
│   └── kv_test_vectors_v1.json         # Deterministic KV page-64 test vectors (D=64/128/256)
├── reference/
│   ├── s4x_ref_decoder_v1p1.{h,c,py}   # C99/Python weight reference decoder & verifier
│   └── s4x_kv_ref_v1.{h,c,py}          # C99/Python KV reference encoder/decoder/decode oracle
├── kernels/
│   ├── s4x_v1p1_common.h               # Shared weight C-ABI enums
│   ├── s4x_kv_v1_common.h              # Shared KV C-ABI constants & pool descriptor
│   ├── s4x_kv_tier_v1.h                # Unified Pure C11 3-Tier VRAM/RAM/NVMe KV header
│   ├── cuda_sm86/
│   │   ├── s4x_gemm_v1p1_sm86.{h,cu}   # Ampere sm_86 Tuned GEMV/GEMM + RHT-64 + Native BF16 Decode
│   │   ├── s4x_fused_moe_v1p1_sm86.{h,cu} # Ampere sm_86 Fused 512E MoE + Bridge (0B spill)
│   │   ├── s4x_bench_v1p1_sm86.cu      # 800-case verifier & L2-flushed benchmark
│   │   ├── s4x_kv_v1_sm86.{h,cu}       # Ampere sm_86 S4X-KV seal & Split-KV paged decode (+PTX)
│   │   ├── s4x_kv_v1_dsa_sm86.{h,cu}   # Ampere sm_86 Sparse-Token/Page DSA S4X-KV (D=256 tc_mqa256)
│   │   ├── s4x_kv_tier_v1_sm86.cu      # Ampere sm_86 3-Tier O_DIRECT NVMe 1M KV manager
│   │   ├── bench_all_sm86.cu           # Unified Cold-L2 benchmark suite (Linear/MoE/KV/DSA)
│   │   ├── rtx3060_ceiling.cu          # Empirical GDDR6 & cuBLAS ceiling probe
│   │   ├── s4x_kv_bench_v1_sm86.cu     # KV verifier & RTX 3060 benchmark
│   │   └── test_s4x_{fused_moe,kv_dsa,kv_tier}_sm86.cu # Standalone CUDA unit & parity tests
│   ├── cuda_sm121/
│   │   ├── s4x_gemm_v1p1_sm121.{h,cu}  # Blackwell sm_121 (GB10) 0-spill Weight GEMV/GEMM
│   │   ├── s4x_fused_moe_v1p1_sm121.{h,cu} # Blackwell sm_121 Fused 512E MoE
│   │   ├── s4x_kv_v1_sm121.{h,cu}      # Blackwell sm_121 S4X-KV paged decode (tc_mqa256)
│   │   ├── s4x_kv_v1_dsa_sm121.{h,cu}  # Blackwell sm_121 Sparse DSA S4X-KV (D=256)
│   │   └── gb10_ceiling.cu, bench_all_sm121.cu, verify_sm121_extra.cu
│   └── rocm_gfx1200/
│       ├── s4x_gemm_v1p1_gfx1200.{h,hip} # RDNA 4 gfx1200 Wave32 WMMA INT8 Weight kernels
│       ├── s4x_bench_v1p1_gfx1200.hip  # 800-case verifier & hipBLASLt benchmark
│       ├── s4x_kv_v1_gfx1200.{h,hip}   # RDNA 4 gfx1200 Wave32 S4X-KV seal & Split-KV decode
│       ├── s4x_kv_tier_v1_gfx1200.hip  # RDNA 4 gfx1200 3-Tier O_DIRECT NVMe 1M KV manager
│       └── s4x_kv_bench_v1_gfx1200.hip # KV verifier & RX 9060 XT benchmark
├── quantizer/
│   ├── s4x_trellis_encoder.py          # Standalone S4X-RPQ v1.1 Viterbi encoder (CUDA/C99/Python)
│   ├── s4x_exporter.py                 # 256 B-aligned .safetensors writer & manifest generator
│   ├── cli.py                          # Layer-by-layer HuggingFace model quantization CLI
│   └── test_quantizer.py               # Automated CPU 0-bit parity & 256 B alignment test suite
├── adapters/
│   ├── vllm/s4x_rpq_cuda/              # vLLM V1 CUDA sm_86 Weight + MoE + S4X-KV4 + 3-Tier NVMe plugin
│   ├── vllm/s4x_rpq_vllm/              # vLLM S4X-RPQ weight plugin (ROCm gfx1200 + fused W8A16 lm_head)
│   ├── vllm/s4x_kv_vllm/               # vLLM V1 AttentionBackend + PyTorch SymInt custom ops
│   └── tensorfold/                     # TensorFold Zig CUDA Driver + C-ABI FFI bindings
├── benchmarks/
│   ├── rtx3060_120w_sm86.md            # Full RTX 3060 120 W weight & Gemma-4 quality report
│   ├── rx9060xt_gfx1200.md             # Full AMD RX 9060 XT RDNA 4 weight benchmark report
│   ├── e2e_vllm_rx9060xt.md            # Live E2E vLLM 21B (+MTP) dual-serving report on RX 9060 XT 16 GB
│   ├── kv_cache_v1.md                  # Full S4X-KV v1 quality & CUDA/ROCm speed report
│   ├── kv_tier_1m.md                   # Fused MoE, Sparse DSA KV & 3-Tier 1M NVMe offload report
│   └── data/                           # Raw JSON measurements, PTX/ISA audits & logs
├── Makefile
├── LICENSE                             # Apache License 2.0
└── NOTICE
```

---

## Quickstart

### 1. Verify C99 & Python Reference Decoders (macOS / Linux, no GPU required)
```bash
make test
```
Compiles `reference/s4x_ref_decoder_v1p1.c`, verifies `0`-bit mismatch against `reference/s4x_ref_decoder_v1p1.py`, and checks all SHA-256 / FNV-1a hashes against `spec/test_vectors_v1p1.json`.

### 2. Build & Verify NVIDIA Ampere (`sm_86`) Weight & KV Kernels
```bash
make verify-sm86
make verify-kv-sm86
make ptx-kv-sm86   # TensorFold PTX export (or make ptx-kv-sm120)
```
Builds `libs4x_gemm_v1p1_sm86.so` / `libs4x_kv_v1_sm86.so` and runs full verification (`800/800` weight + `42/42` KV checks, `0 B` spill).

### 3. Build & Verify AMD RDNA 4 (`gfx1200`) Weight & KV Kernels
```bash
make verify-gfx1200
make verify-kv-gfx1200
```
Builds `libs4x_gemm_v1p1_gfx1200.so` / `libs4x_kv_v1_gfx1200.so` via `hipcc --offload-arch=gfx1200` and runs full verification (`800/800` weight + `49/49` KV checks, `0 B` scratch spill).

---

## Roadmap

- [x] `S4X-RPQ v1.1` normative spec, C99/Python reference decoders, deterministic test vectors
- [x] NVIDIA Ampere (`sm_86`) `0`-spill CUDA GEMV/GEMM kernels + Fused RHT-128 epilogue
- [x] AMD RDNA 4 (`gfx1200`) `0`-spill Wave32 `WMMA INT8` HIP kernels (`kernels/rocm_gfx1200/`)
- [x] `S4X-KV v1` (`4.41 bpw`) KV cache spec, CUDA `sm_86` + ROCm `gfx1200` kernels, `vLLM V1` & `TensorFold` adapters
- [x] Standalone `v1.1` Viterbi quantizer & `256 B`-aligned `.safetensors` exporter (`quantizer/`)
- [x] `S4X-RPQ` `vLLM` ROCm `gfx1200` weight plugin (`adapters/vllm/s4x_rpq_vllm/`, verified `21B + MTP` dual-serving on `16 GB` RX 9060 XT)
- [x] Pure C11 `s4x_fused_moe_v1p1_sm86`, `s4x_kv_v1_dsa_sm86`, and `s4x_kv_tier_v1` 3-Tier `1M`-token offload (`CUDA sm_86` + `ROCm gfx1200`)
- [x] NVIDIA Blackwell (`sm_121` / DGX Spark GB10) & Tuned Ampere (`sm_86`) `0`-spill kernel suites (`kernels/cuda_sm121/`, `kernels/cuda_sm86/`), `RHT-64` fallback, `vLLM` CUDA `sm_86` plugin (`adapters/vllm/s4x_rpq_cuda/`), and E2E `NemoChonk-95B` `384K` Weight+KV+3-Tier serving on `4× RTX 3060`

---

## Theoretical References

- Marcellin, M. W., & Fischer, T. R. (1990). *Trellis Coded Quantization of Memoryless and Gauss-Markov Sources*. IEEE Transactions on Communications.
- Cranley, R., & Patterson, T. N. L. (1976). *Randomization of Number Theoretic Methods for Multiple Integration*. SIAM Journal on Numerical Analysis.
- Tseng, A., et al. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* / *QTIP: Quantization with Trellises and Incoherence Processing*.
- FIPS PUB 180-4 (SHA-256 fractional square-root prime constants).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
