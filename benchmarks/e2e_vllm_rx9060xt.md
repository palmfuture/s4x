# E2E vLLM Dual-Serving Benchmark: AMD Radeon RX 9060 XT (16 GB)

**21B active/resident parameters served simultaneously on a single 15.92 GiB consumer GPU (`vLLM 0.35.0 ROCm`, `FP8` KV cache, `speculative_config=None`).**

![E2E vLLM Dual-Serving on AMD RX 9060 XT 16 GB](../assets/chart_e2e_rx9060xt.svg)

Raw machine-readable results are stored in [`data/e2e_dual_rx9060xt_vllm.json`](data/e2e_dual_rx9060xt_vllm.json).

---

## 1. Hardware & Co-Resident Deployment Topology

| Component | Configuration |
|---|---|
| **GPU** | AMD Radeon RX 9060 XT 16 GB (`gfx1200`, RDNA 4, `15.922 GiB` usable VRAM, `320 GB/s` GDDR6 peak) |
| **Runtime** | `vLLM 0.35.0 ROCm`, `FP8` KV cache for both containers, `speculative_config=None` |
| **Model A (`:8891`)** | `Qwen3.5-9B Hybrid Classifier` (`S4X-RPQ v1.1`, `4.0 bpw`, 24 GatedDeltaNet + 8 GQA + BF16 classification head, `5.42 GiB` weights, `32K` max context, `FP8` KV) — joint-schema 10-category classification endpoint |
| **Model B (`:8893`)** | `Gemma-4-12B Instruct` (`S4X-RPQ v1.1`, `3.0 bpw`, 40 sliding + 8 full attention layers, `5.34 GiB` weights, `16K` max context, `FP8` KV) — OpenAI-compatible chat completions endpoint |
| **Combined Footprint** | **`21B` active/resident parameters** co-resident in **`15.392 GiB` peak VRAM (`96.67%`)** — `0.530 GiB` headroom, `0` OOMs |

### Why S4X-RPQ v1.1 Enables Dual-Serving on 16 GB

| Configuration | Model A VRAM | Model B VRAM | Combined Peak VRAM | Co-Resides in `15.92 GiB`? |
|---|---:|---:|---:|:---:|
| Prior Solo Baselines (`FP8` + `W4A16`) | `13.76 GiB` | `12.75 GiB` | `26.51 GiB` *(sum)* | No (`-10.59 GiB` deficit) |
| **S4X-RPQ v1.1 Dual-Serve (Baseline Eager)** | `5.42 GiB` weights | `5.34 GiB` weights | `15.911 GiB` (`99.93%`) | Yes |
| **S4X-RPQ v1.1 Dual-Serve (Tuned v2)** | `5.42 GiB` weights | `5.34 GiB` weights | **`15.392 GiB` (`96.67%`)** | **Yes (`0.530 GiB` free)** |

---

## 2. Optimization Stack & Fused W8A16 `lm_head` Microbenchmark

We compare two full end-to-end dual-serving runs on the identical hardware and model checkpoints:

1. **Baseline Eager:** Eager PyTorch execution (no `VLLM_COMPILE`, no HIPGraph capture), chunked FP32 PyTorch loop for the `262,144 × 3,840` W8A16 `lm_head`.
2. **Tuned v2:**
   - **Fused HIP W8A16 `lm_head`** (`torch.ops.s4x.int8_linear`, 1-pass coalesced `uint4` loads)
   - **`VLLM_COMPILE`** graph compilation
   - **`PIECEWISE` HIPGraph** capture for batch sizes `[1, 2, 4, 8]`
   - **`a8_tok` Mode 6** quantized GEMM dispatch on `gfx1200`

### W8A16 `lm_head` Microbenchmark (`262,144 × 3,840`, `BF16` Activation, RX 9060 XT)

| Implementation | Batch `M` | Latency (`ms`) | Effective BW (`GB/s`) | `%` of `320 GB/s` Peak | Speedup | Cosine vs Ref |
|---|---:|---:|---:|---:|---:|---:|
| Chunked FP32 PyTorch Loop *(Before)* | `1` | `70.25` | `14.3` | `4.5%` | `1.00x` | `1.0000000` |
| **`torch.ops.s4x.int8_linear` *(After)*** | **`1`** | **`3.17`** | **`317.3`** | **`99.2%`** | **`22.16x`** | **`1.0000000`** |
| `torch.ops.s4x.int8_linear` *(After)* | `4` | `3.22` | `313.0` | `97.8%` | — | `1.0000000` |
| `torch.ops.s4x.int8_linear` *(After)* | `8` | `4.77` | `211.0` | `65.9%` | — | `1.0000000` |

Eliminating the `70.25 ms` per-token `lm_head` bottleneck (down to `3.17 ms`, hitting `99.2%` of hardware GDDR6 bandwidth) plus removing eager Python launch overhead via `PIECEWISE` HIPGraphs drove a **`3.0x–4.1x`** end-to-end throughput uplift on Gemma-4-12B.

---

## 3. Model B — `Gemma-4-12B Instruct` (`3.0 bpw`) Solo Benchmarks

*Measured on `:8893` while Model A (`:8891`) remained loaded and co-resident in VRAM.*

### 3.1 Concurrency Sweep (`128` completion tokens/request)

| Concurrency | Metric | Baseline Eager | Tuned v2 | Speedup |
|---|---|---:|---:|---:|
| `C=1` *(Phase-2 initial, 2 reqs)*\* | Per-user decode (`tok/s`) | `10.64` | **`26.29`** | `2.47x` |
| | Aggregate decode (`tok/s`) | `10.54` | **`25.98`** | `2.46x` |
| | TTFT `p50` / `p95` (`ms`) | `196.98` / `240.78` | **`92.03` / `105.54`** | `2.14x` |
| | ITL `p50` / `p95` (`ms`) | `94.04` / `94.06` | **`38.07` / `38.81`** | `2.47x` |
| **`C=1` *(Post-warmup steady-state)***\* | **Decode (`tok/s`, Thai / EN / Code)** | `10.63 / 10.64 / 10.61` | **`43.74 / 43.98 / 43.81`** | **`4.11x–4.13x`** |
| | **TTFT (`ms`, Thai / EN / Code)** | `124.42 / 122.75 / 214.00` | **`51.64 / 51.07 / 69.42`** | **`2.40x–3.08x`** |
| `C=4` *(4 reqs)* | Per-user decode (`tok/s`) | `8.05` | **`22.81`** | `2.83x` |
| | Aggregate decode (`tok/s`) | `27.15` | **`88.22`** | **`3.25x`** |
| | TTFT `p50` / `p95` (`ms`) | `3,088.61` / `3,088.81` | **`271.25` / `271.42`** | **`11.39x`** |
| | ITL `p50` / `p95` (`ms`) | `124.14` / `124.66` | **`43.56` / `44.53`** | `2.85x` |
| `C=8` *(8 reqs)* | Per-user decode (`tok/s`) | `7.36` | **`23.25`** | `3.16x` |
| | Aggregate decode (`tok/s`) | `57.29` | **`173.87`** | **`3.03x`** |
| | TTFT `p50` / `p95` (`ms`) | `675.19` / `675.76` | **`468.40` / `468.86`** | `1.44x` |
| | ITL `p50` / `p95` (`ms`) | `135.42` / `137.31` | **`42.68` / `44.44`** | `3.17x` |

*\*Methodological note on `C=1`: The initial Phase-2 `C=1` sweep (`26.29 tok/s`, `92.03 ms` TTFT) executed while Triton JIT compilation was still warming up. Immediately afterward, post-warmup `C=1` measurements reached **`41.43–41.54 tok/s`** after `2.6K–5.1K` prompts and **`43.74 / 43.98 / 43.81 tok/s`** (`51.64 / 51.07 / 69.42 ms` TTFT) across Thai, English, and Code sanity prompts.*

### 3.2 Long-Prompt Prefill & Post-Prefill Decode (`C=1`)

| Prompt Length | Baseline TTFT (`ms`) | Tuned v2 TTFT (`ms`) | Baseline Prefill (`tok/s`) | Tuned v2 Prefill (`tok/s`) | Baseline Decode (`tok/s`) | Tuned v2 Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `2,602` tokens (`~2K`) | `1,803.08` | **`1,408.04`** | `1,443.1` | **`1,848.0`** (`1.28x`) | `10.53` | **`41.54`** (`3.94x`) |
| `5,142` tokens (`~4K`) | `3,481.20` | **`2,856.70`** | `1,477.1` | **`1,800.0`** (`1.22x`) | `10.52` | **`41.43`** (`3.94x`) |

---

## 4. Model A — `Qwen3.5-9B Hybrid Classifier` (`4.0 bpw`) Solo & Quality Parity

*Measured on `:8891` (joint-schema classification endpoint) while Model B (`:8893`) remained loaded and co-resident in VRAM.*

### 4.1 Concurrency Sweep & Long-Prompt Classification Latency

| Workload | Baseline Eager | Tuned v2 | Speedup |
|---|---:|---:|---:|
| `C=1` (4 reqs) — Throughput / `p50` / `p95` | `2.11 req/s` / `473.47 ms` / `476.12 ms` | **`2.97 req/s`** / **`317.51 ms`** / **`381.57 ms`** | **`1.41x`** (`1.49x` p50) |
| `C=4` (8 reqs) — Throughput / `p50` / `p95` | `2.07 req/s` / `1,545.57 ms` / `2,384.36 ms` | **`3.28 req/s`** / **`986.96 ms`** / **`1,490.42 ms`** | **`1.58x`** (`1.57x` p50) |
| `C=8` (16 reqs) — Throughput / `p50` / `p95` | `2.08 req/s` / `3,613.58 ms` / `4,214.29 ms` | **`3.33 req/s`** / **`2,241.48 ms`** / **`2,634.90 ms`** | **`1.60x`** (`1.61x` p50) |
| `~2K` Prompt Prefill Latency (`C=1`) | `1,283.66 ms` | **`827.83 ms`** | **`1.55x`** |
| `~4K` Prompt Prefill Latency (`C=1`) | `2,213.74 ms` | **`1,416.49 ms`** | **`1.56x`** |

### 4.2 37-Case 10-Category Classifier Parity vs BF16

Live end-to-end evaluation against the full BF16 reference on the 37-case 10-category classification suite:

| Run | Passed | Accuracy | Decision Flips vs BF16 | Mean Prob. Delta | Max Prob. Delta | `p50` Latency (`ms`) | `p95` Latency (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Eager | `37 / 37` | `100.0%` | **`0`** | `0.00729` | `0.0967` | `1,174.6` | `1,420.0` |
| **Tuned v2** | **`37 / 37`** | **`100.0%`** | **`0`** | **`0.00739`** | **`0.1069`** | **`792.2`** (`1.48x`) | **`950.9`** (`1.49x`) |

---

## 5. Simultaneous Dual-Serving Stress Test (`21B` Active Concurrently)

Both endpoints were driven simultaneously on the same RX 9060 XT 16 GB GPU:
- **Model A (`:8891`):** `16` joint-schema classification requests at `C=4`
- **Model B (`:8893`):** `8` chat completion requests (`128` output tokens each) at `C=4`

| Metric | Baseline Eager | Tuned v2 | Speedup / Notes |
|---|---:|---:|---:|
| **Combined Wall Time** | `33.493 s` | **`12.383 s`** | **`2.70x` faster** |
| **Peak GPU VRAM (`sysfs`)** | `15.911 GiB` (`99.93%`) | **`15.392 GiB` (`96.67%`)** | **`-0.519 GiB`** (`0.530 GiB` free) |
| **Model A Throughput (`C=4`, 16 reqs)** | `1.04 req/s` | **`2.75 req/s`** | **`2.64x`** (`83.8%` of solo `C=4`) |
| Model A Latency `p50` / `p95` (`ms`) | `3,543.19` / `4,826.46` | **`1,293.08` / `1,787.12`** | **`2.74x` / `2.70x` faster** |
| Model A Sub-workload Wall (`s`) | `15.338 s` | **`5.818 s`** | `2.64x` faster |
| **Model B Agg. Decode (`C=4`, 8×128t)** | `30.57 tok/s` | **`82.70 tok/s`** | **`2.71x`** (`93.7%` of solo `C=4`) |
| **Model B Per-User Decode (`tok/s`)** | `8.00 tok/s` | **`25.57 tok/s`** | **`3.20x`** |
| Model B TTFT `p50` / `p95` (`ms`) | `345.13` / `685.93` | **`207.92` / `557.66`** | `1.66x` p50 faster |
| Model B ITL `p50` (`ms`) | `128.11 ms` | **`46.19 ms`** | `2.77x` faster |

Under full simultaneous dual-model load, Tuned v2 retains **`93.7%`** of Gemma-4-12B's solo `C=4` aggregate decode speed (`82.70` vs `88.22 tok/s`) while simultaneously serving `Qwen3.5-9B` classification at **`2.75 req/s`** (`83.8%` of its solo `C=4` throughput) with zero OOMs and zero parity flips.

---

## 6. Methodological Notes

- **KV Cache & Decoding Mode:** Both vLLM containers ran with **`FP8` KV cache** and **`speculative_config=None`** (pure autoregressive decode on Model B; single-pass classification on Model A).
- **Warmup Distinction:** On Tuned v2, the initial Phase-2 `C=1` sweep (`26.29 tok/s`, `92.03 ms` TTFT) included initial Triton JIT compilation overhead. Post-warmup `C=1` throughput was independently measured across long-prompt decode (`41.54 / 41.43 tok/s`) and multilingual/code sanity prompts (`43.74 / 43.98 / 43.81 tok/s`, `51.64 / 51.07 / 69.42 ms` TTFT).
- **VRAM Telemetry:** Memory usage was sampled directly from Linux kernel `sysfs` GPU VRAM counters (`17,095,983,104` bytes = `15.922 GiB` total) throughout idle, solo, and simultaneous dual-serving phases (`26–208` samples per phase).

---

## 7. MTP Speculative Decoding Dual-Serve & Draft Model A/B (`Gemma-4-12B + MTP K=2` + `9B 3.0 bpw`)

Pairing `Gemma-4-12B (3.0 bpw)` with its native `4`-layer MTP assistant (`num_speculative_tokens = 2`, `FP8` KV cache, `--kv-cache-memory=966367641` = `24,390` tokens, full backbone + draft `PIECEWISE` HIPGraphs) alongside `Qwen3.5-9B Hybrid Classifier (3.0 bpw)` (`4.60 GiB` weights, `32K` max context) fits inside **`15.22 / 15.92 GiB (95.6%)`** with **`0.23 GiB` GTT** (zero spill).

### 7.1 Draft Model A/B (`BF16` vs `S4X 4.0 bpw` Assistant, Solo `GMU = 0.55`, Identical Prompts)

| MTP Assistant Variant | Loaded VRAM (Main + Draft) | Available KV (`GMU=0.55`) | Acceptance Rate (`K=2`) | `C=1` EN / TH / Code Decode (`tok/s`) |
|---|---:|---:|---:|---|
| No MTP (`Tuned v2`) | `5.34 GiB` | `~2.4 GiB` | — | `43.98 / 43.74 / 43.81` |
| **`BF16` Assistant (`807 MB`)** | `6.12 GiB` (`+0.78 GiB`) | `1.41 GiB` (`38,282` tok) | **`70.6%`** (`2.41` tok/step) | **`67.37 / 71.51 / 81.99`** (`1.53x–1.87x`) |
| `S4X 4.0 bpw` Assistant (`332 MB`) | **`5.66 GiB`** (`+0.32 GiB`) | **`1.67 GiB`** (`45,387` tok) | `70.1%` (`2.40` tok/step) | `45.79 / 48.27 / 53.30` |

*Finding:* Quantizing the 4-layer `hidden=1024` draft model to `S4X 4.0 bpw` preserves acceptance rate (`70.1%` vs `70.6%`) and saves `0.46 GiB` VRAM, but small-shape `M=1` `hipBLASLt` BF16 runs faster for the `1024`-dim assistant. Pairing **`BF16` MTP** with **`9B 3.0 bpw`** achieves the highest end-to-end dual-serving speed.

### 7.2 Full Co-Resident Dual-Serve Results (`15.22 / 15.92 GiB`, Zero GTT Spill)

| Workload (`RX 9060 XT 16 GB`, Co-Resident) | Tuned v2 (No MTP) | **Tuned v3 (`BF16` MTP `K=2` + `9B 3.0 bpw`)** | Gain |
|---|---:|---:|---:|
| **Combined Peak VRAM (21B + MTP)** | `15.39 GiB (96.7%)` | **`15.22 GiB (95.6%)`** (`GTT 0.23 GiB`) | `-0.17 GiB` |
| **Gemma-4-12B `C=1` EN / TH / Code** | `43.98 / 43.74 / 43.81 tok/s` | **`67.54 / 71.26 / 81.97 tok/s`** | **`1.54x – 1.87x`** |
| **Gemma-4-12B `C=4` Solo Aggregate** | `88.22 tok/s` (`22.81`/user) | **`165.89 tok/s`** (`41.47`/user, TTFT `148 ms`) | **`1.88x`** |
| **Gemma-4-12B `C=8` Solo Aggregate** | `173.87 tok/s` (`23.25`/user) | **`284.52 tok/s`** (`35.56`/user, TTFT `219 ms`) | **`1.64x`** |
| **9B Classifier Solo 5Q (`C=1` / `C=4`)** | `317.5 ms` / `3.28 req/s` | **`142.8 ms` (`6.79 req/s`)** / **`7.03 req/s`** | **`2.22x` / `2.14x`** |
| **Simultaneous Dual-Load (`C=4` Each)** | `82.70 tok/s` + `2.75 req/s` | **`120.25 tok/s`** (`30.1`/user) + `2.25 req/s` | **`1.45x` Chat** |

