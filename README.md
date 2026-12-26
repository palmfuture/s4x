# S4X (`S4X-RPQ`)

**Stratified Random-Phase Vector Trellis Quantization & Zero-SFU GPU Inference Kernels**

`S4X-RPQ` (`s4x-rpq-v1.1`) is a clean-room sub-4-bit LLM quantization format and inference kernel family designed to deliver **high-accuracy `2.5–4.0 bpw` compression** together with **fast, hardware-native `INT8` Tensor Core / WMMA execution** on consumer and workstation GPUs.

---

## Highlights

- **Zero SFU Instructions:** Both the Viterbi quantizer and GPU inference decoder use `0` Special Function Unit ops (`logf`, `expf`, `sqrtf`, `fdiv`). All Gaussian quantile mappings use compact precomputed symmetric `int8` tables (`256 B` for `2.5–3.5 bpw`, `1,024 B` for `4.0 bpw`).
- **4D Tail-Biting Vector Trellis (`V = 4`, `L = 14`, `0`-bit tail overhead):** Each 1,024-weight (`16 × 64`) strip supports `O(1)` parallel warp decoding via a single-multiply SHA-256 fractional sqrt-prime mixer (`H1`) and coalesced `uint4` loads.
- **Two-Sided Orthogonal Rotation (`RHT-128`) with Fused Epilogue:** Input rotation + dynamic `INT8` quantization (`a8_tok` / `a8_b128`) and in-register output unrotation cut end-to-end rotation overhead to **`+1.3% – 5.7%`** on large GEMMs.
- **Single Checkpoint Across GPUs & Tensor Parallelism:** `256 B`-aligned `.safetensors` layout slices cleanly across `TP = 1, 2, 4` and targets NVIDIA Ampere (`sm_86`), AMD RDNA 4 (`gfx1200`), and NVIDIA Blackwell (`sm_121`, planned) from the same quantized weights.
- **Standalone C-ABI Kernel Library:** `libs4x_gemm_v1p1_sm86.so` has zero framework dependencies and wraps cleanly into `vLLM`, `SGLang`, `1CatRT`, or custom C++/Rust runtimes.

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

*(Best-of-dispatch sweep across modes & split-K; default auto-dispatch is tuned to match these winners. On `Clef_mlp_up_12288x4096`, `3.5 bpw` Decode reaches **`84.5 µs` / `260.9 GB/s` (`81.5% MBU`)**, and `3.0 bpw` reaches **`82.3 µs` / `229.8 GB/s` (`71.8% MBU`)**.)*

---

## Model Quality (`Gemma-4-E2B-it` Multilingual Eval)

<p align="center">
  <img src="assets/chart_quality_e2b.svg" alt="Gemma-4-E2B-it KL Divergence vs BF16" width="780" />
</p>

---

## Repository Layout

```text
s4x/
├── spec/
│   ├── FORMAT.md                    # Normative S4X-RPQ v1.1 specification
│   └── test_vectors_v1p1.json       # Deterministic bit-exact test vectors (2.5–4.0 bpw)
├── reference/
│   ├── s4x_ref_decoder_v1p1.h       # C99 reference decoder header
│   ├── s4x_ref_decoder_v1p1.c       # C99 reference decoder + self-test
│   └── s4x_ref_decoder_v1p1.py      # Zero-dependency Python reference verifier
├── kernels/
│   ├── s4x_v1p1_common.h               # Shared backend-neutral C-ABI enums
│   ├── cuda_sm86/
│   │   ├── s4x_gemm_v1p1_sm86.h        # Standalone C-ABI header (Ampere)
│   │   ├── s4x_gemm_v1p1_sm86.cu       # Ampere sm_86 Decode/Prefill + Fused RHT-128 kernels
│   │   └── s4x_bench_v1p1_sm86.cu      # Bit-exact verifier & L2-flushed microbenchmark harness
│   └── rocm_gfx1200/
│       ├── s4x_gemm_v1p1_gfx1200.h     # Standalone C-ABI header (RDNA 4)
│       ├── s4x_gemm_v1p1_gfx1200.hip   # RDNA 4 gfx1200 Wave32 WMMA INT8 + Fused RHT-128 kernels
│       └── s4x_bench_v1p1_gfx1200.hip  # Bit-exact verifier & hipBLASLt benchmark harness
├── benchmarks/
│   ├── rtx3060_120w_sm86.md            # Full RTX 3060 120 W & Gemma-4 quality report
│   ├── rx9060xt_gfx1200.md             # Full AMD RX 9060 XT RDNA 4 benchmark report
│   └── data/                           # Raw benchmark JSON, PTX/ISA audits, and verification logs
├── Makefile
├── LICENSE                          # Apache License 2.0
└── NOTICE
```

---

## Quickstart

### 1. Verify C99 & Python Reference Decoders (macOS / Linux, no GPU required)
```bash
make test
```
Compiles `reference/s4x_ref_decoder_v1p1.c`, verifies `0`-bit mismatch against `reference/s4x_ref_decoder_v1p1.py`, and checks all SHA-256 / FNV-1a hashes against `spec/test_vectors_v1p1.json`.

### 2. Build & Verify NVIDIA Ampere (`sm_86`) Kernels
```bash
make verify-sm86
```
Builds `build/libs4x_gemm_v1p1_sm86.so` and `build/s4x_bench_v1p1_sm86`, prints `--ptxas-options=-v` register/spill/SMEM stats, and runs bit-exact verification across all 4 bitrates (`2.5 / 3.0 / 3.5 / 4.0 bpw`).

### 3. Build & Verify AMD RDNA 4 (`gfx1200`) Kernels
```bash
make verify-gfx1200
```
Builds `build/libs4x_gemm_v1p1_gfx1200.so` and `build/s4x_bench_v1p1_gfx1200` via `hipcc --offload-arch=gfx1200`, audits register/scratch/LDS usage, and runs `144/144` bit-exact verification across all 4 bitrates.

---

## Roadmap

- [x] `S4X-RPQ v1.1` normative spec, C99/Python reference decoders, deterministic test vectors
- [x] NVIDIA Ampere (`sm_86`) `0`-spill CUDA GEMV/GEMM kernels + Fused RHT-128 epilogue
- [x] AMD RDNA 4 (`gfx1200`) `0`-spill Wave32 `WMMA INT8` HIP kernels (`kernels/rocm_gfx1200/`)
- [ ] Standalone `v1.1` CUDA Viterbi quantizer & `256 B`-aligned `.safetensors` exporter (`quantizer/`)
- [ ] `vLLM` custom quantization op integration (`CUDA` & `ROCm`) + MoE fused kernel

---

## Theoretical References

- Marcellin, M. W., & Fischer, T. R. (1990). *Trellis Coded Quantization of Memoryless and Gauss-Markov Sources*. IEEE Transactions on Communications.
- Cranley, R., & Patterson, T. N. L. (1976). *Randomization of Number Theoretic Methods for Multiple Integration*. SIAM Journal on Numerical Analysis.
- Tseng, A., et al. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks* / *QTIP: Quantization with Trellises and Incoherence Processing*.
- FIPS PUB 180-4 (SHA-256 fractional square-root prime constants).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
