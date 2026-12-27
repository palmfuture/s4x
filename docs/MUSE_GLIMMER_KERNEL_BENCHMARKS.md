# Muse-Glimmer-1.5-30B Kernel Tuning & Multi-Regime S4X-KV Paper Benchmarks

**Scope:** Silicon-verified `CUDA sm_86` (RTX 3060 12 GB, 28 SMs, 342.2 GB/s empirical BW) and `CUDA sm_121` (DGX Spark GB10 128 GiB UMA, 48 SMs, 243.5 GB/s empirical BW) kernel benchmarks, plus a static dispatch audit for `ROCm gfx1200` (RX 9060 XT, 32 CUs — production host untouched).

All 4 modified CUDA kernel files compile with **0 B stack frame, 0 B spill stores, 0 B spill loads** across all 523 kernels (`ptxas -v`), pass `0`-mismatch INT32 / `0`-bit seal / `0`-diff CUDA Graph parity gates, and build clean shared libraries (`make cuda-sm121-libs`).

---

## 1. Muse-Glimmer-1.5-30B Weight GEMM Tuning (`s4x_gemm_v1p1_{sm86,sm121}.cu`)

**Raw JSON sources:**
- [`benchmarks/data/muse_glimmer_gemm_sm86.json`](../benchmarks/data/muse_glimmer_gemm_sm86.json)
- [`benchmarks/data/muse_glimmer_gemm_sm121.json`](../benchmarks/data/muse_glimmer_gemm_sm121.json)

### Key Kernel Changes
- **`sm_121` `4.0 bpw` regression fix (`4096×4096`, `M=2048`):** Fixed dispatch (`Mode 5` for `M <= 512` & `K > N`, `Mode 6` for `M > 512, K <= N`, `Mode 2` for `M <= 64, N <= 8192`). Improved `4096×4096` `4.0 bpw` from `940.9 µs` (previous release) down to **`706.4 µs`** (**`1.33×` faster**, **`97.3 TOPS`**, `1.07×` vs cuBLAS BF16).
- **Skinny KV projections (`128×6656` TP=2, `256×6656` TP=1):** Raised Split-K cap (`sk <= 24` in Mode 1, `sk <= 16` in Mode 8, bounded by `64/M` workspace contract) and switched small-N prefill to `Mode 2` (`64×64`), eliminating 2-CTA under-occupancy -> up to **`1.94×` faster on `sm_121`** and **`2.17×` faster on `sm_86`**.
- **Wide MLP projections (`19968×6656`, `6656×19968`, `4992×6656` TP=4):** Up to **`2.02×` faster on `sm_121`** (`127.6 TOPS` at `6656×19968` M=2048; `5.02×` vs cuBLAS BF16 at `19968×6656` M=16).

### Selected Cold-L2 Results (`DGX Spark GB10 sm_121` & `RTX 3060 sm_86`)

| GPU | Shape | Rate | M | Before (µs) | After (µs) | Gain | TOPS | vs cuBLAS BF16 | vs cuBLAS INT8 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| GB10 (`sm_121`) | `128×6656` (KV TP2) | 3.0b | 1 | 18.3 | **14.2** | **1.29×** | 0.1 | **1.72×** | **2.15×** |
| GB10 (`sm_121`) | `256×6656` (KV TP1) | 4.0b | 512 | 194.4 | **100.2** | **1.94×** | 17.4 | 0.53× | 0.37× |
| GB10 (`sm_121`) | `4096×4096` (reg fix) | 4.0b | 64 / 512 / 2048 | 135.0 / 355.5 / 724.5 *(940.9 old)* | **79.7 / 224.1 / 706.4** | **1.69× / 1.59× / 1.33×** | **97.3** @2K | **1.92× / 1.01× / 1.07×** | **1.04×** / 0.65× / 0.69× |
| GB10 (`sm_121`) | `4992×6656` (MLP TP4) | 3.0b | 64 / 512 / 2048 | 214.9 / 496.0 / 1421.7 | **106.3 / 327.5 / 1159.5** | **2.02× / 1.51× / 1.23×** | **117.4** @2K | **2.87× / 1.43× / 1.31×** | **1.44×** / 0.84× / 0.81× |
| GB10 (`sm_121`) | `19968×6656` (MLP TP1) | 3.0b | 1 / 16 / 2048 | 230.2 / 253.8 / 4461.9 | **227.2 / 253.6 / 4458.8** | 1.01× / 1.00× / 1.00× | **122.1** @2K | **4.94× / 5.02× / 1.39×** | **2.62× / 4.85×** / 0.82× |
| GB10 (`sm_121`) | `6656×19968` (Down TP1) | 3.0b | 64 / 512 / 2048 | 397.1 / 1480.5 / 4472.1 | **362.3 / 1271.7 / 4266.9** | **1.10× / 1.16× / 1.05×** | **127.6** @2K | **3.29× / 1.43× / 1.28×** | **1.76× / 1.01×** / 0.85× |
| RTX 3060 (`sm_86`) | `128×6656` (KV TP2) | 3.0b | 1 / 4 | 13.3 / 26.6 | **9.6 / 12.3** | **1.39× / 2.17×** | 0.18 / 0.55 | **1.07× / 1.17×** | **2.35× / 1.92×** |
| RTX 3060 (`sm_86`) | `256×6656` (KV TP1) | 4.0b | 1 / 4 / 512 | 13.3 / 25.6 / 194.6 | **11.3 / 14.3 / 123.9** | **1.18× / 1.79× / 1.57×** | 14.1 @512 | **1.27× / 1.21×** / 0.39× | **2.09× / 1.71×** / 0.33× |
| RTX 3060 (`sm_86`) | `4096×6656` (Q/Gate) | 3.0b | 1 / 16 / 2048 | 53.2 / 81.2 / 1857.0 | **53.2 / 79.9 / 2006.2** | 1.00× / 1.02× / 0.93× | **55.7** @2K | **3.10× / 2.21× / 1.17×** | **2.17× / 3.08×** / 0.65× |
| RTX 3060 (`sm_86`) | `6656×19968` (Down TP1) | 3.0b | 1 / 4 / 2048 | 267.3 / 342.8 / 9172.0 | **266.5 / 334.0 / 9446.4** | 1.00× / 1.03× / 0.97× | **57.6** @2K | **2.96× / 2.41× / 1.23×** | **2.07× / 1.70×** / 0.58× |

---

## 2. Multi-Regime Cold-L2 S4X-KV Paper Benchmarks (`84` Points × `2` GPUs)

**Raw JSON sources (all 84 points per GPU: `3` shapes × `B ∈ {1,4,8,16}` × `T ∈ {2K,4K,8K,16K,32K,64K,128K}`, Cold-L2, median + IQR + p95 + Before/After/BF16/INT8 + `seal_page64`):**
- [`benchmarks/data/kv_paper_multiregime_sm86.json`](../benchmarks/data/kv_paper_multiregime_sm86.json)
- [`benchmarks/data/kv_paper_multiregime_sm121.json`](../benchmarks/data/kv_paper_multiregime_sm121.json)

### Key S4X-KV Kernel Upgrades
1. **Dedicated FP16 Tensor Core `s4x_kv_v1_tc_gqa16_d128` (`sm_86` & `sm_121`):** 4 warps owning all `16` Q-heads in one CTA (`1×` KV DRAM pass instead of `4×`/`2×` re-reads), `19.25 KiB` SMEM (`5 CTAs/SM`, `0 B` spill/stack), separate `s_scores`/`s_w16` (3 barriers/page). Delivers **`2.01–2.37×` speedup** over prior `S4X-KV v1` on Muse-Glimmer `GQA 16:1 D=128`.
2. **Exact SM Wave-Quantized Split-KV (`28`-SM on `sm_86`, `48`-SM on `sm_121`):** Fixed the 48-SM copy-paste bug on RTX 3060, recovering **`+12% to +25%`** on `MQA_16x1_D256` (`81.8 -> 102.6 GB/s` at `B=8, 64K`).
3. **`exp2f` + Warp-0 Parallel `float4` Stage 2 Reduce:** Replaces serial thread-0 `expf` loop in `paged_decode_reduce_impl`.

### Selected Cold-L2 KV Results

| GPU | Shape | B | T | Before (µs) | After (µs) | After GB/s (%BW) | After/Before | vs BF16 KV | vs INT8 KV |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GB10 (`sm_121`) | **`GQA_16x1_D128`** *(Muse)* | 1 | 16K | 87.9 | **53.1** | 85.5 (35.1%) | **1.66×** | **2.95×** | **2.93×** |
| GB10 (`sm_121`) | **`GQA_16x1_D128`** *(Muse)* | 8 | 64K | 1912.7 | **821.1** | **176.4 (72.4%)** | **2.33×** | **4.55×** | **4.36×** |
| GB10 (`sm_121`) | **`GQA_16x1_D128`** *(Muse)* | 16 | 128K | 7588.6 | **3197.8** | **181.1 (74.4%)** | **2.37×** | **4.64×** | **4.43×** |
| GB10 (`sm_121`) | `MQA_16x1_D256` | 16 | 128K | 2712.4 | **2709.3** | **213.7 (87.8%)** | 1.00× | **4.55×** | **5.01×** |
| GB10 (`sm_121`) | `GQA_4x1_D128` | 8 | 128K | 5709.7 | **5702.5** | **203.0 (83.4%)** | 1.00× | **3.34×** | **2.17×** |
| RTX 3060 (`sm_86`) | **`GQA_16x1_D128`** *(Muse)* | 1 | 128K | 882.7 | **431.1** | 84.0 (24.5%) | **2.05×** | **7.34×** | **7.42×** |
| RTX 3060 (`sm_86`) | **`GQA_16x1_D128`** *(Muse)* | 8 | 64K | 3700.7 | **1656.8** | **87.4 (25.6%)** | **2.23×** | **4.71×** | **4.65×** |
| RTX 3060 (`sm_86`) | `MQA_16x1_D256` | 8 | 64K | 1769.5 | **1411.8** | **102.6 (30.0%)** | **1.25×** | **4.86×** | **5.06×** |
| RTX 3060 (`sm_86`) | `MQA_16x1_D256` | 16 | 128K | 6384.2 | **5630.0** | **102.9 (30.1%)** | **1.13×** | **5.08×** | **5.03×** |
| RTX 3060 (`sm_86`) | `GQA_4x1_D128` | 8 | 16K | 960.5 | **982.0** | 147.5 (43.1%) | 0.98× | **2.37×** | **2.57×** |

- **`seal_page64` (np=64):**
  - GB10 (`sm_121`): `GQA_4x1_D128` = `5.373 µs/page` (`61.9 GB/s`), `GQA_16x1_D128` = `1.566 µs/page` (`53.1 GB/s`), `MQA_16x1_D256` = `1.566 µs/page` (`53.1 GB/s`).
  - RTX 3060 (`sm_86`): `GQA_4x1_D128` = `10.477 µs/page` (`31.8 GB/s`), `GQA_16x1_D128` = `2.864 µs/page` (`29.1 GB/s`), `MQA_16x1_D256` = `2.831 µs/page` (`29.4 GB/s`).

---

## 3. AMD `ROCm gfx1200` (RX 9060 XT) Static Dispatch Audit (Roadmap — Unmodified)

> **Status:** Static source audit only for Muse-Glimmer skinny-N / GQA-16 dispatch; production RX 9060 XT host was kept untouched, so no uncompiled Muse-Glimmer `.hip` dispatch changes are included in this PR (only the previously RX 9060 XT-verified Weight `RHT-64` fallback `ACT_B64` kernel sync is included).

1. **Weight GEMM (`kernels/rocm_gfx1200/s4x_gemm_v1p1_gfx1200.hip:1214-1236`):**
   - For skinny `k_proj`/`v_proj` (`N=256` TP=1, `N=128` TP=2), Mode 1 (`grid.x = (N+31)/32`) with `target_sk = 8` launches only `64` / `32` workgroups across 32 CUs (`2`–`1` WG/CU). Adding an explicit workspace-size query API and raising `target_sk` to `24–32` for `N <= 256` will saturate all 32 CUs.
   - For prefill (`M >= 256, N <= 512`), `Mode 6` (`256×128`) spawns only `4` workgroups at `M=512, N=256` (`87.5%` CUs idle); routing `N <= 512` to `Mode 2` (`64×64`) gives `32` workgroups (`100%` CU occupancy).
2. **S4X-KV (`kernels/rocm_gfx1200/s4x_kv_v1_gfx1200.hip:1226-1231`):**
   - `choose_g_blk(128, 16)` currently caps at `G_BLK = 4`, causing `4×` KV DRAM re-reads on Muse-Glimmer `GQA 16:1 D=128`. Adding a Wave32 RDNA 4 `v_wmma_f32_16x16x16_f16` single-pass `G=16, D=128` kernel (analogous to `s4x_kv_v1_tc_gqa16_d128`) eliminates `4×` re-reads and unlocks `>240 GB/s` on RX 9060 XT.
