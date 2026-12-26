# S4X-RPQ v1.1 Normative Format Specification

**Identifier:** `s4x-rpq-v1.1`  
**Status:** Normative v1.1 Specification  
**Target Accelerators:** NVIDIA Ampere (`sm_86`, `m16n8k32.s8.s8` / `__dp4a`), NVIDIA Blackwell (`sm_121`, `m16n8k32.s8.s8` / OCP `FP4 E2M1`), AMD RDNA 4 (`gfx1200`, Wave32 `WMMA INT8`), and generic SIMD/GPU hosts.  
**Theoretical Lineage:** Vector Trellis Coded Quantization (`V = 4`, Marcellin & Fischer, 1990), Randomized Hadamard Incoherence (block-diagonal Signed Fast Walsh-Hadamard Transform, Tseng et al., 2024), Cranley-Patterson Random-Phase Stratified Sampling (1976), and exact inverse-normal quantile mapping (Abramowitz & Stegun, 1964).

---

## 1. Design Principles

1. **4D Vector Trellis (`V = 4`, `L = 14`):** Every trellis step decodes 4 consecutive weights from a single 14-bit state (`N_STEPS = 256` per 1,024-weight strip), amortizing state-hash work by `4x` while keeping `0` tail-bit overhead per strip.
2. **Single-Multiply Hash (`H1`):** Uses a single-multiply SHA-256 fractional square-root prime mixer (FIPS 180-4): `x = (state ^ salt) * C0; x ^= x >> 16;`.
3. **Zero SFU Instructions:** Neither the encoder nor the inference decoder executes Special Function Unit instructions (`logf`, `expf`, `sqrtf`, `fdiv`). All Gaussian quantile mappings use compact precomputed symmetric `int8` tables:
   - `n_bins = 256` (`256 B` exact `int8` table, fits cleanly in on-chip SMEM/LDS without L1 thrashing) for `2.5 / 3.0 / 3.5 bpw`.
   - `n_bins = 1024` (`1,024 B` exact `int8` table) for `4.0 bpw`.
4. **Hardware MMA & Tensor-Parallelism Alignment:** Every rotated weight matrix `W_rot ∈ R^{N × K}` (`W_rot = V^T W U`) is tiled into `16 × 64 = 1,024`-weight strips.
   - `16` output rows align to two `m16n8k32` N-tiles (`2 × 8`) or one `16×16` WMMA tile.
   - `64` input columns align to two `m16n8k32` K-tiles (`2 × 32`).
   - `TP = 1, 2, 4` column-parallel (`N`) and row-parallel (`K`) shards slice on exact `128`-element (fallback `64`-element) rotation blocks and exact strip boundaries with zero re-quantization.
5. **Zero-Copy `mmap` & `256 B` Alignment:** All binary tensors in `.safetensors` checkpoints start on `256 B`-aligned file offsets for direct `mmap` ingestion across C++, Rust, and Python runtimes.

---

## 2. Normative Bitrate Profiles (`V = 4`, `L = 14`, `S = 16,384`, `N_STEPS = 256`)

```text
rate_bpw = (K_C + 4 * F_BITS) / 4 = K_C / 4 + F_BITS
```

Each strip stores `STRIP_W = 1,024` weights row-major as `[16 rows × 64 cols]`:
- `T_BYTES = (256 * K_C) / 8` (`64 B` for `K_C = 2`, `128 B` for `K_C = 4`)
- `F_BYTES = (1024 * F_BITS) / 8` (`256 B` for `F_BITS = 2`, `384 B` for `F_BITS = 3`)
- `STRIP_BYTES = T_BYTES + F_BYTES` (exact multiple of `64 B`)

| Profile ID | Nominal bpw | `V` | `K_C` | `F_BITS` | `n_bins` | `T_BYTES` | `F_BYTES` | `STRIP_BYTES` | Linear Eff. bpw (`+s_row`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rpq_2p5` | `2.5` | `4` | `2` | `2` | `256` | `64` | `256` | `320` | `~2.5153` |
| `rpq_3p0` | `3.0` | `4` | `4` | `2` | `256` | `128` | `256` | `384` | `~3.0153` |
| `rpq_3p5` | `3.5` | `4` | `2` | `3` | `256` | `64` | `384` | `448` | `~3.5153` |
| `rpq_4p0` | `4.0` | `4` | `4` | `3` | `1024` | `128` | `384` | `512` | `~4.0153` |

---

## 3. Exact Mathematical Decoding Algorithm

### 3.1 `H1` State Hash (SHA-256 Fractional Sqrt Primes, FIPS 180-4)
```c
#define S4X_V1P1_C0 0x6A09E667u
#define S4X_V1P1_C2 0x3C6EF373u
#define S4X_V1P1_C3 0xA54FF53Bu

static inline uint32_t s4x_mix32_h1(uint32_t state, uint32_t step_t) {
    uint32_t salt = S4X_V1P1_C2 ^ ((step_t & 63u) * S4X_V1P1_C3);
    uint32_t x = (state ^ salt) * S4X_V1P1_C0;
    x ^= x >> 16;
    return x;
}
```

### 3.2 Tail-Biting State Extraction (`L = 14`, `t ∈ [0, 255]`)
Little-endian `uint32_t` array `T[0 .. T_WORDS-1]` (`T_WORDS = 16` for `K_C = 2`, `32` for `K_C = 4`):
```c
int32_t bit_pos = (int32_t)((step_t + 1u) * K_C) - 14;
if (bit_pos < 0) bit_pos += (int32_t)(T_WORDS * 32u);
uint32_t w_idx = (uint32_t)bit_pos >> 5;
uint32_t b_off = (uint32_t)bit_pos & 31u;
uint32_t state = (uint32_t)((((uint64_t)T[(w_idx + 1u) % T_WORDS] << 32) | T[w_idx]) >> b_off) & 0x3FFFu;
```
Hardware shortcut:
- `K_C = 2`: 8 consecutive states per warp lane (`28` bits) fit in one `uint32_t` window (`win28 = (lane & 1) ? (t_cur >> 4) : __funnelshift_r(t_prv, t_cur, 20)`).
- `K_C = 4`: 1 `uint32_t` per warp lane (`t_cur = T[lane]`, `t_prv = __shfl_sync(..., (lane - 1) & 31)`), zero SMEM needed for `T`.

### 3.3 Fine-Stratum Packing & Contiguous Hash Slicing
Fine bits `f_i ∈ [0, 2^{F_BITS} - 1]` for weight `i = 4*t + j` (`j ∈ {0, 1, 2, 3}`) are packed LSB-first into `F_u32`:
- **`n_bins = 256, F_BITS = 2` (`2.5 / 3.0 bpw`):**
  - `u0 = (h >> 4) & 0x3F`, `u1 = (h >> 10) & 0x3F`, `u2 = (h >> 20) & 0x3F`, `u3 = (h >> 26) & 0x3F`
  - `bin_j = (f_j << 6) | u_j` ∈ `[0, 255]`
- **`n_bins = 256, F_BITS = 3` (`3.5 bpw`):**
  - `u0 = (h >> 6) & 0x1F`, `u1 = (h >> 11) & 0x1F`, `u2 = (h >> 22) & 0x1F`, `u3 = (h >> 27) & 0x1F`
  - `bin_j = (f_j << 5) | u_j` ∈ `[0, 255]`
- **`n_bins = 1024, F_BITS = 3` (`4.0 bpw`):**
  - `u0 = (h >> 4) & 0x7F`, `u1 = (h >> 11) & 0x7F`, `u2 = (h >> 18) & 0x7F`, `u3 = (h >> 25) & 0x7F`
  - `bin_j = (f_j << 7) | u_j` ∈ `[0, 1023]`, looked up in `tbl_1024[bin_j]` (`1,024 B` exact symmetric `int8` table).

*Implementation Note:* Both `256 B / 1,024 B` on-chip SMEM/LDS scalar lookups and pre-packed `Pair256` pair tables produce bit-identical decoded `int8` outputs. On high-entropy model weights, on-chip `256 B / 1,024 B` SMEM/LDS lookups avoid L1 cache thrashing and are recommended for GPU decode and prefill kernels.

### 3.4 Exact Symmetric `int8` Quantile Tables (`N ∈ {256, 1024}`)
Precomputed once offline in FP64 (`u_k = (k + 0.5) / N`, `z_k = sqrt(2) * erfinv(2 * u_k - 1)`):
```c
tbl[N/2 + j]     = (int8_t)clamp(lrint(z_{N/2 + j} * 28.0), 0, 127);
tbl[N/2 - 1 - j] = (int8_t)(-tbl[N/2 + j]);
```
Real dequantized weight in rotated space: `W_rot[n, k] = (float)q * s_row_eff[n]`, where `s_row_eff[n]` (`FP32`) absorbs `unit`, `s_row[n]`, and `+0 B` post-quantization row-scale healing (`row_alpha[n]`) offline.

---

## 4. Two-Sided Orthogonal Rotation (`RHT-128`) & Fused Epilogue

Every linear layer computes `Y = X W^T + b` using block-128 Signed Randomized Hadamard Transforms (`U = diag(sigma_U) H_128`, `V = diag(sigma_V) H_128`; block-64 fallback for `dim % 128 != 0` is reserved in the spec and planned in GPU kernels, which currently enforce `K % 128 == 0` / `N % 128 == 0` when RHT-128 is enabled):
1. Input transform: `X_rot = X U` fused with dynamic `INT8` quantization (`a8_tok` default, or `a8_b128`).
2. GEMM: `Acc_s32 = A_q @ Q_s8^T` via `m16n8k32.s8.s8` / `WMMA INT8` (Prefill) or `__dp4a` / `sdot4` (Decode).
3. Fused Output Unrotation Epilogue: Prefill (`BN = 128`) and Decode (`split_k > 1` reduction epilogue) execute in-register `warp_fwht128_inreg` + `sigma_V` + `bias` directly before storing `Y` (`FP16`), avoiding intermediate `Y_rot` DRAM round-trips.

---

## 5. Checkpoint Layout (`safetensors` + `s4x_manifest.json`)

- Linear tensors: `<prefix>.q_data` `uint8[N/16, K/64, STRIP_BYTES]` (`256 B`-aligned for zero-copy `mmap` and contiguous `TP = 1, 2, 4` slicing), `<prefix>.s_row_eff` `float32[N]`, optional `<prefix>.bias`.
- Embeddings / `PLE` / `lm_head`: per-row symmetric `INT8` (`weight_i8`, `scale_f32`), `256 B`-aligned.
- Manifest schema (`s4x_manifest.json`):

```json
{
  "format": "s4x-rpq-v1.1",
  "version": "1.1.0",
  "alignment_bytes": 256,
  "v_dim": 4,
  "l_bits": 14,
  "hash": "h1_1mul",
  "hash_constants": ["0x6A09E667", "0x3C6EF373", "0xA54FF53B"],
  "strip_rows": 16,
  "strip_cols": 64,
  "layout": "NT_KT_STRIP",
  "rotation": {
    "type": "two_sided_rht",
    "block_size": 128,
    "fallback_block_size": 64,
    "seeds": {"u128": 20261226, "v128": 20261227, "u64": 20261228, "v64": 20261229}
  },
  "tables": {
    "s8_256_sha256": "<sha256-of-256B-tbl256>",
    "s8_1024_sha256": "<sha256-of-1024B-tbl1024>"
  },
  "layers": {
    "model.layers.0.mlp.up_proj": {
      "shape": [15360, 3840],
      "profile": "rpq_3p0",
      "target": "s8",
      "v_dim": 4,
      "k_c": 4,
      "f_bits": 2,
      "n_bins": 256,
      "strip_bytes": 384,
      "tp_axis": "col"
    }
  }
}
```
