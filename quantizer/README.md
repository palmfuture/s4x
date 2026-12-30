# S4X-RPQ v1.1 Standalone Quantizer & 256 B-Aligned Exporter

Clean-room Apache-2.0 encoder, checkpoint exporter, and CLI for the normative **S4X-RPQ v1.1** weight format (`../spec/FORMAT.md`).

## Components

| File | Description |
|---|---|
| `s4x_trellis_encoder.py` | Standalone Viterbi trellis encoder (`V = 4`, `L = 14`, `H1` hash), exact symmetric `int8` quantile tables (`256 B` / `1,024 B`), two-sided `RHT-128` (`xorshift32` seeds `u128=20261226`, `v128=20261227`), and `16x64` strip packing across all 4 profiles. Supports bit-exact fast CUDA (`bf_lut` double-buffering, `float4` warp-cooperative reductions, `__stcs` backpointers, dynamic `smem_mode` for `sm_86`/`sm_121` 99 KiB SMEM, batched `preinvert_block64_diag`), fast C99 CPU (`ctypes`), and pure-Python fallback. |
| `s4x_exporter.py` | Strict `256 B`-aligned `.safetensors` writer (`__s4x_align_pad_*` + header alignment padding), verifier, sharder, `s4x_manifest.json` generator, per-row symmetric `INT8` embedding quantizer (`weight_i8` + `scale_f32`), and `config.json` updater. |
| `cli.py` | Unified `s4x-quant` CLI (`quantize`, `plan`, `status`, `verify`) supporting any HuggingFace Dense or MoE model, Sequential `X_q` + Routed-H PTQ, rolling `X_q` checkpointing & auto-resume, S4X Standard (A+) `int8_per_row` preservation, and `--push-to-hub`. |
| `hf_sequential.py` | Universal layer-by-layer Sequential `X_q` + Routed-H PTQ engine for any HuggingFace Transformer (Llama, Qwen2/2.5/3/4, Mistral, Mixtral, DeepSeek, Gemma, Phi, GPT-2/NeoX, OPT, etc.) with streaming FP64 Hessians, in-place `V Q_rot U^T` propagation, and bounded-RAM shard merging. |
| `xq_checkpoint.py` | Crash-safe atomic rolling `X_q` checkpoint manager (bounded to 1 latest layer on disk by default, SHA-256 verified resume, auto-cleanup on completion, optional `--keep-xq` / `--keep-all-xq`). |
| `auto_alloc.py` | Target-size parser, updated S4X Standard (A+) allocator (`build_aplus_allocation`: preserves critical dense trunk / shared experts / MTP at `int8_per_row` by default — or `rpq_4p0` on request — with adjacent `+0.5 bpw` routed-expert upgrades `down_proj`-first), simple baseline, exact Multiple-Choice Knapsack DP solver, and `>=10%` KL gate evaluator. |
| `routed_hessian.py` | Clean-room S4X Standard (A+) damped Routed-Expert Per-Expert Hessian LDLQ (`damp=0.3`, `>=4*K` shrinkage blending, FP64 block-RHT rotation, vectorized Block-64 LDLQ with `preinvert_block64_diag`, and `-1.0 dB` SQNR guardrail). |
| `sequential_ptq.py` | Clean-room S4X Dense ASR Standard (`seq_fleurs_xq`) layer-by-layer Sequential `X_q` PTQ (`damp=0.05`, `n_starts=4`, per-layer optimal unit, in-place `V Q_rot U^T` error propagation, and optional QEP correction). |
| `recipes/qwen4_35b_a3b.json` | Verified quantization recipe for `Qwen/Qwen4-35B-A3B` with calibrated units, preserved BF16 tensors, S4X Standard (A+) Routed-H LDLQ, and `80,189`-position KL ablation results. |
| `recipes/paxa_poopeyasr_50m.json` | Verified S4X Dense ASR Standard (`seq_fleurs_xq`, `28.67 MB`, `0-bit` Pre-Export Gate across `83/83` layers) recipe and OOD + held-out FLEURS benchmarks for `paxalabs/paxa-poopeyasr-50m`. |
| `test_quantizer.py` | Self-contained CPU verification suite checking table parity, RHT orthogonality, 0-bit mismatch vs `../reference/s4x_ref_decoder_v1p1.py`, SQNR across all 4 profiles, 256 B `.safetensors` alignment, target-size/Knapsack allocation, CLI end-to-end export, DDFSE `taps=0` bit-identical baseline golden gate, and synthetic Hessian `rel_H_err` monotonicity across `taps=0/16/32/60`. |
| `bench_ddfse_l00.py` | Standalone Qwen4 L00 DDFSE benchmark (dense + routed experts with existing Hessians) reporting `rel_H_err` and wall-clock seconds for `taps=0/16/32/60`, with a `taps=0` baseline bit-identity check. |

## Normative Bitrate Profiles

| Profile | Nominal bpw | `K_C` | `F_BITS` | `n_bins` | Strip Bytes (`16x64`) |
|---|---:|---:|---:|---:|---:|
| `rpq_2p5` | `2.5` | `2` | `2` | `256` | `320` |
| `rpq_3p0` | `3.0` | `4` | `2` | `256` | `384` |
| `rpq_3p5` | `3.5` | `2` | `3` | `256` | `448` |
| `rpq_4p0` | `4.0` | `4` | `3` | `1024` | `512` |

## Installation & `s4x-quant` CLI

Install the `s4x-quant` CLI directly from this repository:

```bash
# Full PyTorch + Transformers Sequential X_q + Routed-H quantizer
pip install -e ".[torch]"
# Or directly from GitHub:
pip install "s4x-rpq[torch] @ git+https://github.com/palmfuture/s4x.git"
```

### 1. Sequential `X_q` + Routed-H Quantization (Recommended — Any HF Dense or MoE Model)

Automatically discovers transformer layers across HuggingFace architectures (Llama, Qwen2/2.5/3/4, Mistral, Mixtral, DeepSeek, Gemma, Phi, GPT-2/NeoX, OPT, etc.), preserves critical weights in **`int8_per_row`** per updated S4X Standard (A+), and **always saves a rolling 1-layer `X_q` checkpoint** for instant resume after OOM/preemption:

```bash
s4x-quant quantize \
    --model Qwen/Qwen2.5-7B-Instruct \
    --output ./qwen25-7b-s4x-3p0 \
    --profile rpq_3p0 \
    --calib-data wikitext \
    --n-seqs 128 \
    --seq-len 2048 \
    --device auto
```

For MoE models with a target checkpoint size (S4X Standard A+: critical dense trunk / attention / shared experts / MTP preserved at `int8_per_row` + adjacent-tier routed experts `down_proj`-first):

```bash
s4x-quant quantize \
    --model Qwen/Qwen3-30B-A3B \
    --output ./qwen3-30b-s4x-aplus \
    --target-size 12.77GiB \
    --alloc-strategy aplus \
    --dense-dtype int8_per_row \
    --calib-data wikitext \
    --push-to-hub username/Qwen3-30B-A3B-S4X-RPQ-v1.1
```

### 1.5. S4X `2.5 bpw` Ultra-Compact Default (Constrained Hardware / Mac 16 GB + 1M KV4)

Whenever `--profile rpq_2p5` is selected (`--ultra-compact auto`, the default), `s4x-quant` automatically applies the **2.5 bpw Ultra-Compact Standard** across both Dense/VLM and MoE architectures:

| Component | Dense / VLM (`--profile rpq_2p5`) | MoE (`--profile rpq_2p5`) | Purpose |
|---|---|---|---|
| Decoder MLP + `q_proj, o_proj` / Routed Experts | `rpq_2p5` (all layers incl. boundary) | Routed experts: `rpq_2p5` | Primary weight compression |
| `k_proj, v_proj` (and MLA KV projs) / MoE Dense Trunk | **`int8_per_row`** | **`int8_per_row`** (attn + shared expert + dense trunk; router BF16/FP32) | Protects KV4 / 1M context & prevents MoE routing flips |
| `lm_head` | **`rpq_3p0`** *(auto-fallback `int8_per_row` if not div64)* | **`rpq_3p0`** | ~62% smaller than INT8 while keeping sharp logits |
| `vision_tower` / `audio_encoder` | **`rpq_2p5`** *(auto-fallback `int8_per_row` if not div64)* | **`rpq_2p5`** | ~68% smaller; lazy-loaded on demand (`0 GiB` wired for text) |
| `embed_tokens` | **`int8_per_row`** | **`int8_per_row`** | Served via CPU `mmap` (`0 GiB` wired GPU VRAM) |

Pass `--ultra-compact off` to disable, or override any individual component (`--lm-head-dtype`, `--vision-dtype`, `--dense-dtype`).

### 2. Inspect, Resume, Plan & Verify

```bash
# Check progress of an interrupted run (instant, no GPU/PyTorch needed)
s4x-quant status ./qwen25-7b-s4x-3p0

# Resume automatically from the last completed layer's rolling X_q (zero replay)
s4x-quant quantize --model Qwen/Qwen2.5-7B-Instruct --output ./qwen25-7b-s4x-3p0 --profile rpq_3p0

# Dry-run an S4X Standard (A+) bit-allocation plan from safetensors headers only
s4x-quant plan --model ./local-moe --target-size 12.77GiB --strategy aplus --output plan.json

# Verify 256 B alignment, s4x_manifest.json, and config.json
s4x-quant verify ./qwen25-7b-s4x-3p0
```

### 3. Legacy Weight-Only CLI (Zero-Dependency CPU/GPU)

```bash
python3 quantizer/cli.py \
    --model <hf_or_local_path> \
    --output <output_dir> \
    --profile rpq_3p0 \
    --act-mode a8_b128 \
    --embed-dtype int8_per_row \
    --device auto
```

Key options:
- `--mode`: `sequential` (default in `s4x-quant quantize`: layer-by-layer Sequential `X_q` + Routed-H + rolling resume) or `weight-only`.
- `--profile`: `rpq_2p5`, `rpq_3p0` (default), `rpq_3p5`, or `rpq_4p0`.
- `--dense-dtype`: precision for critical dense trunk in MoE models (`auto` -> `int8_per_row` per updated A+, or explicit `int8_per_row` / `rpq_4p0` / `profile`).
- `--int8-modules`: comma-separated module substrings to preserve at per-row symmetric INT8 (`weight_i8` + `scale_f32`) on any model.
- `--protect-boundary-layers`: for dense-only models, preserve first and last transformer layers at `int8_per_row`.
- `--act-mode`: `a8_b128` (default) or `a8_tok`.
- `--embed-dtype`: `int8_per_row` (default) or `keep`.
- `--calib-data`: `wikitext` (default), `synthetic`, local `.txt`/`.jsonl`/`.json`/`.pt`, or HF dataset spec `name[:config[:split]]`.
- `--n-seqs` / `--seq-len`: calibration token count (default `128 × 2048 = 262,144` tokens).
- `--dense-damp` / `--expert-damp`: Cholesky damping (`0.05` dense / `0.3` routed experts).
- `--xq-dir` / `--xq-dtype`: rolling `X_q` checkpoint location (`<output>/.s4x_xq_ckpt`) and storage dtype (`bf16` default).
- `--no-resume` / `--force-resume`: auto-resume is enabled by default whenever a verified `X_q` checkpoint exists.
- `--keep-xq` / `--keep-all-xq`: rolling 1-layer checkpoint is cleaned up automatically after verified completion; pass `--keep-xq` to retain the final `X_q` snapshot or `--keep-all-xq` to retain every layer.
- `--device`: `auto` (CUDA if available, else CPU), `cpu`, or `cuda`.
- `--n-starts`: tail-biting Viterbi seed starts in `[1, 4]` (default: `2`).
- `--calibrate-unit`: run per-layer unit grid search instead of profile default `u0`.
- `--max-shard-gb`: maximum `.safetensors` shard size in GiB (default: `4.5`).
- `--skip-modules`: comma-separated module name substrings to keep unquantized.
- `--target-size` / `--alloc-strategy`: target checkpoint size (e.g. `12.77GiB`) with `aplus` (default) or `simple`.
- `--allocation-plan`: path to a JSON plan mapping tensor prefixes to normative profiles (`rpq_2p5..rpq_4p0`) or `int8_per_row`.
- `--push-to-hub`: optional HuggingFace Hub repo ID to upload the finished checkpoint (`--private`, `--hf-token`).

### Empirical Default Selection (`Qwen4-35B-A3B`, `80,189` positions)

Measured end-to-end against BF16 on `klset.json` (`243` prompts, `80,189` assistant positions, `benchmarks/data/qwen4_35b_a3b_kl_80k_alloc_ablation.json`) at exact equal 40-layer byte size (`13,708,703,680 B` = `12.767 GiB`):

| Strategy | Size | Mean KL (all `80,189`) | Top-1 Agree | Outcome |
|---|---:|---:|---:|---|
| **S4X Standard (A+) Routed-H `d=0.3` + adjacent `3.0/3.5` (`0x rht_i8`, `0x 2.5`)** | `12.973 GiB` total | **`0.1204`** *(vs floor)* / **`0.1225`** *(vs BF16)* | **`91.58%`** / **`91.53%`** | **Locked S4X Standard (A+)** |
| Routed-H `d=0.3` uniform `3.0` (`base3eq`) | `12.97 GiB` total | `0.1334` *(vs floor)* / `0.1355` *(vs BF16)* | `91.25%` / `91.16%` | Routed-H uniform baseline |
| Simple no-Hessian (`dense 4.0 + experts 3.0`) | `12.767 GiB` (40L) | `0.1395` | `90.79%` | Zero-profiling baseline |
| Noise-injection Knapsack (`2.5/3.0/3.5/4.0`) | `12.767 GiB` (40L) | `0.1606` | `90.11%` | `-15.13%` (worse; opt-in only) |
| Uniform `4.0 bpw` (reference) | `16.517 GiB` (40L) | `0.0714` | `93.36%` | Reference (`+3.75 GiB`) |

### Dense ASR Standard (`paxalabs/paxa-poopeyasr-50m`, `seq_fleurs_xq`, `28.67 MB` vs `202.15 MB` FP32)

Layer-by-layer Sequential `X_q` PTQ (`rpq_4p0`, `0x rht_i8`, `FLEURS dev 192` clips, `damp=0.05`, `n_starts=4`, per-layer `opt_unit`, `qep=0.0`, `mean_SQNR = 22.01 dB`, `83/83` layers `0-bit` verified; raw data in `benchmarks/data/poopeyasr_50m_seq_xq_ood_fleurs.json`):

| Benchmark | Clips / Hours | Upstream `FP32` | S4X `4.0 bpw` (`seq_fleurs_xq`) | Delta vs FP32 | Cut Agree / CTC Top-1 / KL |
|---|---:|---:|---:|---:|---|
| **OOD: TVSpeech** | `570` / `3.75 h` | `5.373%` CER | `5.389%` CER | `+0.016%` | `99.57%` / `92.93%` / `0.8727` |
| **OOD: LOTUSDIS `lav123`** | `1,379` / `0.72 h` | `16.749%` CER | `16.770%` CER | `+0.021%` | `99.37%` / `97.18%` / `0.1254` |
| **OOD: LOTUSDIS `con123`** | `2,000` / `0.96 h` | `14.532%` CER | `14.635%` CER | `+0.103%` | `99.42%` / `97.38%` / `0.1299` |
| **Held-out: FLEURS TH** | `1,011` / `3.32 h` | `9.852%` CER | `9.859%` CER | `+0.007%` | `99.74%` / `98.77%` / `0.0941` |
| **Held-out: FLEURS EN** | `200` / `0.54 h` | `20.121%` WER | `20.191%` WER | `+0.070%` | `99.42%` / `93.60%` / `0.6408` |

The CLI outputs:
- `256 B`-aligned `model.safetensors` (or sharded `model-00001-of-NNNNN.safetensors` + `model.safetensors.index.json`)
- `s4x_manifest.json` matching `../spec/FORMAT.md`
- Updated `config.json` with `quantization_config.quant_method = "s4x_rpq"`
- Copied tokenizer and generation config files

## Python API Example

```python
import torch
from quantizer import TwoSidedRHT, quantize_linear_weight, write_aligned_safetensors

w = torch.randn(512, 512)
rht = TwoSidedRHT(device=w.device)
res = quantize_linear_weight(w, profile="rpq_3p0", rht=rht)

write_aligned_safetensors(
    {
        "layer.q_data": res["q_data"],        # uint8[32, 8, 384]
        "layer.s_row_eff": res["s_row_eff"],  # float32[512]
    },
    "out/model.safetensors",
)
```

## DDFSE Intra-Strip LDLQ (Optional Offline Encoder Improvement)

`quantize_linear_weight(..., ddfse_taps=T)` and `encode_strips(..., ddfse_taps=T, intra_feedback=U)`
add causal block-4 LDLQ error feedback inside each 16x64 trellis strip (between the existing
64-column strip blocks), with `U = hinv_u[i1:i2, i1:i2]` the upper-triangular Cholesky factor of
the 64x64 inverse-Hessian block (`H^{-1} = U^T U`). Supported taps are `0` (default, exact legacy
bit-identical encoding), `16`, `32`, `60` (columns of within-row feedback history). Error history
is maintained per Viterbi predecessor group `m` (1,024 groups for `K_C=4`, 4,096 for `K_C=2`) and
reset every 16 trellis steps (row boundary). The S4X-RPQ v1.1 wire format, strip packing and runtime
decoder are unchanged; only the offline Viterbi choices change. `taps=0` leaves both the C99 CPU
and CUDA kernels on the original code path bit-for-bit.

## Verification

Run syntax compilation and the full CPU test suite (no GPU required):

```bash
python3 -m py_compile quantizer/*.py
python3 quantizer/test_quantizer.py
```
