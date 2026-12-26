# `s4x-rpq-vllm` — S4X-RPQ v1.1 Quantization Plugin for vLLM

Clean-room Apache-2.0 vLLM weight quantization plugin and PyTorch custom-op extension for **S4X-RPQ v1.1** (`FORMAT_v1p1.md`).

- **Package name:** `s4x-rpq-vllm` (importable Python module: `s4x_vllm`, kept for backwards compatibility with existing `vllm.general_plugins` entrypoints).
- **vLLM entrypoint:** `s4x_rpq = "s4x_vllm:register"`
- **GPU backends:** ROCm `gfx1200` (AMD RDNA 4 / RX 9060 XT) production-ready; structured to accept CUDA `sm_86` (`kernels/cuda_sm86/`) in the same adapter layout.

## Key Features

- **`torch.ops.s4x.linear_v1p1`**: Native BF16/FP16 RHT-128 activation rotation + dynamic INT8 quantization, fixed-address HIPGraph-safe per-device scratch arena, and dynamic `SymInt` Meta implementation for `torch.compile`.
- **`torch.ops.s4x.int8_linear`**: Fused 1-pass W8A16 `lm_head` / `int8_per_row` linear kernel with exact FP32 accumulation and dynamic `SymInt` Meta.
- **vLLM integration (`s4x_vllm.quant_config`)**:
  - `S4XRPQConfig` (`@register_quantization_config("s4x_rpq")`) reading `s4x_manifest.json` with `S4X_ACT_MODE` runtime override.
  - `S4XRPQLinearMethod` for quantized `LinearBase` layers (`rpq_2p5`, `rpq_3p0`, `rpq_3p5`, `rpq_4p0`).
  - `S4XRPQEmbeddingMethod` for tied/untied per-row INT8 embeddings and `ParallelLMHead` routing `apply()` through `torch.ops.s4x.int8_linear`.
  - Non-invasive `VocabParallelEmbedding` hook and `AutoWeightsLoader` filter skipping `__s4x_align_pad_*` and `*.embed_scale`.

## Build & Install

### 1. Standalone Build (Default — Self-Contained Extension)

Compiles `csrc/s4x_fast_ops_gfx1200.hip`, `csrc/s4x_torch_ops.cpp`, `kernels/rocm_gfx1200/s4x_gemm_v1p1_gfx1200.hip`, and `reference/s4x_ref_decoder_v1p1.c` directly into `s4x_vllm/_s4x_torch_ops.so`:

```bash
cd adapters/vllm/s4x_rpq_vllm
python3 build_ops.py
pip install --no-build-isolation --no-deps -e .
```

### 2. Linking Against Prebuilt `libs4x_gemm_v1p1_gfx1200.so`

If you already built `build/libs4x_gemm_v1p1_gfx1200.so` from the repo root via `make rocm-gfx1200`:

```bash
cd adapters/vllm/s4x_rpq_vllm
S4X_LIB_DIR=../../../build python3 build_ops.py
pip install --no-build-isolation --no-deps -e .
```

## Usage with vLLM

Once installed, vLLM discovers the plugin automatically through the `vllm.general_plugins` entry point:

```bash
vllm serve /path/to/s4x-rpq-v1p1-checkpoint \
  --quantization s4x_rpq \
  --dtype bfloat16
```

## Environment Variables

| Variable | Scope | Default | Description |
| --- | --- | --- | --- |
| `S4X_ACT_MODE` | Runtime | Manifest (`a8_tok`) | Overrides activation quantization mode (`a8_tok` or `a8_b128`). |
| `S4X_GFX1200_LIB` | Runtime | Unset | Optional explicit path to `libs4x_gemm_v1p1_gfx1200.so` when built with `S4X_LIB_DIR`. |
| `S4X_ROCM_ARCH` | Build | `gfx1200` | Target ROCm GPU offload architecture for `hipcc`. |
| `S4X_LIB_DIR` | Build | Unset | Directory containing prebuilt `libs4x_gemm_v1p1_gfx1200.so`; omit to compile core kernels directly into `_s4x_torch_ops.so`. |
| `S4X_USE_PYTORCH_REF` | Runtime | `0` | Set to `1` to force the exact FP32 PyTorch reference path for debugging. |

## Verified ROCm `gfx1200` Metrics

Measured on AMD Radeon RX 9060 XT (`gfx1200`, RDNA 4):

- **Fused 1-pass W8A16 `lm_head` (`torch.ops.s4x.int8_linear`)**: **3.17 ms / 317.3 GB/s**
- **`torch.compile` + HIPGraph capture/replay parity**: **0.000000 max abs diff**, **0 warnings**
- **Memory safety**: Pre-allocated fixed-address per-device scratch arena with dynamic fallback for oversized batches.

## License

Apache License 2.0 (see repository `LICENSE`).
