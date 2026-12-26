# S4X-KV v1 TensorFold Adapter (Zig CUDA Driver + C-ABI)

Clean-room Zig bindings for launching **S4X-KV v1** page-64 sealing and paged decode kernels directly from TensorFold's CUDA Driver (`cuModuleLoadData` / `cuModuleGetFunction` / `cuLaunchKernel`) or via the C-ABI shared library (`libs4x_kv_v1_sm86.so`).

---

## 1. Build PTX / CUBIN or Shared Library

### Option A: PTX for Direct CUDA Driver Launch (`cuModuleLoadData` + `cuModuleGetFunction`)

Compile portable PTX targeting Ampere (`sm_86`, forward-compatible via JIT to Ada `sm_89`, Hopper `sm_90`, and Blackwell / GB10 `sm_120`/`sm_121`):

```bash
/usr/local/cuda/bin/nvcc -O3 -std=c++17 --ptx -arch=sm_86 \
    -Ikernels -Ikernels/cuda_sm86 \
    kernels/cuda_sm86/s4x_kv_v1_sm86.cu \
    -o build/s4x_kv_v1_sm86.ptx
```

For native Blackwell / GB10 (`sm_120` / `sm_121`) builds on CUDA 12.8+:

```bash
/usr/local/cuda/bin/nvcc -O3 -std=c++17 --ptx -arch=sm_120 \
    -Ikernels -Ikernels/cuda_sm86 \
    kernels/cuda_sm86/s4x_kv_v1_sm86.cu \
    -o build/s4x_kv_v1_sm120.ptx
```

> **Portability Note (`sm_86` -> `sm_121`):** All S4X-KV v1 kernels use only standard PTX integer/FP32/FP16/BF16 instructions and warp shuffles (zero architecture-locked tensor instructions), so `sm_86` PTX JIT-compiles cleanly on NVIDIA GB10 (`sm_121`) via the CUDA driver when a native `sm_120` PTX is not bundled.

Verify exported unmangled entrypoints in the generated PTX:

```bash
grep -E '\.visible \.entry s4x_kv_v1_' build/s4x_kv_v1_sm86.ptx
```

Expected symbols:
- `s4x_kv_v1_seal_page64_f16`
- `s4x_kv_v1_seal_page64_bf16`
- `s4x_kv_v1_paged_decode_f16`
- `s4x_kv_v1_paged_decode_bf16`
- `s4x_kv_v1_paged_decode_reduce_f16`
- `s4x_kv_v1_paged_decode_reduce_bf16`

### Option B: Shared Library (`libs4x_kv_v1_sm86.so`, C-ABI with GQA-Grouped Launchers)

```bash
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 \
    -Xcompiler -fPIC -Xcompiler -Wall -shared \
    -Ikernels -Ikernels/cuda_sm86 \
    kernels/cuda_sm86/s4x_kv_v1_sm86.cu \
    -o build/libs4x_kv_v1_sm86.so
```

---

## 2. Zig Integration Snippet (TensorFold CUDA Driver)

```zig
const s4x_kv = @import("s4x_kv_v1_tf.zig");

pub fn runS4XDecode(
    driver: s4x_kv.DriverVTable,
    cu_module: s4x_kv.CUmodule,
    stream: s4x_kv.CUstream,
    pool: s4x_kv.PoolDevice,
    q_ptr: s4x_kv.CUdeviceptr,
    block_tables_ptr: s4x_kv.CUdeviceptr,
    num_sealed_pages_ptr: s4x_kv.CUdeviceptr,
    out_ptr: s4x_kv.CUdeviceptr,
    ws_ml_ptr: s4x_kv.CUdeviceptr,
    ws_o_ptr: s4x_kv.CUdeviceptr,
) !void {
    const kv_mod = try s4x_kv.S4XKVModule.load(driver, cu_module);

    try kv_mod.launchPagedDecode(.{
        .q = q_ptr,
        .pool = pool,
        .block_tables = block_tables_ptr,
        .num_sealed_pages = num_sealed_pages_ptr,
        .max_pages = 256,
        .batch_size = 1,
        .num_q_heads = 32,
        .sm_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(pool.head_dim))),
        .v_skip_unrot = 0, // set 1 when feeding directly into S4X-RPQ o_proj
        .num_splits = 16,
        .dtype = .bf16,
        .out = out_ptr,
        .ws_ml = ws_ml_ptr,
        .ws_o = ws_o_ptr,
    }, stream);
}
```

## 3. Run Standalone Zig Unit Tests

```bash
zig test adapters/tensorfold/s4x_kv_v1_tf.zig
```
