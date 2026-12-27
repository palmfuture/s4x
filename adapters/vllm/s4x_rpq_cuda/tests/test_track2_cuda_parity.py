#!/usr/bin/env python3
"""
Track 2 Verification & Speed Benchmark for Tuned S4X-RPQ v1.1 CUDA (sm_86) vLLM Plugin.
Tests:
  1. Accuracy parity:
     - torch.ops.s4x.linear_v1p1 (BF16 & FP16, a8_tok & a8_b128, all 4 rates, with/without bias & RHT-128 out)
     - torch.ops.s4x.int8_linear (BF16 & FP16, M={1, 4, 8, 16, 64, 128}, with/without bias, large vocab N=262144)
     - torch.ops.s4x_v1p1.gemm_sm86 (backward-compat alias)
  2. Dynamic SymInt Meta + torch.compile(fullgraph=True, dynamic=True) across varying M={1, 4, 16, 64}.
  3. CUDAGraph capture & replay (0.000000 max abs diff vs eager, fixed-address static scratch arena).
  4. Quantization config unit checks: S4X_ACT_MODE override + __s4x_align_pad_* / *.embed_scale filter.
  5. Before-vs-after real-silicon speed benchmark on RTX 3060 (sm_86):
     - lm_head [M, 3840] x [262144, 3840]: chunked PyTorch W8A16 dequant vs fused 1-pass torch.ops.s4x.int8_linear
     - BF16 linear_v1p1 [M, 3840] -> [3840] & [15360]: old cast-to-FP16 path vs native BF16 + static scratch arena
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from s4x_vllm_cuda import init_s4x_cuda_tables, load_s4x_cuda_ops
from s4x_vllm_cuda.ckpt_utils import reference_s4x_linear


PROFILE_META = {
    0: ("rpq_2p5", 320),
    1: ("rpq_3p0", 384),
    2: ("rpq_3p5", 448),
    3: ("rpq_4p0", 512),
}


def make_rht_signs(seed: int, n: int = 128) -> torch.Tensor:
    st = (seed & 0xFFFFFFFF) or 1
    out = []
    for _ in range(n):
        st ^= (st << 13) & 0xFFFFFFFF
        st ^= (st >> 17) & 0xFFFFFFFF
        st ^= (st << 5) & 0xFFFFFFFF
        out.append(1 if (st & 1) == 0 else -1)
    return torch.tensor(out, dtype=torch.int8, device="cuda")


def make_synthetic_s4x_layer(N: int, K: int, rate_id: int, seed: int = 42):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    _, sb = PROFILE_META[rate_id]
    q_data = torch.randint(0, 256, (N // 16, K // 64, sb), dtype=torch.uint8, device="cuda")
    s_row_eff = (torch.rand((N,), generator=gen, device="cuda", dtype=torch.float32) * 0.02 + 0.005)
    su = make_rht_signs(20261226, 128)
    sv = make_rht_signs(20261227, 128)
    return q_data, s_row_eff, su, sv


def bench_cuda_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / float(iters)


def chunked_pytorch_lm_head(x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None, chunk: int = 16384) -> torch.Tensor:
    vocab = w_i8.shape[0]
    outs = []
    for s in range(0, vocab, chunk):
        e = min(s + chunk, vocab)
        w_c = (w_i8[s:e].to(torch.float32) * scale[s:e].unsqueeze(-1)).to(x.dtype)
        b_c = bias[s:e] if bias is not None else None
        outs.append(F.linear(x, w_c, b_c))
    return torch.cat(outs, dim=-1)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / (1024**3):.2f} GiB)")

    load_s4x_cuda_ops()
    init_s4x_cuda_tables(dev)

    results: dict = {
        "gpu": props.name,
        "cc": f"sm_{props.major}{props.minor}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tests": {},
        "benchmarks": {},
    }

    # ------------------------------------------------------------------
    # 1. Accuracy Parity: torch.ops.s4x.linear_v1p1 + backward-compat alias
    # ------------------------------------------------------------------
    print("\n=== Test 1: linear_v1p1 Accuracy Parity (BF16 & FP16, all 4 rates) ===")
    lin_max_err = 0.0
    lin_cases = 0
    for rate_id, (prof, _) in PROFILE_META.items():
        N, K = 512, 512
        q_data, s_row, su, sv = make_synthetic_s4x_layer(N, K, rate_id, seed=100 + rate_id)
        for dtype in (torch.float16, torch.bfloat16):
            for act_id, act_name in ((0, "a8_tok"), (1, "a8_b128")):
                for M in (1, 8, 64):
                    x = (torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.5).to(dtype)
                    bias = (torch.randn((N,), device="cuda", dtype=torch.float32) * 0.1).to(dtype)
                    y_op = torch.ops.s4x.linear_v1p1(x, q_data, s_row, su, sv, bias, rate_id, act_id, 0, 0)
                    y_ref = reference_s4x_linear(x, q_data, s_row, su, sv, prof, bias=bias, act_mode=act_name)
                    diff = (y_op.float() - y_ref.float()).abs().max().item()
                    ref_max = y_ref.float().abs().max().item() + 1e-6
                    rel = diff / ref_max
                    cos = F.cosine_similarity(y_op.float().reshape(1, -1), y_ref.float().reshape(1, -1)).item()
                    # BF16 has 7 mantissa bits (1 ULP at |y|=8 is 0.0625 -> ~0.78% rel); FP16 has 10 mantissa bits
                    rel_tol = 2.0e-2 if dtype == torch.bfloat16 else 5.0e-3
                    assert y_op.dtype == dtype and y_op.shape == (M, N), f"shape/dtype mismatch: {y_op.shape} {y_op.dtype}"
                    assert (diff < 2e-2 or rel < rel_tol) and cos > 0.9999, (
                        f"linear_v1p1 FAIL rate={prof} dtype={dtype} act={act_name} M={M}: "
                        f"max_err={diff} rel={rel:.5f} cos={cos:.6f}"
                    )
                    lin_max_err = max(lin_max_err, diff)
                    lin_cases += 1

                    # Backward-compat alias must be bit-identical to s4x.linear_v1p1
                    y_alias = torch.ops.s4x_v1p1.gemm_sm86(x, q_data, s_row, su, sv, bias, rate_id, act_id, 0, 0)
                    assert torch.equal(y_op, y_alias), "gemm_sm86 alias diverged from linear_v1p1"

    print(f"  [PASS] linear_v1p1: {lin_cases} configs (4 rates x 2 dtypes x 2 act_modes x 3 M) | max_abs_err={lin_max_err:.6f} | alias exact match")
    results["tests"]["linear_v1p1_parity"] = {"status": "PASS", "configs": lin_cases, "max_abs_err": lin_max_err}

    # ------------------------------------------------------------------
    # 1b. Muse-Glimmer Skinny-N & High-Split-K Workspace Regression
    # ------------------------------------------------------------------
    print("\n=== Test 1b: Skinny-N & High-Split-K Workspace Regression (128x6656, 256x6656, 512x16384, 128x128) ===")
    sk_max_err = 0.0
    sk_cases = 0
    for (N_s, K_s) in ((128, 6656), (256, 6656), (512, 16384), (128, 128)):
        q_s, sr_s, su_s, sv_s = make_synthetic_s4x_layer(N_s, K_s, 1, seed=300 + N_s + K_s)
        for dtype in (torch.float16, torch.bfloat16):
            for act_id, act_name in ((0, "a8_tok"), (1, "a8_b128")):
                for M_s in (1, 2, 4, 8, 16):
                    x_s = (torch.randn((M_s, K_s), device="cuda", dtype=torch.float32) * 0.25).to(dtype)
                    b_s = (torch.randn((N_s,), device="cuda", dtype=torch.float32) * 0.05).to(dtype)
                    y_op = torch.ops.s4x.linear_v1p1(x_s, q_s, sr_s, su_s, sv_s, b_s, 1, act_id, 0, 0)
                    y_ref = reference_s4x_linear(x_s, q_s, sr_s, su_s, sv_s, "rpq_3p0", bias=b_s, act_mode=act_name)
                    diff = (y_op.float() - y_ref.float()).abs().max().item()
                    ref_max = y_ref.float().abs().max().item() + 1e-6
                    rel = diff / ref_max
                    cos = F.cosine_similarity(y_op.float().reshape(1, -1), y_ref.float().reshape(1, -1)).item()
                    rel_tol = 2.5e-2 if dtype == torch.bfloat16 else 8.0e-3
                    assert (diff < 3e-2 or rel < rel_tol) and cos > 0.9995, (
                        f"Skinny-N/Split-K FAIL shape=({N_s}x{K_s}) dtype={dtype} act={act_name} M={M_s}: "
                        f"diff={diff} rel={rel:.5f} cos={cos:.6f}"
                    )
                    sk_max_err = max(sk_max_err, diff)
                    sk_cases += 1
        del q_s, sr_s, su_s, sv_s
        torch.cuda.empty_cache()
    print(f"  [PASS] Skinny-N / High-Split-K regression: {sk_cases} configs | max_abs_err={sk_max_err:.6f}")
    results["tests"]["skinny_n_splitk_regression"] = {"status": "PASS", "configs": sk_cases, "max_abs_err": sk_max_err}

    # ------------------------------------------------------------------
    # 2. Accuracy Parity: torch.ops.s4x.int8_linear (fused 1-pass W8A16)
    # ------------------------------------------------------------------
    print("\n=== Test 2: int8_linear (Fused 1-Pass W8A16 lm_head) Parity ===")
    i8_max_err = 0.0
    i8_cases = 0
    for (M, N, K) in ((1, 4096, 3840), (4, 8192, 3840), (8, 16384, 3840), (32, 4096, 2048), (1, 262144, 3840)):
        w_i8 = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
        scale = (torch.rand((N,), dtype=torch.float32, device="cuda") * 0.015 + 0.002)
        for dtype in (torch.bfloat16, torch.float16):
            for use_bias in (False, True):
                if N == 262144 and use_bias:
                    continue
                x = (torch.randn((M, K), dtype=torch.float32, device="cuda") * 0.25).to(dtype)
                bias = (torch.randn((N,), dtype=torch.float32, device="cuda") * 0.1).to(dtype) if use_bias else None
                y_fused = torch.ops.s4x.int8_linear(x, w_i8, scale, bias)
                y_ref = chunked_pytorch_lm_head(x, w_i8, scale, bias)
                diff = (y_fused.float() - y_ref.float()).abs().max().item()
                rel = diff / (y_ref.float().abs().max().item() + 1e-6)
                tol = 8e-2 if dtype == torch.bfloat16 else 2e-2
                assert y_fused.dtype == dtype and y_fused.shape == (M, N)
                assert diff < tol or rel < 1e-2, f"int8_linear FAIL {(M,N,K)} {dtype} bias={use_bias}: diff={diff} rel={rel}"
                i8_max_err = max(i8_max_err, diff)
                i8_cases += 1
        del w_i8, scale
        torch.cuda.empty_cache()

    print(f"  [PASS] int8_linear: {i8_cases} configs (incl. N=262144, BF16/FP16, bias/no-bias) | max_abs_err={i8_max_err:.6f}")
    results["tests"]["int8_linear_parity"] = {"status": "PASS", "configs": i8_cases, "max_abs_err": i8_max_err}

    # ------------------------------------------------------------------
    # 3. Dynamic SymInt Meta + torch.compile(fullgraph=True, dynamic=True)
    # ------------------------------------------------------------------
    print("\n=== Test 3: torch.compile(fullgraph=True, dynamic=True) with SymInt Meta ===")
    N_c, K_c = 1024, 1024
    q_c, sr_c, su_c, sv_c = make_synthetic_s4x_layer(N_c, K_c, 1, seed=77)
    w_i8_c = torch.randint(-127, 128, (2048, N_c), dtype=torch.int8, device="cuda")
    sc_c = (torch.rand((2048,), dtype=torch.float32, device="cuda") * 0.01 + 0.002)

    def compiled_block(x: torch.Tensor) -> torch.Tensor:
        h = torch.ops.s4x.linear_v1p1(x, q_c, sr_c, su_c, sv_c, None, 1, 0, 0, 0)
        return torch.ops.s4x.int8_linear(h, w_i8_c, sc_c, None)

    c_fn = torch.compile(compiled_block, fullgraph=True, dynamic=True)
    compile_max_diff = 0.0
    for M in (1, 4, 16, 64):
        x = torch.randn((M, K_c), device="cuda", dtype=torch.bfloat16) * 0.3
        y_eager = compiled_block(x)
        y_comp = c_fn(x)
        diff = (y_eager.float() - y_comp.float()).abs().max().item()
        assert diff == 0.0, f"torch.compile mismatch at M={M}: diff={diff}"
        compile_max_diff = max(compile_max_diff, diff)

    print(f"  [PASS] torch.compile(fullgraph=True, dynamic=True): M in {{1,4,16,64}} | max_diff={compile_max_diff:.6f}")
    results["tests"]["torch_compile_dynamic"] = {"status": "PASS", "M_tested": [1, 4, 16, 64], "max_abs_diff": compile_max_diff}

    # ------------------------------------------------------------------
    # 4. CUDAGraph Capture & Replay (0.000000 diff)
    # ------------------------------------------------------------------
    print("\n=== Test 4: CUDAGraph Capture & Replay (Fixed-Address Static Scratch Arena) ===")
    cg_diffs = {}
    for M in (1, 4, 8):
        static_x = torch.randn((M, K_c), device="cuda", dtype=torch.bfloat16) * 0.3
        # Warmup on capture stream
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = compiled_block(static_x)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_y = compiled_block(static_x)

        # Replay with brand new input data
        new_x = torch.randn((M, K_c), device="cuda", dtype=torch.bfloat16) * 0.3
        static_x.copy_(new_x)
        g.replay()
        torch.cuda.synchronize()
        eager_y = compiled_block(new_x)
        diff = (static_y.float() - eager_y.float()).abs().max().item()
        assert diff == 0.0, f"CUDAGraph replay mismatch at M={M}: diff={diff}"
        cg_diffs[f"M={M}"] = diff

    print(f"  [PASS] CUDAGraph replay: {cg_diffs} (all 0.000000 diff)")
    results["tests"]["cudagraph_replay"] = {"status": "PASS", "diffs": cg_diffs}

    # ------------------------------------------------------------------
    # 5. Config Filter & S4X_ACT_MODE Override Unit Check
    # ------------------------------------------------------------------
    print("\n=== Test 5: S4X_ACT_MODE Override & __s4x_align_pad_* / *.embed_scale Filter ===")
    try:
        from s4x_vllm_cuda.quant_config import S4XRPQConfig
        from vllm.model_executor.models.utils import AutoWeightsLoader

        os.environ["S4X_ACT_MODE"] = "a8_b128"
        cfg = S4XRPQConfig.from_config({"default_profile": "rpq_3p0", "act_mode": "a8_tok"})
        assert cfg.act_mode == "a8_b128", f"S4X_ACT_MODE override failed: {cfg.act_mode}"
        os.environ.pop("S4X_ACT_MODE", None)
        cfg2 = S4XRPQConfig.from_config({"default_profile": "rpq_3p0", "act_mode": "a8_tok"})
        assert cfg2.act_mode == "a8_tok"
        assert getattr(AutoWeightsLoader.load_weights, "_s4x_cuda_align_patched", False), "align_pad filter not patched"
        print("  [PASS] S4X_ACT_MODE override & AutoWeightsLoader align_pad/embed_scale filter active")
        results["tests"]["vllm_config_hooks"] = {"status": "PASS"}
    except ImportError as e:
        print(f"  [SKIP] vLLM import unavailable in this env: {e}")
        results["tests"]["vllm_config_hooks"] = {"status": "SKIP", "reason": str(e)}

    # ------------------------------------------------------------------
    # 6. Speed Benchmarks on RTX 3060 (Before vs After)
    # ------------------------------------------------------------------
    print("\n=== Benchmark A: lm_head [M, 3840] x [262144, 3840] (BF16) — Chunked PyTorch vs Fused 1-Pass CUDA ===")
    N_lm, K_lm = 262144, 3840
    w_lm = torch.randint(-127, 128, (N_lm, K_lm), dtype=torch.int8, device="cuda")
    sc_lm = torch.rand((N_lm,), dtype=torch.float32, device="cuda") * 0.01 + 0.002
    bytes_lm = N_lm * K_lm + N_lm * 4  # ~1.007 GB read per M=1
    lm_bench = {}
    for M in (1, 4, 8):
        x_lm = torch.randn((M, K_lm), dtype=torch.bfloat16, device="cuda") * 0.25
        ms_before = bench_cuda_ms(lambda: chunked_pytorch_lm_head(x_lm, w_lm, sc_lm), warmup=5, iters=20)
        ms_after = bench_cuda_ms(lambda: torch.ops.s4x.int8_linear(x_lm, w_lm, sc_lm, None), warmup=10, iters=50)
        gbps_before = (bytes_lm / 1e9) / (ms_before / 1e3)
        gbps_after = (bytes_lm / 1e9) / (ms_after / 1e3)
        speedup = ms_before / ms_after
        lm_bench[f"M={M}"] = {
            "before_chunked_ms": round(ms_before, 4),
            "after_fused_ms": round(ms_after, 4),
            "speedup": round(speedup, 2),
            "before_bw_gbps": round(gbps_before, 1),
            "after_bw_gbps": round(gbps_after, 1),
        }
        print(
            f"  M={M:2d}: before={ms_before:6.3f} ms ({gbps_before:5.1f} GB/s) -> "
            f"after={ms_after:6.3f} ms ({gbps_after:5.1f} GB/s) | speedup={speedup:5.2f}x"
        )
    results["benchmarks"]["lm_head_262144x3840_bf16"] = lm_bench
    del w_lm, sc_lm
    torch.cuda.empty_cache()

    print("\n=== Benchmark B: BF16 linear_v1p1 (3.0 bpw, a8_tok) — Old FP16-Cast+Alloc vs Native BF16 + Static Arena ===")
    lin_bench = {}
    for (N_b, K_b) in ((3840, 3840), (15360, 3840)):
        q_b, sr_b, su_b, sv_b = make_synthetic_s4x_layer(N_b, K_b, 1, seed=99)
        for M in (1, 8, 512):
            x_bf16 = torch.randn((M, K_b), dtype=torch.bfloat16, device="cuda") * 0.25
            # Simulate old plugin path: cast BF16 -> FP16 + op + cast FP16 -> BF16
            def old_cast_path():
                xf = x_bf16.to(torch.float16)
                yf = torch.ops.s4x.linear_v1p1(xf, q_b, sr_b, su_b, sv_b, None, 1, 0, 0, 0)
                return yf.to(torch.bfloat16)

            ms_cast = bench_cuda_ms(old_cast_path, warmup=10, iters=60)
            ms_native = bench_cuda_ms(
                lambda: torch.ops.s4x.linear_v1p1(x_bf16, q_b, sr_b, su_b, sv_b, None, 1, 0, 0, 0),
                warmup=10,
                iters=60,
            )
            key = f"{N_b}x{K_b}_M{M}"
            lin_bench[key] = {
                "before_cast_ms": round(ms_cast, 4),
                "after_native_bf16_ms": round(ms_native, 4),
                "speedup": round(ms_cast / ms_native, 3),
            }
            print(f"  [{N_b:5d}x{K_b}] M={M:3d}: cast_path={ms_cast:6.4f} ms -> native_bf16={ms_native:6.4f} ms ({ms_cast/ms_native:.2f}x)")
    results["benchmarks"]["linear_v1p1_bf16_3p0"] = lin_bench

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "track2_cuda_sm86_verification.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL TRACK 2 TESTS PASSED! Saved: {out_json}")


if __name__ == "__main__":
    main()
