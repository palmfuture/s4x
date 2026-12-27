#!/usr/bin/env python3
# Copyright 2026 palmfuture labs / S4X Authors
# SPDX-License-Identifier: Apache-2.0
"""
Deterministic Unit Test Suite for:
  1. `eval/palmfuture_eval.py` (statistical CIs, McNemar exact test, reasoning/code/GSM8K parsers,
     isolated subprocess HumanEval runner, token fingerprinting, MMLU category mapping)
  2. C-ABI Split-K Workspace Contract (`s4x_gemm_v1p1_sm86.cu`, `s4x_gemm_v1p1_sm121.cu`,
     and `adapters/vllm/s4x_rpq_cuda/csrc/s4x_torch_ops_cuda.cpp`)
  3. Optional PyTorch tests for `eval/s4x_kv_paper_ablation.py` (RHT orthogonality, SQNR,
     all 10 KV quantization methods roundtrip & bitwidth accounting, KL/Top-1/Top-5 metrics)

Runs with zero third-party dependencies on plain Python 3 (`make test-eval`), and
automatically enables the PyTorch KV ablation math checks when `torch` is installed.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "eval"))

import palmfuture_eval as pe  # noqa: E402


# ------------------------------------------------------------------------------
# Model of kernel auto Split-K & adapter workspace contract (exact match to C++)
# ------------------------------------------------------------------------------
def _sm86_auto_sk_mode1(M: int, N: int, K: int, act_mode: int) -> int:
    max_sk = max(1, (K // 128) if act_mode == 1 else (K // 64))
    n_ctas = (N + 31) // 32
    if n_ctas <= 16:
        sk = min(24, (224 + n_ctas - 1) // n_ctas)
    elif K >= 16384:
        sk = 16
    elif n_ctas <= 32:
        sk = 8
    elif n_ctas <= 128:
        sk = 8 if (M >= 4 and K >= 8192) else 6
    else:
        sk = 4 if (M >= 4 and K <= 6656) else 6
    max_ws_sk = max(1, 64 // M)
    sk = min(sk, max_ws_sk, max_sk)
    k_tiles_h = K >> 6
    kt_per_split_h = ((((k_tiles_h >> 1) + sk - 1) // sk) << 1) if act_mode == 1 else ((k_tiles_h + sk - 1) // sk)
    return (k_tiles_h + kt_per_split_h - 1) // kt_per_split_h


def _sm86_auto_sk_mode8(M: int, N: int, K: int, act_mode: int) -> int:
    max_sk = max(1, (K // 128) if act_mode == 1 else (K // 64))
    n_ctas = (N + 63) // 64
    m_ctas = (M + 15) // 16
    base_ctas = n_ctas * m_ctas
    if base_ctas <= 16:
        sk = min(16, (112 + base_ctas - 1) // base_ctas)
    elif K >= 16384:
        sk = 8
    elif base_ctas <= 168:
        sk = 6 if (K >= 6144 and M <= 8) else 4
    else:
        sk = 4 if K >= 4096 else 2
    max_ws_sk = max(1, 64 // M)
    sk = min(max(1, sk), max_ws_sk, max_sk)
    k_tiles_h = K >> 6
    kt_per_split_h = ((((k_tiles_h >> 1) + sk - 1) // sk) << 1) if act_mode == 1 else ((k_tiles_h + sk - 1) // sk)
    return (k_tiles_h + kt_per_split_h - 1) // kt_per_split_h


def _sm121_auto_sk_mode1(M: int, N: int, K: int, act_mode: int) -> int:
    max_sk = max(1, (K // 128) if act_mode == 1 else (K // 64))
    n_ctas = (N + 31) // 32
    if n_ctas <= 16:
        sk = min(24, (192 + n_ctas - 1) // n_ctas)
    elif n_ctas >= 512:
        sk = 1
    elif n_ctas >= 384:
        sk = 4
    elif n_ctas == 128:
        sk = 6
    else:
        sk = min(8, max(1, (384 + n_ctas - 1) // n_ctas))
    max_ws_sk = max(1, 64 // M)
    sk = min(sk, max_ws_sk, max_sk)
    k_tiles_h = K >> 6
    kt_per_split_h = ((((k_tiles_h >> 1) + sk - 1) // sk) << 1) if act_mode == 1 else ((k_tiles_h + sk - 1) // sk)
    return (k_tiles_h + kt_per_split_h - 1) // kt_per_split_h


def _sm121_auto_sk_mode8(M: int, N: int, K: int, act_mode: int) -> int:
    max_sk = max(1, (K // 128) if act_mode == 1 else (K // 64))
    n_ctas = (N + 63) // 64
    m_ctas = (M + 15) // 16
    base_ctas = n_ctas * m_ctas
    if base_ctas <= 16:
        sk = min(16, (192 + base_ctas - 1) // base_ctas)
    elif base_ctas >= 104:
        sk = 2
    elif base_ctas >= 64:
        sk = 6 if (K >= 6144 and M <= 8) else (3 if M <= 8 else 2)
    else:
        sk = min(8, max(1, (192 + base_ctas - 1) // base_ctas))
    max_ws_sk = max(1, 64 // M)
    sk = min(max(1, sk), max_ws_sk, max_sk)
    k_tiles_h = K >> 6
    kt_per_split_h = ((((k_tiles_h >> 1) + sk - 1) // sk) << 1) if act_mode == 1 else ((k_tiles_h + sk - 1) // sk)
    return (k_tiles_h + kt_per_split_h - 1) // kt_per_split_h


def _adapter_sk_alloc(M: int, K: int, act_mode: int, split_k: int = 0) -> int:
    max_sk = max(1, (K // 128) if act_mode == 1 else (K // 64))
    auto_max_sk = min(24, max(1, 64 // M))
    return min(split_k, max_sk) if split_k > 0 else min(auto_max_sk, max_sk)


class TestPalmfutureEvalStats(unittest.TestCase):
    def test_wilson_ci_edges_and_symmetry(self) -> None:
        self.assertEqual(pe.wilson_ci(0, 0), (0.0, 0.0))
        lo0, hi0 = pe.wilson_ci(0, 100)
        self.assertAlmostEqual(lo0, 0.0, places=15)
        self.assertGreater(hi0, 0.0)
        self.assertLess(hi0, 0.05)

        lo1, hi1 = pe.wilson_ci(100, 100)
        self.assertAlmostEqual(hi1, 1.0, places=15)
        self.assertGreater(lo1, 0.95)

        lo_mid, hi_mid = pe.wilson_ci(50, 100)
        self.assertAlmostEqual(lo_mid + hi_mid, 1.0, places=9)
        self.assertLess(lo_mid, 0.5)
        self.assertGreater(hi_mid, 0.5)

    def test_mcnemar_exact_p(self) -> None:
        # Identical outcomes -> p = 1.0
        res_eq = pe.mcnemar_exact_p([1, 0, 1, 1], [1, 0, 1, 1])
        self.assertEqual(res_eq["discordant_n"], 0)
        self.assertEqual(res_eq["p_value"], 1.0)

        # Balanced discordant pairs (b == c == 20) -> p = 1.0
        ref = [1] * 20 + [0] * 20 + [1] * 60
        cand = [0] * 20 + [1] * 20 + [1] * 60
        res_bal = pe.mcnemar_exact_p(ref, cand)
        self.assertEqual(res_bal["regressions_b"], 20)
        self.assertEqual(res_bal["improvements_c"], 20)
        self.assertEqual(res_bal["p_value"], 1.0)

        # Strongly asymmetric (b=30, c=2) -> highly significant p < 0.001
        ref_s = [1] * 30 + [0] * 2 + [1] * 68
        cand_s = [0] * 30 + [1] * 2 + [1] * 68
        res_sig = pe.mcnemar_exact_p(ref_s, cand_s)
        self.assertEqual(res_sig["regressions_b"], 30)
        self.assertEqual(res_sig["improvements_c"], 2)
        self.assertLess(res_sig["p_value"], 0.001)

    def test_summarize_binary_paired_delta_ci(self) -> None:
        ref = [1] * 90 + [0] * 10
        cand = [1] * 85 + [0] * 5 + [1] * 3 + [0] * 7  # b=5, c=3 -> delta = -2.0 pp
        rep = pe.summarize_binary(cand, ref)
        self.assertEqual(rep["n"], 100)
        self.assertEqual(rep["correct"], 88)
        self.assertEqual(rep["acc_pct"], 88.0)
        self.assertEqual(rep["delta_vs_bf16_pp"], -2.0)
        lo, hi = rep["delta_ci95_pp"]
        self.assertLess(lo, -2.0)
        self.assertGreater(hi, -2.0)
        # Contains 0 since b=5 vs c=3 is not statistically significant
        self.assertGreater(hi, 0.0)
        self.assertGreater(rep["mcnemar"]["p_value"], 0.05)

    def test_bootstrap_ci_determinism_and_edges(self) -> None:
        self.assertEqual(pe.bootstrap_ci([]), (0.0, 0.0))
        self.assertEqual(pe.bootstrap_ci([3.5]), (3.5, 3.5))
        vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        ci1 = pe.bootstrap_ci(vals, n_boot=500, seed=42)
        ci2 = pe.bootstrap_ci(vals, n_boot=500, seed=42)
        self.assertEqual(ci1, ci2)
        self.assertLess(ci1[0], 4.5)
        self.assertGreater(ci1[1], 4.5)

    def test_sha256_tokens_determinism(self) -> None:
        h1 = pe.sha256_tokens([[1, 2, 3], [4, 5]])
        h2 = pe.sha256_tokens([[1, 2, 3], [4, 5]])
        h3 = pe.sha256_tokens([[1, 2, 3], [4, 6]])
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(len(h1), 64)

    def test_mmlu_super_category(self) -> None:
        self.assertEqual(pe.mmlu_super_category("machine_learning"), "STEM")
        self.assertEqual(pe.mmlu_super_category("professional_law"), "Humanities")
        self.assertEqual(pe.mmlu_super_category("high_school_macroeconomics"), "Social Sciences")
        self.assertEqual(pe.mmlu_super_category("clinical_knowledge"), "Other")


class TestPalmfutureEvalParsers(unittest.TestCase):
    def test_strip_reasoning_blocks(self) -> None:
        mg = (
            "<|start|>assistant to=self<|message|>Let me think: 2+2=4.<|eom|>"
            "<|start|>assistant to=user<|message|>```python\ndef add(a, b):\n    return a + b\n```<|eot|>"
        )
        stripped = pe._strip_reasoning_blocks(mg)
        self.assertNotIn("Let me think", stripped)
        self.assertIn("def add(a, b):", stripped)

        think = "<think>scratchpad 999</think>\n#### 42"
        self.assertEqual(pe._strip_reasoning_blocks(think).strip(), "#### 42")

        m_think = "[THINK]internal[/THINK]result"
        self.assertEqual(pe._strip_reasoning_blocks(m_think).strip(), "result")

    def test_extract_python_completion(self) -> None:
        prompt = "def double(x: int) -> int:\n"
        fenced_full = (
            "<|start|>assistant to=self<|message|>plan<|eom|>"
            "<|start|>assistant to=user<|message|>```python\ndef double(x: int) -> int:\n    return x * 2\n```<|eot|>"
        )
        code1 = pe._extract_python_completion(prompt, fenced_full, "double")
        self.assertIn("def double(x: int) -> int:", code1)
        self.assertIn("return x * 2", code1)

        fenced_body = "```python\n    return x * 2\n```"
        code2 = pe._extract_python_completion(prompt, fenced_body, "double")
        self.assertTrue(code2.startswith(prompt))
        self.assertIn("return x * 2", code2)

        raw = "    return x * 2\n\ndef extra():\n    pass\n"
        code3 = pe._extract_python_completion(prompt, raw, "double")
        self.assertIn("return x * 2", code3)
        self.assertNotIn("def extra", code3)

    def test_extract_gsm8k_number(self) -> None:
        self.assertEqual(pe._extract_gsm8k_number("Step 1... #### 42"), "42")
        self.assertEqual(pe._extract_gsm8k_number("Total cost #### $1,234.50"), "1234.50")
        self.assertEqual(pe._extract_gsm8k_number("<think>9999</think>Answer is -17"), "-17")
        self.assertEqual(
            pe._extract_gsm8k_number(
                "<|start|>assistant to=self<|message|>wrong 100<|eom|>"
                "<|start|>assistant to=user<|message|>Final: #### 256<|eot|>"
            ),
            "256",
        )
        self.assertIsNone(pe._extract_gsm8k_number("no digits here"))

    def test_execute_humaneval_test(self) -> None:
        self.assertTrue(pe._execute_humaneval_test("def f(x):\n    return x + 1\nassert f(2) == 3\n"))
        self.assertFalse(pe._execute_humaneval_test("def f(x):\n    return x\nassert f(2) == 3\n"))
        self.assertFalse(pe._execute_humaneval_test("while True:\n    pass\n", timeout_s=0.3))


class TestSplitKWorkspaceContract(unittest.TestCase):
    def test_adapter_workspace_covers_all_auto_splitk(self) -> None:
        Ms = [1, 2, 3, 4, 5, 8, 12, 16, 24, 32, 48, 64]
        Ns = [128, 256, 512, 1024, 3840, 4096, 6656, 15360, 19968, 151936]
        Ks = [64, 128, 256, 512, 4096, 6656, 8192, 16384, 19968, 32768]
        checked = 0
        for act_mode in (0, 1, 2):
            for K in Ks:
                if act_mode == 1 and (K % 128) != 0:
                    continue
                for M in Ms:
                    sk_alloc = _adapter_sk_alloc(M, K, act_mode, split_k=0)
                    for N in Ns:
                        sk_sm86_m1 = _sm86_auto_sk_mode1(M, N, K, act_mode)
                        sk_sm86_m8 = _sm86_auto_sk_mode8(M, N, K, act_mode)
                        sk_sm121_m1 = _sm121_auto_sk_mode1(M, N, K, act_mode)
                        sk_sm121_m8 = _sm121_auto_sk_mode8(M, N, K, act_mode)
                        need_sk = max(sk_sm86_m1, sk_sm86_m8, sk_sm121_m1, sk_sm121_m8)
                        self.assertGreaterEqual(
                            sk_alloc,
                            need_sk,
                            f"Workspace under-allocation at M={M} N={N} K={K} act={act_mode}: "
                            f"sk_alloc={sk_alloc} < need_sk={need_sk}",
                        )
                        self.assertLessEqual(sk_alloc * M, 64)
                        checked += 1
        self.assertGreater(checked, 2000)

    def test_cpp_adapter_contains_fixed_contract(self) -> None:
        cpp = (REPO_ROOT / "adapters/vllm/s4x_rpq_cuda/csrc/s4x_torch_ops_cuda.cpp").read_text()
        self.assertIn("act_mode == S4X_V1P1_ACT_B128", cpp)
        self.assertIn("std::min(24, std::max(1, 64 / static_cast<int>(M)))", cpp)
        self.assertNotIn("std::min(8, max_sk)", cpp)

    def test_rocm_rht64_and_spdx_present(self) -> None:
        rocm_h = (REPO_ROOT / "kernels/rocm_gfx1200/s4x_gemm_v1p1_gfx1200.h").read_text()
        rocm_hip = (REPO_ROOT / "kernels/rocm_gfx1200/s4x_gemm_v1p1_gfx1200.hip").read_text()
        self.assertIn("s4x_v1p1_gfx1200_gemm_f16_rht64", rocm_h)
        self.assertIn("s4x_v1p1_gfx1200_fused_rht64_quant_a8", rocm_h)
        self.assertIn("s4x_v1p1_gfx1200_rht64_unrot_f16", rocm_h)
        self.assertIn("warp_fwht64_inreg", rocm_hip)

        for rel in (
            "kernels/cuda_sm86/s4x_gemm_v1p1_sm86.h",
            "kernels/cuda_sm86/s4x_gemm_v1p1_sm86.cu",
            "kernels/cuda_sm86/s4x_kv_v1_sm86.cu",
            "kernels/cuda_sm121/s4x_gemm_v1p1_sm121.h",
            "kernels/cuda_sm121/s4x_gemm_v1p1_sm121.cu",
            "kernels/cuda_sm121/s4x_kv_v1_sm121.cu",
            "eval/palmfuture_eval.py",
            "eval/s4x_kv_paper_ablation.py",
        ):
            txt = (REPO_ROOT / rel).read_text()[:400]
            self.assertIn("SPDX-License-Identifier: Apache-2.0", txt, f"Missing SPDX header in {rel}")


class TestKVPaperAblationOptionalTorch(unittest.TestCase):
    @unittest.skipIf(pe.torch is None, "PyTorch not installed in this environment")
    def test_rht_orthogonality_and_kv_quant_ops(self) -> None:
        import torch
        import s4x_kv_paper_ablation as kva

        dev = torch.device("cpu")
        R64 = kva._rht_from_mask(64, kva.SIGN_K64, 0, dev)
        err64 = (R64.T @ R64 - torch.eye(64)).abs().max().item()
        self.assertLess(err64, 1e-5)

        R128 = kva._rht_from_mask(128, kva.SIGN_V128_LO, kva.SIGN_V128_HI, dev)
        err128 = (R128.T @ R128 - torch.eye(128)).abs().max().item()
        self.assertLess(err128, 1e-5)

        ops = kva.KVQuantOpsPaper(128, dev)
        torch.manual_seed(0)
        K = torch.randn(1, 2, 128, 128, dtype=torch.bfloat16)
        V = torch.randn(1, 2, 128, 128, dtype=torch.bfloat16)
        base_cache = kva.DynamicCache()
        base_cache.update(K, V, 0)
        for method in (
            "BF16",
            "FP8_E4M3",
            "INT8_g128",
            "NVFP4_b16",
            "S4X_KV_v1",
            "S4X_KV_v1_Refit",
            "S4X_KV_v1p1_K5V4",
            "S4X_KV_v2_PW128_K4V4",
            "S4X_KV_v2_PW128_K5V4",
            "K3_QJL1",
        ):
            c_copy = kva.clone_cache(base_cache)
            stats = kva.apply_kv_method(c_copy, ops, method, sink=0, win=0)
            self.assertGreater(stats["k_sqnr_db"], 14.0, f"Low Key SQNR for {method}: {stats}")
            self.assertGreater(stats["v_sqnr_db"], 14.0, f"Low Value SQNR for {method}: {stats}")

        # Verify compute_metrics exact identity (KL=0, Top-1=100%, Top-5=100%)
        logits = torch.randn(32, 64, dtype=torch.float32)
        targets = torch.randint(0, 64, (32,))
        m_id = kva.compute_metrics(logits, logits, targets)
        self.assertAlmostEqual(m_id["kl"], 0.0, places=5)
        self.assertAlmostEqual(m_id["top1_pct"], 100.0, places=3)
        self.assertAlmostEqual(m_id["top5_pct"], 100.0, places=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
