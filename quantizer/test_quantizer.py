#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
Automated CPU Verification Suite for the S4X-RPQ v1.1 Quantizer & 256 B-Aligned Exporter.

Runs locally on macOS/Linux CPU without requiring a GPU:
  1. Verifies exact 0-bit parity of tbl_256 and tbl_1024 against reference/s4x_ref_decoder_v1p1.py
     and spec/test_vectors_v1p1.json (exact element values, FNV-1a hashes, and SHA-256 digests).
  2. Verifies two-sided RHT-128 / RHT-64 orthogonality and exact inverse round-trip.
  3. Encodes synthetic N(0, 1) Gaussian matrices across all 4 normative profiles
     (rpq_2p5, rpq_3p0, rpq_3p5, rpq_4p0), decodes every strip using the normative reference
     decoder (reference/s4x_ref_decoder_v1p1.py), and verifies:
       - exact strip byte sizes (320 / 384 / 448 / 512 B)
       - 0-bit mismatch between encoder internal reconstruction and normative reference decoder
       - strong SQNR (> 13 dB at 2.5 bpw up to > 21 dB at 4.0 bpw)
       - end-to-end linear layer output fidelity Y = X W^T vs (X U) Q_rot^T V^T
  4. Tests per-row symmetric INT8 embedding quantization (weight_i8 + scale_f32).
  5. Tests the 256 B-aligned .safetensors writer on a dummy model dict (including mixed
     aligned & unaligned tensor sizes) and asserts every real tensor and every q_data tensor
     satisfies (8 + header_len + data_offsets[0]) % 256 == 0.
  6. Runs cli.py end-to-end on a synthetic local HuggingFace checkpoint directory and verifies
     exported .safetensors alignment, s4x_manifest.json schema, config.json quantization_config,
     and reference decoding of exported q_data tensors.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import time

QUANTIZER_DIR = Path(__file__).resolve().parent
REPO_ROOT = QUANTIZER_DIR.parent
REF_DIR = REPO_ROOT / "reference"
SPEC_DIR = REPO_ROOT / "spec"

for p in (str(QUANTIZER_DIR), str(REF_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import s4x_ref_decoder_v1p1 as ref_dec  # noqa: E402
from s4x_trellis_encoder import (  # noqa: E402
    PROFILES,
    STRIP_COLS,
    STRIP_ROWS,
    TwoSidedRHT,
    build_s8_table,
    encode_strips,
    preinvert_block64_diag,
    quantize_linear_weight,
    s4x_v1p1_init_s8_table_256,
    s4x_v1p1_init_s8_table_1024,
)
from s4x_exporter import (  # noqa: E402
    RawTensor,
    quantize_per_row_symmetric_int8,
    read_safetensors_file,
    verify_aligned_safetensors,
    write_aligned_safetensors,
)
from cli import main as cli_main, quantize_checkpoint  # noqa: E402
from auto_alloc import (  # noqa: E402
    INT8_PER_ROW_RATE,
    NORMATIVE_RATES,
    TensorAllocationItem,
    build_aplus_allocation,
    build_simple_allocation,
    evaluate_auto_vs_simple_gate,
    parse_target_size,
    save_allocation_plan,
    solve_knapsack_allocation,
    tensor_quant_bytes,
)


def _gaussian_matrix(rows: int, cols: int, seed: int) -> list:
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(rows)]


def _matmul_nt(a: list, b: list) -> list:
    """Compute A @ B^T for A[M, K] and B[N, K]."""
    m, k = len(a), len(a[0])
    n = len(b)
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for j in range(n):
            bj = b[j]
            s = 0.0
            for t in range(k):
                s += ai[t] * bj[t]
            oi[j] = s
    return out


def _sqnr_db_2d(ref: list, est: list) -> float:
    sig = 0.0
    err = 0.0
    for r_row, e_row in zip(ref, est):
        for rv, ev in zip(r_row, e_row):
            sig += rv * rv
            d = rv - ev
            err += d * d
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


def test_1_table_parity() -> None:
    print("[Test 1] Normative int8 table parity (tbl_256 & tbl_1024)")
    vectors = json.loads((SPEC_DIR / "test_vectors_v1p1.json").read_text(encoding="utf-8"))

    enc_256 = s4x_v1p1_init_s8_table_256()
    enc_1024 = s4x_v1p1_init_s8_table_1024()
    ref_256 = ref_dec.build_s8_table(256)
    ref_1024 = ref_dec.build_s8_table(1024)

    assert enc_256 == ref_256, "tbl_256 element mismatch vs reference decoder!"
    assert enc_1024 == ref_1024, "tbl_1024 element mismatch vs reference decoder!"
    assert enc_256 == build_s8_table(256)
    assert enc_1024 == build_s8_table(1024)

    b256 = struct.pack("256b", *enc_256)
    b1024 = struct.pack("1024b", *enc_1024)
    fnv_256 = f"0x{ref_dec.fnv1a_64(b256):016x}"
    fnv_1024 = f"0x{ref_dec.fnv1a_64(b1024):016x}"
    sha_256 = hashlib.sha256(b256).hexdigest()
    sha_1024 = hashlib.sha256(b1024).hexdigest()

    assert fnv_256 == vectors["s8_table_256_fnv1a"], f"tbl_256 FNV-1a mismatch: {fnv_256}"
    assert fnv_1024 == vectors["s8_table_1024_fnv1a"], f"tbl_1024 FNV-1a mismatch: {fnv_1024}"
    assert sha_256 == vectors["s8_table_256_sha256"], f"tbl_256 SHA-256 mismatch: {sha_256}"
    assert sha_1024 == vectors["s8_table_1024_sha256"], f"tbl_1024 SHA-256 mismatch: {sha_1024}"
    print(f"  PASS tbl_256  fnv1a={fnv_256} sha256={sha_256[:16]}... (0-bit mismatch)")
    print(f"  PASS tbl_1024 fnv1a={fnv_1024} sha256={sha_1024[:16]}... (0-bit mismatch)")


def test_2_two_sided_rht_orthogonality() -> None:
    print("[Test 2] Two-sided RHT-128 & RHT-64 orthogonality")
    rht = TwoSidedRHT()
    for rows, cols in [(128, 128), (64, 64), (128, 64)]:
        w = _gaussian_matrix(rows, cols, seed=100 + rows + cols)
        w_rot = rht.rotate_weight(w)
        w_rec = rht.unrotate_weight(w_rot)
        max_err = max(
            abs(w[r][c] - w_rec[r][c])
            for r in range(rows)
            for c in range(cols)
        )
        assert max_err < 1e-5, f"RHT round-trip error too large for {(rows, cols)}: {max_err}"

        # Check Y = X W^T == (X U) W_rot^T V^T
        x = _gaussian_matrix(4, cols, seed=200 + cols)
        y_direct = _matmul_nt(x, w)
        x_rot = rht.apply_in(x)
        y_rot = _matmul_nt(x_rot, w_rot)
        y_rht = rht.apply_out_inv(y_rot)
        y_err = max(
            abs(y_direct[r][c] - y_rht[r][c])
            for r in range(len(x))
            for c in range(rows)
        )
        assert y_err < 1e-4, f"Two-sided linear identity error for {(rows, cols)}: {y_err}"
        print(f"  PASS shape=({rows}x{cols}) roundtrip_max_err={max_err:.2e} linear_max_err={y_err:.2e}")


def test_3_all_profiles_encode_decode_sqnr() -> dict:
    print("[Test 3] All 4 profiles: encode + reference decode 0-bit parity + SQNR")
    rht = TwoSidedRHT()
    N, K = 128, 128
    w = _gaussian_matrix(N, K, seed=42)
    x = _gaussian_matrix(8, K, seed=99)
    y_true = _matmul_nt(x, w)
    x_rot = rht.apply_in(x)

    expected_strip_bytes = {
        "rpq_2p5": 320,
        "rpq_3p0": 384,
        "rpq_3p5": 448,
        "rpq_4p0": 512,
    }
    min_sqnr_db = {
        "rpq_2p5": 13.0,
        "rpq_3p0": 15.5,
        "rpq_3p5": 18.0,
        "rpq_4p0": 21.0,
    }
    results = {}

    for pname in ["rpq_2p5", "rpq_3p0", "rpq_3p5", "rpq_4p0"]:
        t0 = time.time()
        res = quantize_linear_weight(w, profile=pname, rht=rht, n_starts=2, apply_rht=True)
        elapsed = time.time() - t0
        prof = PROFILES[pname]
        ref_prof = ref_dec.PROFILES_V1P1[pname]
        ref_tbl = ref_dec.build_s8_table(ref_prof.n_bins)

        nt, kt = N // STRIP_ROWS, K // STRIP_COLS
        sb = prof.strip_bytes
        assert sb == expected_strip_bytes[pname], f"Wrong strip_bytes for {pname}: {sb}"

        q_data_raw = res["q_data"]
        if isinstance(q_data_raw, (bytes, bytearray)):
            q_bytes = bytes(q_data_raw)
            assert res["q_data_shape"] == (nt, kt, sb)
        else:
            assert tuple(q_data_raw.shape) == (nt, kt, sb)
            q_bytes = q_data_raw.detach().cpu().contiguous().numpy().tobytes() if hasattr(q_data_raw, "detach") else q_data_raw.tobytes()

        assert len(q_bytes) == nt * kt * sb

        # Decode every single 16x64 strip using normative reference/s4x_ref_decoder_v1p1.py
        ref_q_s8 = [[0] * K for _ in range(N)]
        for ni in range(nt):
            for ki in range(kt):
                off = (ni * kt + ki) * sb
                strip_b = q_bytes[off : off + sb]
                dec_1024 = ref_dec.decode_strip_v1p1_s8(strip_b, ref_prof, ref_tbl)
                for dr in range(STRIP_ROWS):
                    r = ni * STRIP_ROWS + dr
                    c0 = ki * STRIP_COLS
                    ref_q_s8[r][c0 : c0 + STRIP_COLS] = dec_1024[dr * STRIP_COLS : (dr + 1) * STRIP_COLS]

        # Assert exact 0-bit mismatch on int8 weights AND float32 Q_rot
        enc_q_s8 = res["q_s8"]
        enc_q_rot = res["q_rot"]
        s_row_eff = res["s_row_eff"]
        if hasattr(enc_q_s8, "tolist"):
            enc_q_s8 = enc_q_s8.tolist()
            enc_q_rot = enc_q_rot.tolist()
            s_row_eff = s_row_eff.tolist()

        s8_mismatches = 0
        f32_mismatches = 0
        for r in range(N):
            sr = struct.unpack("<f", struct.pack("<f", float(s_row_eff[r])))[0]
            for c in range(K):
                if int(enc_q_s8[r][c]) != int(ref_q_s8[r][c]):
                    s8_mismatches += 1
                ref_w = struct.unpack("<f", struct.pack("<f", float(ref_q_s8[r][c]) * sr))[0]
                enc_w = struct.unpack("<f", struct.pack("<f", float(enc_q_rot[r][c])))[0]
                if struct.pack("<f", ref_w) != struct.pack("<f", enc_w):
                    f32_mismatches += 1

        assert s8_mismatches == 0, f"{pname}: {s8_mismatches} int8 mismatches vs reference decoder!"
        assert f32_mismatches == 0, f"{pname}: {f32_mismatches} float32 bit mismatches vs reference decoder!"

        sqnr_w = res["sqnr_db"]
        assert sqnr_w > min_sqnr_db[pname], f"{pname}: SQNR {sqnr_w:.2f} dB <= threshold {min_sqnr_db[pname]} dB"

        # End-to-end linear output SQNR
        y_rot_q = _matmul_nt(x_rot, enc_q_rot)
        y_hat = rht.apply_out_inv(y_rot_q)
        sqnr_y = _sqnr_db_2d(y_true, y_hat)
        assert sqnr_y > min_sqnr_db[pname] - 1.0, f"{pname}: linear output SQNR too low: {sqnr_y:.2f} dB"

        results[pname] = {
            "strip_bytes": sb,
            "sqnr_w_db": round(sqnr_w, 2),
            "sqnr_y_db": round(sqnr_y, 2),
            "s8_mismatches": s8_mismatches,
            "f32_mismatches": f32_mismatches,
            "elapsed_sec": round(elapsed, 3),
        }
        print(
            f"  PASS {pname} | strip={sb:3d} B | SQNR(W)={sqnr_w:5.2f} dB | "
            f"SQNR(Y)={sqnr_y:5.2f} dB | 0-bit mismatch (s8=0, f32=0) | {elapsed:.2f}s"
        )
    return results


def test_4_embedding_int8_per_row() -> None:
    print("[Test 4] Per-row symmetric INT8 embedding quantizer")
    emb = _gaussian_matrix(64, 128, seed=777)
    q_i8, scale_f32, deq = quantize_per_row_symmetric_int8(emb)
    assert len(q_i8) == 64 and len(q_i8[0]) == 128
    assert len(scale_f32) == 64
    for r in range(64):
        assert scale_f32[r] > 0.0
        for v in q_i8[r]:
            assert -127 <= v <= 127
    sqnr = _sqnr_db_2d(emb, deq)
    assert sqnr > 40.0, f"Per-row INT8 embedding SQNR too low: {sqnr:.2f} dB"
    print(f"  PASS shape=(64x128) range=[-127, 127] SQNR={sqnr:.2f} dB")


def test_5_aligned_safetensors_writer() -> dict:
    print("[Test 5] 256 B-aligned .safetensors writer & physical offset verification")
    rng = random.Random(1234)
    # Mix of 256 B-aligned tensors and deliberately unaligned sizes (17 B, 52 B, 100 B, 320 B)
    dummy_tensors = {
        "model.layers.0.self_attn.q_proj.q_data": RawTensor.from_u8_bytes(
            bytes(rng.getrandbits(8) for _ in range(8 * 2 * 384)), (8, 2, 384)
        ),
        "model.layers.0.self_attn.q_proj.s_row_eff": RawTensor.from_f32_list(
            [rng.uniform(0.01, 0.1) for _ in range(128)], (128,)
        ),
        "model.layers.0.mlp.down_proj.q_data": RawTensor.from_u8_bytes(
            bytes(rng.getrandbits(8) for _ in range(4 * 1 * 320)), (4, 1, 320)
        ),
        "model.layers.0.mlp.down_proj.s_row_eff": RawTensor.from_f32_list(
            [rng.uniform(0.01, 0.1) for _ in range(64)], (64,)
        ),
        "model.layers.0.input_layernorm.weight": RawTensor.from_f32_list(
            [1.0] * 13, (13,)  # 52 B (unaligned)
        ),
        "model.layers.0.scalar_unaligned": RawTensor.from_u8_bytes(
            bytes(range(17)), (17,)  # 17 B (unaligned)
        ),
        "model.embed_tokens.weight_i8": RawTensor.from_i8_list(
            [rng.randint(-127, 127) for _ in range(32 * 64)], (32, 64)
        ),
        "model.embed_tokens.scale_f32": RawTensor.from_f32_list(
            [0.02] * 32, (32,)  # 128 B (unaligned)
        ),
    }

    with tempfile.TemporaryDirectory(prefix="s4x_align_test_") as tmp:
        out_file = Path(tmp) / "dummy.safetensors"
        info = write_aligned_safetensors(
            dummy_tensors,
            out_file,
            metadata={"format": "s4x-rpq-v1.1", "alignment_bytes": "256"},
            align_bytes=256,
        )

        # Independent raw binary header parse
        with out_file.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(header_len).decode("utf-8"))

        assert (8 + header_len) % 256 == 0, f"(8 + header_len)={8 + header_len} not 256 B aligned!"
        q_data_checked = 0
        for key, meta in hdr.items():
            if key == "__metadata__" or key.startswith("__s4x_align_pad_"):
                continue
            data_offset = meta["data_offsets"][0]
            phys_offset = 8 + header_len + data_offset
            assert data_offset % 256 == 0, f"{key}: data_offset={data_offset} not 256 B aligned!"
            assert phys_offset % 256 == 0, f"{key}: phys_offset={phys_offset} not 256 B aligned!"
            if key.endswith(".q_data"):
                q_data_checked += 1

        assert q_data_checked == 2
        # Verify 100% byte-for-byte round-trip
        loaded, loaded_meta = read_safetensors_file(out_file)
        assert loaded_meta["format"] == "s4x-rpq-v1.1"
        assert set(loaded.keys()) == set(dummy_tensors.keys())
        for key, orig_rt in dummy_tensors.items():
            assert loaded[key] == orig_rt, f"Round-trip data mismatch for {key}!"

        print(
            f"  PASS file={info['size_bytes']} B | header_base={8 + header_len} B | "
            f"tensors={info['n_tensors']} | align_pads={info['n_align_pads']} | "
            f"q_data_checked={q_data_checked} (all % 256 == 0)"
        )
        return info


def test_6_cli_end_to_end() -> None:
    print("[Test 6] End-to-end CLI checkpoint quantization & export verification")
    with tempfile.TemporaryDirectory(prefix="s4x_cli_e2e_") as tmp:
        src_dir = Path(tmp) / "mini_hf_model"
        dst_dir = Path(tmp) / "mini_s4x_out"
        src_dir.mkdir(parents=True, exist_ok=True)

        # Build a synthetic mini HuggingFace checkpoint
        (src_dir / "config.json").write_text(
            json.dumps({"model_type": "llama", "hidden_size": 128, "vocab_size": 64}, indent=2),
            encoding="utf-8",
        )
        (src_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}), encoding="utf-8")

        w_q = _gaussian_matrix(128, 128, seed=10)
        w_o = _gaussian_matrix(128, 128, seed=11)
        w_emb = _gaussian_matrix(64, 128, seed=12)
        src_tensors = {
            "model.embed_tokens.weight": RawTensor.from_f32_list([v for r in w_emb for v in r], (64, 128)),
            "model.layers.0.self_attn.q_proj.weight": RawTensor.from_f32_list([v for r in w_q for v in r], (128, 128)),
            "model.layers.0.self_attn.o_proj.weight": RawTensor.from_f32_list([v for r in w_o for v in r], (128, 128)),
            "model.layers.0.input_layernorm.weight": RawTensor.from_f32_list([1.0] * 128, (128,)),
        }
        write_aligned_safetensors(src_tensors, src_dir / "model.safetensors", align_bytes=256)

        summary = quantize_checkpoint(
            model_arg=str(src_dir),
            output_dir=str(dst_dir),
            profile="rpq_3p0",
            act_mode="a8_b128",
            embed_dtype="int8_per_row",
            device="cpu",
            n_starts=2,
            quiet=True,
        )
        assert summary["n_linear_quantized"] == 2
        assert summary["n_embed_quantized"] == 1
        assert summary["n_tensors_kept"] == 1

        # Verify output alignment, manifest, and updated config.json
        st_info = verify_aligned_safetensors(dst_dir / "model.safetensors", align_bytes=256)
        assert st_info["base_offset"] % 256 == 0
        for k, abs_off in st_info["abs_offsets"].items():
            assert abs_off % 256 == 0, f"CLI output tensor {k} abs_off={abs_off} not 256 B aligned"

        manifest = json.loads((dst_dir / "s4x_manifest.json").read_text(encoding="utf-8"))
        vectors = json.loads((SPEC_DIR / "test_vectors_v1p1.json").read_text(encoding="utf-8"))
        assert manifest["format"] == "s4x-rpq-v1.1"
        assert manifest["alignment_bytes"] == 256
        assert manifest["tables"]["s8_256_sha256"] == vectors["s8_table_256_sha256"]
        assert manifest["tables"]["s8_1024_sha256"] == vectors["s8_table_1024_sha256"]
        assert manifest["layers"]["model.layers.0.self_attn.q_proj"]["tp_axis"] == "col"
        assert manifest["layers"]["model.layers.0.self_attn.o_proj"]["tp_axis"] == "row"

        cfg = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg["quantization_config"]["quant_method"] == "s4x_rpq"
        assert cfg["quantization_config"]["profile"] == "rpq_3p0"
        assert cfg["quantization_config"]["act_mode"] == "a8_b128"
        assert cfg["quantization_config"]["embed_dtype"] == "int8_per_row"
        assert (dst_dir / "tokenizer_config.json").exists()

        # Verify exported q_data decodes cleanly with reference decoder
        exported, _ = read_safetensors_file(dst_dir / "model.safetensors")
        q_rt = exported["model.layers.0.self_attn.q_proj.q_data"]
        assert q_rt.shape == (8, 2, 384) and q_rt.dtype == "U8"
        ref_prof = ref_dec.PROFILES_V1P1["rpq_3p0"]
        ref_tbl = ref_dec.build_s8_table(256)
        first_strip_q = ref_dec.decode_strip_v1p1_s8(q_rt.data[:384], ref_prof, ref_tbl)
        assert len(first_strip_q) == 1024

        print(
            f"  PASS CLI e2e | linear=2 embed=1 kept=1 | mean_SQNR={summary['mean_sqnr_db']:.2f} dB | "
            f"quant_method={cfg['quantization_config']['quant_method']} | 256 B aligned"
        )


def test_7_auto_alloc_and_target_size() -> None:
    print("[Test 7] Target-size parser, simple baseline, exact Knapsack DP & CLI mixed-rate export")
    assert parse_target_size("12.77GiB") == int(round(12.77 * 1024 ** 3))
    assert parse_target_size("14GB") == 14 * 1000 ** 3
    assert parse_target_size("512MiB") == 512 * 1024 ** 2

    # Build a synthetic 4-layer MoE problem (dense trunk locked to 4.0, 8 routed expert tensors)
    items = []
    for li in range(4):
        items.append(
            TensorAllocationItem(
                name=f"model.layers.{li}.self_attn.q_proj",
                shape=(128, 128),
                locked_profile="rpq_4p0",
                loss_by_rate={"rpq_4p0": 0.001},
            )
        )
        # Make layer 0 and layer 3 much more sensitive than middle layers 1 and 2
        sens = 5.0 if li in (0, 3) else 0.5
        items.append(
            TensorAllocationItem(
                name=f"model.layers.{li}.mlp.experts.gate_up_proj",
                shape=(8, 128, 128),
                loss_by_rate={
                    "rpq_2p5": sens * 0.040,
                    "rpq_3p0": sens * 0.015,
                    "rpq_3p5": sens * 0.006,
                    "rpq_4p0": sens * 0.002,
                },
            )
        )
        items.append(
            TensorAllocationItem(
                name=f"model.layers.{li}.mlp.experts.down_proj",
                shape=(8, 128, 64),
                loss_by_rate={
                    "rpq_2p5": sens * 0.060,
                    "rpq_3p0": sens * 0.020,
                    "rpq_3p5": sens * 0.008,
                    "rpq_4p0": sens * 0.002,
                },
            )
        )

    # Target budget == exact size of "dense 4.0 + all experts 3.0"
    baseline_bytes = sum(
        tensor_quant_bytes(it.shape, "rpq_4p0" if it.role != "routed_expert" else "rpq_3p0")
        for it in items
    )
    simple_alloc, simple_meta = build_simple_allocation(items, baseline_bytes)
    assert simple_meta["allocated_quant_bytes"] == baseline_bytes
    for it in items:
        expected = "rpq_4p0" if it.role != "routed_expert" else "rpq_3p0"
        assert simple_alloc[it.name] == expected, f"simple baseline mismatch on {it.name}: {simple_alloc[it.name]}"

    auto_alloc, auto_meta = solve_knapsack_allocation(items, baseline_bytes)
    assert auto_meta["exact_dp"] is True
    assert auto_meta["allocated_quant_bytes"] <= baseline_bytes
    # Edge layers 0 & 3 must get higher bitrate than insensitive middle layers 1 & 2
    assert NORMATIVE_RATES.index(auto_alloc["model.layers.0.mlp.experts.down_proj"]) > NORMATIVE_RATES.index(
        auto_alloc["model.layers.1.mlp.experts.gate_up_proj"]
    )
    simple_loss = sum(it.loss_by_rate[simple_alloc[it.name]] for it in items)
    assert auto_meta["predicted_loss"] < simple_loss

    gate_pass = evaluate_auto_vs_simple_gate(kl_simple=0.100, kl_auto=0.085, min_gain_pct=10.0)
    assert gate_pass["auto_beats_gate"] is True and gate_pass["recommended_default"] == "auto"
    gate_fail = evaluate_auto_vs_simple_gate(kl_simple=0.100, kl_auto=0.095, min_gain_pct=10.0)
    assert gate_fail["auto_beats_gate"] is False and gate_fail["recommended_default"] == "simple"

    # End-to-end CLI test with explicit mixed-rate allocation plan
    with tempfile.TemporaryDirectory(prefix="s4x_mixed_e2e_") as tmp:
        src_dir = Path(tmp) / "mini_hf"
        dst_dir = Path(tmp) / "mini_mixed"
        src_dir.mkdir(parents=True, exist_ok=True)
        (src_dir / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 128}), encoding="utf-8")
        w_q = _gaussian_matrix(128, 128, seed=21)
        w_o = _gaussian_matrix(128, 128, seed=22)
        write_aligned_safetensors(
            {
                "model.layers.0.self_attn.q_proj.weight": RawTensor.from_f32_list([v for r in w_q for v in r], (128, 128)),
                "model.layers.0.self_attn.o_proj.weight": RawTensor.from_f32_list([v for r in w_o for v in r], (128, 128)),
            },
            src_dir / "model.safetensors",
            align_bytes=256,
        )
        plan_path = save_allocation_plan(
            Path(tmp) / "plan.json",
            {
                "model.layers.0.self_attn.q_proj": "rpq_2p5",
                "model.layers.0.self_attn.o_proj": "rpq_4p0",
            },
            metadata={"strategy": "auto_knapsack"},
        )
        quantize_checkpoint(
            model_arg=str(src_dir),
            output_dir=str(dst_dir),
            allocation_plan=str(plan_path),
            device="cpu",
            n_starts=1,
            quiet=True,
        )
        manifest = json.loads((dst_dir / "s4x_manifest.json").read_text(encoding="utf-8"))
        assert manifest["layers"]["model.layers.0.self_attn.q_proj"]["profile"] == "rpq_2p5"
        assert manifest["layers"]["model.layers.0.self_attn.q_proj"]["strip_bytes"] == 320
        assert manifest["layers"]["model.layers.0.self_attn.o_proj"]["profile"] == "rpq_4p0"
        assert manifest["layers"]["model.layers.0.self_attn.o_proj"]["strip_bytes"] == 512
        verify_aligned_safetensors(dst_dir / "model.safetensors", align_bytes=256)

    print(
        f"  PASS auto_alloc | simple_loss={simple_loss:.4f} -> auto_loss={auto_meta['predicted_loss']:.4f} | "
        f"CLI mixed-rate manifest & 256 B alignment OK"
    )


def _ddfse_helpers():
    def chol_lower(A):
        n = len(A)
        L = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                s = sum(L[i][k] * L[j][k] for k in range(j))
                if i == j:
                    v = A[i][i] - s
                    if v <= 0.0:
                        raise ValueError(f"matrix is not positive definite at {i}: {v}")
                    L[i][j] = math.sqrt(v)
                else:
                    L[i][j] = (A[i][j] - s) / L[j][j]
        return L

    def inv_spd(A):
        n = len(A)
        L = chol_lower(A)
        inv = [[0.0] * n for _ in range(n)]
        for col in range(n):
            z = [0.0] * n
            for i in range(n):
                s = 1.0 if i == col else 0.0
                for k in range(i):
                    s -= L[i][k] * z[k]
                z[i] = s / L[i][i]
            x = [0.0] * n
            for i in range(n - 1, -1, -1):
                s = z[i]
                for k in range(i + 1, n):
                    s -= L[k][i] * x[k]
                x[i] = s / L[i][i]
            for i in range(n):
                inv[i][col] = x[i]
        return inv

    def upper_from_H(H):
        G = inv_spd(H)
        L = chol_lower(G)
        n = len(H)
        return [[L[j][i] for j in range(n)] for i in range(n)]

    def mm_row_lower(E, L):
        N = len(E)
        K = len(E[0])
        out = [[0.0] * K for _ in range(N)]
        for r in range(N):
            er = E[r]
            orow = out[r]
            for c in range(K):
                s = 0.0
                for k in range(c, K):
                    s += er[k] * L[k][c]
                orow[c] = s
        return out

    def frob(A):
        return math.sqrt(sum(v * v for row in A for v in row))

    return chol_lower, upper_from_H, mm_row_lower, frob


def test_8_ddfse_taps0_bit_identical() -> None:
    print("[Test 8] DDFSE ddfse_taps=0 bit-identical gate vs baseline golden (C99 CPU)")
    fixture_path = QUANTIZER_DIR / "ddfse_golden_baseline.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    mat = fixture["matrix"]
    N, K = int(mat["N"]), int(mat["K"])
    rng = random.Random(int(mat["seed"]))
    w = [[rng.gauss(0.0, 1.0) for _ in range(K)] for _ in range(N)]
    # A dummy valid upper-triangular feedback matrix: taps=0 must ignore it completely.
    dummy_fb = [[2.0 if i == j else (0.01 if i < j else 0.0) for j in range(K)] for i in range(K)]
    checked = 0
    for pname in ("rpq_2p5", "rpq_3p0", "rpq_3p5", "rpq_4p0"):
        for ns in (1, 2):
            key = f"{pname}:ns{ns}"
            res = quantize_linear_weight(
                w, profile=pname, n_starts=ns, apply_rht=False, calibrate=False,
                ddfse_taps=0, hinv_u=dummy_fb,
            )
            q_data = res["q_data"]
            q_bytes = bytes(q_data) if isinstance(q_data, (bytes, bytearray)) else bytes(q_data)
            qs_bytes = bytes((int(v) & 0xFF) for row in res["q_s8"] for v in row)
            qr_bytes = b"".join(struct.pack("<f", float(v)) for row in res["q_rot"] for v in row)
            exp = fixture["cases"][key]
            got = (
                hashlib.sha256(q_bytes).hexdigest(),
                hashlib.sha256(qs_bytes).hexdigest(),
                hashlib.sha256(qr_bytes).hexdigest(),
            )
            want = (exp["q_data_sha256"], exp["q_s8_sha256"], exp["q_rot_sha256"])
            assert got == want, f"{key}: ddfse_taps=0 is not bit-identical: {got} vs {want}"
            checked += 1
    print(f"  PASS {checked}/8 profile x n_starts cases bit-identical q_data/q_s8/q_rot (dummy feedback ignored)")


def test_9_ddfse_synthetic_hessian_monotonic() -> None:
    print("[Test 9] DDFSE synthetic correlated Hessian: rel_H_err monotonic taps 0->16->32->60")
    chol_lower, upper_from_H, mm_row_lower, frob = _ddfse_helpers()
    N, K, rank = 16, 64, 8
    rng_h = random.Random(99 + rank)
    R = [[0.5 * rng_h.gauss(0.0, 1.0) for _ in range(K)] for _ in range(rank)]
    H = [
        [
            sum(R[r][i] * R[r][j] for r in range(rank)) + (0.2 if i == j else 0.0)
            for j in range(K)
        ]
        for i in range(K)
    ]
    L = chol_lower(H)          # H = L L^T, rel_H_err = || E L ||_F / || W L ||_F
    U = upper_from_H(H)        # H^{-1} = U^T U, upper-triangular LDLQ factor
    rng = random.Random(77)
    W = [[rng.gauss(0.0, 1.0) for _ in range(K)] for _ in range(N)]
    w_norm = frob(mm_row_lower(W, L))
    all_rels = {}
    for pname in ("rpq_2p5", "rpq_3p0", "rpq_3p5", "rpq_4p0"):
        rels = []
        for taps in (0, 16, 32, 60):
            res = quantize_linear_weight(
                W, profile=pname, n_starts=1, apply_rht=False, calibrate=False,
                hinv_u=U, ddfse_taps=taps,
            )
            E = [[W[r][c] - float(res["q_rot"][r][c]) for c in range(K)] for r in range(N)]
            rel = frob(mm_row_lower(E, L)) / w_norm
            assert math.isfinite(rel) and rel > 0.0, f"{pname} taps={taps}: bad rel_H_err {rel}"
            # Wire format unchanged: q_data decodes to q_s8 with 0-bit mismatch.
            ref_prof = ref_dec.PROFILES_V1P1[pname]
            ref_tbl = ref_dec.build_s8_table(ref_prof.n_bins)
            q_bytes = bytes(res["q_data"])
            sb = ref_prof.strip_bytes
            assert len(q_bytes) == (N // STRIP_ROWS) * (K // STRIP_COLS) * sb
            decoded = []
            for off in range(0, len(q_bytes), sb):
                decoded.extend(ref_dec.decode_strip_v1p1_s8(q_bytes[off : off + sb], ref_prof, ref_tbl))
            flat_qs8 = [int(v) for row in res["q_s8"] for v in row]
            assert len(decoded) == len(flat_qs8)
            mismatch = sum(1 for a, b in zip(decoded, flat_qs8) if int(a) != int(b))
            assert mismatch == 0, f"{pname} taps={taps}: decoder mismatch {mismatch}"
            rels.append(rel)
        assert rels[1] < rels[0] and rels[2] < rels[1] and rels[3] < rels[2], (
            f"{pname}: rel_H_err not strictly monotonic across taps 0->16->32->60: "
            f"{[round(v, 6) for v in rels]}"
        )
        all_rels[pname] = rels
    for pname, rels in all_rels.items():
        print(
            f"  PASS {pname} rel_H_err taps 0/16/32/60 = "
            + " / ".join(f"{v:.6f}" for v in rels)
            + f" (strict monotonic, ratio {rels[-1]/rels[0]:.3f}, 0-bit decode mismatch all taps)"
        )


def test_10_preinvert_block64_and_cuda_bit_exact() -> None:
    print("[Test 10] preinvert_block64_diag & bit-exact fast CUDA vs C99 CPU parity")
    try:
        import torch
    except ImportError:
        print("  SKIP (torch not installed)")
        return

    torch.manual_seed(20261229)
    # 1. Verify 2D & 3D batched preinvert_block64_diag against per-block solve_triangular
    K = 256
    A2 = torch.randn(K, K, dtype=torch.float32)
    U2 = torch.linalg.cholesky(A2.t() @ A2 / K + 0.5 * torch.eye(K), upper=True)
    inv2 = preinvert_block64_diag(U2)
    assert inv2.shape == (K // 64, 64, 64)
    W_blk = torch.randn(32, 64, dtype=torch.float32)
    for j in range(K // 64):
        blk = U2[j * 64 : (j + 1) * 64, j * 64 : (j + 1) * 64]
        ref = torch.linalg.solve_triangular(blk.t(), W_blk.t(), upper=False).t()
        got = W_blk @ inv2[j]
        err = (ref - got).abs().max().item()
        assert err < 1e-4, f"2D preinvert_block64_diag block {j} max_err={err}"

    U3 = torch.stack([U2, U2 * 1.15, U2 * 0.85], dim=0)
    inv3 = preinvert_block64_diag(U3)
    assert inv3.shape == (3, K // 64, 64, 64)
    assert (inv3[0] - inv2).abs().max().item() < 1e-6
    print(f"  PASS preinvert_block64_diag 2D & 3D batched exactness (K={K})")

    # 2. If CUDA is available, verify bit-exact 0-byte diff vs C99 CPU across all 4 profiles
    if not torch.cuda.is_available():
        print("  SKIP CUDA parity (no CUDA device)")
        return

    strips_cpu = torch.randn(16, 1024, dtype=torch.float32)
    imp_cpu = torch.rand(16, 1024, dtype=torch.float32) * 3.0 + 0.5
    strips_gpu = strips_cpu.cuda()
    imp_gpu = imp_cpu.cuda()
    for pname in ("rpq_2p5", "rpq_3p0", "rpq_3p5", "rpq_4p0"):
        for use_imp in (False, True):
            imp_c = imp_cpu if use_imp else None
            imp_g = imp_gpu if use_imp else None
            qf_c, qs_c, p_c = encode_strips(strips_cpu, pname, importance=imp_c, n_starts=2, return_packed=True)
            qf_g, qs_g, p_g = encode_strips(strips_gpu, pname, importance=imp_g, n_starts=2, return_packed=True)
            byte_diff = int((p_c != p_g.cpu()).sum().item())
            s8_diff = int((qs_c != qs_g.cpu()).sum().item())
            f32_diff = float((qf_c - qf_g.cpu()).abs().max().item())
            assert byte_diff == 0 and s8_diff == 0 and f32_diff <= 1e-6, (
                f"CUDA vs CPU mismatch on {pname} imp={use_imp}: "
                f"byte_diff={byte_diff} s8_diff={s8_diff} f32_diff={f32_diff}"
            )
    # 3. End-to-end LDLQ quantize_linear_weight on CUDA with 0-bit reference decode gate
    W_gpu = torch.randn(128, 256, device="cuda", dtype=torch.float32)
    res_gpu = quantize_linear_weight(W_gpu, profile="rpq_4p0", hinv_u=U2.cuda(), n_starts=2)
    ref_prof = ref_dec.PROFILES_V1P1["rpq_4p0"]
    ref_tbl = ref_dec.build_s8_table(ref_prof.n_bins)
    qd = res_gpu["q_data"].numpy()
    qs = res_gpu["q_s8"].numpy()
    for ni in range(128 // 16):
        for kj in range(256 // 64):
            dec = ref_dec.decode_strip_v1p1_s8(qd[ni, kj].tobytes(), ref_prof, ref_tbl)
            exp = qs[ni * 16 : (ni + 1) * 16, kj * 64 : (kj + 1) * 64].reshape(-1).tolist()
            assert dec == exp, f"CUDA LDLQ decode mismatch at strip ({ni},{kj})"
    print("  PASS CUDA fast kernel bit-exact vs C99 CPU (8/8 profile x imp, 0 byte diff) + CUDA LDLQ 0-bit decode")


def test_11_aplus_allocator_and_routed_h_ldlq() -> None:
    print("[Test 11] S4X Standard (A+) adjacent-tier allocator & Routed-H LDLQ (3D MoE)")
    # 1. Verify adjacent-tier monotonicity invariant across budgets
    items = []
    for li in range(4):
        items.append(TensorAllocationItem(f"model.layers.{li}.self_attn.q_proj", (128, 128), role="dense_trunk"))
        items.append(
            TensorAllocationItem(
                f"model.layers.{li}.mlp.experts.gate_up_proj",
                (4, 256, 128),
                role="routed_expert",
                loss_by_rate={"rpq_2p5": 0.8 + 0.1 * li, "rpq_3p0": 0.4 + 0.05 * li, "rpq_3p5": 0.2, "rpq_4p0": 0.1},
            )
        )
        items.append(
            TensorAllocationItem(
                f"model.layers.{li}.mlp.experts.down_proj",
                (4, 128, 128),
                role="routed_expert",
                loss_by_rate={"rpq_2p5": 1.2 + 0.2 * li, "rpq_3p0": 0.6 + 0.1 * li, "rpq_3p5": 0.25, "rpq_4p0": 0.12},
            )
        )

    dense_i8 = sum(it.bytes_by_rate[INT8_PER_ROW_RATE] for it in items if it.role == "dense_trunk")
    dense_4p0 = sum(it.bytes_by_rate["rpq_4p0"] for it in items if it.role == "dense_trunk")
    exp_3p0 = sum(it.bytes_by_rate["rpq_3p0"] for it in items if it.role == "routed_expert")
    exp_3p5 = sum(it.bytes_by_rate["rpq_3p5"] for it in items if it.role == "routed_expert")

    # 1a. Updated S4X Standard (A+) default: dense_trunk locked at int8_per_row + adjacent-tier experts
    mid_budget_i8 = dense_i8 + (exp_3p0 + exp_3p5) // 2
    alloc_i8, meta_i8 = build_aplus_allocation(items, mid_budget_i8)
    assert meta_i8["allocated_quant_bytes"] <= mid_budget_i8
    assert meta_i8["dense_profile"] == INT8_PER_ROW_RATE
    for it in items:
        if it.role == "dense_trunk":
            assert alloc_i8[it.name] == INT8_PER_ROW_RATE, (
                f"Updated A+ must preserve dense_trunk at int8_per_row, got {alloc_i8[it.name]}"
            )
    exp_rates_i8 = {alloc_i8[it.name] for it in items if it.role == "routed_expert"}
    assert exp_rates_i8 <= {"rpq_3p0", "rpq_3p5"} and "rpq_3p5" in exp_rates_i8
    down_upgraded_i8 = sum(1 for it in items if it.name.endswith("down_proj") and alloc_i8[it.name] == "rpq_3p5")
    assert down_upgraded_i8 == 4, f"Expected all 4 down_proj upgraded first, got {down_upgraded_i8}"

    # 1b. Pure-trellis A+ mode (dense_profile='rpq_4p0') still supported identically
    mid_budget = dense_4p0 + (exp_3p0 + exp_3p5) // 2
    alloc, meta = build_aplus_allocation(items, mid_budget, dense_profile="rpq_4p0")
    assert meta["allocated_quant_bytes"] <= mid_budget
    for it in items:
        if it.role == "dense_trunk":
            assert alloc[it.name] == "rpq_4p0", f"Explicit rpq_4p0 A+ must lock dense at rpq_4p0, got {alloc[it.name]}"
    exp_rates_used = {alloc[it.name] for it in items if it.role == "routed_expert"}
    assert exp_rates_used <= {"rpq_3p0", "rpq_3p5"}, f"A+ violated adjacent-tier rule: {exp_rates_used}"
    assert "rpq_3p5" in exp_rates_used
    down_upgraded = sum(1 for it in items if it.name.endswith("down_proj") and alloc[it.name] == "rpq_3p5")
    assert down_upgraded == 4, f"Expected all 4 down_proj upgraded first, got {down_upgraded}"

    # 1c. Dense-only boundary-layer int8_per_row preservation
    dense_only = [TensorAllocationItem(f"model.layers.{li}.self_attn.q_proj", (128, 128), role="dense_trunk") for li in range(4)]
    bnd_budget = (
        dense_only[0].bytes_by_rate[INT8_PER_ROW_RATE] * 2
        + dense_only[1].bytes_by_rate["rpq_3p0"] * 2
    )
    alloc_bnd, _ = build_aplus_allocation(dense_only, bnd_budget, protect_boundary_layers=True)
    assert alloc_bnd["model.layers.0.self_attn.q_proj"] == INT8_PER_ROW_RATE
    assert alloc_bnd["model.layers.3.self_attn.q_proj"] == INT8_PER_ROW_RATE
    assert alloc_bnd["model.layers.1.self_attn.q_proj"] == "rpq_3p0"
    print(f"  PASS build_aplus_allocation | i8_default={meta_i8['rate_counts']} | rpq4_opt={meta['rate_counts']} | boundary_i8 OK")

    # 2. Verify Routed-H LDLQ end-to-end on synthetic 3D MoE experts [E=4, N=128, K=128]
    try:
        import torch
    except ImportError:
        print("  SKIP routed_hessian (torch not installed)")
        return

    from routed_hessian import blend_routed_expert_hessian, quantize_routed_experts_ldlq

    torch.manual_seed(20261229)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    E, N, K = 4, 128, 128
    W = torch.randn(E, N, K, device=dev, dtype=torch.float32) * 0.05
    A_sh = torch.randn(256, K, device=dev, dtype=torch.float64)
    H_sh = (A_sh.t() @ A_sh) / 256.0
    H_list = []
    for e in range(E):
        A_e = torch.randn(128, K, device=dev, dtype=torch.float64)
        H_e = (A_e.t() @ A_e) / 128.0
        H_blended, lam = blend_routed_expert_hessian(H_e, H_sh, routed_tokens=e * 200, min_tokens=4 * K)
        if e == 0:
            assert abs(lam - 1.0) < 1e-9
        H_list.append(H_blended)

    res = quantize_routed_experts_ldlq(
        W, H_list, profile="rpq_3p0", damp=0.3, fallback_damp=1.0, n_starts=2, chunk_experts=2
    )
    assert res["q_data"].shape == (E, N // 16, K // 64, 384)
    assert res["s_row_eff"].shape == (E, N)
    assert res["sqnr_db"] > 15.0, f"Low Routed-H SQNR: {res['sqnr_db']}"
    ref_prof = ref_dec.PROFILES_V1P1["rpq_3p0"]
    ref_tbl = ref_dec.build_s8_table(ref_prof.n_bins)
    qd = res["q_data"].numpy()
    qs = res["q_s8"].numpy()
    for e in range(E):
        for ni in range(N // 16):
            for kj in range(K // 64):
                dec = ref_dec.decode_strip_v1p1_s8(qd[e, ni, kj].tobytes(), ref_prof, ref_tbl)
                exp = qs[e, ni * 16 : (ni + 1) * 16, kj * 64 : (kj + 1) * 64].reshape(-1).tolist()
                assert dec == exp, f"Routed-H decode mismatch at e={e}, ({ni},{kj})"

    # Verify SQNR guardrail triggers fallback_damp=1.0 when baseline is artificially high
    res_fb = quantize_routed_experts_ldlq(
        W, H_list, profile="rpq_3p0", damp=0.3, fallback_damp=1.0, n_starts=1,
        baseline_sqnr_db=res["sqnr_db"] + 5.0, sqnr_drop_limit_db=-1.0,
    )
    assert res_fb["guardrail_triggered"] is True and abs(res_fb["damp"] - 1.0) < 1e-9
    print(f"  PASS routed_hessian LDLQ | E={E} SQNR={res['sqnr_db']:.2f} dB | 0-bit decode | guardrail OK")


def test_12_sequential_xq_ptq_and_recipes() -> None:
    print("[Test 12] Sequential X_q PTQ (Dense ASR Standard) & recipe JSON validation")
    # 1. Validate recipe JSON files
    for fname in ("qwen4_35b_a3b.json", "paxa_poopeyasr_50m.json"):
        p = QUANTIZER_DIR / "recipes" / fname
        assert p.is_file(), f"Missing recipe {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data.get("format") == "s4x-rpq-v1.1", f"Unexpected format in {fname}"
    bench_p = REPO_ROOT / "benchmarks" / "data" / "poopeyasr_50m_seq_xq_ood_fleurs.json"
    assert bench_p.is_file(), f"Missing benchmark data {bench_p}"
    bdata = json.loads(bench_p.read_text(encoding="utf-8"))
    assert "ood_ablation" in bdata and "heldout_fleurs_test" in bdata

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("  PASS recipes JSON OK (SKIP sequential_ptq: torch not installed)")
        return

    from sequential_ptq import quantize_linear_sequential_xq

    torch.manual_seed(20261229)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    l1 = nn.Linear(128, 128, bias=False).to(dev)
    l2 = nn.Linear(128, 128, bias=False).to(dev)
    xs_in = [torch.randn(1, 32, 128, device=dev) for _ in range(4)]

    # Capture FP32 layer-2 inputs before quantizing layer-1
    with torch.no_grad():
        xs_l2_fp = [torch.nn.functional.gelu(l1(x)) for x in xs_in]

    rht = TwoSidedRHT(device=dev)
    res1 = quantize_linear_sequential_xq(
        l1, xs_in, rht=rht, profile="rpq_4p0", damp_pct=0.05, n_starts=2, calibrate=True, qep_alpha=0.0
    )
    assert res1["sqnr_db"] > 20.0 and 0.0 < res1["rel_h_err"] < 0.05

    # Propagate real quantized activations X_q from layer 1 into layer 2
    with torch.no_grad():
        xs_l2_q = [torch.nn.functional.gelu(l1(x)) for x in xs_in]

    res2 = quantize_linear_sequential_xq(
        l2, xs_l2_q, rht=rht, profile="rpq_4p0", damp_pct=0.05, n_starts=2,
        calibrate=True, xs_fp=xs_l2_fp, qep_alpha=0.25,
    )
    assert res2["sqnr_db"] > 20.0 and res2["qep_rel_delta"] > 0.0

    # Verify 0-bit reference decoder parity on both layers
    ref_prof = ref_dec.PROFILES_V1P1["rpq_4p0"]
    ref_tbl = ref_dec.build_s8_table(ref_prof.n_bins)
    for idx, res in enumerate((res1, res2), 1):
        qd = res["q_data"].numpy()
        qs = res["q_s8"].numpy()
        for ni in range(128 // 16):
            for kj in range(128 // 64):
                dec = ref_dec.decode_strip_v1p1_s8(qd[ni, kj].tobytes(), ref_prof, ref_tbl)
                exp = qs[ni * 16 : (ni + 1) * 16, kj * 64 : (kj + 1) * 64].reshape(-1).tolist()
                assert dec == exp, f"Sequential X_q layer {idx} decode mismatch at ({ni},{kj})"
    print(
        f"  PASS sequential_ptq | L1 SQNR={res1['sqnr_db']:.2f} dB rel_H={res1['rel_h_err']:.5f} | "
        f"L2(QEP) SQNR={res2['sqnr_db']:.2f} dB | 0-bit decode | recipes OK"
    )


def test_13_cli_subcommands_int8_and_resumable_sequential_xq() -> None:
    print("[Test 13] Unified s4x-quant CLI (plan/verify/status), int8_per_row & Rolling X_q Resume (Dense + MoE)")
    # 1. Pure-CPU CLI subcommands: plan + weight-only int8_modules + verify (zero PyTorch required)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src_model"
        out = Path(tmp) / "out_model"
        plan_p = Path(tmp) / "plan.json"
        src.mkdir()

        def _f32_rt(rows: int, cols: int, seed: int) -> RawTensor:
            m = _gaussian_matrix(rows, cols, seed=seed)
            flat = [v for row in m for v in row]
            return RawTensor.from_f32_list(flat, (rows, cols))

        tensors = {
            "model.embed_tokens.weight": _f32_rt(64, 128, 10),
            "model.layers.0.self_attn.q_proj.weight": _f32_rt(128, 128, 11),
            "model.layers.0.mlp.experts.0.down_proj.weight": _f32_rt(128, 128, 12),
            "model.layers.1.self_attn.q_proj.weight": _f32_rt(128, 128, 13),
            "model.layers.1.mlp.experts.0.down_proj.weight": _f32_rt(128, 128, 14),
            "model.norm.weight": RawTensor.from_f32_list([1.0] * 128, (128,)),
        }
        write_aligned_safetensors(tensors, src / "model.safetensors")
        (src / "config.json").write_text(json.dumps({"model_type": "dummy_moe", "hidden_size": 128}) + "\n")

        # s4x-quant plan (A+ default preserves dense_trunk at int8_per_row!)
        rc = cli_main(["plan", "--model", str(src), "--target-size", "256KiB", "--strategy", "aplus", "--output", str(plan_p)])
        assert rc == 0 and plan_p.is_file()
        pdata = json.loads(plan_p.read_text(encoding="utf-8"))
        assert pdata["allocation"]["model.layers.0.self_attn.q_proj"] == INT8_PER_ROW_RATE
        assert pdata["allocation"]["model.layers.0.mlp.experts.0.down_proj"] in NORMATIVE_RATES

        # s4x-quant quantize --mode weight-only --allocation-plan plan.json
        rc = cli_main([
            "quantize", "--mode", "weight-only",
            "--model", str(src), "--output", str(out),
            "--allocation-plan", str(plan_p),
        ])
        assert rc == 0
        # s4x-quant verify
        assert cli_main(["verify", str(out)]) == 0
        man = json.loads((out / "s4x_manifest.json").read_text(encoding="utf-8"))
        assert man["layers"]["model.layers.0.self_attn.q_proj"]["dtype"] == INT8_PER_ROW_RATE
        assert man["layers"]["model.layers.0.mlp.experts.0.down_proj"]["profile"] in NORMATIVE_RATES
        print("  PASS CPU CLI plan (A+ int8_per_row) -> quantize -> verify OK")

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("  SKIP Sequential X_q rolling resume test (torch not installed)")
        return

    from hf_sequential import quantize_hf_sequential_xq
    from xq_checkpoint import DEFAULT_CKPT_SUBDIR, XQCheckpointManager

    # 2. Synthetic Dense + MoE HuggingFace-style models: verify exact bit-identical resume & rolling X_q
    class _DummyDenseBlock(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.up_proj = nn.Linear(d, d, bias=False)
            self.mlp.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
            h = self.input_layernorm(hidden_states)
            h = hidden_states + self.self_attn.o_proj(torch.relu(self.self_attn.q_proj(h)))
            h = h + self.mlp.down_proj(torch.nn.functional.silu(self.mlp.up_proj(h)))
            return h

    class _DummyDenseCausalLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 128, n_layers: int = 3) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_DummyDenseBlock(d) for _ in range(n_layers)])
            self.model.norm = nn.LayerNorm(d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(self.model.norm(h))

    class _DummyMoEBlock(nn.Module):
        def __init__(self, d: int = 128, n_experts: int = 2) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.top_k = 1
            self.mlp.gate = nn.Linear(d, n_experts, bias=False)
            self.mlp.experts = nn.ModuleList([
                nn.ModuleDict({
                    "up_proj": nn.Linear(d, d, bias=False),
                    "down_proj": nn.Linear(d, d, bias=False),
                })
                for _ in range(n_experts)
            ])

        def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
            h = hidden_states + self.self_attn.o_proj(torch.relu(self.self_attn.q_proj(hidden_states)))
            logits = self.mlp.gate(h)
            top = logits.argmax(dim=-1)
            out = torch.zeros_like(h)
            for ei, exp in enumerate(self.mlp.experts):
                mask = (top == ei)
                if mask.any():
                    xe = h[mask]
                    out[mask] = exp["down_proj"](torch.nn.functional.silu(exp["up_proj"](xe)))
            return h + out

    class _DummyMoECausalLM(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 128, n_layers: int = 2) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([_DummyMoEBlock(d) for _ in range(n_layers)])
            self.model.norm = nn.LayerNorm(d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(self.model.norm(h))

    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(20261230)
        calib_ids = torch.randint(0, 64, (4, 32), dtype=torch.long)

        # Build two identical Dense models: A runs uninterrupted, B pauses after L0 then resumes!
        torch.manual_seed(999)
        m_full = _DummyDenseCausalLM(vocab=64, d=128, n_layers=3)
        torch.manual_seed(999)
        m_pause = _DummyDenseCausalLM(vocab=64, d=128, n_layers=3)
        torch.manual_seed(999)
        m_resume = _DummyDenseCausalLM(vocab=64, d=128, n_layers=3)

        out_full = Path(tmp) / "dense_full"
        out_res = Path(tmp) / "dense_resumed"

        res_full = quantize_hf_sequential_xq(
            "dummy-dense", str(out_full),
            model_obj=m_full, calib_ids=calib_ids,
            profile="rpq_3p0", device="cpu", n_starts=1,
            xq_dtype="fp32", keep_xq=False, quiet=True,
        )
        assert res_full["status"] == "completed"
        assert not (out_full / DEFAULT_CKPT_SUBDIR).exists(), "Rolling X_q should be cleaned up on finish by default"

        # Part 1: pause after layer 0
        res_p = quantize_hf_sequential_xq(
            "dummy-dense", str(out_res),
            model_obj=m_pause, calib_ids=calib_ids,
            profile="rpq_3p0", device="cpu", n_starts=1,
            xq_dtype="fp32", stop_after_layer=0, quiet=True,
        )
        assert res_p["status"] == "paused" and res_p["next_layer_idx"] == 1
        ckpt_files = list((out_res / DEFAULT_CKPT_SUBDIR).glob("xq_L*.pt"))
        assert len(ckpt_files) == 1 and ckpt_files[0].name == "xq_L0001.pt", (
            f"Rolling X_q must keep strictly 1 latest file, found {[p.name for p in ckpt_files]}"
        )
        assert cli_main(["status", str(out_res)]) == 0

        # Part 2: resume from rolling X_q checkpoint with --keep-xq
        res_r = quantize_hf_sequential_xq(
            "dummy-dense", str(out_res),
            model_obj=m_resume, calib_ids=calib_ids,
            profile="rpq_3p0", device="cpu", n_starts=1,
            xq_dtype="fp32", resume=True, keep_xq=True, quiet=True,
        )
        assert res_r["status"] == "completed"
        assert (out_res / DEFAULT_CKPT_SUBDIR / "xq_L0003.pt").is_file(), "--keep-xq must retain final rolling X_q"

        # Verify 0-bit identical final weights between uninterrupted and paused+resumed runs!
        t_full, _ = read_safetensors_file(out_full / "model.safetensors")
        t_res, _ = read_safetensors_file(out_res / "model.safetensors")
        assert set(t_full.keys()) == set(t_res.keys())
        for k in sorted(t_full.keys()):
            assert t_full[k].data == t_res[k].data, f"Resumed tensor {k} differed from uninterrupted run!"
        assert cli_main(["verify", str(out_res)]) == 0

        # MoE test: verify updated S4X Standard (A+) preserves dense attention at int8_per_row & trellis on routed experts
        torch.manual_seed(1234)
        m_moe = _DummyMoECausalLM(vocab=64, d=128, n_layers=2)
        out_moe = Path(tmp) / "moe_aplus"
        res_moe = quantize_hf_sequential_xq(
            "dummy-moe", str(out_moe),
            model_obj=m_moe, calib_ids=calib_ids,
            profile="rpq_3p0", dense_dtype="auto", device="cpu", n_starts=1,
            xq_dtype="fp32", quiet=True,
        )
        assert res_moe["status"] == "completed"
        assert res_moe["dense_dtype"] == INT8_PER_ROW_RATE
        man_moe = json.loads((out_moe / "s4x_manifest.json").read_text(encoding="utf-8"))
        assert man_moe["layers"]["model.layers.0.self_attn.q_proj"]["dtype"] == INT8_PER_ROW_RATE
        assert man_moe["layers"]["model.layers.0.mlp.experts.0.down_proj"]["profile"] == "rpq_3p0"
        t_moe, _ = read_safetensors_file(out_moe / "model.safetensors")
        assert "model.layers.0.self_attn.q_proj.weight_i8" in t_moe
        assert "model.layers.0.self_attn.q_proj.scale_f32" in t_moe
        assert "model.layers.0.mlp.gate.weight" in t_moe  # Router kept verbatim
        assert "model.layers.0.mlp.experts.0.down_proj.q_data" in t_moe
        assert cli_main(["verify", str(out_moe)]) == 0

        print("  PASS Dense Sequential X_q pause+resume (0-bit identical, rolling=1 file, --keep-xq OK) + MoE A+ int8_per_row OK")


def test_14_low_memory_streaming_and_nvme_xq_0bit_parity() -> None:
    print("[Test 14] Phase 1+2 --low-memory (CPU FP64 Cholesky, Row/Col LDLQ, NVMe X_q) 0-bit parity")
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("  SKIP (PyTorch not installed in this environment)")
        return

    from hf_sequential import quantize_hf_sequential_xq
    from sequential_ptq import compute_damped_hinv_upper_f64, compute_damped_hinv_upper_f64_cpu_lowmem
    from xq_checkpoint import DEFAULT_CKPT_SUBDIR

    # 1. Exact parity of CPU low-mem FP64 Cholesky & Row-Chunked/Col-Streaming LDLQ
    torch.manual_seed(20261231)
    N, K = 256, 192
    w = torch.randn(N, K, dtype=torch.float32) * 0.05
    x = torch.randn(64, K, dtype=torch.float32)
    h_raw = (x.t() @ x).to(torch.float64) / 64.0
    hinv_std, dead_std = compute_damped_hinv_upper_f64(h_raw, damp_pct=0.05)
    hinv_lm, dead_lm = compute_damped_hinv_upper_f64_cpu_lowmem(h_raw.clone(), damp_pct=0.05, consume_input=True)
    assert torch.equal(dead_std, dead_lm)
    assert torch.allclose(hinv_std, hinv_lm, rtol=1e-6, atol=1e-7), (
        f"CPU low-mem FP64 Cholesky diff: max={(hinv_std - hinv_lm).abs().max().item()}"
    )

    rht = TwoSidedRHT(device="cpu")
    res_std = quantize_linear_weight(w, profile="rpq_2p5", rht=rht, n_starts=1, apply_rht=True, hinv_u=hinv_std, dead_cols=dead_std)
    res_lm = quantize_linear_weight(
        w, profile="rpq_2p5", rht=rht, n_starts=1, apply_rht=True,
        hinv_u=hinv_lm, dead_cols=dead_lm, low_vram=True, row_chunk=128, compute_device="cpu", return_w_rot=False,
    )
    assert torch.equal(res_std["q_data"], res_lm["q_data"]), "Low-VRAM row/col streaming q_data mismatch vs standard!"
    assert torch.equal(res_std["q_s8"], res_lm["q_s8"]), "Low-VRAM row/col streaming q_s8 mismatch vs standard!"
    assert torch.allclose(res_std["s_row_eff"], res_lm["s_row_eff"], rtol=0.0, atol=1e-7)

    # 2. End-to-end Sequential X_q Dense model: standard vs --low-memory (NVMe X_q + shared CPU H + pause/resume)
    class _DummySharedBlock(nn.Module):
        def __init__(self, d: int = 128, inter: int = 256) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.ln2 = nn.LayerNorm(d)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, inter, bias=False)
            self.mlp.up_proj = nn.Linear(d, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, d, bias=False)

        def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
            h = self.ln1(x)
            # q/k/v share the EXACT same input tensor h
            q = self.self_attn.q_proj(h)
            k = self.self_attn.k_proj(h)
            v = self.self_attn.v_proj(h)
            x = x + self.self_attn.o_proj((q + k + v) * 0.33)
            h2 = self.ln2(x)
            # gate/up share the EXACT same input tensor h2
            g = torch.nn.functional.silu(self.mlp.gate_proj(h2)) * self.mlp.up_proj(h2)
            return x + self.mlp.down_proj(g)

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(64, 128)
            self.model.layers = nn.ModuleList([_DummySharedBlock(128, 256) for _ in range(3)])
            self.model.norm = nn.LayerNorm(128)
            self.lm_head = nn.Linear(128, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(self.model.norm(h))

    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(4242)
        calib_ids = torch.randint(0, 64, (4, 16), dtype=torch.long)

        torch.manual_seed(777)
        m_std = _DummyModel()
        torch.manual_seed(777)
        m_lm1 = _DummyModel()
        torch.manual_seed(777)
        m_lm2 = _DummyModel()

        out_std = Path(tmp) / "std"
        out_lm = Path(tmp) / "lowmem"

        quantize_hf_sequential_xq(
            "dummy-lm", str(out_std), model_obj=m_std, calib_ids=calib_ids,
            profile="rpq_2p5", device="cpu", n_starts=1, xq_dtype="fp32",
            int8_modules=["k_proj", "v_proj"], low_memory=False, quiet=True,
        )
        # Pause after L0 in low_memory mode (NVMe binary X_q), then resume to completion!
        p_res = quantize_hf_sequential_xq(
            "dummy-lm", str(out_lm), model_obj=m_lm1, calib_ids=calib_ids,
            profile="rpq_2p5", device="cpu", n_starts=1, xq_dtype="fp32",
            int8_modules=["k_proj", "v_proj"], low_memory=True, row_chunk=128,
            stop_after_layer=0, quiet=True,
        )
        assert p_res["status"] == "paused" and p_res["next_layer_idx"] == 1
        bins = list((out_lm / DEFAULT_CKPT_SUBDIR).glob("xq_L*.bin"))
        assert len(bins) == 1 and bins[0].name == "xq_L0001.bin", f"Expected rolling xq_L0001.bin, got {bins}"
        assert cli_main(["status", str(out_lm)]) == 0

        r_res = quantize_hf_sequential_xq(
            "dummy-lm", str(out_lm), model_obj=m_lm2, calib_ids=calib_ids,
            profile="rpq_2p5", device="cpu", n_starts=1, xq_dtype="fp32",
            int8_modules=["k_proj", "v_proj"], low_memory=True, row_chunk=128,
            resume=True, quiet=True,
        )
        assert r_res["status"] == "completed"
        assert not (out_lm / DEFAULT_CKPT_SUBDIR).exists()

        t_std, _ = read_safetensors_file(out_std / "model.safetensors")
        t_lm, _ = read_safetensors_file(out_lm / "model.safetensors")
        assert set(t_std.keys()) == set(t_lm.keys())
        for k in sorted(t_std.keys()):
            if k.endswith(".q_data"):
                assert t_std[k].data == t_lm[k].data, f"Low-memory q_data mismatch on {k}!"
        assert cli_main(["verify", str(out_lm)]) == 0

        # If CUDA is available, also prove GPU standard vs GPU --low-memory 0-bit parity!
        if torch.cuda.is_available():
            torch.manual_seed(777)
            m_g_std = _DummyModel()
            torch.manual_seed(777)
            m_g_lm = _DummyModel()
            out_g_std = Path(tmp) / "g_std"
            out_g_lm = Path(tmp) / "g_lm"
            quantize_hf_sequential_xq(
                "dummy-lm-gpu", str(out_g_std), model_obj=m_g_std, calib_ids=calib_ids,
                profile="rpq_2p5", device="cuda", n_starts=1, xq_dtype="fp32",
                int8_modules=["k_proj", "v_proj"], low_memory=False, quiet=True,
            )
            quantize_hf_sequential_xq(
                "dummy-lm-gpu", str(out_g_lm), model_obj=m_g_lm, calib_ids=calib_ids,
                profile="rpq_2p5", device="cuda", n_starts=1, xq_dtype="fp32",
                int8_modules=["k_proj", "v_proj"], low_memory=True, row_chunk=128, quiet=True,
            )
            tg_std, _ = read_safetensors_file(out_g_std / "model.safetensors")
            tg_lm, _ = read_safetensors_file(out_g_lm / "model.safetensors")
            for k in sorted(tg_std.keys()):
                if k.endswith(".q_data"):
                    assert tg_std[k].data == tg_lm[k].data, f"GPU low-memory q_data mismatch on {k}!"
            n_gpus = torch.cuda.device_count()
            # Verify fixed GPU FP32 Cholesky executes on GPU without falling back to CPU FP64
            from sequential_ptq import compute_damped_hinv_upper_f32_gpu_lowmem
            hu_f32, dd_f32, fb_f32 = compute_damped_hinv_upper_f32_gpu_lowmem(
                h_raw.clone(), damp_pct=0.05, device="cuda:0", consume_input=True
            )
            assert fb_f32 is False, "GPU FP32 Cholesky unexpectedly fell back to CPU FP64!"
            assert torch.equal(dd_f32, dead_std)
            assert torch.allclose(hu_f32, hinv_std, rtol=1e-3, atol=1e-3)

            if n_gpus >= 2:
                # Also verify 1-GPU (cuda:0) vs Multi-GPU (cuda -> all visible GPUs) 0-bit parity!
                torch.manual_seed(777)
                m_g1 = _DummyModel()
                out_g1 = Path(tmp) / "g_lm_1gpu"
                quantize_hf_sequential_xq(
                    "dummy-lm-gpu", str(out_g1), model_obj=m_g1, calib_ids=calib_ids,
                    profile="rpq_2p5", device="cuda:0", n_starts=1, xq_dtype="fp32",
                    int8_modules=["k_proj", "v_proj"], low_memory=True, row_chunk=128, quiet=True,
                )
                tg_1, _ = read_safetensors_file(out_g1 / "model.safetensors")
                for k in sorted(tg_std.keys()):
                    if k.endswith(".q_data"):
                        assert tg_1[k].data == tg_lm[k].data, f"Multi-GPU ({n_gpus} GPUs) q_data mismatch on {k}!"
                # Also exercise Multi-GPU Data-Parallel Pass 1 + Parallel GPU FP32 Cholesky + Parallel Pass 2
                torch.manual_seed(777)
                m_dp = _DummyModel()
                out_dp = Path(tmp) / "g_lm_dp_fp32"
                res_dp = quantize_hf_sequential_xq(
                    "dummy-lm-gpu", str(out_dp), model_obj=m_dp, calib_ids=calib_ids,
                    profile="rpq_2p5", device="cuda", cholesky_precision="fp32", n_starts=1, xq_dtype="fp32",
                    int8_modules=["k_proj", "v_proj"], low_memory=True, row_chunk=128, quiet=True,
                )
                assert res_dp["status"] == "completed" and cli_main(["verify", str(out_dp)]) == 0
                print(f"  PASS Multi-GPU ({n_gpus} GPUs) --low-memory vs 1-GPU vs standard: 0-bit identical q_data + DP FP32 OK!")
            else:
                print("  PASS CUDA GPU standard vs --low-memory: 0-bit identical q_data + GPU FP32 Cholesky OK!")
        print("  PASS --low-memory (CPU FP64 Cholesky + Row/Col LDLQ + Shared H + NVMe X_q pause/resume): 0-bit identical!")


def test_15_rpq_2p5_ultra_compact_default_dense_vlm_and_moe() -> None:
    print("[Test 15] S4X 2.5 bpw Ultra-Compact Default (Dense+VLM, MoE+VLM, and --ultra-compact off override)")
    # 1. Pure-CPU weight-only check (no PyTorch required)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src_vlm"
        out_uc = Path(tmp) / "out_2p5_uc"
        out_3p0 = Path(tmp) / "out_3p0"
        src.mkdir()

        def _f32_rt(rows: int, cols: int, seed: int) -> RawTensor:
            m = _gaussian_matrix(rows, cols, seed=seed)
            return RawTensor.from_f32_list([v for row in m for v in row], (rows, cols))

        tensors = {
            "model.embed_tokens.weight": _f32_rt(64, 128, 1),
            "model.layers.0.self_attn.q_proj.weight": _f32_rt(128, 128, 2),
            "model.layers.0.self_attn.k_proj.weight": _f32_rt(128, 128, 3),
            "model.layers.0.self_attn.v_proj.weight": _f32_rt(128, 128, 4),
            "model.layers.0.mlp.down_proj.weight": _f32_rt(128, 128, 5),
            "model.vision_tower.blocks.0.attn.q_proj.weight": _f32_rt(128, 128, 6),
            "model.vision_tower.blocks.0.mlp.non_div64.weight": _f32_rt(32, 64, 7),
            "lm_head.weight": _f32_rt(64, 128, 8),
            "model.norm.weight": RawTensor.from_f32_list([1.0] * 128, (128,)),
        }
        write_aligned_safetensors(tensors, src / "model.safetensors")
        (src / "config.json").write_text(json.dumps({"model_type": "dummy_vlm", "hidden_size": 128}) + "\n")

        # Default --profile rpq_2p5 enables Ultra-Compact automatically
        quantize_checkpoint(str(src), str(out_uc), profile="rpq_2p5", device="cpu", n_starts=1, quiet=True)
        man_uc = json.loads((out_uc / "s4x_manifest.json").read_text(encoding="utf-8"))
        assert man_uc["layers"]["model.layers.0.self_attn.q_proj"]["profile"] == "rpq_2p5"
        assert man_uc["layers"]["model.layers.0.mlp.down_proj"]["profile"] == "rpq_2p5"
        assert man_uc["layers"]["model.layers.0.self_attn.k_proj"]["dtype"] == INT8_PER_ROW_RATE
        assert man_uc["layers"]["model.layers.0.self_attn.v_proj"]["dtype"] == INT8_PER_ROW_RATE
        assert man_uc["layers"]["lm_head"]["profile"] == "rpq_3p0"
        assert man_uc["layers"]["model.vision_tower.blocks.0.attn.q_proj"]["profile"] == "rpq_2p5"
        assert man_uc["layers"]["model.vision_tower.blocks.0.mlp.non_div64"]["dtype"] == INT8_PER_ROW_RATE
        assert man_uc["embeddings"]["model.embed_tokens"]["dtype"] == INT8_PER_ROW_RATE
        assert cli_main(["verify", str(out_uc)]) == 0

        # Non-2.5 profile (rpq_3p0) keeps standard defaults
        quantize_checkpoint(str(src), str(out_3p0), profile="rpq_3p0", device="cpu", n_starts=1, quiet=True)
        man_3p0 = json.loads((out_3p0 / "s4x_manifest.json").read_text(encoding="utf-8"))
        assert man_3p0["layers"]["model.layers.0.self_attn.k_proj"]["profile"] == "rpq_3p0"
        assert "lm_head" in man_3p0["embeddings"] and man_3p0["embeddings"]["lm_head"]["dtype"] == INT8_PER_ROW_RATE
        assert "model.vision_tower.blocks.0.attn.q_proj" not in man_3p0["layers"]
        assert cli_main(["verify", str(out_3p0)]) == 0

    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("  PASS CPU weight-only 2.5 bpw Ultra-Compact Default OK (SKIP torch sequential check)")
        return

    from hf_sequential import quantize_hf_sequential_xq

    class _DummyVLMBlock(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.up_proj = nn.Linear(d, d, bias=False)
            self.mlp.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
            a = self.self_attn.o_proj((self.self_attn.q_proj(x) + self.self_attn.k_proj(x) + self.self_attn.v_proj(x)) * 0.33)
            return x + a + self.mlp.down_proj(torch.nn.functional.silu(self.mlp.up_proj(x)))

    class _DummyDenseVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(64, 128)
            self.model.layers = nn.ModuleList([_DummyVLMBlock(128) for _ in range(2)])
            self.model.norm = nn.LayerNorm(128)
            self.vision_tower = nn.Module()
            self.vision_tower.proj_ok = nn.Linear(128, 128, bias=False)
            self.vision_tower.proj_odd = nn.Linear(64, 32, bias=False)
            self.lm_head = nn.Linear(128, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(self.model.norm(h))

    class _DummyMoEVLMBlock(nn.Module):
        def __init__(self, d: int = 128, n_experts: int = 2) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(d, n_experts, bias=False)
            self.mlp.shared_expert = nn.ModuleDict({"down_proj": nn.Linear(d, d, bias=False)})
            self.mlp.experts = nn.ModuleList([
                nn.ModuleDict({"up_proj": nn.Linear(d, d, bias=False), "down_proj": nn.Linear(d, d, bias=False)})
                for _ in range(n_experts)
            ])

        def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
            a = self.self_attn.o_proj((self.self_attn.q_proj(x) + self.self_attn.k_proj(x) + self.self_attn.v_proj(x)) * 0.33)
            h = x + a + self.mlp.shared_expert["down_proj"](x) * 0.1
            top = self.mlp.gate(h).argmax(dim=-1)
            out = torch.zeros_like(h)
            for ei, exp in enumerate(self.mlp.experts):
                mask = (top == ei)
                if mask.any():
                    out[mask] = exp["down_proj"](torch.nn.functional.silu(exp["up_proj"](h[mask])))
            return h + out

    class _DummyMoEVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(64, 128)
            self.model.layers = nn.ModuleList([_DummyMoEVLMBlock(128) for _ in range(2)])
            self.model.norm = nn.LayerNorm(128)
            self.vision_tower = nn.Module()
            self.vision_tower.proj_ok = nn.Linear(128, 128, bias=False)
            self.lm_head = nn.Linear(128, 64, bias=False)

        def forward(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(self.model.norm(h))

    with tempfile.TemporaryDirectory() as tmp:
        torch.manual_seed(2026)
        calib_ids = torch.randint(0, 64, (2, 16), dtype=torch.long)

        # Dense+VLM sequential with ONLY profile='rpq_2p5' (zero extra flags)
        out_dv = Path(tmp) / "seq_dense_vlm_2p5"
        res_dv = quantize_hf_sequential_xq(
            "dummy-dense-vlm", str(out_dv), model_obj=_DummyDenseVLM(), calib_ids=calib_ids,
            profile="rpq_2p5", device="cpu", n_starts=1, xq_dtype="fp32", quiet=True,
        )
        assert res_dv["ultra_compact"] is True
        assert res_dv["lm_head_dtype"] == "rpq_3p0"
        assert res_dv["vision_dtype"] == "rpq_2p5"
        man_dv = json.loads((out_dv / "s4x_manifest.json").read_text(encoding="utf-8"))
        assert man_dv["layers"]["model.layers.0.self_attn.q_proj"]["profile"] == "rpq_2p5"
        assert man_dv["layers"]["model.layers.0.self_attn.k_proj"]["dtype"] == INT8_PER_ROW_RATE
        assert man_dv["layers"]["model.layers.0.self_attn.v_proj"]["dtype"] == INT8_PER_ROW_RATE
        assert man_dv["layers"]["model.layers.1.mlp.down_proj"]["profile"] == "rpq_2p5"
        assert man_dv["layers"]["lm_head"]["profile"] == "rpq_3p0"
        assert man_dv["layers"]["vision_tower.proj_ok"]["profile"] == "rpq_2p5"
        assert man_dv["layers"]["vision_tower.proj_odd"]["dtype"] == INT8_PER_ROW_RATE
        assert man_dv["embeddings"]["model.embed_tokens"]["dtype"] == INT8_PER_ROW_RATE
        assert cli_main(["verify", str(out_dv)]) == 0

        # MoE+VLM sequential with ONLY profile='rpq_2p5' (zero extra flags)
        out_mv = Path(tmp) / "seq_moe_vlm_2p5"
        res_mv = quantize_hf_sequential_xq(
            "dummy-moe-vlm", str(out_mv), model_obj=_DummyMoEVLM(), calib_ids=calib_ids,
            profile="rpq_2p5", device="cpu", n_starts=1, xq_dtype="fp32", quiet=True,
        )
        assert res_mv["ultra_compact"] is True
        assert res_mv["dense_dtype"] == INT8_PER_ROW_RATE
        man_mv = json.loads((out_mv / "s4x_manifest.json").read_text(encoding="utf-8"))
        assert man_mv["layers"]["model.layers.0.self_attn.q_proj"]["dtype"] == INT8_PER_ROW_RATE
        assert man_mv["layers"]["model.layers.0.mlp.shared_expert.down_proj"]["dtype"] == INT8_PER_ROW_RATE
        assert man_mv["layers"]["model.layers.0.mlp.experts.0.down_proj"]["profile"] == "rpq_2p5"
        assert man_mv["layers"]["lm_head"]["profile"] == "rpq_3p0"
        assert man_mv["layers"]["vision_tower.proj_ok"]["profile"] == "rpq_2p5"
        assert cli_main(["verify", str(out_mv)]) == 0

        # Explicit --ultra-compact off disables Ultra-Compact on rpq_2p5
        out_off = Path(tmp) / "seq_dense_vlm_2p5_off"
        res_off = quantize_hf_sequential_xq(
            "dummy-dense-vlm", str(out_off), model_obj=_DummyDenseVLM(), calib_ids=calib_ids,
            profile="rpq_2p5", ultra_compact="off", device="cpu", n_starts=1, xq_dtype="fp32", quiet=True,
        )
        assert res_off["ultra_compact"] is False
        man_off = json.loads((out_off / "s4x_manifest.json").read_text(encoding="utf-8"))
        assert man_off["layers"]["model.layers.0.self_attn.k_proj"]["profile"] == "rpq_2p5"
        assert "lm_head" in man_off["embeddings"] and man_off["embeddings"]["lm_head"]["dtype"] == INT8_PER_ROW_RATE
        assert "vision_tower.proj_ok" not in man_off["layers"]
        assert cli_main(["verify", str(out_off)]) == 0
        print("  PASS 2.5 bpw Ultra-Compact Default verified across Dense+VLM, MoE+VLM, weight-only & --ultra-compact off!")


def main() -> int:
    print("=== S4X-RPQ v1.1 Quantizer & Exporter Verification Suite ===")
    test_1_table_parity()
    test_2_two_sided_rht_orthogonality()
    test_3_all_profiles_encode_decode_sqnr()
    test_4_embedding_int8_per_row()
    test_5_aligned_safetensors_writer()
    test_6_cli_end_to_end()
    test_7_auto_alloc_and_target_size()
    test_8_ddfse_taps0_bit_identical()
    test_9_ddfse_synthetic_hessian_monotonic()
    test_10_preinvert_block64_and_cuda_bit_exact()
    test_11_aplus_allocator_and_routed_h_ldlq()
    test_12_sequential_xq_ptq_and_recipes()
    test_13_cli_subcommands_int8_and_resumable_sequential_xq()
    test_14_low_memory_streaming_and_nvme_xq_0bit_parity()
    test_15_rpq_2p5_ultra_compact_default_dense_vlm_and_moe()
    print("=== ALL 15 VERIFICATION SUITES PASSED (0-BIT MISMATCH, 256 B ALIGNED) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
