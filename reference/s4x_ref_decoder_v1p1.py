#!/usr/bin/env python3
"""
S4X-RPQ v1.1 Clean-Room Pure-Python Reference Decoder & Deterministic Test Vector Verifier.
Zero external dependencies. Verifies 0-bit mismatch against C99 reference (`s4x_ref_decoder_v1p1.c`)
across 2.5 / 3.0 / 3.5 / 4.0 bpw (V=4, L=14, H1, n_bins=256 for 2.5/3.0/3.5 and 1024 for 4.0).
"""

import hashlib
import json
import math
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

S4X_V1P1_C0 = 0x6A09E667
S4X_V1P1_C2 = 0x3C6EF373
S4X_V1P1_C3 = 0xA54FF53B
V_DIM = 4
L_BITS = 14
L_MASK = (1 << L_BITS) - 1
N_STEPS = 256


@dataclass(frozen=True)
class ProfileV1p1:
    name: str
    bpw: float
    v_dim: int
    k_c: int
    f_bits: int
    n_bins: int

    @property
    def n_steps(self) -> int:
        return 1024 // self.v_dim

    @property
    def t_bytes(self) -> int:
        return (self.n_steps * self.k_c) // 8

    @property
    def f_bytes(self) -> int:
        return (1024 * self.f_bits) // 8

    @property
    def strip_bytes(self) -> int:
        return self.t_bytes + self.f_bytes


PROFILES_V1P1 = {
    "rpq_2p5": ProfileV1p1("rpq_2p5", 2.5, 4, 2, 2, 256),
    "rpq_3p0": ProfileV1p1("rpq_3p0", 3.0, 4, 4, 2, 256),
    "rpq_3p5": ProfileV1p1("rpq_3p5", 3.5, 4, 2, 3, 256),
    "rpq_4p0": ProfileV1p1("rpq_4p0", 4.0, 4, 4, 3, 1024),
}


def norm_ppf_f64(p: float) -> float:
    """Acklam FP64 rational inverse normal CDF (identical to C99 reference, err < 1.15e-9)."""
    a = (
        -3.969683028665376e01, 2.209460984245205e02,
        -2.759285104469687e02, 1.383577518672690e02,
        -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02,
        -1.556989798598866e02, 6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e00, -2.549732539343734e00,
        4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )


def build_s8_table(n_bins: int) -> list:
    half = n_bins // 2
    tbl = [0] * n_bins
    for j in range(half):
        u = (half + j + 0.5) / float(n_bins)
        z = norm_ppf_f64(u)
        q = max(0, min(127, int(round(z * 28.0))))
        tbl[half + j] = q
        tbl[half - 1 - j] = -q
    return tbl


def s4x_mix32_h1(state: int, step_t: int) -> int:
    salt = (S4X_V1P1_C2 ^ (((step_t & 63) * S4X_V1P1_C3) & 0xFFFFFFFF)) & 0xFFFFFFFF
    x = ((state ^ salt) * S4X_V1P1_C0) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    return x


def decode_strip_v1p1_s8(strip_bytes: bytes, prof: ProfileV1p1, tbl_s8: list) -> list:
    assert len(strip_bytes) == prof.strip_bytes
    assert len(tbl_s8) == prof.n_bins
    n_t_words = prof.t_bytes // 4
    n_f_words = prof.f_bytes // 4
    t_words = struct.unpack(f"<{n_t_words}I", strip_bytes[: prof.t_bytes])
    f_words = struct.unpack(f"<{n_f_words}I", strip_bytes[prof.t_bytes :])
    t_bits = n_t_words * 32
    f_mask = (1 << prof.f_bits) - 1

    def get_fine(i: int) -> int:
        bp = i * prof.f_bits
        wi = bp >> 5
        bo = bp & 31
        w_lo = f_words[wi]
        if bo + prof.f_bits <= 32:
            return (w_lo >> bo) & f_mask
        w_hi = f_words[wi + 1]
        return (((w_hi << 32) | w_lo) >> bo) & f_mask

    out = [0] * 1024
    for t in range(N_STEPS):
        bp = (t + 1) * prof.k_c - L_BITS
        if bp < 0:
            bp += t_bits
        wi = bp >> 5
        bo = bp & 31
        w_lo = t_words[wi]
        w_hi = t_words[0 if wi + 1 == n_t_words else wi + 1]
        st = (((w_hi << 32) | w_lo) >> bo) & L_MASK
        h = s4x_mix32_h1(st, t)
        i0 = 4 * t
        f0 = get_fine(i0 + 0)
        f1 = get_fine(i0 + 1)
        f2 = get_fine(i0 + 2)
        f3 = get_fine(i0 + 3)

        if prof.n_bins == 256 and prof.f_bits == 2:
            shift = 6
            u0, u1 = (h >> 4) & 0x3F, (h >> 10) & 0x3F
            u2, u3 = (h >> 20) & 0x3F, (h >> 26) & 0x3F
        elif prof.n_bins == 256 and prof.f_bits == 3:
            shift = 5
            u0, u1 = (h >> 6) & 0x1F, (h >> 11) & 0x1F
            u2, u3 = (h >> 22) & 0x1F, (h >> 27) & 0x1F
        else:
            shift = 7
            u0, u1 = (h >> 4) & 0x7F, (h >> 11) & 0x7F
            u2, u3 = (h >> 18) & 0x7F, (h >> 25) & 0x7F

        out[i0 + 0] = tbl_s8[(f0 << shift) | u0]
        out[i0 + 1] = tbl_s8[(f1 << shift) | u1]
        out[i0 + 2] = tbl_s8[(f2 << shift) | u2]
        out[i0 + 3] = tbl_s8[(f3 << shift) | u3]
    return out


def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def xorshift32(st: int) -> int:
    x = st & 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def verify_against_c99(ref_dir: Path, verify_only: bool = True):
    import tempfile

    tbl_256 = build_s8_table(256)
    tbl_1024 = build_s8_table(1024)
    b256 = struct.pack("256b", *tbl_256)
    b1024 = struct.pack("1024b", *tbl_1024)

    c_bin = Path(tempfile.gettempdir()) / "s4x_v1p1_ref_test"
    subprocess.check_call(
        ["cc", "-O3", "-std=c99", "-Wall", "-Wextra", "-DS4X_V1P1_REF_MAIN",
         str(ref_dir / "s4x_ref_decoder_v1p1.c"), "-lm", "-o", str(c_bin)]
    )
    c_out = subprocess.check_output([str(c_bin)], text=True).strip().splitlines()
    print("[C99 v1.1 reference output]")
    for line in c_out:
        print(" ", line)

    vectors = {
        "format": "s4x-rpq-v1.1",
        "s8_table_256_sha256": hashlib.sha256(b256).hexdigest(),
        "s8_table_256_fnv1a": f"0x{fnv1a_64(b256):016x}",
        "s8_table_1024_sha256": hashlib.sha256(b1024).hexdigest(),
        "s8_table_1024_fnv1a": f"0x{fnv1a_64(b1024):016x}",
        "profiles": {},
    }
    assert f"tbl_256_fnv1a={vectors['s8_table_256_fnv1a']}" in c_out[0], "tbl_256 mismatch vs C99!"
    assert f"tbl_1024_fnv1a={vectors['s8_table_1024_fnv1a']}" in c_out[1], "tbl_1024 mismatch vs C99!"

    for pi, pname in enumerate(["rpq_2p5", "rpq_3p0", "rpq_3p5", "rpq_4p0"]):
        prof = PROFILES_V1P1[pname]
        rng = (0x54583131 + pi * 0x9E3779B9) & 0xFFFFFFFF
        raw = bytearray(prof.strip_bytes)
        for i in range(prof.strip_bytes):
            rng = xorshift32(rng)
            raw[i] = rng & 0xFF
        tbl = tbl_256 if prof.n_bins == 256 else tbl_1024
        py_q = decode_strip_v1p1_s8(bytes(raw), prof, tbl)
        py_bytes = struct.pack("1024b", *py_q)
        py_fnv = f"0x{fnv1a_64(py_bytes):016x}"
        expected_tok = f"{pname} strip_bytes={prof.strip_bytes} n_bins={prof.n_bins} out_fnv1a={py_fnv}"
        assert expected_tok in c_out[pi + 2], f"MISMATCH on {pname}: expected {expected_tok}, got {c_out[pi+2]}"
        vectors["profiles"][pname] = {
            "bpw": prof.bpw,
            "v_dim": prof.v_dim,
            "k_c": prof.k_c,
            "f_bits": prof.f_bits,
            "n_bins": prof.n_bins,
            "strip_bytes": prof.strip_bytes,
            "input_sha256": hashlib.sha256(bytes(raw)).hexdigest(),
            "decoded_s8_sha256": hashlib.sha256(py_bytes).hexdigest(),
            "decoded_s8_fnv1a": py_fnv,
            "first16_s8": py_q[:16],
        }
        print(f"  [PASS 0-bit mismatch] {pname} (n_bins={prof.n_bins}): fnv1a={py_fnv} sha256={vectors['profiles'][pname]['decoded_s8_sha256'][:16]}")

    vec_path = ref_dir.parent / "spec" / "test_vectors_v1p1.json"
    if verify_only and vec_path.exists():
        expected = json.loads(vec_path.read_text())
        assert expected == vectors, f"Test vector drift against {vec_path}!"
        print(f"[PASS] Matches locked normative vectors in {vec_path}")
    else:
        vec_path.parent.mkdir(parents=True, exist_ok=True)
        vec_path.write_text(json.dumps(vectors, indent=2) + "\n")
        print(f"Saved {vec_path}")


if __name__ == "__main__":
    import sys

    verify_only = "--update" not in sys.argv
    verify_against_c99(Path(__file__).resolve().parent, verify_only=verify_only)
