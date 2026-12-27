#!/usr/bin/env python3
"""
S4X-KV v1 Normative Python Reference Encoder, Decoder, and Test-Vector Verifier.
License: Apache-2.0

Bit-exact parity with reference/s4x_kv_ref_v1.c and kernels/s4x_kv_v1_common.h.
"""

import argparse
import ctypes
import hashlib
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

PAGE_TOKENS = 64
RMS_EPS = 1e-6

SIGN_K64 = 0x44A5A749A05FE493
SIGN_V64 = 0x036DF10C74A991E2
SIGN_V128_LO = 0x561361169951AF8B
SIGN_V128_HI = 0xDAC3B5633BC507E7

LM4_CENTROIDS = [
    -2.7359414, -2.0729091, -1.6221353, -1.2602135,
    -0.9459190, -0.6596904, -0.3900546, -0.1291219,
    +0.1291219, +0.3900546, +0.6596904, +0.9459190,
    +1.2602135, +1.6221353, +2.0729091, +2.7359414,
]

LM4_MIDPOINTS = [
    -2.4044251, -1.8475223, -1.4411744, -1.1030662,
    -0.8028047, -0.5248725, -0.2595882, +0.0000000,
    +0.2595882, +0.5248725, +0.8028047, +1.1030662,
    +1.4411744, +1.8475223, +2.4044251,
]


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_f16_bits(x: float) -> int:
    try:
        b = struct.pack("<e", x)
    except OverflowError:
        b = struct.pack("<H", 0xFC00 if x < 0 else 0x7C00)
    return struct.unpack("<H", b)[0]


def f16_bits_to_f32(h: int) -> float:
    return _f32(struct.unpack("<e", struct.pack("<H", h))[0])


def snap_lm4(xn: float) -> int:
    lo = 0
    if xn >= LM4_MIDPOINTS[7]:
        lo = 8
    if xn >= LM4_MIDPOINTS[lo + 3]:
        lo += 4
    if xn >= LM4_MIDPOINTS[lo + 1]:
        lo += 2
    if xn >= LM4_MIDPOINTS[lo]:
        lo += 1
    return lo


def _fwht(vec: list) -> list:
    a = [_f32(v) for v in vec]
    n = len(a)
    step = 1
    while step < n:
        for i in range(0, n, step << 1):
            for j in range(step):
                u = a[i + j]
                v = a[i + j + step]
                a[i + j] = _f32(u + v)
                a[i + j + step] = _f32(u - v)
        step <<= 1
    inv = _f32(1.0 / math.sqrt(float(n)))
    return [_f32(v * inv) for v in a]


def _sign(mask: int, i: int) -> float:
    return 1.0 if ((mask >> i) & 1) else -1.0


def rht_fwd(vec: list, mask: int) -> list:
    return _fwht([_f32(v * _sign(mask, i)) for i, v in enumerate(vec)])


def rht_inv(vec: list, mask: int) -> list:
    w = _fwht(vec)
    return [_f32(v * _sign(mask, i)) for i, v in enumerate(w)]


def seal_page64(k_in: list, v_in: list, head_dim: int, refit: bool = False):
    """Seal [64, head_dim] float32 K and V into exact S4X-KV v1 (or v1 + Refit when refit=True)."""
    assert head_dim > 0 and head_dim % 64 == 0
    assert len(k_in) == 64 * head_dim and len(v_in) == 64 * head_dim

    k_q = bytearray(head_dim * 32)
    k_mu = [0] * head_dim
    k_rms = [0] * head_dim

    for d in range(head_dim):
        s = sum(float(k_in[t * head_dim + d]) for t in range(64))
        mu_h = f32_to_f16_bits(s / 64.0)
        mu = f16_bits_to_f32(mu_h)
        k_mu[d] = mu_h
        kc = [_f32(k_in[t * head_dim + d] - mu) for t in range(64)]
        kr = rht_fwd(kc, SIGN_K64)
        sq = sum(float(x) * float(x) for x in kr)
        rms_raw = max(_f32(math.sqrt(_f32(sq / 64.0))), RMS_EPS)
        rms_h = f32_to_f16_bits(rms_raw)
        rms = max(f16_bits_to_f32(rms_h), RMS_EPS)
        inv_rms = _f32(1.0 / rms)
        base = d * 32
        dot_xc = 0.0
        for b in range(32):
            lo = snap_lm4(_f32(kr[2 * b] * inv_rms))
            hi = snap_lm4(_f32(kr[2 * b + 1] * inv_rms))
            k_q[base + b] = lo | (hi << 4)
            if refit:
                dot_xc += float(kr[2 * b]) * float(LM4_CENTROIDS[lo]) + float(kr[2 * b + 1]) * float(LM4_CENTROIDS[hi])
        if refit:
            s_ip = _f32(sq / dot_xc) if dot_xc > 1e-8 else rms_raw
            s_ip = max(min(s_ip, _f32(rms_raw * 1.08)), _f32(rms_raw * 0.95))
            s_ip = max(s_ip, RMS_EPS)
            rms_h = f32_to_f16_bits(s_ip)
        k_rms[d] = rms_h

    rot_v = 128 if (head_dim % 128 == 0) else 64
    v_mask = (SIGN_V128_LO | (SIGN_V128_HI << 64)) if rot_v == 128 else SIGN_V64
    n_groups = head_dim // rot_v
    v_q = bytearray(64 * (head_dim // 2))
    v_rms = [0] * (64 * n_groups)

    for t in range(64):
        for g in range(n_groups):
            blk = v_in[t * head_dim + g * rot_v : t * head_dim + (g + 1) * rot_v]
            vr = rht_fwd(blk, v_mask)
            sq = sum(float(x) * float(x) for x in vr)
            rms_raw = max(_f32(math.sqrt(_f32(sq / float(rot_v)))), RMS_EPS)
            rms_h = f32_to_f16_bits(rms_raw)
            rms = max(f16_bits_to_f32(rms_h), RMS_EPS)
            inv_rms = _f32(1.0 / rms)
            base = t * (head_dim // 2) + g * (rot_v // 2)
            dot_xc = 0.0
            for b in range(rot_v // 2):
                lo = snap_lm4(_f32(vr[2 * b] * inv_rms))
                hi = snap_lm4(_f32(vr[2 * b + 1] * inv_rms))
                v_q[base + b] = lo | (hi << 4)
                if refit:
                    dot_xc += float(vr[2 * b]) * float(LM4_CENTROIDS[lo]) + float(vr[2 * b + 1]) * float(LM4_CENTROIDS[hi])
            if refit:
                s_ip = _f32(sq / dot_xc) if dot_xc > 1e-8 else rms_raw
                s_ip = max(min(s_ip, _f32(rms_raw * 1.08)), _f32(rms_raw * 0.95))
                s_ip = max(s_ip, RMS_EPS)
                rms_h = f32_to_f16_bits(s_ip)
            v_rms[t * n_groups + g] = rms_h

    return bytes(k_q), k_mu, k_rms, bytes(v_q), v_rms


def unseal_page64(k_q: bytes, k_mu: list, k_rms: list, v_q: bytes, v_rms: list, head_dim: int):
    k_out = [0.0] * (64 * head_dim)
    for d in range(head_dim):
        mu = f16_bits_to_f32(k_mu[d])
        rms = f16_bits_to_f32(k_rms[d])
        base = d * 32
        kr = [0.0] * 64
        for b in range(32):
            byte = k_q[base + b]
            kr[2 * b] = _f32(LM4_CENTROIDS[byte & 0x0F] * rms)
            kr[2 * b + 1] = _f32(LM4_CENTROIDS[(byte >> 4) & 0x0F] * rms)
        kc = rht_inv(kr, SIGN_K64)
        for t in range(64):
            k_out[t * head_dim + d] = _f32(kc[t] + mu)

    rot_v = 128 if (head_dim % 128 == 0) else 64
    v_mask = (SIGN_V128_LO | (SIGN_V128_HI << 64)) if rot_v == 128 else SIGN_V64
    n_groups = head_dim // rot_v
    v_out = [0.0] * (64 * head_dim)
    for t in range(64):
        for g in range(n_groups):
            rms = f16_bits_to_f32(v_rms[t * n_groups + g])
            base = t * (head_dim // 2) + g * (rot_v // 2)
            vr = [0.0] * rot_v
            for b in range(rot_v // 2):
                byte = v_q[base + b]
                vr[2 * b] = _f32(LM4_CENTROIDS[byte & 0x0F] * rms)
                vr[2 * b + 1] = _f32(LM4_CENTROIDS[(byte >> 4) & 0x0F] * rms)
            vo = rht_inv(vr, v_mask)
            for i in range(rot_v):
                v_out[t * head_dim + g * rot_v + i] = vo[i]
    return k_out, v_out


def _det_kv_sample(head_dim: int, seed: int):
    """Deterministic synthetic KV page with realistic channel outliers + token spikes."""
    def lcg(st):
        st = (st * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        u = ((st >> 11) & ((1 << 53) - 1)) / float(1 << 53)
        return st, u

    st = seed
    # Channel biases & scales (simulating Transformer Key channel outliers)
    ch_mu = []
    ch_sd = []
    for d in range(head_dim):
        st, u1 = lcg(st)
        st, u2 = lcg(st)
        bias = (u1 - 0.5) * (12.0 if (d % 17 == 0) else 1.5)
        sd = 3.5 if (d % 19 == 0) else 0.7
        ch_mu.append(bias)
        ch_sd.append(sd)

    k_in = [0.0] * (64 * head_dim)
    v_in = [0.0] * (64 * head_dim)
    for t in range(64):
        for d in range(head_dim):
            st, u1 = lcg(st)
            st, u2 = lcg(st)
            g1 = math.sqrt(-2.0 * math.log(max(u1, 1e-12))) * math.cos(2.0 * math.pi * u2)
            g2 = math.sqrt(-2.0 * math.log(max(u1, 1e-12))) * math.sin(2.0 * math.pi * u2)
            k_in[t * head_dim + d] = _f32(ch_mu[d] + ch_sd[d] * g1)
            v_in[t * head_dim + d] = _f32(0.5 * g2)
    return k_in, v_in


def _compile_c_ref(repo_root: Path):
    src = repo_root / "reference" / "s4x_kv_ref_v1.c"
    td = tempfile.mkdtemp(prefix="s4x_kv_ref_")
    so = Path(td) / "libs4x_kv_ref.so"
    subprocess.check_call(["cc", "-O3", "-std=c99", "-shared", "-fPIC", str(src), "-lm", "-o", str(so)])
    lib = ctypes.CDLL(str(so))
    lib.s4x_kv_v1_ref_seal_page64.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.s4x_kv_v1_ref_seal_page64.restype = ctypes.c_int
    lib.s4x_kv_v1_ref_seal_page64_refit.argtypes = lib.s4x_kv_v1_ref_seal_page64.argtypes
    lib.s4x_kv_v1_ref_seal_page64_refit.restype = ctypes.c_int
    lib.s4x_kv_v1_ref_unseal_page64.argtypes = [
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.s4x_kv_v1_ref_unseal_page64.restype = ctypes.c_int
    return lib


def generate_vectors(out_path: Path, repo_root: Path):
    lib = _compile_c_ref(repo_root)
    vectors = {"format": "s4x-kv-v1", "page_tokens": 64, "cases": {}}

    for head_dim, seed in ((64, 1001), (128, 2002), (256, 3003)):
        k_in, v_in = _det_kv_sample(head_dim, seed)
        py_kq, py_kmu, py_krms, py_vq, py_vrms = seal_page64(k_in, v_in, head_dim)
        py_ko, py_vo = unseal_page64(py_kq, py_kmu, py_krms, py_vq, py_vrms, head_dim)

        rot_v = 128 if (head_dim % 128 == 0) else 64
        ng = head_dim // rot_v
        c_kin = (ctypes.c_float * len(k_in))(*k_in)
        c_vin = (ctypes.c_float * len(v_in))(*v_in)
        c_kq = (ctypes.c_uint8 * (head_dim * 32))()
        c_kmu = (ctypes.c_uint16 * head_dim)()
        c_krms = (ctypes.c_uint16 * head_dim)()
        c_vq = (ctypes.c_uint8 * (64 * (head_dim // 2)))()
        c_vrms = (ctypes.c_uint16 * (64 * ng))()
        assert lib.s4x_kv_v1_ref_seal_page64(c_kin, c_vin, head_dim, c_kq, c_kmu, c_krms, c_vq, c_vrms) == 0

        assert bytes(c_kq) == py_kq, f"D={head_dim} k_q mismatch C vs Python"
        assert list(c_kmu) == py_kmu, f"D={head_dim} k_mu mismatch C vs Python"
        assert list(c_krms) == py_krms, f"D={head_dim} k_rms mismatch C vs Python"
        assert bytes(c_vq) == py_vq, f"D={head_dim} v_q mismatch C vs Python"
        assert list(c_vrms) == py_vrms, f"D={head_dim} v_rms mismatch C vs Python"

        c_ko = (ctypes.c_float * len(k_in))()
        c_vo = (ctypes.c_float * len(v_in))()
        assert lib.s4x_kv_v1_ref_unseal_page64(c_kq, c_kmu, c_krms, c_vq, c_vrms, head_dim, c_ko, c_vo) == 0
        k_diff = max(abs(a - b) for a, b in zip(py_ko, c_ko))
        v_diff = max(abs(a - b) for a, b in zip(py_vo, c_vo))
        assert k_diff < 1e-5 and v_diff < 1e-5, f"D={head_dim} unseal diff k={k_diff} v={v_diff}"

        k_sig = sum(x * x for x in k_in)
        k_err = sum((a - b) ** 2 for a, b in zip(k_in, py_ko))
        v_sig = sum(x * x for x in v_in)
        v_err = sum((a - b) ** 2 for a, b in zip(v_in, py_vo))

        vectors["cases"][f"D{head_dim}"] = {
            "head_dim": head_dim,
            "rot_v": rot_v,
            "seed": seed,
            "k_q_sha256": hashlib.sha256(py_kq).hexdigest(),
            "k_mu_sha256": hashlib.sha256(struct.pack(f"<{head_dim}H", *py_kmu)).hexdigest(),
            "k_rms_sha256": hashlib.sha256(struct.pack(f"<{head_dim}H", *py_krms)).hexdigest(),
            "v_q_sha256": hashlib.sha256(py_vq).hexdigest(),
            "v_rms_sha256": hashlib.sha256(struct.pack(f"<{64*ng}H", *py_vrms)).hexdigest(),
            "k_sqnr_db": round(10.0 * math.log10(k_sig / max(k_err, 1e-12)), 3),
            "v_sqnr_db": round(10.0 * math.log10(v_sig / max(v_err, 1e-12)), 3),
            "k_out_head8": [round(x, 6) for x in py_ko[:8]],
            "v_out_head8": [round(x, 6) for x in py_vo[:8]],
        }
        print(
            f"[GEN] D={head_dim:3d} (rot_v={rot_v:3d}): C99==Python 0-bit mismatch | "
            f"K SQNR={vectors['cases'][f'D{head_dim}']['k_sqnr_db']:.2f} dB, "
            f"V SQNR={vectors['cases'][f'D{head_dim}']['v_sqnr_db']:.2f} dB"
        )

    out_path.write_text(json.dumps(vectors, indent=2) + "\n", encoding="utf-8")


def verify_vectors(vec_path: Path, repo_root: Path):
    data = json.loads(vec_path.read_text(encoding="utf-8"))
    lib = _compile_c_ref(repo_root)
    for name, c in data["cases"].items():
        head_dim = c["head_dim"]
        rot_v = c["rot_v"]
        ng = head_dim // rot_v
        k_in, v_in = _det_kv_sample(head_dim, c["seed"])
        py_kq, py_kmu, py_krms, py_vq, py_vrms = seal_page64(k_in, v_in, head_dim)
        assert hashlib.sha256(py_kq).hexdigest() == c["k_q_sha256"], f"{name} py k_q mismatch"
        assert hashlib.sha256(struct.pack(f"<{head_dim}H", *py_kmu)).hexdigest() == c["k_mu_sha256"]
        assert hashlib.sha256(struct.pack(f"<{head_dim}H", *py_krms)).hexdigest() == c["k_rms_sha256"]
        assert hashlib.sha256(py_vq).hexdigest() == c["v_q_sha256"], f"{name} py v_q mismatch"
        assert hashlib.sha256(struct.pack(f"<{64*ng}H", *py_vrms)).hexdigest() == c["v_rms_sha256"]

        c_kin = (ctypes.c_float * len(k_in))(*k_in)
        c_vin = (ctypes.c_float * len(v_in))(*v_in)
        c_kq = (ctypes.c_uint8 * (head_dim * 32))()
        c_kmu = (ctypes.c_uint16 * head_dim)()
        c_krms = (ctypes.c_uint16 * head_dim)()
        c_vq = (ctypes.c_uint8 * (64 * (head_dim // 2)))()
        c_vrms = (ctypes.c_uint16 * (64 * ng))()
        assert lib.s4x_kv_v1_ref_seal_page64(c_kin, c_vin, head_dim, c_kq, c_kmu, c_krms, c_vq, c_vrms) == 0
        assert bytes(c_kq) == py_kq and bytes(c_vq) == py_vq
        assert list(c_kmu) == py_kmu and list(c_krms) == py_krms and list(c_vrms) == py_vrms

        # Also verify S4X-KV v1 + Refit (+0 B): 0-bit parity C99 == Python, identical nibbles
        r_kq, r_kmu, r_krms, r_vq, r_vrms = seal_page64(k_in, v_in, head_dim, refit=True)
        assert r_kq == py_kq and r_vq == py_vq and r_kmu == py_kmu
        assert lib.s4x_kv_v1_ref_seal_page64_refit(c_kin, c_vin, head_dim, c_kq, c_kmu, c_krms, c_vq, c_vrms) == 0
        assert bytes(c_kq) == r_kq and bytes(c_vq) == r_vq
        assert list(c_kmu) == r_kmu and list(c_krms) == r_krms and list(c_vrms) == r_vrms
        print(f"[PASS] {name}: C99 == Python == spec/kv_test_vectors_v1.json (v1 + v1_Refit 0-bit mismatch)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-vectors", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    vp = root / "spec" / "kv_test_vectors_v1.json"
    if args.gen_vectors:
        generate_vectors(vp, root)
    if args.verify or not args.gen_vectors:
        verify_vectors(vp, root)
