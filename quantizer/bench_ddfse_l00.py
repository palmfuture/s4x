#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""Standalone L00 DDFSE intra-strip LDLQ benchmark (run on spark2 with free GPUs).

Loads Qwen4-35B-A3B layer L00 dense weights + captured dense Hessians
(``hessians_merged/layer_00.pt``) and routed-expert weights (using the existing
layer-wide dense Hessians as the expert Hessian proxy unless a per-expert
Hessian directory is supplied). Runs ``ddfse_taps = 0/16/32/60`` with
``quantize_linear_weight`` (RHT + block-64 LDLQ + intra-strip DDFSE), verifies
``taps=0`` is bit-identical to the unmodified baseline kernel outputs, and
prints rel_H_err and wall-clock seconds.

python3 quantizer/bench_ddfse_l00.py --max-experts 8
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from s4x_trellis_encoder import (  # noqa: E402
    RHT_SEEDS,
    TwoSidedRHT,
    get_profile,
    quantize_linear_weight,
)

DENSE_GDN_GROUPS = [
    ("block.attn.input", ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]),
    ("block.attn.output", ["linear_attn.out_proj"]),
    ("block.mlp.input", ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"]),
    ("block.mlp.down", ["mlp.shared_expert.down_proj"]),
]
DENSE_ATTN_GROUPS = [
    ("block.attn.input", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
    ("block.attn.o", ["self_attn.o_proj"]),
    ("block.mlp.input", ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"]),
    ("block.mlp.down", ["mlp.shared_expert.down_proj"]),
]


def load_layer_bf16(model_dir: str, weight_map: dict, layer_idx: int) -> dict:
    prefix = f"model.language_model.layers.{layer_idx}."
    by_file: dict = {}
    for key, fname in weight_map.items():
        if key.startswith(prefix):
            by_file.setdefault(fname, []).append(key)
    tensors = {}
    for fname, keys in sorted(by_file.items()):
        with safe_open(os.path.join(model_dir, fname), framework="pt", device="cpu") as sf:
            for key in keys:
                tensors[key] = sf.get_tensor(key)
    return tensors


def build_hinv_u(H_raw: torch.Tensor, count: int, rht: TwoSidedRHT, device: torch.device):
    """Mirror of quantize_qwen4_s4x_shard.build_hinv_u (H rotated to W_rot space)."""
    H = H_raw.to(device=device, dtype=torch.float64) / max(float(count), 1.0)
    K = H.shape[0]
    bs = rht._select_block_size(K)
    U = rht._get_torch_mat("u128" if bs == 128 else "u64", device).to(torch.float64)
    nb = K // bs
    H_u = (H.view(K, nb, bs) @ U).view(K, K)
    H_rot = (H_u.t().contiguous().view(K, nb, bs) @ U).view(K, K).t().contiguous()
    H_rot = 0.5 * (H_rot + H_rot.t())
    diag = torch.diagonal(H_rot)
    dead = diag <= 0.0
    if dead.any():
        H_rot[dead, dead] = 1.0
    mean_diag = torch.diagonal(H_rot).mean().item()
    Hinv_u = None
    for damp_frac in (0.01, 0.02, 0.05, 0.10, 0.25):
        H_d = H_rot.clone()
        H_d.diagonal().add_(max(mean_diag * damp_frac, 1e-6))
        try:
            L = torch.linalg.cholesky(H_d)
            H_inv = torch.cholesky_inverse(L)
            Hinv_u = torch.linalg.cholesky(H_inv, upper=True).to(torch.float32).contiguous()
            break
        except RuntimeError:
            continue
    if Hinv_u is None:
        raise RuntimeError(f"Cholesky failed even at damp=0.25 for H shape {tuple(H.shape)}")
    return H_rot.to(torch.float32).contiguous(), Hinv_u, dead


def _q_data_sha(q_data: torch.Tensor) -> str:
    return hashlib.sha256(q_data.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run_one(
    name: str,
    w_f32: torch.Tensor,
    H_rot: torch.Tensor,
    Hinv_u: torch.Tensor,
    dead: torch.Tensor,
    rht: TwoSidedRHT,
    profile: str,
    unit: float,
    n_starts: int,
    taps: int,
) -> dict:
    t0 = time.time()
    res = quantize_linear_weight(
        w_f32,
        profile=profile,
        rht=rht,
        unit=unit,
        n_starts=n_starts,
        apply_rht=True,
        hinv_u=Hinv_u,
        dead_cols=dead,
        ddfse_taps=taps,
    )
    if w_f32.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    w_rot = res["w_rot"]
    q_rot = res["q_rot"]
    dW = (w_rot - q_rot).to(H_rot.device)
    w_dev = w_rot.to(H_rot.device)
    num = ((dW @ H_rot) * dW).sum().item()
    den = ((w_dev @ H_rot) * w_dev).sum().item() + 1e-12
    del dW, w_dev
    rel_h = math.sqrt(max(num, 0.0) / den)
    out = {
        "name": name,
        "shape": [int(w_f32.shape[0]), int(w_f32.shape[1])],
        "taps": int(taps),
        "rel_H_err": rel_h,
        "sqnr_db": float(res["sqnr_db"]),
        "wall_sec": elapsed,
        "q_data_sha256": _q_data_sha(res["q_data"]),
        "q_data": res["q_data"],
        "q_s8": res["q_s8"],
        "s_row_eff": res["s_row_eff"],
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/palmfuture/quantize-work/models-qwen4-35b")
    ap.add_argument("--hessian-dir", default="/home/palmfuture/s4x-qwen4-work/hessians_merged")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--profile", default="rpq_4p0")
    ap.add_argument("--n-starts", type=int, default=2)
    ap.add_argument("--unit", type=float, default=None, help="override unit (default: meta.json unit or profile default)")
    ap.add_argument("--taps", default="0,16,32,60")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-experts", type=int, default=8, help="routed experts to benchmark; 0 = all 256")
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--skip-routed", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    rht = TwoSidedRHT(device=dev, seeds=RHT_SEEDS)
    prof = get_profile(args.profile)
    unit = args.unit
    if unit is None:
        meta_path = Path("/home/palmfuture/s4x-qwen4-work/shards_4p0") / f"layer_{args.layer:02d}.meta.json"
        if meta_path.is_file():
            try:
                unit = float(json.loads(meta_path.read_text())["unit"])
            except Exception:
                unit = None
    if unit is None:
        unit = prof.default_unit
    taps_list = [int(x.strip()) for x in args.taps.split(",") if x.strip()]

    wm = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    raw = load_layer_bf16(args.model_dir, wm, args.layer)
    h_pack = torch.load(
        os.path.join(args.hessian_dir, f"layer_{args.layer:02d}.pt"),
        map_location="cpu",
        weights_only=False,
    )
    prefix = f"model.language_model.layers.{args.layer}."
    is_attn = f"{prefix}self_attn.q_proj.weight" in raw
    groups = DENSE_ATTN_GROUPS if is_attn else DENSE_GDN_GROUPS
    print(
        f"[ddfse-l00] layer={args.layer} profile={args.profile} n_starts={args.n_starts} "
        f"unit={unit:.8f} taps={taps_list} device={dev}",
        flush=True,
    )

    rows = []
    dense_cache = {}
    if not args.skip_dense:
        for qmap, suffixes in groups:
            hq = h_pack["qmaps"][qmap]
            H_rot, Hinv_u, dead = build_hinv_u(hq["H"], hq["count"], rht, dev)
            dense_cache[qmap] = (H_rot, Hinv_u, dead)
            mats = [raw[f"{prefix}{suf}.weight"].to(device=dev, dtype=torch.float32) for suf in suffixes]
            w_stack = torch.cat(mats, dim=0)
            name = "dense:" + "+".join(suffixes)
            base_res = None
            for taps in taps_list:
                out = run_one(name, w_stack, H_rot, Hinv_u, dead, rht, args.profile, unit, args.n_starts, taps)
                out["baseline_bit_identical"] = None
                if taps == 0:
                    base = quantize_linear_weight(
                        w_stack, profile=args.profile, rht=rht, unit=unit, n_starts=args.n_starts,
                        apply_rht=True, hinv_u=Hinv_u, dead_cols=dead,
                    )
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    same = (
                        torch.equal(out["q_data"], base["q_data"])
                        and torch.equal(out["q_s8"], base["q_s8"])
                        and torch.equal(out["s_row_eff"], base["s_row_eff"])
                    )
                    out["baseline_bit_identical"] = bool(same)
                    base_res = base
                    if not same:
                        raise SystemExit(f"[ddfse-l00] taps=0 bit-identity FAILED for {name}")
                print(
                    f"{name:48s} shape={out['shape']!s:14s} taps={taps:2d} "
                    f"rel_H_err={out['rel_H_err']:.6f} sqnr={out['sqnr_db']:.3f}dB "
                    f"wall={out['wall_sec']:.3f}s baseline_bit_identical={out['baseline_bit_identical']}",
                    flush=True,
                )
                rows.append({k: v for k, v in out.items() if k not in ("q_data", "q_s8", "s_row_eff")})
            del mats, w_stack, base_res
            gc.collect()
            torch.cuda.empty_cache()

    if not args.skip_routed:
        for exp_name, tensor_key, hmap, K in (
            ("experts:gate_up_proj", "mlp.experts.gate_up_proj", "block.mlp.input", 2048),
            ("experts:down_proj", "mlp.experts.down_proj", "block.mlp.down", 512),
        ):
            key = f"{prefix}{tensor_key}"
            if key not in raw:
                print(f"[ddfse-l00] skip {exp_name}: {key} missing", flush=True)
                continue
            if hmap not in dense_cache:
                hq = h_pack["qmaps"][hmap]
                dense_cache[hmap] = build_hinv_u(hq["H"], hq["count"], rht, dev)
            H_rot, Hinv_u, dead = dense_cache[hmap]
            w3 = raw[key]
            E, N, Kk = w3.shape
            if Kk != K:
                raise SystemExit(f"{exp_name}: expected K={K}, got {Kk}")
            ce = E if args.max_experts <= 0 else min(E, args.max_experts)
            w_stack = w3[:ce].reshape(ce * N, K).to(device=dev, dtype=torch.float32)
            name = f"{exp_name}[{ce}/{E}]"
            for taps in taps_list:
                out = run_one(name, w_stack, H_rot, Hinv_u, dead, rht, args.profile, unit, args.n_starts, taps)
                out["baseline_bit_identical"] = None
                if taps == 0:
                    base = quantize_linear_weight(
                        w_stack, profile=args.profile, rht=rht, unit=unit, n_starts=args.n_starts,
                        apply_rht=True, hinv_u=Hinv_u, dead_cols=dead,
                    )
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    same = (
                        torch.equal(out["q_data"], base["q_data"])
                        and torch.equal(out["q_s8"], base["q_s8"])
                        and torch.equal(out["s_row_eff"], base["s_row_eff"])
                    )
                    out["baseline_bit_identical"] = bool(same)
                    if not same:
                        raise SystemExit(f"[ddfse-l00] taps=0 bit-identity FAILED for {name}")
                    del base
                print(
                    f"{name:48s} shape={out['shape']!s:14s} taps={taps:2d} "
                    f"rel_H_err={out['rel_H_err']:.6f} sqnr={out['sqnr_db']:.3f}dB "
                    f"wall={out['wall_sec']:.3f}s baseline_bit_identical={out['baseline_bit_identical']}",
                    flush=True,
                )
                row = {k: v for k, v in out.items() if k not in ("q_data", "q_s8", "s_row_eff")}
                row["expert_count_measured"] = ce
                row["expert_count_total"] = E
                row["wall_sec_full_layer_est"] = out["wall_sec"] * (E / ce)
                rows.append(row)
            del w_stack
            gc.collect()
            torch.cuda.empty_cache()

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[ddfse-l00] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
