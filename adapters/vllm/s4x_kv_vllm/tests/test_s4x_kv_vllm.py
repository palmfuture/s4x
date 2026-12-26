#!/usr/bin/env python3
"""
End-to-end verification suite for S4X-KV v1 PyTorch custom ops & vLLM V1 backend.

Verifies:
  (a) Custom ops accuracy (FP16 & BF16, D in {64, 128, 256}, tail tokens, v_skip_unrot={0,1})
  (b) torch.compile(fullgraph=True, dynamic=True) + CUDA Graph capture/replay (0.0 diff vs eager)
  (c) S4XKVAttentionBackend registration + real S4XKVAttentionImpl prefill -> seal ->
      autoregressive decode loop (including online mid-decode page sealing)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ADAPTER_ROOT = Path(__file__).resolve().parents[1]
if str(ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTER_ROOT))

import s4x_kv_vllm
from s4x_kv_vllm import (
    S4XKVAttentionBackend,
    S4XKVAttentionImpl,
    S4XKVMetadata,
    S4XKVPool,
)

# Normative S4X-KV v1 constants (mirrors kernels/s4x_kv_v1_common.h)
SIGN_K64 = 0x44A5A749A05FE493
SIGN_V64 = 0x036DF10C74A991E2
SIGN_V128_LO = 0x561361169951AF8B
SIGN_V128_HI = 0xDAC3B5633BC507E7

LM4_CENTROIDS = torch.tensor(
    [
        -2.7359414, -2.0729091, -1.6221353, -1.2602135,
        -0.9459190, -0.6596904, -0.3900546, -0.1291219,
        +0.1291219, +0.3900546, +0.6596904, +0.9459190,
        +1.2602135, +1.6221353, +2.0729091, +2.7359414,
    ],
    dtype=torch.float64,
)


def _sign_vec(n: int, mask_lo: int, mask_hi: int = 0) -> torch.Tensor:
    vals = []
    for i in range(n):
        bit = ((mask_lo >> i) & 1) if i < 64 else ((mask_hi >> (i - 64)) & 1)
        vals.append(1.0 if bit else -1.0)
    return torch.tensor(vals, dtype=torch.float64)


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[-1]
    y = x.clone()
    step = 1
    while step < n:
        y = y.reshape(*x.shape[:-1], -1, 2, step)
        u = y[..., 0, :]
        v = y[..., 1, :]
        y = torch.stack((u + v, u - v), dim=-2).reshape(*x.shape)
        step <<= 1
    return y / math.sqrt(n)


def _rht_inv(x: torch.Tensor, mask_lo: int, mask_hi: int = 0) -> torch.Tensor:
    n = x.shape[-1]
    s = _sign_vec(n, mask_lo, mask_hi).to(x.device)
    return _fwht_last_dim(x) * s


def _rht_fwd(x: torch.Tensor, mask_lo: int, mask_hi: int = 0) -> torch.Tensor:
    n = x.shape[-1]
    s = _sign_vec(n, mask_lo, mask_hi).to(x.device)
    return _fwht_last_dim(x * s)


def _unseal_page_fp64(pool: S4XKVPool, pid: int, kv_h: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 unseal of a single sealed page from S4XKVPool -> (K[64, D], V_rot[64, D])."""
    D = pool.head_dim
    rot_v = pool.rot_v
    n_groups = D // rot_v
    lut = LM4_CENTROIDS.to(pool.k_q.device)

    kq = pool.k_q[pid, kv_h]  # [D, 32] uint8
    lo = (kq & 0x0F).to(torch.long)
    hi = (kq >> 4).to(torch.long)
    idx_k = torch.stack((lo, hi), dim=-1).reshape(D, 64)  # [D, 64]
    k_rms = pool.k_rms[pid, kv_h].to(torch.float64).unsqueeze(-1)  # [D, 1]
    k_mu = pool.k_mu[pid, kv_h].to(torch.float64).unsqueeze(-1)  # [D, 1]
    k_rot = lut[idx_k] * k_rms
    k_unsealed = (_rht_inv(k_rot, SIGN_K64) + k_mu).transpose(0, 1)  # [64, D]

    vq = pool.v_q[pid, kv_h]  # [64, D/2] uint8
    vlo = (vq & 0x0F).to(torch.long)
    vhi = (vq >> 4).to(torch.long)
    idx_v = torch.stack((vlo, vhi), dim=-1).reshape(64, n_groups, rot_v)
    v_rms = pool.v_rms[pid, kv_h].to(torch.float64).unsqueeze(-1)  # [64, n_groups, 1]
    v_rot = (lut[idx_v] * v_rms).reshape(64, D)  # [64, D]
    return k_unsealed, v_rot


def ref_paged_decode_fp64(
    q: torch.Tensor,
    pool: S4XKVPool,
    block_tables: torch.Tensor,
    num_sealed_pages: torch.Tensor,
    k_tail: torch.Tensor | None,
    v_tail: torch.Tensor | None,
    num_tail_tokens: torch.Tensor | None,
    sm_scale: float,
    v_skip_unrot: int,
) -> torch.Tensor:
    B, H_q, D = q.shape
    H_kv = pool.num_kv_heads
    gqa = H_q // H_kv
    rot_v = pool.rot_v
    n_groups = D // rot_v
    out = torch.zeros((B, H_q, D), dtype=torch.float64, device=q.device)

    for b in range(B):
        np = int(num_sealed_pages[b].item())
        nt = int(num_tail_tokens[b].item()) if num_tail_tokens is not None else 0
        for kv_h in range(H_kv):
            ks_list, vrot_list = [], []
            for pi in range(np):
                pid = int(block_tables[b, pi].item())
                ku, vr = _unseal_page_fp64(pool, pid, kv_h)
                ks_list.append(ku)
                vrot_list.append(vr)

            if np > 0:
                k_sealed = torch.cat(ks_list, dim=0)  # [np*64, D]
                v_sealed_rot = torch.cat(vrot_list, dim=0)  # [np*64, D]
            else:
                k_sealed = torch.empty((0, D), dtype=torch.float64, device=q.device)
                v_sealed_rot = torch.empty((0, D), dtype=torch.float64, device=q.device)

            if nt > 0 and k_tail is not None and v_tail is not None:
                kt = k_tail[b, :nt, kv_h].to(torch.float64)
                vt = v_tail[b, :nt, kv_h].to(torch.float64)
            else:
                kt = torch.empty((0, D), dtype=torch.float64, device=q.device)
                vt = torch.empty((0, D), dtype=torch.float64, device=q.device)

            k_all = torch.cat((k_sealed, kt), dim=0)
            if k_all.shape[0] == 0:
                continue

            for g in range(gqa):
                qh = kv_h * gqa + g
                qv = q[b, qh].to(torch.float64)
                logits = (k_all @ qv) * sm_scale
                probs = torch.softmax(logits, dim=0)
                p_sealed = probs[: np * 64]
                p_tail = probs[np * 64 :]

                acc_rot = (p_sealed.unsqueeze(-1) * v_sealed_rot).sum(dim=0) if np > 0 else torch.zeros(D, dtype=torch.float64, device=q.device)
                acc_raw = (p_tail.unsqueeze(-1) * vt).sum(dim=0) if nt > 0 else torch.zeros(D, dtype=torch.float64, device=q.device)

                if v_skip_unrot == 0:
                    acc_unrot = acc_rot.reshape(n_groups, rot_v)
                    if rot_v == 128:
                        acc_unrot = _rht_inv(acc_unrot, SIGN_V128_LO, SIGN_V128_HI)
                    else:
                        acc_unrot = _rht_inv(acc_unrot, SIGN_V64)
                    out[b, qh] = acc_unrot.reshape(D) + acc_raw
                else:
                    raw_rot = acc_raw.reshape(n_groups, rot_v)
                    if rot_v == 128:
                        raw_rot = _rht_fwd(raw_rot, SIGN_V128_LO, SIGN_V128_HI)
                    else:
                        raw_rot = _rht_fwd(raw_rot, SIGN_V64)
                    out[b, qh] = acc_rot + raw_rot.reshape(D)

    return out.to(q.dtype)


def test_custom_ops_accuracy() -> None:
    print("[Test 1/3] Custom ops accuracy (FP16 & BF16, D in {64, 128, 256}, tail, v_skip_unrot)")
    torch.manual_seed(42)
    configs = [
        (2, 8, 2, 64, 4, 12, 0, torch.float16),
        (2, 32, 8, 128, 10, 132, 0, torch.bfloat16),
        (2, 32, 8, 128, 10, 132, 1, torch.float16),
        (2, 8, 4, 256, 6, 16, 0, torch.bfloat16),
    ]
    for B, H_q, H_kv, D, n_pages, n_tail, v_skip, dtype in configs:
        pool = S4XKVPool.allocate(B * n_pages + 2, H_kv, D, device="cuda")
        k_in = torch.randn((B * n_pages, H_kv, 64, D), dtype=dtype, device="cuda")
        # Add realistic per-channel DC bias to K
        k_in = k_in + torch.randn((1, H_kv, 1, D), dtype=dtype, device="cuda") * 2.5
        v_in = torch.randn((B * n_pages, H_kv, 64, D), dtype=dtype, device="cuda")
        pids = pool.alloc_page_ids(B * n_pages, device="cuda")
        pool.seal_pages(k_in, v_in, pids)

        q = torch.randn((B, H_q, D), dtype=dtype, device="cuda") * 0.5
        bt = pids.view(B, n_pages).contiguous()
        nsp = torch.full((B,), n_pages, dtype=torch.int32, device="cuda")
        kt = torch.randn((B, n_tail, H_kv, D), dtype=dtype, device="cuda")
        vt = torch.randn((B, n_tail, H_kv, D), dtype=dtype, device="cuda")
        nt = torch.tensor([n_tail, max(1, n_tail // 2)], dtype=torch.int32, device="cuda")
        scale = 1.0 / math.sqrt(D)

        got = torch.ops.s4x_kv_v1.paged_decode(
            q, pool.k_q, pool.k_mu, pool.k_rms, pool.v_q, pool.v_rms,
            bt, nsp, kt, vt, nt, scale, v_skip
        )
        ref = ref_paged_decode_fp64(q, pool, bt, nsp, kt, vt, nt, scale, v_skip)
        max_err = (got.float() - ref.float()).abs().max().item()
        thresh = 2e-3 if dtype == torch.bfloat16 else 1e-3
        assert max_err < thresh, f"Failed D={D} dtype={dtype}: max_err={max_err}"
        print(f"  PASS ops D={D:<3d} {str(dtype).split('.')[-1]:<8s} skip={v_skip} max_abs_err={max_err:.6f}")


def test_torch_compile_and_cudagraph() -> None:
    print("[Test 2/3] torch.compile(fullgraph=True, dynamic=True) & CUDAGraph capture/replay")
    torch.manual_seed(123)
    H_q, H_kv, D = 32, 8, 128
    dtype = torch.bfloat16
    scale = 1.0 / math.sqrt(D)
    pool = S4XKVPool.allocate(64, H_kv, D, device="cuda")

    k_in = torch.randn((48, H_kv, 64, D), dtype=dtype, device="cuda")
    v_in = torch.randn((48, H_kv, 64, D), dtype=dtype, device="cuda")
    pids = pool.alloc_page_ids(48, device="cuda")
    pool.seal_pages(k_in, v_in, pids)

    def decode_fn(q, k_q, k_mu, k_rms, v_q, v_rms, bt, nsp, kt, vt, nt):
        return torch.ops.s4x_kv_v1.paged_decode(
            q, k_q, k_mu, k_rms, v_q, v_rms, bt, nsp, kt, vt, nt, scale, 0
        )

    compiled_fn = torch.compile(decode_fn, fullgraph=True, dynamic=True)

    # Test two dynamic batch/page shapes without graph breaks
    for B, P, T_tail in [(2, 12, 16), (4, 8, 32)]:
        q = torch.randn((B, H_q, D), dtype=dtype, device="cuda") * 0.5
        bt = torch.arange(B * P, dtype=torch.int32, device="cuda").view(B, P)
        nsp = torch.full((B,), P, dtype=torch.int32, device="cuda")
        kt = torch.randn((B, T_tail, H_kv, D), dtype=dtype, device="cuda")
        vt = torch.randn((B, T_tail, H_kv, D), dtype=dtype, device="cuda")
        nt = torch.full((B,), T_tail, dtype=torch.int32, device="cuda")

        eager_out = decode_fn(q, pool.k_q, pool.k_mu, pool.k_rms, pool.v_q, pool.v_rms, bt, nsp, kt, vt, nt)
        comp_out = compiled_fn(q, pool.k_q, pool.k_mu, pool.k_rms, pool.v_q, pool.v_rms, bt, nsp, kt, vt, nt)
        diff = (eager_out.float() - comp_out.float()).abs().max().item()
        assert diff == 0.0, f"torch.compile diff={diff} != 0.0 for B={B}, P={P}"
        print(f"  PASS torch.compile(fullgraph=True, dynamic=True) B={B} P={P} diff_vs_eager={diff:.6f}")

    # CUDA Graph capture & replay
    B, P, T_tail = 2, 16, 132
    static_q = torch.randn((B, H_q, D), dtype=dtype, device="cuda") * 0.5
    static_bt = torch.arange(B * P, dtype=torch.int32, device="cuda").view(B, P)
    static_nsp = torch.full((B,), P, dtype=torch.int32, device="cuda")
    static_kt = torch.randn((B, T_tail, H_kv, D), dtype=dtype, device="cuda")
    static_vt = torch.randn((B, T_tail, H_kv, D), dtype=dtype, device="cuda")
    static_nt = torch.full((B,), T_tail, dtype=torch.int32, device="cuda")

    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = decode_fn(
                static_q, pool.k_q, pool.k_mu, pool.k_rms, pool.v_q, pool.v_rms,
                static_bt, static_nsp, static_kt, static_vt, static_nt
            )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = decode_fn(
            static_q, pool.k_q, pool.k_mu, pool.k_rms, pool.v_q, pool.v_rms,
            static_bt, static_nsp, static_kt, static_vt, static_nt
        )

    # Mutate inputs in-place, replay graph, and compare vs eager
    static_q.normal_(0.0, 0.5)
    static_kt.normal_(0.0, 0.7)
    static_vt.normal_(0.0, 0.7)
    g.replay()
    torch.cuda.synchronize()

    eager_check = decode_fn(
        static_q, pool.k_q, pool.k_mu, pool.k_rms, pool.v_q, pool.v_rms,
        static_bt, static_nsp, static_kt, static_vt, static_nt
    )
    cg_diff = (static_out.float() - eager_check.float()).abs().max().item()
    assert cg_diff == 0.0, f"CUDAGraph replay diff={cg_diff} != 0.0"
    print(f"  PASS CUDAGraph capture & replay B={B} P={P} diff_vs_eager={cg_diff:.6f}")


def test_vllm_backend_end_to_end() -> None:
    print("[Test 3/3] S4XKVAttentionBackend registration + Prefill -> Seal -> Decode loop")
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        resolve_obj_by_qualname,
    )

    enum_entry = S4XKVAttentionBackend.register()
    assert enum_entry == AttentionBackendEnum.S4X_KV_V1
    resolved = resolve_obj_by_qualname(enum_entry.get_path())
    assert resolved is S4XKVAttentionBackend
    assert S4XKVAttentionBackend.block_size == 64
    assert S4XKVAttentionBackend.get_supported_head_sizes() == [64, 128, 256, 512]
    assert S4XKVAttentionBackend.get_supported_kernel_block_sizes() == [64]
    print(f"  PASS registry: {enum_entry.name} -> {resolved.__qualname__} (block_size=64)")

    torch.manual_seed(999)
    B, H_q, H_kv, D = 2, 32, 8, 128
    dtype = torch.bfloat16
    scale = 1.0 / math.sqrt(D)
    sink_size = 4
    window_size = 128
    prefill_len = sink_size + 2 * 64 + window_size  # 260 tokens -> 2 sealed pages + 132 tail

    impl = S4XKVAttentionImpl(
        num_heads=H_q,
        head_size=D,
        scale=scale,
        num_kv_heads=H_kv,
        kv_cache_dtype="auto",
    )
    pool = S4XKVPool.allocate(num_pages=32, num_kv_heads=H_kv, head_dim=D, device="cuda")

    max_pages = 16
    max_tail = sink_size + window_size + 64 + 8  # headroom for sealing transition
    meta = S4XKVMetadata(
        is_prefill=True,
        block_tables=torch.zeros((B, max_pages), dtype=torch.int32, device="cuda"),
        num_sealed_pages=torch.zeros((B,), dtype=torch.int32, device="cuda"),
        k_tail=torch.zeros((B, max_tail, H_kv, D), dtype=dtype, device="cuda"),
        v_tail=torch.zeros((B, max_tail, H_kv, D), dtype=dtype, device="cuda"),
        num_tail_tokens=torch.zeros((B,), dtype=torch.int32, device="cuda"),
        sink_size=sink_size,
        window_size=window_size,
        v_skip_unrot=0,
        kv_pool=pool,
    )

    # Prefill step
    q_pre = torch.randn((B, prefill_len, H_q, D), dtype=dtype, device="cuda") * 0.5
    k_pre = torch.randn((B, prefill_len, H_kv, D), dtype=dtype, device="cuda") * 0.7
    v_pre = torch.randn((B, prefill_len, H_kv, D), dtype=dtype, device="cuda") * 0.7
    out_pre = torch.empty_like(q_pre)

    impl.forward(None, q_pre, k_pre, v_pre, pool, meta, out_pre)

    # Verify prefill output vs exact SDPA
    k_exp = k_pre.transpose(1, 2).repeat_interleave(H_q // H_kv, dim=1)
    v_exp = v_pre.transpose(1, 2).repeat_interleave(H_q // H_kv, dim=1)
    ref_pre = F.scaled_dot_product_attention(
        q_pre.transpose(1, 2), k_exp, v_exp, is_causal=True, scale=scale
    ).transpose(1, 2)
    pre_err = (out_pre.float() - ref_pre.float()).abs().max().item()
    assert pre_err < 1e-3, f"Prefill error {pre_err}"
    assert meta.num_sealed_pages.tolist() == [2, 2], f"Expected 2 sealed pages, got {meta.num_sealed_pages.tolist()}"
    assert meta.num_tail_tokens.tolist() == [132, 132], f"Expected 132 tail tokens, got {meta.num_tail_tokens.tolist()}"
    print(f"  PASS prefill T={prefill_len}: sealed_pages=2, tail_tokens=132, sdpa_err={pre_err:.6f}")

    # Autoregressive decode loop across 70 steps (triggers online mid-decode page-64 seal at step 64!)
    meta.is_prefill = False
    k_hist = k_pre.clone()
    v_hist = v_pre.clone()
    worst_ref_err = 0.0
    min_cos_vs_bf16 = 1.0

    for step in range(70):
        q_dec = torch.randn((B, H_q, D), dtype=dtype, device="cuda") * 0.5
        k_dec = torch.randn((B, H_kv, D), dtype=dtype, device="cuda") * 0.7
        v_dec = torch.randn((B, H_kv, D), dtype=dtype, device="cuda") * 0.7
        out_dec = torch.empty_like(q_dec)

        impl.forward(None, q_dec, k_dec, v_dec, pool, meta, out_dec)

        k_hist = torch.cat((k_hist, k_dec.unsqueeze(1)), dim=1)
        v_hist = torch.cat((v_hist, v_dec.unsqueeze(1)), dim=1)

        # Verify against exact FP64 S4X-KV oracle at key checkpoints (0, 62, 63, 64, 69)
        if step in (0, 62, 63, 64, 69):
            ref_s4x = ref_paged_decode_fp64(
                q_dec, pool, meta.block_tables, meta.num_sealed_pages,
                meta.k_tail, meta.v_tail, meta.num_tail_tokens, scale, 0
            )
            err = (out_dec.float() - ref_s4x.float()).abs().max().item()
            worst_ref_err = max(worst_ref_err, err)
            assert err < 2e-3, f"Decode step {step} err={err} >= 2e-3"

            # Also check cosine similarity vs lossless full BF16 attention
            k_full = k_hist.transpose(1, 2).repeat_interleave(H_q // H_kv, dim=1)
            v_full = v_hist.transpose(1, 2).repeat_interleave(H_q // H_kv, dim=1)
            ref_bf16 = F.scaled_dot_product_attention(
                q_dec.unsqueeze(2), k_full, v_full, is_causal=False, scale=scale
            ).squeeze(2)
            cos = F.cosine_similarity(out_dec.float().flatten(), ref_bf16.float().flatten(), dim=0).item()
            min_cos_vs_bf16 = min(min_cos_vs_bf16, cos)

    assert meta.num_sealed_pages.tolist() == [3, 3], f"Expected 3 sealed pages after 70 steps, got {meta.num_sealed_pages.tolist()}"
    assert meta.num_tail_tokens.tolist() == [138, 138], f"Expected 138 tail tokens after 70 steps, got {meta.num_tail_tokens.tolist()}"
    print(
        f"  PASS 70-step autoregressive decode (online seal 2->3 pages, tail=138): "
        f"max_err_vs_s4x_ref={worst_ref_err:.6f}, min_cos_vs_bf16={min_cos_vs_bf16:.5f}"
    )


def main() -> int:
    s4x_kv_vllm.load_ops(build_if_missing=True)
    test_custom_ops_accuracy()
    test_torch_compile_and_cudagraph()
    test_vllm_backend_end_to_end()
    print("\nALL vLLM S4X-KV v1 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
