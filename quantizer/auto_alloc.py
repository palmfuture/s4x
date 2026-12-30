#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
S4X-RPQ v1.1 Target-Size & Noise-Injection Auto-Allocation Solver.

Allocates per-tensor bitrates exclusively across the 4 normative S4X-RPQ v1.1 profiles
(rpq_2p5, rpq_3p0, rpq_3p5, rpq_4p0) with zero runtime or kernel changes:
  1. Parses human-readable --target-size budgets (e.g. "12.77GiB", "14GB", "13076MiB").
  2. Computes exact per-tensor packed byte footprints (q_data + s_row_eff) for 2D dense
     linear weights [N, K] and 3D packed MoE expert weights [E, N, K].
  3. Provides a zero-profiling simple baseline ("dense trunk rpq_4p0 + routed experts
     at uniform/adjacent rate matching target size").
  4. Provides an exact Multiple-Choice Knapsack DP solver that minimizes predicted
     total KL degradation from per-tensor antithetic noise-injection sensitivity profiles
     subject to sum(bytes) <= target_bytes.
  5. Evaluates the >=10% real-KL gate comparing auto-alloc against the simple baseline
     at equal file size.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from .s4x_trellis_encoder import PROFILES, STRIP_COLS, STRIP_ROWS, get_profile
except ImportError:
    from s4x_trellis_encoder import PROFILES, STRIP_COLS, STRIP_ROWS, get_profile  # type: ignore

NORMATIVE_RATES: Tuple[str, ...] = ("rpq_2p5", "rpq_3p0", "rpq_3p5", "rpq_4p0")
INT8_PER_ROW_RATE: str = "int8_per_row"
ALL_ALLOCATION_RATES: Tuple[str, ...] = NORMATIVE_RATES + (INT8_PER_ROW_RATE,)


def validate_allocation_rate(rate: str) -> str:
    """Validate that a rate is either a normative S4X-RPQ v1.1 profile or 'int8_per_row'."""
    r = str(rate)
    if r == INT8_PER_ROW_RATE:
        return r
    get_profile(r)
    return r

# Calibrated Gaussian codebook SQNR (dB, n_starts=2) for noise-injection sigma calibration.
# Empirically measured via s4x_v1p1_fast_encode_strips on N(0, 1) blocks (192x1024, n_starts=2).
DEFAULT_GAUSS_SQNR_DB: Dict[str, float] = {
    "rpq_2p5": 14.4190,
    "rpq_3p0": 17.5440,
    "rpq_3p5": 20.3670,
    "rpq_4p0": 23.5502,
}

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$")
_UNIT_MULTIPLIERS: Dict[str, int] = {
    "": 1,
    "b": 1,
    "kb": 1000,
    "mb": 1000 ** 2,
    "gb": 1000 ** 3,
    "tb": 1000 ** 4,
    "kib": 1024,
    "mib": 1024 ** 2,
    "gib": 1024 ** 3,
    "tib": 1024 ** 4,
    "k": 1024,
    "m": 1024 ** 2,
    "g": 1024 ** 3,
    "t": 1024 ** 4,
}


def parse_target_size(spec: str) -> int:
    """Parse a human-readable size string (e.g. '12.77GiB', '14GB', '13076MiB') into bytes."""
    if isinstance(spec, (int, float)):
        val = int(spec)
        if val <= 0:
            raise ValueError(f"target size must be positive, got {spec!r}")
        return val
    m = _SIZE_RE.match(str(spec))
    if not m:
        raise ValueError(
            f"Invalid --target-size {spec!r}. Examples: '12.77GiB', '14GB', '13076MiB', '13711687680'."
        )
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _UNIT_MULTIPLIERS:
        raise ValueError(f"Unsupported size unit {m.group(2)!r} in {spec!r}")
    out = int(round(num * _UNIT_MULTIPLIERS[unit]))
    if out <= 0:
        raise ValueError(f"target size must be positive, got {spec!r}")
    return out


def format_gib(nbytes: int) -> str:
    return f"{nbytes / (1024 ** 3):.3f} GiB"


def noise_sigma_for_sqnr_db(sqnr_db: float) -> float:
    """Return isotropic Gaussian noise std relative to signal RMS for a given SQNR (dB)."""
    return 10.0 ** (-float(sqnr_db) / 20.0)


def classify_tensor_role(name: str) -> str:
    """Classify a quantizable weight name as 'routed_expert' or 'dense_trunk'."""
    low = name.lower()
    if (
        ".experts." in low
        or ".block_sparse_moe.experts" in low
        or ".routed_experts." in low
        or low.endswith(".experts.gate_up_proj")
        or low.endswith(".experts.down_proj")
        or low.endswith(".experts.w1")
        or low.endswith(".experts.w2")
    ):
        return "routed_expert"
    return "dense_trunk"


def extract_layer_index(name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    if m:
        return int(m.group(1))
    m = re.search(r"(?:^|\.)h\.(\d+)\.", name)
    if m:
        return int(m.group(1))
    return None


def tensor_quant_bytes(shape: Sequence[int], profile: str, include_s_row: bool = True) -> int:
    """Exact S4X-RPQ v1.1 or int8_per_row byte footprint for 2D [N,K] or 3D [E,N,K]."""
    if len(shape) == 2:
        e, n, k = 1, int(shape[0]), int(shape[1])
    elif len(shape) == 3:
        e, n, k = int(shape[0]), int(shape[1]), int(shape[2])
    else:
        raise ValueError(f"Expected 2D [N,K] or 3D [E,N,K] shape, got {tuple(shape)}")
    if str(profile) == INT8_PER_ROW_RATE:
        w_bytes = e * n * k
        s_bytes = (e * n * 4) if include_s_row else 0
        return w_bytes + s_bytes
    prof = get_profile(profile)
    if n % STRIP_ROWS != 0 or k % STRIP_COLS != 0:
        raise ValueError(
            f"Shape {tuple(shape)} not aligned to ({STRIP_ROWS}x{STRIP_COLS}) S4X strips"
        )
    q_bytes = e * (n // STRIP_ROWS) * (k // STRIP_COLS) * prof.strip_bytes
    s_bytes = (e * n * 4) if include_s_row else 0
    return q_bytes + s_bytes


@dataclass
class TensorAllocationItem:
    """One quantizable tensor (2D linear or 3D expert group) for bit-allocation solving."""

    name: str
    shape: Tuple[int, ...]
    role: str = ""
    layer_idx: Optional[int] = None
    locked_profile: Optional[str] = None
    loss_by_rate: Dict[str, float] = field(default_factory=dict)
    bytes_by_rate: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.shape = tuple(int(d) for d in self.shape)
        if not self.role:
            self.role = classify_tensor_role(self.name)
        if self.layer_idx is None:
            self.layer_idx = extract_layer_index(self.name)
        if not self.bytes_by_rate:
            n_dim, k_dim = int(self.shape[-2]), int(self.shape[-1])
            bmap: Dict[str, int] = {}
            if n_dim % STRIP_ROWS == 0 and k_dim % STRIP_COLS == 0:
                for r in NORMATIVE_RATES:
                    bmap[r] = tensor_quant_bytes(self.shape, r, include_s_row=True)
            bmap[INT8_PER_ROW_RATE] = tensor_quant_bytes(
                self.shape, INT8_PER_ROW_RATE, include_s_row=True
            )
            self.bytes_by_rate = bmap

    def allowed_rates(self) -> Tuple[str, ...]:
        if self.locked_profile is not None:
            validate_allocation_rate(self.locked_profile)
            return (self.locked_profile,)
        return NORMATIVE_RATES


def _monotone_losses(item: TensorAllocationItem) -> Dict[str, float]:
    """Ensure predicted loss is finite and non-increasing with higher bitrate."""
    rates = item.allowed_rates()
    raw = [max(0.0, float(item.loss_by_rate.get(r, 0.0))) for r in rates]
    # Walk from highest rate down to lowest rate: lower bitrate cannot have lower loss
    for i in range(len(raw) - 2, -1, -1):
        if raw[i] < raw[i + 1]:
            raw[i] = raw[i + 1]
    return dict(zip(rates, raw))


def build_simple_allocation(
    items: Sequence[TensorAllocationItem],
    target_quant_bytes: int,
    dense_profile: str = "rpq_4p0",
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """
    Zero-profiling simple baseline:
      - Keeps dense_trunk at dense_profile (default rpq_4p0) whenever budget permits.
      - Sets routed_experts uniformly at the highest normative rate that fits, then
        elevates remaining budget to the next rate (down_proj & boundary layers first)
        to match target_quant_bytes tightly.
      - For dense-only models (no routed_experts), applies the same uniform + boundary-first
        adjacent-rate rule across all layers.
    """
    get_profile(dense_profile)
    alloc: Dict[str, str] = {}
    dense_items = [it for it in items if it.role != "routed_expert" and it.locked_profile is None]
    expert_items = [it for it in items if it.role == "routed_expert" and it.locked_profile is None]
    locked_items = [it for it in items if it.locked_profile is not None]

    for it in locked_items:
        alloc[it.name] = str(it.locked_profile)

    locked_bytes = sum(it.bytes_by_rate[alloc[it.name]] for it in locked_items)
    rem_budget = target_quant_bytes - locked_bytes

    def _fill_group(group: List[TensorAllocationItem], budget: int) -> int:
        if not group:
            return 0
        # Start at rpq_2p5 (minimum)
        for it in group:
            alloc[it.name] = NORMATIVE_RATES[0]
        used = sum(it.bytes_by_rate[alloc[it.name]] for it in group)
        if used >= budget:
            return used

        # Determine boundary priority: outer layers first, down_proj/o_proj/out_proj first
        layer_ids = [it.layer_idx for it in group if it.layer_idx is not None]
        max_l = max(layer_ids) if layer_ids else 0

        def _prio(it: TensorAllocationItem) -> Tuple[int, int, str]:
            leaf = it.name.rsplit(".", 1)[-1]
            is_down = 0 if leaf in ("down_proj", "w2", "o_proj", "out_proj") else 1
            li = it.layer_idx if it.layer_idx is not None else (max_l // 2)
            edge_dist = min(li, max(max_l - li, 0))
            return (is_down, edge_dist, it.name)

        ordered = sorted(group, key=_prio)
        for step_idx in range(len(NORMATIVE_RATES) - 1):
            r_cur = NORMATIVE_RATES[step_idx]
            r_nxt = NORMATIVE_RATES[step_idx + 1]
            full_step_delta = sum(
                it.bytes_by_rate[r_nxt] - it.bytes_by_rate[r_cur] for it in group
            )
            if used + full_step_delta <= budget:
                for it in group:
                    alloc[it.name] = r_nxt
                used += full_step_delta
            else:
                for it in ordered:
                    delta = it.bytes_by_rate[r_nxt] - it.bytes_by_rate[r_cur]
                    if used + delta <= budget:
                        alloc[it.name] = r_nxt
                        used += delta
                break
        return used

    if expert_items:
        dense_at_target = sum(it.bytes_by_rate[dense_profile] for it in dense_items)
        experts_min = sum(it.bytes_by_rate[NORMATIVE_RATES[0]] for it in expert_items)
        if dense_at_target + experts_min <= rem_budget:
            for it in dense_items:
                alloc[it.name] = dense_profile
            _fill_group(expert_items, rem_budget - dense_at_target)
        else:
            # Extreme budget below dense@4.0 + experts@2.5: put experts at 2.5 and fit dense
            for it in expert_items:
                alloc[it.name] = NORMATIVE_RATES[0]
            _fill_group(dense_items, max(0, rem_budget - experts_min))
    else:
        _fill_group(dense_items, rem_budget)

    total_bytes = sum(it.bytes_by_rate[alloc[it.name]] for it in items)
    rate_counts: Dict[str, int] = {}
    for r in alloc.values():
        rate_counts[r] = rate_counts.get(r, 0) + 1
    meta = {
        "strategy": "simple",
        "target_quant_bytes": int(target_quant_bytes),
        "allocated_quant_bytes": int(total_bytes),
        "rate_counts": rate_counts,
    }
    return alloc, meta


def build_aplus_allocation(
    items: Sequence[TensorAllocationItem],
    target_quant_bytes: int,
    dense_profile: str = INT8_PER_ROW_RATE,
    protect_boundary_layers: bool = False,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """
    S4X Standard (A+) allocator (updated with int8_per_row preservation for critical tensors):
      - Locks critical ``dense_trunk`` + shared_expert + MTP tensors in MoE models at
        ``dense_profile`` (default ``int8_per_row``, ~43+ dB SQNR with zero trellis loss;
        pass ``dense_profile="rpq_4p0"`` for pure-trellis mode) whenever budget permits,
        falling back cleanly to ``rpq_4p0`` if budget cannot fit ``int8_per_row + experts@2.5``.
      - For dense-only models, optionally preserves boundary layers (first/last layer) at
        ``int8_per_row`` when ``protect_boundary_layers=True`` (or respects per-item
        ``locked_profile="int8_per_row"``).
      - Selects the highest feasible uniform expert/layer floor tier in
        ``{rpq_2p5, rpq_3p0, rpq_3p5, rpq_4p0}`` and upgrades ONLY to the single
        adjacent ``+0.5 bpw`` tier (never mixes ``rpq_2p5`` with ``rpq_3p5`` or ``rpq_4p0``).
      - Upgrades ``down_proj`` / ``w2`` / ``o_proj`` tensors first, ranked by
        ``Δloss / Δbytes`` when per-tensor sensitivity (``loss_by_rate``) is supplied,
        falling back to boundary-layer order.
    """
    validate_allocation_rate(dense_profile)
    alloc: Dict[str, str] = {}
    dense_items = [it for it in items if it.role != "routed_expert" and it.locked_profile is None]
    expert_items = [it for it in items if it.role == "routed_expert" and it.locked_profile is None]
    locked_items = [it for it in items if it.locked_profile is not None]

    for it in locked_items:
        alloc[it.name] = str(it.locked_profile)

    locked_bytes = sum(it.bytes_by_rate[alloc[it.name]] for it in locked_items)
    rem_budget = target_quant_bytes - locked_bytes

    def _fill_adjacent_monotonic(group: List[TensorAllocationItem], budget: int) -> Tuple[int, str, Optional[str]]:
        if not group:
            return 0, NORMATIVE_RATES[-1], None

        # Pick highest feasible uniform floor tier
        floor_idx = 0
        for idx, r in enumerate(NORMATIVE_RATES):
            tier_b = sum(it.bytes_by_rate[r] for it in group)
            if tier_b <= budget:
                floor_idx = idx
            else:
                break

        floor_rate = NORMATIVE_RATES[floor_idx]
        for it in group:
            alloc[it.name] = floor_rate
        used = sum(it.bytes_by_rate[floor_rate] for it in group)

        if floor_idx == len(NORMATIVE_RATES) - 1 or used >= budget:
            return used, floor_rate, None

        ceil_rate = NORMATIVE_RATES[floor_idx + 1]
        layer_ids = [it.layer_idx for it in group if it.layer_idx is not None]
        max_l = max(layer_ids) if layer_ids else 0

        def _aplus_priority(it: TensorAllocationItem) -> Tuple[int, float, int, str]:
            leaf = it.name.rsplit(".", 1)[-1]
            is_down = 0 if leaf in ("down_proj", "w2", "o_proj", "out_proj") else 1
            # Negative gain so highest Δloss/Δbytes sorts first when sensitivity is available
            gain_neg = 0.0
            if it.loss_by_rate:
                losses = _monotone_losses(it)
                dl = max(0.0, losses[floor_rate] - losses[ceil_rate])
                db = max(1, it.bytes_by_rate[ceil_rate] - it.bytes_by_rate[floor_rate])
                gain_neg = -(dl / float(db))
            li = it.layer_idx if it.layer_idx is not None else (max_l // 2)
            edge_dist = min(li, max(max_l - li, 0))
            return (is_down, gain_neg, edge_dist, it.name)

        upgraded_any = False
        for it in sorted(group, key=_aplus_priority):
            delta = it.bytes_by_rate[ceil_rate] - it.bytes_by_rate[floor_rate]
            if used + delta <= budget:
                alloc[it.name] = ceil_rate
                used += delta
                upgraded_any = True

        return used, floor_rate, (ceil_rate if upgraded_any else None)

    effective_dense_profile = dense_profile
    floor_tier: str = dense_profile
    ceil_tier: Optional[str] = None
    if expert_items:
        experts_min = sum(it.bytes_by_rate[NORMATIVE_RATES[0]] for it in expert_items)
        dense_at_target = sum(it.bytes_by_rate[dense_profile] for it in dense_items)
        if dense_at_target + experts_min <= rem_budget:
            for it in dense_items:
                alloc[it.name] = dense_profile
            _, floor_tier, ceil_tier = _fill_adjacent_monotonic(expert_items, rem_budget - dense_at_target)
        elif dense_profile == INT8_PER_ROW_RATE:
            # Graceful fallback to rpq_4p0 dense trunk if budget is too tight for int8_per_row
            dense_at_4p0 = sum(it.bytes_by_rate["rpq_4p0"] for it in dense_items)
            if dense_at_4p0 + experts_min <= rem_budget:
                effective_dense_profile = "rpq_4p0"
                for it in dense_items:
                    alloc[it.name] = "rpq_4p0"
                _, floor_tier, ceil_tier = _fill_adjacent_monotonic(expert_items, rem_budget - dense_at_4p0)
            else:
                effective_dense_profile = "fallback_adjacent"
                for it in expert_items:
                    alloc[it.name] = NORMATIVE_RATES[0]
                _, floor_tier, ceil_tier = _fill_adjacent_monotonic(dense_items, max(0, rem_budget - experts_min))
        else:
            effective_dense_profile = "fallback_adjacent"
            for it in expert_items:
                alloc[it.name] = NORMATIVE_RATES[0]
            _, floor_tier, ceil_tier = _fill_adjacent_monotonic(dense_items, max(0, rem_budget - experts_min))
    else:
        # Dense-only model: optionally protect boundary layers (first & last) with int8_per_row
        body_items = dense_items
        if protect_boundary_layers and dense_items:
            lids = [it.layer_idx for it in dense_items if it.layer_idx is not None]
            if len(set(lids)) >= 3:
                min_l, max_l = min(lids), max(lids)
                boundary = [it for it in dense_items if it.layer_idx in (min_l, max_l)]
                interior = [it for it in dense_items if it.layer_idx not in (min_l, max_l)]
                bnd_i8 = sum(it.bytes_by_rate[INT8_PER_ROW_RATE] for it in boundary)
                int_min = sum(it.bytes_by_rate[NORMATIVE_RATES[0]] for it in interior)
                if bnd_i8 + int_min <= rem_budget:
                    for it in boundary:
                        alloc[it.name] = INT8_PER_ROW_RATE
                    rem_budget -= bnd_i8
                    body_items = interior
        _, floor_tier, ceil_tier = _fill_adjacent_monotonic(body_items, rem_budget)

    total_bytes = sum(it.bytes_by_rate[alloc[it.name]] for it in items)
    rate_counts: Dict[str, int] = {}
    for r in alloc.values():
        rate_counts[r] = rate_counts.get(r, 0) + 1
    meta = {
        "strategy": "s4x_standard_aplus",
        "format": "s4x-standard-a-plus-v1p1",
        "dense_profile": effective_dense_profile,
        "requested_dense_profile": dense_profile,
        "adjacent_tiers": [floor_tier] + ([ceil_tier] if ceil_tier else []),
        "target_quant_bytes": int(target_quant_bytes),
        "allocated_quant_bytes": int(total_bytes),
        "rate_counts": rate_counts,
    }
    return alloc, meta


def solve_knapsack_allocation(
    items: Sequence[TensorAllocationItem],
    target_quant_bytes: int,
    max_dp_units: int = 20_000,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """
    Exact Multiple-Choice Knapsack DP minimizing sum_i loss_i(r_i)
    subject to sum_i bytes_i(r_i) <= target_quant_bytes.

    Uses exact GCD byte units when total discrete capacity <= max_dp_units
    (exact global optimum in <5 ms for standard Transformers/MoE models),
    and falls back to scaled DP + exact residual greedy polish otherwise.
    """
    if not items:
        return {}, {
            "strategy": "auto_knapsack",
            "exact_dp": True,
            "target_quant_bytes": int(target_quant_bytes),
            "allocated_quant_bytes": 0,
            "predicted_loss": 0.0,
            "rate_counts": {},
        }

    # Build per-item options relative to each item's minimum allowed rate
    base_bytes = 0
    options_list: List[List[Tuple[str, int, float]]] = []
    all_deltas: List[int] = []
    max_extra = 0

    for it in items:
        rates = it.allowed_rates()
        losses = _monotone_losses(it)
        b0 = it.bytes_by_rate[rates[0]]
        base_bytes += b0
        opts: List[Tuple[str, int, float]] = []
        for r in rates:
            db = it.bytes_by_rate[r] - b0
            opts.append((r, db, losses[r]))
            if db > 0:
                all_deltas.append(db)
        options_list.append(opts)
        max_extra += max(db for _, db, _ in opts)

    extra_budget = target_quant_bytes - base_bytes
    if extra_budget <= 0:
        alloc = {it.name: opts[0][0] for it, opts in zip(items, options_list)}
        pred_loss = sum(opts[0][2] for opts in options_list)
        total_b = sum(it.bytes_by_rate[alloc[it.name]] for it in items)
        return alloc, _knapsack_meta(
            target_quant_bytes, total_b, pred_loss, alloc, exact_dp=True, clamped="min"
        )

    if extra_budget >= max_extra:
        alloc = {it.name: opts[-1][0] for it, opts in zip(items, options_list)}
        pred_loss = sum(opts[-1][2] for opts in options_list)
        total_b = sum(it.bytes_by_rate[alloc[it.name]] for it in items)
        return alloc, _knapsack_meta(
            target_quant_bytes, total_b, pred_loss, alloc, exact_dp=True, clamped="max"
        )

    # Determine discrete byte unit (exact GCD when small enough)
    unit = 0
    for d in all_deltas:
        unit = math.gcd(unit, d)
    if unit <= 0:
        unit = 1
    cap_units = extra_budget // unit
    exact_dp = cap_units <= max_dp_units
    if not exact_dp:
        # Coarsen unit so DP stays fast, rounding item costs UP to guarantee feasibility
        unit = max(1, (extra_budget + max_dp_units - 1) // max_dp_units)
        cap_units = extra_budget // unit

    n_items = len(items)
    inf = float("inf")
    dp = [inf] * (cap_units + 1)
    dp[0] = 0.0
    choice_table: List[List[int]] = []

    for opts in options_list:
        scaled_opts = [
            (idx, (db // unit) if exact_dp else ((db + unit - 1) // unit), loss)
            for idx, (_, db, loss) in enumerate(opts)
        ]
        new_dp = [inf] * (cap_units + 1)
        chosen = [-1] * (cap_units + 1)
        for u in range(cap_units + 1):
            cur = dp[u]
            if cur == inf:
                continue
            for opt_idx, du, loss in scaled_opts:
                nu = u + du
                if nu <= cap_units:
                    cand = cur + loss
                    if cand < new_dp[nu]:
                        new_dp[nu] = cand
                        chosen[nu] = opt_idx
        dp = new_dp
        choice_table.append(chosen)

    # Pick lowest loss among all feasible budgets <= cap_units (tie-break: smaller bytes)
    best_u = min(range(cap_units + 1), key=lambda u: (dp[u], u))
    picked_idx = [0] * n_items
    u = best_u
    for i in range(n_items - 1, -1, -1):
        opt_idx = choice_table[i][u]
        if opt_idx < 0:
            opt_idx = 0
        picked_idx[i] = opt_idx
        db = options_list[i][opt_idx][1]
        du = (db // unit) if exact_dp else ((db + unit - 1) // unit)
        u -= du

    alloc = {
        items[i].name: options_list[i][picked_idx[i]][0]
        for i in range(n_items)
    }

    # If scaled DP was used, greedily spend any residual real bytes by best Δloss/Δbytes
    if not exact_dp:
        used_b = sum(it.bytes_by_rate[alloc[it.name]] for it in items)
        while True:
            best_gain = -1.0
            best_move: Optional[Tuple[int, int, int]] = None
            for i, it in enumerate(items):
                opts = options_list[i]
                cur_idx = picked_idx[i]
                cur_b = it.bytes_by_rate[opts[cur_idx][0]]
                cur_l = opts[cur_idx][2]
                for nxt_idx in range(cur_idx + 1, len(opts)):
                    nxt_b = it.bytes_by_rate[opts[nxt_idx][0]]
                    db = nxt_b - cur_b
                    if db <= 0 or used_b + db > target_quant_bytes:
                        continue
                    gain = (cur_l - opts[nxt_idx][2]) / float(db)
                    if gain > best_gain:
                        best_gain = gain
                        best_move = (i, nxt_idx, db)
            if best_move is None or best_gain <= 0.0:
                break
            i, nxt_idx, db = best_move
            picked_idx[i] = nxt_idx
            alloc[items[i].name] = options_list[i][nxt_idx][0]
            used_b += db

    total_b = sum(it.bytes_by_rate[alloc[it.name]] for it in items)
    pred_loss = sum(options_list[i][picked_idx[i]][2] for i in range(n_items))
    return alloc, _knapsack_meta(
        target_quant_bytes, total_b, pred_loss, alloc, exact_dp=exact_dp, clamped=None
    )


def _knapsack_meta(
    target_quant_bytes: int,
    allocated_quant_bytes: int,
    predicted_loss: float,
    alloc: Mapping[str, str],
    exact_dp: bool,
    clamped: Optional[str],
) -> Dict[str, Any]:
    rate_counts: Dict[str, int] = {}
    for r in alloc.values():
        rate_counts[r] = rate_counts.get(r, 0) + 1
    return {
        "strategy": "auto_knapsack",
        "exact_dp": bool(exact_dp),
        "clamped": clamped,
        "target_quant_bytes": int(target_quant_bytes),
        "allocated_quant_bytes": int(allocated_quant_bytes),
        "predicted_loss": round(float(predicted_loss), 8),
        "rate_counts": rate_counts,
    }


def evaluate_auto_vs_simple_gate(
    kl_simple: float,
    kl_auto: float,
    min_gain_pct: float = 10.0,
) -> Dict[str, Any]:
    """
    Locked engineering gate:
      Auto-alloc becomes the default ONLY if it reduces real end-to-end KL by >= min_gain_pct
      compared to the zero-profiling simple heuristic at equal checkpoint size.
    """
    if kl_simple <= 0.0:
        raise ValueError(f"kl_simple must be > 0, got {kl_simple}")
    gain_pct = 100.0 * (float(kl_simple) - float(kl_auto)) / float(kl_simple)
    passed = gain_pct >= float(min_gain_pct)
    return {
        "kl_simple": float(kl_simple),
        "kl_auto": float(kl_auto),
        "kl_delta": float(kl_auto) - float(kl_simple),
        "relative_kl_reduction_pct": round(gain_pct, 4),
        "min_gain_pct": float(min_gain_pct),
        "auto_beats_gate": bool(passed),
        "recommended_default": "auto" if passed else "simple",
    }


def save_allocation_plan(
    out_path: str | Path,
    allocation: Mapping[str, str],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "format": "s4x-allocation-plan-v1",
        "normative_rates": list(NORMATIVE_RATES),
        "allocation": dict(allocation),
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def load_allocation_plan(path: str | Path) -> Tuple[Dict[str, str], Dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    alloc = data.get("allocation", data)
    if not isinstance(alloc, dict):
        raise ValueError(f"Invalid allocation plan JSON at {path}")
    validated: Dict[str, str] = {}
    for k, v in alloc.items():
        validate_allocation_rate(str(v))
        validated[str(k)] = str(v)
    meta = data.get("metadata", {}) if isinstance(data, dict) else {}
    return validated, dict(meta)
