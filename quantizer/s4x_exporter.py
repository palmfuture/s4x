#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
S4X-RPQ v1.1 256 B-Aligned Safetensors Exporter, Manifest Builder & Per-Row INT8 Embedding Quantizer.

Strictly implements the checkpoint layout in spec/FORMAT.md:
  - Every real tensor's physical byte offset in the .safetensors file satisfies:
      (8 + header_len + data_offsets[0]) % alignment_bytes == 0  (default alignment_bytes = 256)
  - Uses trailing JSON whitespace padding on the header + contiguous __s4x_align_pad_<i> U8
    padding tensors between unaligned-length tensors so standard safetensors readers and
    zero-copy mmap C++/Rust/Python loaders both work seamlessly.
  - Accepts torch.Tensor, numpy.ndarray, or pure-Python RawTensor descriptors (zero mandatory
    external dependencies).
"""

from __future__ import annotations

import array
from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

try:
    from safetensors import safe_open  # type: ignore
except ImportError:
    safe_open = None  # type: ignore

try:
    from .s4x_trellis_encoder import (
        PROFILES,
        RHT_SEEDS,
        ProfileSpec,
        get_profile,
        table_sha256,
    )
except ImportError:
    from s4x_trellis_encoder import (  # type: ignore
        PROFILES,
        RHT_SEEDS,
        ProfileSpec,
        get_profile,
        table_sha256,
    )


# ==============================================================================
# 1. Safetensors Dtype Tables & Lightweight RawTensor Descriptor
# ==============================================================================

ST_DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class RawTensor:
    """Backend-neutral safetensors tensor buffer (works without PyTorch or NumPy)."""
    data: bytes
    dtype: str
    shape: Tuple[int, ...]

    def __post_init__(self) -> None:
        if self.dtype not in ST_DTYPE_BYTES:
            raise ValueError(f"Unsupported safetensors dtype: {self.dtype}")
        expected = self.nbytes_expected()
        if len(self.data) != expected:
            raise ValueError(
                f"RawTensor byte length mismatch: got {len(self.data)}, expected {expected} "
                f"for shape={self.shape} dtype={self.dtype}"
            )

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def element_size(self) -> int:
        return ST_DTYPE_BYTES[self.dtype]

    def nbytes_expected(self) -> int:
        return self.numel() * self.element_size()

    @property
    def nbytes(self) -> int:
        return len(self.data)

    @classmethod
    def from_f32_list(cls, values: Sequence[float], shape: Tuple[int, ...]) -> "RawTensor":
        arr = array.array("f", (float(v) for v in values))
        return cls(data=arr.tobytes(), dtype="F32", shape=tuple(int(d) for d in shape))

    @classmethod
    def from_i8_list(cls, values: Sequence[int], shape: Tuple[int, ...]) -> "RawTensor":
        arr = array.array("b", (int(v) for v in values))
        return cls(data=arr.tobytes(), dtype="I8", shape=tuple(int(d) for d in shape))

    @classmethod
    def from_u8_bytes(cls, data: bytes, shape: Tuple[int, ...]) -> "RawTensor":
        return cls(data=bytes(data), dtype="U8", shape=tuple(int(d) for d in shape))


def _torch_dtype_to_st(dtype: Any) -> str:
    mapping = {
        torch.bool: "BOOL",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float64: "F64",
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported torch dtype for safetensors: {dtype}")
    return mapping[dtype]


def _numpy_dtype_to_st(dtype: Any) -> str:
    dt = np.dtype(dtype)
    mapping = {
        np.dtype("bool"): "BOOL",
        np.dtype("uint8"): "U8",
        np.dtype("int8"): "I8",
        np.dtype("int16"): "I16",
        np.dtype("uint16"): "U16",
        np.dtype("int32"): "I32",
        np.dtype("uint32"): "U32",
        np.dtype("int64"): "I64",
        np.dtype("uint64"): "U64",
        np.dtype("float16"): "F16",
        np.dtype("float32"): "F32",
        np.dtype("float64"): "F64",
    }
    if dt not in mapping:
        raise ValueError(f"Unsupported numpy dtype for safetensors: {dt}")
    return mapping[dt]


def _inspect_tensor(t: Any) -> Tuple[str, List[int], int]:
    """Return (safetensors_dtype, shape_list, nbytes) without copying."""
    if isinstance(t, RawTensor):
        return t.dtype, list(t.shape), t.nbytes
    if torch is not None and isinstance(t, torch.Tensor):
        return _torch_dtype_to_st(t.dtype), list(t.shape), int(t.numel() * t.element_size())
    if np is not None and isinstance(t, np.ndarray):
        return _numpy_dtype_to_st(t.dtype), list(t.shape), int(t.nbytes)
    raise TypeError(f"Unsupported tensor object type: {type(t).__name__}")


def _write_tensor_bytes(f: Any, t: Any, chunk_bytes: int = 16 * 1024 * 1024) -> None:
    """Stream tensor payload directly to file handle in chunks without full-tensor RAM copies."""
    if isinstance(t, RawTensor):
        f.write(t.data)
        return
    if torch is not None and isinstance(t, torch.Tensor):
        tc = t.detach().cpu().contiguous()
        if tc.numel() == 0:
            return
        u8 = tc.reshape(-1).view(torch.uint8)
        n = int(u8.numel())
        if np is not None:
            mv = memoryview(u8.numpy()).cast("B")
            for off in range(0, n, chunk_bytes):
                f.write(mv[off : off + chunk_bytes])
        else:
            f.write(bytes(u8.tolist()))
        return
    f.write(_tensor_to_bytes(t))


def _tensor_to_bytes(t: Any) -> bytes:
    """Serialize tensor payload in little-endian row-major raw bytes."""
    if isinstance(t, RawTensor):
        return t.data
    if torch is not None and isinstance(t, torch.Tensor):
        tc = t.detach().cpu().contiguous()
        if tc.numel() == 0:
            return b""
        # Reshape to 1-D before uint8 view so 0-D scalars (e.g. BF16 layer scalars) serialize cleanly.
        return tc.reshape(-1).view(torch.uint8).numpy().tobytes()
    if np is not None and isinstance(t, np.ndarray):
        arr = np.ascontiguousarray(t)
        if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "=" and struct.pack("@H", 1) != b"\x01\x00"):
            arr = arr.byteswap().newbyteorder("<")
        return arr.tobytes()
    raise TypeError(f"Unsupported tensor object type: {type(t).__name__}")


# ==============================================================================
# 2. Pure-Python FP16/BF16 Decoding Helpers (for Dependency-Free Streaming CLI)
# ==============================================================================

def _bf16_bytes_to_f32_list(data: bytes) -> List[float]:
    n = len(data) // 2
    u16s = struct.unpack(f"<{n}H", data)
    u32s = [(v << 16) for v in u16s]
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *u32s)))


def _f16_bytes_to_f32_list(data: bytes) -> List[float]:
    n = len(data) // 2
    return list(struct.unpack(f"<{n}e", data))


def raw_tensor_to_f32_2d(rt: RawTensor) -> List[List[float]]:
    """Decode a 2D RawTensor (F32, F16, BF16) into a 2D Python float list."""
    if len(rt.shape) != 2:
        raise ValueError(f"Expected 2D tensor, got shape {rt.shape}")
    rows, cols = rt.shape
    if rt.dtype == "F32":
        flat = list(struct.unpack(f"<{rows * cols}f", rt.data))
    elif rt.dtype == "BF16":
        flat = _bf16_bytes_to_f32_list(rt.data)
    elif rt.dtype == "F16":
        flat = _f16_bytes_to_f32_list(rt.data)
    elif rt.dtype == "F64":
        flat = [float(v) for v in struct.unpack(f"<{rows * cols}d", rt.data)]
    else:
        raise ValueError(f"Cannot decode dtype {rt.dtype} as float32 matrix")
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


# ==============================================================================
# 3. 256 B-Aligned Safetensors Writer, Sharder, Reader & Strict Verifier
# ==============================================================================

def write_aligned_safetensors(
    tensors: Dict[str, Any],
    out_path: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
    align_bytes: int = 256,
) -> Dict[str, Any]:
    """
    Write a valid .safetensors file with strict `align_bytes` (default 256 B) physical alignment:
      - (8 + header_len) % align_bytes == 0 (via trailing ASCII space padding on JSON header)
      - Every real tensor satisfies data_offsets[0] % align_bytes == 0 AND
        (8 + header_len + data_offsets[0]) % align_bytes == 0.
      - Any tensor whose byte size is not a multiple of align_bytes is placed after aligned-size
        tensors and followed (when another tensor follows) by a contiguous `__s4x_align_pad_<i>`
        U8 zero tensor so safetensors' contiguous-offset invariant and 256 B alignment both hold.
    """
    if align_bytes <= 0 or (align_bytes & (align_bytes - 1)) != 0:
        raise ValueError(f"align_bytes must be a positive power of two, got {align_bytes}")

    out_path = Path(out_path)
    aligned_keys: List[str] = []
    unaligned_keys: List[str] = []
    meta_cache: Dict[str, Tuple[str, List[int], int]] = {}

    for k, t in tensors.items():
        if k == "__metadata__" or k.startswith("__s4x_align_pad_"):
            raise ValueError(f"Reserved tensor key not allowed in input: {k!r}")
        st_dt, shape, nb = _inspect_tensor(t)
        meta_cache[k] = (st_dt, shape, nb)
        if nb % align_bytes == 0:
            aligned_keys.append(k)
        else:
            unaligned_keys.append(k)

    aligned_keys.sort()
    unaligned_keys.sort()

    ordered_items: List[Tuple[str, Any, str, List[int], int, int]] = []
    cur_off = 0
    pad_idx = 0
    all_keys = aligned_keys + unaligned_keys

    for idx, k in enumerate(all_keys):
        t = tensors[k]
        st_dt, shape, nb = meta_cache[k]
        assert cur_off % align_bytes == 0, f"Alignment invariant violated at {k}: {cur_off}"
        ordered_items.append((k, t, st_dt, shape, cur_off, cur_off + nb))
        cur_off += nb
        rem = cur_off % align_bytes
        if rem != 0 and idx + 1 < len(all_keys):
            pad_len = align_bytes - rem
            pad_t = RawTensor(data=b"\x00" * pad_len, dtype="U8", shape=(pad_len,))
            ordered_items.append((f"__s4x_align_pad_{pad_idx}", pad_t, "U8", [pad_len], cur_off, cur_off + pad_len))
            pad_idx += 1
            cur_off += pad_len

    header_obj: "OrderedDict[str, Any]" = OrderedDict()
    if metadata:
        header_obj["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    for k, _, st_dt, shape, s_off, e_off in ordered_items:
        header_obj[k] = {
            "dtype": st_dt,
            "shape": shape,
            "data_offsets": [s_off, e_off],
        }

    hdr_bytes = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    total_hdr = 8 + len(hdr_bytes)
    pad_hdr = (align_bytes - (total_hdr % align_bytes)) % align_bytes
    if pad_hdr:
        hdr_bytes = hdr_bytes + (b" " * pad_hdr)
    assert (8 + len(hdr_bytes)) % align_bytes == 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, t, _, _, _, _ in ordered_items:
            _write_tensor_bytes(f, t)

    return verify_aligned_safetensors(out_path, align_bytes=align_bytes)


def verify_aligned_safetensors(path: Union[str, Path], align_bytes: int = 256) -> Dict[str, Any]:
    """
    Strictly verify safetensors structure, contiguous byte offsets, and `align_bytes` physical
    offset alignment for every real tensor. Uses HuggingFace `safetensors.safe_open` as an
    additional check when installed.
    """
    path = Path(path)
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{path.name}: file too small ({file_size} B)")

    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if 8 + hdr_len > file_size:
            raise ValueError(f"{path.name}: invalid header length {hdr_len} > file size {file_size}")
        hdr_raw = f.read(hdr_len)

    base_off = 8 + hdr_len
    if base_off % align_bytes != 0:
        raise AssertionError(f"{path.name}: base_off={base_off} is not {align_bytes} B aligned")

    hdr = json.loads(hdr_raw.decode("utf-8"))
    payload_len = file_size - base_off

    spans: List[Tuple[int, int, str]] = []
    n_real = 0
    n_pad = 0
    tensor_offsets: Dict[str, int] = {}

    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        dtype = info["dtype"]
        shape = info["shape"]
        if dtype not in ST_DTYPE_BYTES:
            raise AssertionError(f"{path.name}: unknown dtype {dtype!r} for {k}")
        expected_len = ST_DTYPE_BYTES[dtype]
        for d in shape:
            expected_len *= int(d)
        if end - start != expected_len:
            raise AssertionError(
                f"{path.name}: tensor {k} span [{start}, {end}) != expected {expected_len} B"
            )
        spans.append((start, end, k))

        if k.startswith("__s4x_align_pad_"):
            n_pad += 1
            continue
        if start % align_bytes != 0 or (base_off + start) % align_bytes != 0:
            raise AssertionError(
                f"{path.name}: tensor {k} offset start={start} abs={base_off + start} not {align_bytes} B aligned"
            )
        tensor_offsets[k] = base_off + start
        n_real += 1

    # Verify contiguous, non-overlapping coverage of the exact payload
    spans.sort(key=lambda x: (x[0], x[1]))
    cursor = 0
    for start, end, k in spans:
        if start != cursor:
            raise AssertionError(f"{path.name}: gap or overlap before {k}: expected {cursor}, got {start}")
        cursor = end
    if cursor != payload_len:
        raise AssertionError(f"{path.name}: payload end {cursor} != file payload size {payload_len}")

    if safe_open is not None:
        fw = "pt" if torch is not None else "numpy"
        with safe_open(str(path), framework=fw) as sf:
            keys = list(sf.keys())
            if len(keys) != n_real + n_pad:
                raise AssertionError(f"{path.name}: safe_open key count mismatch")

    return {
        "file": path.name,
        "size_bytes": file_size,
        "header_len": hdr_len,
        "base_offset": base_off,
        "n_tensors": n_real,
        "n_align_pads": n_pad,
        "abs_offsets": tensor_offsets,
    }


def read_safetensors_file(
    path: Union[str, Path],
    include_pads: bool = False,
) -> Tuple[Dict[str, RawTensor], Dict[str, str]]:
    """Pure-Python safetensors reader returning (tensors_dict, metadata_dict)."""
    path = Path(path)
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base_off = 8 + hdr_len
        metadata = dict(hdr.get("__metadata__", {}))
        out: Dict[str, RawTensor] = {}
        for k, info in hdr.items():
            if k == "__metadata__":
                continue
            if not include_pads and k.startswith("__s4x_align_pad_"):
                continue
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            f.seek(base_off + start)
            raw = f.read(end - start)
            out[k] = RawTensor(data=raw, dtype=info["dtype"], shape=tuple(int(d) for d in info["shape"]))
    return out, metadata


def write_sharded_aligned_safetensors(
    tensors: Dict[str, Any],
    out_dir: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
    max_shard_bytes: int = 4_600_000_000,
    align_bytes: int = 256,
) -> Tuple[List[Dict[str, Any]], int]:
    """Shard tensors into <= max_shard_bytes 256 B-aligned .safetensors files (+ index if >1 shard)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes = {k: _inspect_tensor(t)[2] for k, t in tensors.items()}
    aligned_keys = sorted(k for k, nb in sizes.items() if nb % align_bytes == 0)
    unaligned_keys = sorted(k for k, nb in sizes.items() if nb % align_bytes != 0)

    shards: List[Dict[str, Any]] = []
    cur: Dict[str, Any] = {}
    cur_bytes = 0
    for k in aligned_keys + unaligned_keys:
        nb = sizes[k]
        if cur and (cur_bytes + nb) > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = tensors[k]
        cur_bytes += nb
    if cur:
        shards.append(cur)

    total_size = sum(sizes.values())
    weight_map: Dict[str, str] = {}
    shard_infos: List[Dict[str, Any]] = []

    if len(shards) <= 1:
        p = out_dir / "model.safetensors"
        info = write_aligned_safetensors(shards[0] if shards else {}, p, metadata=metadata, align_bytes=align_bytes)
        shard_infos.append(info)
        for k in (shards[0] if shards else {}):
            weight_map[k] = p.name
    else:
        n_sh = len(shards)
        for idx, sh in enumerate(shards, 1):
            fname = f"model-{idx:05d}-of-{n_sh:05d}.safetensors"
            p = out_dir / fname
            info = write_aligned_safetensors(sh, p, metadata=metadata, align_bytes=align_bytes)
            shard_infos.append(info)
            for k in sh:
                weight_map[k] = fname
        idx_json = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(idx_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    return shard_infos, total_size


# ==============================================================================
# 4. Per-Row Symmetric INT8 Embedding / LM-Head Quantizer
# ==============================================================================

def quantize_per_row_symmetric_int8(w: Any) -> Tuple[Any, Any, Any]:
    """
    Quantize a 2D embedding / lm_head weight matrix [V, D] to per-row symmetric INT8:
      scale_f32[r] = max(max_c |W[r, c]| / 127.0, 1e-8)
      weight_i8[r, c] = clamp(round(W[r, c] / scale_f32[r]), -127, 127)

    Returns (weight_i8, scale_f32, dequantized_w) matching the input backend type
    (torch.Tensor, numpy.ndarray, RawTensor, or 2D Python list).
    """
    if torch is not None and isinstance(w, torch.Tensor):
        wf = w.detach().cpu().to(torch.float32)
        scale = (wf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).contiguous()
        q = torch.clamp(torch.round(wf / scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8).contiguous()
        deq = (q.to(torch.float32) * scale.unsqueeze(-1)).to(w.dtype)
        return q, scale, deq

    if np is not None and isinstance(w, np.ndarray):
        wf = w.astype(np.float32, copy=False)
        scale = np.maximum(np.max(np.abs(wf), axis=-1) / np.float32(127.0), np.float32(1e-8)).astype(np.float32)
        q = np.clip(np.rint(wf / scale[:, None]), -127.0, 127.0).astype(np.int8)
        deq = (q.astype(np.float32) * scale[:, None]).astype(w.dtype)
        return np.ascontiguousarray(q), np.ascontiguousarray(scale), deq

    is_raw = isinstance(w, RawTensor)
    mat = raw_tensor_to_f32_2d(w) if is_raw else w
    rows = len(mat)
    cols = len(mat[0]) if rows > 0 else 0
    scales: List[float] = []
    q_flat = array.array("b")
    deq_rows: List[List[float]] = []

    for r in range(rows):
        row = mat[r]
        amax = 0.0
        for v in row:
            av = abs(float(v))
            if av > amax:
                amax = av
        sc = max(amax / 127.0, 1e-8)
        sc_f32 = struct.unpack("<f", struct.pack("<f", sc))[0]
        scales.append(sc_f32)
        deq_row: List[float] = []
        for v in row:
            qv = int(round(float(v) / sc_f32))
            if qv > 127:
                qv = 127
            elif qv < -127:
                qv = -127
            q_flat.append(qv)
            deq_row.append(float(qv) * sc_f32)
        deq_rows.append(deq_row)

    if is_raw:
        q_rt = RawTensor(data=q_flat.tobytes(), dtype="I8", shape=(rows, cols))
        s_rt = RawTensor.from_f32_list(scales, (rows,))
        return q_rt, s_rt, deq_rows

    q_rows = [list(q_flat[r * cols : (r + 1) * cols]) for r in range(rows)]
    return q_rows, scales, deq_rows


# ==============================================================================
# 5. Normative s4x_manifest.json & config.json Generators
# ==============================================================================

def infer_tp_axis(layer_name: str) -> str:
    """Infer tensor-parallel sharding axis ('row' for output/down projections, 'col' otherwise)."""
    leaf = layer_name.rsplit(".", 1)[-1]
    if leaf in ("o_proj", "down_proj", "out_proj", "c_proj", "wo", "w2", "dense"):
        return "row"
    return "col"


def build_layer_manifest_entry(
    layer_name: str,
    shape: Sequence[int],
    profile: Union[str, ProfileSpec],
    tp_axis: Optional[str] = None,
) -> Dict[str, Any]:
    axis = tp_axis if tp_axis is not None else infer_tp_axis(layer_name)
    shape_list = [int(d) for d in shape]
    if str(profile) == "int8_per_row":
        entry: Dict[str, Any] = {
            "shape": shape_list,
            "profile": "int8_per_row",
            "dtype": "int8_per_row",
            "tp_axis": axis,
        }
        if len(shape_list) == 3:
            entry["num_experts"] = shape_list[0]
        return entry
    prof = get_profile(profile)
    entry = {
        "shape": shape_list,
        "profile": prof.name,
        "target": "s8",
        "v_dim": prof.v_dim,
        "k_c": prof.k_c,
        "f_bits": prof.f_bits,
        "n_bins": prof.n_bins,
        "strip_bytes": prof.strip_bytes,
        "tp_axis": axis,
    }
    if len(shape_list) == 3:
        entry["num_experts"] = shape_list[0]
    return entry


def build_manifest(
    layers: Dict[str, Dict[str, Any]],
    profile: Union[str, ProfileSpec] = "rpq_3p0",
    source_model: Optional[str] = None,
    act_mode: str = "a8_b128",
    embed_dtype: str = "int8_per_row",
    dense_dtype: Optional[str] = None,
    alignment_bytes: int = 256,
    extra: Optional[Dict[str, Any]] = None,
) -> "OrderedDict[str, Any]":
    """Build a normative s4x_manifest.json dictionary strictly matching spec/FORMAT.md."""
    prof = get_profile(profile)
    manifest: "OrderedDict[str, Any]" = OrderedDict([
        ("format", "s4x-rpq-v1.1"),
        ("format_version", "s4x-rpq-v1.1"),
        ("version", "1.1.0"),
        ("alignment_bytes", int(alignment_bytes)),
        ("v_dim", prof.v_dim),
        ("l_bits", 14),
        ("hash", "h1_1mul"),
        ("hash_constants", ["0x6A09E667", "0x3C6EF373", "0xA54FF53B"]),
        ("strip_rows", 16),
        ("strip_cols", 64),
        ("layout", "NT_KT_STRIP"),
        ("profile", prof.name),
        ("bpw", prof.bpw),
        ("k_c", prof.k_c),
        ("f_bits", prof.f_bits),
        ("n_bins", prof.n_bins),
        ("strip_bytes", prof.strip_bytes),
        ("act_mode", act_mode),
        ("embed_dtype", embed_dtype),
        ("rotation", {
            "type": "two_sided_rht",
            "prng": "xorshift32",
            "block_size": 128,
            "fallback_block_size": 64,
            "seeds": dict(RHT_SEEDS),
        }),
        ("tables", {
            "s8_256_sha256": table_sha256(256),
            "s8_1024_sha256": table_sha256(1024),
        }),
        ("layers", layers),
    ])
    if dense_dtype is not None:
        manifest["dense_dtype"] = str(dense_dtype)
    if source_model is not None:
        manifest["source_model"] = str(source_model)
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(manifest: Dict[str, Any], out_path: Union[str, Path]) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def update_config_json(
    src_config_path: Union[str, Path],
    dst_config_path: Union[str, Path],
    profile: Union[str, ProfileSpec],
    act_mode: str = "a8_b128",
    embed_dtype: str = "int8_per_row",
    dense_dtype: Optional[str] = None,
    manifest_file: str = "s4x_manifest.json",
) -> Dict[str, Any]:
    """Read source config.json, inject S4X-RPQ quantization_config, and write destination config.json."""
    prof = get_profile(profile)
    src_p = Path(src_config_path)
    dst_p = Path(dst_config_path)
    cfg = json.loads(src_p.read_text(encoding="utf-8")) if src_p.exists() else {}
    qcfg: Dict[str, Any] = {
        "quant_method": "s4x_rpq",
        "format_version": "s4x-rpq-v1.1",
        "profile": prof.name,
        "bpw": prof.bpw,
        "n_bins": prof.n_bins,
        "rot_block": 128,
        "act_mode": act_mode,
        "embed_dtype": embed_dtype,
        "alignment_bytes": 256,
        "manifest_file": manifest_file,
    }
    if dense_dtype is not None:
        qcfg["dense_dtype"] = str(dense_dtype)
    cfg["quantization_config"] = qcfg
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    dst_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg
