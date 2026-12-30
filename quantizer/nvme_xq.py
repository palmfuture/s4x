#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
Low-Memory Primitives for S4X-RPQ v1.1 Quantization (Phase 1 & Phase 2):

  1. ``release_host_and_cuda_mem()``: Aggressive host (glibc malloc_trim) + CUDA cache reclamation.
  2. ``NVMeXQStore``: Double-buffered NVMe file-backed Sequential X_q store with Linux
     ``posix_fadvise(POSIX_FADV_DONTNEED)`` so arbitrarily large calibration activations
     (e.g. 3.3 GiB for 30B VLMs or 20 GiB for DeepSeek-V4.1) consume ~0 GiB resident RAM.
  3. ``DiskStreamingHFModel``: Instantiates ANY HuggingFace Dense/MoE/VLM model on ``meta``
     device (0 B weights in RAM), indexes ``.safetensors`` shards from headers only, and
     streams one module/layer at a time into RAM and back to ``meta`` when done.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import struct
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore

try:
    from safetensors import safe_open  # type: ignore
except ImportError:  # pragma: no cover
    safe_open = None  # type: ignore


_LIBC: Any = None


def release_host_and_cuda_mem(device: Any = None) -> None:
    """Reclaim Python objects, CUDA cached blocks, and Linux glibc heap arenas."""
    global _LIBC
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:
        pass


def advise_file_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    """Hint Linux kernel to drop OS page cache for a finished NVMe streaming region."""
    try:
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, int(offset), int(length), os.POSIX_FADV_DONTNEED)
    except Exception:
        pass


def get_process_mem_gib() -> Tuple[float, float, float]:
    """Return ``(rss_gib, avail_gib, cuda_peak_gib)`` for live telemetry."""
    rss_gib = 0.0
    avail_gib = 0.0
    cuda_peak_gib = 0.0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_gib = int(line.split()[1]) / (1024.0 * 1024.0)
                break
    except Exception:
        pass
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                avail_gib = int(line.split()[1]) / (1024.0 * 1024.0)
                break
    except Exception:
        pass
    if torch is not None and torch.cuda.is_available():
        try:
            n_gpu = torch.cuda.device_count()
            cuda_peak_gib = max(
                float(torch.cuda.max_memory_allocated(i)) / float(1024 ** 3)
                for i in range(max(1, n_gpu))
            )
        except Exception:
            pass
    return rss_gib, avail_gib, cuda_peak_gib


def _dtype_to_name(dt: Any) -> str:
    return str(dt).replace("torch.", "")


def _name_to_dtype(name: str) -> Any:
    if torch is None:
        raise RuntimeError("PyTorch is required")
    return getattr(torch, str(name).replace("torch.", ""))


# ==============================================================================
# 1. Double-Buffered NVMe-Backed Sequential X_q Store (0 GiB Resident RAM)
# ==============================================================================

class NVMeXQStore:
    """
    Stores Sequential ``X_q`` calibration batches directly in a flat raw binary file on disk
    instead of holding a list of tensors in CPU RAM.

    Double-buffering:
      - Pass 1 reads batches sequentially via ``get_batch(i)`` from the active file.
      - Pass 2 writes updated batches sequentially via ``begin_next_layer()`` / ``put_next_batch(i, t)``
        and atomically commits via ``commit_next_layer()``, deleting the superseded file immediately.
      - Supports exact SHA-256 verification and instant resume without copying ``X_q`` into RAM.
    """

    def __init__(
        self,
        store_dir: Union[str, Path],
        *,
        batch_shapes: Optional[List[Tuple[int, ...]]] = None,
        dtype: Any = None,
        kw_batches: Optional[List[Dict[str, Any]]] = None,
        active_file: Optional[Path] = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("NVMeXQStore requires PyTorch")
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.batch_shapes: List[Tuple[int, ...]] = [tuple(int(d) for d in s) for s in (batch_shapes or [])]
        self.dtype = dtype if dtype is not None else torch.bfloat16
        self.elem_size = int(torch.empty((), dtype=self.dtype).element_size())
        self.kw_batches: List[Dict[str, Any]] = list(kw_batches or [])

        self._offsets: List[int] = []
        self._nbytes: List[int] = []
        self._recompute_offsets()

        self.active_path: Path = Path(active_file) if active_file is not None else (self.store_dir / "xq_stream_a.bin")
        self._staging_path: Optional[Path] = None
        self._staging_fh: Any = None
        self._staging_shapes: List[Tuple[int, ...]] = []
        self._staging_dtype: Any = self.dtype

    def _recompute_offsets(self) -> None:
        self._offsets = []
        self._nbytes = []
        cur = 0
        for shp in self.batch_shapes:
            nel = 1
            for d in shp:
                nel *= int(d)
            nb = nel * self.elem_size
            self._offsets.append(cur)
            self._nbytes.append(nb)
            cur += nb
        self.total_bytes = cur

    def __len__(self) -> int:
        return len(self.batch_shapes)

    @property
    def num_batches(self) -> int:
        return len(self.batch_shapes)

    def write_initial_from_iterator(
        self,
        batches_iter: Iterable[Tuple[Any, Dict[str, Any]]],
        dst_path: Optional[Path] = None,
    ) -> Path:
        """Stream-write initial Layer-0 captured ``(hidden_states, kwargs)`` batches to disk."""
        target = Path(dst_path) if dst_path is not None else (self.store_dir / "xq_L0000.bin")
        tmp = target.with_name(target.name + ".tmp")
        shapes: List[Tuple[int, ...]] = []
        kws: List[Dict[str, Any]] = []
        dt_used: Any = None

        with open(tmp, "wb") as f:
            for h_t, kw in batches_iter:
                hc = h_t.detach().to(device="cpu", dtype=self.dtype).contiguous()
                dt_used = hc.dtype
                shapes.append(tuple(int(d) for d in hc.shape))
                kws.append(kw)
                mv = memoryview(hc.reshape(-1).view(torch.uint8).numpy())
                f.write(mv)
            f.flush()
            advise_file_dontneed(f.fileno(), 0, 0)

        os.replace(str(tmp), str(target))
        if dt_used is not None:
            self.dtype = dt_used
            self.elem_size = int(torch.empty((), dtype=self.dtype).element_size())
        self.batch_shapes = shapes
        self.kw_batches = kws
        self._recompute_offsets()
        self.active_path = target
        return target

    def get_batch(self, idx: int) -> Any:
        """Read a single micro-batch tensor from NVMe into a fresh CPU tensor."""
        shp = self.batch_shapes[idx]
        off = self._offsets[idx]
        nb = self._nbytes[idx]
        out = torch.empty(shp, device="cpu", dtype=self.dtype)
        mv = memoryview(out.reshape(-1).view(torch.uint8).numpy())
        with open(self.active_path, "rb") as f:
            f.seek(off)
            got = 0
            while got < nb:
                n = f.readinto(mv[got:nb])
                if not n:
                    raise EOFError(f"Short read on NVMe X_q batch {idx} at {self.active_path}")
                got += n
            advise_file_dontneed(f.fileno(), off, nb)
        return out

    def open_read_fd(self) -> int:
        """Open a shared read-only OS file descriptor for lock-free concurrent ``pread_batch``."""
        return os.open(str(self.active_path), os.O_RDONLY)

    def pread_batch(self, fd: int, idx: int, *, pin_memory: bool = False, out_buf: Any = None) -> Any:
        """Lock-free thread-safe ``os.pread`` of batch ``idx`` into a reusable (or fresh) CPU tensor."""
        shp = self.batch_shapes[idx]
        off = self._offsets[idx]
        nb = self._nbytes[idx]
        if out_buf is not None and tuple(out_buf.shape) == shp and out_buf.dtype == self.dtype:
            out = out_buf
        else:
            out = torch.empty(shp, device="cpu", dtype=self.dtype, pin_memory=pin_memory)
        dst_u8 = out.reshape(-1).view(torch.uint8).numpy()
        mv = memoryview(dst_u8)
        got = 0
        while got < nb:
            chunk = os.pread(fd, nb - got, off + got)
            if not chunk:
                raise EOFError(f"Short pread on NVMe X_q batch {idx} at {self.active_path}")
            clen = len(chunk)
            mv[got : got + clen] = chunk
            got += clen
        advise_file_dontneed(fd, off, nb)
        return out

    def begin_next_layer_parallel(self, next_layer_idx: int) -> Tuple[Path, int]:
        """Pre-allocate staging file and return ``(dst_path, rw_fd)`` for concurrent ``pwrite_next_batch``."""
        dst = self.store_dir / f"xq_L{int(next_layer_idx):04d}.bin"
        tmp = dst.with_name(dst.name + ".tmp")
        self._staging_dst = dst
        self._staging_path = tmp
        self._staging_shapes = list(self.batch_shapes)
        self._staging_dtype = self.dtype
        self._staging_fh = None
        fd = os.open(str(tmp), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        os.ftruncate(fd, int(self.total_bytes))
        return dst, fd

    def pwrite_next_batch(self, fd: int, idx: int, tensor: Any) -> None:
        """Lock-free thread-safe ``os.pwrite`` of Pass-2 batch ``idx`` at its exact file offset."""
        tc = tensor.detach().to(device="cpu", dtype=self.dtype).contiguous()
        off = self._offsets[idx]
        expected_nb = self._nbytes[idx]
        raw = memoryview(tc.reshape(-1).view(torch.uint8).numpy())
        if len(raw) != expected_nb:
            raise ValueError(
                f"Parallel Pass-2 batch {idx} byte length mismatch: got {len(raw)}, expected {expected_nb}"
            )
        written = 0
        while written < expected_nb:
            n = os.pwrite(fd, raw[written:], off + written)
            if n <= 0:
                raise OSError(f"Short pwrite on NVMe X_q batch {idx}")
            written += n

    def commit_next_layer_parallel(
        self,
        fd: int,
        keep_all: bool = False,
        compute_sha256: bool = True,
    ) -> Tuple[Path, str, int]:
        """Close parallel Pass-2 fd, atomically promote to active, optionally hash from hot cache, and prune old files."""
        assert self._staging_path is not None
        os.close(fd)
        dst: Path = self._staging_dst
        os.replace(str(self._staging_path), str(dst))
        self._staging_path = None

        old_active = self.active_path
        self.active_path = dst
        self.batch_shapes = list(self._staging_shapes)
        self._recompute_offsets()

        digest = ""
        if compute_sha256:
            # Hash while file is still warm in OS buffer cache, then immediately advise DONTNEED
            h = hashlib.sha256()
            with open(dst, "rb") as f:
                while True:
                    buf = f.read(16 * 1024 * 1024)
                    if not buf:
                        break
                    h.update(buf)
                advise_file_dontneed(f.fileno(), 0, 0)
            digest = h.hexdigest()

        if not keep_all:
            for p in self.store_dir.glob("xq_L*.bin*"):
                if p.name != dst.name:
                    p.unlink(missing_ok=True)
            if old_active != dst and old_active.exists() and old_active.parent == self.store_dir:
                old_active.unlink(missing_ok=True)

        return dst, digest, int(self.total_bytes)

    @staticmethod
    def hash_file_and_drop_cache(path: Path) -> str:
        """Compute SHA-256 of an immutable X_q binary file and advise Linux to drop its page cache."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                buf = f.read(16 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
            advise_file_dontneed(f.fileno(), 0, 0)
        return h.hexdigest()

    def begin_next_layer(self, next_layer_idx: int) -> Path:
        """Open staging binary file for Pass 2 output batches entering ``next_layer_idx``."""
        dst = self.store_dir / f"xq_L{int(next_layer_idx):04d}.bin"
        tmp = dst.with_name(dst.name + ".tmp")
        self._staging_dst = dst
        self._staging_path = tmp
        self._staging_shapes = []
        self._staging_dtype = self.dtype
        self._staging_fh = open(tmp, "wb")
        return dst

    def put_next_batch(self, idx: int, tensor: Any) -> None:
        """Stream one Pass-2 output batch directly onto NVMe."""
        assert self._staging_fh is not None, "Call begin_next_layer() before put_next_batch()"
        assert idx == len(self._staging_shapes), f"Out-of-order batch write: got {idx}, expected {len(self._staging_shapes)}"
        tc = tensor.detach().to(device="cpu", dtype=self.dtype).contiguous()
        self._staging_shapes.append(tuple(int(d) for d in tc.shape))
        mv = memoryview(tc.reshape(-1).view(torch.uint8).numpy())
        pos = self._staging_fh.tell()
        self._staging_fh.write(mv)
        advise_file_dontneed(self._staging_fh.fileno(), pos, len(mv))

    def commit_next_layer(self, keep_all: bool = False) -> Tuple[Path, str, int]:
        """Atomically promote the Pass-2 staging file to active, compute SHA-256, and prune old files."""
        assert self._staging_fh is not None and self._staging_path is not None
        self._staging_fh.flush()
        advise_file_dontneed(self._staging_fh.fileno(), 0, 0)
        self._staging_fh.close()
        self._staging_fh = None

        dst: Path = self._staging_dst
        os.replace(str(self._staging_path), str(dst))
        self._staging_path = None

        old_active = self.active_path
        self.active_path = dst
        self.batch_shapes = list(self._staging_shapes)
        self._recompute_offsets()

        # Stream SHA-256 with fadvise
        h = hashlib.sha256()
        with open(dst, "rb") as f:
            while True:
                buf = f.read(8 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
            advise_file_dontneed(f.fileno(), 0, 0)
        digest = h.hexdigest()

        if not keep_all:
            for p in self.store_dir.glob("xq_L*.bin*"):
                if p.name != dst.name:
                    p.unlink(missing_ok=True)
            if old_active != dst and old_active.exists() and old_active.parent == self.store_dir:
                old_active.unlink(missing_ok=True)

        return dst, digest, int(self.total_bytes)

    def save_kw_meta(self, path: Optional[Path] = None) -> Path:
        dst = Path(path) if path is not None else (self.store_dir / "xq_kw_meta.pt")
        tmp = dst.with_name(dst.name + ".tmp")
        torch.save(
            {
                "batch_shapes": self.batch_shapes,
                "dtype": _dtype_to_name(self.dtype),
                "kw_batches": self.kw_batches,
            },
            str(tmp),
        )
        os.replace(str(tmp), str(dst))
        return dst

    @classmethod
    def load_existing(cls, store_dir: Union[str, Path], bin_file: Union[str, Path], kw_meta_file: Union[str, Path]) -> "NVMeXQStore":
        meta = torch.load(str(kw_meta_file), map_location="cpu", weights_only=False)
        dt = _name_to_dtype(meta["dtype"])
        store = cls(
            store_dir=store_dir,
            batch_shapes=meta["batch_shapes"],
            dtype=dt,
            kw_batches=meta["kw_batches"],
            active_file=Path(bin_file),
        )
        actual_size = store.active_path.stat().st_size
        if actual_size != store.total_bytes:
            raise ValueError(
                f"NVMe X_q binary size mismatch for {store.active_path}: "
                f"expected {store.total_bytes} B, got {actual_size} B"
            )
        return store


# ==============================================================================
# 2. Disk-Streaming HuggingFace Model Loader (meta Device + Per-Layer Safetensors)
# ==============================================================================

def _discover_safetensors_map(model_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Tuple[str, Tuple[int, ...], int]]]:
    """
    Scan safetensors headers ONLY (0 B weight RAM) to map every tensor key to its shard path
    and ``(dtype_str, shape, nbytes)``.
    """
    index_p = model_dir / "model.safetensors.index.json"
    st_files: List[Path] = []
    if index_p.exists():
        idx = json.loads(index_p.read_text(encoding="utf-8"))
        seen: set = set()
        for fname in idx.get("weight_map", {}).values():
            fp = model_dir / fname
            if fp not in seen:
                seen.add(fp)
                st_files.append(fp)
    else:
        single = model_dir / "model.safetensors"
        if single.exists():
            st_files = [single]
        else:
            st_files = sorted(model_dir.glob("*.safetensors"))

    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir} for disk-streaming mode")

    key_to_file: Dict[str, Path] = {}
    key_info: Dict[str, Tuple[str, Tuple[int, ...], int]] = {}
    for fp in st_files:
        with fp.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for k, info in hdr.items():
            if k == "__metadata__" or k.startswith("__s4x_align_pad_"):
                continue
            s_off, e_off = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            key_to_file[k] = fp
            key_info[k] = (str(info["dtype"]), tuple(int(d) for d in info["shape"]), e_off - s_off)
    return key_to_file, key_info


def _resolve_torch_dtype(torch_dtype_arg: str, config: Any) -> Any:
    if torch_dtype_arg == "bf16":
        return torch.bfloat16
    if torch_dtype_arg == "fp16":
        return torch.float16
    if torch_dtype_arg == "fp32":
        return torch.float32
    # "auto": inspect config.dtype / config.torch_dtype / text_config
    for obj in (config, getattr(config, "text_config", None)):
        if obj is None:
            continue
        for attr in ("dtype", "torch_dtype"):
            val = getattr(obj, attr, None)
            if isinstance(val, torch.dtype):
                return val
            if isinstance(val, str) and hasattr(torch, val):
                return getattr(torch, val)
    return torch.bfloat16


def _instantiate_empty_hf_model(
    model_dir: Path,
    torch_dtype_arg: str = "auto",
    trust_remote_code: bool = False,
) -> Tuple[Any, Any]:
    """
    Instantiate a HuggingFace Transformer/VLM skeleton on ``meta`` device (0 B weights in RAM),
    and materialize only tiny non-persistent positional/rotary buffers on CPU so layer forward
    matches standard ``from_pretrained()`` bit-for-bit.
    """
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM  # type: ignore

    try:
        from transformers import AutoModelForImageTextToText  # type: ignore
    except ImportError:
        AutoModelForImageTextToText = None  # type: ignore

    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=trust_remote_code)
    dt = _resolve_torch_dtype(torch_dtype_arg, cfg)

    candidates = [AutoModelForCausalLM]
    if AutoModelForImageTextToText is not None:
        candidates.append(AutoModelForImageTextToText)
    candidates.append(AutoModel)

    model = None
    last_err: Optional[Exception] = None
    with torch.device("meta"):
        for cls in candidates:
            try:
                try:
                    model = cls.from_config(cfg, dtype=dt, trust_remote_code=trust_remote_code)
                except TypeError:
                    model = cls.from_config(cfg, torch_dtype=dt, trust_remote_code=trust_remote_code)
                break
            except Exception as exc:
                last_err = exc
                continue
    if model is None:
        raise RuntimeError(f"Failed to instantiate meta skeleton for {model_dir}: {last_err}")

    # Materialize rotary_emb modules on CPU by re-instantiating them with real CPU buffers
    # (their inv_freq / attention_scaling are computed in __init__ and never stored in safetensors)
    _rebuild_rotary_modules_on_cpu(model, cfg)
    model.eval()
    return model, dt


def _rebuild_rotary_modules_on_cpu(model: Any, root_cfg: Any) -> None:
    """Re-create any ``*rotary_emb*`` submodules on CPU so non-persistent ``inv_freq`` is exact."""
    targets: List[Tuple[str, Any, str, Any]] = []
    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        leaf = mod_name.rsplit(".", 1)[-1]
        if "rotary_emb" not in leaf:
            continue
        has_meta_buf = any(b.device.type == "meta" for b in mod.buffers())
        if not has_meta_buf:
            continue
        parent_name = mod_name.rsplit(".", 1)[0] if "." in mod_name else ""
        parent = model.get_submodule(parent_name) if parent_name else model
        targets.append((mod_name, parent, leaf, mod))

    for mod_name, parent, leaf, mod in targets:
        mod_cfg = getattr(mod, "config", None)
        if mod_cfg is None:
            if "vision" in mod_name and hasattr(root_cfg, "vision_config"):
                mod_cfg = root_cfg.vision_config
            elif hasattr(root_cfg, "text_config"):
                mod_cfg = root_cfg.text_config
            else:
                mod_cfg = root_cfg
        rebuilt = None
        for ctor_args in (
            dict(config=mod_cfg, device="cpu"),
            dict(config=mod_cfg),
        ):
            try:
                rebuilt = type(mod)(**ctor_args)
                break
            except TypeError:
                continue
            except Exception:
                continue
        if rebuilt is not None:
            rebuilt.to("cpu")
            setattr(parent, leaf, rebuilt)


class DiskStreamingHFModel:
    """
    Zero-bloat HuggingFace model container backed by ``.safetensors`` files on disk.

    Peak CPU RAM for weights stays bounded to a SINGLE transformer layer (~0.5-1.8 GiB)
    even for 30B-70B+ models.
    """

    def __init__(
        self,
        model_arg: str,
        *,
        torch_dtype: str = "auto",
        trust_remote_code: bool = False,
        hf_token: Optional[str] = None,
    ) -> None:
        if torch is None or safe_open is None:
            raise RuntimeError("DiskStreamingHFModel requires PyTorch and safetensors")
        p = Path(model_arg)
        if p.exists() and p.is_dir():
            self.model_dir = p
        else:
            from huggingface_hub import snapshot_download  # type: ignore

            self.model_dir = Path(snapshot_download(repo_id=model_arg, token=hf_token))

        self.key_to_file, self.key_info = _discover_safetensors_map(self.model_dir)
        self.model, self.default_dtype = _instantiate_empty_hf_model(
            self.model_dir,
            torch_dtype_arg=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        # Detect common tied-embedding alias (e.g. lm_head.weight <-> model.embed_tokens.weight)
        self._tied_embed_key: Optional[str] = None
        for cand in (
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "transformer.wte.weight",
        ):
            if cand in self.key_to_file:
                self._tied_embed_key = cand
                break

    def _lookup_key(self, full_name: str) -> Optional[str]:
        if full_name in self.key_to_file:
            return full_name
        # Handle tied lm_head if checkpoint omitted lm_head.weight
        if (full_name.endswith("lm_head.weight") or full_name.endswith("embed_out.weight")) and self._tied_embed_key:
            return self._tied_embed_key
        return None

    def _load_keys_from_disk(
        self,
        key_map: Dict[str, str],
        target_dtype: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Load ``{dest_name: checkpoint_key}`` grouped by shard file with OS page-cache eviction."""
        by_shard: Dict[Path, List[Tuple[str, str]]] = {}
        for dst_name, ckpt_key in key_map.items():
            fp = self.key_to_file[ckpt_key]
            by_shard.setdefault(fp, []).append((dst_name, ckpt_key))

        loaded: Dict[str, Any] = {}
        for fp, pairs in by_shard.items():
            with safe_open(str(fp), framework="pt", device="cpu") as sf:
                for dst_name, ckpt_key in pairs:
                    t = sf.get_tensor(ckpt_key).clone()
                    if target_dtype is not None and t.is_floating_point() and t.dtype != target_dtype:
                        t = t.to(dtype=target_dtype)
                    loaded[dst_name] = t
            # Advise kernel to drop shard pages from page cache so RAM stays flat on 32 GB hosts
            try:
                fd = os.open(str(fp), os.O_RDONLY)
                try:
                    advise_file_dontneed(fd, 0, 0)
                finally:
                    os.close(fd)
            except Exception:
                pass
        return loaded

    def materialize_submodule(
        self,
        submod: Any,
        prefix: str,
        *,
        device: Union[str, Any] = "cpu",
        dtype: Optional[Any] = None,
    ) -> None:
        """Load all parameters & persistent buffers of ``submod`` from disk into real tensors."""
        key_map: Dict[str, str] = {}
        param_targets: Dict[str, Tuple[Any, str, Any]] = {}
        buf_targets: Dict[str, Tuple[Any, str, Any]] = {}

        for rel_name, param in list(submod.named_parameters()):
            full_name = f"{prefix}.{rel_name}" if prefix else rel_name
            ckpt_key = self._lookup_key(full_name)
            parts = rel_name.rsplit(".", 1)
            owner = submod.get_submodule(parts[0]) if len(parts) == 2 else submod
            leaf = parts[-1]
            param_targets[rel_name] = (owner, leaf, param)
            if ckpt_key is not None:
                key_map[f"p:{rel_name}"] = ckpt_key

        for rel_name, buf in list(submod.named_buffers()):
            if buf is None:
                continue
            full_name = f"{prefix}.{rel_name}" if prefix else rel_name
            parts = rel_name.rsplit(".", 1)
            owner = submod.get_submodule(parts[0]) if len(parts) == 2 else submod
            leaf = parts[-1]
            buf_targets[rel_name] = (owner, leaf, buf)
            ckpt_key = self._lookup_key(full_name)
            if ckpt_key is not None:
                key_map[f"b:{rel_name}"] = ckpt_key

        loaded = self._load_keys_from_disk(key_map, target_dtype=dtype)

        for rel_name, (owner, leaf, old_param) in param_targets.items():
            lk = f"p:{rel_name}"
            if lk in loaded:
                t = loaded.pop(lk)
                if device != "cpu":
                    t = t.to(device=device)
                setattr(owner, leaf, nn.Parameter(t, requires_grad=False))
            elif old_param.device.type == "meta":
                t = torch.zeros(old_param.shape, dtype=(dtype or old_param.dtype), device=device)
                setattr(owner, leaf, nn.Parameter(t, requires_grad=False))

        for rel_name, (owner, leaf, old_buf) in buf_targets.items():
            lk = f"b:{rel_name}"
            if lk in loaded:
                t = loaded.pop(lk)
                if device != "cpu":
                    t = t.to(device=device)
                owner._buffers[leaf] = t
            elif old_buf.device.type == "meta":
                # Keep non-persistent rotary/mask buffers intact if already materialized; zero-fill otherwise
                owner._buffers[leaf] = torch.zeros(old_buf.shape, dtype=old_buf.dtype, device=device)

    def offload_submodule_to_meta(self, submod: Any, *, keep_rotary: bool = True) -> None:
        """Replace all parameters (and persistent buffers) of ``submod`` with 0-byte ``meta`` tensors."""
        for rel_name, param in list(submod.named_parameters()):
            if param.device.type == "meta":
                continue
            parts = rel_name.rsplit(".", 1)
            owner = submod.get_submodule(parts[0]) if len(parts) == 2 else submod
            leaf = parts[-1]
            meta_p = nn.Parameter(torch.empty(param.shape, dtype=param.dtype, device="meta"), requires_grad=False)
            setattr(owner, leaf, meta_p)
        for rel_name, buf in list(submod.named_buffers()):
            if buf is None or buf.device.type == "meta":
                continue
            if keep_rotary and "rotary_emb" in rel_name:
                continue
            parts = rel_name.rsplit(".", 1)
            owner = submod.get_submodule(parts[0]) if len(parts) == 2 else submod
            leaf = parts[-1]
            if leaf in getattr(owner, "_non_persistent_buffers_set", ()):
                continue
            owner._buffers[leaf] = torch.empty(buf.shape, dtype=buf.dtype, device="meta")
        release_host_and_cuda_mem()

    def materialize_matching_params(
        self,
        predicate: Any,
        *,
        device: Union[str, Any] = "cpu",
        dtype: Optional[Any] = None,
    ) -> List[str]:
        """Materialize only parameters matching ``predicate(full_param_name, param)``."""
        key_map: Dict[str, str] = {}
        targets: Dict[str, Tuple[Any, str, Any]] = {}
        for pname, param in list(self.model.named_parameters()):
            if not predicate(pname, param):
                continue
            parts = pname.rsplit(".", 1)
            owner = self.model.get_submodule(parts[0]) if len(parts) == 2 else self.model
            leaf = parts[-1]
            targets[pname] = (owner, leaf, param)
            ck = self._lookup_key(pname)
            if ck is not None:
                key_map[pname] = ck

        loaded = self._load_keys_from_disk(key_map, target_dtype=dtype)
        materialized: List[str] = []
        for pname, (owner, leaf, old_param) in targets.items():
            if pname in loaded:
                t = loaded.pop(pname)
                if device != "cpu":
                    t = t.to(device=device)
                setattr(owner, leaf, nn.Parameter(t, requires_grad=False))
                materialized.append(pname)
            elif old_param.device.type == "meta":
                t = torch.zeros(old_param.shape, dtype=(dtype or old_param.dtype), device=device)
                setattr(owner, leaf, nn.Parameter(t, requires_grad=False))
                materialized.append(pname)
        return materialized

    def offload_param_names_to_meta(self, param_names: Sequence[str]) -> None:
        for pname in param_names:
            parts = pname.rsplit(".", 1)
            owner = self.model.get_submodule(parts[0]) if len(parts) == 2 else self.model
            leaf = parts[-1]
            old_p = getattr(owner, leaf, None)
            if isinstance(old_p, nn.Parameter) and old_p.device.type != "meta":
                setattr(
                    owner,
                    leaf,
                    nn.Parameter(torch.empty(old_p.shape, dtype=old_p.dtype, device="meta"), requires_grad=False),
                )
        release_host_and_cuda_mem()

    def iter_non_layer_disk_tensors(
        self,
        layers_prefix: str,
        *,
        skip_names: Optional[set] = None,
        dtype: Optional[Any] = None,
    ) -> Iterable[Tuple[str, Any]]:
        """
        Stream non-layer tensors directly from ``.safetensors`` shards one shard at a time
        without ever loading the whole model into RAM.
        """
        skip = skip_names or set()
        lpref_dot = f"{layers_prefix}."
        by_shard: Dict[Path, List[str]] = {}
        for key, fp in sorted(self.key_to_file.items()):
            if key.startswith(lpref_dot) or key in skip:
                continue
            by_shard.setdefault(fp, []).append(key)

        for fp, keys in by_shard.items():
            with safe_open(str(fp), framework="pt", device="cpu") as sf:
                for k in keys:
                    t = sf.get_tensor(k).clone()
                    if dtype is not None and t.is_floating_point() and t.dtype != dtype:
                        t = t.to(dtype=dtype)
                    yield k, t
            try:
                fd = os.open(str(fp), os.O_RDONLY)
                try:
                    advise_file_dontneed(fd, 0, 0)
                finally:
                    os.close(fd)
            except Exception:
                pass
            release_host_and_cuda_mem()
