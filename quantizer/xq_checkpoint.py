#!/usr/bin/env python3
# Copyright 2026 S4X-RPQ Authors
# SPDX-License-Identifier: Apache-2.0
"""
Universal Crash-Safe Rolling X_q Checkpoint & Resume Manager for S4X-RPQ v1.1.

Designed to work across ALL layer-by-layer Sequential X_q quantization pipelines
(HuggingFace Dense LLMs, MoE models, ASR/Encoder models, and custom streaming scripts):

  - Atomic writes: every X_q state file and latest.json index is written to a ``.tmp``
    file and committed via ``os.replace()`` so an OOM kill, preemption, or Ctrl-C at any
    millisecond never corrupts the last good checkpoint.
  - Rolling 1-layer footprint (default): immediately after committing layer ``L+1``,
    deletes the superseded ``xq_L{L}.pt`` file so disk usage stays bounded to a single
    layer of activations regardless of model depth. Pass ``keep_all=True`` to retain
    every layer snapshot.
  - Integrity verification on resume: validates config fingerprint, SHA-256 of the X_q
    payload, and SHA-256 of every completed layer shard before skipping finished layers.
  - Automatic cleanup on completion: ``cleanup(keep_xq=False)`` removes the checkpoint
    directory once final checkpoint verification passes; ``--keep-xq`` retains it.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Mapping, Optional, Union

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


SCHEMA_VERSION = 1
DEFAULT_CKPT_SUBDIR = ".s4x_xq_ckpt"


def sha256_file(path: Union[str, Path], chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest of a file without loading it into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def compute_config_fingerprint(config: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for a quantization configuration."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


class XQCheckpointManager:
    """
    Manages crash-safe rolling Sequential X_q checkpoints on disk.

    Directory layout inside ``ckpt_dir``:
      - ``latest.json``            : Atomic pointer + metadata + per-layer shard SHA-256 map
      - ``xq_L{next_layer:04d}.pt``: Serialized X_q activations & cross-layer state for layer ``next_layer``
    """

    def __init__(
        self,
        ckpt_dir: Union[str, Path],
        keep_all: bool = False,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.keep_all = bool(keep_all)
        self.latest_path = self.ckpt_dir / "latest.json"

    def exists(self) -> bool:
        return self.latest_path.exists()

    def inspect(self) -> Optional[Dict[str, Any]]:
        """
        Inspect checkpoint metadata without requiring PyTorch or loading activation tensors.
        Returns None if no checkpoint exists yet.
        """
        if not self.latest_path.exists():
            return None
        try:
            info = json.loads(self.latest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"valid": False, "error": f"Failed to parse {self.latest_path}: {exc}"}

        xq_file = info.get("xq_file")
        xq_path = (self.ckpt_dir / xq_file) if xq_file else None
        xq_exists = bool(xq_path and xq_path.exists())
        info = dict(info)
        info["valid"] = xq_exists
        info["ckpt_dir"] = str(self.ckpt_dir)
        info["xq_exists"] = xq_exists
        if xq_exists and xq_path is not None:
            info["xq_disk_bytes"] = int(xq_path.stat().st_size)
        return info

    def save_layer_state(
        self,
        *,
        model_id: str,
        num_layers: int,
        next_layer_idx: int,
        config_fingerprint: str,
        xq_state: Dict[str, Any],
        completed_layers: Mapping[str, Any],
        layers_meta: Mapping[str, Any],
        embed_meta: Optional[Mapping[str, Any]] = None,
        extra_meta: Optional[Mapping[str, Any]] = None,
        layer_reports: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Atomically commit the X_q state entering ``next_layer_idx`` and prune older X_q files
        unless ``keep_all=True``.
        """
        if torch is None:
            raise RuntimeError("XQCheckpointManager.save_layer_state requires PyTorch")

        t0 = time.perf_counter()
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        xq_name = f"xq_L{int(next_layer_idx):04d}.pt"
        xq_tmp = self.ckpt_dir / f"{xq_name}.tmp"
        xq_dst = self.ckpt_dir / xq_name

        torch.save(xq_state, str(xq_tmp))
        os.replace(str(xq_tmp), str(xq_dst))

        xq_bytes = int(xq_dst.stat().st_size)
        xq_sha = sha256_file(xq_dst)

        meta_payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_id": str(model_id),
            "num_layers": int(num_layers),
            "next_layer_idx": int(next_layer_idx),
            "config_fingerprint": str(config_fingerprint),
            "xq_file": xq_name,
            "xq_bytes": xq_bytes,
            "xq_sha256": xq_sha,
            "keep_all": self.keep_all,
            "completed_layers": dict(completed_layers),
            "layers_meta": dict(layers_meta),
            "embed_meta": dict(embed_meta or {}),
            "extra_meta": dict(extra_meta or {}),
            "layer_reports": list(layer_reports or []),
            "updated_at_utc": _utc_now_iso(),
        }
        _atomic_write_json(self.latest_path, meta_payload)

        # Rolling cleanup: remove superseded X_q payloads after latest.json is committed
        removed = 0
        if not self.keep_all:
            for old in self.ckpt_dir.glob("xq_L*.pt*"):
                if old.name != xq_name:
                    old.unlink(missing_ok=True)
                    removed += 1

        elapsed = time.perf_counter() - t0
        return {
            "xq_file": xq_name,
            "xq_bytes": xq_bytes,
            "xq_sha256": xq_sha,
            "removed_old": removed,
            "elapsed_sec": round(elapsed, 3),
        }

    def save_external_xq_state(
        self,
        *,
        model_id: str,
        num_layers: int,
        next_layer_idx: int,
        config_fingerprint: str,
        xq_file: str,
        xq_bytes: int,
        xq_sha256: str,
        kw_meta_file: str,
        completed_layers: Mapping[str, Any],
        layers_meta: Mapping[str, Any],
        embed_meta: Optional[Mapping[str, Any]] = None,
        extra_meta: Optional[Mapping[str, Any]] = None,
        layer_reports: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Atomically commit metadata pointing to an already-written NVMe binary X_q file."""
        t0 = time.perf_counter()
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        meta_payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "xq_format": "nvme_bin",
            "model_id": str(model_id),
            "num_layers": int(num_layers),
            "next_layer_idx": int(next_layer_idx),
            "config_fingerprint": str(config_fingerprint),
            "xq_file": str(xq_file),
            "xq_bytes": int(xq_bytes),
            "xq_sha256": str(xq_sha256),
            "kw_meta_file": str(kw_meta_file),
            "keep_all": self.keep_all,
            "completed_layers": dict(completed_layers),
            "layers_meta": dict(layers_meta),
            "embed_meta": dict(embed_meta or {}),
            "extra_meta": dict(extra_meta or {}),
            "layer_reports": list(layer_reports or []),
            "updated_at_utc": _utc_now_iso(),
        }
        _atomic_write_json(self.latest_path, meta_payload)
        return {
            "xq_file": str(xq_file),
            "xq_bytes": int(xq_bytes),
            "xq_sha256": str(xq_sha256),
            "removed_old": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    def load_for_resume(
        self,
        *,
        expected_fingerprint: Optional[str] = None,
        force: bool = False,
        shards_dir: Optional[Union[str, Path]] = None,
        verify_sha256: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Load and strictly verify the latest rolling X_q checkpoint for resumption.

        Raises ``ValueError`` if a checkpoint exists but fails config-fingerprint or
        integrity validation (unless ``force=True`` for fingerprint mismatches).
        Returns ``None`` if no checkpoint exists yet.
        """
        if not self.latest_path.exists():
            return None
        if torch is None:
            raise RuntimeError("XQCheckpointManager.load_for_resume requires PyTorch")

        info = json.loads(self.latest_path.read_text(encoding="utf-8"))
        if int(info.get("schema_version", 0)) != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported X_q checkpoint schema_version={info.get('schema_version')} "
                f"(expected {SCHEMA_VERSION})"
            )

        if expected_fingerprint is not None:
            saved_fp = str(info.get("config_fingerprint", ""))
            if saved_fp != str(expected_fingerprint) and not force:
                raise ValueError(
                    "X_q checkpoint config mismatch: refusing to resume with different "
                    "quantization/calibration parameters. Pass --no-resume to start fresh "
                    "or --force-resume to override."
                )

        xq_name = str(info["xq_file"])
        xq_path = self.ckpt_dir / xq_name
        if not xq_path.exists():
            raise FileNotFoundError(f"X_q payload missing at {xq_path}")

        if verify_sha256 and info.get("xq_sha256"):
            actual_sha = sha256_file(xq_path)
            if actual_sha != info["xq_sha256"]:
                raise ValueError(
                    f"X_q payload SHA-256 mismatch for {xq_name}: "
                    f"expected {info['xq_sha256'][:16]}..., got {actual_sha[:16]}..."
                )

        completed = info.get("completed_layers", {})
        if shards_dir is not None:
            sdir = Path(shards_dir)
            next_lid = int(info["next_layer_idx"])
            for lid in range(next_lid):
                rec = completed.get(str(lid))
                if rec is None:
                    raise ValueError(
                        f"Completed layer record missing for layer {lid} (next_layer_idx={next_lid})"
                    )
                sp = sdir / str(rec["shard_file"])
                if not sp.exists():
                    raise FileNotFoundError(
                        f"Completed layer {lid} staging shard missing: {sp}"
                    )
                if verify_sha256 and rec.get("sha256"):
                    actual_s = sha256_file(sp)
                    if actual_s != rec["sha256"]:
                        raise ValueError(
                            f"Layer {lid} shard SHA-256 mismatch ({sp.name}): "
                            f"expected {rec['sha256'][:16]}..., got {actual_s[:16]}..."
                        )

        xq_format = str(info.get("xq_format", "torch_pt"))
        if xq_format == "nvme_bin":
            kw_meta_path = self.ckpt_dir / str(info["kw_meta_file"])
            if not kw_meta_path.exists():
                raise FileNotFoundError(f"NVMe X_q kw_meta missing at {kw_meta_path}")
            return {
                "meta": info,
                "xq_format": "nvme_bin",
                "xq_path": xq_path,
                "kw_meta_path": kw_meta_path,
                "next_layer_idx": int(info["next_layer_idx"]),
                "num_layers": int(info["num_layers"]),
                "xq_state": None,
                "completed_layers": dict(completed),
                "layers_meta": dict(info.get("layers_meta", {})),
                "embed_meta": dict(info.get("embed_meta", {})),
                "extra_meta": dict(info.get("extra_meta", {})),
                "layer_reports": list(info.get("layer_reports", [])),
            }

        xq_state = torch.load(str(xq_path), map_location="cpu", weights_only=False)
        return {
            "meta": info,
            "xq_format": "torch_pt",
            "next_layer_idx": int(info["next_layer_idx"]),
            "num_layers": int(info["num_layers"]),
            "xq_state": xq_state,
            "completed_layers": dict(completed),
            "layers_meta": dict(info.get("layers_meta", {})),
            "embed_meta": dict(info.get("embed_meta", {})),
            "extra_meta": dict(info.get("extra_meta", {})),
            "layer_reports": list(info.get("layer_reports", [])),
        }

    def cleanup(self, keep_xq: bool = False) -> bool:
        """
        Remove the X_q checkpoint directory on successful completion unless ``keep_xq=True``.
        Returns True if removed, False if kept or absent.
        """
        if keep_xq or not self.ckpt_dir.exists():
            return False
        shutil.rmtree(self.ckpt_dir, ignore_errors=True)
        return True
