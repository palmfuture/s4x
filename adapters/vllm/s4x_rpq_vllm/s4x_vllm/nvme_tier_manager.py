# Copyright 2026 S4X Authors
# SPDX-License-Identifier: Apache-2.0
"""S4X Bounded O_DIRECT NVMe Secondary Tier Manager for vLLM TieringOffloadingSpec.

Extends vLLM's native FileSystemTierManager with:
  1. Hard per-model disk quota (`max_disk_bytes`, default 25 GB = 25,000,000,000 B)
     enforced before every store via thread-safe LRU eviction.
  2. In-flight read/write pinning so active NVMe loads or stores are never
     evicted mid-transfer.
  3. Cache-coherent eviction: evicted keys are immediately invalidated in
     FsAsyncLookupManager (`mark_miss`) and optional KV events (`removed=True`).
  4. Restart-safe accounting: scans existing `.bin` blocks on startup, cleans
     stale `.tmp` fragments, and trims to `max_disk_bytes` immediately.
  5. Periodic atomic telemetry JSON (`<root_dir>/.s4x_tier_stats.json`) for
     live disk usage, hit/store/load/eviction counts, and O_DIRECT status.

Usage in vLLM `--kv-transfer-config`:
  {
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "cpu_bytes_to_use": 2147483648,
      "eviction_policy": "lru",
      "secondary_tiers": [
        {
          "type": "S4XBoundedNVMeTierManager",
          "module_path": "s4x_vllm.nvme_tier_manager",
          "root_dir": "/kv-tier",
          "max_disk_bytes": 25000000000,
          "n_read_threads": 16,
          "n_write_threads": 16
        }
      ]
    }
  }
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import TransferJob
from vllm.v1.kv_offload.tiering.fs.io import (
    batch_load_block,
    batch_store_block,
)
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

DEFAULT_MAX_DISK_BYTES = 25_000_000_000  # 25.0 GB strict decimal cap


def _parse_byte_limit(val: int | str) -> int:
    if isinstance(val, int):
        return val
    s = str(val).strip().upper()
    multipliers = [
        ("TIB", 1024**4),
        ("GIB", 1024**3),
        ("MIB", 1024**2),
        ("KIB", 1024),
        ("TB", 1000**4),
        ("GB", 1000**3),
        ("MB", 1000**2),
        ("KB", 1000),
        ("B", 1),
    ]
    for suffix, mult in multipliers:
        if s.endswith(suffix):
            return int(float(s[: -len(suffix)].strip()) * mult)
    return int(s)


class S4XBoundedNVMeTierManager(FileSystemTierManager):
    """O_DIRECT NVMe secondary tier with strict per-model disk quota and LRU eviction."""

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str,
        root_dir: str,
        max_disk_bytes: int | str = DEFAULT_MAX_DISK_BYTES,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
        stats_path: str | None = None,
        stats_interval_s: float = 2.0,
    ):
        super().__init__(
            offloading_spec=offloading_spec,
            primary_kv_view=primary_kv_view,
            tier_type=tier_type,
            root_dir=root_dir,
            n_read_threads=n_read_threads,
            n_write_threads=n_write_threads,
            enable_kv_events=enable_kv_events,
            locality=locality,
            backpressure_detector=backpressure_detector,
            access_mode=access_mode,
        )
        self.root_dir = root_dir
        self.max_disk_bytes = _parse_byte_limit(max_disk_bytes)
        if self.max_disk_bytes <= 0:
            raise ValueError(
                f"max_disk_bytes must be > 0, got {self.max_disk_bytes}"
            )
        self._stats_path = (
            stats_path
            if stats_path is not None
            else os.path.join(root_dir, ".s4x_tier_stats.json")
        )
        self._stats_interval_s = float(stats_interval_s)
        self._last_stats_ts = 0.0

        self._lru_lock = threading.RLock()
        # path -> (file_size_bytes, offload_key_or_none); head=LRU, tail=MRU
        self._files: OrderedDict[str, tuple[int, OffloadKey | None]] = OrderedDict()
        self._used_bytes: int = 0
        self._reserved_bytes: int = 0
        self._pinned_loads: dict[str, int] = {}
        self._pinned_stores: dict[str, int] = {}
        self._skipped_store_keys: dict[Any, list[OffloadKey]] = {}

        # Telemetry counters
        self._total_stores: int = 0
        self._total_store_bytes: int = 0
        self._total_store_skips: int = 0
        self._total_loads: int = 0
        self._total_load_bytes: int = 0
        self._total_evictions: int = 0
        self._total_evicted_bytes: int = 0
        self._total_hits: int = 0

        self._scan_root = os.path.dirname(self.file_mapper.get_config_file_path())
        self._scan_existing_files()
        self._write_stats(force=True)
        logger.info(
            "S4XBoundedNVMeTierManager ready: root=%s scan_root=%s "
            "block_bytes=%d max_disk_bytes=%d (%.2f GB) existing_bytes=%d "
            "o_direct=%s threads=%dR/%dW",
            self.root_dir,
            self._scan_root,
            self._block_size,
            self.max_disk_bytes,
            self.max_disk_bytes / 1e9,
            self._used_bytes,
            self._use_o_direct,
            n_read_threads,
            n_write_threads,
        )

    def _scan_existing_files(self) -> None:
        if not os.path.isdir(self._scan_root):
            return
        found: list[tuple[float, str, int]] = []
        for dirpath, _dirnames, filenames in os.walk(self._scan_root):
            for fn in filenames:
                fp = os.path.join(dirpath, fn)
                if fn.endswith(".tmp"):
                    try:
                        os.unlink(fp)
                    except OSError:
                        pass
                    continue
                if not fn.endswith(".bin"):
                    continue
                try:
                    st = os.stat(fp)
                    found.append((st.st_mtime, fp, st.st_size))
                except OSError:
                    continue
        found.sort(key=lambda item: (item[0], item[1]))
        with self._lru_lock:
            for _mtime, fp, sz in found:
                self._files[fp] = (sz, None)
                self._used_bytes += sz
            if self._used_bytes > self.max_disk_bytes:
                self._evict_for_space_locked(0)

    def _evict_for_space_locked(self, needed_bytes: int) -> list[OffloadKey]:
        """Evict LRU unpinned files until used + reserved + needed <= max_disk_bytes."""
        evicted_keys: list[OffloadKey] = []
        if self._used_bytes + self._reserved_bytes + needed_bytes <= self.max_disk_bytes:
            return evicted_keys

        # Snapshot candidate paths in LRU order to safely mutate OrderedDict.
        for path in list(self._files.keys()):
            if self._used_bytes + self._reserved_bytes + needed_bytes <= self.max_disk_bytes:
                break
            if path in self._pinned_loads or path in self._pinned_stores:
                continue
            size, key = self._files.pop(path)
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning("Failed to evict NVMe KV block %s: %s", path, exc)
                self._files[path] = (size, key)
                continue
            self._used_bytes = max(0, self._used_bytes - size)
            self._total_evictions += 1
            self._total_evicted_bytes += size
            if key is not None:
                evicted_keys.append(key)

        if evicted_keys:
            self._lookup_manager.mark_miss(evicted_keys)
            if self.events is not None:
                self.events.append(
                    OffloadingEvent(
                        keys=evicted_keys,
                        medium=self.medium,
                        removed=True,
                        locality=self.locality,
                        req_context=None,
                    )
                )
        return evicted_keys

    def _pin_locked(self, table: dict[str, int], paths: list[str]) -> None:
        for p in paths:
            table[p] = table.get(p, 0) + 1

    def _unpin_locked(self, table: dict[str, int], paths: list[str]) -> None:
        for p in paths:
            cnt = table.get(p, 0)
            if cnt <= 1:
                table.pop(p, None)
            else:
                table[p] = cnt - 1

    def get_quota_stats(self) -> dict[str, Any]:
        with self._lru_lock:
            return {
                "root_dir": self.root_dir,
                "scan_root": self._scan_root,
                "o_direct": bool(self._use_o_direct),
                "block_bytes": self._block_size,
                "max_disk_bytes": self.max_disk_bytes,
                "used_bytes": self._used_bytes,
                "reserved_bytes": self._reserved_bytes,
                "used_pct": round(
                    100.0 * self._used_bytes / max(1, self.max_disk_bytes), 3
                ),
                "resident_files": len(self._files),
                "total_hits": self._total_hits,
                "total_stores": self._total_stores,
                "total_store_bytes": self._total_store_bytes,
                "total_store_skips": self._total_store_skips,
                "total_loads": self._total_loads,
                "total_load_bytes": self._total_load_bytes,
                "total_evictions": self._total_evictions,
                "total_evicted_bytes": self._total_evicted_bytes,
                "updated_at": round(time.time(), 3),
            }

    def _write_stats(self, force: bool = False) -> None:
        if not self._stats_path or not self.access_mode.can_write:
            return
        now = time.monotonic()
        if not force and (now - self._last_stats_ts) < self._stats_interval_s:
            return
        self._last_stats_ts = now
        try:
            data = self.get_quota_stats()
            tmp = f"{self._stats_path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self._stats_path)
        except OSError:
            pass

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        res = super().lookup(key, req_context)
        if res is LookupResult.HIT:
            path = self.file_mapper.get_file_name(key)
            with self._lru_lock:
                self._total_hits += 1
                entry = self._files.get(path)
                if entry is not None:
                    self._files[path] = (entry[0], key)
                    self._files.move_to_end(path)
        return res

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        self._store_jobs[job_id] = job_metadata
        all_paths = [self.file_mapper.get_file_name(key) for key in keys]
        all_offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]

        # Enforce strict disk quota before enqueuing writes.
        accepted_keys: list[OffloadKey] = []
        skipped_keys: list[OffloadKey] = []
        accepted_paths: list[str] = []
        accepted_offsets: list[int] = []
        reserved = 0

        with self._lru_lock:
            for key, path, offset in zip(keys, all_paths, all_offsets):
                existing = self._files.get(path)
                delta = 0 if existing is not None else self._block_size
                if delta > 0:
                    self._evict_for_space_locked(delta)
                if (
                    self._used_bytes + self._reserved_bytes + delta
                    <= self.max_disk_bytes
                ):
                    self._reserved_bytes += delta
                    reserved += delta
                    accepted_keys.append(key)
                    accepted_paths.append(path)
                    accepted_offsets.append(offset)
                else:
                    self._total_store_skips += 1
                    skipped_keys.append(key)
            if accepted_paths:
                self._pin_locked(self._pinned_stores, accepted_paths)
        if skipped_keys:
            self._skipped_store_keys[job_id] = skipped_keys

        def store_task() -> None:
            written = 0
            try:
                if accepted_paths:
                    written = batch_store_block(
                        accepted_paths,
                        self._primary_kv_view,
                        accepted_offsets,
                        self._block_size,
                        self._use_o_direct,
                    )
                self._job_block_counts[job_id] = written
            finally:
                with self._lru_lock:
                    if accepted_paths:
                        self._unpin_locked(self._pinned_stores, accepted_paths)
                    self._reserved_bytes = max(0, self._reserved_bytes - reserved)
                    for key, path in zip(accepted_keys, accepted_paths):
                        try:
                            actual_size = os.stat(path).st_size
                        except OSError:
                            continue
                        prev = self._files.get(path)
                        if prev is not None:
                            self._used_bytes = max(0, self._used_bytes - prev[0])
                        self._files[path] = (actual_size, key)
                        self._files.move_to_end(path)
                        self._used_bytes += actual_size
                    if written > 0:
                        self._total_stores += written
                        self._total_store_bytes += written * self._block_size
                    # Safety trim if filesystem block rounding pushed slightly over cap
                    if self._used_bytes > self.max_disk_bytes:
                        self._evict_for_space_locked(0)
                self._write_stats(force=False)

        self._pool.enqueue_store(job_id, 1, [store_task])

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        self._load_job_keys[job_id] = keys
        self._job_block_counts[job_id] = len(keys)
        paths = [self.file_mapper.get_file_name(key) for key in keys]
        offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]

        with self._lru_lock:
            self._pin_locked(self._pinned_loads, paths)
            for key, path in zip(keys, paths):
                entry = self._files.get(path)
                if entry is not None:
                    self._files[path] = (entry[0], key)
                    self._files.move_to_end(path)

        def load_task() -> None:
            try:
                batch_load_block(
                    paths,
                    self._primary_kv_view,
                    offsets,
                    self._block_size,
                    self._use_o_direct,
                )
                with self._lru_lock:
                    self._total_loads += len(paths)
                    self._total_load_bytes += len(paths) * self._block_size
            except OSError as exc:
                num_succeeded = getattr(exc, "num_succeeded", 0)
                self._load_progress[job_id] = num_succeeded
                with self._lru_lock:
                    if num_succeeded > 0:
                        self._total_loads += num_succeeded
                        self._total_load_bytes += num_succeeded * self._block_size
                logger.debug(
                    "Load of %d blocks for job %s failed at block %d: %s",
                    len(paths),
                    job_id,
                    num_succeeded,
                    exc,
                )
                raise
            finally:
                with self._lru_lock:
                    self._unpin_locked(self._pinned_loads, paths)
                self._write_stats(force=False)

        self._pool.enqueue_load(job_id, 1, [load_task])

    @override
    def get_finished_jobs(self):
        results = list(super().get_finished_jobs())
        for res in results:
            skipped = self._skipped_store_keys.pop(res.job_id, None)
            if skipped:
                self._lookup_manager.mark_miss(skipped)
        return results

    @override
    def shutdown(self) -> None:
        try:
            self.drain_jobs()
        finally:
            self._write_stats(force=True)
            super().shutdown()
