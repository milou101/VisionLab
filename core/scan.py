"""Single-pass dataset scanner.

Every image is read from disk ONCE and decoded ONCE; from that one decode we compute
everything the analysis tools need (size, channels, brightness, contrast, blur, MD5,
perceptual hash). The resulting DatasetIndex is cached on disk, so re-analysing the same
dataset (different request or thresholds) costs almost nothing.

The measurements are computed with the same formulas as the original per-tool scanners
(tools/quality_tools.py, tools/duplicate_tools.py); tests/test_core_equivalence.py checks
that results are identical.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from core.budget import PixelBudget
from tools.common import (channel_count, decode_bytes, header_size, is_supported, list_class_dirs,
                          list_files, to_gray, to_uint8, validate_dataset_dir)

INDEX_VERSION = 2
DEFAULT_MAX_PIXELS = 12_000_000          # per image; larger images are reported, not decoded
DEFAULT_INFLIGHT_PIXELS = 24_000_000     # total pixels decoded concurrently (RAM guard)

ProgressFn = Callable[[dict], None]


class ScanCancelled(Exception):
    pass


def phash_from_gray(gray: np.ndarray, hash_size: int = 32) -> int:
    """Same 64-bit DCT pHash as tools.duplicate_tools.perceptual_hash, from an existing gray image."""
    small = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(small.astype(np.float32))[:8, :8].flatten()
    median = np.median(dct[1:])
    bits = dct > median
    return int("".join("1" if b else "0" for b in bits), 2)


def measure_all(img: np.ndarray) -> dict:
    """All per-image facts from one decoded image (gray computed once, no large int64 temporaries)."""
    gray = to_gray(img)
    color = to_uint8(img)
    gray_like = True
    if color.ndim == 3 and color.shape[2] >= 3:
        b, g, r = color[..., 0], color[..., 1], color[..., 2]
        gray_like = bool(max(cv2.mean(cv2.absdiff(b, g))[0], cv2.mean(cv2.absdiff(g, r))[0]) < 2.0)
    h, w = gray.shape
    return {
        "width": int(w), "height": int(h), "channels": channel_count(img), "gray_like": gray_like,
        "brightness": float(gray.mean()), "contrast": float(gray.std()),
        "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "phash": format(phash_from_gray(gray), "016x"),
    }


@dataclass
class DatasetIndex:
    root: str
    classes: list[str]
    facts: dict[str, dict]                   # rel path (posix) -> facts, in discovery order
    corrupted: list[str] = field(default_factory=list)
    oversized: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    format_counts: dict[str, int] = field(default_factory=dict)
    total_files: int = 0
    info: dict = field(default_factory=dict)  # timings, reuse counts, workers

    def abs(self, rel: str) -> Path:
        return Path(self.root) / rel

    def to_json(self) -> str:
        return json.dumps({"version": INDEX_VERSION, **{k: getattr(self, k) for k in (
            "root", "classes", "facts", "corrupted", "oversized", "unsupported",
            "format_counts", "total_files", "info")}})

    @classmethod
    def from_json(cls, text: str) -> "DatasetIndex":
        d = json.loads(text)
        if d.get("version") != INDEX_VERSION:
            raise ValueError("index version mismatch")
        d.pop("version")
        return cls(**d)


def _load_cache(cache_path: Path | None) -> dict[str, dict]:
    if cache_path and cache_path.exists():
        try:
            return DatasetIndex.from_json(cache_path.read_text()).facts
        except Exception:
            return {}
    return {}


def scan_dataset(root: str | Path, cache_path: str | Path | None = None, workers: int | None = None,
                 progress: ProgressFn | None = None, cancel: Callable[[], bool] | None = None,
                 max_pixels: int = DEFAULT_MAX_PIXELS, budget: PixelBudget | None = None) -> DatasetIndex:
    """Discover and analyse every image once. Safe for threads; bounded in memory."""
    root = validate_dataset_dir(root)
    cache_file = Path(cache_path) if cache_path else None
    workers = workers or min(4, os.cpu_count() or 1)
    budget = budget or PixelBudget(DEFAULT_INFLIGHT_PIXELS)
    emit = progress or (lambda _e: None)
    t0 = time.time()

    # ---- discovery (one directory walk) ----
    class_dirs = list_class_dirs(root)
    tasks: list[tuple[str, str, Path, str]] = []          # (class, rel, path, ext)
    unsupported: list[str] = []
    formats: Counter = Counter()
    total_files = 0
    for cd in class_dirs:
        for f in list_files(cd):
            total_files += 1
            rel = f.relative_to(root).as_posix()
            if not is_supported(f):
                unsupported.append(str(f))
                continue
            formats[f.suffix.lower()] += 1
            tasks.append((cd.name, rel, f, f.suffix.lower()))
        emit({"stage": "discover", "done": total_files, "total": None, "current": cd.name})
        if cancel and cancel():
            raise ScanCancelled()
    t_discover = time.time() - t0

    # ---- analysis (read once, decode once, measure once) ----
    cache = _load_cache(cache_file)
    total = len(tasks)

    def analyse(task):
        cls, rel, path, ext = task
        try:
            st = path.stat()
        except OSError:
            return ("corrupted", task, None, 0)
        hit = cache.get(rel)
        if hit and hit.get("size") == st.st_size and hit.get("mtime_ns") == st.st_mtime_ns:
            return ("reused", task, hit, st.st_size)
        try:
            data = path.read_bytes()
        except OSError:
            return ("corrupted", task, None, st.st_size)
        size = header_size(data)
        if size and size[0] * size[1] > max_pixels:
            return ("oversized", task, None, st.st_size)
        pixels = (size[0] * size[1]) if size else 1_000_000
        budget.acquire(pixels)
        try:
            img = decode_bytes(data)
            if img is None:
                return ("corrupted", task, None, st.st_size)
            facts = measure_all(img)
        finally:
            budget.release(pixels)
        facts.update(cls=cls, rel=rel, size=st.st_size, mtime_ns=st.st_mtime_ns, ext=ext,
                     md5=hashlib.md5(data).hexdigest())
        return ("ok", task, facts, st.st_size)

    results: dict[str, dict] = {}
    corrupted_rel, oversized_rel = set(), set()
    done = reused = unreadable = bytes_done = 0
    it = iter(tasks)
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending: set = set()
        while True:
            while len(pending) < workers * 2:
                nxt = next(it, None)
                if nxt is None:
                    break
                pending.add(ex.submit(analyse, nxt))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                status, task, facts, nbytes = fut.result()
                done += 1
                bytes_done += nbytes
                if status in ("ok", "reused"):
                    results[task[1]] = facts
                    reused += status == "reused"
                elif status == "oversized":
                    oversized_rel.add(task[1]); unreadable += 1
                else:
                    corrupted_rel.add(task[1]); unreadable += 1
                emit({"stage": "scan", "done": done, "total": total, "unreadable": unreadable,
                      "current": task[1], "bytes_done": bytes_done, "reused": reused,
                      "bucket": (done - 1, status)})
            if cancel and cancel():
                for f in pending:
                    f.cancel()
                raise ScanCancelled()
    t_scan = time.time() - t1

    ordered = {t[1]: results[t[1]] for t in tasks if t[1] in results}   # deterministic order
    index = DatasetIndex(
        root=str(root), classes=[c.name for c in class_dirs], facts=ordered,
        corrupted=[str(root / r) for t in tasks if (r := t[1]) in corrupted_rel],
        oversized=[str(root / r) for t in tasks if (r := t[1]) in oversized_rel],
        unsupported=unsupported, format_counts=dict(formats), total_files=total_files,
        info={"discover_seconds": round(t_discover, 3), "scan_seconds": round(t_scan, 3),
              "images": total, "reused_from_cache": reused, "workers": workers,
              "bytes": bytes_done, "images_per_second": round(total / t_scan, 2) if t_scan > 0 else None})
    if cache_file:
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(index.to_json())
        tmp.replace(cache_file)
    return index
