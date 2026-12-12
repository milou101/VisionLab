"""Tool 4: Image Dimension Analyzer (reads headers only, no full decode when possible)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from config.settings import DimensionConfig
from schemas.report_schema import DimensionReport
from tools.common import iter_supported_images, read_image, validate_dataset_dir
from tools.quality_tools import summarize


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(path) as im:
            return im.size  # (w, h) from header
    except Exception:
        img = read_image(path)
        return None if img is None else (img.shape[1], img.shape[0])


def analyze_dimensions(dataset_dir: str | Path,
                       config: DimensionConfig = DimensionConfig()) -> DimensionReport:
    root = validate_dataset_dir(dataset_dir)
    sizes = [s for _, p in iter_supported_images(root) if (s := _image_size(p)) is not None]
    return dimension_report_from_sizes(sizes, config)


def dimension_report_from_sizes(sizes: list[tuple[int, int]],
                                config: DimensionConfig = DimensionConfig()) -> DimensionReport:
    if not sizes:
        raise ValueError("No readable images found to analyze.")

    w = np.array([s[0] for s in sizes], dtype=float)
    h = np.array([s[1] for s in sizes], dtype=float)
    ar = w / h
    counter = Counter(sizes)
    all_same = len(counter) == 1
    spread = float(np.percentile(ar, 95) / max(np.percentile(ar, 5), 1e-9))

    typical = float(np.median(np.sqrt(w * h)))  # geometric "side length"
    suggested = min(config.standard_sizes, key=lambda s: abs(s - typical))
    smaller = float(np.mean(np.minimum(w, h) < suggested))

    notes = []
    if not all_same:
        notes.append(f"{len(counter)} distinct sizes; CNNs need a fixed input size.")
    if spread > config.aspect_spread_threshold:
        notes.append("Aspect ratios vary noticeably; plain resize would distort shapes.")
    if smaller > 0.2:
        notes.append(f"{smaller:.0%} of images have a short side below {suggested}px; "
                     "upscaling adds no information.")
    notes.append("Suggested size is a heuristic from the median image size, not an optimum; "
                 "consider the target architecture and compute budget.")

    return DimensionReport(
        num_images=len(sizes), width=summarize(w), height=summarize(h),
        num_unique_sizes=len(counter),
        top_sizes=[(f"{a}x{b}", c) for (a, b), c in counter.most_common(10)],
        aspect_ratio=summarize(ar), aspect_spread=round(spread, 3), all_same_size=all_same,
        resizing_needed=not all_same, suggested_input_size=int(suggested),
        fraction_smaller_than_suggested=round(smaller, 4), notes=notes,
    )
