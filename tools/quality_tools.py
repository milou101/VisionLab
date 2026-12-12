"""Tool 2: Image Quality Analyzer (OpenCV + NumPy)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config.settings import QualityConfig
from schemas.report_schema import ImageQualityRecord, MetricSummary, QualityReport
from tools.common import (channel_count, iter_supported_images, read_image, to_gray,
                          to_uint8, validate_dataset_dir)

FLAGS = ("dark", "overexposed", "low_contrast", "blurry")


def summarize(values: np.ndarray) -> MetricSummary:
    v = np.asarray(values, dtype=float)
    return MetricSummary(
        mean=float(v.mean()), std=float(v.std()), min=float(v.min()),
        p5=float(np.percentile(v, 5)), median=float(np.median(v)),
        p95=float(np.percentile(v, 95)), max=float(v.max()),
    )


def robust_z(values: np.ndarray) -> np.ndarray:
    """Median/MAD z-score; zeros if the distribution has no spread."""
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    if mad < 1e-9:
        return np.zeros_like(values, dtype=float)
    return (values - med) / (1.4826 * mad)


def measure_image(img: np.ndarray) -> dict:
    """Measurements for one decoded image."""
    gray = to_gray(img)
    color = to_uint8(img)
    gray_like = True
    if color.ndim == 3 and color.shape[2] >= 3:
        b, g, r = (color[..., 0].astype(int), color[..., 1].astype(int), color[..., 2].astype(int))
        gray_like = bool(max(np.abs(b - g).mean(), np.abs(g - r).mean()) < 2.0)
    h, w = gray.shape
    return {
        "width": int(w), "height": int(h), "channels": channel_count(img),
        "grayscale_like": gray_like,
        "brightness": float(gray.mean()), "contrast": float(gray.std()),
        "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "aspect_ratio": float(w / h),
    }


def analyze_image_quality(dataset_dir: str | Path,
                          config: QualityConfig = QualityConfig()) -> QualityReport:
    """Measure every readable image and flag outliers (see quality_report_from_rows)."""
    root = validate_dataset_dir(dataset_dir)
    rows: list[tuple[str, Path, dict]] = []
    for class_name, path in iter_supported_images(root):
        img = read_image(path)
        if img is not None:
            rows.append((class_name, path, measure_image(img)))
    return quality_report_from_rows(rows, config)


def quality_report_from_rows(rows: list[tuple[str, Path, dict]],
                             config: QualityConfig = QualityConfig()) -> QualityReport:
    """Flag outliers from per-image measurements.

    mode="relative": robust z-score against this dataset's own distribution (plus a
    minimum relative deviation so tight distributions don't flag trivial variation).
    mode="absolute": fixed thresholds from config. Blur score depends on resolution
    and content, so compare it only within one dataset.
    """
    notes: list[str] = []
    n = len(rows)
    if n == 0:
        raise ValueError("No readable images found to analyze.")

    arr = {k: np.array([r[2][k] for r in rows], dtype=float)
           for k in ("brightness", "contrast", "blur_score", "aspect_ratio", "width", "height")}

    mode = config.mode
    if mode == "relative" and n < config.min_samples_for_relative:
        mode = "absolute"
        notes.append(f"Only {n} images (< {config.min_samples_for_relative}); "
                     "used absolute thresholds instead of relative ones.")

    flag_matrix = {f: np.zeros(n, dtype=bool) for f in FLAGS}
    if mode == "relative":
        log_blur = np.log1p(arr["blur_score"])
        z = {"brightness": robust_z(arr["brightness"]), "contrast": robust_z(arr["contrast"]),
             "blur": robust_z(log_blur)}

        def far(x: np.ndarray, med: float) -> np.ndarray:
            return np.abs(x - med) / max(abs(med), 1e-9) >= config.min_relative_deviation

        zt = config.z_threshold
        flag_matrix["dark"] = (z["brightness"] < -zt) & far(arr["brightness"], np.median(arr["brightness"]))
        flag_matrix["overexposed"] = (z["brightness"] > zt) & far(arr["brightness"], np.median(arr["brightness"]))
        flag_matrix["low_contrast"] = (z["contrast"] < -zt) & far(arr["contrast"], np.median(arr["contrast"]))
        flag_matrix["blurry"] = (z["blur"] < -zt) & far(arr["blur_score"], np.median(arr["blur_score"]))
        thresholds = {
            "z_threshold": zt, "min_relative_deviation": config.min_relative_deviation,
            "median_brightness": float(np.median(arr["brightness"])),
            "median_contrast": float(np.median(arr["contrast"])),
            "median_blur_score": float(np.median(arr["blur_score"])),
        }
    else:
        flag_matrix["dark"] = arr["brightness"] < config.dark_below
        flag_matrix["overexposed"] = arr["brightness"] > config.bright_above
        flag_matrix["low_contrast"] = arr["contrast"] < config.low_contrast_below
        flag_matrix["blurry"] = arr["blur_score"] < config.blur_below
        thresholds = {"dark_below": config.dark_below, "bright_above": config.bright_above,
                      "low_contrast_below": config.low_contrast_below,
                      "blur_below": config.blur_below}

    records, flagged_paths = [], {f: [] for f in FLAGS}
    for i, (cls, path, m) in enumerate(rows):
        flags = [f for f in FLAGS if flag_matrix[f][i]]
        for f in flags:
            flagged_paths[f].append(str(path))
        records.append(ImageQualityRecord(path=str(path), class_name=cls, flags=flags, **m))

    counts = {f: int(flag_matrix[f].sum()) for f in FLAGS}
    notes.append("Flags are statistical/threshold-based hints; inspect flagged images visually "
                 "before removing or correcting anything.")
    return QualityReport(
        num_analyzed=n, mode_used=mode, thresholds_used=thresholds,
        summaries={k: summarize(arr[k]) for k in ("brightness", "contrast", "blur_score", "aspect_ratio")},
        flag_counts=counts, flag_fractions={f: round(c / n, 4) for f, c in counts.items()},
        flagged_paths=flagged_paths, records=records, notes=notes,
    )
