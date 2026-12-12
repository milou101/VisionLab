"""Configurable, reproducible preprocessing pipeline. Originals are never modified."""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from pydantic import BaseModel, Field

from config.settings import PreprocessingConfig
from core.budget import PixelBudget
from core.scan import DEFAULT_INFLIGHT_PIXELS, DEFAULT_MAX_PIXELS
from preprocessing import transformations as T
from preprocessing.loader import iter_dataset_files
from schemas.report_schema import PreprocessingPlan
from tools.common import decode_bytes, header_size, validate_dataset_dir

MANIFEST_NAME = "preprocessing_manifest.json"


class PipelineCancelled(Exception):
    pass


class PipelineResult(BaseModel):
    output_dir: str
    num_processed: int
    per_class: dict[str, int]
    skipped_unreadable: list[str]
    skipped_excluded: list[str]
    operation_counts: dict[str, int]   # operations ACTUALLY applied, with image counts
    config: dict
    manifest_path: str
    notes: list[str] = Field(default_factory=list)


def preprocess_image(img: np.ndarray, cfg: PreprocessingConfig) -> tuple[np.ndarray, list[str]]:
    """Apply the configured steps in a fixed order. Returns (uint8 image, applied op names).

    Order: channels -> denoise -> gamma -> CLAHE -> resize.
    Enhancements run at original resolution; resize last so it is not blurred by them.
    """
    applied: list[str] = []
    before = img
    out = T.ensure_channels(img, cfg.channels)
    if out.shape != before.shape or out.dtype != before.dtype:
        applied.append("channel_conversion")
    if cfg.denoise:
        out = T.denoise(out, cfg.denoise_strength)
        applied.append("denoise")
    if cfg.gamma_correction:
        out = T.adjust_gamma_to_target(out, cfg.target_brightness)
        applied.append("gamma_correction")
    if cfg.clahe:
        out = T.apply_clahe(out, cfg.clahe_clip_limit, cfg.clahe_tile_grid)
        applied.append("clahe")
    if cfg.resize:
        resized = T.resize_image(out, cfg.input_size, cfg.resize_mode, cfg.pad_value)
        if resized is not out:
            applied.append(f"resize_{cfg.resize_mode}")
        out = resized
    return out, applied


def preprocess_to_array(img: np.ndarray, cfg: PreprocessingConfig) -> np.ndarray:
    """Full pipeline incl. normalization, for in-memory use at training time."""
    out, _ = preprocess_image(img, cfg)
    return T.normalize_image(out, cfg.normalize)


def _check_dirs(dataset_dir: Path, output_dir: Path) -> None:
    src, dst = dataset_dir.resolve(), output_dir.resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("output_dir must be a separate directory, outside the dataset "
                         "(and not containing it). Originals must be preserved.")


def _write_png(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"PNG encoding failed for {path}")
    buf.tofile(str(path))


def run_pipeline(dataset_dir: str | Path, output_dir: str | Path, config: PreprocessingConfig,
                 exclude_paths: set[str] | None = None, overwrite: bool = False,
                 workers: int | None = None, progress: Callable[[dict], None] | None = None,
                 cancel: Callable[[], bool] | None = None, budget: PixelBudget | None = None,
                 max_pixels: int = DEFAULT_MAX_PIXELS) -> PipelineResult:
    """Process every readable, non-excluded image into output_dir/<class>/...

    Nothing is deleted or modified in dataset_dir. Corrupted files are skipped and reported.
    Images are processed by a thread pool (OpenCV releases the GIL); output names and the manifest
    are decided up front, so results are identical to a sequential run.
    """
    root = validate_dataset_dir(dataset_dir)
    out_root = Path(output_dir)
    _check_dirs(root, out_root)
    if out_root.exists() and any(out_root.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_root} is not empty; pass overwrite=True to write into it.")
    out_root.mkdir(parents=True, exist_ok=True)

    suffix = ".png" if config.save_format == "png" else ".npy"
    emit = progress or (lambda _e: None)
    workers = workers or min(4, os.cpu_count() or 1)
    budget = budget or PixelBudget(DEFAULT_INFLIGHT_PIXELS)

    # 1) plan: deterministic output names, exclusions (sequential, cheap)
    plan: list[tuple[str, Path, Path]] = []
    excluded_list: list[str] = []
    used: set[Path] = set()
    for class_name, path, excluded in iter_dataset_files(root, exclude_paths):
        if excluded:
            excluded_list.append(str(path))
            continue
        rel = path.relative_to(root)
        target = out_root / rel.with_suffix(suffix)
        if target in used:  # a.jpg and a.png in the same folder
            target = out_root / rel.with_name(f"{rel.stem}_{path.suffix.lstrip('.').lower()}{suffix}")
        used.add(target)
        plan.append((class_name, path, target))
    total = len(plan)

    def work(item):
        class_name, path, target = item
        try:
            data = path.read_bytes()
        except OSError:
            return ("unreadable", class_name, path, [])
        size = header_size(data)
        if size and size[0] * size[1] > max_pixels:
            return ("oversized", class_name, path, [])
        pixels = (size[0] * size[1]) if size else 1_000_000
        budget.acquire(pixels)
        try:
            img = decode_bytes(data)
            if img is None:
                return ("unreadable", class_name, path, [])
            out_img, applied = preprocess_image(img, config)
            target.parent.mkdir(parents=True, exist_ok=True)
            if config.save_format == "png":
                _write_png(target, out_img)
            else:
                np.save(target, T.normalize_image(out_img, config.normalize))
                if config.normalize != "none":
                    applied.append(f"normalize_{config.normalize}")
        finally:
            budget.release(pixels)
        return ("ok", class_name, path, applied)

    # 2) execute with bounded in-flight work
    op_counts: Counter[str] = Counter()
    per_class: Counter[str] = Counter()
    unreadable: list[str] = []
    oversized: list[str] = []
    processed = done = 0
    it = iter(plan)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending: set = set()
        while True:
            while len(pending) < workers * 2:
                nxt = next(it, None)
                if nxt is None:
                    break
                pending.add(ex.submit(work, nxt))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                status, class_name, path, applied = fut.result()
                done += 1
                if status == "ok":
                    op_counts.update(applied)
                    per_class[class_name] += 1
                    processed += 1
                elif status == "oversized":
                    oversized.append(str(path))
                else:
                    unreadable.append(str(path))
                emit({"stage": "process", "done": done, "total": total, "current": path.name,
                      "unreadable": len(unreadable) + len(oversized), "bucket": (done - 1, status)})
            if cancel and cancel():
                for f in pending:
                    f.cancel()
                raise PipelineCancelled()
    unreadable.sort(); oversized.sort()

    notes = ["Original dataset was not modified."]
    if oversized:
        notes.append(f"{len(oversized)} image(s) exceeded this server's size limit and were skipped.")
    if config.save_format == "png":
        notes.append("Saved as uint8 PNG: pixel normalization is NOT baked in. Apply "
                     "preprocessing.transformations.normalize_image (or your framework's "
                     "equivalent) when loading for training, or use save_format='npy'.")
    if config.normalize == "imagenet" and config.save_format == "png":
        notes.append("normalize='imagenet' recorded in config but not applied to PNG output.")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dataset": str(root), "config": config.to_dict(),
        "num_processed": processed, "per_class": dict(per_class),
        "operation_counts": dict(op_counts),
        "skipped_unreadable": unreadable + oversized, "skipped_excluded": excluded_list,
        "library_versions": {"opencv": cv2.__version__, "numpy": np.__version__},
        "deterministic": True, "notes": notes,
    }
    manifest_path = out_root / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return PipelineResult(
        output_dir=str(out_root), num_processed=processed, per_class=dict(per_class),
        skipped_unreadable=unreadable + oversized, skipped_excluded=excluded_list,
        operation_counts=dict(op_counts), config=config.to_dict(),
        manifest_path=str(manifest_path), notes=notes)


def config_from_plan(plan: PreprocessingPlan, selected_operations: set[str],
                     base: PreprocessingConfig | None = None,
                     input_size: int | None = None) -> PreprocessingConfig:
    """Turn user-selected recommendation names into a PreprocessingConfig.

    Only selected operations are enabled. Augmentation/dataset-problem items are not
    pipeline steps (augmentation belongs at training time) and are ignored here.
    """
    cfg = base or PreprocessingConfig(input_size=plan.suggested_input_size,
                                      channels=plan.suggested_channels)
    changes: dict = {"resize": bool({"resize_to_fixed_input_size", "downscale_for_model_input"}
                                    & selected_operations),
                     "clahe": "contrast_enhancement_clahe" in selected_operations,
                     "gamma_correction": "brightness_correction" in selected_operations,
                     "denoise": "noise_reduction" in selected_operations}
    if input_size:
        changes["input_size"] = input_size
    if "aspect_ratio_preserving_pad_resize" in selected_operations:
        changes.update(resize=True, resize_mode="pad")
    if "grayscale_conversion" in selected_operations:
        changes["channels"] = 1
    if "pixel_normalization" not in selected_operations:
        changes["normalize"] = "none"
    if changes.get("channels", cfg.channels) == 1 and cfg.normalize == "imagenet":
        changes["normalize"] = "zero_one"
    return cfg.with_changes(**changes)


def zip_directory(directory: str | Path, zip_base: str | Path | None = None) -> str:
    """Zip a directory (e.g. the processed dataset) for download. Returns the .zip path."""
    directory = Path(directory)
    base = Path(zip_base) if zip_base else directory.parent / directory.name
    return shutil.make_archive(str(base), "zip", root_dir=directory)


def zip_directory_store(directory: str | Path, zip_path: str | Path,
                        progress: Callable[[int, int], None] | None = None) -> Path:
    """ZIP without recompression (PNG/JPEG are already compressed; deflate only burns CPU)."""
    import zipfile
    directory, zip_path = Path(directory), Path(zip_path)
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for i, f in enumerate(files, 1):
            zf.write(f, arcname=f.relative_to(directory).as_posix())
            if progress:
                progress(i, len(files))
    return zip_path
