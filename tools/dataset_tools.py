"""Tool 1: Dataset Structure Inspector."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from config.settings import DatasetConfig
from schemas.report_schema import DatasetStats
from tools.common import (is_supported, list_class_dirs, list_files, read_image,
                          validate_dataset_dir)


def stats_from_counts(root: Path, class_names: list[str], per_class: dict[str, int],
                      unsupported: list[str], corrupted: list[str], formats: Counter,
                      total_files: int, config: DatasetConfig = DatasetConfig(),
                      extra_warnings: list[str] | None = None) -> DatasetStats:
    """Shared by the direct scanner and the single-pass index so both produce identical stats."""
    warnings: list[str] = []
    class_dirs = class_names
    empty = [c for c, n in per_class.items() if n == 0]
    non_empty = {c: n for c, n in per_class.items() if n > 0}

    ratio, level, min_c, max_c = None, "n/a", None, None
    if len(non_empty) >= 1:
        min_c = min(non_empty, key=non_empty.get)
        max_c = max(non_empty, key=non_empty.get)
        ratio = round(non_empty[max_c] / non_empty[min_c], 3)
        level = ("balanced" if ratio < config.mild_imbalance_ratio
                 else "mild" if ratio < config.severe_imbalance_ratio else "severe")

    if len(class_dirs) == 0:
        warnings.append("No class sub-folders found. Expected dataset/<class_name>/<images>.")
    elif len(class_dirs) < 2:
        warnings.append("Only one class found; classification needs at least two.")
    if empty:
        warnings.append(f"{len(empty)} class folder(s) contain no readable images.")
    if corrupted:
        warnings.append(f"{len(corrupted)} supported-extension file(s) could not be decoded.")
    if unsupported:
        warnings.append(f"{len(unsupported)} file(s) have unsupported extensions and are ignored.")

    warnings.extend(extra_warnings or [])
    return DatasetStats(
        dataset_dir=str(root), num_classes=len(class_dirs), total_files=total_files,
        total_valid_images=sum(per_class.values()), images_per_class=per_class,
        empty_classes=empty, unsupported_files=unsupported, corrupted_files=corrupted,
        format_counts=dict(formats), imbalance_ratio=ratio, imbalance_level=level,
        min_class=min_c, max_class=max_c, warnings=warnings,
    )


def inspect_dataset_structure(dataset_dir: str | Path,
                              config: DatasetConfig = DatasetConfig()) -> DatasetStats:
    """Count images/classes, find unsupported, corrupted and empty items, grade imbalance."""
    root = validate_dataset_dir(dataset_dir)
    class_dirs = list_class_dirs(root)

    per_class: dict[str, int] = {}
    unsupported, corrupted = [], []
    formats: Counter[str] = Counter()
    total_files = 0

    for class_dir in class_dirs:
        valid = 0
        for f in list_files(class_dir):
            total_files += 1
            if not is_supported(f):
                unsupported.append(str(f))
                continue
            formats[f.suffix.lower()] += 1
            if read_image(f) is None:
                corrupted.append(str(f))
            else:
                valid += 1
        per_class[class_dir.name] = valid

    return stats_from_counts(root, [c.name for c in class_dirs], per_class, unsupported, corrupted,
                             formats, total_files, config)
