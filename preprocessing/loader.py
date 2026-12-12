"""Loading and readability validation for the preprocessing pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from tools.common import iter_supported_images, read_image, validate_dataset_dir


def normalize_path_key(path: str | Path) -> str:
    return str(Path(path).resolve())


def load_image(path: str | Path) -> np.ndarray | None:
    """Decode one image; None if it cannot be read (validation step)."""
    return read_image(Path(path))


def iter_dataset_files(dataset_dir: str | Path,
                       exclude_paths: set[str] | None = None) -> Iterator[tuple[str, Path, bool]]:
    """Yield (class_name, path, excluded) for every supported-extension file."""
    root = validate_dataset_dir(dataset_dir)
    excluded = {normalize_path_key(p) for p in (exclude_paths or set())}
    for class_name, path in iter_supported_images(root):
        yield class_name, path, normalize_path_key(path) in excluded
