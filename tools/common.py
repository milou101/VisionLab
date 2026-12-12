"""Shared file/image helpers. No LLM code here."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from config.settings import SUPPORTED_EXTENSIONS


def validate_dataset_dir(dataset_dir: str | Path) -> Path:
    path = Path(dataset_dir)
    if not path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")
    return path


def list_class_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def list_files(class_dir: Path) -> list[Path]:
    return sorted(p for p in class_dir.rglob("*") if p.is_file() and not p.name.startswith("."))


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def iter_supported_images(root: Path):
    """Yield (class_name, path) for every supported-extension file under class folders."""
    for class_dir in list_class_dirs(root):
        for f in list_files(class_dir):
            if is_supported(f):
                yield class_dir.name, f


def decode_bytes(data: bytes) -> np.ndarray | None:
    """Decode image bytes as-is. Falls back to Pillow (some TIFF/BMP variants). None if unreadable."""
    try:
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED) if arr.size else None
        if img is not None and img.size > 0:
            return img
    except Exception:
        pass
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            arr = np.array(im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA if arr.shape[-1] == 4 else cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def header_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the image header without decoding pixels; None if unknown."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    except Exception:
        return None


def read_image(path: Path) -> np.ndarray | None:
    """Decode an image file as-is (unicode-safe). Returns None if unreadable."""
    try:
        return decode_bytes(Path(path).read_bytes())
    except Exception:
        return None


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Bring 16-bit / float images to uint8 for comparable measurements."""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img / 257.0).round().astype(np.uint8)
    arr = img.astype(np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(img, dtype=np.uint8)
    return ((arr - lo) / (hi - lo) * 255).astype(np.uint8)


def to_gray(img: np.ndarray) -> np.ndarray:
    img = to_uint8(img)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    if img.shape[2] == 1:
        return img[:, :, 0]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def channel_count(img: np.ndarray) -> int:
    return 1 if img.ndim == 2 else int(img.shape[2])
