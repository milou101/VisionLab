"""Pure image transformations. uint8 in, uint8 out (except normalize_image).

Channel convention: OpenCV BGR for uint8 images; normalize_image outputs RGB.
"""
from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np

from tools.common import to_gray, to_uint8

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def ensure_channels(img: np.ndarray, channels: int) -> np.ndarray:
    """Return a uint8 image with 1 or 3 channels. Alpha is composited over white."""
    img = to_uint8(img)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3] * alpha + 255.0 * (1.0 - alpha)).round().astype(np.uint8)
    if channels == 1:
        return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def resize_image(img: np.ndarray, size: int,
                 mode: Literal["direct", "pad"] = "direct", pad_value: int = 0) -> np.ndarray:
    """Resize to size x size. Returns the same object if already that size."""
    h, w = img.shape[:2]
    if (h, w) == (size, size):
        return img
    shrinking = h * w > size * size
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    if mode == "direct":
        return cv2.resize(img, (size, size), interpolation=interp)
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    canvas = np.full((size, size) + img.shape[2:], pad_value, dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """CLAHE on luminance only, so colors are not distorted."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    if img.ndim == 2:
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def adjust_gamma_to_target(img: np.ndarray, target_mean: float = 127.0) -> np.ndarray:
    """Per-image gamma so mean gray brightness moves toward target (gamma clipped to 0.4-2.5)."""
    mean = float(to_gray(img).mean())
    if mean < 1.0 or mean > 254.0:
        return img
    gamma = math.log(target_mean / 255.0) / math.log(mean / 255.0)
    gamma = float(np.clip(gamma, 0.4, 2.5))
    lut = (255.0 * (np.arange(256) / 255.0) ** gamma).round().astype(np.uint8)
    return cv2.LUT(img, lut)


def denoise(img: np.ndarray, strength: float = 5.0) -> np.ndarray:
    """Non-local-means denoising (slow on large images; use only when justified)."""
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, strength, 7, 21)
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)


def normalize_image(img: np.ndarray, mode: str) -> np.ndarray:
    """uint8 -> float32 HWC (3-channel output is RGB). mode='none' returns img unchanged."""
    if mode == "none":
        return img
    x = img.astype(np.float32) / 255.0
    if x.ndim == 3:
        x = x[..., ::-1]  # BGR -> RGB
    if mode == "zero_one":
        return np.ascontiguousarray(x)
    if mode == "minus_one_one":
        return np.ascontiguousarray(x * 2.0 - 1.0)
    if mode == "imagenet":
        if x.ndim != 3:
            raise ValueError("imagenet normalization requires a 3-channel image")
        return np.ascontiguousarray((x - IMAGENET_MEAN) / IMAGENET_STD)
    raise ValueError(f"Unknown normalization mode: {mode}")
