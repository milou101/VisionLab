import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _smooth_image(rng, size=64):
    grid = rng.integers(40, 220, (6, 6, 3)).astype(np.uint8)
    img = cv2.resize(grid, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    img += rng.normal(0, 12, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture
def synthetic_dataset(tmp_path):
    """class_a: 14 imgs (+ blurry, dark, exact dup, near dup, corrupt, .txt); class_b: 12; empty_c."""
    rng = np.random.default_rng(0)
    root = tmp_path / "ds"
    for c in ("class_a", "class_b", "empty_c"):
        (root / c).mkdir(parents=True)
    base = {}
    for i in range(14):
        base[i] = _smooth_image(rng)
        cv2.imwrite(str(root / "class_a" / f"a{i}.png"), base[i])
    for i in range(12):
        cv2.imwrite(str(root / "class_b" / f"b{i}.png"), _smooth_image(rng))
    cv2.imwrite(str(root / "class_a" / "blurry.png"), cv2.GaussianBlur(base[0], (21, 21), 8))
    cv2.imwrite(str(root / "class_a" / "dark.png"), (base[1] * 0.12).astype(np.uint8))
    (root / "class_a" / "a0_copy.png").write_bytes((root / "class_a" / "a0.png").read_bytes())
    near = np.clip(base[2].astype(int) + 6, 0, 255).astype(np.uint8)
    cv2.imwrite(str(root / "class_b" / "near_a2.png"), near)  # cross-class near-dup
    (root / "class_a" / "broken.jpg").write_text("not an image")
    (root / "class_a" / "notes.txt").write_text("hi")
    return root
