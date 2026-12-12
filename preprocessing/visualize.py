"""Visual verification: original vs. processed examples."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from tools.common import iter_supported_images, read_image, to_uint8
from preprocessing.pipeline import MANIFEST_NAME


def _processed_for(original: Path, root: Path, processed_root: Path) -> Path | None:
    rel = original.relative_to(root)
    for ext in (".png", ".npy"):
        cand = processed_root / rel.with_suffix(ext)
        if cand.exists():
            return cand
        for alt in processed_root.glob(str(rel.with_suffix("").parent / f"{rel.stem}_*{ext}")):
            return alt
    return None


def _to_display(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path).astype(np.float32)
        arr = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-9)  # display only
        return arr if arr.ndim == 3 else np.dstack([arr] * 3)
    img = read_image(path)
    img = to_uint8(img)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def plot_before_after(dataset_dir: str | Path, processed_dir: str | Path, n: int = 4,
                      seed: int = 42, save_path: str | Path | None = None):
    """Show n random originals (top) and their processed versions (bottom)."""
    root, proc = Path(dataset_dir), Path(processed_dir)
    pairs = []
    for _, path in iter_supported_images(root):
        target = _processed_for(path, root, proc)
        if target is not None:
            pairs.append((path, target))
    if not pairs:
        raise ValueError(f"No processed counterparts found in {proc} ({MANIFEST_NAME} lists details).")
    picks = random.Random(seed).sample(pairs, min(n, len(pairs)))

    fig, axes = plt.subplots(2, len(picks), figsize=(3.2 * len(picks), 6.6), squeeze=False)
    for col, (orig, target) in enumerate(picks):
        o = read_image(orig)
        o_disp = cv2.cvtColor(to_uint8(o), cv2.COLOR_GRAY2RGB) if o.ndim == 2 else \
            cv2.cvtColor(to_uint8(o)[..., :3], cv2.COLOR_BGR2RGB)
        p_disp = _to_display(target)
        axes[0, col].imshow(o_disp)
        axes[0, col].set_title(f"original {o.shape[1]}x{o.shape[0]}", fontsize=9)
        axes[1, col].imshow(p_disp, cmap="gray" if p_disp.ndim == 2 else None)
        axes[1, col].set_title(f"processed {p_disp.shape[1]}x{p_disp.shape[0]}", fontsize=9)
        for r in (0, 1):
            axes[r, col].axis("off")
    fig.suptitle(f"{orig.parent.name} / ... (random sample, seed={seed})", fontsize=10)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig
