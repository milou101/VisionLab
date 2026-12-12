"""Charts for the VisionLab report. All functions return a matplotlib Figure (never call plt.show)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from agent.store import ResultStore
from tools.common import read_image, to_uint8

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def _classes(records) -> list[str]:
    return sorted({r.class_name for r in records})


def _rgb(path: str) -> np.ndarray:
    img = to_uint8(read_image(Path(path))) 
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)


def plot_class_distribution(store: ResultStore):
    s = store.stats
    names, counts = list(s.images_per_class), list(s.images_per_class.values())
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, counts, color=PALETTE[: len(names)])
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), str(c), ha="center", va="bottom")
    ax.set_title(f"Images per class (imbalance: {s.imbalance_level}"
                 + (f", ratio {s.imbalance_ratio}" if s.imbalance_ratio else "") + ")")
    ax.set_ylabel("Readable images")
    ax.grid(axis="y", alpha=0.25)
    return fig


def _hist_by_class(ax, records, attr: str, bins=30, log=False):
    values = np.array([getattr(r, attr) for r in records], dtype=float)
    if log:
        values = np.log10(np.maximum(values, 1e-6))
    edges = np.histogram_bin_edges(values, bins=bins)
    for i, cls in enumerate(_classes(records)[:6]):
        v = np.array([getattr(r, attr) for r in records if r.class_name == cls], dtype=float)
        v = np.log10(np.maximum(v, 1e-6)) if log else v
        ax.hist(v, bins=edges, alpha=0.6, label=cls, color=PALETTE[i])
    flagged = [i for i, r in enumerate(records) if r.flags]
    return values, flagged


def plot_brightness_distribution(store: ResultStore):
    q = store.quality
    fig, ax = plt.subplots(figsize=(7, 4))
    values, _ = _hist_by_class(ax, q.records, "brightness")
    ax.axvline(np.median(values), color="k", ls="--", lw=1, label=f"median {np.median(values):.1f}")
    dark = [r.brightness for r in q.records if "dark" in r.flags]
    bright = [r.brightness for r in q.records if "overexposed" in r.flags]
    ax.plot(dark + bright, [0] * (len(dark) + len(bright)), "rv", label="flagged")
    ax.set_title(f"Brightness (mean gray level) — dark: {q.flag_counts['dark']}, "
                 f"overexposed: {q.flag_counts['overexposed']} [{q.mode_used}]")
    ax.set_xlabel("Mean pixel intensity (0–255)"); ax.set_ylabel("Images"); ax.legend()
    return fig


def plot_blur_distribution(store: ResultStore):
    q = store.quality
    fig, ax = plt.subplots(figsize=(7, 4))
    values, _ = _hist_by_class(ax, q.records, "blur_score", log=True)
    ax.axvline(np.median(values), color="k", ls="--", lw=1, label=f"median {10 ** np.median(values):.1f}")
    flagged = [np.log10(max(r.blur_score, 1e-6)) for r in q.records if "blurry" in r.flags]
    ax.plot(flagged, [0] * len(flagged), "rv", label="flagged blurry")
    ax.set_title(f"Blur score (Laplacian variance, log scale) — flagged: {q.flag_counts['blurry']} [{q.mode_used}]")
    ax.set_xlabel("log10(Laplacian variance)  — lower = blurrier"); ax.set_ylabel("Images"); ax.legend()
    return fig


def plot_contrast_distribution(store: ResultStore):
    q = store.quality
    fig, ax = plt.subplots(figsize=(7, 4))
    values, _ = _hist_by_class(ax, q.records, "contrast")
    ax.axvline(np.median(values), color="k", ls="--", lw=1, label=f"median {np.median(values):.1f}")
    ax.set_title(f"Contrast (std of gray levels) — low-contrast flagged: {q.flag_counts['low_contrast']}")
    ax.set_xlabel("Std of pixel intensity"); ax.set_ylabel("Images"); ax.legend()
    return fig


def plot_dimension_distribution(store: ResultStore):
    recs = store.quality.records
    sizes = Counter((r.width, r.height) for r in recs)
    top = sizes.most_common(8)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.barh([f"{w}x{h}" for (w, h), _ in top][::-1], [c for _, c in top][::-1], color=PALETTE[0])
    a1.set_title(f"Image sizes ({len(sizes)} distinct)"); a1.set_xlabel("Images")
    ar = np.array([r.aspect_ratio for r in recs])
    a2.hist(ar, bins=20, color=PALETTE[1])
    a2.set_title(f"Aspect ratio (w/h) — median {np.median(ar):.2f}"); a2.set_xlabel("w / h"); a2.set_ylabel("Images")
    fig.tight_layout()
    return fig


def plot_extremes(store: ResultStore, metric: str = "blur_score", n: int = 4):
    """Lowest-n and highest-n images by a metric, to eyeball what the numbers mean."""
    recs = sorted(store.quality.records, key=lambda r: getattr(r, metric))
    rows = [("lowest", recs[:n]), ("highest", recs[-n:][::-1])]
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.4), squeeze=False)
    for r_i, (label, group) in enumerate(rows):
        for c_i in range(n):
            ax = axes[r_i, c_i]; ax.axis("off")
            if c_i < len(group):
                r = group[c_i]
                ax.imshow(_rgb(r.path))
                ax.set_title(f"{label} {metric}\n{getattr(r, metric):.1f} · {r.class_name}", fontsize=8)
    fig.suptitle(f"Extreme examples by {metric}"); fig.tight_layout()
    return fig


def plot_duplicate_examples(store: ResultStore, max_groups: int = 3, per_group: int = 4):
    d = store.duplicates
    groups = [("exact", g) for g in d.exact_groups] + [("near", g) for g in d.near_groups]
    groups.sort(key=lambda t: (not t[1].cross_class, t[0] != "exact"))  # cross-class first
    groups = groups[:max_groups]
    if not groups:
        return None
    fig, axes = plt.subplots(len(groups), per_group, figsize=(3 * per_group, 3.2 * len(groups)), squeeze=False)
    for r_i, (kind, g) in enumerate(groups):
        for c_i in range(per_group):
            ax = axes[r_i, c_i]; ax.axis("off")
            if c_i < len(g.paths):
                ax.imshow(_rgb(g.paths[c_i]))
                ax.set_title(f"{kind} · {g.classes[c_i]}" + (" (cross-class)" if g.cross_class else ""), fontsize=8)
    fig.suptitle("Duplicate groups (cross-class groups shown first)"); fig.tight_layout()
    return fig


def make_all_plots(store: ResultStore, out_dir: str | Path, progress=None) -> dict[str, Path]:
    """Create every available chart as PNG. Charts needing an analysis that did not run are skipped."""
    matplotlib.rcParams["figure.dpi"] = 100
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    jobs = []
    if store.stats:
        jobs.append(("class_distribution", lambda: plot_class_distribution(store)))
    if store.quality:
        jobs += [("brightness_distribution", lambda: plot_brightness_distribution(store)),
                 ("blur_distribution", lambda: plot_blur_distribution(store)),
                 ("contrast_distribution", lambda: plot_contrast_distribution(store)),
                 ("dimension_distribution", lambda: plot_dimension_distribution(store)),
                 ("blur_extremes", lambda: plot_extremes(store, "blur_score")),
                 ("brightness_extremes", lambda: plot_extremes(store, "brightness"))]
    if store.duplicates:
        jobs.append(("duplicate_examples", lambda: plot_duplicate_examples(store)))
    paths: dict[str, Path] = {}
    for k, (name, fn) in enumerate(jobs):
        if progress:
            progress(k, len(jobs), name)
        try:
            fig = fn()
            if fig is None:
                continue
            path = out / f"{name}.png"
            fig.savefig(path, dpi=130, bbox_inches="tight")
            plt.close(fig)
            paths[name] = path
        except Exception as exc:  # one broken chart must not kill the run
            print(f"[plots] {name} skipped: {type(exc).__name__}: {exc}")
    return paths
