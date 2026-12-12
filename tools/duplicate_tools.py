"""Tool 3: Duplicate Image Detector (exact hashing + perceptual hashing). Never deletes."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from config.settings import DuplicateConfig
from schemas.report_schema import DuplicateGroup, DuplicateReport
from tools.common import iter_supported_images, read_image, to_gray, validate_dataset_dir

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_hash(img: np.ndarray, hash_size: int = 32) -> int:
    """64-bit DCT pHash: top-left 8x8 DCT block thresholded at its median (DC excluded)."""
    gray = cv2.resize(to_gray(img), (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(gray.astype(np.float32))[:8, :8].flatten()
    median = np.median(dct[1:])
    bits = dct > median
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def _make_group(paths: list[Path], root: Path) -> DuplicateGroup:
    classes = [p.relative_to(root).parts[0] for p in paths]
    return DuplicateGroup(paths=[str(p) for p in paths], classes=classes,
                          cross_class=len(set(classes)) > 1)


def find_duplicates(dataset_dir: str | Path,
                    config: DuplicateConfig = DuplicateConfig()) -> DuplicateReport:
    """Exact duplicates via MD5; near-duplicates via pHash Hamming distance + union-find.

    Near groups are computed over one representative per exact group, so they contain
    images that are similar but NOT byte-identical.
    """
    root = validate_dataset_dir(dataset_dir)
    by_md5: dict[str, list[Path]] = defaultdict(list)
    unreadable: list[str] = []
    imgs: dict[Path, int] = {}

    for _, path in iter_supported_images(root):
        img = read_image(path)
        if img is None:
            unreadable.append(str(path))
            continue
        by_md5[file_md5(path)].append(path)
        imgs[path] = perceptual_hash(img, config.hash_size)

    exact_groups = [_make_group(ps, root) for ps in by_md5.values() if len(ps) > 1]

    reps = [ps[0] for ps in by_md5.values()]
    hashes = np.array([imgs[p] for p in reps], dtype=np.uint64)
    uf = _UnionFind(len(reps))
    for i in range(len(reps) - 1):
        xor = np.bitwise_xor(hashes[i], hashes[i + 1:])
        dist = _POPCOUNT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        for j in np.nonzero(dist <= config.hamming_threshold)[0]:
            uf.union(i, i + 1 + int(j))

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(len(reps)):
        clusters[uf.find(i)].append(i)
    near_groups = [_make_group([reps[i] for i in idx], root)
                   for idx in clusters.values() if len(idx) > 1]

    return DuplicateReport(
        num_images_hashed=len(imgs), exact_groups=exact_groups, near_groups=near_groups,
        hamming_threshold=config.hamming_threshold,
        num_exact_redundant=sum(len(g.paths) - 1 for g in exact_groups),
        num_near_redundant=sum(len(g.paths) - 1 for g in near_groups),
        cross_class_groups=sum(g.cross_class for g in exact_groups + near_groups),
        unreadable_paths=unreadable,
        notes=["Nothing was deleted. pHash can group visually similar but distinct images "
               "(e.g. burst shots, plain backgrounds); review groups before acting.",
               "Near-duplicate search is O(n^2); fine for thousands of images, slow for 100k+."],
    )
