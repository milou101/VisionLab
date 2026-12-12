"""The five analysis tools, computed from a DatasetIndex (no further image reads).

Each function returns the same Pydantic model as its per-tool counterpart in tools/.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from config.settings import DatasetConfig, DimensionConfig, DuplicateConfig, QualityConfig
from core.scan import DatasetIndex
from schemas.report_schema import (DatasetStats, DimensionReport, DuplicateGroup, DuplicateReport,
                                   QualityReport)
from tools.dataset_tools import stats_from_counts
from tools.dimension_tools import dimension_report_from_sizes
from tools.quality_tools import quality_report_from_rows


def stats_from_index(index: DatasetIndex, config: DatasetConfig = DatasetConfig()) -> DatasetStats:
    per_class = {c: 0 for c in index.classes}
    for f in index.facts.values():
        per_class[f["cls"]] += 1
    extra = []
    if index.oversized:
        extra.append(f"{len(index.oversized)} image(s) exceed this server's size limit and were not analysed.")
    return stats_from_counts(Path(index.root), index.classes, per_class, list(index.unsupported),
                             list(index.corrupted) + list(index.oversized), Counter(index.format_counts),
                             index.total_files, config, extra)


def quality_from_index(index: DatasetIndex, config: QualityConfig = QualityConfig()) -> QualityReport:
    rows = []
    for rel, f in index.facts.items():
        rows.append((f["cls"], index.abs(rel), {
            "width": f["width"], "height": f["height"], "channels": f["channels"],
            "grayscale_like": f["gray_like"], "brightness": f["brightness"], "contrast": f["contrast"],
            "blur_score": f["blur"], "aspect_ratio": f["width"] / f["height"]}))
    return quality_report_from_rows(rows, config)


def dimensions_from_index(index: DatasetIndex, config: DimensionConfig = DimensionConfig()) -> DimensionReport:
    return dimension_report_from_sizes([(f["width"], f["height"]) for f in index.facts.values()], config)


# ---------------------------------------------------------------- near-duplicates
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def near_clusters_bruteforce(hashes: list[int], threshold: int) -> list[list[int]]:
    """Reference implementation: compare every pair (O(n^2))."""
    uf = _UF(len(hashes))
    arr = np.array(hashes, dtype=np.uint64)
    for i in range(len(hashes) - 1):
        dist = _POP[np.bitwise_xor(arr[i], arr[i + 1:]).view(np.uint8).reshape(-1, 8)].sum(axis=1)
        for j in np.nonzero(dist <= threshold)[0]:
            uf.union(i, i + 1 + int(j))
    return _clusters(uf, len(hashes))


def near_clusters_indexed(hashes: list[int], threshold: int) -> list[list[int]]:
    """Exact same clusters as brute force, without comparing every pair.

    Pigeonhole: split the 64 bits into (threshold + 1) chunks. Two hashes within `threshold`
    bit differences must agree exactly on at least one chunk, so only hashes that share a chunk
    value are ever compared. No pair within the threshold can be missed.
    """
    n = len(hashes)
    if n < 2:
        return []
    k = threshold + 1
    if k > 16 or n < 64:                          # tiny inputs / huge thresholds: brute force is fine
        return near_clusters_bruteforce(hashes, threshold)
    bounds = [round(i * 64 / k) for i in range(k + 1)]
    uf = _UF(n)
    for c in range(k):
        shift, width = bounds[c], bounds[c + 1] - bounds[c]
        mask = (1 << width) - 1
        buckets: dict[int, list[int]] = defaultdict(list)
        for i, h in enumerate(hashes):
            buckets[(h >> shift) & mask].append(i)
        for members in buckets.values():
            for a in range(len(members) - 1):
                ia = members[a]
                for ib in members[a + 1:]:
                    if uf.find(ia) != uf.find(ib) and _hamming(hashes[ia], hashes[ib]) <= threshold:
                        uf.union(ia, ib)
    return _clusters(uf, n)


def _clusters(uf: _UF, n: int) -> list[list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def duplicates_from_index(index: DatasetIndex, config: DuplicateConfig = DuplicateConfig()) -> DuplicateReport:
    root = Path(index.root)
    by_md5: dict[str, list[str]] = defaultdict(list)
    for rel, f in index.facts.items():
        by_md5[f["md5"]].append(rel)

    def group(rels: list[str]) -> DuplicateGroup:
        classes = [index.facts[r]["cls"] for r in rels]
        return DuplicateGroup(paths=[str(root / r) for r in rels], classes=classes,
                              cross_class=len(set(classes)) > 1)

    exact = [group(r) for r in by_md5.values() if len(r) > 1]
    reps = [r[0] for r in by_md5.values()]
    hashes = [int(index.facts[r]["phash"], 16) for r in reps]
    near = [group([reps[i] for i in idx]) for idx in near_clusters_indexed(hashes, config.hamming_threshold)]
    return DuplicateReport(
        num_images_hashed=len(index.facts), exact_groups=exact, near_groups=near,
        hamming_threshold=config.hamming_threshold,
        num_exact_redundant=sum(len(g.paths) - 1 for g in exact),
        num_near_redundant=sum(len(g.paths) - 1 for g in near),
        cross_class_groups=sum(g.cross_class for g in exact + near),
        unreadable_paths=list(index.corrupted) + list(index.oversized),
        notes=["Nothing was deleted. pHash can group visually similar but distinct images "
               "(e.g. burst shots, plain backgrounds); review groups before acting."])
