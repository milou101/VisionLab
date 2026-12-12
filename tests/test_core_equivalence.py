"""The fast single-pass engine must give the same answers as the original per-tool scanners."""
import random

import cv2
import numpy as np
import pytest

from config.settings import DuplicateConfig, QualityConfig
from core.index_tools import (dimensions_from_index, duplicates_from_index, near_clusters_bruteforce,
                              near_clusters_indexed, quality_from_index, stats_from_index)
from core.scan import ScanCancelled, scan_dataset
from tools.dataset_tools import inspect_dataset_structure
from tools.dimension_tools import analyze_dimensions
from tools.duplicate_tools import find_duplicates
from tools.quality_tools import analyze_image_quality


@pytest.fixture
def index(synthetic_dataset):
    return scan_dataset(synthetic_dataset, workers=2)


def test_stats_identical(synthetic_dataset, index):
    assert stats_from_index(index).model_dump() == inspect_dataset_structure(synthetic_dataset).model_dump()


@pytest.mark.parametrize("cfg", [QualityConfig(), QualityConfig(mode="absolute"), QualityConfig(z_threshold=2.0)])
def test_quality_identical(synthetic_dataset, index, cfg):
    a, b = quality_from_index(index, cfg), analyze_image_quality(synthetic_dataset, cfg)
    assert a.flag_counts == b.flag_counts and a.flagged_paths == b.flagged_paths
    assert [r.path for r in a.records] == [r.path for r in b.records]
    for ra, rb in zip(a.records, b.records):
        assert ra.flags == rb.flags and ra.channels == rb.channels and ra.grayscale_like == rb.grayscale_like
        for k in ("brightness", "contrast", "blur_score", "aspect_ratio"):
            assert getattr(ra, k) == pytest.approx(getattr(rb, k), rel=1e-12)


def test_dimensions_identical(synthetic_dataset, index):
    assert dimensions_from_index(index).model_dump() == analyze_dimensions(synthetic_dataset).model_dump()


@pytest.mark.parametrize("thr", [0, 2, 5, 8])
def test_duplicates_identical(synthetic_dataset, index, thr):
    a = duplicates_from_index(index, DuplicateConfig(hamming_threshold=thr))
    b = find_duplicates(synthetic_dataset, DuplicateConfig(hamming_threshold=thr))
    da, db = a.model_dump(), b.model_dump()
    da.pop("notes"); db.pop("notes")          # legacy note about O(n^2) no longer applies
    assert da == db


@pytest.mark.parametrize("thr", [0, 1, 3, 5, 8, 12])
def test_pigeonhole_clusters_match_bruteforce(thr):
    rng = random.Random(thr)
    base = [rng.getrandbits(64) for _ in range(400)]
    hashes = list(base)
    for i in range(0, 400, 7):                       # plant near-duplicates at random distances <= thr+2
        h = base[i]
        for bit in rng.sample(range(64), rng.randint(0, thr + 2)):
            h ^= 1 << bit
        hashes.append(h)
    assert near_clusters_indexed(hashes, thr) == near_clusters_bruteforce(hashes, thr)


def test_cache_reuse_and_invalidation(synthetic_dataset, tmp_path):
    cache = tmp_path / "idx.json"
    first = scan_dataset(synthetic_dataset, cache_path=cache)
    second = scan_dataset(synthetic_dataset, cache_path=cache)
    assert first.info["reused_from_cache"] == 0 and second.info["reused_from_cache"] == len(second.facts)
    assert first.facts == second.facts
    target = synthetic_dataset / "class_b" / "b0.png"
    cv2.imwrite(str(target), np.full((64, 64, 3), 7, np.uint8))     # changed file must be re-measured
    third = scan_dataset(synthetic_dataset, cache_path=cache)
    assert third.info["reused_from_cache"] == len(third.facts) - 1


def test_progress_cancel_and_oversized(synthetic_dataset):
    events = []
    scan_dataset(synthetic_dataset, progress=events.append, workers=2)
    scans = [e for e in events if e["stage"] == "scan"]
    assert scans[-1]["done"] == scans[-1]["total"] == 30 + 1 and scans[-1]["unreadable"] == 1
    with pytest.raises(ScanCancelled):
        scan_dataset(synthetic_dataset, cancel=lambda: True)
    idx = scan_dataset(synthetic_dataset, max_pixels=100)             # everything "too large"
    assert len(idx.oversized) == 30 and not idx.facts
    assert "exceed this server's size limit" in " ".join(stats_from_index(idx).warnings)
