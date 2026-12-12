import pytest
from tools.dataset_tools import inspect_dataset_structure
from tools.duplicate_tools import find_duplicates
from tools.dimension_tools import analyze_dimensions


def test_structure(synthetic_dataset):
    s = inspect_dataset_structure(synthetic_dataset)
    assert s.num_classes == 3
    assert s.empty_classes == ["empty_c"]
    assert len(s.corrupted_files) == 1 and len(s.unsupported_files) == 1
    assert s.images_per_class["class_a"] == 17 and s.images_per_class["class_b"] == 13
    assert s.imbalance_level == "balanced"


def test_missing_dir():
    with pytest.raises(FileNotFoundError):
        inspect_dataset_structure("/nonexistent/path")


def test_duplicates(synthetic_dataset):
    d = find_duplicates(synthetic_dataset)
    assert len(d.exact_groups) == 1 and d.num_exact_redundant == 1
    assert any(any("near_a2" in p for p in g.paths) and g.cross_class for g in d.near_groups)
    assert (synthetic_dataset / "class_a" / "a0_copy.png").exists()  # never deleted


def test_dimensions(synthetic_dataset):
    r = analyze_dimensions(synthetic_dataset)
    assert r.all_same_size and not r.resizing_needed and r.suggested_input_size == 64
