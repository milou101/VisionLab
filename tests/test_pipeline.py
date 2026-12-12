import hashlib
import json

import cv2
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from config.settings import PreprocessingConfig
from preprocessing import transformations as T
from preprocessing.pipeline import (config_from_plan, preprocess_to_array, run_pipeline,
                                    zip_directory)
from preprocessing.visualize import plot_before_after
from schemas.report_schema import PreprocessingPlan, Recommendation


def snapshot(root):
    return {str(p): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


def test_pipeline_basic_and_originals_untouched(synthetic_dataset, tmp_path):
    before = snapshot(synthetic_dataset)
    cfg = PreprocessingConfig(input_size=32)
    res = run_pipeline(synthetic_dataset, tmp_path / "out", cfg)
    assert snapshot(synthetic_dataset) == before
    assert res.num_processed == 30                       # 17 + 13 readable images
    assert len(res.skipped_unreadable) == 1
    assert res.operation_counts["resize_direct"] == 30
    for p in (tmp_path / "out").rglob("*.png"):
        assert cv2.imread(str(p)).shape == (32, 32, 3)
    manifest = json.loads((tmp_path / "out" / "preprocessing_manifest.json").read_text())
    assert manifest["config"]["input_size"] == 32 and manifest["num_processed"] == 30


def test_resize_skipped_when_already_target_size(synthetic_dataset, tmp_path):
    res = run_pipeline(synthetic_dataset, tmp_path / "out", PreprocessingConfig(input_size=64))
    assert "resize_direct" not in res.operation_counts


def test_enhancements_are_opt_in(synthetic_dataset, tmp_path):
    off = run_pipeline(synthetic_dataset, tmp_path / "a", PreprocessingConfig(input_size=64))
    on = run_pipeline(synthetic_dataset, tmp_path / "b",
                      PreprocessingConfig(input_size=64, clahe=True, gamma_correction=True))
    assert "clahe" not in off.operation_counts and on.operation_counts["clahe"] == 30


def test_exclusion_and_overwrite_guard(synthetic_dataset, tmp_path):
    skip = {str(synthetic_dataset / "class_a" / "a0_copy.png")}
    res = run_pipeline(synthetic_dataset, tmp_path / "out", PreprocessingConfig(input_size=32),
                       exclude_paths=skip)
    assert res.num_processed == 29 and len(res.skipped_excluded) == 1
    with pytest.raises(FileExistsError):
        run_pipeline(synthetic_dataset, tmp_path / "out", PreprocessingConfig(input_size=32))


def test_output_must_be_outside_dataset(synthetic_dataset):
    with pytest.raises(ValueError):
        run_pipeline(synthetic_dataset, synthetic_dataset / "processed", PreprocessingConfig())


def test_pad_resize_keeps_aspect():
    img = np.full((40, 80, 3), 200, np.uint8)
    out = T.resize_image(img, 32, "pad")
    assert out.shape == (32, 32, 3)
    assert out[0].max() == 0 and out[16].min() == 200   # padded top row, image middle row


def test_channels_and_alpha():
    rgba = np.zeros((8, 8, 4), np.uint8)                # fully transparent -> white
    assert T.ensure_channels(rgba, 3).min() == 255
    assert T.ensure_channels(np.zeros((8, 8), np.uint8), 3).shape == (8, 8, 3)
    assert T.ensure_channels(np.zeros((8, 8, 3), np.uint8), 1).ndim == 2


def test_normalize():
    img = np.full((4, 4, 3), 255, np.uint8)
    z = T.normalize_image(img, "zero_one")
    assert z.dtype == np.float32 and z.max() == 1.0
    assert T.normalize_image(img, "minus_one_one").min() == 1.0
    assert T.normalize_image(img, "imagenet").shape == (4, 4, 3)
    with pytest.raises(ValueError):
        T.normalize_image(np.zeros((4, 4), np.uint8), "imagenet")


def test_npy_output_and_array_helper(synthetic_dataset, tmp_path):
    cfg = PreprocessingConfig(input_size=32, save_format="npy", normalize="imagenet")
    res = run_pipeline(synthetic_dataset, tmp_path / "out", cfg)
    arr = np.load(next((tmp_path / "out").rglob("*.npy")))
    assert arr.shape == (32, 32, 3) and arr.dtype == np.float32
    assert res.operation_counts["normalize_imagenet"] == 30
    assert preprocess_to_array(np.zeros((50, 50, 3), np.uint8), cfg).shape == (32, 32, 3)


def test_config_roundtrip_and_validation(tmp_path):
    cfg = PreprocessingConfig(input_size=128, clahe=True)
    cfg.save_json(tmp_path / "c.json")
    assert PreprocessingConfig.load_json(tmp_path / "c.json") == cfg
    with pytest.raises(ValueError):
        PreprocessingConfig(channels=1, normalize="imagenet")


def test_config_from_plan():
    plan = PreprocessingPlan(suggested_input_size=224, suggested_channels=3, limitations=[],
                             recommendations=[Recommendation(operation="x", category="optional",
                                                             status="recommended", rationale="r")])
    cfg = config_from_plan(plan, {"resize_to_fixed_input_size", "pixel_normalization"})
    assert cfg.resize and not cfg.clahe and cfg.normalize == "zero_one"
    cfg2 = config_from_plan(plan, {"contrast_enhancement_clahe"})
    assert cfg2.clahe and not cfg2.resize and cfg2.normalize == "none"


def test_visual_and_zip(synthetic_dataset, tmp_path):
    run_pipeline(synthetic_dataset, tmp_path / "out", PreprocessingConfig(input_size=32))
    fig = plot_before_after(synthetic_dataset, tmp_path / "out", n=3, save_path=tmp_path / "ba.png")
    assert (tmp_path / "ba.png").exists() and len(fig.axes) == 6
    assert zip_directory(tmp_path / "out", tmp_path / "zipped").endswith(".zip")
