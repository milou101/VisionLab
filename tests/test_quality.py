from config.settings import QualityConfig
from tools.quality_tools import analyze_image_quality, robust_z
import numpy as np


def test_flags_relative(synthetic_dataset):
    q = analyze_image_quality(synthetic_dataset)
    assert q.mode_used == "relative"
    assert any("blurry.png" in p for p in q.flagged_paths["blurry"])
    assert any("dark.png" in p for p in q.flagged_paths["dark"])
    assert q.flag_counts["overexposed"] == 0


def test_absolute_mode(synthetic_dataset):
    q = analyze_image_quality(synthetic_dataset, QualityConfig(mode="absolute"))
    assert q.mode_used == "absolute" and q.flag_counts["dark"] >= 1


def test_robust_z_constant():
    assert (robust_z(np.ones(20)) == 0).all()
