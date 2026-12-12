"""Central, reproducible configuration. All thresholds are overridable."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
)


@dataclass(frozen=True)
class DatasetConfig:
    mild_imbalance_ratio: float = 1.5    # max/min class size above this -> mild
    severe_imbalance_ratio: float = 3.0  # above this -> severe
    small_class_threshold: int = 500     # images/class below this -> augmentation advised


@dataclass(frozen=True)
class QualityConfig:
    # "relative": flag outliers vs. the dataset's own distribution (robust z-score).
    # "absolute": fixed thresholds below. Relative falls back to absolute on tiny datasets.
    mode: Literal["relative", "absolute"] = "relative"
    z_threshold: float = 3.0
    min_relative_deviation: float = 0.2  # outlier must also differ >=20% from the median
    min_samples_for_relative: int = 10
    # absolute fallbacks (NOT universal; tune per dataset)
    dark_below: float = 50.0
    bright_above: float = 205.0
    low_contrast_below: float = 25.0
    blur_below: float = 100.0
    flagged_fraction_for_recommendation: float = 0.05


@dataclass(frozen=True)
class DuplicateConfig:
    hamming_threshold: int = 5  # max pHash bit difference (of 64) to call near-duplicate
    hash_size: int = 32         # DCT input size; top-left 8x8 block is hashed


@dataclass(frozen=True)
class DimensionConfig:
    standard_sizes: tuple[int, ...] = (64, 96, 128, 160, 224, 256, 299, 384)
    aspect_spread_threshold: float = 1.3  # p95/p5 aspect ratio above this -> mixed shapes
    large_image_side: int = 256           # uniform images larger than this -> suggest downscaling


@dataclass(frozen=True)
class VisionLabConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    duplicates: DuplicateConfig = field(default_factory=DuplicateConfig)
    dimensions: DimensionConfig = field(default_factory=DimensionConfig)

    def to_dict(self) -> dict:
        return asdict(self)


# Agent settings (used from Phase 3). Model name is configurable: free-tier
# availability changes, so check Google AI Studio for current model ids.
LLM_MODEL_NAME = "gemini-2.5-flash"
LLM_TEMPERATURE = 0.0
MAX_AGENT_STEPS = 8


# ---------------------------------------------------------------------------
# Preprocessing pipeline configuration (Phase 2). Serializable => reproducible.
# ---------------------------------------------------------------------------
import json
from dataclasses import replace
from pathlib import Path

_RESIZE_MODES = ("direct", "pad")
_NORMALIZE_MODES = ("none", "zero_one", "minus_one_one", "imagenet")
_SAVE_FORMATS = ("png", "npy")


@dataclass(frozen=True)
class PreprocessingConfig:
    """User-selected operations. Every enhancement is OFF by default."""
    input_size: int = 224
    channels: int = 3                    # 3 = BGR on disk / RGB in arrays, 1 = grayscale
    resize: bool = True                  # skipped per-image when it already has the target size
    resize_mode: str = "direct"          # "direct" (may distort) | "pad" (letterbox, keeps aspect)
    pad_value: int = 0
    denoise: bool = False
    denoise_strength: float = 5.0
    gamma_correction: bool = False       # per-image gamma toward target_brightness
    target_brightness: float = 127.0
    clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    normalize: str = "zero_one"          # only baked into output when save_format="npy"
    save_format: str = "png"             # "png" = uint8 images; "npy" = normalized float32 arrays

    def __post_init__(self) -> None:
        if self.input_size < 8:
            raise ValueError("input_size must be >= 8")
        if self.channels not in (1, 3):
            raise ValueError("channels must be 1 or 3")
        if self.resize_mode not in _RESIZE_MODES:
            raise ValueError(f"resize_mode must be one of {_RESIZE_MODES}")
        if self.normalize not in _NORMALIZE_MODES:
            raise ValueError(f"normalize must be one of {_NORMALIZE_MODES}")
        if self.save_format not in _SAVE_FORMATS:
            raise ValueError(f"save_format must be one of {_SAVE_FORMATS}")
        if self.normalize == "imagenet" and self.channels != 3:
            raise ValueError("imagenet normalization requires channels=3")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PreprocessingConfig":
        return cls(**data)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_json(cls, path: str | Path) -> "PreprocessingConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def with_changes(self, **kwargs) -> "PreprocessingConfig":
        return replace(self, **kwargs)
