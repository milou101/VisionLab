"""Pydantic result models: compact, JSON-serializable, no image arrays."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


# ---- Tool 1 ---------------------------------------------------------------
class DatasetStats(BaseModel):
    dataset_dir: str
    num_classes: int
    total_files: int
    total_valid_images: int
    images_per_class: dict[str, int]          # valid, readable images
    empty_classes: list[str]
    unsupported_files: list[str]
    corrupted_files: list[str]
    format_counts: dict[str, int]
    imbalance_ratio: float | None             # max/min over non-empty classes
    imbalance_level: Literal["balanced", "mild", "severe", "n/a"]
    min_class: str | None = None
    max_class: str | None = None
    warnings: list[str] = Field(default_factory=list)


# ---- Tool 2 ---------------------------------------------------------------
class ImageQualityRecord(BaseModel):
    path: str
    class_name: str
    width: int
    height: int
    channels: int
    grayscale_like: bool
    brightness: float
    contrast: float
    blur_score: float
    aspect_ratio: float
    flags: list[str] = Field(default_factory=list)


class MetricSummary(BaseModel):
    mean: float
    std: float
    min: float
    p5: float
    median: float
    p95: float
    max: float


class QualityReport(BaseModel):
    num_analyzed: int
    mode_used: Literal["relative", "absolute"]
    thresholds_used: dict[str, Any]
    summaries: dict[str, MetricSummary]
    flag_counts: dict[str, int]
    flag_fractions: dict[str, float]
    flagged_paths: dict[str, list[str]]
    records: list[ImageQualityRecord]
    notes: list[str] = Field(default_factory=list)


# ---- Tool 3 ---------------------------------------------------------------
class DuplicateGroup(BaseModel):
    paths: list[str]
    classes: list[str]
    cross_class: bool


class DuplicateReport(BaseModel):
    num_images_hashed: int
    exact_groups: list[DuplicateGroup]
    near_groups: list[DuplicateGroup]          # similar but not byte-identical
    hamming_threshold: int
    num_exact_redundant: int                   # files beyond the first in each group
    num_near_redundant: int
    cross_class_groups: int
    unreadable_paths: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ---- Tool 4 ---------------------------------------------------------------
class DimensionReport(BaseModel):
    num_images: int
    width: MetricSummary
    height: MetricSummary
    num_unique_sizes: int
    top_sizes: list[tuple[str, int]]           # ("WxH", count)
    aspect_ratio: MetricSummary
    aspect_spread: float                       # p95 / p5
    all_same_size: bool
    resizing_needed: bool
    suggested_input_size: int
    fraction_smaller_than_suggested: float
    notes: list[str] = Field(default_factory=list)


# ---- Tool 5 ---------------------------------------------------------------
class Recommendation(BaseModel):
    operation: str
    category: Literal["necessary", "optional", "augmentation", "dataset_problem"]
    status: Literal["recommended", "not_needed", "needs_review"]
    rationale: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    executed: bool = False                     # recommendations are never "executed" here


class PreprocessingPlan(BaseModel):
    suggested_input_size: int
    suggested_channels: int
    recommendations: list[Recommendation]
    limitations: list[str]


# ---- Agent / report models (Phase 4) -----------------------------------------
class RequestIntent(BaseModel):
    """What the user's request needs. Filled by the LLM (or a keyword fallback)."""
    needs_structure: bool = Field(False, description="Class counts, imbalance, corrupted/empty items.")
    needs_quality: bool = Field(False, description="Blur, brightness, contrast problems.")
    needs_duplicates: bool = Field(False, description="Exact/near duplicates, data leakage.")
    needs_dimensions: bool = Field(False, description="Image sizes, aspect ratios, resizing.")
    needs_recommendations: bool = Field(False, description="Preprocessing advice or CNN readiness; "
                                        "implies all four analyses.")
    target_input_size: int | None = Field(None, description="CNN input size if the user stated one (e.g. 224).")
    focus: str = Field("", description="One short sentence: what the user wants to know.")


class RequestPlan(RequestIntent):
    source: Literal["llm", "heuristic"] = "llm"


class ReportNarrative(BaseModel):
    executive_summary: str = Field(description="At most 110 words: overall picture, grounded in the facts given.")
    direct_answer: str = Field(description="At most 110 words: answer the user's specific request.")


class ReadinessItem(BaseModel):
    aspect: str
    level: Literal["ok", "warning", "problem", "not_analyzed"]
    note: str


class FinalReport(BaseModel):
    user_request: str
    dataset_dir: str
    generated_utc: str
    request_plan: RequestPlan
    analyses_run: list[str]
    analyses_not_run: list[str]
    executive_summary: str = ""
    direct_answer: str = ""
    narrative_source: Literal["llm", "fallback"] = "fallback"
    dataset_overview: dict[str, Any] | None = None
    images_per_class: dict[str, int] | None = None
    class_imbalance: dict[str, Any] | None = None
    quality_statistics: dict[str, Any] | None = None
    duplicate_results: dict[str, Any] | None = None
    dimension_analysis: dict[str, Any] | None = None
    readiness: list[ReadinessItem] = Field(default_factory=list)
    identified_problems: list[str] = Field(default_factory=list)
    recommended_preprocessing: list[Recommendation] | None = None
    optional_improvements: list[str] = Field(default_factory=list)
    suggested_cnn_input: dict[str, Any] | None = None
    limitations: list[str] = Field(default_factory=list)
    operations_executed: list[str] = Field(default_factory=list)  # filled only by the pipeline
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
