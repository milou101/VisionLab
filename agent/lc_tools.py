"""LangChain tool wrappers around the pure CV functions (Phase 3).

Design choices
- The dataset directory is bound in a closure, so the LLM cannot pass arbitrary paths.
- Tools return compact JSON summaries; full results are kept in the ResultStore.
- Tools never raise to the model: failures come back as {"error": ...} so the agent can adapt.
- Re-running a tool with identical arguments returns the cached summary (saves time/LLM calls).
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Callable, Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent import summaries as S
from agent.store import ResultStore
from config.settings import DimensionConfig, DuplicateConfig, QualityConfig
from core import index_tools as IT
from tools.dataset_tools import inspect_dataset_structure
from tools.dimension_tools import analyze_dimensions
from tools.duplicate_tools import find_duplicates
from tools.preprocessing_tools import recommend_preprocessing
from tools.quality_tools import analyze_image_quality


# ---- argument schemas (what the LLM sees) ---------------------------------
class InspectArgs(BaseModel):
    max_examples: int = Field(5, ge=0, le=20, description="Max example bad-file paths to list.")


class QualityArgs(BaseModel):
    mode: Optional[Literal["relative", "absolute"]] = Field(
        None, description="'relative' flags outliers vs. this dataset's own distribution "
        "(preferred). 'absolute' uses fixed thresholds. Omit to use the configured default.")
    z_threshold: Optional[float] = Field(None, ge=1.0, le=10.0, description="Robust z-score cutoff (relative mode). Omit for default.")
    dark_below: Optional[float] = Field(None, description="Absolute mode: mean brightness below this is dark.")
    bright_above: Optional[float] = Field(None, description="Absolute mode: mean brightness above this is overexposed.")
    low_contrast_below: Optional[float] = Field(None, description="Absolute mode: contrast (std) below this.")
    blur_below: Optional[float] = Field(None, description="Absolute mode: Laplacian variance below this is blurry.")


class DuplicateArgs(BaseModel):
    hamming_threshold: Optional[int] = Field(None, ge=0, le=16, description="Max pHash bit distance (of 64) for "
                                             "near-duplicates. Lower = stricter. Omit for default.")


class DimensionArgs(BaseModel):
    top_n_sizes: int = Field(5, ge=1, le=20, description="How many most common sizes to list.")


class RecommendArgs(BaseModel):
    target_input_size: Optional[int] = Field(None, ge=16, le=1024,
                                             description="Override the CNN input size (e.g. 224) if the user specified one.")


def make_tools(store: ResultStore) -> list[StructuredTool]:
    """Build the five LangChain tools bound to one dataset/ResultStore."""
    root = store.dataset_dir

    def run(name: str, args: dict, compute: Callable[[], dict]) -> str:
        started = time.time()
        try:
            if store._last_args.get(name) == args and getattr(store, _ATTR[name]) is not None:
                store.record(name, args, "cached", started, "identical call; returned cached summary")
                return json.dumps({"cached": True, **_SUMMARY[name](store, args)}, default=str)
            summary = compute()
            store._last_args[name] = args
            store.record(name, args, "ok", started)
            return json.dumps(summary, default=str)
        except Exception as exc:  # tools must not crash the agent loop
            store.record(name, args, "error", started, f"{type(exc).__name__}: {exc}")
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    _ATTR = {"inspect_dataset_structure": "stats", "analyze_image_quality": "quality",
             "find_duplicates": "duplicates", "analyze_dimensions": "dimensions",
             "recommend_preprocessing": "plan"}
    _SUMMARY = {
        "inspect_dataset_structure": lambda s, a: S.summarize_stats(s.stats, root, a.get("max_examples", 5)),
        "analyze_image_quality": lambda s, a: S.summarize_quality(s.quality, root),
        "find_duplicates": lambda s, a: S.summarize_duplicates(s.duplicates, root),
        "analyze_dimensions": lambda s, a: S.summarize_dimensions(s.dimensions, a.get("top_n_sizes", 5)),
        "recommend_preprocessing": lambda s, a: S.summarize_plan(s.plan),
    }

    def inspect_tool(max_examples: int = 5) -> str:
        def compute():
            store.stats = (IT.stats_from_index(store.index) if store.index is not None
                           else inspect_dataset_structure(root))
            return S.summarize_stats(store.stats, root, max_examples)
        return run("inspect_dataset_structure", {"max_examples": max_examples}, compute)

    def quality_tool(mode=None, z_threshold=None, dark_below=None,
                     bright_above=None, low_contrast_below=None, blur_below=None) -> str:
        mode = mode or store.quality_cfg.mode
        z_threshold = store.quality_cfg.z_threshold if z_threshold is None else z_threshold
        args = {"mode": mode, "z_threshold": z_threshold, "dark_below": dark_below,
                "bright_above": bright_above, "low_contrast_below": low_contrast_below,
                "blur_below": blur_below}

        def compute():
            overrides = {k: v for k, v in args.items() if v is not None}
            cfg = replace(store.quality_cfg, **overrides)
            store.quality = (IT.quality_from_index(store.index, cfg) if store.index is not None
                             else analyze_image_quality(root, cfg))
            return S.summarize_quality(store.quality, root)
        return run("analyze_image_quality", args, compute)

    def duplicates_tool(hamming_threshold=None) -> str:
        hamming_threshold = store.dup_cfg.hamming_threshold if hamming_threshold is None else hamming_threshold

        def compute():
            cfg = replace(store.dup_cfg, hamming_threshold=hamming_threshold)
            store.duplicates = (IT.duplicates_from_index(store.index, cfg) if store.index is not None
                                else find_duplicates(root, cfg))
            return S.summarize_duplicates(store.duplicates, root)
        return run("find_duplicates", {"hamming_threshold": hamming_threshold}, compute)

    def dimensions_tool(top_n_sizes: int = 5) -> str:
        def compute():
            store.dimensions = (IT.dimensions_from_index(store.index) if store.index is not None
                                else analyze_dimensions(root, DimensionConfig()))
            return S.summarize_dimensions(store.dimensions, top_n_sizes)
        return run("analyze_dimensions", {"top_n_sizes": top_n_sizes}, compute)

    def recommend_tool(target_input_size: int | None = None) -> str:
        args = {"target_input_size": target_input_size}
        missing = store.missing_for_plan()
        if missing:
            store.record("recommend_preprocessing", args, "error", time.time(),
                         f"missing prerequisites: {missing}")
            return json.dumps({"error": "Run these tools first, then retry.", "missing_tools": missing})

        def compute():
            plan = recommend_preprocessing(store.stats, store.quality, store.duplicates,
                                           store.dimensions, target_input_size=target_input_size)
            store.plan = plan
            return S.summarize_plan(plan)
        return run("recommend_preprocessing", args, compute)

    def build(func, name, description, schema):
        return StructuredTool.from_function(func=func, name=name, description=description,
                                            args_schema=schema)

    return [
        build(inspect_tool, "inspect_dataset_structure",
              "Count images and classes, class balance, empty classes, corrupted and unsupported files. "
              "Use for questions about dataset structure, size or class imbalance.", InspectArgs),
        build(quality_tool, "analyze_image_quality",
              "Measure brightness, contrast and blur (Laplacian variance) per image and flag outliers "
              "(dark, overexposed, low contrast, blurry). Use for image quality questions. Prefer "
              "mode='relative' because no universal threshold exists.", QualityArgs),
        build(duplicates_tool, "find_duplicates",
              "Find exact duplicates (file hash) and near-duplicates (perceptual hash), including groups "
              "spanning different classes. Use for duplicate or data-leakage questions. Never deletes.",
              DuplicateArgs),
        build(dimensions_tool, "analyze_dimensions",
              "Analyze image width/height and aspect ratios, and suggest a CNN input size. Use to decide "
              "whether resizing is needed.", DimensionArgs),
        build(recommend_tool, "recommend_preprocessing",
              "Produce evidence-based preprocessing recommendations (necessary vs optional vs "
              "augmentation). REQUIRES the four analysis tools above to have run first. Call it last.",
              RecommendArgs),
    ]
