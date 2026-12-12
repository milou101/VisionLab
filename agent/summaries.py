"""Compact, LLM-friendly summaries of full tool results (token-cheap, no per-image dumps)."""
from __future__ import annotations

from pathlib import Path

from schemas.report_schema import (DatasetStats, DimensionReport, DuplicateReport,
                                   PreprocessingPlan, QualityReport)


def _rel(path: str, root: str) -> str:
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return path


def _r(x: float, nd: int = 2) -> float:
    return round(float(x), nd)


def summarize_stats(s: DatasetStats, root: str, k: int = 5) -> dict:
    return {
        "num_classes": s.num_classes, "total_files": s.total_files,
        "total_valid_images": s.total_valid_images, "images_per_class": s.images_per_class,
        "format_counts": s.format_counts, "empty_classes": s.empty_classes,
        "imbalance_ratio": s.imbalance_ratio, "imbalance_level": s.imbalance_level,
        "num_corrupted": len(s.corrupted_files),
        "corrupted_examples": [_rel(p, root) for p in s.corrupted_files[:k]],
        "num_unsupported": len(s.unsupported_files),
        "unsupported_examples": [_rel(p, root) for p in s.unsupported_files[:k]],
        "warnings": s.warnings,
    }


def summarize_quality(q: QualityReport, root: str, k: int = 3) -> dict:
    return {
        "num_analyzed": q.num_analyzed, "mode_used": q.mode_used,
        "thresholds_used": {a: _r(b, 3) for a, b in q.thresholds_used.items()},
        "metric_summaries": {m: {f: _r(v) for f, v in s.model_dump().items()}
                             for m, s in q.summaries.items()},
        "flag_counts": q.flag_counts, "flag_fractions": q.flag_fractions,
        "flagged_examples": {f: [_rel(p, root) for p in ps[:k]]
                             for f, ps in q.flagged_paths.items() if ps},
        "num_grayscale_like": sum(r.grayscale_like for r in q.records),
        "channel_counts": {str(c): sum(r.channels == c for r in q.records)
                           for c in sorted({r.channels for r in q.records})},
        "notes": q.notes,
    }


def summarize_duplicates(d: DuplicateReport, root: str, k: int = 3) -> dict:
    def ex(groups):
        return [{"files": [_rel(p, root) for p in g.paths[:4]], "n": len(g.paths),
                 "cross_class": g.cross_class} for g in groups[:k]]
    return {
        "num_images_hashed": d.num_images_hashed, "hamming_threshold": d.hamming_threshold,
        "num_exact_groups": len(d.exact_groups), "num_exact_redundant_files": d.num_exact_redundant,
        "num_near_groups": len(d.near_groups), "num_near_redundant_files": d.num_near_redundant,
        "cross_class_groups": d.cross_class_groups,
        "exact_examples": ex(d.exact_groups), "near_examples": ex(d.near_groups),
        "unreadable": len(d.unreadable_paths), "notes": d.notes,
    }


def summarize_dimensions(r: DimensionReport, top_n: int = 5) -> dict:
    return {
        "num_images": r.num_images, "num_unique_sizes": r.num_unique_sizes,
        "top_sizes": r.top_sizes[:top_n], "all_same_size": r.all_same_size,
        "resizing_needed": r.resizing_needed,
        "width": {f: _r(v) for f, v in r.width.model_dump().items()},
        "height": {f: _r(v) for f, v in r.height.model_dump().items()},
        "aspect_spread_p95_over_p5": r.aspect_spread,
        "suggested_input_size": r.suggested_input_size,
        "fraction_smaller_than_suggested": r.fraction_smaller_than_suggested, "notes": r.notes,
    }


def summarize_plan(p: PreprocessingPlan) -> dict:
    return {
        "suggested_input_size": p.suggested_input_size, "suggested_channels": p.suggested_channels,
        "recommendations": [{"operation": r.operation, "category": r.category, "status": r.status,
                             "rationale": r.rationale, "evidence": r.evidence}
                            for r in p.recommendations],
        "limitations": p.limitations,
        "note": "These are recommendations only. No operation has been executed.",
    }
