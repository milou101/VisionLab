"""Deterministic report assembly. Every number comes from the ResultStore, never from an LLM."""
from __future__ import annotations

from datetime import datetime, timezone

from agent import summaries as S
from agent.state import ANALYSES, required_tools
from agent.store import ResultStore
from config.settings import DatasetConfig, QualityConfig
from schemas.report_schema import FinalReport, ReadinessItem, RequestPlan

DEFAULT_LIMITATIONS = [
    "Recommendations come from measured statistics, not from model performance.",
    "Image-quality measurements alone cannot prove a dataset is suitable for CNN training.",
    "Label correctness and real-world representativeness are not assessed.",
    "Use group-aware splitting to avoid leakage from duplicates or related images.",
    "Quality flags are statistical hints relative to this dataset, not proof of defects.",
]


def assess_readiness(store: ResultStore, qcfg: QualityConfig = QualityConfig()) -> list[ReadinessItem]:
    out: list[ReadinessItem] = []

    def add(aspect, level, note):
        out.append(ReadinessItem(aspect=aspect, level=level, note=note))

    s, q, d, dims, plan = store.stats, store.quality, store.duplicates, store.dimensions, store.plan
    na = "Not analyzed for this request."

    if s:
        if s.num_classes < 2 or s.empty_classes:
            add("Dataset organization", "problem",
                f"{s.num_classes} class folder(s); empty: {s.empty_classes or 'none'}.")
        else:
            add("Dataset organization", "ok", f"{s.num_classes} non-empty class folders.")
        lvl = {"balanced": "ok", "mild": "warning", "severe": "problem"}.get(s.imbalance_level, "ok")
        add("Class distribution", lvl, f"Images per class: {s.images_per_class}; "
            f"imbalance {s.imbalance_level}" + (f" (ratio {s.imbalance_ratio})." if s.imbalance_ratio else "."))
        bad = len(s.corrupted_files)
        frac = bad / max(s.total_files, 1)
        add("Image readability", "ok" if bad == 0 else ("problem" if frac > 0.05 else "warning"),
            f"{bad} unreadable file(s), {len(s.unsupported_files)} unsupported file(s).")
    else:
        for a in ("Dataset organization", "Class distribution", "Image readability"):
            add(a, "not_analyzed", na)

    if q:
        n = q.num_analyzed
        any_flag = sum(bool(r.flags) for r in q.records) / n
        counts = {k: v for k, v in q.flag_counts.items() if v}
        add("Image quality", "ok" if any_flag < qcfg.flagged_fraction_for_recommendation else "warning",
            f"{any_flag:.1%} of images flagged ({counts or 'none'}); mode={q.mode_used}.")
    else:
        add("Image quality", "not_analyzed", na)

    if d:
        if d.cross_class_groups:
            add("Duplicate images", "problem", f"{d.cross_class_groups} duplicate group(s) span different "
                "classes (possible label noise / leakage).")
        elif d.exact_groups or d.near_groups:
            add("Duplicate images", "warning", f"{len(d.exact_groups)} exact and {len(d.near_groups)} "
                "near-duplicate group(s); use group-aware splitting.")
        else:
            add("Duplicate images", "ok", "No exact or near-duplicates at the configured threshold "
                f"(hamming <= {d.hamming_threshold}).")
    else:
        add("Duplicate images", "not_analyzed", na)

    if dims:
        add("Dimension consistency", "ok" if dims.all_same_size else "warning",
            f"{dims.num_unique_sizes} distinct size(s); most common {dims.top_sizes[0][0]}.")
    else:
        add("Dimension consistency", "not_analyzed", na)

    if plan:
        nec = [r.operation for r in plan.recommendations
               if r.category == "necessary" and r.status == "recommended"]
        non_routine = [o for o in nec if o != "pixel_normalization"]
        add("Required preprocessing", "warning" if non_routine else "ok",
            f"Necessary steps: {nec}." if nec else "No necessary preprocessing steps identified.")
    else:
        add("Required preprocessing", "not_analyzed", na)
    return out


def fallback_narrative(report: FinalReport) -> tuple[str, str]:
    issues = [i.note for i in report.readiness if i.level in ("warning", "problem")]
    base = "Analysis completed for: " + (", ".join(report.analyses_run) or "nothing") + ". "
    if issues:
        base += "Points needing attention: " + " ".join(issues)
    else:
        base += "No issues were flagged by the analyses that ran."
    answer = ("See the readiness table and recommendations below. "
              "This summary was generated without the LLM; all figures are computed.")
    return base, answer


def build_report(store: ResultStore, state: dict, qcfg: QualityConfig = QualityConfig()) -> FinalReport:
    plan = RequestPlan(**state["request_plan"])
    root = store.dataset_dir
    run = [t for t, (attr, _) in {"inspect_dataset_structure": ("stats", 0), "analyze_image_quality": ("quality", 0),
                                  "find_duplicates": ("duplicates", 0), "analyze_dimensions": ("dimensions", 0)}.items()
           if getattr(store, attr) is not None]
    not_run = [t for t in ANALYSES if t not in run]
    readiness = assess_readiness(store, qcfg)
    eplan = store.plan

    optional = []
    recs = eplan.recommendations if eplan else None
    if recs:
        optional = [f"{r.operation}: {r.rationale}" for r in recs
                    if r.status == "recommended" and r.category in ("optional", "augmentation")]

    cnn_input = None
    if eplan:
        pad = any(r.operation == "aspect_ratio_preserving_pad_resize" and r.status == "recommended"
                  for r in eplan.recommendations)
        cnn_input = {"input_size": eplan.suggested_input_size, "channels": eplan.suggested_channels,
                     "resize_mode": "pad (keep aspect ratio)" if pad else "direct",
                     "normalization": "scale to [0,1], or the mean/std of your pretrained backbone",
                     "note": "Heuristic from median image size; adjust to your architecture and compute budget."}

    report = FinalReport(
        user_request=state["user_request"], dataset_dir=root,
        generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        request_plan=plan, analyses_run=run, analyses_not_run=not_run,
        dataset_overview=S.summarize_stats(store.stats, root) if store.stats else None,
        images_per_class=store.stats.images_per_class if store.stats else None,
        class_imbalance=({"ratio": store.stats.imbalance_ratio, "level": store.stats.imbalance_level,
                          "smallest_class": store.stats.min_class, "largest_class": store.stats.max_class}
                         if store.stats else None),
        quality_statistics=S.summarize_quality(store.quality, root) if store.quality else None,
        duplicate_results=S.summarize_duplicates(store.duplicates, root) if store.duplicates else None,
        dimension_analysis=S.summarize_dimensions(store.dimensions) if store.dimensions else None,
        readiness=readiness,
        identified_problems=[f"{i.aspect}: {i.note}" for i in readiness if i.level in ("warning", "problem")],
        recommended_preprocessing=recs, optional_improvements=optional, suggested_cnn_input=cnn_input,
        limitations=eplan.limitations + DEFAULT_LIMITATIONS[4:] if eplan else DEFAULT_LIMITATIONS,
        operations_executed=[], tool_history=state.get("tool_history", []),
    )
    report.executive_summary, report.direct_answer = fallback_narrative(report)
    return report


def narrative_facts(report: FinalReport) -> dict:
    """Compact fact sheet handed to the LLM for the narrative."""
    return {
        "user_request": report.user_request,
        "analyses_run": report.analyses_run, "analyses_not_run": report.analyses_not_run,
        "readiness": [i.model_dump() for i in report.readiness],
        "images_per_class": report.images_per_class,
        "duplicates": ({k: report.duplicate_results[k] for k in
                        ("num_exact_groups", "num_near_groups", "cross_class_groups")}
                       if report.duplicate_results else None),
        "necessary_steps": [r.operation for r in (report.recommended_preprocessing or [])
                            if r.category == "necessary" and r.status == "recommended"],
        "optional_steps": [r.operation for r in (report.recommended_preprocessing or [])
                           if r.status == "recommended" and r.category in ("optional", "augmentation")],
        "suggested_cnn_input": report.suggested_cnn_input,
    }


def report_to_markdown(r: FinalReport) -> str:
    L = [f"# VisionLab Dataset Report", f"*Generated {r.generated_utc} UTC · `{r.dataset_dir}`*", "",
         f"**Request:** {r.user_request}", "", "## Summary", r.executive_summary, "",
         "**Answer to your request:** " + r.direct_answer, "",
         f"_Narrative source: {r.narrative_source}. All tables and figures below are computed from measurements._", "",
         "## CNN preparation assessment", "| Aspect | Level | Note |", "|---|---|---|"]
    L += [f"| {i.aspect} | {i.level} | {i.note} |" for i in r.readiness]
    if r.dataset_overview:
        o = r.dataset_overview
        L += ["", "## 1. Dataset overview", f"- Classes: {o['num_classes']}",
              f"- Readable images: {o['total_valid_images']} (files: {o['total_files']})",
              f"- Formats: {o['format_counts']}",
              f"- Corrupted: {o['num_corrupted']} · Unsupported: {o['num_unsupported']}"]
        L += ["", "## 2. Images per class"] + [f"- {c}: {n}" for c, n in r.images_per_class.items()]
        L += ["", "## 3. Class imbalance", f"- {r.class_imbalance}"]
    if r.quality_statistics:
        L += ["", "## 4. Image quality statistics", f"- Mode: {r.quality_statistics['mode_used']}",
              f"- Flags: {r.quality_statistics['flag_counts']}"]
        for m, st in r.quality_statistics["metric_summaries"].items():
            L.append(f"- {m}: mean {st['mean']}, std {st['std']}, min {st['min']}, median {st['median']}, max {st['max']}")
    if r.duplicate_results:
        d = r.duplicate_results
        L += ["", "## 5. Duplicate detection", f"- Exact groups: {d['num_exact_groups']} ({d['num_exact_redundant_files']} redundant files)",
              f"- Near-duplicate groups: {d['num_near_groups']} (hamming <= {d['hamming_threshold']})",
              f"- Groups spanning several classes: {d['cross_class_groups']}"]
    if r.dimension_analysis:
        d = r.dimension_analysis
        L += ["", "## 6. Image dimensions", f"- Distinct sizes: {d['num_unique_sizes']}; top: {d['top_sizes']}",
              f"- Aspect-ratio spread (p95/p5): {d['aspect_spread_p95_over_p5']}"]
    L += ["", "## 7. Identified problems"] + ([f"- {p}" for p in r.identified_problems] or ["- None flagged."])
    if r.recommended_preprocessing is not None:
        L += ["", "## 8. Recommended preprocessing (NOT yet executed)", "| Operation | Category | Status | Why |", "|---|---|---|---|"]
        L += [f"| {x.operation} | {x.category} | {x.status} | {x.rationale} |" for x in r.recommended_preprocessing]
        if r.optional_improvements:
            L += ["", "Optional improvements: " + "; ".join(o.split(":")[0] for o in r.optional_improvements)]
    if r.suggested_cnn_input:
        L += ["", "## 9. Suggested CNN input configuration"] + [f"- {k}: {v}" for k, v in r.suggested_cnn_input.items()]
    L += ["", "## 10. Warnings and limitations"] + [f"- {x}" for x in r.limitations]
    if r.analyses_not_run:
        L += ["", f"_Not analyzed for this request: {', '.join(r.analyses_not_run)}._"]
    L += ["", "## Tool execution history", "| Tool | Status | Seconds | Note |", "|---|---|---|---|"]
    L += [f"| {h['tool']} | {h['status']} | {h['duration_s']} | {h.get('message','')} |" for h in r.tool_history]
    return "\n".join(L) + "\n"
