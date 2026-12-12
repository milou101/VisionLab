"""Tool 5: Preprocessing Recommendation Engine (deterministic, evidence-based).

Recommends only. Nothing here modifies images; every Recommendation has executed=False.
"""
from __future__ import annotations

from config.settings import DatasetConfig, DimensionConfig, QualityConfig
from schemas.report_schema import (DatasetStats, DimensionReport, DuplicateReport,
                                   PreprocessingPlan, QualityReport, Recommendation)


def recommend_preprocessing(
    stats: DatasetStats,
    quality: QualityReport,
    duplicates: DuplicateReport,
    dimensions: DimensionReport,
    dataset_cfg: DatasetConfig = DatasetConfig(),
    quality_cfg: QualityConfig = QualityConfig(),
    dim_cfg: DimensionConfig = DimensionConfig(),
    target_input_size: int | None = None,
) -> PreprocessingPlan:
    recs: list[Recommendation] = []

    def add(**kw) -> None:
        recs.append(Recommendation(**kw))

    frac_thr = quality_cfg.flagged_fraction_for_recommendation

    # --- dataset problems -------------------------------------------------
    if stats.corrupted_files:
        add(operation="exclude_unreadable_files", category="dataset_problem", status="recommended",
            rationale="Undecodable files would crash or silently corrupt training.",
            evidence={"count": len(stats.corrupted_files)})
    if stats.empty_classes:
        add(operation="remove_or_fill_empty_classes", category="dataset_problem",
            status="needs_review", rationale="Empty classes cannot be learned.",
            evidence={"classes": stats.empty_classes})
    if duplicates.num_exact_redundant:
        add(operation="review_exact_duplicates", category="dataset_problem", status="needs_review",
            rationale="Identical files inflate class counts and leak across splits. "
                      "Review and remove manually; nothing is deleted automatically.",
            evidence={"redundant_files": duplicates.num_exact_redundant,
                      "groups": len(duplicates.exact_groups)})
    if duplicates.cross_class_groups:
        add(operation="resolve_cross_class_duplicates", category="dataset_problem",
            status="needs_review",
            rationale="Near-identical images under different labels suggest label noise.",
            evidence={"groups": duplicates.cross_class_groups})
    if duplicates.exact_groups or duplicates.near_groups:
        add(operation="group_aware_train_val_test_split", category="necessary",
            status="recommended",
            rationale="Split by duplicate group so copies/near-copies never straddle "
                      "train and validation/test sets (data leakage).",
            evidence={"exact_groups": len(duplicates.exact_groups),
                      "near_groups": len(duplicates.near_groups)})

    # --- resizing ---------------------------------------------------------
    size = target_input_size or dimensions.suggested_input_size
    cur_w, cur_h = dimensions.width.median, dimensions.height.median
    uniform_other_size = (dimensions.all_same_size and target_input_size is not None
                          and not (cur_w == size and cur_h == size))
    if dimensions.resizing_needed or uniform_other_size:
        wide_spread = dimensions.aspect_spread > dim_cfg.aspect_spread_threshold
        why = (f"{dimensions.num_unique_sizes} distinct image sizes; CNN input must be fixed."
               if dimensions.resizing_needed else
               f"Images are {dimensions.top_sizes[0][0]} but you specified a {size}x{size} model input.")
        add(operation="resize_to_fixed_input_size", category="necessary", status="recommended",
            rationale=why, evidence={"target": f"{size}x{size}", "unique_sizes": dimensions.num_unique_sizes})
        add(operation="aspect_ratio_preserving_pad_resize",
            category="necessary" if wide_spread else "optional",
            status="recommended" if wide_spread else "not_needed",
            rationale=("Aspect ratios differ strongly; letterbox padding avoids distortion."
                       if wide_spread else "Aspect ratios are similar; direct resize distorts little."),
            evidence={"aspect_spread_p95_over_p5": dimensions.aspect_spread})
    else:
        add(operation="resize_to_fixed_input_size", category="necessary", status="not_needed",
            rationale="All images already share one size, so resizing is not needed for consistency.",
            evidence={"size": dimensions.top_sizes[0][0]})
        if cur_w > dim_cfg.large_image_side and size <= 0.85 * cur_w:
            add(operation="downscale_for_model_input", category="optional", status="recommended",
                rationale=f"Images are uniformly large ({dimensions.top_sizes[0][0]}). Downscaling to "
                          f"about {size}px cuts memory and training time; keep the original size if "
                          "fine detail matters or compute is not a constraint.",
                evidence={"current_size": dimensions.top_sizes[0][0], "suggested": f"{size}x{size}"})

    # --- channels ---------------------------------------------------------
    recs_q = quality.records
    n = len(recs_q)
    mixed_channels = len({r.channels for r in recs_q}) > 1
    gray_frac = sum(r.grayscale_like for r in recs_q) / n
    suggested_channels = 3
    if mixed_channels:
        add(operation="convert_to_consistent_channels", category="necessary", status="recommended",
            rationale="Mixed channel counts (e.g. gray + RGB/RGBA); unify before batching.",
            evidence={"channel_counts": sorted({r.channels for r in recs_q})})
    if gray_frac >= 0.99:
        suggested_channels = 1
        add(operation="grayscale_conversion", category="optional", status="recommended",
            rationale="Essentially all images have no color information; a 1-channel input "
                      "reduces redundancy. If using a pretrained RGB model, keep 3 channels.",
            evidence={"grayscale_like_fraction": round(gray_frac, 3)})
    else:
        add(operation="grayscale_conversion", category="optional", status="not_needed",
            rationale="Dataset contains genuine color images; grayscale would discard information "
                      "unless color is known to be irrelevant for your task.",
            evidence={"grayscale_like_fraction": round(gray_frac, 3)})

    # --- normalization ----------------------------------------------------
    add(operation="pixel_normalization", category="necessary", status="recommended",
        rationale="Scale pixels to [0,1] (or the mean/std your pretrained backbone expects) "
                  "for stable training.", evidence={})

    # --- enhancement ------------------------------------------------------
    ff = quality.flag_fractions
    low_c = ff["low_contrast"] >= frac_thr
    add(operation="contrast_enhancement_clahe", category="optional",
        status="recommended" if low_c else "not_needed",
        rationale=("A notable share of images is low-contrast; CLAHE may help. Apply "
                   "only to flagged images or verify visually." if low_c else
                   "Few or no low-contrast images; enhancement could alter natural statistics."),
        evidence={"flagged_fraction": ff["low_contrast"], "count": quality.flag_counts["low_contrast"]})
    exp = ff["dark"] + ff["overexposed"]
    add(operation="brightness_correction", category="optional",
        status="recommended" if exp >= frac_thr else "not_needed",
        rationale=("Many images are unusually dark/overexposed; consider gamma/histogram "
                   "adjustment or brightness augmentation." if exp >= frac_thr else
                   "Brightness is consistent enough; correction is unnecessary."),
        evidence={"dark": quality.flag_counts["dark"], "overexposed": quality.flag_counts["overexposed"]})
    blur_flag = ff["blurry"] >= frac_thr
    add(operation="review_blurry_images", category="optional",
        status="needs_review" if quality.flag_counts["blurry"] else "not_needed",
        rationale="Blur cannot be reliably repaired by sharpening. Inspect flagged images and "
                  "drop them if unusable; consider blur augmentation if blur occurs in "
                  "deployment." + (" A large share is flagged, so blur may be natural for this data."
                                   if blur_flag else ""),
        evidence={"flagged": quality.flag_counts["blurry"], "fraction": ff["blurry"]})
    add(operation="noise_reduction", category="optional", status="not_needed",
        rationale="Noise level is not measured by VisionLab, so denoising is not justified by "
                  "evidence. Evaluate manually if images look grainy.", evidence={})

    # --- augmentation (separate from preprocessing) -------------------------
    counts = [c for c in stats.images_per_class.values() if c > 0]
    small = bool(counts) and min(counts) < dataset_cfg.small_class_threshold
    if stats.imbalance_level in ("mild", "severe"):
        add(operation="address_class_imbalance", category="augmentation", status="recommended",
            rationale="Use class weights, weighted sampling, or targeted augmentation of minority "
                      "classes (training split only).",
            evidence={"ratio": stats.imbalance_ratio, "level": stats.imbalance_level,
                      "smallest_class": stats.min_class})
    add(operation="data_augmentation", category="augmentation",
        status="recommended" if small else "needs_review",
        rationale=("Small classes: random crops, small rotations/shifts, brightness jitter help "
                   "generalization. " if small else
                   "Dataset size per class is moderate; augmentation is optional. ") +
                  "Choose transforms valid for your domain (e.g. avoid flips for digits/text) "
                  "and apply to training data only.",
        evidence={"min_class_size": min(counts) if counts else 0})

    return PreprocessingPlan(
        suggested_input_size=size, suggested_channels=suggested_channels, recommendations=recs,
        limitations=[
            "Recommendations come from measured statistics, not from model performance.",
            "Image-quality measurements alone cannot prove a dataset is suitable for CNN training.",
            "Label correctness and real-world representativeness are not assessed.",
            "Use group-aware splitting to avoid leakage from duplicates or related images.",
        ])
