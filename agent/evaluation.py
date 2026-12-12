"""Deterministic result evaluation: evidence-based findings and follow-up hints."""
from __future__ import annotations

from agent.store import ResultStore


def evaluate_results(store: ResultStore) -> tuple[list[str], list[str]]:
    findings: list[str] = []
    hints: list[str] = []
    s, q, d, dims = store.stats, store.quality, store.duplicates, store.dimensions

    if s:
        findings.append(f"{s.total_valid_images} readable images in {s.num_classes} classes "
                        f"(imbalance: {s.imbalance_level}"
                        + (f", ratio {s.imbalance_ratio}" if s.imbalance_ratio else "") + ").")
        if s.corrupted_files:
            findings.append(f"{len(s.corrupted_files)} corrupted/unreadable file(s) found.")
        if s.empty_classes:
            findings.append(f"Empty class folder(s): {', '.join(s.empty_classes)}.")
    if q:
        flagged = {k: v for k, v in q.flag_counts.items() if v}
        findings.append("Quality flags (" + q.mode_used + " thresholds): "
                        + (", ".join(f"{k}={v}" for k, v in flagged.items()) if flagged else "none") + ".")
    if d:
        findings.append(f"Duplicates: {len(d.exact_groups)} exact group(s), {len(d.near_groups)} "
                        f"near-duplicate group(s), {d.cross_class_groups} spanning multiple classes.")
        last = store._last_args.get("find_duplicates", {}).get("hamming_threshold", d.hamming_threshold)
        n = max(d.num_images_hashed, 1)
        if d.num_near_redundant / n > 0.2 and last > 2:
            hints.append("More than 20% of images fall in near-duplicate groups at hamming_threshold="
                         f"{last}; consider re-running find_duplicates with hamming_threshold=2 to see "
                         "how many groups are very close matches.")
    if dims:
        findings.append("All images share one size." if dims.all_same_size else
                        f"{dims.num_unique_sizes} distinct image sizes; resizing needed.")
    return findings, hints
