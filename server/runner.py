"""Executes real VisionLab work for the queue: analysis (scan -> agent -> charts -> report) and
preprocessing (process -> pack). Every number shown to visitors comes from these executions."""
from __future__ import annotations

import json
import time
import zipfile
from collections import deque
from pathlib import Path

from agent.graph import AgentCancelled, run_visionlab
from agent.reporting import save_html_report
from agent.report_builder import report_to_markdown
from config.settings import DuplicateConfig, QualityConfig
from core.scan import ScanCancelled, scan_dataset
from preprocessing.pipeline import PipelineCancelled, config_from_plan, run_pipeline, zip_directory_store
from server.jobs import Job, JobCancelled
from visualization.plots import make_all_plots

ANALYSIS_STAGES = [("discover", "Finding images", 3, "files"), ("scan", "Measuring every image", 62, "images"),
                   ("agent", "AI agent analysis", 20, "steps"), ("charts", "Drawing charts", 10, "charts"),
                   ("report", "Writing the report", 5, "files")]
PREPROCESS_STAGES = [("process", "Processing images", 80, "images"), ("pack", "Packing the download", 15, "files"),
                     ("finish", "Finishing up", 5, "files")]
PIPELINE_OPS = {"resize_to_fixed_input_size", "downscale_for_model_input", "aspect_ratio_preserving_pad_resize",
                "convert_to_consistent_channels", "grayscale_conversion", "contrast_enhancement_clahe",
                "brightness_correction", "noise_reduction", "pixel_normalization"}
FIGURE_TITLES = {"class_distribution": "Images per class", "brightness_distribution": "Brightness",
                 "blur_distribution": "Blur (sharpness)", "contrast_distribution": "Contrast",
                 "dimension_distribution": "Image sizes and shapes", "blur_extremes": "Sharpest and blurriest images",
                 "brightness_extremes": "Darkest and brightest images", "duplicate_examples": "Duplicate groups",
                 "before_after": "Original and processed"}


class GeminiLimiter:
    """Protects the shared server key from being drained (visitors can bring their own key instead)."""

    def __init__(self, per_hour: int):
        self.per_hour, self.stamps = per_hour, deque()

    def allow(self) -> bool:
        now = time.time()
        while self.stamps and now - self.stamps[0] > 3600:
            self.stamps.popleft()
        if len(self.stamps) >= self.per_hour:
            return False
        self.stamps.append(now)
        return True


def job_dir(rt, job: Job) -> Path:
    d = rt.settings.data_dir / "jobs" / job.id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _rel(root: Path, p: str) -> str:
    return Path(p).relative_to(root).as_posix()


def run_analysis(rt, job: Job) -> None:
    ds, tr, p = rt.datasets[job.dataset_id], job.tracker, job.params
    work = job_dir(rt, job)
    root = Path(ds.root)
    tr.log("info", f"Started. Dataset '{ds.name}': {ds.total_images:,} images in {len(ds.classes)} classes.")

    # ---- 1) one pass over the files: read once, decode once, measure everything ----
    tr.start("discover", detail="Listing class folders and files")
    scan_started = {"v": False}

    def on_scan(e: dict) -> None:
        job.check_cancel()
        if e["stage"] == "discover":
            tr.update("discover", e["done"], current=e["current"])
            return
        if not scan_started["v"]:
            tr.finish("discover", detail=f"{tr.stages['discover'].done:,} files listed")
            tr.start("scan", total=e["total"], detail="Each image is read once and decoded once; "
                     "brightness, contrast, blur, size and fingerprints are measured from that single decode")
            scan_started["v"] = True
        tr.update("scan", e["done"], total=e["total"], bytes_done=e["bytes_done"], current=e["current"],
                  unreadable=e["unreadable"], reused=e["reused"], bucket=e["bucket"])

    try:
        index = scan_dataset(root, cache_path=rt.datasets_path(ds) / "index.json", workers=rt.settings.scan_threads,
                             progress=on_scan, cancel=job.cancelled, max_pixels=rt.settings.max_pixels,
                             budget=rt.budget)
    except ScanCancelled:
        raise JobCancelled()
    if not scan_started["v"]:
        tr.finish("discover")
        tr.start("scan", total=0)
    info = index.info
    tr.finish("scan", detail=f"{len(index.facts):,} measured"
              + (f" at {info['images_per_second']} images/s" if info.get("images_per_second") else "")
              + (f", {info['reused_from_cache']:,} reused from an earlier run" if info["reused_from_cache"] else ""))
    bad = len(index.corrupted) + len(index.oversized)
    tr.log("info", f"Scan finished in {info['scan_seconds']} s with {info['workers']} worker thread(s).", "scan")
    if index.corrupted:
        tr.log("warning", f"{len(index.corrupted):,} image(s) could not be read (damaged or not real images).", "scan")
    if index.oversized:
        tr.log("warning", f"{len(index.oversized):,} image(s) are larger than this server's limit "
               f"({rt.settings.max_pixels / 1e6:.0f} megapixels) and were skipped.", "scan")
    if not index.facts:
        raise ValueError("No readable images were found, so there is nothing to analyse.")

    # ---- 2) the real LangGraph agent, running on the measurements ----
    tr.start("agent", detail="Understanding your request, choosing tools, evaluating results")
    llm, key = None, job.secret.get("gemini_key") or ""
    if p["use_gemini"]:
        if not key and rt.settings.gemini_key:
            if rt.gemini.allow():
                key = rt.settings.gemini_key
            else:
                tr.log("warning", "The shared Gemini quota is used up for this hour, so the agent runs without Gemini. "
                       "Add your own free key to use Gemini.", "agent")
        if key:
            from agent.llm import get_llm
            llm = get_llm(model=rt.settings.gemini_model, api_key=key, max_retries=2, timeout=45)
    tr.log("info", "Gemini will plan the analysis and write the summary." if llm else
           "Running the same agent and tools without an LLM: intent is read by keywords and the summary is computed.", "agent")

    def on_event(ev: dict) -> None:
        tr.agent_event(ev["node"], ev["text"])
        tr.log("info", f"{ev['node'].replace('_', ' ')}: {ev['text']}", "agent")
        for err in ev["update"].get("errors") or []:
            tr.log("warning", err, "agent")

    request = f"{p['request'].strip()} My CNN input size will be {p['cnn_input_size']} px."
    try:
        run = run_visionlab(request, str(root), llm=llm, max_steps=8, verbose=False, index=index,
                            quality_cfg=QualityConfig(mode=p["quality_mode"], z_threshold=p["z_threshold"]),
                            dup_cfg=DuplicateConfig(hamming_threshold=p["hamming_threshold"]),
                            on_event=on_event, cancel=job.cancelled)
    except AgentCancelled:
        raise JobCancelled()
    report, store = run.report, run.store
    report.dataset_dir = ds.name
    tr.finish("agent", detail=f"{run.state['step_count']} decision step(s), narrative: {report.narrative_source}")

    # ---- 3) charts ----
    figs_dir = work / "figures"

    def on_plot(k: int, n: int, name: str) -> None:
        job.check_cancel()
        if not tr.stages["charts"].started or tr.stages["charts"].status != "active":
            tr.start("charts", total=n)
        tr.update("charts", k, current=name)

    tr.stages["charts"].status = "pending"
    figures = make_all_plots(store, figs_dir, progress=on_plot)
    if tr.stages["charts"].status != "active":
        tr.start("charts", total=len(figures))
    tr.finish("charts", detail=f"{len(figures)} charts")

    # ---- 4) report files ----
    tr.start("report", total=4)
    (work / "report.json").write_text(report.model_dump_json(indent=2)); tr.update("report", 1)
    (work / "report.md").write_text(report_to_markdown(report)); tr.update("report", 2)
    save_html_report(report, figures, work / "report.html"); tr.update("report", 3)
    with zipfile.ZipFile(work / "figures.zip", "w", zipfile.ZIP_STORED) as zf:
        for path in figures.values():
            zf.write(path, arcname=path.name)
    flagged = {k: [_rel(root, x) for x in v[:8]] for k, v in (store.quality.flagged_paths.items() if store.quality else [])}
    groups = []
    if store.duplicates:
        for kind, gs in (("exact", store.duplicates.exact_groups), ("near", store.duplicates.near_groups)):
            for g in gs:
                groups.append({"kind": kind, "cross_class": g.cross_class,
                               "items": [{"rel": _rel(root, x), "cls": c} for x, c in zip(g.paths[:6], g.classes[:6])],
                               "size": len(g.paths)})
        groups.sort(key=lambda g: (not g["cross_class"], g["kind"] != "exact"))
    job.result = {
        "dataset": {"id": ds.id, "name": ds.name, "classes": ds.classes, "total_images": ds.total_images},
        "report": json.loads(report.model_dump_json()),
        "figures": [{"name": n, "title": FIGURE_TITLES.get(n, n), "url": f"/api/jobs/{job.id}/figures/{n}.png"}
                    for n in figures],
        "flagged": {k: v for k, v in flagged.items() if v},
        "duplicate_groups": groups[:10],
        "scan": info, "unreadable": bad,
        "agent": tr.agent, "settings": {k: p[k] for k in ("quality_mode", "z_threshold", "hamming_threshold",
                                                          "cnn_input_size", "use_gemini")},
        "pipeline_ops": [{"operation": r.operation, "category": r.category, "status": r.status,
                          "rationale": r.rationale}
                         for r in (store.plan.recommendations if store.plan else []) if r.operation in PIPELINE_OPS],
        "downloads": {"report_html": "HTML report", "report_md": "Markdown report", "report_json": "JSON report",
                      "figures_zip": "Charts (ZIP)"},
    }
    (work / "result.json").write_text(json.dumps(job.result))
    tr.finish("report")
    job.ctx.update(store=store, index=index, root=root, work=work, figures=figures)
    tr.log("info", f"Done in {time.time() - job.started:.1f} s.")


def run_preprocess(rt, job: Job) -> None:
    parent = rt.jobs.jobs[job.parent]
    ds, tr, p = rt.datasets[job.dataset_id], job.tracker, job.params
    store, root, work = parent.ctx["store"], Path(parent.ctx["root"]), job_dir(rt, job)
    ops = set(p["operations"])
    cfg = config_from_plan(store.plan, ops, input_size=p["input_size"])
    tr.log("info", f"Settings: size {cfg.input_size} px, resize mode {cfg.resize_mode}, "
           f"channels {cfg.channels}, resize {'on' if cfg.resize else 'off'}, CLAHE {'on' if cfg.clahe else 'off'}, "
           f"gamma {'on' if cfg.gamma_correction else 'off'}, denoise {'on' if cfg.denoise else 'off'}.")
    exclude: set[str] = set()
    if p["exclude_duplicates"] and store.duplicates:
        exclude = {x for g in store.duplicates.exact_groups for x in g.paths[1:]}
        tr.log("info", f"{len(exclude):,} redundant exact copies are left out of the processed copy "
               "(your original dataset is untouched).")
    started = {"v": False}

    def on_progress(e: dict) -> None:
        job.check_cancel()
        if not started["v"]:
            tr.start("process", total=e["total"], detail="Each image is read once, transformed and saved to a separate folder")
            started["v"] = True
        tr.update("process", e["done"], total=e["total"], current=e["current"], unreadable=e["unreadable"],
                  bucket=e["bucket"])

    tr.start("process", detail="Preparing")
    out = work / "processed"
    try:
        res = run_pipeline(root, out, cfg, exclude_paths=exclude, workers=rt.settings.scan_threads,
                           progress=on_progress, cancel=job.cancelled, budget=rt.budget, max_pixels=rt.settings.max_pixels)
    except PipelineCancelled:
        raise JobCancelled()
    if not started["v"]:
        raise ValueError("Every image was excluded, so there is nothing to process.")
    tr.finish("process", detail=f"{res.num_processed:,} images written")
    if res.skipped_unreadable:
        tr.log("warning", f"{len(res.skipped_unreadable):,} image(s) were skipped (unreadable or too large).", "process")

    tr.start("pack", total=res.num_processed + 1)
    zip_path = work / "processed_dataset.zip"
    zip_directory_store(out, zip_path, progress=lambda d, t: (job.check_cancel(), tr.update("pack", d, total=t)))
    tr.finish("pack", detail=f"{zip_path.stat().st_size / 1e6:.1f} MB")
    tr.start("finish", total=1)
    job.result = {
        "processed": res.num_processed, "per_class": res.per_class, "operation_counts": res.operation_counts,
        "config": res.config, "skipped": len(res.skipped_unreadable), "excluded": len(res.skipped_excluded),
        "zip_mb": round(zip_path.stat().st_size / 1e6, 2), "notes": res.notes, "input_size": cfg.input_size,
        "downloads": {"processed_zip": "Processed dataset (ZIP)"}}
    job.ctx.update(work=work, out=out, root=root)
    tr.finish("finish")
    tr.log("info", "Done. Only the operations listed under 'actually applied' were executed.")
