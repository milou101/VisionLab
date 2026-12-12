"""VisionLab web service (FastAPI). Run: uvicorn server.app:app --host 0.0.0.0 --port 7860"""
from __future__ import annotations

import os
import random
import shutil
import threading
import time
from pathlib import Path
from typing import Literal
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.budget import PixelBudget
from server import runner
from server.datasets import Dataset, dataset_dir, extract_zip, import_from_url, make_thumb
from server.jobs import Job, JobManager, QueueFull
from server.security import inside, safe_relpath
from server.settings import Settings
from tools.common import SUPPORTED_EXTENSIONS

STATIC = Path(__file__).parent / "static"
VERSION = "1.0.0"


class AnalysisRequest(BaseModel):
    dataset_id: str
    request: str = Field(min_length=3, max_length=2000)
    cnn_input_size: int = Field(224, ge=16, le=1024)
    use_gemini: bool = False
    gemini_key: str | None = Field(None, max_length=300)
    quality_mode: Literal["relative", "absolute"] = "relative"
    z_threshold: float = Field(3.0, ge=1.0, le=10.0)
    hamming_threshold: int = Field(5, ge=0, le=16)


class PreprocessRequest(BaseModel):
    operations: list[str]
    input_size: int = Field(224, ge=16, le=1024)
    exclude_duplicates: bool = False


class UrlRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


class Runtime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.datasets: dict[str, Dataset] = {}
        self.jobs = JobManager(settings.job_workers, settings.max_queue)
        self.budget = PixelBudget(settings.inflight_pixels)
        self.gemini = runner.GeminiLimiter(settings.gemini_jobs_per_hour)
        self.ingest_slots = threading.Semaphore(2)

    def datasets_path(self, ds: Dataset) -> Path:
        return dataset_dir(self.settings, ds)

    def cleanup_once(self) -> None:
        cutoff = time.time() - self.settings.ttl_minutes * 60
        for ds in list(self.datasets.values()):
            busy = any(j.dataset_id == ds.id and j.state in ("queued", "running") for j in self.jobs.jobs.values())
            if ds.last_access < cutoff and not busy and ds.state in ("ready", "failed"):
                shutil.rmtree(self.datasets_path(ds), ignore_errors=True)
                self.datasets.pop(ds.id, None)
        for job in list(self.jobs.jobs.values()):
            if job.state in ("done", "failed", "cancelled") and job.last_access < cutoff:
                shutil.rmtree(self.settings.data_dir / "jobs" / job.id, ignore_errors=True)
                self.jobs.jobs.pop(job.id, None)


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown"))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    shutil.rmtree(settings.data_dir, ignore_errors=True)          # ephemeral hosts: start clean
    (settings.data_dir / "datasets").mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "jobs").mkdir(parents=True, exist_ok=True)
    rt = Runtime(settings)
    app = FastAPI(title="VisionLab", version=VERSION)
    app.state.rt = rt

    def cleaner():
        while True:
            time.sleep(60)
            try:
                rt.cleanup_once()
            except Exception as exc:
                print("[cleanup]", exc, flush=True)
    threading.Thread(target=cleaner, daemon=True, name="cleanup").start()

    # ------------------------------------------------------------------ helpers
    def get_ds(ds_id: str) -> Dataset:
        ds = rt.datasets.get(ds_id)
        if not ds:
            raise HTTPException(404, "This dataset is no longer on the server (uploads are deleted after "
                                     f"{settings.ttl_minutes} minutes of inactivity). Please upload it again.")
        ds.last_access = time.time()
        return ds

    def get_job(job_id: str) -> Job:
        job = rt.jobs.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "This run is no longer on the server. Please start a new analysis.")
        job.last_access = time.time()
        if job.dataset_id in rt.datasets:
            rt.datasets[job.dataset_id].last_access = time.time()
        return job

    def new_dataset(name: str, owner: str) -> Dataset:
        mine = sorted((d for d in rt.datasets.values() if d.owner == owner), key=lambda d: d.created)
        while len(mine) >= 3:                                   # per-visitor storage cap
            old = mine.pop(0)
            if old.active_jobs == 0 and not any(j.dataset_id == old.id and j.state in ("queued", "running")
                                                for j in rt.jobs.jobs.values()):
                shutil.rmtree(rt.datasets_path(old), ignore_errors=True)
                rt.datasets.pop(old.id, None)
        ds = Dataset(name[:120] or "dataset.zip", owner)
        rt.datasets[ds.id] = ds
        rt.datasets_path(ds).mkdir(parents=True, exist_ok=True)
        return ds

    def ensure_disk(need: int) -> None:
        free = shutil.disk_usage(settings.data_dir).free
        if free < need * 3 + 200 * 1024 * 1024:
            raise HTTPException(507, "The server does not have enough free disk space right now. Try a smaller "
                                     "dataset or try again later.")

    def ingest_in_background(ds: Dataset, fn, *args) -> None:
        def go():
            with rt.ingest_slots:
                fn(settings, ds, *args)
        threading.Thread(target=go, daemon=True, name=f"ingest-{ds.id}").start()

    # ------------------------------------------------------------------ public config / health
    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/api/config")
    def config():
        return {"version": VERSION, "max_upload_mb": settings.max_upload_mb, "max_files": settings.max_files,
                "max_uncompressed_mb": settings.max_uncompressed_mb, "ttl_minutes": settings.ttl_minutes,
                "url_import": settings.allow_url_import, "server_gemini": bool(settings.gemini_key),
                "gemini_model": settings.gemini_model, "queue": rt.jobs.stats(), "scan_threads": settings.scan_threads,
                "max_megapixels": settings.max_pixels / 1e6, "supported": sorted(SUPPORTED_EXTENSIONS)}

    # ------------------------------------------------------------------ datasets
    @app.post("/api/datasets")
    async def upload_dataset(request: Request):
        name = unquote(request.headers.get("x-filename", "dataset.zip"))
        length = request.headers.get("content-length")
        if length and length.isdigit():
            if int(length) > settings.max_upload_bytes:
                raise HTTPException(413, f"This file is {int(length) / 1e6:,.0f} MB. The server accepts up to "
                                         f"{settings.max_upload_mb} MB. Zip fewer images, or use a link to a smaller file.")
            ensure_disk(int(length))
        ds = new_dataset(name, client_ip(request))
        ds.bytes_total = int(length) if length and length.isdigit() else None
        zip_path = rt.datasets_path(ds) / "upload.zip"
        try:
            with open(zip_path, "wb") as fh:
                async for chunk in request.stream():
                    ds.bytes_done += len(chunk)
                    if ds.bytes_done > settings.max_upload_bytes:
                        raise HTTPException(413, f"The upload exceeded {settings.max_upload_mb} MB and was stopped.")
                    await run_in_threadpool(fh.write, chunk)
        except HTTPException:
            shutil.rmtree(rt.datasets_path(ds), ignore_errors=True); rt.datasets.pop(ds.id, None)
            raise
        except Exception:
            shutil.rmtree(rt.datasets_path(ds), ignore_errors=True); rt.datasets.pop(ds.id, None)
            raise HTTPException(400, "The upload was interrupted. Please try again.")
        ds.state, ds.message = "extracting", "Upload complete"
        ingest_in_background(ds, extract_zip)
        return ds.public()

    @app.post("/api/datasets/url")
    def import_dataset(body: UrlRequest, request: Request):
        if not settings.allow_url_import:
            raise HTTPException(403, "Importing from a link is turned off on this server.")
        ds = new_dataset(body.url.rsplit("/", 1)[-1].split("?")[0] or "dataset.zip", client_ip(request))
        ds.state = "downloading"
        ingest_in_background(ds, import_from_url, body.url)
        return ds.public()

    @app.get("/api/datasets/{ds_id}")
    def dataset_status(ds_id: str):
        return get_ds(ds_id).public()

    @app.delete("/api/datasets/{ds_id}")
    def delete_dataset(ds_id: str):
        ds = get_ds(ds_id)
        if any(j.dataset_id == ds.id and j.state in ("queued", "running") for j in rt.jobs.jobs.values()):
            raise HTTPException(409, "A run is still using this dataset. Cancel it first.")
        shutil.rmtree(rt.datasets_path(ds), ignore_errors=True)
        rt.datasets.pop(ds.id, None)
        return {"deleted": True}

    def thumb_response(src: Path, cache: Path, size: int):
        size = max(48, min(size, 640))
        try:
            return FileResponse(make_thumb(src, cache / f"{size}_{abs(hash(str(src)))}.jpg", size),
                                media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})
        except FileNotFoundError:
            raise HTTPException(404, "Could not read that image.")

    @app.get("/api/datasets/{ds_id}/thumb")
    def dataset_thumb(ds_id: str, path: str, size: int = 240):
        ds = get_ds(ds_id)
        try:
            rel = safe_relpath(path)
        except ValueError:
            raise HTTPException(400, "Invalid path.")
        src = Path(ds.root) / rel
        if not inside(Path(ds.root), src) or src.suffix.lower() not in SUPPORTED_EXTENSIONS or not src.is_file():
            raise HTTPException(404, "Image not found.")
        return thumb_response(src, rt.datasets_path(ds) / "thumbs", size)

    # ------------------------------------------------------------------ jobs
    def submit(job: Job) -> dict:
        try:
            rt.jobs.submit(job)
        except QueueFull:
            raise HTTPException(503, "The server queue is full right now. Please try again in a few minutes.")
        return {"job_id": job.id}

    @app.post("/api/jobs")
    def start_analysis(body: AnalysisRequest, request: Request):
        ds = get_ds(body.dataset_id)
        if ds.state != "ready":
            raise HTTPException(409, "The dataset is not ready yet.")
        owner = client_ip(request)
        if rt.jobs.active_for(owner) >= settings.max_active_per_ip:
            raise HTTPException(429, "You already have runs in progress. Wait for one to finish or cancel it.")
        params = body.model_dump(exclude={"gemini_key", "dataset_id"})
        job = Job("analysis", ds.id, owner, runner.ANALYSIS_STAGES, params, lambda j: runner.run_analysis(rt, j))
        if body.gemini_key:
            job.secret["gemini_key"] = body.gemini_key.strip()
        return submit(job)

    @app.post("/api/jobs/{job_id}/preprocess")
    def start_preprocess(job_id: str, body: PreprocessRequest, request: Request):
        parent = get_job(job_id)
        if parent.kind != "analysis" or parent.state != "done":
            raise HTTPException(409, "Finish the analysis first.")
        bad = [o for o in body.operations if o not in runner.PIPELINE_OPS]
        if bad:
            raise HTTPException(422, f"Unknown operations: {bad}")
        owner = client_ip(request)
        if rt.jobs.active_for(owner) >= settings.max_active_per_ip:
            raise HTTPException(429, "You already have runs in progress. Wait for one to finish or cancel it.")
        job = Job("preprocess", parent.dataset_id, owner, runner.PREPROCESS_STAGES, body.model_dump(),
                  lambda j: runner.run_preprocess(rt, j), parent=parent.id)
        return submit(job)

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str, since: int = 0):
        job = get_job(job_id)
        return {"id": job.id, "kind": job.kind, "state": job.state, "error": job.error, "parent": job.parent,
                "dataset_id": job.dataset_id, "queue_position": rt.jobs.position(job), "queue": rt.jobs.stats(),
                "params": job.params, "has_result": job.result is not None,
                "progress": job.tracker.snapshot(since)}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        job = get_job(job_id)
        rt.jobs.cancel(job)
        return {"cancelling": True}

    @app.get("/api/jobs/{job_id}/result")
    def job_result(job_id: str):
        job = get_job(job_id)
        if job.result is None:
            raise HTTPException(409, "The result is not ready yet.")
        return job.result

    @app.get("/api/jobs/{job_id}/figures/{name}")
    def figure(job_id: str, name: str):
        job = get_job(job_id)
        figs = job.ctx.get("figures", {})
        key = name[:-4] if name.endswith(".png") else name
        if key not in figs:
            raise HTTPException(404, "Chart not found.")
        return FileResponse(figs[key], media_type="image/png")

    def pairs_for(job: Job, n: int, seed: int) -> list[dict]:
        ds, out, root = rt.datasets[job.dataset_id], Path(job.ctx["out"]), Path(job.ctx["root"])
        files = sorted(out.rglob("*.png"))
        picks = random.Random(seed).sample(files, min(n, len(files)))
        pairs = []
        for f in picks:
            rel = f.relative_to(out)
            orig = next((rel.with_suffix(e) for e in sorted(SUPPORTED_EXTENSIONS) if (root / rel.with_suffix(e)).exists()), None)
            if orig is None:
                continue
            pairs.append({"name": rel.as_posix(), "class": rel.parts[0],
                          "original": f"/api/datasets/{ds.id}/thumb?path={orig.as_posix()}&size=320",
                          "processed": f"/api/jobs/{job.id}/processed-thumb?path={rel.as_posix()}&size=320"})
        return pairs

    @app.get("/api/jobs/{job_id}/compare")
    def compare(job_id: str, n: int = 8, seed: int = 1):
        job = get_job(job_id)
        if job.kind != "preprocess" or job.result is None:
            raise HTTPException(409, "No processed images yet.")
        return {"pairs": pairs_for(job, max(1, min(n, 24)), seed)}

    @app.get("/api/jobs/{job_id}/processed-thumb")
    def processed_thumb(job_id: str, path: str, size: int = 240):
        job = get_job(job_id)
        if job.result is None:
            raise HTTPException(409, "Not ready.")
        try:
            rel = safe_relpath(path)
        except ValueError:
            raise HTTPException(400, "Invalid path.")
        out = Path(job.ctx["out"])
        src = out / rel
        if not inside(out, src) or not src.is_file():
            raise HTTPException(404, "Image not found.")
        return thumb_response(src, Path(job.ctx["work"]) / "thumbs", size)

    DOWNLOADS = {"report_html": ("report.html", "text/html"), "report_md": ("report.md", "text/markdown"),
                 "report_json": ("report.json", "application/json"), "figures_zip": ("figures.zip", "application/zip"),
                 "processed_zip": ("processed_dataset.zip", "application/zip")}

    @app.get("/api/jobs/{job_id}/download/{kind}")
    def download(job_id: str, kind: str):
        job = get_job(job_id)
        if kind not in DOWNLOADS or job.state != "done":
            raise HTTPException(404, "File not available.")
        fname, mime = DOWNLOADS[kind]
        path = Path(job.ctx["work"]) / fname
        if not path.is_file():
            raise HTTPException(404, "File not available.")
        return FileResponse(path, media_type=mime, filename=f"visionlab_{fname}")

    # ------------------------------------------------------------------ frontend
    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = None if os.environ.get("VISIONLAB_NO_AUTOAPP") else create_app()
