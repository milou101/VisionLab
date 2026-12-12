"""Server configuration from environment variables (all limits are honest, tunable knobs)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _i(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.environ.get("VISIONLAB_DATA_DIR", "/tmp/visionlab"))
    max_upload_mb: int = _i("VISIONLAB_MAX_UPLOAD_MB", 500)
    max_uncompressed_mb: int = _i("VISIONLAB_MAX_UNCOMPRESSED_MB", 1500)
    max_files: int = _i("VISIONLAB_MAX_FILES", 20000)
    job_workers: int = _i("VISIONLAB_WORKERS", 1)               # concurrent analyses
    scan_threads: int = _i("VISIONLAB_SCAN_THREADS", min(4, os.cpu_count() or 1))
    max_queue: int = _i("VISIONLAB_MAX_QUEUE", 20)
    max_active_per_ip: int = _i("VISIONLAB_MAX_ACTIVE_PER_IP", 2)
    ttl_minutes: int = _i("VISIONLAB_TTL_MINUTES", 180)          # delete data this long after last use
    max_pixels: int = _i("VISIONLAB_MAX_PIXELS", 12_000_000)     # per image
    inflight_pixels: int = _i("VISIONLAB_INFLIGHT_PIXELS", 24_000_000)
    allow_url_import: bool = os.environ.get("VISIONLAB_ALLOW_URL_IMPORT", "1") != "0"
    gemini_key: str = os.environ.get("GOOGLE_API_KEY", "")
    gemini_model: str = os.environ.get("VISIONLAB_GEMINI_MODEL", "gemini-2.5-flash")
    gemini_jobs_per_hour: int = _i("VISIONLAB_GEMINI_JOBS_PER_HOUR", 15)   # shared server key only

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_uncompressed_bytes(self) -> int:
        return self.max_uncompressed_mb * 1024 * 1024
