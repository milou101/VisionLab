"""Dataset ingestion: safe ZIP extraction, URL import, class-folder detection, thumbnails."""
from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path

import cv2
import httpx

from server.security import UnsafeURL, check_url, friendly_url, is_public_ip
from server.settings import Settings
from tools.common import SUPPORTED_EXTENSIONS, read_image, to_uint8


class IngestError(Exception):
    """Problems the visitor can fix (bad ZIP, too large, ...). The message is shown in the UI."""


class Dataset:
    def __init__(self, name: str, owner: str):
        self.id = uuid.uuid4().hex[:12]
        self.name, self.owner = name, owner
        self.state = "uploading"        # uploading | downloading | extracting | ready | failed
        self.message = ""
        self.created = self.last_access = time.time()
        self.bytes_done = 0
        self.bytes_total: int | None = None
        self.files_done = 0
        self.files_total = 0
        self.error: str | None = None
        self.root: Path | None = None       # folder whose sub-folders are the classes
        self.classes: list[dict] = []
        self.total_images = 0
        self.extra_files = 0
        self.lock = threading.Lock()
        self.active_jobs = 0

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "state": self.state, "message": self.message,
                "bytes_done": self.bytes_done, "bytes_total": self.bytes_total,
                "files_done": self.files_done, "files_total": self.files_total, "error": self.error,
                "classes": self.classes, "total_images": self.total_images, "extra_files": self.extra_files}


def dataset_dir(settings: Settings, ds: Dataset) -> Path:
    return settings.data_dir / "datasets" / ds.id


def _count_images(folder: Path) -> int:
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def detect_dataset_root(base: Path) -> Path:
    """Find the folder whose sub-folders are the classes (one folder per class)."""
    counts: dict[Path, int] = {}
    for dirpath, _dirs, files in os.walk(base, topdown=False):
        d = Path(dirpath)
        n = sum(1 for f in files if Path(f).suffix.lower() in SUPPORTED_EXTENSIONS)
        counts[d] = n + sum(counts.get(d / c, 0) for c in _dirs)
    best, best_key = None, None
    for d, total in counts.items():
        if total == 0:
            continue
        kids = [k for k in d.iterdir() if k.is_dir() and counts.get(k, 0) > 0]
        direct = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS)
        if len(kids) >= 1 and direct == 0:
            key = (len(kids) >= 2, total, -len(d.relative_to(base).parts))
            if best_key is None or key > best_key:
                best, best_key = d, key
    if best is None:
        raise IngestError("No class folders with images were found. Put each class (for example cats, dogs) "
                          "in its own folder inside the ZIP, then upload again.")
    return best


def extract_zip(settings: Settings, ds: Dataset) -> None:
    """Extract with zip-slip, zip-bomb and file-count protection, then detect classes."""
    base = dataset_dir(settings, ds)
    zip_path, out = base / "upload.zip", base / "data"
    ds.state, ds.message = "extracting", "Checking the ZIP file"
    try:
        with open(zip_path, "rb") as fh:
            if fh.read(4) not in (b"PK\x03\x04", b"PK\x05\x06"):
                raise IngestError("That file is not a ZIP archive. Compress your dataset folder into a .zip first.")
        try:
            zf = zipfile.ZipFile(zip_path)
        except zipfile.BadZipFile:
            raise IngestError("The ZIP file is damaged or incomplete. Try zipping and uploading it again.")
        with zf:
            members = [m for m in zf.infolist() if not m.filename.replace("\\", "/").endswith("/")
                       and "__MACOSX/" not in m.filename and not Path(m.filename.replace("\\", "/")).name.startswith(".")]
            if len(members) > settings.max_files:
                raise IngestError(f"The ZIP has {len(members):,} files; this server accepts up to {settings.max_files:,}.")
            declared = sum(m.file_size for m in members)
            if declared > settings.max_uncompressed_bytes:
                raise IngestError(f"The ZIP expands to {declared / 1e6:,.0f} MB; this server accepts up to "
                                  f"{settings.max_uncompressed_mb:,} MB.")
            ds.files_total, ds.files_done, ds.message = len(members), 0, "Extracting files"
            out.mkdir(parents=True, exist_ok=True)
            written, root = 0, out.resolve()
            for m in members:
                name = m.filename.replace("\\", "/")
                target = (out / name).resolve()
                if root not in target.parents:
                    raise IngestError("The ZIP contains an unsafe file path and was rejected.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(target, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        written += len(chunk)
                        if written > settings.max_uncompressed_bytes:   # header sizes can lie
                            raise IngestError("The ZIP expands beyond this server's size limit and was stopped.")
                        dst.write(chunk)
                ds.files_done += 1
        zip_path.unlink(missing_ok=True)                  # keep disk free: the extracted copy is enough
        ds.message = "Finding class folders"
        ds.root = detect_dataset_root(out)
        classes = []
        for c in sorted(p for p in ds.root.iterdir() if p.is_dir()):
            classes.append({"name": c.name, "images": _count_images(c)})
        ds.classes = classes
        ds.total_images = sum(c["images"] for c in classes)
        ds.extra_files = ds.files_total - ds.total_images
        ds.state, ds.message = "ready", f"{ds.total_images:,} images in {len(classes)} classes"
    except IngestError as exc:
        ds.state, ds.error, ds.message = "failed", str(exc), str(exc)
        shutil.rmtree(out, ignore_errors=True)
    except Exception as exc:                                  # unexpected: do not leak internals
        ds.state, ds.error = "failed", "Something went wrong while reading the ZIP file."
        ds.message = ds.error
        print(f"[ingest] unexpected error for {ds.id}: {type(exc).__name__}: {exc}", flush=True)
        shutil.rmtree(out, ignore_errors=True)


def import_from_url(settings: Settings, ds: Dataset, url: str) -> None:
    """Download a ZIP from a public link (redirects re-checked), then extract it."""
    base = dataset_dir(settings, ds)
    zip_path = base / "upload.zip"
    ds.state, ds.message = "downloading", "Connecting"
    try:
        current = friendly_url(url)
        with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(20.0, read=60.0),
                          headers={"User-Agent": "VisionLab/1.0"}) as client:
            for _hop in range(6):
                try:
                    current = check_url(current)
                except UnsafeURL as exc:
                    raise IngestError(str(exc))
                with client.stream("GET", current) as resp:
                    peer = (resp.extensions.get("network_stream").get_extra_info("server_addr")
                            if resp.extensions.get("network_stream") else None)
                    if peer and not is_public_ip(peer[0]):
                        raise IngestError("That address is not a public internet address.")
                    if resp.is_redirect:
                        current = str(httpx.URL(current).join(resp.headers.get("location", "")))
                        continue
                    if resp.status_code != 200:
                        raise IngestError(f"The link returned HTTP {resp.status_code}. Check that it is a public, direct download link.")
                    length = resp.headers.get("content-length")
                    ds.bytes_total = int(length) if length and length.isdigit() else None
                    if ds.bytes_total and ds.bytes_total > settings.max_upload_bytes:
                        raise IngestError(f"The file is {ds.bytes_total / 1e6:,.0f} MB; this server accepts up to {settings.max_upload_mb} MB.")
                    ds.message = "Downloading"
                    with open(zip_path, "wb") as fh:
                        for chunk in resp.iter_bytes(1 << 20):
                            ds.bytes_done += len(chunk)
                            if ds.bytes_done > settings.max_upload_bytes:
                                raise IngestError(f"The download exceeded {settings.max_upload_mb} MB and was stopped.")
                            fh.write(chunk)
                    break
            else:
                raise IngestError("The link redirected too many times.")
        if ds.bytes_total is None:
            ds.bytes_total = ds.bytes_done
    except IngestError as exc:
        ds.state, ds.error, ds.message = "failed", str(exc), str(exc)
        return
    except (httpx.HTTPError, OSError) as exc:
        ds.state, ds.error = "failed", f"The download failed ({type(exc).__name__}). Check the link and try again."
        ds.message = ds.error
        return
    extract_zip(settings, ds)


def make_thumb(src: Path, dst: Path, size: int) -> Path:
    if dst.exists():
        return dst
    img = read_image(src)
    if img is None:
        raise FileNotFoundError("unreadable image")
    img = to_uint8(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    h, w = img.shape[:2]
    scale = size / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise IOError("thumbnail encoding failed")
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(dst)
    return dst
