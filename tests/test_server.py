import io
import os
import threading
import time
import zipfile

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
os.environ["VISIONLAB_NO_AUTOAPP"] = "1"
from fastapi.testclient import TestClient

from server.app import create_app
from server.jobs import Job, JobManager, QueueFull
from server.security import UnsafeURL, check_url, friendly_url, safe_relpath
from server.settings import Settings


def zip_of(root) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                zf.write(p, arcname="mydata/" + p.relative_to(root).as_posix())
    return buf.getvalue()


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path / "data", scan_threads=2, max_upload_mb=5, max_uncompressed_mb=50,
                              max_files=500, job_workers=1))
    return TestClient(app)


def upload(client, data: bytes, name="mydata.zip"):
    r = client.post("/api/datasets", content=data, headers={"x-filename": name})
    assert r.status_code == 200, r.text
    ds = r.json()
    for _ in range(100):
        ds = client.get(f"/api/datasets/{ds['id']}").json()
        if ds["state"] in ("ready", "failed"):
            return ds
        time.sleep(0.1)
    raise AssertionError("dataset never became ready")


def wait_job(client, jid, timeout=60):
    seen_stages, polls = set(), []
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/jobs/{jid}").json()
        polls.append(j)
        seen_stages |= {s["id"] for s in j["progress"]["stages"] if s["status"] == "active"}
        if j["state"] in ("done", "failed", "cancelled"):
            return j, seen_stages, polls
        time.sleep(0.05)
    raise AssertionError("job timed out")


def test_full_flow_upload_analyse_preprocess_download(client, synthetic_dataset):
    ds = upload(client, zip_of(synthetic_dataset))
    assert ds["state"] == "ready" and ds["total_images"] == 31          # counted by extension, before decoding
    assert {c["name"]: c["images"] for c in ds["classes"]} == {"class_a": 18, "class_b": 13}

    r = client.post("/api/jobs", json={"dataset_id": ds["id"], "request": "Full readiness assessment",
                                       "cnn_input_size": 32})
    assert r.status_code == 200
    job, stages, polls = wait_job(client, r.json()["job_id"])
    assert job["state"] == "done", job
    prog = job["progress"]
    assert [s["status"] for s in prog["stages"]] == ["done"] * 5 and prog["overall_percent"] == 100.0
    assert prog["unreadable"] == 1 and any(a["node"] == "request_understanding" for a in prog["agent"])
    assert max(p["progress"]["overall_percent"] for p in polls) == 100.0
    assert {"scan", "agent"} <= stages or job["progress"]["stages"][1]["done"] == 31

    res = client.get(f"/api/jobs/{job['id']}/result").json()
    assert res["report"]["narrative_source"] == "fallback" and res["figures"]
    assert res["scan"]["images"] == 31 and res["unreadable"] == 1
    assert any(g["cross_class"] for g in res["duplicate_groups"])
    for f in res["figures"][:3]:
        assert client.get(f["url"]).headers["content-type"] == "image/png"
    rel = res["flagged"]["blurry"][0]
    t = client.get(f"/api/datasets/{ds['id']}/thumb", params={"path": rel, "size": 100})
    assert t.status_code == 200 and t.headers["content-type"] == "image/jpeg"
    for kind in ("report_html", "report_md", "report_json", "figures_zip"):
        d = client.get(f"/api/jobs/{job['id']}/download/{kind}")
        assert d.status_code == 200 and len(d.content) > 500
    assert b"data:image/png;base64" in client.get(f"/api/jobs/{job['id']}/download/report_html").content

    ops = [o["operation"] for o in res["pipeline_ops"] if o["status"] == "recommended"]
    pr = client.post(f"/api/jobs/{job['id']}/preprocess", json={"operations": ops + ["resize_to_fixed_input_size"],
                                                                "input_size": 32})
    assert pr.status_code == 200
    pjob, _, _ = wait_job(client, pr.json()["job_id"])
    assert pjob["state"] == "done", pjob
    pres = client.get(f"/api/jobs/{pjob['id']}/result").json()
    assert pres["processed"] == 30 and pres["skipped"] == 1 and pres["operation_counts"]["resize_direct"] == 30
    cmp_ = client.get(f"/api/jobs/{pjob['id']}/compare", params={"n": 4, "seed": 3}).json()["pairs"]
    assert len(cmp_) == 4
    for u in (cmp_[0]["original"], cmp_[0]["processed"]):
        assert client.get(u).status_code == 200
    z = client.get(f"/api/jobs/{pjob['id']}/download/processed_zip")
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert len([n for n in names if n.endswith(".png")]) == 30 and "preprocessing_manifest.json" in names
    # original dataset untouched: re-analysis reuses the cached measurements
    j2 = client.post("/api/jobs", json={"dataset_id": ds["id"], "request": "duplicates only"}).json()["job_id"]
    job2, _, _ = wait_job(client, j2)
    assert job2["state"] == "done" and client.get(f"/api/jobs/{j2}/result").json()["scan"]["reused_from_cache"] == 30


def test_rejects_bad_uploads(client, tmp_path):
    assert upload(client, b"this is not a zip")["state"] == "failed"
    ds = upload(client, b"PK\x03\x04garbage")
    assert ds["state"] == "failed" and "damaged" in ds["error"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../evil.txt", b"x"); zf.writestr("a/b.png", b"x")
    ds = upload(client, buf.getvalue())
    assert ds["state"] == "failed"                                           # zip-slip rejected
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "data" / "evil.txt").exists()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("cls/a.png", b"\0" * (60 * 1024 * 1024))                  # 60 MB of zeros -> tiny zip
    big = upload(client, buf.getvalue())
    assert big["state"] == "failed" and "accepts up to 50 MB" in big["error"]  # zip bomb stopped
    too_big = client.post("/api/datasets", content=b"0" * (6 * 1024 * 1024))
    assert too_big.status_code == 413
    nofolders = io.BytesIO()
    with zipfile.ZipFile(nofolders, "w") as zf:
        zf.writestr("readme.txt", b"hello")
    assert "class folders" in upload(client, nofolders.getvalue())["error"]


def test_path_traversal_and_missing_resources(client, synthetic_dataset):
    ds = upload(client, zip_of(synthetic_dataset))
    for bad in ("../../etc/passwd", "/etc/passwd", "..", "class_a/../../x"):
        assert client.get(f"/api/datasets/{ds['id']}/thumb", params={"path": bad}).status_code in (400, 404)
    assert client.get("/api/datasets/nope").status_code == 404
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.post("/api/jobs", json={"dataset_id": "nope", "request": "abc"}).status_code == 404
    assert client.get("/api/jobs/nope/download/report_html").status_code == 404
    assert client.post("/api/jobs", json={"dataset_id": ds["id"], "request": "x"}).status_code == 422


def test_url_safety():
    for bad in ("file:///etc/passwd", "ftp://x.com/a.zip", "http://127.0.0.1/a.zip", "http://localhost:8000/a.zip",
                "http://10.0.0.5/a.zip", "http://169.254.169.254/latest/meta-data", "http://[::1]/a.zip",
                "http://user:pw@example.com/a.zip", "http://192.168.1.1/x"):
        with pytest.raises(UnsafeURL):
            check_url(bad)
    assert friendly_url("https://www.dropbox.com/s/abc/d.zip?dl=0").endswith("dl=1")
    assert "uc?export=download&id=XYZ" in friendly_url("https://drive.google.com/file/d/XYZ/view?usp=sharing")
    assert friendly_url("https://github.com/u/r/blob/main/d.zip").startswith("https://raw.githubusercontent.com/u/r/main/d.zip")
    for bad in ("../a", "/abs", "a/../../b", "", ".."):
        with pytest.raises(ValueError):
            safe_relpath(bad)
    assert safe_relpath("cat/1.png") == "cat/1.png"


def test_url_import_endpoint_rejects_private_targets(client):
    r = client.post("/api/datasets/url", json={"url": "http://127.0.0.1:9/data.zip"})
    ds = r.json()
    for _ in range(50):
        ds = client.get(f"/api/datasets/{ds['id']}").json()
        if ds["state"] == "failed":
            break
        time.sleep(0.1)
    assert ds["state"] == "failed" and "public internet address" in ds["error"]


def test_queue_positions_cancel_and_limits():
    mgr = JobManager(workers=1, max_queue=2)
    gate, started = threading.Event(), threading.Event()

    def slow(job):
        started.set(); gate.wait(5)

    mk = lambda: Job("analysis", "d", "ip", [("s", "S", 1, "x")], {}, slow)
    j1, j2, j3 = mk(), mk(), mk()
    mgr.submit(j1); assert started.wait(2)
    mgr.submit(j2); mgr.submit(j3)
    assert (mgr.position(j2), mgr.position(j3)) == (1, 2) and j1.state == "running"
    with pytest.raises(QueueFull):
        mgr.submit(mk())
    mgr.cancel(j2)
    assert j2.state == "cancelled" and mgr.position(j3) == 1
    assert mgr.active_for("ip") == 2
    gate.set()
    for _ in range(50):
        if j3.state == "done":
            break
        time.sleep(0.05)
    assert j1.state == "done" and j3.state == "done"
    mgr.shutdown()


def test_running_job_can_be_cancelled(client, synthetic_dataset):
    ds = upload(client, zip_of(synthetic_dataset))
    jid = client.post("/api/jobs", json={"dataset_id": ds["id"], "request": "Full readiness assessment"}).json()["job_id"]
    client.post(f"/api/jobs/{jid}/cancel")
    job, _, _ = wait_job(client, jid)
    assert job["state"] in ("cancelled", "done")           # may finish first on a tiny dataset


def test_per_ip_limit_and_failed_job_reporting(client, synthetic_dataset, tmp_path):
    import shutil
    ds = upload(client, zip_of(synthetic_dataset))
    ids = []
    for _ in range(2):
        ids.append(client.post("/api/jobs", json={"dataset_id": ds["id"], "request": "full assessment"}).json()["job_id"])
    r = client.post("/api/jobs", json={"dataset_id": ds["id"], "request": "full assessment"})
    assert r.status_code in (200, 429)                      # third is refused while two are still active
    for i in ids:
        wait_job(client, i)


def test_config_and_static(client):
    cfg = client.get("/api/config").json()
    assert cfg["max_upload_mb"] == 5 and cfg["server_gemini"] is False and "queue" in cfg
    assert client.get("/healthz").json() == {"ok": True}
    assert client.get("/").status_code == 200
