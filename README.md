# VisionLab

An AI assistant that checks an image dataset **before** you train a CNN on it. Upload a ZIP of class folders and VisionLab measures quality (blur, brightness, contrast), finds exact and near-duplicate images, checks sizes and class balance, recommends only the preprocessing the measurements justify, and can then produce a processed copy of the dataset. Built with OpenCV, LangChain, LangGraph and (optionally) Google Gemini.

It runs two ways: as a **web application** (this document) and as the original **Colab notebook** (`main.ipynb`, unchanged workflow).

> VisionLab measures image files. It does not train a model, does not verify that labels are correct, and cannot prove a dataset is suitable for training.

## What the web app does

1. Add a dataset: upload a ZIP (progress, speed and time left are measured in the browser) or import a public link.
2. Pick what to check (plain-language request, model input size, optional Gemini, optional thresholds).
3. Watch the real run: stage list, percent, images found / done / left / unreadable, images per second, MB per second, time left, the file being read, a contact-sheet of the images as they finish, the agent's decisions, and a log.
4. Read the results: summary and readiness table, charts, problem images with thumbnails, duplicate groups, recommendations, tool history.
5. Choose preprocessing operations, run them on a separate copy, compare originals and processed images side by side, download everything.

Everything shown comes from an actual execution. The time-left figure is `remaining / measured rate`, where the rate is measured over a sliding window of the last ~8 seconds of real completions; it is blank until at least a second of data exists and it moves when the speed changes. "Overall %" is a weighted average of the steps (documented in `server/runner.py`), the per-step percentages are exact counts.

## Run it locally

```bash
pip install -r requirements-server.txt
uvicorn server.app:app --port 7860        # then open http://localhost:7860
```

## Deploy it (free)

I could not deploy this for you from my environment; it needs your account. These are the steps, verified locally with the exact Docker start command but **not** on a real host. Free-tier terms change, so confirm them on the provider's page.

**Hugging Face Spaces is no longer an option for new free accounts:** Docker Spaces now require a paid plan to create.

### Option A: Render free web service (no card, public HTTPS URL)

1. Put this folder in a new GitHub repository.
2. On render.com: **New +, Blueprint**, choose the repository. `render.yaml` selects the Docker runtime and the free plan.
3. Optional: set `GOOGLE_API_KEY` (a free Google AI Studio key) so visitors can use a shared Gemini key. Visitors can also paste their own key in the UI; it is used for that run only and is never stored.
4. Wait for the build, then open the `https://<name>.onrender.com` URL.

What the free plan means in practice (as stated on Render's pricing page when I checked; verify at render.com/free): about 512 MB RAM and a fraction of a CPU, the service **sleeps after ~15 minutes without traffic** (the first visit afterwards waits while it wakes), and the disk is wiped on every restart. Measured here, the server uses ~160 MB idle and ~270 MB at peak while analysing and preprocessing 400 images of 512x512, so it fits, but a CPU that slow will make large datasets take minutes: that is exactly what the live progress and measured time-left are for. `render.yaml` ships conservative caps (150 MB upload, 5,000 files, 8-megapixel images).

### Option B: any Docker host

`docker build -t visionlab . && docker run -p 7860:7860 visionlab`. Works on Koyeb, Fly.io, a VPS, or an always-free cloud VM (some of these ask for a card for identity checks). More CPU and RAM means faster scans and larger caps: raise the variables below. Keep **one worker process**: the queue and progress live in memory.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | none | Optional shared Gemini key |
| `VISIONLAB_GEMINI_MODEL` | `gemini-2.5-flash` | Change if your key lacks access |
| `VISIONLAB_GEMINI_JOBS_PER_HOUR` | 15 | Cap on runs using the shared key |
| `VISIONLAB_MAX_UPLOAD_MB` / `_MAX_UNCOMPRESSED_MB` / `_MAX_FILES` | 500 / 1500 / 20000 | Upload and ZIP-bomb limits |
| `VISIONLAB_WORKERS` | 1 | Analyses run at the same time; others wait in the queue |
| `VISIONLAB_SCAN_THREADS` | min(4, CPUs) | Threads decoding images inside one run |
| `VISIONLAB_MAX_QUEUE` / `_MAX_ACTIVE_PER_IP` | 20 / 2 | Queue length, runs per visitor |
| `VISIONLAB_MAX_PIXELS` / `_INFLIGHT_PIXELS` | 12M / 24M | Largest image, and total pixels decoded at once (RAM guard) |
| `VISIONLAB_TTL_MINUTES` | 180 | Uploaded data and results are deleted this long after last use |
| `VISIONLAB_ALLOW_URL_IMPORT` | 1 | Set 0 to disable link imports |
| `VISIONLAB_DATA_DIR` | `/tmp/visionlab` | Scratch space |

## Performance work

The original tools each re-read the dataset: structure check, quality, duplicates and dimensions decoded every image separately (about 3 decodes per image), and each tool walked the folders again.

- **Single pass** (`core/scan.py`): each file is read once and decoded once; size, channels, brightness, contrast, blur (Laplacian variance), MD5 and perceptual hash all come from that one decode. Large temporary int64 arrays in the colour check were replaced by OpenCV absolute differences.
- **Cached index**: measurements are saved per dataset and reused when a file's size and modified time are unchanged. A second analysis of the same dataset reuses all of them, and changing thresholds only recomputes the flags (milliseconds).
- **Exact near-duplicate search without comparing every pair**: the 64-bit hash is split into `threshold + 1` chunks; two hashes within the threshold must match on at least one chunk (pigeonhole), so only hashes sharing a chunk are compared. A test checks the result is identical to the brute-force comparison at thresholds 0 to 12.
- **Threads with a memory guard**: OpenCV releases the GIL, so decoding runs on a thread pool, while a pixel budget bounds how many pixels are in memory at once; images over the size limit are reported, not decoded.
- **Preprocessing** uses the same pool and one read per image; output names are decided up front, so parallel and sequential runs produce byte-identical files (tested). The download ZIP is written without recompression because PNGs are already compressed.

Equivalence tests (`tests/test_core_equivalence.py`) assert that the fast engine gives the same dataset statistics, quality flags and records, dimension report and duplicate groups as the original tools.

Measured in my test environment (1 CPU core, synthetic 512x512 PNGs, loopback network):

| Test | Result |
|---|---|
| 400 images, original 4 tools vs single pass, 1 thread | 8.1 s vs 3.3 s (2.5x), decodes per image 3.0 vs 1.0 |
| Re-analysing the same dataset | measurement pass 0.02 s (all 400 reused) |
| Full web run on 400 images (upload, scan, agent, charts, report) | scan 3.8 s at ~105 images/s; whole analysis 6.6 s |
| Preprocessing 400 images + ZIP | 3.5 s |
| Server memory | ~160 MB idle, ~270 MB peak |

These show relative gains and that the pipeline works; they say nothing certain about a free host's slower CPU or about multi-core speed-ups, which I could not measure.

## Security notes for a public server

ZIP extraction rejects path traversal, caps file count and real extracted bytes (declared sizes can lie), and removes the ZIP after extraction. Link imports only accept http(s) URLs whose host resolves to public addresses, re-checked on every redirect and against the connected address, with a size cap. Thumbnail and download endpoints only serve files inside the job or dataset folder. All page text from user data is inserted as text, never HTML (tested with hostile folder and file names). Visitors' Gemini keys are kept in memory for the one run. There are no accounts: each visitor is limited by IP, which is a coarse control.

## Honest limits

- Free hosts sleep, restart and wipe data; a run in progress is lost if the server restarts.
- The queue is in memory on one process; it protects the server, but a busy free server will make people wait (their queue position is shown).
- Uploads go through the host's proxy; very large files on slow connections may hit timeouts that this app cannot control.
- Images are decoded fully, so time grows with image count and size.
- The shared Gemini key is rate limited by Google and by the per-hour cap above; without Gemini the same agent and tools run with keyword intent and a computed summary (the UI says which one was used).
- Kaggle dataset pages need a login, so import by link does not work for them: download the ZIP, then upload it.

## Tests

```bash
pip install -r requirements-server.txt pytest pytest-timeout
python -m pytest -q          # 76 tests: tools, equivalence, agent graph, progress/ETA, server API, security
```
`tests/ui/` has a jsdom script that drives the real page against a running server (`npm i jsdom @napi-rs/canvas`, `python tests/ui/make_ui_dataset.py`, then `node tests/ui/ui_smoke.js`). It covers upload, live run, results, preprocessing, comparison and a hostile-name check. Visual layout has been reviewed only in the DOM, not in a real browser.

## Layout

`core/` single-pass scanner and index analysers · `tools/` original tools · `agent/` LangChain tools and LangGraph agent · `preprocessing/` pipeline · `visualization/` charts · `server/` FastAPI app, queue, progress, ingestion, runner, `static/` UI · `main.ipynb` Colab notebook.
