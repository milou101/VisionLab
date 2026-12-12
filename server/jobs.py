"""Job queue: a bounded FIFO served by a few worker threads, with live queue positions and cancellation."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import deque
from typing import Callable

from server.progress import Tracker


class QueueFull(Exception):
    pass


class JobCancelled(Exception):
    pass


class Job:
    def __init__(self, kind: str, dataset_id: str, owner: str, stages: list, params: dict,
                 run: Callable[["Job"], None], parent: str | None = None):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.dataset_id, self.owner, self.parent = kind, dataset_id, owner, parent
        self.params = params                  # public parameters (shown back to the client)
        self.secret: dict = {}                # e.g. a visitor's API key: never serialised, cleared after the run
        self.state = "queued"                 # queued | running | done | failed | cancelled
        self.error: str | None = None
        self.created = time.time()
        self.started = self.finished = None
        self.tracker = Tracker(stages)
        self.cancel_flag = threading.Event()
        self.run = run
        self.result: dict | None = None
        self.ctx: dict = {}                   # in-memory handles (store, index, plan, paths)
        self.last_access = time.time()

    def cancelled(self) -> bool:
        return self.cancel_flag.is_set()

    def check_cancel(self) -> None:
        if self.cancel_flag.is_set():
            raise JobCancelled()


class JobManager:
    def __init__(self, workers: int = 1, max_queue: int = 20):
        self.jobs: dict[str, Job] = {}
        self.waiting: deque[Job] = deque()
        self.max_queue = max_queue
        self._cv = threading.Condition()
        self._running = 0
        self._stop = False
        self.threads = [threading.Thread(target=self._loop, daemon=True, name=f"job-worker-{i}")
                        for i in range(max(1, workers))]
        for t in self.threads:
            t.start()

    def submit(self, job: Job) -> Job:
        with self._cv:
            if len(self.waiting) >= self.max_queue:
                raise QueueFull()
            self.jobs[job.id] = job
            self.waiting.append(job)
            self._cv.notify()
        return job

    def position(self, job: Job) -> int | None:
        """1 = next to run. None if not waiting."""
        with self._cv:
            try:
                return list(self.waiting).index(job) + 1
            except ValueError:
                return None

    def cancel(self, job: Job) -> None:
        job.cancel_flag.set()
        with self._cv:
            if job in self.waiting:
                self.waiting.remove(job)
                job.state, job.finished = "cancelled", time.time()
                job.tracker.log("warning", "Cancelled before it started.")

    def stats(self) -> dict:
        with self._cv:
            return {"queued": len(self.waiting), "running": self._running, "workers": len(self.threads)}

    def active_for(self, owner: str) -> int:
        with self._cv:
            return sum(1 for j in self.jobs.values() if j.owner == owner and j.state in ("queued", "running"))

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self.waiting and not self._stop:
                    self._cv.wait(timeout=1.0)
                if self._stop:
                    return
                job = self.waiting.popleft()
                self._running += 1
            try:
                job.state, job.started = "running", time.time()
                job.tracker.started = job.started          # elapsed time counts from the real start
                job.run(job)
                if job.state == "running":
                    job.state = "done"
            except JobCancelled:
                job.state = "cancelled"
                job.tracker.log("warning", "Cancelled.")
            except Exception as exc:
                job.state = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.tracker.log("error", job.error)
                print(f"[job {job.id}] failed:\n{traceback.format_exc()}", flush=True)
            finally:
                job.finished = time.time()
                job.secret.clear()
                with self._cv:
                    self._running -= 1

    def shutdown(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
