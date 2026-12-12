"""Live progress tracking. Everything reported here is measured from real completions:
rates come from a sliding window of (time, items-done) samples, ETA = remaining / measured rate."""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

WINDOW_SECONDS = 8.0        # rate is measured over (up to) the last 8 seconds
MIN_WINDOW_SECONDS = 1.0    # need this much history before a rate/ETA is shown
MAX_BUCKETS = 240           # cells in the contact-sheet display


class Stage:
    def __init__(self, sid: str, label: str, weight: float, unit: str = "images"):
        self.id, self.label, self.weight, self.unit = sid, label, weight, unit
        self.status = "pending"            # pending | active | done | error | skipped
        self.started = self.ended = None
        self.done = 0
        self.total: int | None = None
        self.bytes_done = 0
        self.samples: deque = deque()      # (t, done, bytes_done)
        self.detail = ""


class Tracker:
    def __init__(self, stages: list[tuple[str, str, float, str]], clock: Callable[[], float] = time.time):
        self._lock = threading.Lock()
        self._clock = clock
        self.stages = {s[0]: Stage(*s) for s in stages}
        self.order = [s[0] for s in stages]
        self.events: list[dict] = []
        self.agent: list[dict] = []
        self.current = ""
        self.unreadable = 0
        self.reused = 0
        self.buckets: list[list[int]] = []     # per cell: [images_total, images_done, images_bad]
        self.started = clock()

    # ------------------------------------------------------------- writers
    def log(self, level: str, message: str, stage: str | None = None) -> None:
        with self._lock:
            self.events.append({"i": len(self.events), "t": round(self._clock() - self.started, 2),
                                "level": level, "stage": stage, "message": message})
            if len(self.events) > 2000:           # keep memory bounded; cursor stays valid via 'i'
                del self.events[:500]

    def start(self, sid: str, total: int | None = None, detail: str = "") -> None:
        with self._lock:
            s = self.stages[sid]
            s.status, s.started, s.total, s.done, s.detail = "active", self._clock(), total, 0, detail
            s.samples.clear()
            s.samples.append((s.started, 0, 0))
            self.buckets = []
            if total:
                n = min(total, MAX_BUCKETS)
                self.buckets = [[0, 0, 0] for _ in range(n)]
                for i in range(total):
                    self.buckets[i * n // total][0] += 1

    def update(self, sid: str, done: int, total: int | None = None, bytes_done: int | None = None,
               current: str | None = None, unreadable: int | None = None, reused: int | None = None,
               bucket: tuple[int, str] | None = None) -> None:
        with self._lock:
            s = self.stages[sid]
            now = self._clock()
            if total is not None and total != s.total:
                s.total = total
            s.done = done
            if bytes_done is not None:
                s.bytes_done = bytes_done
            if current is not None:
                self.current = current
            if unreadable is not None:
                self.unreadable = unreadable
            if reused is not None:
                self.reused = reused
            s.samples.append((now, done, s.bytes_done))
            while len(s.samples) > 2 and now - s.samples[1][0] > WINDOW_SECONDS:
                s.samples.popleft()
            if bucket is not None and self.buckets and s.total:
                idx, status = bucket
                cell = self.buckets[min(idx * len(self.buckets) // s.total, len(self.buckets) - 1)]
                cell[1] += 1
                cell[2] += status in ("corrupted", "oversized", "unreadable")

    def finish(self, sid: str, status: str = "done", detail: str | None = None) -> None:
        with self._lock:
            s = self.stages[sid]
            s.status, s.ended = status, self._clock()
            if status == "done" and s.total:
                s.done = s.total
            if detail is not None:
                s.detail = detail

    def agent_event(self, node: str, text: str) -> None:
        with self._lock:
            self.agent.append({"t": round(self._clock() - self.started, 2), "node": node, "text": text})

    # ------------------------------------------------------------- readers
    def _rate(self, s: Stage) -> tuple[float | None, float | None]:
        if len(s.samples) < 2:
            return None, None
        (t0, d0, b0), (t1, d1, b1) = s.samples[0], s.samples[-1]
        if t1 - t0 < MIN_WINDOW_SECONDS or d1 <= d0:
            return None, None
        dt = t1 - t0
        return (d1 - d0) / dt, ((b1 - b0) / dt if b1 > b0 else None)

    def snapshot(self, since: int = 0) -> dict:
        with self._lock:
            now = self._clock()
            stages, frac_sum, w_sum, active = [], 0.0, 0.0, None
            for sid in self.order:
                s = self.stages[sid]
                if s.status == "active":
                    active = s
                elapsed = ((s.ended or now) - s.started) if s.started else 0.0
                frac = 1.0 if s.status == "done" else (s.done / s.total if s.status == "active" and s.total else 0.0)
                frac_sum += s.weight * min(frac, 1.0)
                w_sum += s.weight
                stages.append({"id": sid, "label": s.label, "status": s.status, "done": s.done, "total": s.total,
                               "unit": s.unit, "seconds": round(elapsed, 2), "detail": s.detail,
                               "percent": None if s.total is None else round(100 * min(frac, 1.0), 1)})
            rate = mbps = eta = None
            if active is not None:
                rate, bps = self._rate(active)
                mbps = bps / 1e6 if bps else None
                if rate and active.total:
                    eta = max(0.0, (active.total - active.done) / rate)
            return {
                "stages": stages, "active_stage": active.id if active else None,
                "overall_percent": round(100 * frac_sum / w_sum, 1) if w_sum else 0.0,
                "elapsed_seconds": round(now - self.started, 1),
                "rate": round(rate, 2) if rate else None, "rate_unit": f"{active.unit}/s" if active else None,
                "mb_per_second": round(mbps, 2) if mbps else None,
                "eta_seconds": round(eta, 1) if eta is not None else None,
                "current": self.current, "unreadable": self.unreadable, "reused": self.reused,
                "buckets": [[c[1], c[2], c[0]] for c in self.buckets],
                "events": [e for e in self.events if e["i"] >= since],
                "event_cursor": (self.events[-1]["i"] + 1) if self.events else since,
                "agent": list(self.agent),
            }
