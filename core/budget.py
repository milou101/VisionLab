"""Memory guard: bounds the total pixels being decoded at once (protects small free-tier hosts)."""
from __future__ import annotations

import threading


class PixelBudget:
    """Blocking counter. An image's pixels are reserved before decoding and released after.

    Decoding a W x H image needs roughly 3 * W * H bytes, and blur measurement (Laplacian in
    float64) another 8 * W * H, so the in-flight pixel count is what really bounds RAM.
    """

    def __init__(self, max_inflight_pixels: int):
        self.capacity = int(max_inflight_pixels)
        self._used = 0
        self._cv = threading.Condition()

    def acquire(self, pixels: int) -> None:
        pixels = min(int(pixels), self.capacity)   # a single huge image may use the whole budget
        with self._cv:
            while self._used + pixels > self.capacity and self._used > 0:
                self._cv.wait(timeout=1.0)
            self._used += pixels

    def release(self, pixels: int) -> None:
        pixels = min(int(pixels), self.capacity)
        with self._cv:
            self._used = max(0, self._used - pixels)
            self._cv.notify_all()
