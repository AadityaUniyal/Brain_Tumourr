"""Per-client rate limiting for the expensive routes (model inference), in memory.

The app runs as a single replica, so an in-process sliding window is enough; with more replicas each one limits
independently, which only makes the limit looser, never stricter.
"""
from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict, deque
from typing import Deque, Optional

from fastapi import HTTPException, Request


def client_ip(request: Request) -> str:
    """The caller's address. Behind Azure Container Apps the ingress appends the real client address as the LAST
    X-Forwarded-For entry; earlier entries come from the client and can be forged, so they are ignored."""
    xff = request.headers.get("x-forwarded-for")
    if xff:
        last = xff.split(",")[-1].strip()
        if last:
            return last
    return request.client.host if request.client else "unknown"


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, max_keys: int = 10_000):
        self.limit = max(1, int(limit))
        self.window = float(window_s)
        self.max_keys = max_keys
        self._hits: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self._lock = threading.Lock()

    def hit(self, key: str, now: Optional[float] = None) -> Optional[float]:
        """Records a request. Returns None if allowed, else the seconds until the next one would be."""
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits.pop(key, None) or deque()
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                self._hits[key] = q
                return max(0.0, self.window - (now - q[0]))
            q.append(now)
            self._hits[key] = q  # most recently used last
            while len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)
            return None


ANALYSIS_LIMITER = SlidingWindowLimiter(int(os.getenv("SULCUS_RATE_LIMIT_PER_MIN", "30")))


def limit_analysis(request: Request) -> None:
    """FastAPI dependency for inference routes: 429 with Retry-After once a client exceeds the per-minute limit."""
    retry = ANALYSIS_LIMITER.hit(client_ip(request))
    if retry is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many analyses from this address in the last minute. Wait a moment, or analyse on your own device.",
            headers={"Retry-After": str(max(1, math.ceil(retry)))},
        )
