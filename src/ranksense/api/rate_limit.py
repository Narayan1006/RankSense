"""In-memory sliding-window rate limiter for sensitive endpoints."""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """
    Thread-safe per-key sliding-window rate limiter.

    Limitation: state is process-local in-memory, so counters reset on restart
    and are not shared across multiple worker processes or replicas. In multi-worker
    production deployments, replace this with a Redis-backed sliding-window/token-bucket
    limiter.
    """

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: int) -> None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(window_seconds - (now - q[0])))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def rate_limit_dependency(
    bucket: str,
    limit_fn: Callable[[Request], tuple[int, int]],
) -> Callable[[Request], None]:
    """Create a FastAPI dependency applying SlidingWindowRateLimiter by client IP."""

    def _dependency(request: Request) -> None:
        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        client_ip = request.client.host if request.client else "unknown"
        limit, window = limit_fn(request)
        limiter.check(f"{bucket}:{client_ip}", limit=limit, window_seconds=window)

    return _dependency
