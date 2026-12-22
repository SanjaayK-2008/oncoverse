from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
import os
from pathlib import Path
from threading import Lock
import time
from typing import Any

from fastapi import Header, HTTPException, Request

from ..core.exceptions import InferenceError
from ..core.paths import resolve_path
from ..experiments.tracker import ExperimentTracker


def get_tracker() -> ExperimentTracker:
    return ExperimentTracker()


def get_checkpoint_path(checkpoint: str) -> Path:
    path = resolve_path(checkpoint)
    if path.suffix.lower() not in {".pt", ".pth", ".ckpt"}:
        raise InferenceError("Checkpoint must use a .pt, .pth, or .ckpt extension")
    if not path.is_file():
        raise InferenceError(f"Checkpoint not found: {path}")
    return path


def require_integration_api_key(x_oncoverse_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("ONCOVERSE_API_KEY")
    if expected and x_oncoverse_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing OncoVerse integration API key")


class IntegrationRateLimiter:
    def __init__(self, limit: int = 60, window_seconds: float = 60.0):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if isinstance(window_seconds, bool) or not isinstance(window_seconds, (int, float)) or window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.limit = limit
        self.window_seconds = float(window_seconds)
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def __call__(self, request: Request) -> None:
        client = request.client.host if request.client else "local"
        key = f"{client}:{request.url.path}"
        now = time.monotonic()
        with self._lock:
            events = self._events[key]
            while events and now - events[0] >= self.window_seconds:
                events.popleft()
            if len(events) >= self.limit:
                retry_after = max(1, int(self.window_seconds - (now - events[0])) + 1)
                raise HTTPException(
                    status_code=429, detail="Integration API rate limit exceeded",
                    headers={"Retry-After": str(retry_after)},
                )
            events.append(now)
            if len(self._events) > 10_000:
                stale = [name for name, values in self._events.items() if not values or now - values[-1] >= self.window_seconds]
                for name in stale:
                    self._events.pop(name, None)


integration_rate_limit = IntegrationRateLimiter(
    limit=int(os.environ.get("ONCOVERSE_INTEGRATION_RATE_LIMIT", "60")),
    window_seconds=float(os.environ.get("ONCOVERSE_INTEGRATION_RATE_WINDOW", "60")),
)


def integration_security() -> dict[str, Any]:
    return {
        "api_key_configured": bool(os.environ.get("ONCOVERSE_API_KEY")),
        "rate_limit": integration_rate_limit.limit,
        "rate_window_seconds": integration_rate_limit.window_seconds,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
