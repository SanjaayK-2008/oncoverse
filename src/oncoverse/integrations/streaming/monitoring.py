"""Thread-safe runtime counters and bounded latency/error monitoring."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real
import threading
import time
from typing import Any

import numpy as np

from .contracts import StreamState, iso_timestamp, nonnegative_float


def json_safe(value: Any) -> Any:
    """Convert common scientific values to JSON-compatible snapshots."""
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if hasattr(value, "to_dict"):
        return json_safe(value.to_dict())
    return str(value)


class _LatencyStats:
    def __init__(self, reservoir_size: int = 1000):
        self.total = 0.0
        self.count = 0
        self.maximum = 0.0
        self.recent: deque[float] = deque(maxlen=reservoir_size)

    def add(self, seconds: float) -> None:
        seconds = nonnegative_float(seconds, "latency")
        self.total += seconds
        self.count += 1
        self.maximum = max(self.maximum, seconds)
        self.recent.append(seconds)

    def snapshot(self) -> dict[str, float | int | None]:
        average = self.total / self.count if self.count else None
        p95 = None
        if self.recent:
            ordered = sorted(self.recent)
            position = max(0, math.ceil(0.95 * len(ordered)) - 1)
            p95 = ordered[position]
        return {
            "count": self.count,
            "average_ms": average * 1000 if average is not None else None,
            "p95_ms": p95 * 1000 if p95 is not None else None,
            "max_ms": self.maximum * 1000,
            "total_seconds": self.total,
        }


@dataclass(frozen=True, slots=True)
class ErrorEvent:
    timestamp: float
    stage: str
    error_type: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": iso_timestamp(self.timestamp),
            "stage": self.stage,
            "error_type": self.error_type,
            "message": self.message,
        }


class StreamMetrics:
    """Atomic counters with bounded diagnostic history.

    All mutations and snapshots use a re-entrant lock, so API worker threads
    and event-loop tasks can observe a consistent view.
    """

    def __init__(self, *, device: str = "cpu", error_history: int = 50):
        self._lock = threading.RLock()
        self._device = str(device)
        self._error_history = positive_history_limit(error_history)
        self._counters: Counter[str] = Counter()
        self._drop_reasons: Counter[str] = Counter()
        self._errors: deque[ErrorEvent] = deque(maxlen=self._error_history)
        self._processing = _LatencyStats()
        self._inference = _LatencyStats()
        self._state = StreamState.CREATED
        self._started_monotonic: float | None = None
        self._finished_monotonic: float | None = None
        self._started_at: float | None = None
        self._finished_at: float | None = None

    def start(self, device: str | None = None) -> None:
        with self._lock:
            if device is not None:
                self._device = str(device)
            self._started_monotonic = time.monotonic()
            self._started_at = time.time()
            self._finished_monotonic = None
            self._finished_at = None
            self.set_state(StreamState.RUNNING)

    def finish(self) -> None:
        with self._lock:
            self._finished_monotonic = time.monotonic()
            self._finished_at = time.time()

    def set_state(self, state: StreamState | str) -> None:
        normalized = state if isinstance(state, StreamState) else StreamState(state)
        with self._lock:
            self._state = normalized

    @property
    def state(self) -> StreamState:
        with self._lock:
            return self._state

    def set_device(self, device: Any) -> None:
        with self._lock:
            self._device = str(device)

    def record_received(self, samples: int = 1, chunks: int = 1) -> None:
        with self._lock:
            self._counters["samples_received"] += max(0, int(samples))
            self._counters["chunks_received"] += max(0, int(chunks))

    def record_processed(self, samples: int = 1) -> None:
        with self._lock:
            self._counters["samples_processed"] += max(0, int(samples))

    def record_prediction(self, count: int = 1) -> None:
        with self._lock:
            self._counters["predictions_emitted"] += max(0, int(count))

    def record_window(self, count: int = 1) -> None:
        with self._lock:
            self._counters["windows_emitted"] += max(0, int(count))

    def record_drop(self, reason: str, count: int = 1) -> None:
        with self._lock:
            self._counters["samples_dropped"] += max(0, int(count))
            self._drop_reasons[str(reason)] += max(0, int(count))

    def record_processing(self, seconds: float) -> None:
        with self._lock:
            self._processing.add(seconds)

    def record_inference(self, seconds: float) -> None:
        with self._lock:
            self._inference.add(seconds)

    def record_error(self, error: BaseException, stage: str) -> None:
        event = ErrorEvent(time.time(), stage, type(error).__name__, str(error))
        with self._lock:
            self._counters["error_count"] += 1
            self._errors.append(event)

    def record_interruption(self) -> None:
        with self._lock:
            self._counters["interruptions"] += 1

    def record_retry(self, attempt: int, delay: float) -> None:
        with self._lock:
            self._counters["retry_attempts"] += 1
            self._counters["reconnections"] += 1
            self._last_retry = {
                "attempt": int(attempt),
                "delay_seconds": float(delay),
                "timestamp": iso_timestamp(time.time()),
            }

    def snapshot(self, queue_sizes: Mapping[str, int] | None = None) -> dict[str, Any]:
        with self._lock:
            now_mono = time.monotonic()
            end_mono = self._finished_monotonic or now_mono
            start_mono = self._started_monotonic or end_mono
            uptime = max(0.0, end_mono - start_mono)
            processed = int(self._counters["samples_processed"])
            predictions = int(self._counters["predictions_emitted"])
            return {
                "state": self._state.value,
                "device": self._device,
                "started_at": iso_timestamp(self._started_at),
                "finished_at": iso_timestamp(self._finished_at),
                "uptime_seconds": uptime,
                "samples_received": int(self._counters["samples_received"]),
                "samples_processed": processed,
                "samples_dropped": int(self._counters["samples_dropped"]),
                "chunks_received": int(self._counters["chunks_received"]),
                "windows_emitted": int(self._counters["windows_emitted"]),
                "predictions_emitted": predictions,
                "queue_sizes": dict(queue_sizes or {}),
                "throughput_samples_per_second": processed / uptime if uptime > 0 else 0.0,
                "throughput_predictions_per_second": predictions / uptime if uptime > 0 else 0.0,
                "processing_latency": self._processing.snapshot(),
                "inference_latency": self._inference.snapshot(),
                "error_count": int(self._counters["error_count"]),
                "interruptions": int(self._counters["interruptions"]),
                "retry_attempts": int(self._counters["retry_attempts"]),
                "reconnections": int(self._counters["reconnections"]),
                "last_retry": dict(getattr(self, "_last_retry", {}) or {}),
                "drop_reasons": dict(self._drop_reasons),
                "recent_errors": [event.to_dict() for event in self._errors],
            }


def positive_history_limit(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError("error_history must be a positive integer")
    return int(value)


__all__ = ["ErrorEvent", "StreamMetrics", "json_safe"]
