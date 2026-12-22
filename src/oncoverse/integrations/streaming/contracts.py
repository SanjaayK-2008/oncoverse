"""Generic contracts for bounded, asynchronous OncoVerse data streams."""

from __future__ import annotations

import asyncio
from abc import abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import functools
import inspect
import math
from numbers import Integral, Real
import threading
import time
from typing import Any

import numpy as np

from ...core.exceptions import DataValidationError, OncoVerseError


class StreamingError(OncoVerseError):
    """Base error for streaming infrastructure."""


class StreamBackpressureError(StreamingError):
    """A bounded stream stage could not accept more data."""


class StreamProcessingError(StreamingError):
    """A validation, preprocessing, inference, or sink stage failed."""


class SessionError(StreamingError):
    """A streaming session operation failed."""


class ReplayUnavailableError(SessionError):
    """Requested predictions have fallen outside bounded retention."""


class StreamState(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    RECONNECTING = "reconnecting"
    STOPPING = "stopping"
    STOPPED = "stopped"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


def utc_timestamp() -> float:
    """Return the current Unix timestamp in seconds."""
    return time.time()


def iso_timestamp(value: float | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    normalized = int(value)
    if normalized < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return normalized


def nonnegative_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative number")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return normalized


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """One source emission.

    ``timestamp`` is a Unix timestamp in seconds. ``sequence`` is optional;
    when supplied, gaps and duplicates can be detected explicitly. Data is
    deliberately generic because validation and window shape are model
    specific.
    """

    data: Any
    timestamp: float
    sequence: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    sample_count: int | None = None

    def __post_init__(self) -> None:
        timestamp = nonnegative_float(self.timestamp, "timestamp")
        object.__setattr__(self, "timestamp", timestamp)
        if self.sequence is not None:
            sequence = positive_int(self.sequence, "sequence", minimum=0)
            object.__setattr__(self, "sequence", sequence)
        if self.sample_count is not None:
            object.__setattr__(
                self, "sample_count", positive_int(self.sample_count, "sample_count")
            )
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")

    @property
    def size(self) -> int:
        return self.sample_count if self.sample_count is not None else estimate_sample_count(self.data)


def estimate_sample_count(data: Any) -> int:
    """Best-effort row count without copying potentially large payloads."""
    if data is None:
        return 0
    if isinstance(data, Mapping):
        return 1
    if isinstance(data, np.ndarray):
        return 0 if data.ndim == 0 or data.shape[0] == 0 else int(data.shape[0])
    if isinstance(data, (list, tuple)):
        if not data:
            return 0
        first = data[0]
        if isinstance(first, Mapping) or getattr(first, "ndim", 0) > 0:
            return len(data)
        if isinstance(first, (list, tuple, np.ndarray)):
            return len(data)
        # A flat vector is one tabular/signal sample, not many scalar samples.
        return 1
    if hasattr(data, "shape") and getattr(data, "ndim", 0) > 0:
        try:
            return int(data.shape[0])
        except (TypeError, ValueError):
            return 1
    return 1


class StreamSource:
    """Abstract replay-aware asynchronous source.

    Implementations should yield :class:`StreamChunk` objects and may use the
    checkpoint mapping supplied after a reconnect. Exceptions intentionally
    propagate to the engine; only the engine decides whether to retry them.
    """

    synthetic = False

    async def open(self) -> None:
        """Open or reset transport resources."""

    @abstractmethod
    async def stream(
        self, checkpoint: Mapping[str, Any] | None = None
    ) -> AsyncIterator[StreamChunk]:
        """Yield chunks, optionally resuming from ``checkpoint``."""
        raise NotImplementedError
        yield  # pragma: no cover - marks this as an async generator contract

    def checkpoint(self) -> Mapping[str, Any]:
        """Return the last durable source position, if replay is supported."""
        return {}

    async def close(self) -> None:
        """Release transport resources."""


class StreamReceiver:
    """Abstract asynchronous output sink."""

    async def send(self, output: Any) -> None:
        raise NotImplementedError

    async def flush(self) -> None:
        """Flush buffered sink output, if any."""

    async def close(self) -> None:
        """Release sink resources, if any."""


class MemoryReceiver(StreamReceiver):
    """Thread-safe bounded in-memory receiver for tests and local sessions."""

    def __init__(self, history_limit: int = 1000):
        self.history_limit = positive_int(history_limit, "history_limit")
        self._items: deque[Any] = deque(maxlen=self.history_limit)
        self._lock = threading.RLock()

    async def send(self, output: Any) -> None:
        with self._lock:
            self._items.append(output)

    def snapshot(self, limit: int | None = None) -> list[Any]:
        with self._lock:
            values = list(self._items)
        return values if limit is None else values[-positive_int(limit, "limit") :]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


Callback = Callable[..., Any]


def _is_async_callback(callback: Callable[..., Any]) -> bool:
    return inspect.iscoroutinefunction(callback) or inspect.iscoroutinefunction(
        getattr(callback, "__call__", None)
    )


async def invoke_callback(callback: Callable[..., Any], *args: Any) -> Any:
    """Invoke sync callbacks off-loop and await asynchronous callbacks.

    A cancelled await does not abandon a running sync callable in its worker
    thread. The future is shielded and allowed to finish before cancellation is
    re-raised, preventing use-after-shutdown model access.
    """
    if _is_async_callback(callback):
        result = await callback(*args)
    else:
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(None, functools.partial(callback, *args))
        try:
            result = await asyncio.shield(future)
        except asyncio.CancelledError:
            try:
                await asyncio.shield(future)
            except (Exception, asyncio.CancelledError):
                pass
            raise
    if inspect.isawaitable(result):
        result = await result
    return result


class StreamValidator:
    """Abstract synchronous or asynchronous chunk validator."""

    async def validate(self, chunk: StreamChunk) -> StreamChunk:
        raise NotImplementedError


class SequenceDropDetector:
    """Detect ordered sequence gaps, duplicates, and late emissions."""

    def __init__(
        self,
        *,
        expected_sequence: int | None = 0,
        allow_out_of_order: bool = False,
    ):
        if expected_sequence is not None:
            expected_sequence = positive_int(expected_sequence, "expected_sequence", minimum=0)
        self.expected_sequence = expected_sequence
        self.allow_out_of_order = bool(allow_out_of_order)
        self.dropped = 0
        self.duplicates = 0
        self.out_of_order = 0

    def observe(self, chunk: StreamChunk) -> bool:
        if chunk.sequence is None or self.expected_sequence is None:
            return True
        sequence = int(chunk.sequence)
        if sequence > self.expected_sequence:
            self.dropped += sequence - self.expected_sequence
            self.expected_sequence = sequence + 1
            return True
        if sequence == self.expected_sequence:
            self.expected_sequence += 1
            return True
        self.out_of_order += 1
        if self.allow_out_of_order:
            return True
        self.duplicates += 1
        return False


__all__ = [
    "Callback", "DataValidationError", "MemoryReceiver", "ReplayUnavailableError",
    "SequenceDropDetector", "SessionError", "StreamBackpressureError",
    "StreamChunk", "StreamProcessingError", "StreamReceiver", "StreamSource",
    "StreamState", "StreamValidator", "StreamingError", "estimate_sample_count",
    "invoke_callback", "iso_timestamp", "nonnegative_float", "positive_int",
    "utc_timestamp",
]
