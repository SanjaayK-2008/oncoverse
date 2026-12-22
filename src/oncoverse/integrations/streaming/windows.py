"""Bounded timestamp synchronization and sliding-window utilities."""

from __future__ import annotations

import bisect
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from ...core.exceptions import DataValidationError
from .contracts import (
    StreamBackpressureError,
    StreamChunk,
    estimate_sample_count,
    nonnegative_float,
    positive_int,
)


@dataclass(frozen=True, slots=True)
class Window:
    """A contiguous group of samples with source-time boundaries."""

    data: Any
    start_timestamp: float
    end_timestamp: float
    start_sequence: int | None
    end_sequence: int | None
    index: int
    size: int
    kind: str
    columns: tuple[Any, ...] | None = None

    def slice(self, start: int, end: int) -> "Window":
        rows, kind, columns = rows_from_data(self.data)
        if not 0 <= start < end <= len(rows):
            raise ValueError("window slice is out of range")
        selected = rows[start:end]
        return Window(
            data=combine_rows(selected, kind, columns),
            start_timestamp=self.start_timestamp,
            end_timestamp=self.end_timestamp,
            start_sequence=self.start_sequence,
            end_sequence=self.end_sequence,
            index=self.index,
            size=end - start,
            kind=kind,
            columns=columns,
        )


def rows_from_data(data: Any) -> tuple[list[Any], str, tuple[Any, ...] | None]:
    """Normalize a chunk into rows while retaining a reconstructible kind."""
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        data = data.detach().cpu().numpy()
    if isinstance(data, pd.DataFrame):
        if data.empty:
            raise DataValidationError("stream chunks must not be empty")
        return data.to_dict(orient="records"), "frame", tuple(data.columns)
    if isinstance(data, np.ndarray):
        if data.ndim == 0 or data.shape[0] == 0:
            raise DataValidationError("stream chunks must have a sample dimension")
        if data.ndim == 1:
            return [data.copy()], "array", None
        return [data[index].copy() for index in range(data.shape[0])], "array", None
    if isinstance(data, Mapping):
        return [dict(data)], "records", tuple(data.keys())
    if isinstance(data, (list, tuple)):
        if not data:
            raise DataValidationError("stream chunks must not be empty")
        if all(isinstance(item, Mapping) for item in data):
            columns = tuple(data[0].keys())
            if any(tuple(item.keys()) != columns for item in data):
                raise DataValidationError("record chunks must have consistent columns")
            return [dict(item) for item in data], "records", columns
        if all(
            isinstance(item, (list, tuple, np.ndarray)) or getattr(item, "ndim", 0) > 0
            for item in data
        ):
            return list(data), "array", None
        return [list(data)], "array", None
    return [data], "sequence", None


def combine_rows(
    rows: Sequence[Any], kind: str, columns: tuple[Any, ...] | None
) -> Any:
    if kind == "frame":
        return pd.DataFrame(list(rows), columns=list(columns) if columns else None)
    if kind == "records":
        return [dict(row) for row in rows]
    if kind == "sequence":
        return list(rows)
    try:
        return np.asarray(list(rows))
    except (TypeError, ValueError) as exc:
        raise DataValidationError("window rows must have a regular shape") from exc


class TimestampSynchronizer:
    """Bound reordering by event time and emit only behind a watermark."""

    def __init__(
        self,
        *,
        max_delay: float = 0.0,
        lateness_tolerance: float = 0.0,
        max_pending: int = 256,
        drop_late: bool = True,
    ):
        self.max_delay = nonnegative_float(max_delay, "max_delay")
        self.lateness_tolerance = nonnegative_float(
            lateness_tolerance, "lateness_tolerance"
        )
        self.max_pending = positive_int(max_pending, "max_pending")
        self.drop_late = bool(drop_late)
        self._pending: list[StreamChunk] = []
        self._watermark = -math.inf
        self.dropped = 0
        self.dropped_samples = 0
        self.drop_reasons: Counter[str] = Counter()

    @property
    def watermark(self) -> float:
        return self._watermark

    @property
    def pending(self) -> int:
        return len(self._pending)

    def push(self, chunk: StreamChunk) -> list[StreamChunk]:
        self._watermark = max(self._watermark, chunk.timestamp)
        cutoff = self._watermark - self.lateness_tolerance
        if chunk.timestamp < cutoff:
            if not self.drop_late:
                raise DataValidationError(
                    f"chunk timestamp {chunk.timestamp} is later than the allowed lateness"
                )
            self.dropped += 1
            self.dropped_samples += chunk.size
            self.drop_reasons["late_timestamp"] += 1
            return []
        bisect.insort(self._pending, chunk, key=lambda item: item.timestamp)
        if len(self._pending) > self.max_pending:
            raise StreamBackpressureError(
                f"timestamp reorder buffer exceeded {self.max_pending} chunks"
            )
        ready_at = self._watermark - self.max_delay
        split = bisect.bisect_right(
            self._pending, ready_at, key=lambda item: item.timestamp
        )
        ready = self._pending[:split]
        del self._pending[:split]
        return ready

    def flush(self) -> list[StreamChunk]:
        ready = self._pending
        self._pending = []
        return ready


class WindowManager:
    """Count-based sliding windows with a hard bounded row buffer."""

    def __init__(
        self,
        window_size: int,
        stride: int | None = None,
        *,
        max_chunk_samples: int = 4096,
        max_buffer_samples: int | None = None,
        emit_partial: bool = True,
    ):
        self.window_size = positive_int(window_size, "window_size")
        self.stride = self.window_size if stride is None else positive_int(stride, "stride")
        self.max_chunk_samples = positive_int(
            max_chunk_samples, "max_chunk_samples"
        )
        self.max_buffer_samples = positive_int(
            self.window_size if max_buffer_samples is None else max_buffer_samples,
            "max_buffer_samples",
        )
        if self.max_buffer_samples < self.window_size:
            raise ValueError("max_buffer_samples must be at least window_size")
        self.emit_partial = bool(emit_partial)
        self._rows: deque[Any] = deque()
        self._timestamps: deque[float] = deque()
        self._sequences: deque[int | None] = deque()
        self._kind: str | None = None
        self._columns: tuple[Any, ...] | None = None
        self._next_index = 0
        self.dropped = 0
        self.skipped_samples = 0

    @property
    def buffered_samples(self) -> int:
        return len(self._rows)

    @property
    def windows_emitted(self) -> int:
        return self._next_index

    def _emit(self) -> Window:
        rows = list(self._rows)
        window = Window(
            data=combine_rows(rows, self._kind or "sequence", self._columns),
            start_timestamp=self._timestamps[0],
            end_timestamp=self._timestamps[-1],
            start_sequence=self._sequences[0],
            end_sequence=self._sequences[-1],
            index=self._next_index,
            size=len(rows),
            kind=self._kind or "sequence",
            columns=self._columns,
        )
        self._next_index += 1
        return window

    def push(self, chunk: StreamChunk) -> list[Window]:
        if estimate_sample_count(chunk.data) > self.max_chunk_samples:
            raise DataValidationError(
                f"chunk has more than max_chunk_samples={self.max_chunk_samples} samples"
            )
        rows, kind, columns = rows_from_data(chunk.data)
        if len(rows) > self.max_chunk_samples:
            raise DataValidationError(
                f"chunk has more than max_chunk_samples={self.max_chunk_samples} samples"
            )
        if self._kind is None:
            self._kind, self._columns = kind, columns
        elif kind != self._kind or (columns is not None and columns != self._columns):
            raise DataValidationError("stream chunk data shape or columns changed")
        output: list[Window] = []
        for row in rows:
            self._rows.append(row)
            self._timestamps.append(chunk.timestamp)
            self._sequences.append(chunk.sequence)
            if len(self._rows) > self.max_buffer_samples:
                raise StreamBackpressureError(
                    f"window buffer exceeded {self.max_buffer_samples} samples"
                )
            if len(self._rows) == self.window_size:
                output.append(self._emit())
                remove = min(self.stride, len(self._rows))
                for _ in range(remove):
                    self._rows.popleft()
                    self._timestamps.popleft()
                    self._sequences.popleft()
                if self.stride > self.window_size:
                    self.skipped_samples += self.stride - self.window_size
        return output

    def flush(self) -> list[Window]:
        if not self._rows:
            return []
        if self.emit_partial:
            output = [self._emit()]
        else:
            output = []
            self.dropped += len(self._rows)
        self._rows.clear()
        self._timestamps.clear()
        self._sequences.clear()
        return output


class WindowBuffer:
    """Timestamp reorder buffer followed by a sliding-window manager."""

    def __init__(
        self,
        window_size: int,
        stride: int | None = None,
        *,
        max_delay: float = 0.0,
        lateness_tolerance: float = 0.0,
        max_pending_chunks: int = 256,
        drop_late: bool = True,
        **window_options: Any,
    ):
        self.synchronizer = TimestampSynchronizer(
            max_delay=max_delay,
            lateness_tolerance=lateness_tolerance,
            max_pending=max_pending_chunks,
            drop_late=drop_late,
        )
        self.windows = WindowManager(window_size, stride, **window_options)

    @property
    def dropped(self) -> int:
        return self.synchronizer.dropped_samples + self.windows.dropped

    @property
    def buffered_samples(self) -> int:
        return self.windows.buffered_samples

    def push(self, chunk: StreamChunk) -> list[Window]:
        output: list[Window] = []
        for ready in self.synchronizer.push(chunk):
            output.extend(self.windows.push(ready))
        return output

    def __call__(self, chunk: StreamChunk) -> list[Window]:
        return self.push(chunk)

    def flush(self) -> list[Window]:
        output: list[Window] = []
        for ready in self.synchronizer.flush():
            output.extend(self.windows.push(ready))
        output.extend(self.windows.flush())
        return output


def window_signal(
    values: Any,
    timestamps: Sequence[float] | None = None,
    window_size: int = 16,
    stride: int | None = None,
    *,
    emit_partial: bool = True,
) -> Iterator[Window]:
    """Yield offline signal windows without materializing an output list.

    This local primitive mirrors the small ``window_signal`` operation needed
    by streaming inference. It preserves 1-D signals and 2-D multivariate
    signals and is also used as the semantic reference for ``WindowManager``.
    """
    size = positive_int(window_size, "window_size")
    step = size if stride is None else positive_int(stride, "stride")
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("signal values must be a regular array") from exc
    if array.ndim not in (1, 2) or array.shape[0] == 0:
        raise DataValidationError("signal values must be a non-empty 1-D or 2-D array")
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise DataValidationError("signal values must be finite real numeric values")
    if timestamps is None:
        times = np.arange(array.shape[0], dtype=np.float64)
    else:
        if len(timestamps) != array.shape[0]:
            raise DataValidationError("timestamps must align with signal samples")
        times = np.asarray(timestamps, dtype=np.float64)
        if times.ndim != 1 or not np.isfinite(times).all():
            raise DataValidationError("timestamps must be finite numeric values")
    start = 0
    index = 0
    while start < array.shape[0]:
        end = min(start + size, array.shape[0])
        if end - start == size or emit_partial:
            yield Window(
                data=array[start:end].copy(),
                start_timestamp=float(times[start]),
                end_timestamp=float(times[end - 1]),
                start_sequence=start,
                end_sequence=end - 1,
                index=index,
                size=end - start,
                kind="signal",
            )
            index += 1
        start += step


__all__ = [
    "TimestampSynchronizer", "Window", "WindowBuffer", "WindowManager",
    "combine_rows", "rows_from_data", "window_signal",
]
