"""Bounded stream buffers and background acquisition with graceful shutdown."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
from numbers import Integral
import threading
from typing import Any, Iterable, Iterator

import numpy as np

from .base import BaseBCIDevice, BCIEvent, StreamChunk
from .exceptions import BCIAcquisitionError


def _tail_chunk(chunk: StreamChunk, max_samples: int) -> StreamChunk:
    if chunk.n_samples <= max_samples:
        return chunk
    start = chunk.n_samples - max_samples
    timestamp = chunk.timestamps[start]
    events = tuple(
        replace(event, sample_index=None if event.sample_index is None else event.sample_index - start)
        for event in chunk.events
        if event.timestamp >= timestamp
    )
    return replace(
        chunk,
        samples=chunk.samples[start:],
        timestamps=chunk.timestamps[start:],
        events=events,
        metadata={**dict(chunk.metadata), "truncated_samples": chunk.n_samples - max_samples},
    )


def concatenate_chunks(chunks: Iterable[StreamChunk]) -> tuple[np.ndarray, np.ndarray, tuple[BCIEvent, ...]]:
    values = list(chunks)
    if not values:
        raise ValueError("at least one chunk is required")
    first = values[0]
    previous = first
    for chunk in values[1:]:
        if chunk.channel_names != first.channel_names or chunk.units != first.units:
            raise ValueError("chunks have inconsistent channel metadata")
        if not math.isclose(chunk.sampling_rate, first.sampling_rate, rel_tol=1e-9):
            raise ValueError("chunks have inconsistent sampling rates")
        if chunk.start_timestamp < previous.timestamps[-1]:
            raise ValueError("chunks are not chronological")
        previous = chunk
    samples = np.concatenate([chunk.samples for chunk in values], axis=0)
    timestamps = np.concatenate([chunk.timestamps for chunk in values], axis=0)
    events = tuple(event for chunk in values for event in chunk.events)
    return samples, timestamps, events


class StreamBuffer:
    """Thread-safe history bounded by both sample count and chunk count."""

    def __init__(self, max_samples: int = 1_000_000, max_chunks: int = 1024) -> None:
        for name, value in (("max_samples", max_samples), ("max_chunks", max_chunks)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.max_samples = int(max_samples)
        self.max_chunks = int(max_chunks)
        self._chunks: deque[StreamChunk] = deque()
        self._total_samples = 0
        self._dropped_samples = 0
        self._dropped_chunks = 0
        self._condition = threading.Condition()

    @property
    def total_samples(self) -> int:
        with self._condition:
            return self._total_samples

    @property
    def dropped_samples(self) -> int:
        return self._dropped_samples

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    def __len__(self) -> int:
        with self._condition:
            return len(self._chunks)

    def append(self, chunk: StreamChunk) -> None:
        if not isinstance(chunk, StreamChunk):
            raise TypeError("chunk must be a StreamChunk")
        with self._condition:
            retained = _tail_chunk(chunk, self.max_samples)
            self._dropped_samples += chunk.n_samples - retained.n_samples
            self._chunks.append(retained)
            self._total_samples += retained.n_samples
            while len(self._chunks) > self.max_chunks or self._total_samples > self.max_samples:
                removed = self._chunks.popleft()
                self._total_samples -= removed.n_samples
                self._dropped_samples += removed.n_samples
                self._dropped_chunks += 1
            self._condition.notify_all()

    def snapshot(self, *, max_samples: int | None = None) -> list[StreamChunk]:
        if max_samples is not None and (
            isinstance(max_samples, bool) or not isinstance(max_samples, Integral) or max_samples < 1
        ):
            raise ValueError("max_samples must be a positive integer or None")
        with self._condition:
            chunks = list(self._chunks)
        if max_samples is not None and sum(chunk.n_samples for chunk in chunks) > max_samples:
            selected: list[StreamChunk] = []
            remaining = int(max_samples)
            for chunk in reversed(chunks):
                retained = _tail_chunk(chunk, remaining)
                selected.append(retained)
                remaining -= retained.n_samples
                if remaining == 0:
                    break
            chunks = list(reversed(selected))
        return chunks

    def arrays(self) -> tuple[np.ndarray, np.ndarray, tuple[BCIEvent, ...]]:
        return concatenate_chunks(self.snapshot())

    def latest(self) -> StreamChunk | None:
        with self._condition:
            return self._chunks[-1] if self._chunks else None

    def clear(self) -> None:
        with self._condition:
            self._chunks.clear()
            self._total_samples = 0
            self._condition.notify_all()

    def __iter__(self) -> Iterator[StreamChunk]:
        return iter(self.snapshot())


class _BoundedChunkQueue:
    def __init__(self, max_samples: int, max_chunks: int) -> None:
        for name, value in (("max_samples", max_samples), ("max_chunks", max_chunks)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.max_samples = int(max_samples)
        self.max_chunks = int(max_chunks)
        self._chunks: deque[StreamChunk] = deque()
        self._total = 0
        self._condition = threading.Condition()

    def put(self, chunk: StreamChunk) -> None:
        with self._condition:
            retained = _tail_chunk(chunk, self.max_samples)
            self._chunks.append(retained)
            self._total += retained.n_samples
            while len(self._chunks) > self.max_chunks or self._total > self.max_samples:
                self._total -= self._chunks.popleft().n_samples
            self._condition.notify_all()

    def get(self, timeout: float | None = None) -> StreamChunk | None:
        with self._condition:
            if not self._condition.wait_for(lambda: bool(self._chunks), timeout=timeout):
                return None
            chunk = self._chunks.popleft()
            self._total -= chunk.n_samples
            return chunk


class AcquisitionStream:
    """Background raw acquisition with bounded queues and deterministic cleanup."""

    def __init__(
        self,
        device: BaseBCIDevice,
        *,
        max_samples: int = 1_000_000,
        max_chunks: int = 1024,
        poll_interval: float = 0.2,
        on_chunk: Any = None,
    ) -> None:
        if not isinstance(device, BaseBCIDevice):
            raise TypeError("device must be a BaseBCIDevice")
        if not isinstance(poll_interval, (int, float)) or not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be a positive finite number")
        if on_chunk is not None and not callable(on_chunk):
            raise TypeError("on_chunk must be callable or None")
        self.device = device
        self.poll_interval = float(poll_interval)
        self.on_chunk = on_chunk
        self._queue = _BoundedChunkQueue(max_samples, max_chunks)
        self._stop_event = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def qsize(self) -> int:
        with self._queue._condition:
            return len(self._queue._chunks)

    def start(self) -> "AcquisitionStream":
        if self.running:
            return self
        if self.device.state.value == "closed":
            raise BCIAcquisitionError("cannot acquire from a closed device")
        self.error = None
        self._stop_event.clear()
        self._done.clear()
        self._queue = _BoundedChunkQueue(self._queue.max_samples, self._queue.max_chunks)
        self.device.start()
        self._thread = threading.Thread(target=self._run, name=f"bci-{self.device.info.device_id}", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                chunk = self.device.read(timeout=self.poll_interval)
                if chunk is not None:
                    self._queue.put(chunk)
                    if self.on_chunk is not None:
                        self.on_chunk(chunk)
                elif not self.device.is_acquiring:
                    break
                else:
                    self._stop_event.wait(min(0.01, self.poll_interval))
        except BaseException as exc:  # propagated to the consumer, then cleared on close
            self.error = exc
        finally:
            self._done.set()
            with self._queue._condition:
                self._queue._condition.notify_all()

    def read(self, timeout: float | None = None) -> StreamChunk | None:
        if self.error is not None:
            raise BCIAcquisitionError(f"background acquisition failed: {self.error}") from self.error
        if self._done.is_set() and self.qsize() == 0:
            return None
        chunk = self._queue.get(timeout=timeout)
        if chunk is None and self._done.is_set():
            if self.error is not None:
                raise BCIAcquisitionError(f"background acquisition failed: {self.error}") from self.error
            return None
        return chunk

    def chunks(self, *, timeout: float | None = None) -> Iterator[StreamChunk]:
        while True:
            chunk = self.read(timeout=timeout)
            if chunk is None:
                return
            yield chunk

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        try:
            self.device.stop()
        finally:
            thread = self._thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=timeout)
            self._thread = None
            self._done.set()
            with self._queue._condition:
                self._queue._condition.notify_all()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "AcquisitionStream":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.stop()


def stream_chunks(
    device: BaseBCIDevice,
    *,
    duration: float | None = None,
    max_samples: int | None = None,
    timeout: float | None = 1.0,
) -> Iterator[StreamChunk]:
    """Functional synchronous stream helper."""
    yield from device.acquire(duration=duration, max_samples=max_samples, timeout=timeout)


__all__ = [
    "AcquisitionStream", "StreamBuffer", "concatenate_chunks", "stream_chunks",
]
