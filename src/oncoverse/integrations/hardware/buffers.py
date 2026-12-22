from __future__ import annotations

from collections import deque
import queue
import threading
from typing import Generic, Iterator, TypeVar

from .contracts import Sample
from .errors import HardwareConfigurationError


T = TypeVar("T")


def _positive_size(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise HardwareConfigurationError(f"{name} must be a positive integer")
    return value


class SampleBuffer:
    """Thread-safe, fixed-size history of the most recent samples."""

    def __init__(self, maxlen: int = 1024):
        self.maxlen = _positive_size(maxlen, "maxlen")
        self._items: deque[Sample] = deque(maxlen=self.maxlen)
        self._lock = threading.RLock()
        self._dropped = 0

    def append(self, sample: Sample) -> None:
        if not isinstance(sample, Sample):
            raise TypeError("sample must be a Sample")
        with self._lock:
            if len(self._items) == self.maxlen:
                self._dropped += 1
            self._items.append(sample)

    def extend(self, samples: Iterator[Sample] | list[Sample] | tuple[Sample, ...]) -> None:
        for sample in samples:
            self.append(sample)

    @property
    def dropped_samples(self) -> int:
        with self._lock:
            return self._dropped

    @property
    def latest(self) -> Sample | None:
        with self._lock:
            return self._items[-1] if self._items else None

    def snapshot(self) -> tuple[Sample, ...]:
        with self._lock:
            return tuple(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __iter__(self) -> Iterator[Sample]:
        return iter(self.snapshot())


class BoundedQueue(Generic[T]):
    """A bounded queue that drops the oldest item instead of growing without limit."""

    def __init__(self, maxsize: int = 1024):
        self.maxsize = _positive_size(maxsize, "maxsize")
        self._queue: queue.Queue[T] = queue.Queue(maxsize=self.maxsize)
        self._lock = threading.Lock()
        self._dropped = 0

    def put(self, item: T) -> bool:
        """Return True when an older item had to be dropped."""
        with self._lock:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                self._dropped += 1
                dropped = True
            else:
                dropped = False
            self._queue.put_nowait(item)
            return dropped

    def get(self, timeout: float | None = None) -> T:
        return self._queue.get(timeout=timeout)

    def get_nowait(self) -> T:
        return self._queue.get_nowait()

    def clear(self) -> None:
        with self._lock:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

    def snapshot(self) -> tuple[T, ...]:
        with self._queue.mutex:
            return tuple(self._queue.queue)

    @property
    def dropped_items(self) -> int:
        with self._lock:
            return self._dropped

    def qsize(self) -> int:
        return self._queue.qsize()

    def __len__(self) -> int:
        return self._queue.qsize()


__all__ = ["BoundedQueue", "SampleBuffer"]
