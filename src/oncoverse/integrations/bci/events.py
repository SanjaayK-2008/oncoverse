"""Bounded event/marker storage and sample-time synchronization."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from numbers import Integral
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Mapping

import numpy as np

from .base import BCIEvent, DeviceState, EventType


class EventBus:
    """Thread-safe bounded event history with optional synchronous subscribers."""

    def __init__(self, max_events: int = 10_000) -> None:
        if isinstance(max_events, bool) or not isinstance(max_events, Integral) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self.max_events = int(max_events)
        self._events: deque[BCIEvent] = deque(maxlen=self.max_events)
        self._subscribers: list[Callable[[BCIEvent], None]] = []
        self._dropped = 0
        self._lock = threading.RLock()

    @property
    def dropped(self) -> int:
        return self._dropped

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)

    def subscribe(self, callback: Callable[[BCIEvent], None]) -> Callable[[BCIEvent], None]:
        if not callable(callback):
            raise TypeError("subscriber must be callable")
        with self._lock:
            self._subscribers.append(callback)
        return callback

    def unsubscribe(self, callback: Callable[[BCIEvent], None]) -> None:
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def emit(
        self,
        event: BCIEvent | None = None,
        *,
        timestamp: float | None = None,
        code: int | str | None = None,
        event_type: EventType | str = EventType.USER,
        label: str | None = None,
        value: Any = None,
        trial_id: str | int | None = None,
        session_id: str | int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> BCIEvent:
        if event is None:
            if timestamp is None:
                timestamp = time.time()
            if code is None:
                raise ValueError("code is required when event is not supplied")
            event = BCIEvent(
                timestamp=timestamp,
                code=code,
                event_type=event_type,
                label=label,
                trial_id=trial_id,
                session_id=session_id,
                value=value,
                metadata=metadata or {},
            )
        if not isinstance(event, BCIEvent):
            raise TypeError("event must be a BCIEvent or None")
        with self._lock:
            if len(self._events) == self.max_events:
                self._dropped += 1
            self._events.append(event)
            subscribers = tuple(self._subscribers)
        for callback in subscribers:
            callback(event)
        return event

    append = emit
    push = emit

    def session(
        self,
        code: int | str,
        *,
        session_id: str | int,
        timestamp: float | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> BCIEvent:
        return self.emit(
            timestamp=timestamp, code=code, event_type=EventType.SESSION,
            label=label, session_id=session_id, **kwargs,
        )

    def trial(
        self,
        code: int | str,
        *,
        trial_id: str | int,
        timestamp: float | None = None,
        label: str | None = None,
        session_id: str | int | None = None,
        **kwargs: Any,
    ) -> BCIEvent:
        return self.emit(
            timestamp=timestamp, code=code, event_type=EventType.TRIAL,
            label=label, trial_id=trial_id, session_id=session_id, **kwargs,
        )

    def stimulus(
        self,
        code: int | str,
        *,
        timestamp: float | None = None,
        label: str | None = None,
        trial_id: str | int | None = None,
        session_id: str | int | None = None,
        **kwargs: Any,
    ) -> BCIEvent:
        return self.emit(
            timestamp=timestamp, code=code, event_type=EventType.STIMULUS,
            label=label, trial_id=trial_id, session_id=session_id, **kwargs,
        )

    def user(
        self,
        code: int | str,
        *,
        timestamp: float | None = None,
        **kwargs: Any,
    ) -> BCIEvent:
        return self.emit(timestamp=timestamp, code=code, event_type=EventType.USER, **kwargs)

    def device(
        self,
        code: int | str,
        *,
        state: DeviceState | str,
        timestamp: float | None = None,
        **kwargs: Any,
    ) -> BCIEvent:
        return self.emit(
            timestamp=timestamp, code=code, event_type=EventType.DEVICE,
            value=state.value if isinstance(state, DeviceState) else str(state), **kwargs,
        )

    def snapshot(self, *, after: float | None = None, limit: int | None = None) -> list[BCIEvent]:
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 0
        ):
            raise ValueError("limit must be a non-negative integer or None")
        with self._lock:
            values = [event for event in self._events if after is None or event.timestamp > after]
            if limit is not None:
                values = values[-int(limit):] if limit else []
            return list(values)

    def between(self, start: float, end: float) -> list[BCIEvent]:
        with self._lock:
            return [event for event in self._events if start <= event.timestamp <= end]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def __iter__(self) -> Iterator[BCIEvent]:
        return iter(self.snapshot())


class EventSynchronizer:
    """Associate events with their nearest sample in a timestamped stream."""

    @staticmethod
    def synchronize(event: BCIEvent, timestamps: np.ndarray | Iterable[float]) -> BCIEvent:
        return event.synchronize(timestamps)

    @staticmethod
    def synchronize_many(
        events: Iterable[BCIEvent], timestamps: np.ndarray | Iterable[float],
    ) -> list[BCIEvent]:
        values = np.asarray(timestamps, dtype=np.float64)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("timestamps must be a non-empty finite one-dimensional array")
        if np.any(np.diff(values) < 0):
            raise ValueError("timestamps must be non-decreasing")
        return [event.synchronize(values) for event in events]

    @staticmethod
    def event_at_sample(
        events: Iterable[BCIEvent], timestamps: np.ndarray | Iterable[float], sample_index: int,
    ) -> list[BCIEvent]:
        values = np.asarray(timestamps)
        if isinstance(sample_index, bool) or not isinstance(sample_index, Integral):
            raise TypeError("sample_index must be an integer")
        if not 0 <= sample_index < len(values):
            raise IndexError("sample_index out of range")
        timestamp = float(values[int(sample_index)])
        return [event for event in events if event.timestamp == timestamp]


def synchronize_events(
    events: Iterable[BCIEvent], timestamps: np.ndarray | Iterable[float],
) -> list[BCIEvent]:
    return EventSynchronizer.synchronize_many(events, timestamps)


# Familiar names for applications that call event sources "markers".
Marker = BCIEvent
MarkerBus = EventBus


__all__ = [
    "BCIEvent", "EventBus", "EventSynchronizer", "EventType", "Marker", "MarkerBus",
    "synchronize_events",
]
