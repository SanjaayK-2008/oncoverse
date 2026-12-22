"""Brand-independent contracts and lifecycle base class for BCI devices."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import math
from numbers import Integral, Real
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterable, Iterator, Mapping

import numpy as np

from ...core.exceptions import DependencyError
from .exceptions import BCIAcquisitionError, BCIConnectionError, BCIRecordingError


class DeviceState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ACQUIRING = "acquiring"
    ERROR = "error"
    CLOSED = "closed"


class EventType(str, Enum):
    SESSION = "session"
    TRIAL = "trial"
    STIMULUS = "stimulus"
    USER = "user"
    MARKER = "marker"
    DEVICE = "device"
    ERROR = "error"


@dataclass(frozen=True)
class ChannelInfo:
    """Metadata for one signal channel, independent of a vendor SDK."""

    name: str
    index: int = 0
    units: str = "µV"
    channel_type: str = "eeg"
    reference: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("channel name must be a non-empty string")
        if isinstance(self.index, bool) or not isinstance(self.index, Integral) or self.index < 0:
            raise ValueError("channel index must be a non-negative integer")
        if not isinstance(self.units, str) or not self.units.strip():
            raise ValueError("channel units must be a non-empty string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("channel metadata must be a mapping")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "index", int(self.index))

    @property
    def label(self) -> str:
        return self.name

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DeviceInfo:
    """Discovery/connection metadata; never implies that hardware is online."""

    device_id: str
    name: str
    backend: str = "unknown"
    manufacturer: str | None = None
    model: str | None = None
    serial_number: str | None = None
    connection: str | None = None
    sampling_rate: float = 0.0
    channels: tuple[ChannelInfo, ...] = ()
    units: str = "µV"
    simulated: bool = False
    channel_count: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.device_id, str) or not self.device_id.strip():
            raise ValueError("device_id must be a non-empty string")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("device name must be a non-empty string")
        if isinstance(self.sampling_rate, bool) or not isinstance(self.sampling_rate, Real):
            raise ValueError("sampling_rate must be a positive finite number or zero before connection")
        rate = float(self.sampling_rate)
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("sampling_rate must be a positive finite number or zero before connection")
        channels = tuple(self.channels)
        if any(not isinstance(channel, ChannelInfo) for channel in channels):
            raise TypeError("channels must contain ChannelInfo values")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("device metadata must be a mapping")
        if len({channel.name for channel in channels}) != len(channels):
            raise ValueError("channel names must be unique")
        expected = len(channels) if self.channel_count is None else self.channel_count
        if isinstance(expected, bool) or not isinstance(expected, Integral) or expected < 0:
            raise ValueError("channel_count must be a non-negative integer")
        if self.channel_count is not None and self.channels and int(expected) != len(channels):
            raise ValueError("channel_count does not match channels")
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "sampling_rate", rate)
        object.__setattr__(self, "channel_count", int(expected))

    @property
    def id(self) -> str:
        return self.device_id

    @property
    def sampling_frequency(self) -> float:
        return self.sampling_rate

    @property
    def is_simulated(self) -> bool:
        return self.simulated

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["channels"] = [channel.to_dict() for channel in self.channels]
        return payload


@dataclass(frozen=True)
class StreamChunk:
    """A regular, channel-by-time chunk represented as ``(samples, channels)``."""

    samples: np.ndarray
    sampling_rate: float
    timestamps: np.ndarray | None = None
    channel_names: tuple[str, ...] | Iterable[str] = ()
    units: str = "µV"
    events: tuple[BCIEvent, ...] | Iterable[BCIEvent] = ()
    sequence: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = np.asarray(self.samples)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("samples must have non-empty shape (samples, channels)")
        if values.dtype.kind not in "biuf":
            raise TypeError("samples must be real numeric values")
        if not np.isfinite(values).all():
            raise ValueError("samples must contain only finite values")
        if isinstance(self.sampling_rate, bool) or not isinstance(self.sampling_rate, Real):
            raise ValueError("sampling_rate must be a positive finite number")
        rate = float(self.sampling_rate)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("sampling_rate must be a positive finite number")
        count = values.shape[0]
        if self.timestamps is None:
            timestamps = np.arange(count, dtype=np.float64) / rate
        else:
            timestamps = np.asarray(self.timestamps, dtype=np.float64)
            if timestamps.ndim != 1 or len(timestamps) != count:
                raise ValueError("timestamps must be one-dimensional and align with samples")
            if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
                raise ValueError("timestamps must be finite and non-decreasing")
        names = tuple(self.channel_names)
        if not names:
            names = tuple(f"channel_{index}" for index in range(values.shape[1]))
        if len(names) != values.shape[1] or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("channel_names must contain one non-empty name per channel")
        if len(set(names)) != len(names):
            raise ValueError("channel names must be unique")
        events = tuple(self.events)
        if any(not isinstance(event, BCIEvent) for event in events):
            raise TypeError("events must contain BCIEvent values")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("chunk metadata must be a mapping")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, Integral) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        object.__setattr__(self, "samples", values)
        object.__setattr__(self, "sampling_rate", rate)
        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(self, "channel_names", names)
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "sequence", int(self.sequence))

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def start_timestamp(self) -> float:
        return float(self.timestamps[0])

    @property
    def end_timestamp(self) -> float:
        return float(self.timestamps[-1])

    def copy(self) -> "StreamChunk":
        return replace(
            self,
            samples=np.array(self.samples, copy=True),
            timestamps=np.array(self.timestamps, copy=True),
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "sampling_rate": self.sampling_rate,
            "timestamps": self.timestamps,
            "channel_names": list(self.channel_names),
            "units": self.units,
            "events": [event.to_dict() for event in self.events],
            "sequence": self.sequence,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class BCIEvent:
    """A timestamped session, trial, stimulus, user, or vendor marker event."""

    timestamp: float
    code: int | str
    event_type: EventType | str = EventType.MARKER
    label: str | None = None
    trial_id: str | int | None = None
    session_id: str | int | None = None
    value: Any = None
    sample_index: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, Real):
            raise ValueError("event timestamp must be a finite number")
        timestamp = float(self.timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("event timestamp must be a finite number")
        if isinstance(self.code, bool) or not isinstance(self.code, (str, Integral)):
            raise ValueError("event code must be a string or integer")
        if isinstance(self.code, Integral):
            object.__setattr__(self, "code", int(self.code))
        if not isinstance(self.event_type, EventType):
            try:
                object.__setattr__(self, "event_type", EventType(str(self.event_type).lower()))
            except ValueError as exc:
                raise ValueError(f"unknown BCI event type: {self.event_type!r}") from exc
        if self.sample_index is not None and (
            isinstance(self.sample_index, bool)
            or not isinstance(self.sample_index, Integral)
            or self.sample_index < 0
        ):
            raise ValueError("sample_index must be a non-negative integer or None")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("event metadata must be a mapping")

    @property
    def type(self) -> EventType:
        return self.event_type  # type: ignore[return-value]

    def synchronize(self, timestamps: np.ndarray | Iterable[float]) -> "BCIEvent":
        values = np.asarray(timestamps, dtype=np.float64)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("timestamps must be a non-empty finite one-dimensional array")
        if np.any(np.diff(values) < 0):
            raise ValueError("timestamps must be non-decreasing")
        index = int(np.searchsorted(values, self.timestamp))
        if index >= len(values):
            index = len(values) - 1
        elif index > 0 and abs(values[index - 1] - self.timestamp) <= abs(values[index] - self.timestamp):
            index -= 1
        return replace(self, sample_index=index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "code": self.code,
            "event_type": self.event_type.value,
            "label": self.label,
            "trial_id": self.trial_id,
            "session_id": self.session_id,
            "value": self.value,
            "sample_index": self.sample_index,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BCIEvent":
        if not isinstance(payload, Mapping):
            raise TypeError("event payload must be a mapping")
        if "timestamp" not in payload or "code" not in payload:
            raise ValueError("event payload requires timestamp and code")
        return cls(
            timestamp=payload["timestamp"],
            code=payload["code"],
            event_type=payload.get("event_type", EventType.MARKER),
            label=payload.get("label"),
            trial_id=payload.get("trial_id"),
            session_id=payload.get("session_id"),
            value=payload.get("value"),
            sample_index=payload.get("sample_index"),
            metadata=payload.get("metadata", {}),
        )


class BaseBCIDevice(ABC):
    """Universal read-only acquisition interface with bounded marker history.

    Adapters implement only vendor I/O. Filtering, feature extraction, clinical
    interpretation, and actuation are deliberately outside this interface.
    """

    backend = "base"
    simulated = False

    def __init__(
        self,
        info: DeviceInfo,
        *,
        max_markers: int = 10_000,
    ) -> None:
        if not isinstance(info, DeviceInfo):
            raise TypeError("info must be a DeviceInfo")
        if isinstance(max_markers, bool) or not isinstance(max_markers, Integral) or max_markers < 1:
            raise ValueError("max_markers must be a positive integer")
        self._info = replace(info, simulated=bool(info.simulated or self.simulated))
        self._state = DeviceState.DISCONNECTED
        self._last_error: Exception | None = None
        self._last_chunk: StreamChunk | None = None
        self._sequence = 0
        self._markers: deque[BCIEvent] = deque(maxlen=int(max_markers))
        self._pending_markers: deque[BCIEvent] = deque(maxlen=int(max_markers))
        self._recorder: Any = None
        self._lock = threading.RLock()

    @classmethod
    def discover(cls, **kwargs: Any) -> list[DeviceInfo]:
        """Return candidates; the default is an honest empty discovery result."""
        return []

    @property
    def info(self) -> DeviceInfo:
        return self._info

    @property
    def state(self) -> DeviceState:
        return self._state

    @property
    def status(self) -> dict[str, Any]:
        return {
            "device_id": self.info.device_id,
            "name": self.info.name,
            "backend": self.backend,
            "state": self.state.value,
            "simulated": self.info.simulated,
            "connected": self.is_connected,
            "acquiring": self.is_acquiring,
            "recording": self.recording is not None,
            "last_error": None if self.last_error is None else str(self.last_error),
            "sampling_rate": self.sampling_rate,
            "channels": [channel.name for channel in self.channels],
            "units": self.units,
        }

    @property
    def channels(self) -> tuple[ChannelInfo, ...]:
        return self.info.channels

    @property
    def channel_names(self) -> tuple[str, ...]:
        return tuple(channel.name for channel in self.channels)

    @property
    def sampling_rate(self) -> float:
        return self.info.sampling_rate

    @property
    def sampling_frequency(self) -> float:
        return self.sampling_rate

    @property
    def units(self) -> str:
        return self.info.units

    @property
    def is_connected(self) -> bool:
        return self.state in (DeviceState.CONNECTED, DeviceState.ACQUIRING)

    @property
    def is_acquiring(self) -> bool:
        return self.state == DeviceState.ACQUIRING

    @property
    def last_error(self) -> Exception | None:
        return self._last_error

    @property
    def last_chunk(self) -> StreamChunk | None:
        return self._last_chunk

    @property
    def recording(self) -> Any:
        return self._recorder

    @property
    def markers(self) -> tuple[BCIEvent, ...]:
        with self._lock:
            return tuple(self._markers)

    def _require_connected(self) -> None:
        if not self.is_connected:
            raise BCIConnectionError(f"{self.info.name} is not connected (state={self.state.value})")

    def connect(self) -> DeviceInfo:
        with self._lock:
            if self.state == DeviceState.CLOSED:
                raise BCIConnectionError(f"{self.info.name} is closed and cannot be reconnected")
            if self.is_connected:
                return self.info
            self._state = DeviceState.CONNECTING
            try:
                discovered = self._connect()
                if discovered is not None:
                    if not isinstance(discovered, DeviceInfo):
                        raise TypeError("_connect must return DeviceInfo or None")
                    self._info = replace(discovered, simulated=bool(discovered.simulated or self.simulated))
                self._state = DeviceState.CONNECTED
                self._last_error = None
                return self.info
            except DependencyError as exc:
                self._state = DeviceState.ERROR
                self._last_error = exc
                raise
            except Exception as exc:
                self._state = DeviceState.ERROR
                self._last_error = exc
                if isinstance(exc, (BCIConnectionError, BCIAcquisitionError)):
                    raise
                raise BCIConnectionError(f"Could not connect {self.info.name}: {exc}") from exc

    def disconnect(self) -> None:
        with self._lock:
            if self.state == DeviceState.CLOSED:
                return
            try:
                if self.is_acquiring:
                    self.stop()
                self._disconnect()
                self._state = DeviceState.DISCONNECTED
            except Exception as exc:
                self._state = DeviceState.ERROR
                self._last_error = exc
                raise BCIConnectionError(f"Could not disconnect {self.info.name}: {exc}") from exc

    def start(self) -> None:
        with self._lock:
            self._require_connected()
            if self.is_acquiring:
                return
            try:
                self._start()
                self._state = DeviceState.ACQUIRING
                self._last_error = None
            except Exception as exc:
                self._state = DeviceState.ERROR
                self._last_error = exc
                raise BCIAcquisitionError(f"Could not start {self.info.name}: {exc}") from exc

    def stop(self) -> None:
        with self._lock:
            if self.state == DeviceState.DISCONNECTED:
                return
            try:
                if self.state in (DeviceState.ACQUIRING, DeviceState.ERROR):
                    self._stop()
                self._state = DeviceState.CONNECTED if self.state != DeviceState.CLOSED else DeviceState.CLOSED
            except Exception as exc:
                self._state = DeviceState.ERROR
                self._last_error = exc
                raise BCIAcquisitionError(f"Could not stop {self.info.name}: {exc}") from exc

    def read(self, timeout: float | None = None) -> StreamChunk | None:
        """Read one raw chunk and automatically append it to an active recording."""
        with self._lock:
            self._require_connected()
            if not self.is_acquiring:
                raise BCIAcquisitionError(f"{self.info.name} acquisition has not been started")
            try:
                chunk = self._read_chunk(timeout=timeout)
                if chunk is None:
                    return None
                if not isinstance(chunk, StreamChunk):
                    raise TypeError("_read_chunk must return StreamChunk or None")
                if chunk.n_channels != len(self.channels):
                    raise BCIAcquisitionError(
                        f"{self.info.name} returned {chunk.n_channels} channels; expected {len(self.channels)}"
                    )
                if not math.isclose(chunk.sampling_rate, self.sampling_rate, rel_tol=1e-9, abs_tol=1e-12):
                    raise BCIAcquisitionError("device returned an inconsistent sampling rate")
                events = tuple(
                    event if event.sample_index is not None else event.synchronize(chunk.timestamps)
                    for event in chunk.events
                )
                chunk = replace(chunk, sequence=self._sequence, channel_names=self.channel_names, events=events)
                self._sequence += 1
                self._last_chunk = chunk
                self._remember_events(events)
                if self._recorder is not None:
                    self._recorder.append(chunk)
                return chunk
            except Exception as exc:
                self._state = DeviceState.ERROR
                self._last_error = exc
                if isinstance(exc, (BCIAcquisitionError, BCIConnectionError)):
                    raise
                raise BCIAcquisitionError(f"Could not read {self.info.name}: {exc}") from exc

    def acquire(
        self,
        *,
        duration: float | None = None,
        max_samples: int | None = None,
        timeout: float | None = 1.0,
    ) -> Iterator[StreamChunk]:
        """Yield raw chunks until a duration/sample limit or caller interruption."""
        if duration is not None and (not isinstance(duration, Real) or not math.isfinite(duration) or duration <= 0):
            raise ValueError("duration must be a positive finite number or None")
        if max_samples is not None and (
            isinstance(max_samples, bool) or not isinstance(max_samples, Integral) or max_samples < 1
        ):
            raise ValueError("max_samples must be a positive integer or None")
        started_here = not self.is_acquiring
        if started_here:
            self.start()
        started = time.monotonic()
        total = 0
        try:
            while max_samples is None or total < max_samples:
                if duration is not None and time.monotonic() - started >= duration:
                    break
                chunk = self.read(timeout=timeout)
                if chunk is None:
                    if not self.is_acquiring:
                        break
                    continue
                yield chunk
                total += chunk.n_samples
        finally:
            if self.is_acquiring:
                self.stop()

    iter_chunks = acquire

    def marker(
        self,
        event: BCIEvent | None = None,
        *,
        timestamp: float | None = None,
        code: int | str | None = None,
        label: str | None = None,
        event_type: EventType | str = EventType.USER,
        value: Any = None,
        trial_id: str | int | None = None,
        session_id: str | int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> BCIEvent:
        if event is None:
            if timestamp is None:
                timestamp = self.last_chunk.end_timestamp if self.last_chunk is not None else time.time()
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
            self._remember_events((event,))
            self._pending_markers.append(event)
            if self._recorder is not None:
                self._recorder.add_event(event)
            return event

    def get_markers(self, *, after: float | None = None, limit: int | None = None) -> list[BCIEvent]:
        with self._lock:
            values = [event for event in self._markers if after is None or event.timestamp > after]
            if limit is not None:
                if isinstance(limit, bool) or not isinstance(limit, Integral) or limit < 0:
                    raise ValueError("limit must be a non-negative integer or None")
                values = values[-int(limit):] if limit else []
            return values

    def start_recording(self, path: str | os.PathLike[str] | None = None, *, metadata: Mapping[str, Any] | None = None) -> Any:
        from .recording import Recorder

        with self._lock:
            if self._recorder is not None:
                raise BCIRecordingError("a recording is already active")
            self._recorder = Recorder(self, path=path, metadata=metadata)
            self._recorder.start()
            return self._recorder

    def stop_recording(self) -> Any:
        from .recording import Recording

        with self._lock:
            if self._recorder is None:
                raise BCIRecordingError("no recording is active")
            recorder = self._recorder
            try:
                return recorder.stop()
            finally:
                self._recorder = None

    def save_recording(self, path: str | os.PathLike[str]) -> Any:
        if self.recording is None:
            raise BCIRecordingError("no stopped recording is available; call stop_recording first")
        return self.recording.save(path)

    def close(self) -> None:
        try:
            if self.recording is not None:
                self.stop_recording()
            self.disconnect()
        finally:
            self._state = DeviceState.CLOSED

    def _take_pending_markers(self) -> tuple[BCIEvent, ...]:
        with self._lock:
            values = tuple(self._pending_markers)
            self._pending_markers.clear()
            return values

    def _remember_events(self, events: Iterable[BCIEvent]) -> None:
        known = {
            (event.timestamp, event.code, event.event_type.value, event.label, event.trial_id, event.session_id)
            for event in self._markers
        }
        for event in events:
            key = (event.timestamp, event.code, event.event_type.value, event.label, event.trial_id, event.session_id)
            if key not in known:
                self._markers.append(event)
                known.add(key)

    @abstractmethod
    def _connect(self) -> DeviceInfo | None:
        """Open the vendor resource without starting acquisition."""

    @abstractmethod
    def _disconnect(self) -> None:
        """Release the vendor resource."""

    @abstractmethod
    def _start(self) -> None:
        """Start acquisition."""

    @abstractmethod
    def _stop(self) -> None:
        """Stop acquisition without disconnecting."""

    @abstractmethod
    def _read_chunk(self, timeout: float | None = None) -> StreamChunk | None:
        """Read raw data; adapters must not filter or normalize it."""

    def __enter__(self) -> "BaseBCIDevice":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = [
    "BCIEvent", "BaseBCIDevice", "ChannelInfo", "DeviceInfo", "DeviceState",
    "EventType", "StreamChunk",
]
