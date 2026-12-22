"""Safe BCI recording, validation, export, and replay-ready data containers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import csv
import datetime as dt
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Iterable, Iterator, Mapping

import numpy as np

from .base import BCIEvent, BaseBCIDevice, ChannelInfo, DeviceInfo, StreamChunk
from .exceptions import BCIRecordingError


RECORDING_FORMAT = "oncoverse.bci.recording"
RECORDING_VERSION = 1
RECORDING_KEYS = {
    "data", "timestamps", "channel_names", "events_json", "metadata_json",
}


def _json_safe(value: Any, *, _depth: int = 0) -> Any:
    if _depth > 30:
        raise BCIRecordingError("recording metadata is nested too deeply")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise BCIRecordingError("recording metadata cannot contain NaN or infinity")
        return value
    if isinstance(value, np.generic):
        return _json_safe(value.item(), _depth=_depth + 1)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), _depth=_depth + 1)
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise BCIRecordingError("recording metadata keys must be strings")
        return {key: _json_safe(item, _depth=_depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, _depth=_depth + 1) for item in value]
    raise BCIRecordingError(f"unsupported recording metadata type: {type(value).__name__}")


def _channel_info(payload: Any) -> tuple[ChannelInfo, ...]:
    if not isinstance(payload, list):
        raise BCIRecordingError("recording channels metadata must be a list")
    result = []
    for item in payload:
        if not isinstance(item, Mapping):
            raise BCIRecordingError("each channel metadata entry must be an object")
        try:
            result.append(ChannelInfo(**dict(item)))
        except (TypeError, ValueError) as exc:
            raise BCIRecordingError(f"invalid channel metadata: {exc}") from exc
    return tuple(result)


def _device_info(payload: Any) -> DeviceInfo | None:
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise BCIRecordingError("recording device metadata must be an object")
    values = dict(payload)
    values["channels"] = _channel_info(values.get("channels", []))
    try:
        return DeviceInfo(**values)
    except (TypeError, ValueError) as exc:
        raise BCIRecordingError(f"invalid device metadata: {exc}") from exc


@dataclass
class Recording:
    """A complete immutable-by-convention recording in sample-major format."""

    data: np.ndarray
    sampling_rate: float
    timestamps: np.ndarray
    channel_names: tuple[str, ...]
    events: tuple[BCIEvent, ...] = ()
    device: DeviceInfo | None = None
    units: str = "µV"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = np.asarray(self.data)
        timestamps = np.asarray(self.timestamps, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] < 1 or values.dtype.kind not in "biuf":
            raise BCIRecordingError("recording data must be a numeric (samples, channels) array")
        if timestamps.ndim != 1 or len(timestamps) != values.shape[0]:
            raise BCIRecordingError("recording timestamps must align with data rows")
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
            raise BCIRecordingError("recording timestamps must be finite and non-decreasing")
        if not np.isfinite(values).all():
            raise BCIRecordingError("recording data must contain only finite values")
        if isinstance(self.sampling_rate, bool) or not isinstance(self.sampling_rate, Real):
            raise BCIRecordingError("recording sampling_rate must be positive")
        if not math.isfinite(float(self.sampling_rate)) or self.sampling_rate <= 0:
            raise BCIRecordingError("recording sampling_rate must be positive")
        names = tuple(self.channel_names)
        if len(names) != values.shape[1] or any(not isinstance(name, str) or not name for name in names):
            raise BCIRecordingError("recording channel_names must match data columns")
        if len(set(names)) != len(names):
            raise BCIRecordingError("recording channel names must be unique")
        events = tuple(self.events)
        if any(not isinstance(event, BCIEvent) for event in events):
            raise BCIRecordingError("recording events must be BCIEvent values")
        for event in events:
            if event.sample_index is not None and event.sample_index >= len(values):
                raise BCIRecordingError("event sample_index is outside the recording")
        if self.device is not None and not isinstance(self.device, DeviceInfo):
            raise BCIRecordingError("recording device metadata must be DeviceInfo or None")
        if self.device is not None:
            if tuple(channel.name for channel in self.device.channels) != names:
                raise BCIRecordingError("device channels do not match recorded channels")
            if not math.isclose(self.device.sampling_rate, float(self.sampling_rate), rel_tol=1e-9):
                raise BCIRecordingError("device sampling rate does not match recording")
        if not isinstance(self.units, str) or not self.units:
            raise BCIRecordingError("recording units must be a non-empty string")
        object.__setattr__(self, "data", values)
        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(self, "sampling_rate", float(self.sampling_rate))
        object.__setattr__(self, "channel_names", names)
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def samples(self) -> np.ndarray:
        return self.data

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[1])

    @property
    def duration(self) -> float:
        if not self.n_samples:
            return 0.0
        return float(self.timestamps[-1] - self.timestamps[0] + 1.0 / self.sampling_rate)

    @property
    def start_timestamp(self) -> float:
        return float(self.timestamps[0]) if self.n_samples else 0.0

    @property
    def end_timestamp(self) -> float:
        return float(self.timestamps[-1]) if self.n_samples else self.start_timestamp

    @property
    def simulated(self) -> bool:
        return bool(self.device and self.device.simulated)

    def to_stream_chunks(self, chunk_size: int = 256) -> Iterator[StreamChunk]:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        for sequence, start in enumerate(range(0, self.n_samples, chunk_size)):
            stop = min(start + chunk_size, self.n_samples)
            start_time, end_time = self.timestamps[start], self.timestamps[stop - 1]
            events = tuple(
                replace(event, sample_index=None if event.sample_index is None else event.sample_index - start)
                for event in self.events
                if (
                    event.sample_index is not None and start <= event.sample_index < stop
                ) or (
                    event.sample_index is None and start_time <= event.timestamp <= end_time
                )
            )
            yield StreamChunk(
                self.data[start:stop], self.sampling_rate, self.timestamps[start:stop],
                self.channel_names, self.units, events, sequence,
                {"recording": True, "simulated": self.simulated},
            )

    def _metadata_payload(self) -> dict[str, Any]:
        return {
            "format": RECORDING_FORMAT,
            "format_version": RECORDING_VERSION,
            "device": None if self.device is None else self.device.to_dict(),
            "sampling_rate": self.sampling_rate,
            "units": self.units,
            "channel_names": list(self.channel_names),
            "n_samples": self.n_samples,
            "n_channels": self.n_channels,
            "events": [event.to_dict() for event in self.events],
            "metadata": dict(self.metadata),
        }

    def save(self, path: str | os.PathLike[str]) -> Path:
        destination = Path(path).expanduser()
        if destination.suffix.lower() != ".npz":
            destination = destination.with_suffix(destination.suffix + ".npz")
        destination.parent.mkdir(parents=True, exist_ok=True)
        metadata = _json_safe(self._metadata_payload())
        events_json = json.dumps(metadata["events"], ensure_ascii=False, separators=(",", ":"))
        metadata_json = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    data=np.asarray(self.data),
                    timestamps=np.asarray(self.timestamps, dtype=np.float64),
                    channel_names=np.asarray(self.channel_names, dtype=str),
                    events_json=np.asarray(events_json),
                    metadata_json=np.asarray(metadata_json),
                )
            os.replace(temporary, destination)
        except Exception as exc:
            raise BCIRecordingError(f"failed to save recording {destination}: {exc}") from exc
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        max_bytes: int = 1024 * 1024 * 1024,
        max_uncompressed_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> "Recording":
        source = Path(path).expanduser()
        if not source.is_file():
            raise BCIRecordingError(f"recording does not exist: {source}")
        for name, value in (("max_bytes", max_bytes), ("max_uncompressed_bytes", max_uncompressed_bytes)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if source.stat().st_size > max_bytes:
            raise BCIRecordingError(f"recording exceeds max_bytes ({max_bytes})")
        try:
            with np.load(source, allow_pickle=False) as archive:
                if set(archive.files) != RECORDING_KEYS:
                    raise BCIRecordingError(
                        f"recording must contain exactly {sorted(RECORDING_KEYS)}, got {archive.files}"
                    )
                uncompressed = sum(archive.zip.getinfo(f"{name}.npy").file_size for name in archive.files)
                if uncompressed > max_uncompressed_bytes:
                    raise BCIRecordingError("recording exceeds max_uncompressed_bytes")
                if archive["events_json"].dtype.kind not in "US" or archive["metadata_json"].dtype.kind not in "US":
                    raise BCIRecordingError("recording JSON fields must be Unicode strings")
                metadata = json.loads(str(archive["metadata_json"].item()))
                events = json.loads(str(archive["events_json"].item()))
                data = np.asarray(archive["data"])
                timestamps = np.asarray(archive["timestamps"])
                names = tuple(str(name) for name in np.asarray(archive["channel_names"]).tolist())
        except BCIRecordingError:
            raise
        except Exception as exc:
            raise BCIRecordingError(f"invalid or unsafe BCI recording {source}: {exc}") from exc
        if not isinstance(metadata, Mapping) or metadata.get("format") != RECORDING_FORMAT:
            raise BCIRecordingError("not an OncoVerse BCI recording")
        if metadata.get("format_version") != RECORDING_VERSION:
            raise BCIRecordingError("unsupported BCI recording version")
        try:
            event_values = tuple(BCIEvent.from_dict(event) for event in events)
        except (TypeError, ValueError) as exc:
            raise BCIRecordingError(f"invalid recording event data: {exc}") from exc
        if metadata.get("events") != [event.to_dict() for event in event_values]:
            raise BCIRecordingError("event arrays and metadata are inconsistent")
        try:
            device = _device_info(metadata.get("device"))
            recording = cls(
                data=data,
                sampling_rate=metadata["sampling_rate"],
                timestamps=timestamps,
                channel_names=names,
                events=event_values,
                device=device,
                units=metadata["units"],
                metadata=metadata.get("metadata", {}),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BCIRecordingError(f"invalid recording arrays or metadata: {exc}") from exc
        if recording.n_samples != metadata.get("n_samples") or recording.n_channels != metadata.get("n_channels"):
            raise BCIRecordingError("recording dimensions do not match metadata")
        try:
            metadata_rate = float(metadata.get("sampling_rate", -1))
        except (TypeError, ValueError) as exc:
            raise BCIRecordingError("recording metadata sampling rate is invalid") from exc
        if not math.isclose(recording.sampling_rate, metadata_rate, rel_tol=1e-9):
            raise BCIRecordingError("recording sampling rate does not match metadata")
        if recording.units != metadata.get("units"):
            raise BCIRecordingError("recording units do not match metadata")
        if list(recording.channel_names) != metadata.get("channel_names"):
            raise BCIRecordingError("recording channels do not match metadata")
        if device is not None and tuple(channel.name for channel in device.channels) != recording.channel_names:
            raise BCIRecordingError("device channels do not match recorded channels")
        return recording

    def export(self, path: str | os.PathLike[str], *, format: str | None = None) -> Path:
        destination = Path(path).expanduser()
        suffix = destination.suffix.lower()
        selected = (format or suffix.lstrip(".") or "npz").lower()
        if selected == "npz":
            return self.save(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if selected == "csv":
            with destination.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp", *self.channel_names])
                for timestamp, row in zip(self.timestamps, self.data):
                    writer.writerow([float(timestamp), *row.tolist()])
            metadata_path = destination.with_name(f"{destination.stem}.metadata.json")
            metadata_path.write_text(
                json.dumps(_json_safe(self._metadata_payload()), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return destination
        if selected == "json":
            payload = self._metadata_payload()
            payload["data"] = self.data.tolist()
            payload["timestamps"] = self.timestamps.tolist()
            destination.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")
            return destination
        raise ValueError("export format must be 'npz', 'csv', or 'json'")


class Recorder:
    """Capture chunks and events into a validated :class:`Recording`."""

    def __init__(
        self,
        device: BaseBCIDevice,
        *,
        path: str | os.PathLike[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        max_events: int = 100_000,
    ) -> None:
        if not isinstance(device, BaseBCIDevice):
            raise TypeError("device must be a BaseBCIDevice")
        if isinstance(max_events, bool) or not isinstance(max_events, Integral) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self.device = device
        self.path = None if path is None else Path(path)
        self.metadata = dict(metadata or {})
        self.max_events = max_events
        self._chunks: list[StreamChunk] = []
        self._events: list[BCIEvent] = []
        self._recording: Recording | None = None
        self._active = False
        self._dropped_events = 0
        self._started_at: str | None = None
        self._lock = threading.RLock()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    @property
    def n_samples(self) -> int:
        return sum(chunk.n_samples for chunk in self._chunks)

    def start(self) -> "Recorder":
        with self._lock:
            if self._active:
                return self
            self._chunks.clear()
            self._events = list(self.device.markers)
            if len(self._events) > self.max_events:
                self._dropped_events += len(self._events) - self.max_events
                self._events = self._events[-self.max_events:]
            self._active = True
            self._started_at = dt.datetime.now(dt.timezone.utc).isoformat()
        return self

    def append(self, chunk: StreamChunk) -> None:
        if not isinstance(chunk, StreamChunk):
            raise TypeError("chunk must be a StreamChunk")
        with self._lock:
            if not self._active:
                raise BCIRecordingError("recorder is not active")
            if self._chunks:
                previous = self._chunks[-1]
                if previous.channel_names != chunk.channel_names or previous.units != chunk.units:
                    raise BCIRecordingError("recording channel layout changed")
                if not math.isclose(previous.sampling_rate, chunk.sampling_rate, rel_tol=1e-9):
                    raise BCIRecordingError("recording sampling rate changed")
                if chunk.start_timestamp < previous.end_timestamp:
                    raise BCIRecordingError("recording chunks are not chronological")
            self._chunks.append(chunk.copy())
            self.add_event(chunk.events)

    def add_event(self, event: BCIEvent | Iterable[BCIEvent]) -> None:
        events = (event,) if isinstance(event, BCIEvent) else tuple(event)
        with self._lock:
            if not self._active:
                raise BCIRecordingError("recorder is not active")
            known = {
                (item.timestamp, item.code, item.event_type.value, item.label, item.trial_id, item.session_id)
                for item in self._events
            }
            for item in events:
                if not isinstance(item, BCIEvent):
                    raise TypeError("recorded events must be BCIEvent values")
                key = (item.timestamp, item.code, item.event_type.value, item.label, item.trial_id, item.session_id)
                if key in known:
                    continue
                if len(self._events) >= self.max_events:
                    self._events.pop(0)
                    self._dropped_events += 1
                self._events.append(item)
                known.add(key)

    add_events = add_event

    def stop(self) -> Recording:
        with self._lock:
            if not self._active and self._recording is not None:
                return self._recording
            if not self._active:
                raise BCIRecordingError("recorder is not active")
            if self._chunks:
                data = np.concatenate([chunk.samples for chunk in self._chunks], axis=0)
                timestamps = np.concatenate([chunk.timestamps for chunk in self._chunks], axis=0)
                channel_names = self._chunks[0].channel_names
                units = self._chunks[0].units
                recorded_events = tuple(event.synchronize(timestamps) for event in self._events)
            else:
                data = np.empty((0, len(self.device.channels)), dtype=np.float32)
                timestamps = np.empty((0,), dtype=np.float64)
                channel_names = self.device.channel_names
                units = self.device.units
                recorded_events = tuple(replace(event, sample_index=None) for event in self._events)
            self._recording = Recording(
                data=data,
                sampling_rate=self.device.sampling_rate,
                timestamps=timestamps,
                channel_names=channel_names,
                events=recorded_events,
                device=self.device.info,
                units=units,
                metadata={
                    **self.metadata,
                    "recorded_at": self._started_at,
                    "stopped_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "dropped_events": self._dropped_events,
                },
            )
            self._active = False
            if self.path is not None:
                self._recording.save(self.path)
            return self._recording

    def save(self, path: str | os.PathLike[str] | None = None) -> Path:
        recording = self._recording
        if recording is None:
            if self._active:
                recording = self.stop()
            else:
                raise BCIRecordingError("no recording data is available")
        destination = Path(path) if path is not None else self.path
        if destination is None:
            raise BCIRecordingError("a recording path is required")
        return recording.save(destination)

    def __enter__(self) -> "Recorder":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._active:
            self.stop()


RecordingSession = Recorder


def save_recording(recording: Recording, path: str | os.PathLike[str]) -> Path:
    if not isinstance(recording, Recording):
        raise TypeError("recording must be a Recording")
    return recording.save(path)


def load_recording(path: str | os.PathLike[str]) -> Recording:
    return Recording.load(path)


__all__ = [
    "RECORDING_FORMAT", "RECORDING_VERSION", "Recorder", "Recording",
    "RecordingSession", "load_recording", "save_recording",
]
