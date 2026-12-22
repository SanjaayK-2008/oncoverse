"""Hardware-free replay adapter for validated BCI recordings."""

from __future__ import annotations

from dataclasses import replace
import math
from numbers import Real
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from .base import BaseBCIDevice, BCIEvent, ChannelInfo, DeviceInfo, DeviceState, StreamChunk
from .recording import Recording


class ReplayDevice(BaseBCIDevice):
    """Replay a recording as a raw stream; never claims to be physical hardware."""

    backend = "replay"
    simulated = True

    def __init__(
        self,
        recording: Recording | str | os.PathLike[str],
        *,
        chunk_size: int = 256,
        loop: bool = False,
        realtime: bool = False,
        speed: float = 1.0,
        device_id: str | None = None,
    ) -> None:
        if isinstance(recording, (str, os.PathLike)):
            recording = Recording.load(recording)
        if not isinstance(recording, Recording):
            raise TypeError("recording must be a Recording or path to an NPZ recording")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if not isinstance(loop, bool) or not isinstance(realtime, bool):
            raise TypeError("loop and realtime must be boolean")
        if not isinstance(speed, Real) or not math.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be a positive finite number")
        self.source_recording = recording
        self.chunk_size = int(chunk_size)
        self.loop = bool(loop)
        self.realtime = bool(realtime)
        self.speed = float(speed)
        self._cursor = 0
        self._cycle = 0
        self._cycle_offset = 0.0
        self._wall_start = 0.0
        self._exhausted = False
        source = recording.device
        channels = source.channels if source is not None and source.channels else tuple(
            ChannelInfo(name=name, index=index, units=recording.units)
            for index, name in enumerate(recording.channel_names)
        )
        info = DeviceInfo(
            device_id=device_id or f"replay:{source.device_id if source else 'recording'}",
            name=f"Replay: {source.name if source else 'BCI recording'}",
            backend=self.backend,
            manufacturer="OncoVerse",
            model="recording-replay",
            connection="file",
            sampling_rate=recording.sampling_rate,
            channels=tuple(
                replace(channel, index=index, units=recording.units)
                for index, channel in enumerate(channels)
            ),
            units=recording.units,
            simulated=True,
            metadata={"source": "recording", "simulated": True, "replay": True},
        )
        super().__init__(info)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], **kwargs: Any) -> "ReplayDevice":
        return cls(Recording.load(path), **kwargs)

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def progress(self) -> float:
        return min(1.0, self._cursor / max(1, self.source_recording.n_samples))

    def _connect(self) -> None:
        self._cursor = 0
        self._cycle = 0
        self._cycle_offset = 0.0
        self._exhausted = False
        return None

    def _disconnect(self) -> None:
        return None

    def _start(self) -> None:
        if self._exhausted and not self.loop:
            self._cursor = 0
            self._cycle_offset = 0.0
            self._exhausted = False
        self._wall_start = time.monotonic()
        return None

    def _stop(self) -> None:
        return None

    def _read_chunk(self, timeout: float | None = None) -> StreamChunk | None:
        if self._cursor >= self.source_recording.n_samples:
            if not self.loop:
                self._exhausted = True
                self._state = DeviceState.CONNECTED
                return None
            self._cursor = 0
            self._cycle += 1
            self._cycle_offset = self.source_recording.duration * self._cycle
            self._wall_start = time.monotonic()
        start = self._cursor
        stop = min(start + self.chunk_size, self.source_recording.n_samples)
        timestamps = self.source_recording.timestamps[start:stop] + self._cycle_offset
        events = tuple(
            replace(
                event,
                timestamp=event.timestamp + self._cycle_offset,
                sample_index=None if event.sample_index is None else event.sample_index - start,
            )
            for event in self.source_recording.events
            if (
                event.sample_index is not None and start <= event.sample_index < stop
            ) or (
                event.sample_index is None
                and self.source_recording.timestamps[start] <= event.timestamp <= self.source_recording.timestamps[stop - 1]
            )
        )
        chunk = StreamChunk(
            self.source_recording.data[start:stop].copy(),
            self.source_recording.sampling_rate,
            timestamps,
            self.source_recording.channel_names,
            self.source_recording.units,
            (*events, *self._take_pending_markers()),
            metadata={"replay": True, "simulated": True, "source_device": self.info.device_id},
        )
        self._cursor = stop
        if self.realtime:
            target = (timestamps[-1] - timestamps[0]) / self.speed
            elapsed = time.monotonic() - self._wall_start
            if target > elapsed:
                time.sleep(target - elapsed)
        return chunk


# Alternate descriptive name retained for discoverability.
ReplayBCIDevice = ReplayDevice


def replay(
    recording: Recording | str | os.PathLike[str],
    *,
    chunk_size: int = 256,
    **kwargs: Any,
) -> ReplayDevice:
    return ReplayDevice(recording, chunk_size=chunk_size, **kwargs)


__all__ = ["ReplayBCIDevice", "ReplayDevice", "replay"]
