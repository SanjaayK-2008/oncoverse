"""Functional deterministic synthetic EEG source for tests and demonstrations."""

from __future__ import annotations

import math
from numbers import Integral, Real
import time
from typing import Any, Iterable

import numpy as np

from .base import BaseBCIDevice, BCIEvent, ChannelInfo, DeviceInfo, DeviceState, EventType, StreamChunk
from .exceptions import BCIAcquisitionError


class MockBCIDevice(BaseBCIDevice):
    """Generate raw EEG-like data in memory and always identify as simulated.

    This class never attempts hardware discovery and never presents itself as a
    real acquisition device. It supports deterministic interruption and marker
    generation for lifecycle and replay testing.
    """

    backend = "mock"
    simulated = True

    def __init__(
        self,
        *,
        channels: int | Iterable[str] | Iterable[ChannelInfo] = 4,
        sampling_rate: float = 256.0,
        chunk_size: int = 64,
        seed: int | None = 42,
        noise: float = 1.0,
        amplitude: float = 10.0,
        frequencies: Iterable[float] | float = (4.0, 10.0, 20.0, 6.0),
        event_interval: float | None = 1.0,
        event_codes: Iterable[int | str] = (1, 2),
        event_labels: Iterable[str] = ("stimulus", "user"),
        event_type: EventType | str = EventType.STIMULUS,
        interrupt_after_samples: int | None = None,
        interrupt_after_chunks: int | None = None,
        max_chunks: int | None = None,
        dropout_probability: float = 0.0,
        units: str = "µV",
        device_id: str = "mock-eeg",
        name: str = "OncoVerse Synthetic EEG",
    ) -> None:
        if isinstance(channels, Integral) and not isinstance(channels, bool):
            if channels < 1:
                raise ValueError("channels must be positive")
            channel_values = tuple(
                ChannelInfo(f"EEG{index + 1}", index=index, units=units)
                for index in range(int(channels))
            )
        else:
            channel_values = tuple(
                value if isinstance(value, ChannelInfo) else ChannelInfo(str(value), index=index, units=units)
                for index, value in enumerate(channels)
            )
            if not channel_values:
                raise ValueError("channels must not be empty")
        if isinstance(sampling_rate, bool) or not isinstance(sampling_rate, Real) or not math.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("sampling_rate must be a positive finite number")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if isinstance(noise, Real) and noise < 0:
            raise ValueError("noise must be non-negative")
        if isinstance(amplitude, Real) and amplitude < 0:
            raise ValueError("amplitude must be non-negative")
        if not isinstance(event_type, EventType):
            event_type = EventType(str(event_type).lower())
        frequency_values = (frequencies,) if isinstance(frequencies, Real) else tuple(frequencies)
        if not frequency_values or any(
            not isinstance(value, Real) or not math.isfinite(value) or value <= 0
            for value in frequency_values
        ):
            raise ValueError("frequencies must contain positive finite numbers")
        codes = tuple(event_codes)
        labels = tuple(event_labels)
        if not codes:
            raise ValueError("event_codes must not be empty")
        if len(labels) != len(codes):
            raise ValueError("event_labels must align with event_codes")
        if event_interval is not None and (
            not isinstance(event_interval, Real) or not math.isfinite(event_interval) or event_interval <= 0
        ):
            raise ValueError("event_interval must be a positive finite number or None")
        if not isinstance(dropout_probability, Real) or not 0 <= dropout_probability < 1:
            raise ValueError("dropout_probability must be in [0, 1)")
        for label, value in (
            ("interrupt_after_samples", interrupt_after_samples),
            ("interrupt_after_chunks", interrupt_after_chunks),
            ("max_chunks", max_chunks),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Integral) or value < 1
            ):
                raise ValueError(f"{label} must be a positive integer or None")
        self.chunk_size = int(chunk_size)
        self.noise = float(noise)
        self.amplitude = float(amplitude)
        self.frequencies = tuple(float(value) for value in frequency_values)
        self.event_interval = event_interval
        self.event_codes = codes
        self.event_labels = labels
        self.event_type = event_type
        self.interrupt_after_samples = interrupt_after_samples
        self.interrupt_after_chunks = interrupt_after_chunks
        self.max_chunks = max_chunks
        self.dropout_probability = float(dropout_probability)
        self._rng = np.random.default_rng(seed)
        self._sample_index = 0
        self._chunk_index = 0
        self._event_index = 0
        self._start_timestamp = time.time()
        self._next_event_sample = 0
        self._interrupted = False
        self._phases = np.linspace(0.0, 2.0 * np.pi, len(channel_values), endpoint=False)
        info = DeviceInfo(
            device_id=device_id,
            name=name,
            backend=self.backend,
            manufacturer="OncoVerse",
            model="synthetic-eeg-generator",
            connection="memory",
            sampling_rate=float(sampling_rate),
            channels=channel_values,
            units=units,
            simulated=True,
            metadata={
                "simulated": True,
                "hardware": False,
                "purpose": "software testing and demonstration",
            },
        )
        super().__init__(info)

    @classmethod
    def discover(cls, **kwargs: Any) -> list[DeviceInfo]:
        device = cls(**kwargs)
        return [device.info]

    def _connect(self) -> None:
        self._sample_index = 0
        self._chunk_index = 0
        self._event_index = 0
        self._interrupted = False
        return None

    def _disconnect(self) -> None:
        return None

    def _start(self) -> None:
        self._sample_index = 0
        self._chunk_index = 0
        self._event_index = 0
        self._interrupted = False
        self._start_timestamp = time.time()
        interval_samples = None if self.event_interval is None else max(1, round(self.event_interval * self.sampling_rate))
        self._next_event_sample = 0 if interval_samples is not None else None
        return None

    def _stop(self) -> None:
        return None

    def _read_chunk(self, timeout: float | None = None) -> StreamChunk | None:
        if self.max_chunks is not None and self._chunk_index >= self.max_chunks:
            self._state = DeviceState.CONNECTED
            return None
        if self.interrupt_after_chunks is not None and self._chunk_index >= self.interrupt_after_chunks:
            self._interrupted = True
        if self.interrupt_after_samples is not None and self._sample_index >= self.interrupt_after_samples:
            self._interrupted = True
        if self.dropout_probability and self._rng.random() < self.dropout_probability:
            self._interrupted = True
        if self._interrupted:
            self._state = DeviceState.ERROR
            raise BCIAcquisitionError(
                "Simulated acquisition interruption (no physical device is connected)"
            )
        count = self.chunk_size
        start = self._sample_index
        stop = start + count
        indices = np.arange(start, stop, dtype=np.float64)
        timestamps = self._start_timestamp + indices / self.sampling_rate
        phase = 2.0 * np.pi * timestamps[:, None] * np.resize(self.frequencies, len(self.channels))[None, :]
        signal = self.amplitude * np.sin(phase + self._phases[None, :])
        if self.noise:
            signal = signal + self._rng.normal(0.0, self.noise, signal.shape)
        events: list[BCIEvent] = []
        if self._next_event_sample is not None:
            while self._next_event_sample < stop:
                event_index = self._event_index % len(self.event_codes)
                relative = max(0, self._next_event_sample - start)
                events.append(BCIEvent(
                    timestamp=float(timestamps[relative]),
                    code=self.event_codes[event_index],
                    event_type=self.event_type,
                    label=self.event_labels[event_index],
                    value={"simulated": True},
                    sample_index=int(relative),
                ))
                self._event_index += 1
                self._next_event_sample += max(1, round(self.event_interval * self.sampling_rate))
        events.extend(self._take_pending_markers())
        self._sample_index = stop
        self._chunk_index += 1
        return StreamChunk(
            np.asarray(signal, dtype=np.float64),
            self.sampling_rate,
            timestamps,
            self.channel_names,
            self.units,
            tuple(events),
            metadata={"simulated": True, "sample_offset": start},
        )


# Concise alias for registry users.
MockDevice = MockBCIDevice


__all__ = ["MockBCIDevice", "MockDevice"]
