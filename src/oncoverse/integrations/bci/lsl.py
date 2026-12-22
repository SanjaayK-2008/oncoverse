"""Optional Lab Streaming Layer (liblsl/pylsl) EEG adapter."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .base import BaseBCIDevice, ChannelInfo, DeviceInfo, StreamChunk
from .dependencies import require_optional
from .exceptions import BCIConnectionError


class LSLDevice(BaseBCIDevice):
    """Read an EEG stream from LSL without applying signal processing."""

    backend = "lsl"

    def __init__(
        self,
        source: DeviceInfo | None = None,
        *,
        stream_name: str | None = None,
        source_id: str | None = None,
        timeout: float = 5.0,
        device_id: str = "lsl-eeg",
    ) -> None:
        if source is not None and not isinstance(source, DeviceInfo):
            raise TypeError("source must be DeviceInfo or None")
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be a non-negative finite number")
        self.source = source
        self.stream_name = stream_name or (source.name if source is not None else None)
        self.source_id = source_id or (source.metadata.get("source_id") if source is not None else None)
        self.timeout = float(timeout)
        self._inlet: Any = None
        info = source or DeviceInfo(
            device_id=device_id,
            name=stream_name or "LSL EEG stream",
            backend=self.backend,
            connection="lsl",
            metadata={"connected": False},
        )
        super().__init__(info)

    @staticmethod
    def _stream_info(stream: Any) -> DeviceInfo:
        pylsl = require_optional("pylsl")
        description = stream.as_xml() if hasattr(stream, "as_xml") else ""
        del description  # XML is not persisted in brand-independent metadata.
        rate = float(stream.nominal_srate())
        if not math.isfinite(rate) or rate <= 0:
            raise BCIConnectionError("LSL EEG streams must have a positive nominal sampling rate")
        count = int(stream.channel_count())
        labels: list[str] = []
        units = "µV"
        try:
            channel_node = stream.desc().child("channels")
            units = channel_node.child_value("units") or units
            raw_labels = channel_node.child_value("label")
            if raw_labels:
                labels = [label.strip() for label in raw_labels.split(",")]
            if len(labels) != count:
                labels = []
                label_node = channel_node.child("channel")
                for index in range(count):
                    if index == 0:
                        node = label_node
                    else:
                        node = node.next_sibling("channel") if node else None
                    label = node.child_value("label") if node else ""
                    labels.append(label.strip() if label else f"channel_{index + 1}")
        except Exception:
            labels = [f"channel_{index + 1}" for index in range(count)]
        if len(labels) != count:
            labels = [f"channel_{index + 1}" for index in range(count)]
        metadata = {
            "connected": False,
            "source_id": getattr(stream, "source_id", lambda: None)(),
            "hostname": getattr(stream, "hostname", lambda: None)(),
            "stream_type": getattr(stream, "type", lambda: "EEG")(),
            "session_id": getattr(stream, "session_id", lambda: None)(),
            "pylsl_version": getattr(pylsl, "__version__", None),
        }
        return DeviceInfo(
            device_id=f"lsl:{metadata['source_id'] or stream.name()}",
            name=stream.name(),
            backend="lsl",
            manufacturer="LSL",
            connection="network",
            sampling_rate=rate,
            channels=tuple(ChannelInfo(label, index=index, units=units) for index, label in enumerate(labels)),
            units=units,
            metadata=metadata,
        )

    @classmethod
    def discover(cls, *, timeout: float = 2.0, predicate: str = "type='EEG'", **kwargs: Any) -> list[DeviceInfo]:
        pylsl = require_optional("pylsl")
        if not isinstance(timeout, (int, float)) or timeout < 0:
            raise ValueError("timeout must be non-negative")
        try:
            streams = pylsl.resolve_streams(predicate, timeout=float(timeout))
            return [cls._stream_info(stream) for stream in streams]
        except BCIConnectionError:
            raise
        except Exception as exc:
            raise BCIConnectionError(f"LSL discovery failed: {exc}") from exc

    def _resolve_stream(self) -> Any:
        pylsl = require_optional("pylsl")
        if self.source_id:
            escaped = str(self.source_id).replace("'", "\\'")
            predicate = f"source_id='{escaped}'"
        elif self.stream_name:
            escaped = str(self.stream_name).replace("'", "\\'")
            predicate = f"name='{escaped}' and type='EEG'"
        else:
            predicate = "type='EEG'"
        try:
            streams = pylsl.resolve_streams(predicate, timeout=self.timeout)
        except Exception as exc:
            raise BCIConnectionError(f"could not resolve LSL stream: {exc}") from exc
        if not streams:
            raise BCIConnectionError(
                f"no matching LSL EEG stream is currently available (predicate={predicate!r})"
            )
        if self.source is not None and self.source.metadata.get("source_id"):
            source_id = self.source.metadata["source_id"]
            streams = [stream for stream in streams if getattr(stream, "source_id", lambda: None)() == source_id]
            if not streams:
                raise BCIConnectionError("the discovered LSL stream disappeared before connection")
        return streams[0]

    def _connect(self) -> DeviceInfo:
        pylsl = require_optional("pylsl")
        stream = self._resolve_stream()
        info = self._stream_info(stream)
        try:
            self._inlet = pylsl.StreamInlet(stream, max_chunklen=0)
        except Exception as exc:
            raise BCIConnectionError(f"could not open LSL inlet: {exc}") from exc
        return info

    def _disconnect(self) -> None:
        inlet, self._inlet = self._inlet, None
        if inlet is not None and hasattr(inlet, "close"):
            inlet.close()
        return None

    def _start(self) -> None:
        if self._inlet is None:
            raise BCIConnectionError("LSL inlet is not open")
        return None

    def _stop(self) -> None:
        return None

    def _read_chunk(self, timeout: float | None = None) -> StreamChunk | None:
        if self._inlet is None:
            raise BCIConnectionError("LSL inlet is not open")
        wait = self.timeout if timeout is None else max(0.0, float(timeout))
        try:
            samples, timestamps = self._inlet.pull_chunk(timeout=wait)
        except Exception as exc:
            raise BCIConnectionError(f"LSL acquisition failed: {exc}") from exc
        if not samples:
            return None
        values = np.asarray(samples, dtype=np.float64).T
        if values.ndim != 2 or values.shape[0] == 0:
            raise BCIConnectionError("LSL returned an invalid sample matrix")
        times = np.asarray(timestamps, dtype=np.float64)
        if times.size != values.shape[0]:
            end = time.time()
            times = end - np.arange(values.shape[0] - 1, -1, -1) / self.sampling_rate
        return StreamChunk(
            values, self.sampling_rate, times, self.channel_names, self.units,
            self._take_pending_markers(),
        )


LSLBCIDevice = LSLDevice


__all__ = ["LSLBCIDevice", "LSLDevice"]
