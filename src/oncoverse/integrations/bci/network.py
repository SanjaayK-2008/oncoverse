"""Generic TCP network-stream adapter for JSON or numeric row protocols."""

from __future__ import annotations

import json
import math
import socket
import time
from typing import Any, Iterable

import numpy as np

from .base import BaseBCIDevice, BCIEvent, ChannelInfo, DeviceInfo, StreamChunk
from .exceptions import BCIAcquisitionError, BCIConnectionError


class NetworkBCIDevice(BaseBCIDevice):
    """Read newline-delimited JSON or numeric rows from an explicit TCP host.

    JSON messages use ``{"samples": [[...], ...], "timestamps": [...]}`` and
    may include ``events``. Numeric messages contain comma/whitespace-separated
    values with an optional leading timestamp. There is no fabricated discovery
    or connectivity: the caller supplies a real host and port.
    """

    backend = "network"

    def __init__(
        self,
        host: str,
        port: int,
        *,
        channels: int | Iterable[str] = 4,
        sampling_rate: float = 256.0,
        units: str = "µV",
        format: str = "json",
        field_delimiter: str = ",",
        has_timestamp: bool = True,
        timeout: float = 2.0,
        chunk_size: int = 128,
        max_line_bytes: int = 4 * 1024 * 1024,
        encoding: str = "utf-8",
        device_id: str | None = None,
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty hostname or IP address")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("port must be an integer in [1, 65535]")
        if isinstance(sampling_rate, bool) or not isinstance(sampling_rate, (int, float)) or not math.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("sampling_rate must be a positive finite number")
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive finite number")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if isinstance(max_line_bytes, bool) or not isinstance(max_line_bytes, int) or max_line_bytes < 1:
            raise ValueError("max_line_bytes must be a positive integer")
        mode = str(format).lower()
        if mode not in {"json", "numeric", "csv"}:
            raise ValueError("format must be 'json', 'numeric', or 'csv'")
        if not isinstance(has_timestamp, bool):
            raise TypeError("has_timestamp must be boolean")
        if isinstance(channels, int) and not isinstance(channels, bool):
            if channels < 1:
                raise ValueError("channels must be positive")
            channel_values = tuple(
                ChannelInfo(f"EEG{index + 1}", index=index, units=units)
                for index in range(channels)
            )
        else:
            channel_values = tuple(
                ChannelInfo(str(name), index=index, units=units)
                for index, name in enumerate(channels)
            )
            if not channel_values:
                raise ValueError("channels must not be empty")
        self.host = host
        self.port = port
        self.format = mode
        self.field_delimiter = field_delimiter
        self.has_timestamp = has_timestamp
        self.timeout = float(timeout)
        self.chunk_size = chunk_size
        self.max_line_bytes = max_line_bytes
        self.encoding = encoding
        self._socket: socket.socket | None = None
        self._buffer = bytearray()
        self._next_timestamp = time.time()
        info = DeviceInfo(
            device_id=device_id or f"network:{host}:{port}",
            name=f"Network EEG stream ({host}:{port})",
            backend=self.backend,
            connection="tcp",
            sampling_rate=float(sampling_rate),
            channels=channel_values,
            units=units,
            metadata={"connected": False, "host": host, "port": port, "format": mode},
        )
        super().__init__(info)

    @classmethod
    def discover(cls, **kwargs: Any) -> list[DeviceInfo]:
        # Generic TCP has no standard discovery protocol. Returning an empty
        # list is safer than inventing candidate devices.
        return []

    def _connect(self) -> None:
        try:
            connection = socket.create_connection((self.host, self.port), timeout=self.timeout)
            connection.settimeout(self.timeout)
            self._socket = connection
        except OSError as exc:
            self._socket = None
            raise BCIConnectionError(
                f"could not connect to network EEG stream {self.host}:{self.port}: {exc}"
            ) from exc
        self._buffer.clear()
        self._next_timestamp = time.time()
        return None

    def _disconnect(self) -> None:
        connection, self._socket = self._socket, None
        try:
            if connection is not None:
                connection.close()
        except OSError as exc:
            raise BCIConnectionError(f"could not close network EEG stream: {exc}") from exc
        self._buffer.clear()
        return None

    def _start(self) -> None:
        if self._socket is None:
            raise BCIConnectionError("network EEG stream is not connected")
        self._next_timestamp = time.time()
        self._buffer.clear()
        return None

    def _stop(self) -> None:
        return None

    def _read_chunk(self, timeout: float | None = None) -> StreamChunk | None:
        if self._socket is None:
            raise BCIConnectionError("network EEG stream is not connected")
        wait = self.timeout if timeout is None else max(0.0, float(timeout))
        self._socket.settimeout(wait)
        try:
            while b"\n" not in self._buffer:
                incoming = self._socket.recv(65_536)
                if not incoming:
                    raise BCIConnectionError("network EEG stream closed the connection")
                self._buffer.extend(incoming)
                if len(self._buffer) > self.max_line_bytes:
                    raise BCIAcquisitionError("network EEG message exceeds max_line_bytes")
        except socket.timeout:
            return None
        except OSError as exc:
            raise BCIConnectionError(f"network EEG acquisition failed: {exc}") from exc
        newline = self._buffer.find(b"\n")
        line = bytes(self._buffer[:newline])
        del self._buffer[:newline + 1]
        try:
            text = line.decode(self.encoding).strip()
            if not text:
                return None
            if self.format == "json":
                payload = json.loads(text)
                if not isinstance(payload, dict) or "samples" not in payload:
                    raise ValueError("JSON messages must be an object containing samples")
                values = np.asarray(payload["samples"], dtype=np.float64)
                if values.ndim == 1:
                    values = values.reshape(1, -1)
                if values.ndim != 2:
                    raise ValueError("samples must be a row-oriented 2D array")
                if values.shape[0] == len(self.channels) and values.shape[1] != len(self.channels):
                    values = values.T
                raw_timestamps = payload.get("timestamps")
                events = tuple(BCIEvent.from_dict(event) for event in payload.get("events", ()))
            else:
                fields = text.split() if self.field_delimiter.lower() in {"space", "whitespace"} else text.split(self.field_delimiter)
                row = np.asarray([float(value) for value in fields if value.strip()], dtype=np.float64)
                expected = len(self.channels) + int(self.has_timestamp)
                if row.size != expected:
                    raise ValueError(f"expected {expected} numeric fields, got {row.size}")
                values = row[1:].reshape(1, -1) if self.has_timestamp else row.reshape(1, -1)
                raw_timestamps = row[:1] if self.has_timestamp else None
                events = ()
            if values.shape[0] == 0 or values.shape[1] != len(self.channels):
                raise ValueError(f"expected a non-empty (samples, {len(self.channels)}) matrix")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise BCIAcquisitionError(f"malformed network EEG message: {exc}") from exc
        if raw_timestamps is None:
            timestamps = self._next_timestamp + np.arange(values.shape[0]) / self.sampling_rate
        else:
            timestamps = np.asarray(raw_timestamps, dtype=np.float64).reshape(-1)
            if len(timestamps) != values.shape[0]:
                raise BCIAcquisitionError("network timestamps do not align with samples")
        self._next_timestamp = float(timestamps[-1]) + 1.0 / self.sampling_rate
        return StreamChunk(
            values, self.sampling_rate, timestamps, self.channel_names, self.units,
            (*events, *self._take_pending_markers()),
            metadata={"host": self.host, "port": self.port},
        )


NetworkDevice = NetworkBCIDevice


__all__ = ["NetworkBCIDevice", "NetworkDevice"]
