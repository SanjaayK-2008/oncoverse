"""Generic serial EEG adapter for newline text and fixed binary frames."""

from __future__ import annotations

import math
from numbers import Integral
import struct
import time
from typing import Any, Iterable

import numpy as np

from .base import BaseBCIDevice, ChannelInfo, DeviceInfo, StreamChunk
from .dependencies import require_optional
from .exceptions import BCIAcquisitionError, BCIConnectionError


class SerialBCIDevice(BaseBCIDevice):
    """Read a documented text/binary serial protocol; never guess device state.

    Text rows contain ``timestamp,value_1,...,value_n`` by default. Set
    ``has_timestamp=False`` to omit the first field. Binary mode uses a
    little-endian float64 timestamp followed by one float32 value per channel.
    """

    backend = "serial"

    def __init__(
        self,
        port: str,
        *,
        channels: int | Iterable[str] = 4,
        sampling_rate: float = 256.0,
        baudrate: int = 115200,
        units: str = "µV",
        format: str = "text",
        field_delimiter: str = ",",
        has_timestamp: bool = True,
        read_timeout: float = 0.2,
        chunk_size: int = 128,
        byte_order: str = "<",
        device_id: str | None = None,
    ) -> None:
        if not isinstance(port, str) or not port.strip():
            raise ValueError("port must be a non-empty serial port name")
        if isinstance(sampling_rate, bool) or not isinstance(sampling_rate, (int, float)) or not math.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("sampling_rate must be a positive finite number")
        if isinstance(baudrate, bool) or not isinstance(baudrate, Integral) or baudrate < 1:
            raise ValueError("baudrate must be a positive integer")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if not isinstance(read_timeout, (int, float)) or not math.isfinite(read_timeout) or read_timeout <= 0:
            raise ValueError("read_timeout must be a positive finite number")
        if not isinstance(has_timestamp, bool):
            raise TypeError("has_timestamp must be boolean")
        mode = str(format).lower()
        if mode not in {"text", "csv", "binary"}:
            raise ValueError("format must be 'text', 'csv', or 'binary'")
        if mode in {"text", "csv"} and not field_delimiter:
            raise ValueError("field_delimiter must not be empty")
        if byte_order not in {"<", ">", "=", "!"}:
            raise ValueError("byte_order must be a struct byte-order character")
        if isinstance(channels, Integral) and not isinstance(channels, bool):
            if channels < 1:
                raise ValueError("channels must be positive")
            channel_values = tuple(
                ChannelInfo(f"EEG{index + 1}", index=index, units=units)
                for index in range(int(channels))
            )
        else:
            channel_values = tuple(
                ChannelInfo(str(name), index=index, units=units)
                for index, name in enumerate(channels)
            )
            if not channel_values:
                raise ValueError("channels must not be empty")
        self.port = port
        self.baudrate = int(baudrate)
        self.format = mode
        self.field_delimiter = field_delimiter
        self.has_timestamp = has_timestamp
        self.read_timeout = float(read_timeout)
        self.chunk_size = int(chunk_size)
        self.byte_order = byte_order
        self._connection: Any = None
        self._buffer = bytearray()
        self._next_timestamp = time.time()
        self._frame_format = struct.Struct(f"{byte_order}d" + "f" * len(channel_values)) if has_timestamp else struct.Struct(f"{byte_order}" + "f" * len(channel_values))
        info = DeviceInfo(
            device_id=device_id or f"serial:{port}",
            name=f"Serial EEG device ({port})",
            backend=self.backend,
            connection="serial",
            sampling_rate=float(sampling_rate),
            channels=channel_values,
            units=units,
            metadata={"connected": False, "port": port, "baudrate": baudrate, "format": mode},
        )
        super().__init__(info)

    @classmethod
    def discover(cls, **kwargs: Any) -> list[DeviceInfo]:
        serial = require_optional("serial", package="pyserial")
        tools = getattr(serial, "tools", None)
        if tools is None:
            import serial.tools.list_ports as list_ports
        else:
            list_ports = tools.list_ports
        try:
            ports = list(list_ports.comports())
        except Exception as exc:
            raise BCIConnectionError(f"serial port discovery failed: {exc}") from exc
        return [
            DeviceInfo(
                device_id=f"serial:{port.device}",
                name=f"Serial EEG candidate ({port.device})",
                backend=cls.backend,
                manufacturer=getattr(port, "manufacturer", None),
                model=getattr(port, "product", None),
                serial_number=getattr(port, "serial_number", None),
                connection="serial",
                metadata={
                    "connected": False,
                    "port": port.device,
                    "description": getattr(port, "description", None),
                    "hardware_candidate": True,
                },
            )
            for port in ports
        ]

    def _connect(self) -> None:
        serial = require_optional("serial", package="pyserial")
        try:
            self._connection = serial.Serial(
                self.port,
                baudrate=self.baudrate,
                timeout=self.read_timeout,
                write_timeout=self.read_timeout,
            )
            self._connection.reset_input_buffer()
        except Exception as exc:
            self._connection = None
            raise BCIConnectionError(
                f"could not open serial EEG device {self.port!r}: {exc}. "
                "Check the port, baud rate, permissions, and cabling."
            ) from exc
        self._buffer.clear()
        self._next_timestamp = time.time()
        return None

    def _disconnect(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            try:
                connection.close()
            except Exception as exc:
                raise BCIConnectionError(f"could not close serial device {self.port!r}: {exc}") from exc
        self._buffer.clear()
        return None

    def _start(self) -> None:
        if self._connection is None:
            raise BCIConnectionError("serial device is not open")
        self._buffer.clear()
        self._next_timestamp = time.time()
        return None

    def _stop(self) -> None:
        return None

    def _read_chunk(self, timeout: float | None = None) -> StreamChunk | None:
        if self._connection is None:
            raise BCIConnectionError("serial device is not open")
        try:
            incoming = self._connection.read(max(1, min(65_536, self._connection.in_waiting or 1)))
        except Exception as exc:
            raise BCIConnectionError(f"serial acquisition failed on {self.port!r}: {exc}") from exc
        if incoming:
            self._buffer.extend(incoming)
        rows: list[list[float]] = []
        expected = len(self.channels) + int(self.has_timestamp)
        while len(rows) < self.chunk_size:
            if self.format == "binary":
                if len(self._buffer) < self._frame_format.size:
                    break
                frame = bytes(self._buffer[:self._frame_format.size])
                del self._buffer[:self._frame_format.size]
                row = list(self._frame_format.unpack(frame))
            else:
                newline = self._buffer.find(b"\n")
                if newline < 0:
                    break
                line = bytes(self._buffer[:newline]).strip()
                del self._buffer[:newline + 1]
                if not line:
                    continue
                try:
                    text = line.decode("ascii").strip()
                    fields = text.split() if self.field_delimiter.lower() in {"space", "whitespace"} else text.split(self.field_delimiter)
                    row = [float(value.strip()) for value in fields if value.strip()]
                except (UnicodeDecodeError, ValueError) as exc:
                    raise BCIAcquisitionError(
                        f"malformed serial EEG row on {self.port!r}; expected {expected} numeric fields"
                    ) from exc
            if len(row) != expected:
                raise BCIAcquisitionError(
                    f"serial EEG row has {len(row)} fields; expected {expected} "
                    f"({len(self.channels)} channels, has_timestamp={self.has_timestamp})"
                )
            rows.append(row)
        if not rows:
            return None
        matrix = np.asarray(rows, dtype=np.float64)
        if self.has_timestamp:
            timestamps = matrix[:, 0]
            samples = matrix[:, 1:]
        else:
            samples = matrix
            timestamps = self._next_timestamp + np.arange(len(samples)) / self.sampling_rate
        self._next_timestamp = float(timestamps[-1]) + 1.0 / self.sampling_rate
        return StreamChunk(
            samples, self.sampling_rate, timestamps, self.channel_names, self.units,
            self._take_pending_markers(), metadata={"port": self.port},
        )


SerialDevice = SerialBCIDevice


__all__ = ["SerialBCIDevice", "SerialDevice"]
