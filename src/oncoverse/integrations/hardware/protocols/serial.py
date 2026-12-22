from __future__ import annotations

import hashlib
import time
from typing import Any, Sequence

from .._optional import dependency_status, require_dependency
from ..contracts import DeviceInfo, DiscoveryResult, HardwareConfiguration, ProtocolType
from ..errors import (
    DeviceConnectionError, DiscoveryError, HardwareConfigurationError,
    HardwareTimeoutError, ProtocolError, ReadError,
)
from .base import ProtocolDevice, Transport
from .config import bool_option, positive_float, positive_int


_PARITIES = {"N", "E", "O", "M", "S"}
_STOP_BITS = {1, 1.5, 2}


def serial_dependency_status() -> dict[str, Any]:
    return dependency_status("pyserial", "serial", "serial and USB-serial device I/O").to_dict()


def _clean_port_field(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if not text or text.lower() in {"none", "n/a", "na"} else text


def enumerate_serial_devices() -> tuple[DeviceInfo, ...]:
    """Enumerate local serial ports without opening or writing to any port."""
    serial = require_dependency("pyserial", "serial", "serial-port enumeration")
    try:
        from serial.tools import list_ports

        ports = list(list_ports.comports())
    except Exception as exc:
        raise DiscoveryError(f"Serial-port enumeration failed: {type(exc).__name__}: {exc}") from exc
    devices: list[DeviceInfo] = []
    for port in ports:
        address = str(getattr(port, "device", "")).strip()
        if not address:
            continue
        digest = hashlib.sha256(address.encode("utf-8")).hexdigest()[:12]
        description = _clean_port_field(getattr(port, "description", None))
        metadata: dict[str, Any] = {}
        for key in ("vid", "pid", "location", "interface"):
            value = getattr(port, key, None)
            if value is not None:
                metadata[key] = str(value)
        try:
            devices.append(DeviceInfo(
                device_id=f"serial-{digest}",
                name=description or address,
                transport=ProtocolType.SERIAL,
                address=address,
                manufacturer=_clean_port_field(getattr(port, "manufacturer", None)),
                serial_number=_clean_port_field(getattr(port, "serial_number", None)),
                metadata=metadata,
            ))
        except HardwareConfigurationError:
            continue
    return tuple(devices)


class SerialTransport(Transport):
    def __init__(self, configuration: Any):
        self._config = configuration
        self._port: Any | None = None
        self._baudrate = positive_int(configuration.options.get("baudrate", 9600), "baudrate")
        bytesize = configuration.options.get("bytesize", 8)
        if isinstance(bytesize, bool) or bytesize not in {5, 6, 7, 8}:
            raise HardwareConfigurationError("bytesize must be one of 5, 6, 7, or 8")
        parity = str(configuration.options.get("parity", "N")).upper()
        if parity not in _PARITIES:
            raise HardwareConfigurationError("parity must be one of N, E, O, M, or S")
        stopbits = configuration.options.get("stopbits", 1)
        if isinstance(stopbits, bool) or stopbits not in _STOP_BITS:
            raise HardwareConfigurationError("stopbits must be 1, 1.5, or 2")
        self._bytesize = bytesize
        self._parity = parity
        self._stopbits = stopbits
        self._xonxoff = bool_option(configuration.options.get("xonxoff", False), "xonxoff")
        self._rtscts = bool_option(configuration.options.get("rtscts", False), "rtscts")
        self._dsrdtr = bool_option(configuration.options.get("dsrdtr", False), "dsrdtr")
        self._mode = configuration.options.get("read_mode", "line")
        if self._mode not in {"line", "exact"}:
            raise HardwareConfigurationError("read_mode must be 'line' or 'exact'")
        self._exact_size = positive_int(
            configuration.options.get("exact_size", configuration.max_message_bytes),
            "exact_size", maximum=configuration.max_message_bytes,
        )
        self._line_timeout = positive_float(
            configuration.options.get("line_timeout", configuration.read_timeout),
            "line_timeout", maximum=60.0,
        )

    @property
    def protocol(self) -> ProtocolType:
        return ProtocolType.SERIAL

    @property
    def connected(self) -> bool:
        return self._port is not None and bool(getattr(self._port, "is_open", False))

    def connect(self, timeout: float | None = None) -> None:
        if self.connected:
            return
        serial = require_dependency("pyserial", "serial", "serial and USB-serial device I/O")
        try:
            self._port = serial.Serial(
                port=self._config.endpoint,
                baudrate=self._baudrate,
                bytesize=self._bytesize,
                parity=self._parity,
                stopbits=self._stopbits,
                xonxoff=self._xonxoff,
                rtscts=self._rtscts,
                dsrdtr=self._dsrdtr,
                timeout=self._config.read_timeout,
                write_timeout=self._config.read_timeout,
            )
        except Exception as exc:
            self._port = None
            raise DeviceConnectionError(f"Could not open serial port: {type(exc).__name__}: {exc}") from exc

    def disconnect(self) -> None:
        port, self._port = self._port, None
        if port is not None:
            try:
                port.close()
            except Exception as exc:
                raise DeviceConnectionError(f"Could not close serial port: {type(exc).__name__}: {exc}") from exc

    def _readline(self, timeout: float | None) -> bytes:
        port = self._port
        if port is None:
            raise DeviceConnectionError("Serial port is not connected")
        wait = self._line_timeout if timeout is None else min(self._line_timeout, timeout)
        deadline = time.monotonic() + wait
        chunks: list[bytes] = []
        size = 0
        while size < self._config.max_message_bytes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HardwareTimeoutError("Timed out waiting for a complete serial line")
            previous_timeout = getattr(port, "timeout", None)
            try:
                port.timeout = min(max(remaining, 0.001), self._config.read_timeout)
                chunk = port.read(1)
            except Exception as exc:
                raise ReadError(f"Serial read failed: {type(exc).__name__}: {exc}") from exc
            finally:
                if previous_timeout is not None:
                    port.timeout = previous_timeout
            if not chunk:
                continue
            chunks.append(chunk)
            size += len(chunk)
            if chunk == b"\n":
                return b"".join(chunks)
        raise ProtocolError("Serial line exceeds max_message_bytes")

    def _read_exact(self, timeout: float | None) -> bytes:
        port = self._port
        if port is None:
            raise DeviceConnectionError("Serial port is not connected")
        deadline = time.monotonic() + (self._config.read_timeout if timeout is None else timeout)
        chunks: list[bytes] = []
        size = 0
        while size < self._exact_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HardwareTimeoutError("Timed out waiting for a complete serial sample")
            previous_timeout = getattr(port, "timeout", None)
            try:
                port.timeout = min(max(remaining, 0.001), self._config.read_timeout)
                chunk = port.read(self._exact_size - size)
            except Exception as exc:
                raise ReadError(f"Serial read failed: {type(exc).__name__}: {exc}") from exc
            finally:
                if previous_timeout is not None:
                    port.timeout = previous_timeout
            if not chunk:
                continue
            chunks.append(chunk)
            size += len(chunk)
        return b"".join(chunks)

    def read(self, timeout: float | None = None) -> bytes:
        if not self.connected:
            raise DeviceConnectionError("Serial port is not connected")
        if self._mode == "exact":
            return self._read_exact(timeout)
        return self._readline(timeout)


class SerialDevice(ProtocolDevice):
    protocol = ProtocolType.SERIAL

    @classmethod
    def discover(
        cls, configurations: Sequence[HardwareConfiguration] = (), *, timeout: float | None = None
    ) -> DiscoveryResult:
        from ..discovery import discover_serial

        return discover_serial(tuple(configurations), timeout=timeout)

    def _make_transport(self) -> SerialTransport:
        return SerialTransport(self._config)


__all__ = ["SerialDevice", "SerialTransport", "enumerate_serial_devices", "serial_dependency_status"]
