from __future__ import annotations

import socket
import threading
import time

from ..contracts import ProtocolType
from ..errors import (
    DeviceConnectionError, HardwareConfigurationError, HardwareTimeoutError, ProtocolError,
    ReadError,
)
from .base import ProtocolDevice, Transport
from .config import endpoint_host_port, positive_int


class TCPTransport(Transport):
    def __init__(self, configuration: Any):
        self._config = configuration
        self._host, self._port = endpoint_host_port(configuration)
        self._socket: socket.socket | None = None
        self._buffer = bytearray()
        self._lock = threading.RLock()
        self._framing = configuration.options.get("framing", "line")
        if self._framing not in {"line", "exact", "raw"}:
            raise HardwareConfigurationError("framing must be 'line', 'exact', or 'raw'")
        self._delimiter = configuration.options.get("delimiter", b"\n")
        if not isinstance(self._delimiter, bytes) or not self._delimiter:
            raise HardwareConfigurationError("TCP delimiter must be non-empty bytes")
        self._exact_size = positive_int(
            configuration.options.get("exact_size", configuration.max_message_bytes),
            "exact_size", maximum=configuration.max_message_bytes,
        )

    @property
    def protocol(self) -> ProtocolType:
        return ProtocolType.TCP

    @property
    def connected(self) -> bool:
        return self._socket is not None

    def connect(self, timeout: float | None = None) -> None:
        if self.connected:
            return
        try:
            connection = socket.create_connection(
                (self._host, self._port), timeout=self._config.timeout if timeout is None else timeout
            )
            connection.settimeout(self._config.read_timeout)
        except Exception as exc:
            raise DeviceConnectionError(f"TCP connection failed: {type(exc).__name__}: {exc}") from exc
        with self._lock:
            self._socket = connection
            self._buffer.clear()

    def disconnect(self) -> None:
        with self._lock:
            connection, self._socket = self._socket, None
            self._buffer.clear()
            if connection is not None:
                try:
                    connection.close()
                except OSError as exc:
                    raise DeviceConnectionError(f"TCP close failed: {exc}") from exc

    def _receive(self, deadline: float, maximum: int) -> bytes:
        connection = self._socket
        if connection is None:
            raise DeviceConnectionError("TCP socket is not connected")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HardwareTimeoutError("TCP read deadline exceeded")
        try:
            connection.settimeout(max(0.001, min(remaining, self._config.read_timeout)))
            chunk = connection.recv(maximum)
        except socket.timeout as exc:
            raise HardwareTimeoutError("TCP read timed out") from exc
        except OSError as exc:
            raise ReadError(f"TCP read failed: {exc}") from exc
        if not chunk:
            raise DeviceConnectionError("TCP peer closed the connection")
        return chunk

    def read(self, timeout: float | None = None) -> bytes:
        with self._lock:
            if self._socket is None:
                raise DeviceConnectionError("TCP socket is not connected")
            if self._framing == "raw":
                return self._receive(
                    time.monotonic() + (self._config.read_timeout if timeout is None else timeout),
                    self._config.max_message_bytes,
                )
            deadline = time.monotonic() + (self._config.read_timeout if timeout is None else timeout)
            while True:
                if self._framing == "line":
                    index = self._buffer.find(self._delimiter)
                    if index >= 0:
                        end = index + len(self._delimiter)
                        if index > self._config.max_message_bytes:
                            raise ProtocolError("TCP line exceeds max_message_bytes")
                        payload = bytes(self._buffer[:end])
                        del self._buffer[:end]
                        return payload
                    if len(self._buffer) >= self._config.max_message_bytes:
                        raise ProtocolError("TCP line exceeds max_message_bytes")
                    amount = min(4096, self._config.max_message_bytes - len(self._buffer))
                else:
                    if len(self._buffer) >= self._exact_size:
                        payload = bytes(self._buffer[:self._exact_size])
                        del self._buffer[:self._exact_size]
                        return payload
                    amount = min(4096, self._exact_size - len(self._buffer))
                self._buffer.extend(self._receive(deadline, max(1, amount)))


class TCPDevice(ProtocolDevice):
    protocol = ProtocolType.TCP

    def _make_transport(self) -> TCPTransport:
        return TCPTransport(self._config)


__all__ = ["TCPDevice", "TCPTransport"]
