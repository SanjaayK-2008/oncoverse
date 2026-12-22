from __future__ import annotations

import socket
import threading

from ..contracts import ProtocolType
from ..errors import (
    DeviceConnectionError, HardwareConfigurationError, HardwareTimeoutError, ProtocolError,
    ReadError,
)
from .base import ProtocolDevice, Transport
from .config import endpoint_host_port


class UDPTransport(Transport):
    """Connected UDP reader; only the explicitly configured read probe is sent."""

    def __init__(self, configuration: Any):
        self._config = configuration
        self._host, self._port = endpoint_host_port(configuration)
        self._socket: socket.socket | None = None
        self._lock = threading.RLock()
        self._request_payload = configuration.options.get("request_payload", b"")
        if not isinstance(self._request_payload, bytes):
            raise HardwareConfigurationError("UDP request_payload must be bytes")
        if len(self._request_payload) > configuration.max_message_bytes:
            raise HardwareConfigurationError("UDP request_payload exceeds max_message_bytes")

    @property
    def protocol(self) -> ProtocolType:
        return ProtocolType.UDP

    @property
    def connected(self) -> bool:
        return self._socket is not None

    def connect(self, timeout: float | None = None) -> None:
        if self.connected:
            return
        connection: socket.socket | None = None
        try:
            addresses = socket.getaddrinfo(
                self._host, self._port, type=socket.SOCK_DGRAM
            )
            if not addresses:
                raise OSError("host did not resolve to a UDP address")
            family, kind, protocol, _, address = addresses[0]
            connection = socket.socket(family, kind, protocol)
            connection.settimeout(self._config.timeout if timeout is None else timeout)
            connection.connect(address)
            connection.settimeout(self._config.read_timeout)
        except Exception as exc:
            if connection is not None:
                connection.close()
            raise DeviceConnectionError(f"UDP setup failed: {type(exc).__name__}: {exc}") from exc
        self._socket = connection

    def disconnect(self) -> None:
        with self._lock:
            connection, self._socket = self._socket, None
            if connection is not None:
                try:
                    connection.close()
                except OSError as exc:
                    raise DeviceConnectionError(f"UDP close failed: {exc}") from exc

    def read(self, timeout: float | None = None) -> bytes:
        with self._lock:
            connection = self._socket
            if connection is None:
                raise DeviceConnectionError("UDP socket is not connected")
            wait = self._config.read_timeout if timeout is None else timeout
            try:
                connection.settimeout(wait)
                connection.send(self._request_payload)
                payload = connection.recv(self._config.max_message_bytes + 1)
            except socket.timeout as exc:
                raise HardwareTimeoutError("UDP read timed out") from exc
            except OSError as exc:
                raise ReadError(f"UDP read failed: {exc}") from exc
            if len(payload) > self._config.max_message_bytes:
                raise ProtocolError("UDP datagram exceeds max_message_bytes")
            return payload


class UDPDevice(ProtocolDevice):
    protocol = ProtocolType.UDP

    def _make_transport(self) -> UDPTransport:
        return UDPTransport(self._config)


__all__ = ["UDPDevice", "UDPTransport"]
