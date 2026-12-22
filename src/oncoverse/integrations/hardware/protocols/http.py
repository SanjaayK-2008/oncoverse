from __future__ import annotations

import ssl
import socket
import threading
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener

from ..contracts import ProtocolType
from ..errors import (
    DeviceConnectionError, HardwareConfigurationError, HardwareTimeoutError, ProtocolError,
    ReadError,
)
from .base import ProtocolDevice, Transport
from .config import bool_option, validate_url


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


class HTTPTransport(Transport):
    """Stateless HTTP reader restricted to GET or HEAD; request bodies are never sent."""

    def __init__(self, configuration: Any):
        self._config = configuration
        self._url = validate_url(configuration, {"http", "https"})
        self._method = str(configuration.options.get("method", "GET")).upper()
        if self._method not in {"GET", "HEAD"}:
            raise HardwareConfigurationError("HTTP method must be GET or HEAD")
        headers = configuration.options.get("headers", {})
        if not isinstance(headers, dict):
            raise HardwareConfigurationError("HTTP headers must be a mapping")
        self._headers = {"User-Agent": "OncoVerse-Hardware/0.1", **headers}
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in self._headers.items()):
            raise HardwareConfigurationError("HTTP header names and values must be strings")
        if any("\r" in key or "\n" in key or "\r" in value or "\n" in value for key, value in self._headers.items()):
            raise HardwareConfigurationError("HTTP headers must not contain newlines")
        self._verify_tls = bool_option(configuration.options.get("verify_tls", True), "verify_tls")
        self._connected = False
        self._lock = threading.RLock()

    @property
    def protocol(self) -> ProtocolType:
        return ProtocolType.HTTP

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self, timeout: float | None = None) -> None:
        # HTTP has no persistent session. Network I/O occurs in read(), where it is bounded.
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def read(self, timeout: float | None = None) -> bytes:
        if not self._connected:
            raise DeviceConnectionError("HTTP transport is not connected")
        context = None
        if self._url.startswith("https://"):
            context = ssl.create_default_context()
            if not self._verify_tls:
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
        handlers: list[Any] = [_NoRedirect()]
        if context is not None:
            handlers.append(HTTPSHandler(context=context))
        opener = build_opener(*handlers)
        request = Request(self._url, method=self._method, headers=self._headers)
        try:
            with opener.open(request, timeout=self._config.read_timeout if timeout is None else timeout) as response:
                status = int(response.getcode())
                if not 200 <= status < 300:
                    raise ProtocolError(f"HTTP endpoint returned status {status}")
                payload = response.read(self._config.max_message_bytes + 1)
        except HTTPError as exc:
            raise ProtocolError(f"HTTP endpoint returned status {exc.code}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise HardwareTimeoutError("HTTP read timed out") from exc
        except (URLError, OSError) as exc:
            raise ReadError(f"HTTP read failed: {type(exc).__name__}: {exc}") from exc
        if len(payload) > self._config.max_message_bytes:
            raise ProtocolError("HTTP response exceeds max_message_bytes")
        return payload


class HTTPDevice(ProtocolDevice):
    protocol = ProtocolType.HTTP

    def _make_transport(self) -> HTTPTransport:
        return HTTPTransport(self._config)


__all__ = ["HTTPDevice", "HTTPTransport"]
