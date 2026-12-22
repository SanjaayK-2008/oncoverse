from __future__ import annotations

import asyncio
from concurrent.futures import TimeoutError as FutureTimeoutError
import threading
from typing import Any

from .._optional import dependency_status, require_dependency
from ..contracts import ProtocolType
from ..errors import (
    DeviceConnectionError, HardwareConfigurationError, HardwareTimeoutError, ReadError,
)
from .base import ProtocolDevice, Transport
from .config import bool_option, positive_float, validate_url


def websocket_dependency_status() -> dict[str, Any]:
    return dependency_status("websockets", "websockets", "WebSocket device I/O").to_dict()


class WebSocketTransport(Transport):
    """Synchronous facade over an asynchronous WebSocket client running in one daemon thread."""

    def __init__(self, configuration: Any):
        self._config = configuration
        self._url = validate_url(configuration, {"ws", "wss"})
        headers = configuration.options.get("headers", {})
        if not isinstance(headers, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) for key, value in headers.items()
        ):
            raise HardwareConfigurationError("WebSocket headers must be a string mapping")
        self._headers = dict(headers)
        subprotocols = configuration.options.get("subprotocols", [])
        if not isinstance(subprotocols, (list, tuple)) or any(not isinstance(item, str) for item in subprotocols):
            raise HardwareConfigurationError("WebSocket subprotocols must be a sequence of strings")
        self._subprotocols = list(subprotocols)
        self._verify_tls = bool_option(configuration.options.get("verify_tls", True), "verify_tls")
        self._ping_interval = configuration.options.get("ping_interval", 20.0)
        if self._ping_interval is not None:
            self._ping_interval = positive_float(self._ping_interval, "ping_interval", maximum=300.0)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._ws: Any | None = None
        self._lifecycle_lock = threading.RLock()
        self._read_lock = threading.RLock()

    @property
    def protocol(self) -> ProtocolType:
        return ProtocolType.WEBSOCKET

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is not None and self._thread is not None and self._thread.is_alive():
            return self._loop
        self._ready.clear()
        self._thread = threading.Thread(target=self._run_loop, name="oncoverse-websocket", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            raise DeviceConnectionError("WebSocket event loop did not start")
        if self._loop is None:
            raise DeviceConnectionError("WebSocket event loop is unavailable")
        return self._loop

    def _submit(self, coroutine: Any, timeout: float) -> Any:
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError as exc:
            future.cancel()
            raise HardwareTimeoutError("WebSocket operation timed out") from exc
        except Exception:
            raise

    async def _connect_async(self, timeout: float) -> Any:
        websockets = require_dependency("websockets", "websockets", "WebSocket device I/O")
        try:
            from websockets.asyncio.client import connect as modern_connect
        except ImportError:
            modern_connect = None
        if modern_connect is not None:
            factory = modern_connect
            headers_keyword = "additional_headers"
        else:
            factory = websockets.connect
            headers_keyword = "extra_headers"
        kwargs: dict[str, Any] = {
            "open_timeout": timeout,
            "close_timeout": min(timeout, 5.0),
            "max_size": self._config.max_message_bytes,
            "max_redirects": 0,
            "ping_interval": self._ping_interval,
            headers_keyword: self._headers or None,
        }
        if self._subprotocols:
            kwargs["subprotocols"] = self._subprotocols
        if self._url.startswith("wss://") and not self._verify_tls:
            kwargs["ssl"] = False
        return await factory(self._url, **kwargs)

    async def _receive_async(self) -> bytes:
        if self._ws is None:
            raise DeviceConnectionError("WebSocket is not connected")
        message = await self._ws.recv()
        if isinstance(message, bytes):
            return message
        if isinstance(message, str):
            return message.encode("utf-8")
        raise ReadError(f"Unsupported WebSocket message type: {type(message).__name__}")

    async def _close_async(self) -> None:
        if self._ws is not None:
            await self._ws.close()

    def connect(self, timeout: float | None = None) -> None:
        with self._lifecycle_lock:
            if self.connected:
                return
            wait = self._config.timeout if timeout is None else timeout
            # Import/check before starting a thread so dependency errors remain deterministic.
            require_dependency("websockets", "websockets", "WebSocket device I/O")
            try:
                self._ws = self._submit(self._connect_async(wait), wait + 0.5)
            except HardwareTimeoutError:
                raise
            except Exception as exc:
                raise DeviceConnectionError(f"WebSocket connection failed: {type(exc).__name__}: {exc}") from exc

    def disconnect(self) -> None:
        with self._lifecycle_lock:
            if self._ws is not None and self._loop is not None:
                try:
                    self._submit(self._close_async(), min(self._config.timeout, 5.0))
                except Exception as exc:
                    raise DeviceConnectionError(f"WebSocket close failed: {type(exc).__name__}: {exc}") from exc
                finally:
                    self._ws = None
            else:
                self._ws = None
            loop, thread = self._loop, self._thread
            self._loop = None
            self._thread = None
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
            if thread is not None and thread.is_alive():
                thread.join(timeout=5.0)

    def read(self, timeout: float | None = None) -> bytes:
        if not self.connected:
            raise DeviceConnectionError("WebSocket is not connected")
        with self._read_lock:
            if not self.connected:
                raise DeviceConnectionError("WebSocket is not connected")
            wait = self._config.read_timeout if timeout is None else timeout
            try:
                payload = self._submit(self._receive_async(), wait)
            except HardwareTimeoutError:
                raise
            except Exception as exc:
                raise ReadError(f"WebSocket read failed: {type(exc).__name__}: {exc}") from exc
            if len(payload) > self._config.max_message_bytes:
                raise ReadError("WebSocket message exceeds max_message_bytes")
            return payload


class WebSocketDevice(ProtocolDevice):
    protocol = ProtocolType.WEBSOCKET

    def _make_transport(self) -> WebSocketTransport:
        return WebSocketTransport(self._config)


__all__ = ["WebSocketDevice", "WebSocketTransport", "websocket_dependency_status"]
