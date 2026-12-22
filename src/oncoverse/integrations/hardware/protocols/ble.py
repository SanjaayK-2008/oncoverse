from __future__ import annotations

import asyncio
from concurrent.futures import TimeoutError as FutureTimeoutError
import queue
import threading
from typing import Any

from ..buffers import BoundedQueue
from .._optional import dependency_status, require_dependency
from ..contracts import ProtocolType
from ..errors import (
    DeviceConnectionError, HardwareConfigurationError, HardwareTimeoutError, ReadError,
)
from .base import ProtocolDevice, Transport
from .config import positive_float


def ble_dependency_status() -> dict[str, Any]:
    return dependency_status("bleak", "bleak", "Bluetooth Low Energy device I/O").to_dict()


class BLETransport(Transport):
    """Explicit-address BLE reader; no scanning, writes, or descriptor commands are exposed."""

    def __init__(self, configuration: Any):
        self._config = configuration
        self._address = configuration.endpoint.strip()
        if not self._address or any(ord(character) < 32 for character in self._address):
            raise HardwareConfigurationError("BLE address must be a non-empty explicit address")
        self._service_uuid = configuration.options.get("service_uuid")
        self._characteristic_uuid = configuration.options.get("characteristic_uuid")
        for name, value in (("service_uuid", self._service_uuid), ("characteristic_uuid", self._characteristic_uuid)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise HardwareConfigurationError(f"{name} must be a non-empty string or None")
        if self._characteristic_uuid is None:
            raise HardwareConfigurationError("BLE options.characteristic_uuid is required")
        self._mode = configuration.options.get("read_mode", "notify")
        if self._mode not in {"notify", "read"}:
            raise HardwareConfigurationError("BLE read_mode must be 'notify' or 'read'")
        self._timeout = positive_float(configuration.options.get("connect_timeout", configuration.timeout), "connect_timeout", maximum=300.0)
        self._client: Any | None = None
        self._characteristic: str | None = None
        self._notifying = False
        self._connected = False
        self._messages: BoundedQueue[bytes] = BoundedQueue(configuration.buffer_size)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._io_lock = threading.RLock()

    @property
    def protocol(self) -> ProtocolType:
        return ProtocolType.BLE

    @property
    def connected(self) -> bool:
        return self._connected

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
        self._thread = threading.Thread(target=self._run_loop, name="oncoverse-ble", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5.0) or self._loop is None:
            raise DeviceConnectionError("BLE event loop did not start")
        return self._loop

    def _submit(self, coroutine: Any, timeout: float) -> Any:
        future = asyncio.run_coroutine_threadsafe(coroutine, self._ensure_loop())
        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError as exc:
            future.cancel()
            raise HardwareTimeoutError("BLE operation timed out") from exc

    def _on_notify(self, *args: Any) -> None:
        if not args:
            return
        try:
            payload = bytes(args[-1])
        except (TypeError, ValueError):
            return
        if len(payload) > self._config.max_message_bytes:
            return
        self._messages.put(payload)

    async def _connect_async(self, timeout: float) -> None:
        bleak = require_dependency("bleak", "bleak", "Bluetooth Low Energy device I/O")
        client = bleak.BleakClient(self._address, timeout=timeout)
        self._client = client
        await client.connect()
        services = await client.get_services()
        candidates = services
        if self._service_uuid is not None:
            service = services.get_service(self._service_uuid)
            if service is None:
                raise DeviceConnectionError(f"BLE service {self._service_uuid!r} was not found")
            candidates = [service]
        characteristic = None
        for service in candidates:
            characteristic = service.get_characteristic(self._characteristic_uuid)
            if characteristic is not None:
                break
        if characteristic is None:
            raise DeviceConnectionError(f"BLE characteristic {self._characteristic_uuid!r} was not found")
        properties = set(characteristic.properties)
        if self._mode == "notify" and "notify" not in properties:
            raise DeviceConnectionError("BLE characteristic does not support notifications")
        if self._mode == "read" and "read" not in properties:
            raise DeviceConnectionError("BLE characteristic does not support reads")
        self._client = client
        self._characteristic = characteristic.uuid
        if self._mode == "notify":
            await client.start_notify(characteristic.uuid, self._on_notify)
            self._notifying = True
        self._connected = True

    async def _disconnect_async(self) -> None:
        client = self._client
        if client is None:
            return
        try:
            if self._notifying:
                await client.stop_notify(self._characteristic)
        finally:
            await client.disconnect()

    async def _read_async(self) -> bytes:
        if self._client is None:
            raise DeviceConnectionError("BLE client is not connected")
        return bytes(await self._client.read_gatt_char(self._characteristic))

    def connect(self, timeout: float | None = None) -> None:
        with self._lifecycle_lock:
            if self.connected:
                return
            require_dependency("bleak", "bleak", "Bluetooth Low Energy device I/O")
            self._messages.clear()
            wait = self._timeout if timeout is None else timeout
            try:
                self._submit(self._connect_async(wait), wait + 0.5)
            except HardwareTimeoutError:
                raise
            except Exception as exc:
                self._connected = False
                raise DeviceConnectionError(f"BLE connection failed: {type(exc).__name__}: {exc}") from exc

    def disconnect(self) -> None:
        with self._lifecycle_lock:
            if self._client is not None and self._loop is not None:
                try:
                    self._submit(self._disconnect_async(), min(self._timeout, 5.0))
                except Exception as exc:
                    raise DeviceConnectionError(f"BLE close failed: {type(exc).__name__}: {exc}") from exc
                finally:
                    self._client = None
                    self._characteristic = None
                    self._notifying = False
                    self._connected = False
            else:
                self._client = None
                self._connected = False
            loop, thread = self._loop, self._thread
            self._loop = None
            self._thread = None
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(loop.stop)
            if thread is not None and thread.is_alive():
                thread.join(timeout=5.0)

    def read(self, timeout: float | None = None) -> bytes:
        if not self.connected:
            raise DeviceConnectionError("BLE client is not connected")
        with self._io_lock:
            if self._mode == "read":
                try:
                    payload = self._submit(self._read_async(), self._config.read_timeout if timeout is None else timeout)
                except HardwareTimeoutError:
                    raise
                except Exception as exc:
                    raise ReadError(f"BLE read failed: {type(exc).__name__}: {exc}") from exc
                if len(payload) > self._config.max_message_bytes:
                    raise ReadError("BLE notification exceeds max_message_bytes")
                return payload
            try:
                payload = self._messages.get(timeout=self._config.read_timeout if timeout is None else timeout)
                if not self.connected:
                    raise DeviceConnectionError("BLE client disconnected")
                return payload
            except queue.Empty as exc:
                raise HardwareTimeoutError("BLE notification timed out") from exc


class BLEDevice(ProtocolDevice):
    protocol = ProtocolType.BLE

    def _make_transport(self) -> BLETransport:
        return BLETransport(self._config)


__all__ = ["BLEDevice", "BLETransport", "ble_dependency_status"]
