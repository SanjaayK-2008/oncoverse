"""Multi-device lifecycle and bounded acquisition management."""

from __future__ import annotations

from numbers import Integral
import os
import threading
from typing import Any, Iterator, Mapping

from .base import BaseBCIDevice, BCIEvent, DeviceInfo, StreamChunk
from .registry import DEVICE_REGISTRY, DeviceRegistry
from .stream import AcquisitionStream, StreamBuffer


class BCIManager:
    """Own device lifecycles without imposing any signal processing policy."""

    def __init__(
        self,
        registry: DeviceRegistry | None = None,
        *,
        max_buffer_samples: int = 1_000_000,
        max_buffer_chunks: int = 1024,
    ) -> None:
        if isinstance(max_buffer_samples, bool) or not isinstance(max_buffer_samples, Integral) or max_buffer_samples < 1:
            raise ValueError("max_buffer_samples must be a positive integer")
        if isinstance(max_buffer_chunks, bool) or not isinstance(max_buffer_chunks, Integral) or max_buffer_chunks < 1:
            raise ValueError("max_buffer_chunks must be a positive integer")
        self.registry = DEVICE_REGISTRY if registry is None else registry
        self.max_buffer_samples = int(max_buffer_samples)
        self.max_buffer_chunks = int(max_buffer_chunks)
        self._devices: dict[str, BaseBCIDevice] = {}
        self._buffers: dict[str, StreamBuffer] = {}
        self._streams: dict[str, AcquisitionStream] = {}
        self._lock = threading.RLock()

    @property
    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._devices)

    def add_device(self, name: str, device: BaseBCIDevice) -> BaseBCIDevice:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("device name must be a non-empty string")
        if not isinstance(device, BaseBCIDevice):
            raise TypeError("device must be a BaseBCIDevice")
        key = name.strip().lower()
        with self._lock:
            if key in self._devices:
                raise ValueError(f"device already managed: {name}")
            self._devices[key] = device
            self._buffers[key] = StreamBuffer(self.max_buffer_samples, self.max_buffer_chunks)
        return device

    def create_device(self, name: str, **kwargs: Any) -> BaseBCIDevice:
        return self.registry.create(name, **kwargs)

    def device(self, name: str) -> BaseBCIDevice:
        try:
            return self._devices[name.strip().lower()]
        except KeyError as exc:
            raise KeyError(f"unknown managed device {name!r}; available: {self.names}") from exc

    def connect(self, name: str, *, device: BaseBCIDevice | None = None, **kwargs: Any) -> DeviceInfo:
        key = name.strip().lower()
        with self._lock:
            if device is not None:
                target = self.add_device(key, device)
            elif key in self._devices:
                target = self._devices[key]
            else:
                target = self.add_device(key, self.registry.create(name, **kwargs))
            return target.connect()

    def disconnect(self, name: str) -> None:
        with self._lock:
            stream = self._streams.pop(name.strip().lower(), None)
            device = self.device(name)
        try:
            if stream is not None:
                stream.stop()
        finally:
            device.disconnect()

    def start(self, name: str) -> None:
        self.device(name).start()

    def stop(self, name: str) -> None:
        self.device(name).stop()

    def read(self, name: str, timeout: float | None = 1.0) -> StreamChunk | None:
        chunk = self.device(name).read(timeout=timeout)
        if chunk is not None:
            self._buffers[name.strip().lower()].append(chunk)
        return chunk

    def acquire(
        self,
        name: str,
        *,
        duration: float | None = None,
        max_samples: int | None = None,
        timeout: float | None = 1.0,
    ) -> Iterator[StreamChunk]:
        device = self.device(name)
        for chunk in device.acquire(duration=duration, max_samples=max_samples, timeout=timeout):
            self._buffers[name.strip().lower()].append(chunk)
            yield chunk

    def open_stream(
        self,
        name: str,
        *,
        max_samples: int | None = None,
        max_chunks: int | None = None,
        poll_interval: float = 0.2,
    ) -> AcquisitionStream:
        key = name.strip().lower()
        device = self.device(key)
        with self._lock:
            existing = self._streams.get(key)
            if existing is not None and existing.running:
                return existing
            buffer = self._buffers[key]
            stream = AcquisitionStream(
                device,
                max_samples=self.max_buffer_samples if max_samples is None else max_samples,
                max_chunks=self.max_buffer_chunks if max_chunks is None else max_chunks,
                poll_interval=poll_interval,
                on_chunk=buffer.append,
            )
            self._streams[key] = stream
        return stream.start()

    def buffer(self, name: str) -> StreamBuffer:
        key = name.strip().lower()
        if key not in self._buffers:
            raise KeyError(f"unknown managed device {name!r}")
        return self._buffers[key]

    def clear_buffer(self, name: str) -> None:
        self.buffer(name).clear()

    def marker(self, name: str, event: BCIEvent | None = None, **kwargs: Any) -> BCIEvent:
        return self.device(name).marker(event, **kwargs)

    def start_recording(self, name: str, path: str | os.PathLike[str] | None = None, *, metadata: Mapping[str, Any] | None = None) -> Any:
        return self.device(name).start_recording(path, metadata=metadata)

    def stop_recording(self, name: str) -> Any:
        return self.device(name).stop_recording()

    def save_recording(self, name: str, path: str | os.PathLike[str]) -> Any:
        return self.device(name).save_recording(path)

    def status(self) -> dict[str, dict[str, Any]]:
        return {name: device.status for name, device in self._devices.items()}

    def shutdown(self) -> None:
        with self._lock:
            streams = list(self._streams.values())
            self._streams.clear()
            devices = list(self._devices.values())
        for stream in streams:
            try:
                stream.stop()
            except Exception:
                pass
        for device in devices:
            try:
                device.close()
            except Exception:
                pass

    close = shutdown

    def __enter__(self) -> "BCIManager":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.shutdown()


__all__ = ["BCIManager"]
