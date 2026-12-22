from __future__ import annotations

from abc import abstractmethod
import logging
import math
import threading
import time
from typing import Any, Iterator

from .buffers import SampleBuffer
from .contracts import (
    DeviceCapabilities, DeviceInfo, DeviceState, DeviceStatus, HardwareConfiguration,
    HardwareDevice, Sample, Timestamp,
)
from .errors import (
    DeviceConnectionError, DeviceStateError, HardwareConfigurationError, HardwareError,
    HardwareTimeoutError,
)


logger = logging.getLogger(__name__)


def _optional_timeout(value: float | None, name: str = "timeout") -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise HardwareConfigurationError(f"{name} must be a positive finite number or None")
    return float(value)


class BaseHardwareDevice(HardwareDevice):
    """Shared lifecycle, status, streaming, and bounded-buffer behavior."""

    def __init__(
        self,
        *,
        info: DeviceInfo,
        capabilities: DeviceCapabilities,
        buffer_size: int = 1024,
        synthetic: bool = False,
        configuration: HardwareConfiguration | None = None,
    ):
        if not isinstance(info, DeviceInfo) or not isinstance(capabilities, DeviceCapabilities):
            raise TypeError("info and capabilities must be dataclass instances")
        if not isinstance(synthetic, bool):
            raise HardwareConfigurationError("synthetic must be a boolean")
        self._info = info
        self._capabilities = capabilities
        self._configuration = configuration
        self._synthetic = synthetic
        self._buffer = SampleBuffer(buffer_size)
        self._status_lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._state = DeviceState.DISCONNECTED
        self._last_seen: Timestamp | None = None
        self._last_error: str | None = None
        self._message = "Not connected"
        self._streaming_count = 0

    @property
    def info(self) -> DeviceInfo:
        return self._info

    @property
    def capabilities(self) -> DeviceCapabilities:
        return self._capabilities

    @property
    def configuration(self) -> HardwareConfiguration | None:
        return self._configuration

    @property
    def status(self) -> DeviceStatus:
        with self._status_lock:
            connected = self._state in {DeviceState.CONNECTED, DeviceState.STREAMING}
            return DeviceStatus(
                state=self._state,
                connected=connected,
                streaming=self._streaming_count > 0,
                healthy=self._last_error is None,
                synthetic=self._synthetic,
                supported_operations=self.capabilities.supported_operations,
                last_seen=self._last_seen,
                last_error=self._last_error,
                message=self._message,
            )

    @property
    def sample_buffer(self) -> SampleBuffer:
        return self._buffer

    def supported_operations(self) -> tuple[str, ...]:
        return self.capabilities.supported_operations

    def connect(self, timeout: float | None = None) -> DeviceInfo:
        timeout_value = _optional_timeout(timeout)
        with self._lifecycle_lock:
            with self._status_lock:
                if self._state in {DeviceState.CONNECTED, DeviceState.STREAMING}:
                    return self._info
                if self._state in {DeviceState.CONNECTING, DeviceState.DISCONNECTING}:
                    raise DeviceStateError(f"Cannot connect while device is {self._state.value}")
                self._state = DeviceState.CONNECTING
                self._message = "Connecting"
            try:
                self._open(timeout_value)
            except HardwareError as exc:
                self._close_after_failed_connect()
                self._record_error(exc)
                raise
            except Exception as exc:
                self._close_after_failed_connect()
                wrapped = DeviceConnectionError(
                    f"{type(self).__name__} connection failed: {type(exc).__name__}: {exc}"
                )
                self._record_error(wrapped)
                raise wrapped from exc
            with self._status_lock:
                self._state = DeviceState.CONNECTED
                self._last_error = None
                self._last_seen = Timestamp.now()
                self._message = "Connected"
            return self._info

    def disconnect(self) -> None:
        with self._lifecycle_lock:
            with self._status_lock:
                if self._state == DeviceState.DISCONNECTED:
                    self._message = "Disconnected"
                    return
                self._state = DeviceState.DISCONNECTING
                self._message = "Disconnecting"
            try:
                self._close()
            except Exception as exc:
                logger.warning("%s close failed: %s", type(self).__name__, exc)
                self._record_error(DeviceConnectionError(f"Close failed: {type(exc).__name__}: {exc}"))
            finally:
                with self._status_lock:
                    self._state = DeviceState.DISCONNECTED
                    self._message = "Disconnected"

    def read(self, *, timeout: float | None = None) -> Sample:
        raise NotImplementedError

    def stream(
        self,
        *,
        timeout: float | None = None,
        interval: float = 0.0,
        max_samples: int | None = None,
        stop_event: Any | None = None,
    ) -> Iterator[Sample]:
        timeout_value = _optional_timeout(timeout)
        if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval < 0:
            raise HardwareConfigurationError("interval must be a non-negative finite number")
        if max_samples is not None and (
            isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1
        ):
            raise HardwareConfigurationError("max_samples must be a positive integer or None")
        with self._status_lock:
            if not self.status.connected:
                raise DeviceStateError("Device must be connected before streaming")
            self._streaming_count += 1
            self._state = DeviceState.STREAMING
            self._message = "Streaming"
        deadline = time.monotonic() + timeout_value if timeout_value is not None else None
        produced = 0
        try:
            while max_samples is None or produced < max_samples:
                if stop_event is not None and stop_event.is_set():
                    break
                with self._status_lock:
                    if not self.status.connected:
                        break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                wait = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    sample = self.read(timeout=wait)
                except HardwareTimeoutError:
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    continue
                except DeviceStateError:
                    with self._status_lock:
                        if not self.status.connected:
                            break
                    raise
                yield sample
                produced += 1
                if interval:
                    sleep_for = interval
                    if deadline is not None:
                        sleep_for = min(sleep_for, max(0.0, deadline - time.monotonic()))
                    if sleep_for:
                        time.sleep(sleep_for)
        finally:
            with self._status_lock:
                self._streaming_count = max(0, self._streaming_count - 1)
                if self._streaming_count == 0 and self._state == DeviceState.STREAMING:
                    self._state = DeviceState.CONNECTED if self._last_error is None else DeviceState.ERROR
                    self._message = "Connected" if self._state == DeviceState.CONNECTED else "Stream stopped after an error"

    def _record_sample(self, sample: Sample) -> Sample:
        if not isinstance(sample, Sample):
            raise TypeError("sample must be a Sample")
        if sample.device_id != self.info.device_id:
            raise ValueError("sample device_id does not match the device")
        self._buffer.append(sample)
        with self._status_lock:
            self._last_seen = sample.timestamp
        return sample

    def _note_error(self, error: BaseException) -> None:
        with self._status_lock:
            self._last_error = f"{type(error).__name__}: {error}"
            self._message = "Hardware operation error"

    def _record_error(self, error: BaseException) -> None:
        with self._status_lock:
            self._last_error = f"{type(error).__name__}: {error}"
            self._state = DeviceState.ERROR
            self._message = "Hardware error"

    def _clear_error(self) -> None:
        with self._status_lock:
            self._last_error = None
            if self._state == DeviceState.ERROR:
                self._state = DeviceState.CONNECTED

    def _close_after_failed_connect(self) -> None:
        try:
            self._close()
        except Exception as exc:
            logger.warning("%s cleanup after failed connect failed: %s", type(self).__name__, exc)

    @abstractmethod
    def _open(self, timeout: float | None) -> None:
        ...

    @abstractmethod
    def _close(self) -> None:
        ...


__all__ = ["BaseHardwareDevice"]
