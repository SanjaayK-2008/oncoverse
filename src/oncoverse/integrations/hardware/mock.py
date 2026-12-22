from __future__ import annotations

from copy import deepcopy
import math
import queue
import threading
import time
from typing import Any, Iterator, Mapping, Sequence

from .base import BaseHardwareDevice
from .buffers import BoundedQueue
from .contracts import (
    DeviceCapabilities, DeviceInfo, DeviceState, DiscoveryFailure, DiscoveryResult,
    HardwareConfiguration, ProtocolType, Reading, ReadingQuality, Sample, Timestamp,
)
from .errors import (
    DeviceStateError, HardwareConfigurationError, HardwareTimeoutError, ReadError,
)
from .protocols.base import Transport


class MockHardwareDevice(BaseHardwareDevice):
    """Deterministic synthetic device with no operating-system or network I/O."""

    def __init__(
        self,
        readings: Any = None,
        *,
        device_id: str | None = None,
        name: str | None = None,
        channels: Sequence[str] | None = None,
        units: Mapping[str, str] | None = None,
        interval: float = 0.0,
        error_schedule: Sequence[Any] = (),
        auto_disconnect_after: int | None = None,
        auto_reconnect: bool = False,
        reconnect_delay: float = 0.0,
        buffer_size: int | None = None,
        configuration: HardwareConfiguration | None = None,
        capabilities: DeviceCapabilities | None = None,
    ):
        if configuration is None:
            identifier = device_id or "mock-device"
            configuration = HardwareConfiguration(
                transport=ProtocolType.MOCK,
                endpoint=f"in-process://{identifier}",
                device_id=identifier,
                buffer_size=1024 if buffer_size is None else buffer_size,
            )
        if configuration.transport != ProtocolType.MOCK:
            raise HardwareConfigurationError("MockHardwareDevice requires mock transport configuration")
        identifier = device_id or configuration.device_id or "mock-device"
        if configuration.device_id is not None and identifier != configuration.device_id:
            raise HardwareConfigurationError("device_id must match configuration.device_id")
        if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval < 0:
            raise HardwareConfigurationError("interval must be a non-negative finite number")
        if isinstance(reconnect_delay, bool) or not isinstance(reconnect_delay, (int, float)) or not math.isfinite(reconnect_delay) or reconnect_delay < 0 or reconnect_delay > 60:
            raise HardwareConfigurationError("reconnect_delay must be between 0 and 60 seconds")
        if not isinstance(auto_reconnect, bool):
            raise HardwareConfigurationError("auto_reconnect must be a boolean")
        if auto_disconnect_after is not None and (
            isinstance(auto_disconnect_after, bool) or not isinstance(auto_disconnect_after, int) or auto_disconnect_after < 1
        ):
            raise HardwareConfigurationError("auto_disconnect_after must be a positive integer or None")
        if units is not None and not isinstance(units, Mapping):
            raise HardwareConfigurationError("units must be a mapping")
        if isinstance(error_schedule, (str, bytes)) or not isinstance(error_schedule, Sequence):
            raise HardwareConfigurationError("error_schedule must be a sequence")
        self._units = dict(units or {})
        self._channels = self._normalize_channels(channels, readings)
        if capabilities is None:
            capabilities = DeviceCapabilities(
                readable=True, streamable=True, channels=self._channels,
                max_message_bytes=configuration.max_message_bytes,
            )
        elif capabilities.supports_commands:
            raise HardwareConfigurationError("MockHardwareDevice is read-only and has no command executor")
        info = DeviceInfo(
            device_id=identifier,
            name=name or f"Synthetic {identifier}",
            transport=ProtocolType.MOCK,
            address=configuration.endpoint,
            synthetic=True,
            metadata={"synthetic": True, "implementation": "in-process"},
        )
        self._readings = deepcopy(readings) if not callable(readings) else readings
        self._interval = float(interval)
        self._error_schedule = tuple(error_schedule or ())
        self._auto_disconnect_after = auto_disconnect_after
        self._auto_reconnect = auto_reconnect
        self._reconnect_delay = float(reconnect_delay)
        self._read_lock = threading.RLock()
        self._read_index = 0
        self._schedule_index = 0
        self._sequence = 0
        self._reads_since_connect = 0
        self._connection_count = 0
        self._disconnection_count = 0
        super().__init__(
            info=info,
            capabilities=capabilities,
            buffer_size=configuration.buffer_size if buffer_size is None else buffer_size,
            synthetic=True,
            configuration=configuration,
        )

    @staticmethod
    def _normalize_channels(channels: Sequence[str] | None, readings: Any) -> tuple[str, ...]:
        if channels is None:
            if isinstance(readings, Mapping) and readings:
                channels = tuple(readings)
            elif isinstance(readings, (list, tuple)) and readings and isinstance(readings[0], Mapping):
                channels = tuple(readings[0])
            else:
                channels = ("value",)
        if isinstance(channels, (str, bytes)) or not isinstance(channels, Sequence) or not channels:
            raise HardwareConfigurationError("channels must be a non-empty sequence")
        normalized = tuple(channels)
        if any(not isinstance(item, str) or not item.strip() for item in normalized):
            raise HardwareConfigurationError("channel names must be non-empty strings")
        if len(set(normalized)) != len(normalized):
            raise HardwareConfigurationError("channel names must be unique")
        return normalized

    @classmethod
    def discover(
        cls, configurations: Sequence[HardwareConfiguration] = (), *, timeout: float | None = None
    ) -> DiscoveryResult:
        return DiscoveryResult(failures=(DiscoveryFailure(
            ProtocolType.MOCK, "<in-process>", "DiscoveryError",
            "Synthetic mock devices must be explicitly instantiated; discovery is disabled",
        ),))

    @property
    def connection_count(self) -> int:
        return self._connection_count

    @property
    def disconnection_count(self) -> int:
        return self._disconnection_count

    def _open(self, timeout: float | None) -> None:
        self._connection_count += 1
        self._reads_since_connect = 0
        with self._status_lock:
            self._message = "Synthetic mock connected"

    def _close(self) -> None:
        self._disconnection_count += 1

    def set_readings(self, readings: Any) -> None:
        with self._read_lock:
            self._readings = deepcopy(readings) if not callable(readings) else readings
            self._read_index = 0

    def set_error_schedule(self, errors: Sequence[Any]) -> None:
        with self._read_lock:
            self._error_schedule = tuple(errors)
            self._schedule_index = 0

    def simulate_disconnect(self) -> None:
        self.disconnect()

    def reconnect(self, timeout: float | None = None) -> DeviceInfo:
        self.disconnect()
        if self._reconnect_delay:
            time.sleep(self._reconnect_delay)
        return self.connect(timeout=timeout)

    def _next_raw_reading(self) -> Any:
        readings = self._readings
        if readings is None:
            return 0.0
        if callable(readings):
            return readings(self._read_index)
        if isinstance(readings, Mapping):
            return readings
        if isinstance(readings, (str, bytes)) or not isinstance(readings, Sequence):
            return readings
        if not readings:
            raise ReadError("Mock reading sequence is empty")
        return readings[self._read_index % len(readings)]

    def _next_error(self) -> BaseException | None:
        if not self._error_schedule:
            return None
        event = self._error_schedule[self._schedule_index % len(self._error_schedule)]
        self._schedule_index += 1
        if event is None or event is False:
            return None
        if isinstance(event, BaseException):
            return event
        if isinstance(event, type) and issubclass(event, BaseException):
            return event("Scheduled mock error")
        if isinstance(event, str):
            return ReadError(event)
        raise ReadError(f"Unsupported mock error schedule value: {type(event).__name__}")

    def _sample_readings(self, raw: Any, timestamp: Timestamp) -> tuple[Reading, ...]:
        if isinstance(raw, Mapping):
            missing = [channel for channel in self._channels if channel not in raw]
            if missing:
                raise ReadError(f"Mock reading is missing channels: {missing}")
            source: list[tuple[str, Any]] = [(channel, raw[channel]) for channel in self._channels]
        elif len(self._channels) == 1:
            source = [(self._channels[0], raw)]
        elif isinstance(raw, (list, tuple)) and len(raw) == len(self._channels):
            source = list(zip(self._channels, raw))
        else:
            raise ReadError("Mock reading vector does not match configured channels")
        readings: list[Reading] = []
        for channel, specification in source:
            unit = self._units.get(channel)
            quality = ReadingQuality.SYNTHETIC
            if isinstance(specification, Mapping):
                if "value" not in specification:
                    raise ReadError(f"Mock reading {channel!r} is missing value")
                value = specification["value"]
                unit = specification.get("unit", unit)
                quality = ReadingQuality(specification.get("quality", quality))
            else:
                value = specification
            try:
                readings.append(Reading(channel, value, unit=unit, quality=quality, timestamp=timestamp))
            except (TypeError, ValueError, HardwareConfigurationError) as exc:
                raise ReadError(f"Invalid mock reading {channel!r}: {exc}") from exc
        return tuple(readings)

    def read(self, *, timeout: float | None = None) -> Sample:
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0
        ):
            raise HardwareConfigurationError("timeout must be a positive finite number or None")
        with self._read_lock:
            if not self.status.connected:
                raise DeviceStateError("Synthetic mock device is disconnected")
            error = self._next_error()
            if error is not None:
                with self._status_lock:
                    self._last_error = f"{type(error).__name__}: {error}"
                    self._message = "Scheduled synthetic read error"
                raise error
            timestamp = Timestamp.now()
            try:
                raw = self._next_raw_reading()
                readings = self._sample_readings(raw, timestamp)
            except HardwareError:
                raise
            except Exception as exc:
                raise ReadError(f"Mock read failed: {type(exc).__name__}: {exc}") from exc
            sample = Sample(
                device_id=self.device_id,
                timestamp=timestamp,
                readings=readings,
                sequence=self._sequence,
                synthetic=True,
                metadata={"synthetic": True},
            )
            self._sequence += 1
            self._read_index += 1
            self._reads_since_connect += 1
            self._clear_error()
            self._record_sample(sample)
            if self._auto_disconnect_after is not None and self._reads_since_connect >= self._auto_disconnect_after:
                self.disconnect()
            return sample

    def stream(
        self,
        *,
        timeout: float | None = None,
        interval: float | None = None,
        max_samples: int | None = None,
        stop_event: Any | None = None,
    ) -> Iterator[Sample]:
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0
        ):
            raise HardwareConfigurationError("timeout must be a positive finite number or None")
        wait_interval = self._interval if interval is None else interval
        if isinstance(wait_interval, bool) or not isinstance(wait_interval, (int, float)) or not math.isfinite(wait_interval) or wait_interval < 0:
            raise HardwareConfigurationError("interval must be a non-negative finite number")
        if max_samples is not None and (
            isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1
        ):
            raise HardwareConfigurationError("max_samples must be a positive integer or None")
        if not self.connected and not self._auto_reconnect:
            raise DeviceStateError("Synthetic mock device is disconnected")
        deadline = time.monotonic() + timeout if timeout is not None else None
        produced = 0
        with self._status_lock:
            self._streaming_count += 1
            if self.connected:
                self._state = DeviceState.STREAMING
                self._message = "Streaming synthetic samples"
        try:
            while max_samples is None or produced < max_samples:
                if stop_event is not None and stop_event.is_set():
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if not self.connected:
                    if not self._auto_reconnect:
                        break
                    delay = self._reconnect_delay
                    if deadline is not None:
                        delay = min(delay, max(0.0, deadline - time.monotonic()))
                    if stop_event is not None:
                        if stop_event.wait(delay):
                            break
                    elif delay:
                        time.sleep(delay)
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    self.connect(timeout=self.configuration.timeout if self.configuration else None)
                sample = self.read()
                yield sample
                produced += 1
                if wait_interval:
                    sleep_for = wait_interval
                    if deadline is not None:
                        sleep_for = min(sleep_for, max(0.0, deadline - time.monotonic()))
                    if stop_event is not None:
                        if stop_event.wait(sleep_for):
                            break
                    elif sleep_for:
                        time.sleep(sleep_for)
        finally:
            with self._status_lock:
                self._streaming_count = max(0, self._streaming_count - 1)
                if self._streaming_count == 0:
                    if self.connected:
                        self._state = DeviceState.CONNECTED
                        self._message = "Synthetic mock connected"
                    else:
                        self._message = "Synthetic mock disconnected"


class MockSensor(MockHardwareDevice):
    """Convenience sensor with named channels and configurable synthetic values."""

    def __init__(
        self,
        readings: Any = None,
        *,
        channels: Sequence[str] = ("value",),
        units: Mapping[str, str] | None = None,
        **kwargs: Any,
    ):
        super().__init__(readings, channels=channels, units=units, **kwargs)


class InMemoryTransport(Transport):
    """Bounded local transport used to exercise ProtocolDevice without network I/O."""

    def __init__(self, *, protocol: ProtocolType = ProtocolType.MOCK, maxsize: int = 32):
        self._protocol = protocol
        self._connected = False
        self._messages: BoundedQueue[bytes] = BoundedQueue(maxsize)
        self._lock = threading.RLock()

    @property
    def protocol(self) -> ProtocolType:
        return self._protocol

    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self, timeout: float | None = None) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def feed(self, payload: bytes) -> bool:
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        return self._messages.put(payload)

    def read(self, timeout: float | None = None) -> bytes:
        if not self._connected:
            raise DeviceStateError("In-memory transport is disconnected")
        try:
            return self._messages.get(timeout=timeout)
        except queue.Empty as exc:
            raise HardwareTimeoutError("In-memory transport has no sample") from exc

    def clear(self) -> None:
        self._messages.clear()


__all__ = ["InMemoryTransport", "MockHardwareDevice", "MockSensor"]
