from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
from numbers import Integral, Real
import time
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Sequence

from .errors import HardwareConfigurationError


class ProtocolType(str, Enum):
    SERIAL = "serial"
    WEBSOCKET = "websocket"
    TCP = "tcp"
    UDP = "udp"
    MQTT = "mqtt"
    HTTP = "http"
    BLE = "ble"
    MOCK = "mock"


class DeviceState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    STREAMING = "streaming"
    DISCONNECTING = "disconnecting"
    ERROR = "error"
    SAFE_STATE = "safe_state"


class ReadingQuality(str, Enum):
    VALID = "valid"
    UNCERTAIN = "uncertain"
    INVALID = "invalid"
    SYNTHETIC = "synthetic"


_PROTOCOL_ALIASES = {
    "usb": ProtocolType.SERIAL,
    "usb-serial": ProtocolType.SERIAL,
    "usb_serial": ProtocolType.SERIAL,
    "ws": ProtocolType.WEBSOCKET,
    "web-socket": ProtocolType.WEBSOCKET,
    "in-process": ProtocolType.MOCK,
    "memory": ProtocolType.MOCK,
}


def normalize_protocol(value: str | ProtocolType) -> ProtocolType:
    if isinstance(value, ProtocolType):
        return value
    if not isinstance(value, str) or not value.strip():
        raise HardwareConfigurationError("transport must be a non-empty protocol name")
    key = value.strip().lower()
    try:
        return ProtocolType(key)
    except ValueError as exc:
        try:
            return _PROTOCOL_ALIASES[key]
        except KeyError as alias_exc:
            supported = ", ".join(item.value for item in ProtocolType)
            raise HardwareConfigurationError(
                f"Unknown transport {value!r}; supported transports: {supported}"
            ) from alias_exc


def _mapping(value: Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise HardwareConfigurationError(f"{name} must be a mapping")
    return MappingProxyType(deepcopy(dict(value)))


def _non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HardwareConfigurationError(f"{name} must be a non-empty string")
    if any(ord(character) < 32 for character in value):
        raise HardwareConfigurationError(f"{name} must not contain control characters")
    return value.strip()


def _positive_number(value: Any, name: str, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise HardwareConfigurationError(f"{name} must be a positive finite number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise HardwareConfigurationError(f"{name} must be a positive finite number")
    if maximum is not None and number > maximum:
        raise HardwareConfigurationError(f"{name} must not exceed {maximum:g}")
    return number


def _positive_int(value: Any, name: str, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise HardwareConfigurationError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        raise HardwareConfigurationError(f"{name} must not exceed {maximum}")
    return value


@dataclass(frozen=True)
class Timestamp:
    """Wall-clock time with an optional monotonic acquisition timestamp."""

    wall_time: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    monotonic_ns: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.wall_time, datetime):
            raise HardwareConfigurationError("timestamp wall_time must be a datetime")
        if self.wall_time.tzinfo is None:
            object.__setattr__(self, "wall_time", self.wall_time.replace(tzinfo=timezone.utc))
        else:
            object.__setattr__(self, "wall_time", self.wall_time.astimezone(timezone.utc))
        if self.monotonic_ns is not None:
            if isinstance(self.monotonic_ns, bool) or not isinstance(self.monotonic_ns, int) or self.monotonic_ns < 0:
                raise HardwareConfigurationError("timestamp monotonic_ns must be a non-negative integer or None")

    @classmethod
    def now(cls) -> "Timestamp":
        return cls(monotonic_ns=time.monotonic_ns())

    def isoformat(self) -> str:
        return self.wall_time.isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {"wall_time": self.isoformat(), "monotonic_ns": self.monotonic_ns}


@dataclass(frozen=True)
class DeviceInfo:
    device_id: str
    name: str
    transport: ProtocolType
    address: str
    manufacturer: str | None = None
    model: str | None = None
    serial_number: str | None = None
    firmware_version: str | None = None
    synthetic: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "device_id", _non_empty(self.device_id, "device_id"))
        object.__setattr__(self, "name", _non_empty(self.name, "name"))
        object.__setattr__(self, "transport", normalize_protocol(self.transport))
        object.__setattr__(self, "address", _non_empty(self.address, "address"))
        for name in ("manufacturer", "model", "serial_number", "firmware_version"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _non_empty(value, name))
        if not isinstance(self.synthetic, bool):
            raise HardwareConfigurationError("synthetic must be a boolean")
        object.__setattr__(self, "metadata", _mapping(self.metadata, "metadata"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "transport": self.transport.value,
            "address": self.address,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "serial_number": self.serial_number,
            "firmware_version": self.firmware_version,
            "synthetic": self.synthetic,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DeviceCapabilities:
    readable: bool = True
    streamable: bool = False
    discoverable: bool = False
    supports_commands: bool = False
    operations: tuple[str, ...] = ("read",)
    command_operations: tuple[str, ...] = ()
    channels: tuple[str, ...] = ()
    max_sample_rate_hz: float | None = None
    max_message_bytes: int = 65536

    def __post_init__(self) -> None:
        for name in ("readable", "streamable", "discoverable", "supports_commands"):
            if not isinstance(getattr(self, name), bool):
                raise HardwareConfigurationError(f"{name} must be a boolean")
        operations = tuple(dict.fromkeys(_non_empty(item, "operation") for item in self.operations))
        command_operations = tuple(
            dict.fromkeys(_non_empty(item, "command_operation") for item in self.command_operations)
        )
        channels = tuple(dict.fromkeys(_non_empty(item, "channel") for item in self.channels))
        if self.readable and "read" not in operations:
            operations = ("read", *operations)
        if self.streamable and "stream" not in operations:
            operations = (*operations, "stream")
        if not self.supports_commands and command_operations:
            raise HardwareConfigurationError("command_operations require supports_commands=True")
        if "command" in operations and not self.supports_commands:
            raise HardwareConfigurationError("the command operation requires supports_commands=True")
        if self.max_sample_rate_hz is not None:
            object.__setattr__(self, "max_sample_rate_hz", _positive_number(
                self.max_sample_rate_hz, "max_sample_rate_hz"
            ))
        object.__setattr__(self, "operations", operations)
        object.__setattr__(self, "command_operations", command_operations)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "max_message_bytes", _positive_int(
            self.max_message_bytes, "max_message_bytes", maximum=16 * 1024 * 1024
        ))

    @property
    def supported_operations(self) -> tuple[str, ...]:
        if self.supports_commands:
            return tuple(dict.fromkeys((*self.operations, *self.command_operations)))
        return self.operations

    def supports(self, operation: str) -> bool:
        return operation in self.supported_operations

    def to_dict(self) -> dict[str, Any]:
        return {
            "readable": self.readable,
            "streamable": self.streamable,
            "discoverable": self.discoverable,
            "supports_commands": self.supports_commands,
            "operations": list(self.operations),
            "command_operations": list(self.command_operations),
            "channels": list(self.channels),
            "max_sample_rate_hz": self.max_sample_rate_hz,
            "max_message_bytes": self.max_message_bytes,
        }


@dataclass(frozen=True)
class DeviceStatus:
    state: DeviceState = DeviceState.DISCONNECTED
    connected: bool = False
    streaming: bool = False
    healthy: bool = True
    synthetic: bool = False
    supported_operations: tuple[str, ...] = ("read",)
    last_seen: Timestamp | None = None
    last_error: str | None = None
    message: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "state", DeviceState(self.state))
        for name in ("connected", "streaming", "healthy", "synthetic"):
            if not isinstance(getattr(self, name), bool):
                raise HardwareConfigurationError(f"{name} must be a boolean")
        operations = tuple(dict.fromkeys(_non_empty(item, "supported operation") for item in self.supported_operations))
        object.__setattr__(self, "supported_operations", operations)
        if self.last_seen is not None and not isinstance(self.last_seen, Timestamp):
            raise HardwareConfigurationError("last_seen must be a Timestamp or None")
        if self.last_error is not None and not isinstance(self.last_error, str):
            raise HardwareConfigurationError("last_error must be a string or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "connected": self.connected,
            "streaming": self.streaming,
            "healthy": self.healthy,
            "synthetic": self.synthetic,
            "supported_operations": list(self.supported_operations),
            "last_seen": self.last_seen.to_dict() if self.last_seen else None,
            "last_error": self.last_error,
            "message": self.message,
        }


@dataclass(frozen=True)
class HardwareConfiguration:
    transport: ProtocolType
    endpoint: str
    device_id: str | None = None
    timeout: float = 2.0
    read_timeout: float = 1.0
    buffer_size: int = 1024
    max_message_bytes: int = 65536
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "transport", normalize_protocol(self.transport))
        object.__setattr__(self, "endpoint", _non_empty(self.endpoint, "endpoint"))
        if self.device_id is not None:
            object.__setattr__(self, "device_id", _non_empty(self.device_id, "device_id"))
        object.__setattr__(self, "timeout", _positive_number(self.timeout, "timeout", maximum=300.0))
        object.__setattr__(self, "read_timeout", _positive_number(
            self.read_timeout, "read_timeout", maximum=60.0
        ))
        object.__setattr__(self, "buffer_size", _positive_int(
            self.buffer_size, "buffer_size", maximum=1_000_000
        ))
        object.__setattr__(self, "max_message_bytes", _positive_int(
            self.max_message_bytes, "max_message_bytes", maximum=16 * 1024 * 1024
        ))
        object.__setattr__(self, "options", _mapping(self.options, "options"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "transport": self.transport.value,
            "endpoint": self.endpoint,
            "device_id": self.device_id,
            "timeout": self.timeout,
            "read_timeout": self.read_timeout,
            "buffer_size": self.buffer_size,
            "max_message_bytes": self.max_message_bytes,
            "options": dict(self.options),
        }


DeviceConfiguration = HardwareConfiguration


@dataclass(frozen=True)
class Reading:
    name: str
    value: str | int | float | bool | None
    unit: str | None = None
    quality: ReadingQuality = ReadingQuality.VALID
    timestamp: Timestamp | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _non_empty(self.name, "reading name"))
        if self.unit is not None:
            object.__setattr__(self, "unit", _non_empty(self.unit, "reading unit"))
        if self.value is not None and not isinstance(self.value, (str, bool, Real)):
            raise HardwareConfigurationError("reading value must be a scalar number, string, boolean, or None")
        if isinstance(self.value, Real) and not isinstance(self.value, bool):
            if not math.isfinite(float(self.value)):
                raise HardwareConfigurationError("reading value must be finite")
            normalized = int(self.value) if isinstance(self.value, Integral) else float(self.value)
            object.__setattr__(self, "value", normalized)
        object.__setattr__(self, "quality", ReadingQuality(self.quality))
        if self.timestamp is not None and not isinstance(self.timestamp, Timestamp):
            raise HardwareConfigurationError("reading timestamp must be a Timestamp or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "quality": self.quality.value,
            "timestamp": self.timestamp.to_dict() if self.timestamp else None,
        }


@dataclass(frozen=True)
class Sample:
    device_id: str
    timestamp: Timestamp
    readings: tuple[Reading, ...]
    sequence: int = 0
    raw: bytes | None = None
    synthetic: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "device_id", _non_empty(self.device_id, "sample device_id"))
        if not isinstance(self.timestamp, Timestamp):
            raise HardwareConfigurationError("sample timestamp must be a Timestamp")
        if isinstance(self.readings, (str, bytes)) or not isinstance(self.readings, Sequence):
            raise HardwareConfigurationError("sample readings must be a sequence")
        readings = tuple(self.readings)
        if not readings or any(not isinstance(item, Reading) for item in readings):
            raise HardwareConfigurationError("sample readings must contain at least one Reading")
        names = [item.name for item in readings]
        if len(names) != len(set(names)):
            raise HardwareConfigurationError("sample reading names must be unique")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise HardwareConfigurationError("sample sequence must be a non-negative integer")
        if self.raw is not None and not isinstance(self.raw, bytes):
            raise HardwareConfigurationError("sample raw payload must be bytes or None")
        if not isinstance(self.synthetic, bool):
            raise HardwareConfigurationError("sample synthetic must be a boolean")
        object.__setattr__(self, "readings", readings)
        object.__setattr__(self, "metadata", _mapping(self.metadata, "sample metadata"))

    def reading(self, name: str) -> Reading:
        for item in self.readings:
            if item.name == name:
                return item
        raise KeyError(f"Unknown reading {name!r} for device {self.device_id!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "timestamp": self.timestamp.to_dict(),
            "readings": [item.to_dict() for item in self.readings],
            "sequence": self.sequence,
            "raw": self.raw.hex() if self.raw is not None else None,
            "synthetic": self.synthetic,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DiscoveryFailure:
    transport: ProtocolType
    endpoint: str
    error_type: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "transport": self.transport.value,
            "endpoint": self.endpoint,
            "error_type": self.error_type,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DiscoveryResult:
    devices: tuple[DeviceInfo, ...] = ()
    failures: tuple[DiscoveryFailure, ...] = ()

    def __post_init__(self) -> None:
        if any(not isinstance(item, DeviceInfo) for item in self.devices):
            raise HardwareConfigurationError("discovery devices must contain DeviceInfo values")
        if any(not isinstance(item, DiscoveryFailure) for item in self.failures):
            raise HardwareConfigurationError("discovery failures must contain DiscoveryFailure values")
        object.__setattr__(self, "devices", tuple(self.devices))
        object.__setattr__(self, "failures", tuple(self.failures))

    def merge(self, other: "DiscoveryResult") -> "DiscoveryResult":
        devices = {item.device_id: item for item in (*self.devices, *other.devices)}
        return DiscoveryResult(tuple(devices.values()), (*self.failures, *other.failures))

    def to_dict(self) -> dict[str, Any]:
        return {
            "devices": [item.to_dict() for item in self.devices],
            "failures": [item.to_dict() for item in self.failures],
        }


class HardwareDevice(ABC):
    """Brand-independent, read-only device contract.

    Implementations must not expose actuator operations through this interface.
    Physical commands require the separate :class:`hardware.safety.CommandInterface`.
    """

    @property
    @abstractmethod
    def info(self) -> DeviceInfo:
        ...

    @property
    @abstractmethod
    def capabilities(self) -> DeviceCapabilities:
        ...

    @property
    @abstractmethod
    def status(self) -> DeviceStatus:
        ...

    @property
    def configuration(self) -> HardwareConfiguration | None:
        return None

    @property
    def device_id(self) -> str:
        return self.info.device_id

    @property
    def connected(self) -> bool:
        return self.status.connected

    @abstractmethod
    def connect(self, timeout: float | None = None) -> DeviceInfo:
        ...

    @abstractmethod
    def disconnect(self) -> None:
        ...

    @abstractmethod
    def read(self, *, timeout: float | None = None) -> Sample:
        ...

    @abstractmethod
    def stream(
        self,
        *,
        timeout: float | None = None,
        interval: float = 0.0,
        max_samples: int | None = None,
        stop_event: Any | None = None,
    ) -> Iterator[Sample]:
        ...

    def supported_operations(self) -> tuple[str, ...]:
        return self.capabilities.supported_operations

    def configure(self, configuration: HardwareConfiguration) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support runtime reconfiguration")

    @classmethod
    def discover(
        cls,
        configurations: Sequence[HardwareConfiguration] = (),
        *,
        timeout: float | None = None,
    ) -> DiscoveryResult:
        raise NotImplementedError(f"{cls.__name__} does not implement discovery")

    def __enter__(self) -> "HardwareDevice":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.disconnect()


__all__ = [
    "DeviceCapabilities", "DeviceConfiguration", "DeviceInfo", "DeviceState",
    "DeviceStatus", "DiscoveryFailure", "DiscoveryResult", "HardwareConfiguration",
    "HardwareDevice", "ProtocolType", "Reading", "ReadingQuality", "Sample", "Timestamp",
    "normalize_protocol",
]
