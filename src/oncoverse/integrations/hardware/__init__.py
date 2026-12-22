"""Universal read-only hardware and communication-protocol infrastructure.

Optional hardware packages are imported only when their adapter is used. The mock
and in-memory APIs are always available and never contact real devices.
"""

from __future__ import annotations

from . import protocols
from . import builtins as _builtins
from .base import BaseHardwareDevice
from .buffers import BoundedQueue, SampleBuffer
from .contracts import (
    DeviceCapabilities, DeviceConfiguration, DeviceInfo, DeviceState, DeviceStatus,
    DiscoveryFailure, DiscoveryResult, HardwareConfiguration, HardwareDevice, ProtocolType,
    Reading, ReadingQuality, Sample, Timestamp, normalize_protocol,
)
from .discovery import discover_configured, discover_serial
from .errors import (
    CommandDeniedError, CommandError, DeviceConnectionError, DeviceStateError,
    DiscoveryError, EmergencyStopError, HardwareConfigurationError,
    HardwareDependencyError, HardwareError, HardwareTimeoutError, ProtocolError, ReadError,
)
from .mock import InMemoryTransport, MockHardwareDevice, MockSensor
from .protocols import (
    BLEDevice, BLETransport, DelimitedSampleDecoder, HTTPDevice, HTTPTransport,
    JsonSampleDecoder, MQTTDevice, MQTTTransport, ProtocolDevice, RawSampleDecoder,
    SampleDecoder, SerialDevice, SerialTransport, TCPDevice, TCPTransport, Transport,
    UDPDevice, UDPTransport, WebSocketDevice, WebSocketTransport, decoder_from_config,
)
from .registry import (
    AdapterRegistration, DEVICE_ADAPTERS, DeviceAdapterRegistry, create_device, discover,
    register_device_adapter,
)
from .safety import (
    CommandAuditRecord, CommandInterface, CommandRequest, CommandResult, ConfirmationToken,
    RateLimiter,
)


def adapter_statuses() -> list[dict[str, object]]:
    return DEVICE_ADAPTERS.statuses()


def available_adapters() -> list[str]:
    return DEVICE_ADAPTERS.list_adapters(available_only=True)


__all__ = [
    "AdapterRegistration", "BLEDevice", "BLETransport", "BoundedQueue", "BaseHardwareDevice",
    "CommandAuditRecord", "CommandDeniedError", "CommandError", "CommandInterface",
    "CommandRequest", "CommandResult", "ConfirmationToken", "DEVICE_ADAPTERS",
    "DelimitedSampleDecoder", "DeviceAdapterRegistry", "DeviceCapabilities",
    "DeviceConfiguration", "DeviceConnectionError", "DeviceInfo", "DeviceState", "DeviceStateError",
    "DeviceStatus", "DiscoveryError", "DiscoveryFailure", "DiscoveryResult", "EmergencyStopError",
    "HardwareConfiguration", "HardwareConfigurationError", "HardwareDependencyError",
    "HardwareDevice", "HardwareError", "HardwareTimeoutError", "HTTPDevice", "HTTPTransport",
    "InMemoryTransport", "JsonSampleDecoder", "MQTTDevice", "MQTTTransport", "MockHardwareDevice",
    "MockSensor", "ProtocolDevice", "ProtocolError", "ProtocolType", "RateLimiter",
    "RawSampleDecoder", "ReadError", "Reading", "ReadingQuality", "Sample", "SampleBuffer",
    "SampleDecoder", "SerialDevice", "SerialTransport", "TCPDevice", "TCPTransport", "Timestamp",
    "Transport", "UDPDevice", "UDPTransport", "WebSocketDevice", "WebSocketTransport",
    "adapter_statuses", "available_adapters", "create_device", "decoder_from_config", "discover",
    "discover_configured", "discover_serial", "normalize_protocol", "protocols",
    "register_device_adapter",
]
