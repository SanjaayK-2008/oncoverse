from __future__ import annotations

from ...core.exceptions import ConfigurationError, DependencyError, OncoVerseError


class HardwareError(OncoVerseError):
    """Base class for hardware integration failures."""


class HardwareConfigurationError(HardwareError, ConfigurationError):
    """A transport or device configuration is invalid."""


class HardwareDependencyError(HardwareError, DependencyError):
    """An optional hardware dependency is unavailable or cannot be imported."""

    def __init__(self, package: str, purpose: str):
        self.package = package
        self.purpose = purpose
        super().__init__(
            f"Optional dependency {package!r} is required for {purpose}. "
            f"Install {package!r} to enable this hardware integration."
        )


class DeviceStateError(HardwareError):
    """An operation is not valid in the device's current state."""


class DeviceConnectionError(HardwareError, ConnectionError):
    """A device could not be connected, closed, or reached."""


class HardwareTimeoutError(HardwareError, TimeoutError):
    """A bounded hardware operation exceeded its deadline."""


class ProtocolError(HardwareError):
    """A payload, framing, or transport response is invalid."""


class ReadError(HardwareError):
    """A sample could not be acquired."""


class DiscoveryError(HardwareError):
    """A discovery operation could not be completed safely."""


class CommandError(HardwareError):
    """A confirmed command failed."""


class CommandDeniedError(CommandError):
    """A command was rejected before any actuator operation ran."""


class EmergencyStopError(CommandError):
    """A command timed out or failed and the safe-state procedure was invoked."""


__all__ = [
    "CommandDeniedError", "CommandError", "DeviceConnectionError", "DeviceStateError",
    "DiscoveryError", "EmergencyStopError", "HardwareConfigurationError",
    "HardwareDependencyError", "HardwareError", "HardwareTimeoutError", "ProtocolError",
    "ReadError",
]
