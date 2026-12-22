from __future__ import annotations

from dataclasses import replace
import time
from typing import Any, Sequence

from .contracts import (
    DeviceInfo, DiscoveryFailure, DiscoveryResult, HardwareConfiguration, HardwareDevice,
    ProtocolType, Sample,
)
from .errors import DiscoveryError, HardwareError, HardwareTimeoutError
from .protocols.config import as_configuration, positive_float, redact_endpoint
from .protocols.serial import SerialDevice, enumerate_serial_devices


MAX_DISCOVERY_ENDPOINTS = 256


def _failure(configuration: HardwareConfiguration, error: BaseException) -> DiscoveryFailure:
    endpoint = redact_endpoint(configuration.endpoint)
    detail = str(error).replace(configuration.endpoint, endpoint)
    return DiscoveryFailure(configuration.transport, endpoint, type(error).__name__, detail)


def discover_configured(
    device_type: type[HardwareDevice],
    configurations: Sequence[HardwareConfiguration],
    *,
    timeout: float | None = None,
    decoder: Any | None = None,
) -> DiscoveryResult:
    """Probe only explicitly supplied endpoints, requiring a real decoded sample."""
    protocol = getattr(device_type, "protocol", ProtocolType.MOCK)
    if not configurations:
        return DiscoveryResult(failures=(DiscoveryFailure(
            protocol, "<none>", "ConfigurationError",
            "Explicit configured endpoints are required; network scanning is disabled.",
        ),))
    total_timeout = positive_float(30.0 if timeout is None else timeout, "discovery timeout", maximum=3600.0)
    deadline = time.monotonic() + total_timeout
    devices: list[DeviceInfo] = []
    failures: list[DiscoveryFailure] = []
    for raw_configuration in configurations[:MAX_DISCOVERY_ENDPOINTS]:
        try:
            configuration = as_configuration(raw_configuration)
        except Exception as exc:
            failures.append(DiscoveryFailure(
                protocol, "<invalid>", type(exc).__name__, str(exc)
            ))
            continue
        if configuration.transport != protocol:
            failures.append(DiscoveryFailure(
                configuration.transport, redact_endpoint(configuration.endpoint), "ConfigurationError",
                f"Endpoint transport does not match {protocol.value} discovery",
            ))
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            failures.append(_failure(configuration, HardwareTimeoutError("Discovery deadline exceeded")))
            break
        operation_timeout = min(configuration.timeout, remaining)
        device: HardwareDevice | None = None
        sample: Sample | None = None
        try:
            kwargs = {"decoder": decoder} if decoder is not None else {}
            device = device_type(configuration, **kwargs)
            device.connect(timeout=operation_timeout)
            read_timeout = min(configuration.read_timeout, max(0.001, deadline - time.monotonic()))
            sample = device.read(timeout=read_timeout)
            metadata = dict(device.info.metadata)
            metadata.update({
                "discovery": "configured-endpoint",
                "validated_at": sample.timestamp.isoformat(),
                "sample_sequence": sample.sequence,
            })
            devices.append(replace(device.info, metadata=metadata))
        except Exception as exc:
            failures.append(_failure(configuration, exc))
        finally:
            if device is not None:
                try:
                    device.disconnect()
                except Exception as exc:
                    failures.append(_failure(configuration, exc))
    if len(configurations) > MAX_DISCOVERY_ENDPOINTS:
        failures.append(DiscoveryFailure(
            protocol, "<none>", "DiscoveryError",
            f"Discovery input exceeded the {MAX_DISCOVERY_ENDPOINTS}-endpoint limit",
        ))
    return DiscoveryResult(tuple(devices), tuple(failures))


def discover_serial(
    configurations: Sequence[HardwareConfiguration] = (), *, timeout: float | None = None
) -> DiscoveryResult:
    if configurations:
        return discover_configured(SerialDevice, configurations, timeout=timeout)
    try:
        return DiscoveryResult(devices=enumerate_serial_devices())
    except HardwareError as exc:
        return DiscoveryResult(failures=(DiscoveryFailure(
            ProtocolType.SERIAL, "<local>", type(exc).__name__, str(exc)
        ),))
    except Exception as exc:
        error = DiscoveryError(f"Serial discovery failed: {type(exc).__name__}: {exc}")
        return DiscoveryResult(failures=(DiscoveryFailure(
            ProtocolType.SERIAL, "<local>", type(error).__name__, str(error)
        ),))


__all__ = ["MAX_DISCOVERY_ENDPOINTS", "discover_configured", "discover_serial"]
