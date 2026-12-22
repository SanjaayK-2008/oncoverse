from __future__ import annotations

import math
from numbers import Real
import time
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

from ..contracts import HardwareConfiguration
from ..errors import HardwareConfigurationError, HardwareTimeoutError, ProtocolError


_CONFIG_KEYS = {
    "transport", "endpoint", "device_id", "timeout", "read_timeout", "buffer_size",
    "max_message_bytes", "options",
}


def as_configuration(value: HardwareConfiguration | Mapping[str, Any]) -> HardwareConfiguration:
    if isinstance(value, HardwareConfiguration):
        return value
    if not isinstance(value, Mapping):
        raise HardwareConfigurationError("configuration must be a HardwareConfiguration or mapping")
    unknown = set(value) - _CONFIG_KEYS
    if unknown:
        raise HardwareConfigurationError(f"Unknown configuration keys: {sorted(unknown)}")
    missing = {"transport", "endpoint"} - set(value)
    if missing:
        raise HardwareConfigurationError(f"Missing configuration keys: {sorted(missing)}")
    try:
        return HardwareConfiguration(**dict(value))
    except TypeError as exc:
        raise HardwareConfigurationError(f"Invalid hardware configuration: {exc}") from exc


def positive_float(value: Any, name: str, *, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise HardwareConfigurationError(f"{name} must be a positive finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise HardwareConfigurationError(f"{name} must be a positive finite number")
    if maximum is not None and result > maximum:
        raise HardwareConfigurationError(f"{name} must not exceed {maximum:g}")
    return result


def positive_int(value: Any, name: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise HardwareConfigurationError(f"{name} must be a positive integer")
    if maximum is not None and value > maximum:
        raise HardwareConfigurationError(f"{name} must not exceed {maximum}")
    return value


def non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise HardwareConfigurationError(f"{name} must be a non-negative integer")
    return value


def bool_option(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise HardwareConfigurationError(f"{name} must be a boolean")
    return value


def endpoint_host_port(configuration: HardwareConfiguration) -> tuple[str, int]:
    endpoint = configuration.endpoint
    if "://" in endpoint:
        raise HardwareConfigurationError("TCP/UDP/MQTT endpoint must be host:port, not a URL")
    if endpoint.startswith("["):
        closing = endpoint.find("]")
        if closing < 0 or endpoint[closing + 1:closing + 2] != ":":
            raise HardwareConfigurationError("IPv6 endpoints must use [address]:port")
        host, port_text = endpoint[1:closing], endpoint[closing + 2:]
    else:
        if endpoint.count(":") != 1:
            raise HardwareConfigurationError("endpoint must be host:port (IPv6 must use brackets)")
        host, port_text = endpoint.rsplit(":", 1)
    host = host.strip()
    if not host or any(character.isspace() or ord(character) < 32 for character in host):
        raise HardwareConfigurationError("endpoint host must be non-empty and contain no whitespace")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise HardwareConfigurationError("endpoint port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise HardwareConfigurationError("endpoint port must be between 1 and 65535")
    return host, port


def validate_url(configuration: HardwareConfiguration, schemes: set[str]) -> str:
    try:
        parsed = urlsplit(configuration.endpoint)
        port = parsed.port
    except ValueError as exc:
        raise HardwareConfigurationError(f"Invalid endpoint URL: {exc}") from exc
    if parsed.scheme.lower() not in schemes:
        raise HardwareConfigurationError(f"endpoint URL scheme must be one of {sorted(schemes)}")
    if not parsed.hostname or parsed.username is not None or parsed.password is not None:
        raise HardwareConfigurationError("endpoint URL must contain a host and no embedded credentials")
    if parsed.fragment:
        raise HardwareConfigurationError("endpoint URL must not contain a fragment")
    if port is not None and not 1 <= port <= 65535:
        raise HardwareConfigurationError("endpoint URL port must be between 1 and 65535")
    return configuration.endpoint


def redact_endpoint(endpoint: str) -> str:
    """Remove URL query values before an endpoint is placed in diagnostics."""
    if "://" not in endpoint:
        return endpoint
    try:
        parsed = urlsplit(endpoint)
        query = "?<redacted>" if parsed.query else ""
        netloc = parsed.netloc
        if parsed.username is not None or parsed.password is not None:
            host = parsed.hostname or "<host>"
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = host if parsed.port is None else f"{host}:{parsed.port}"
        return urlunsplit((parsed.scheme, netloc, parsed.path, query, ""))
    except ValueError:
        return "<invalid endpoint>"


def bounded_payload(payload: bytes, maximum: int) -> bytes:
    if not isinstance(payload, bytes):
        raise ProtocolError("transport payload must be bytes")
    if len(payload) > maximum:
        raise ProtocolError(f"transport payload exceeds the {maximum}-byte limit")
    return payload


def deadline_after(seconds: float) -> float:
    return time.monotonic() + positive_float(seconds, "timeout", maximum=3600.0)


def remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    value = deadline - time.monotonic()
    if value <= 0:
        raise HardwareTimeoutError("hardware operation deadline exceeded")
    return value


__all__ = [
    "as_configuration", "bool_option", "bounded_payload", "deadline_after", "endpoint_host_port",
    "non_negative_int", "positive_float", "positive_int", "redact_endpoint", "remaining",
    "validate_url",
]
