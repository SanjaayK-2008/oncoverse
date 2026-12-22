from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable, Iterable, Mapping

from ...core.exceptions import RegistryError
from .contracts import (
    DiscoveryFailure, DiscoveryResult, HardwareConfiguration, HardwareDevice, ProtocolType,
    normalize_protocol,
)
from .discovery import MAX_DISCOVERY_ENDPOINTS
from .errors import HardwareConfigurationError
from .protocols.config import as_configuration, positive_float, redact_endpoint


Discoverer = Callable[..., DiscoveryResult]
StatusProvider = Callable[[], dict[str, Any]]


def _transport_or_mock(name: str) -> ProtocolType:
    try:
        return normalize_protocol(name)
    except HardwareConfigurationError:
        return ProtocolType.MOCK


@dataclass(frozen=True)
class AdapterRegistration:
    name: str
    factory: Callable[..., HardwareDevice]
    description: str
    discoverer: Discoverer | None = None
    status_provider: StatusProvider | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "discoverable": self.discoverer is not None,
            "dependency": self.status_provider() if self.status_provider else None,
        }


class DeviceAdapterRegistry:
    def __init__(self):
        self._adapters: dict[str, AdapterRegistration] = {}
        self._lock = threading.RLock()

    def register(
        self,
        name: str,
        factory: Callable[..., HardwareDevice] | None = None,
        *,
        description: str = "",
        discoverer: Discoverer | None = None,
        status_provider: StatusProvider | None = None,
        replace: bool = False,
    ):
        if not isinstance(name, str) or not name.strip():
            raise HardwareConfigurationError("adapter name must be a non-empty string")
        key = name.strip().lower()
        if discoverer is not None and not callable(discoverer):
            raise TypeError("discoverer must be callable")
        if status_provider is not None and not callable(status_provider):
            raise TypeError("status_provider must be callable")

        def decorator(adapter_factory: Callable[..., HardwareDevice]):
            if not callable(adapter_factory):
                raise TypeError("adapter factory must be callable")
            with self._lock:
                if key in self._adapters and not replace:
                    raise RegistryError(f"Device adapter {key!r} is already registered")
                self._adapters[key] = AdapterRegistration(
                    key, adapter_factory, description or key, discoverer, status_provider
                )
            return adapter_factory

        return decorator(factory) if factory is not None else decorator

    def _key(self, name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise RegistryError("adapter name must be a non-empty string")
        key = name.strip().lower()
        if key in self._adapters:
            return key
        try:
            return normalize_protocol(key).value
        except HardwareConfigurationError:
            return key

    def get(self, name: str) -> AdapterRegistration:
        key = self._key(name)
        try:
            with self._lock:
                return self._adapters[key]
        except KeyError as exc:
            raise RegistryError(
                f"Unknown device adapter {name!r}; registered adapters: {self.list_adapters()}"
            ) from exc

    def create_device(
        self, name: str, configuration: HardwareConfiguration | Mapping[str, Any], **kwargs: Any
    ) -> HardwareDevice:
        registration = self.get(name)
        config = as_configuration(configuration)
        try:
            device = registration.factory(config, **kwargs)
        except HardwareConfigurationError:
            raise
        except Exception as exc:
            raise HardwareConfigurationError(
                f"Could not construct device adapter {registration.name!r}: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(device, HardwareDevice):
            raise HardwareConfigurationError("Device adapter factories must return a HardwareDevice")
        return device

    def list_adapters(self, *, available_only: bool = False) -> list[str]:
        with self._lock:
            names = sorted(self._adapters)
        if not available_only:
            return names
        available: list[str] = []
        for name in names:
            try:
                if self.adapter_status(name)["operational"]:
                    available.append(name)
            except Exception:
                continue
        return available

    def adapter_status(self, name: str) -> dict[str, Any]:
        registration = self.get(name)
        try:
            dependency = registration.status_provider() if registration.status_provider else None
            operational = dependency is None or bool(dependency.get("importable", False))
            return {
                "name": registration.name,
                "description": registration.description,
                "registered": True,
                "operational": operational,
                "discoverable": registration.discoverer is not None,
                "dependency": dependency,
            }
        except Exception as exc:
            return {
                "name": registration.name,
                "description": registration.description,
                "registered": True,
                "operational": False,
                "discoverable": registration.discoverer is not None,
                "dependency": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def statuses(self) -> list[dict[str, Any]]:
        return [self.adapter_status(name) for name in self.list_adapters()]

    @staticmethod
    def _configurations(
        values: HardwareConfiguration | Mapping[str, Any] | Iterable[HardwareConfiguration | Mapping[str, Any]],
    ) -> list[HardwareConfiguration]:
        if isinstance(values, (HardwareConfiguration, Mapping)):
            values = [values]
        try:
            items = list(values)
        except TypeError as exc:
            raise HardwareConfigurationError("configurations must be a configuration or iterable") from exc
        if len(items) > MAX_DISCOVERY_ENDPOINTS:
            raise HardwareConfigurationError(
                f"At most {MAX_DISCOVERY_ENDPOINTS} explicit discovery endpoints are allowed"
            )
        return [as_configuration(item) for item in items]

    def discover(
        self,
        name: str | None = None,
        configurations: HardwareConfiguration | Mapping[str, Any] | Iterable[Any] = (),
        *,
        timeout: float | None = None,
    ) -> DiscoveryResult:
        """Discover serial ports or probe configured endpoints; never scan a network."""
        configs = self._configurations(configurations)
        names = [self._key(name)] if name is not None else self.list_adapters()
        total_timeout = positive_float(30.0 if timeout is None else timeout, "discovery timeout", maximum=3600.0)
        deadline = time.monotonic() + total_timeout
        result = DiscoveryResult()
        for adapter_name in names:
            try:
                registration = self.get(adapter_name)
            except RegistryError as exc:
                result = result.merge(DiscoveryResult(failures=(DiscoveryFailure(
                    ProtocolType.MOCK, "<none>", type(exc).__name__, str(exc)
                ),)))
                continue
            selected = [config for config in configs if config.transport.value == adapter_name]
            if configs and not selected:
                continue
            if registration.discoverer is None:
                result = result.merge(DiscoveryResult(failures=(DiscoveryFailure(
                    _transport_or_mock(adapter_name), "<none>", "DiscoveryError", "Adapter has no discoverer",
                ),)))
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                result = result.merge(DiscoveryResult(failures=(DiscoveryFailure(
                    _transport_or_mock(adapter_name), "<none>", "TimeoutError", "Discovery deadline exceeded",
                ),)))
                break
            try:
                discovered = registration.discoverer(selected, timeout=remaining)
                if not isinstance(discovered, DiscoveryResult):
                    raise TypeError("discoverer must return DiscoveryResult")
                result = result.merge(discovered)
            except Exception as exc:
                endpoint = redact_endpoint(selected[0].endpoint) if selected else "<none>"
                detail = str(exc)
                if selected:
                    detail = detail.replace(selected[0].endpoint, endpoint)
                result = result.merge(DiscoveryResult(failures=(DiscoveryFailure(
                    _transport_or_mock(adapter_name), endpoint, type(exc).__name__, detail,
                ),)))
        return result

    def unregister(self, name: str) -> None:
        key = self._key(name)
        with self._lock:
            if key not in self._adapters:
                raise RegistryError(f"Unknown device adapter {name!r}")
            del self._adapters[key]


DEVICE_ADAPTERS = DeviceAdapterRegistry()


def register_device_adapter(
    name: str,
    factory: Callable[..., HardwareDevice] | None = None,
    **kwargs: Any,
):
    return DEVICE_ADAPTERS.register(name, factory, **kwargs)


def create_device(
    name: str, configuration: HardwareConfiguration | Mapping[str, Any], **kwargs: Any
) -> HardwareDevice:
    return DEVICE_ADAPTERS.create_device(name, configuration, **kwargs)


def discover(
    name: str | None = None,
    configurations: HardwareConfiguration | Mapping[str, Any] | Iterable[Any] = (),
    *,
    timeout: float | None = None,
) -> DiscoveryResult:
    return DEVICE_ADAPTERS.discover(name, configurations, timeout=timeout)


__all__ = [
    "AdapterRegistration", "DEVICE_ADAPTERS", "DeviceAdapterRegistry", "create_device",
    "discover", "register_device_adapter",
]
