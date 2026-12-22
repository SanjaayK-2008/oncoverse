"""Lazy device registry for hardware, synthetic, and replay adapters."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
from typing import Any, Callable

from ...core.exceptions import DependencyError, RegistryError
from .base import BaseBCIDevice, DeviceInfo


DeviceFactory = type[BaseBCIDevice] | Callable[..., BaseBCIDevice] | str


@dataclass(frozen=True)
class DeviceRegistration:
    factory: DeviceFactory
    description: str
    simulated: bool = False
    dependencies: tuple[str, ...] = ()


class DeviceRegistry:
    """Registry whose adapter modules and optional SDKs are loaded on demand."""

    def __init__(self) -> None:
        self._items: dict[str, DeviceRegistration] = {}

    def register(
        self,
        name: str,
        factory: DeviceFactory | None = None,
        *,
        replace: bool = False,
        description: str = "",
        simulated: bool = False,
        dependencies: tuple[str, ...] | list[str] = (),
    ) -> Callable[[DeviceFactory], DeviceFactory]:
        key = self._validate_name(name)
        if key in self._items and not replace:
            raise RegistryError(f"BCI device already registered: {name}")
        if factory is None:
            def decorator(value: DeviceFactory) -> DeviceFactory:
                self.register(
                    name, value, replace=replace, description=description,
                    simulated=simulated, dependencies=tuple(dependencies),
                )
                return value
            return decorator
        if not isinstance(factory, str) and not callable(factory):
            raise TypeError("device factory must be a class, callable, or import path")
        self._items[key] = DeviceRegistration(
            factory=factory,
            description=description,
            simulated=bool(simulated),
            dependencies=tuple(dependencies),
        )
        return factory

    @staticmethod
    def _validate_name(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise RegistryError("BCI device registration requires a non-empty name")
        return name.strip().lower()

    def get(self, name: str) -> type[BaseBCIDevice] | Callable[..., BaseBCIDevice]:
        key = self._validate_name(name)
        try:
            registration = self._items[key]
        except KeyError as exc:
            available = ", ".join(self.names()) or "none"
            raise RegistryError(f"Unknown BCI device {name!r}. Available: {available}") from exc
        factory = registration.factory
        if isinstance(factory, str):
            module_name, separator, attribute = factory.rpartition(".")
            if not separator:
                raise RegistryError(f"invalid BCI device import path: {factory!r}")
            try:
                factory = getattr(importlib.import_module(module_name), attribute)
            except (ImportError, AttributeError) as exc:
                raise RegistryError(f"could not load BCI device {name!r}: {exc}") from exc
        return factory

    def create(self, name: str, *args: Any, **kwargs: Any) -> BaseBCIDevice:
        factory = self.get(name)
        try:
            device = factory(*args, **kwargs)
        except DependencyError:
            raise
        except Exception as exc:
            raise RegistryError(f"could not create BCI device {name!r}: {exc}") from exc
        if not isinstance(device, BaseBCIDevice):
            raise TypeError("BCI device factories must return BaseBCIDevice instances")
        return device

    def discover(self, name: str | None = None, **kwargs: Any) -> list[DeviceInfo]:
        if name is not None:
            return list(self.get(name).discover(**kwargs))
        results: list[DeviceInfo] = []
        for backend in self.names():
            # Discovery is best-effort across heterogeneous backends. Direct
            # backend discovery above still surfaces dependency/connection errors.
            try:
                results.extend(self.discover(backend, **kwargs))
            except Exception:
                continue
        return results

    def discover_with_errors(self, name: str | None = None, **kwargs: Any) -> tuple[list[DeviceInfo], dict[str, str]]:
        if name is not None:
            return list(self.discover(name, **kwargs)), {}
        results, errors = [], {}
        for backend in self.names():
            try:
                results.extend(self.discover(backend, **kwargs))
            except Exception as exc:
                errors[backend] = str(exc)
        return results, errors

    def names(self) -> list[str]:
        return sorted(self._items)

    def describe(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "factory": registration.factory if isinstance(registration.factory, str) else getattr(registration.factory, "__name__", repr(registration.factory)),
                "description": registration.description,
                "simulated": registration.simulated,
                "dependencies": list(registration.dependencies),
            }
            for name, registration in self._items.items()
        }

    def dependency_status(self) -> dict[str, bool]:
        return {
            dependency: importlib.util.find_spec(dependency) is not None
            for registration in self._items.values()
            for dependency in registration.dependencies
        }

    def __contains__(self, name: str) -> bool:
        return isinstance(name, str) and name.strip().lower() in self._items

    def __len__(self) -> int:
        return len(self._items)


DEVICE_REGISTRY = DeviceRegistry()
device_registry = DEVICE_REGISTRY

DEVICE_REGISTRY.register(
    "mock", "oncoverse.integrations.bci.mock.MockBCIDevice",
    description="Deterministic in-memory EEG generator; never physical hardware.",
    simulated=True,
)
DEVICE_REGISTRY.register(
    "lsl", "oncoverse.integrations.bci.lsl.LSLDevice",
    description="Lab Streaming Layer EEG inlet.", dependencies=("pylsl",),
)
DEVICE_REGISTRY.register(
    "brainflow", "oncoverse.integrations.bci.brainflow.BrainFlowDevice",
    description="BrainFlow board adapter; requires an explicit board ID and hardware.",
    dependencies=("brainflow",),
)
DEVICE_REGISTRY.register(
    "serial", "oncoverse.integrations.bci.serial.SerialBCIDevice",
    description="Text or framed-binary serial EEG stream.", dependencies=("serial",),
)
DEVICE_REGISTRY.register(
    "network", "oncoverse.integrations.bci.network.NetworkBCIDevice",
    description="Generic newline JSON or numeric TCP stream.",
)
DEVICE_REGISTRY.register(
    "replay", "oncoverse.integrations.bci.replay.ReplayDevice",
    description="Hardware-free recording replay.", simulated=True,
)


def register_device(name: str, factory: DeviceFactory | None = None, **kwargs: Any):
    return DEVICE_REGISTRY.register(name, factory, **kwargs)


def create_device(name: str, *args: Any, **kwargs: Any) -> BaseBCIDevice:
    return DEVICE_REGISTRY.create(name, *args, **kwargs)


def discover_devices(name: str | None = None, **kwargs: Any) -> list[DeviceInfo]:
    return DEVICE_REGISTRY.discover(name, **kwargs)


__all__ = [
    "DEVICE_REGISTRY", "DeviceRegistration", "DeviceRegistry", "create_device",
    "device_registry", "discover_devices", "register_device",
]
