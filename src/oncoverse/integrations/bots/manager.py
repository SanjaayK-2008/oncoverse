from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from typing import Any

from .adapters import DiscordBotAdapter, MockBotAdapter, RestOutputAdapter, TelegramBotAdapter, WebhookAdapter
from .contracts import BotAdapter, DeliveryResult
from .errors import AdapterConfigurationError
from .events import EventBus, IntegrationEvent
from .notifications import NotificationManager
from .security import redact_secrets, redacted_endpoint, reject_plaintext_credentials, safe_error


_BUILTIN_FACTORIES: dict[str, Callable[..., BotAdapter]] = {
    "mock": MockBotAdapter,
    "webhook": WebhookAdapter,
    "rest": RestOutputAdapter,
    "telegram": TelegramBotAdapter,
    "discord": DiscordBotAdapter,
}


def _public_configuration(config: Mapping[str, Any]) -> dict[str, Any]:
    def clean(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): redacted_endpoint(item) if key in {"url", "endpoint", "webhook_url"} and isinstance(item, str) else clean(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        return value

    return redact_secrets(clean(config))


class IntegrationRegistry:
    """Named adapter registry with explicit factories and secret-safe configuration views."""

    def __init__(self, factories: Mapping[str, Callable[..., BotAdapter]] | None = None) -> None:
        self._factories = dict(_BUILTIN_FACTORIES)
        self._factories.update(factories or {})
        self._adapters: dict[str, BotAdapter] = {}
        self._configurations: dict[str, dict[str, Any]] = {}

    def register_factory(self, kind: str, factory: Callable[..., BotAdapter]) -> None:
        if not isinstance(kind, str) or not kind.strip() or not callable(factory):
            raise AdapterConfigurationError("Adapter factory registration requires a name and callable")
        self._factories[kind.strip().lower()] = factory

    def factories(self) -> list[str]:
        return sorted(self._factories)

    def register(self, name: str, adapter: BotAdapter, *, replace: bool = False) -> BotAdapter:
        if not isinstance(name, str) or not name.strip():
            raise AdapterConfigurationError("Adapter name must be a non-empty string")
        if not isinstance(adapter, BotAdapter):
            raise AdapterConfigurationError("Registered destinations must be BotAdapter instances")
        key = name.strip()
        if key in self._adapters and not replace:
            raise AdapterConfigurationError(f"Adapter {key!r} is already registered")
        if key in self._adapters and replace:
            self._adapters[key].disconnect()
        self._adapters[key] = adapter
        self._configurations[key] = {}
        return adapter

    def create(self, name: str, kind: str, config: Mapping[str, Any] | None = None, **kwargs: Any) -> BotAdapter:
        if not isinstance(kind, str) or kind.strip().lower() not in self._factories:
            raise AdapterConfigurationError(f"Unknown adapter kind {kind!r}; available kinds: {self.factories()}")
        options = deepcopy(dict(config or {}))
        options.update(kwargs)
        reject_plaintext_credentials(options, path=f"adapter.{name}")
        adapter = self._factories[kind.strip().lower()](name, **options)
        if not isinstance(adapter, BotAdapter):
            raise AdapterConfigurationError("Adapter factory must return a BotAdapter")
        registered = self.register(name, adapter, replace=name in self._adapters)
        self._configurations[registered.name] = deepcopy(options)
        return registered

    def get(self, name: str) -> BotAdapter:
        try:
            return self._adapters[name]
        except KeyError as exc:
            raise AdapterConfigurationError(f"Unknown adapter {name!r}; registered adapters: {self.names()}") from exc

    def remove(self, name: str) -> BotAdapter:
        adapter = self.get(name)
        adapter.disconnect()
        self._adapters.pop(name)
        self._configurations.pop(name, None)
        return adapter

    def names(self) -> list[str]:
        return sorted(self._adapters)

    def adapters(self) -> list[BotAdapter]:
        return [self._adapters[name] for name in self.names()]

    def configuration(self, name: str | None = None) -> dict[str, Any]:
        if name is not None:
            self.get(name)
            return _public_configuration(self._configurations[name])
        return {key: _public_configuration(value) for key, value in self._configurations.items()}

    def status(self, name: str | None = None) -> dict[str, Any]:
        if name is not None:
            adapter = self.get(name)
            return {**adapter.status(), "configuration": _public_configuration(self._configurations[name])}
        return {
            key: {**self._adapters[key].status(), "configuration": _public_configuration(self._configurations[key])}
            for key in self.names()
        }


class IntegrationManager:
    """API-friendly lifecycle and routing facade; creation never connects or sends."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        registry: IntegrationRegistry | None = None,
        bus: EventBus | None = None,
        notifications: NotificationManager | None = None,
    ) -> None:
        self.registry = registry or IntegrationRegistry()
        self.bus = bus or EventBus(resolver=self.registry.get)
        if self.bus.resolver is None:
            self.bus.set_resolver(self.registry.get)
        self.notifications = notifications or NotificationManager(self.bus)
        self.enabled = False
        self._configuration: dict[str, Any] = {}
        if config is not None:
            self.configure(config)

    def configure(self, config: Mapping[str, Any], *, replace: bool = False) -> None:
        if not isinstance(config, Mapping):
            raise AdapterConfigurationError("Integration manager configuration must be a mapping")
        reject_plaintext_credentials(config, path="integrations")
        enabled = config.get("enabled", False)
        if not isinstance(enabled, bool):
            raise AdapterConfigurationError("Integration manager enabled must be boolean")
        definitions = config.get("adapters", {})
        if not isinstance(definitions, Mapping):
            raise AdapterConfigurationError("Integration adapters must be a mapping")
        if replace:
            self.disconnect()
            self.registry = IntegrationRegistry()
            self.bus.set_resolver(self.registry.get)
            self.notifications.clear_rules()
        self.enabled = enabled
        for name, raw in definitions.items():
            if not isinstance(raw, Mapping):
                raise AdapterConfigurationError(f"Adapter definition {name!r} must be a mapping")
            options = deepcopy(dict(raw))
            kind = options.pop("kind", None)
            if not isinstance(kind, str):
                raise AdapterConfigurationError(f"Adapter definition {name!r} requires kind")
            is_mock = kind.lower() == "mock"
            configured_enabled = options.pop("enabled", True)
            if not isinstance(configured_enabled, bool):
                raise AdapterConfigurationError(f"Adapter {name!r} enabled must be boolean")
            options["enabled"] = configured_enabled and (enabled or is_mock)
            adapter = self.registry.create(name, kind, options)
            self.notifications.register_destination(name, adapter)
        notification_config = config.get("notifications", {})
        if not isinstance(notification_config, Mapping):
            raise AdapterConfigurationError("Integration notifications must be a mapping")
        if notification_config:
            self.notifications.configure(notification_config)
        self._configuration = deepcopy(dict(config))

    @classmethod
    def from_config(cls, config: Mapping[str, Any], **kwargs: Any) -> "IntegrationManager":
        return cls(config, **kwargs)

    def register(self, name: str, adapter: BotAdapter, *, replace: bool = False) -> BotAdapter:
        registered = self.registry.register(name, adapter, replace=replace)
        self.notifications.register_destination(name, registered)
        return registered

    def create(self, name: str, kind: str, **options: Any) -> BotAdapter:
        adapter = self.registry.create(name, kind, **options)
        self.notifications.register_destination(name, adapter)
        return adapter

    def get(self, name: str) -> BotAdapter:
        return self.registry.get(name)

    def names(self) -> list[str]:
        return self.registry.names()

    def connect(self, name: str | None = None) -> dict[str, Any]:
        adapters = [self.registry.get(name)] if name is not None else self.registry.adapters()
        report: dict[str, Any] = {}
        for adapter in adapters:
            if name is None and not adapter.enabled:
                report[adapter.name] = {"ok": False, "status": "disabled", "error": "Adapter is disabled"}
                continue
            try:
                adapter.connect()
                report[adapter.name] = {"ok": True, "status": "connected"}
            except Exception as exc:
                report[adapter.name] = {"ok": False, "status": "error", "error": safe_error(exc, adapter._secrets)}
        return report

    def disconnect(self, name: str | None = None) -> dict[str, Any]:
        adapters = [self.registry.get(name)] if name is not None else self.registry.adapters()
        report: dict[str, Any] = {}
        for adapter in adapters:
            try:
                adapter.disconnect()
                report[adapter.name] = {"ok": True, "status": "disconnected"}
            except Exception as exc:
                report[adapter.name] = {"ok": False, "status": "error", "error": safe_error(exc, adapter._secrets)}
        return report

    def status(self, name: str | None = None) -> dict[str, Any]:
        adapters = self.registry.status(name)
        return {
            "enabled": self.enabled, "adapters": adapters,
            "notifications": self.notifications.status(),
            "event_routes": [
                {"route_id": route.route_id, "name": route.name, "topics": list(route.topics.patterns), "enabled": route.enabled}
                for route in self.bus.routes()
            ],
        }

    def configuration(self) -> dict[str, Any]:
        return _public_configuration(self._configuration)

    def send(self, name: str, message: Any, *, allow_sensitive_data: bool | None = None) -> DeliveryResult:
        return self.registry.get(name).send(message, allow_sensitive_data=allow_sensitive_data)

    def route(
        self,
        topics: str | Iterable[str],
        destination: str | BotAdapter | Callable[[IntegrationEvent], Any],
        *,
        name: str | None = None,
        enabled: bool = True,
        allow_sensitive_data: bool = False,
    ) -> str:
        return self.bus.subscribe(
            topics, destination, name=name, enabled=enabled, allow_sensitive_data=allow_sensitive_data,
        )

    def publish(self, event: IntegrationEvent | Mapping[str, Any]) -> list[DeliveryResult]:
        return self.bus.publish(event)

    def notify(self, event: IntegrationEvent | Mapping[str, Any]) -> list[DeliveryResult]:
        return self.notifications.notify(event)

    def close(self) -> None:
        self.disconnect()

    def __enter__(self) -> "IntegrationManager":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


__all__ = ["IntegrationManager", "IntegrationRegistry"]
