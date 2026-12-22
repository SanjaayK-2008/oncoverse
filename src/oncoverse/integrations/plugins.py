from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import importlib.metadata
import re
from threading import RLock
from typing import Any, Callable, Mapping

from ..core.exceptions import ConfigurationError, DependencyError, RegistryError
from ..utils.helpers import sanitize_for_json

_SECRET_KEY = re.compile(r"(?:token|secret|password|credential|api[_-]?key|private[_-]?key)", re.IGNORECASE)


def redact_secrets(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): "***REDACTED***" if _SECRET_KEY.search(str(key)) else redact_secrets(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item) for item in value]
    return sanitize_for_json(value)


@dataclass(frozen=True)
class PluginDefinition:
    name: str
    version: str
    description: str
    capabilities: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    config_schema: dict[str, Any] = field(default_factory=dict)
    initializer: Callable[..., Any] | None = None
    health_check: Callable[[Any], Any] | None = None

    def public_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("initializer", None)
        payload.pop("health_check", None)
        payload["capabilities"] = list(self.capabilities)
        payload["modalities"] = list(self.modalities)
        payload["dependencies"] = list(self.dependencies)
        return payload


@dataclass
class PluginRuntime:
    definition: PluginDefinition
    status: str = "registered"
    enabled: bool = False
    instance: Any = None
    error: str | None = None
    health: dict[str, Any] = field(default_factory=dict)
    initialized_at: str | None = None


def _names(values: Any, field_name: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = [values]
    try:
        result = tuple(str(value).strip() for value in values)
    except TypeError as exc:
        raise ConfigurationError(f"Plugin {field_name} must be a sequence of strings") from exc
    if any(not value for value in result):
        raise ConfigurationError(f"Plugin {field_name} must contain non-empty strings")
    return result


def register_plugin(
    name: str,
    *,
    version: str,
    description: str,
    capabilities=(),
    modalities=(),
    dependencies=(),
    config_schema: Mapping[str, Any] | None = None,
    initializer: Callable[..., Any] | None = None,
    health_check: Callable[[Any], Any] | None = None,
) -> PluginDefinition:
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("Plugin name must be a non-empty string")
    if not isinstance(version, str) or not version.strip():
        raise ConfigurationError("Plugin version must be a non-empty string")
    if initializer is not None and not callable(initializer):
        raise TypeError("Plugin initializer must be callable")
    if health_check is not None and not callable(health_check):
        raise TypeError("Plugin health_check must be callable")
    schema = dict(config_schema or {})
    if schema and schema.get("type", "object") != "object":
        raise ConfigurationError("Plugin config_schema must describe an object")
    return PluginDefinition(
        name=name.strip().lower(), version=version, description=description,
        capabilities=_names(capabilities, "capabilities"), modalities=_names(modalities, "modalities"),
        dependencies=_names(dependencies, "dependencies"), config_schema=schema,
        initializer=initializer, health_check=health_check,
    )


def _validate_schema(config: Mapping[str, Any], schema: Mapping[str, Any], path: str = "config") -> None:
    expected_type = schema.get("type")
    types = {
        "object": Mapping, "array": (list, tuple), "string": str,
        "integer": int, "number": (int, float), "boolean": bool,
    }
    if expected_type in types and (not isinstance(config, types[expected_type]) or (expected_type in {"integer", "number"} and isinstance(config, bool))):
        raise ConfigurationError(f"{path} must be of type {expected_type}")
    if isinstance(config, Mapping):
        for key in schema.get("required", []):
            if key not in config:
                raise ConfigurationError(f"{path}.{key} is required")
        properties = schema.get("properties", {})
        for key, value in config.items():
            if key in properties:
                _validate_schema(value, properties[key], f"{path}.{key}")
    if isinstance(config, (list, tuple)) and isinstance(schema.get("items"), Mapping):
        for index, value in enumerate(config):
            _validate_schema(value, schema["items"], f"{path}[{index}]")


class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: dict[str, PluginRuntime] = {}
        self._configs: dict[str, dict[str, Any]] = {}
        self._lock = RLock()

    def register(self, definition: PluginDefinition, *, replace: bool = False) -> PluginDefinition:
        if not isinstance(definition, PluginDefinition):
            raise TypeError("definition must be a PluginDefinition")
        with self._lock:
            if definition.name in self._plugins and not replace:
                raise RegistryError(f"Plugin already registered: {definition.name}")
            self._plugins[definition.name] = PluginRuntime(definition=definition)
            self._configs.setdefault(definition.name, {})
        return definition

    def discover_entry_points(self, group: str = "oncoverse.plugins") -> dict[str, str]:
        discovered: dict[str, str] = {}
        try:
            entry_points = importlib.metadata.entry_points()
            candidates = entry_points.select(group=group) if hasattr(entry_points, "select") else entry_points.get(group, [])
        except Exception as exc:
            raise DependencyError(f"Plugin entry-point discovery failed: {exc}") from exc
        for entry in candidates:
            try:
                loaded = entry.load()
                definition = loaded() if callable(loaded) and not isinstance(loaded, PluginDefinition) else loaded
                if not isinstance(definition, PluginDefinition):
                    raise TypeError("entry point must provide a PluginDefinition or factory")
                self.register(definition, replace=True)
                discovered[definition.name] = entry.value
            except Exception as exc:
                discovered[entry.name] = f"unavailable: {type(exc).__name__}: {exc}"
        return discovered

    def configure(self, name: str, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            runtime = self._get(name)
            values = dict(config or {})
            _validate_schema(values, runtime.definition.config_schema)
            self._configs[name] = values
            if runtime.status == "ready":
                runtime.status = "configured"
        return redact_secrets(self._configs[name])

    def enable(self, name: str) -> dict[str, Any]:
        return self.initialize(name, enabled=True)

    def initialize(self, name: str, *, enabled: bool = True, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            runtime = self._get(name)
            if config is not None:
                self.configure(name, config)
            values = self._configs[name]
            _validate_schema(values, runtime.definition.config_schema)
            runtime.enabled = bool(enabled)
            if not enabled:
                runtime.status = "disabled"
                return self.status(name)
            if runtime.status == "ready" and runtime.instance is not None:
                return self.status(name)
            if runtime.definition.initializer is None:
                runtime.status = "ready"
                runtime.instance = object()
            else:
                try:
                    runtime.instance = runtime.definition.initializer(**values)
                except Exception as exc:
                    runtime.status = "error"
                    runtime.error = f"{type(exc).__name__}: {exc}"
                    runtime.instance = None
                    raise DependencyError(f"Plugin {name!r} initialization failed: {runtime.error}") from exc
            runtime.status = "ready"
            runtime.error = None
            runtime.initialized_at = datetime.now(timezone.utc).isoformat()
            runtime.health = {"status": "ok"}
            return self.status(name)

    def disable(self, name: str) -> dict[str, Any]:
        with self._lock:
            runtime = self._get(name)
            instance = runtime.instance
            if instance is not None and callable(getattr(instance, "close", None)):
                try:
                    instance.close()
                except Exception as exc:
                    runtime.status = "error"
                    runtime.error = f"{type(exc).__name__}: {exc}"
                    raise DependencyError(f"Plugin {name!r} shutdown failed: {runtime.error}") from exc
            runtime.instance = None
            runtime.enabled = False
            runtime.status = "disabled"
            return self.status(name)

    def health(self, name: str) -> dict[str, Any]:
        with self._lock:
            runtime = self._get(name)
            if runtime.status != "ready":
                return {"status": runtime.status, "detail": runtime.error or "Plugin is not initialized"}
            if runtime.definition.health_check is not None:
                try:
                    result = runtime.definition.health_check(runtime.instance)
                    runtime.health = result if isinstance(result, dict) else {"status": "ok" if result else "error", "result": sanitize_for_json(result)}
                except Exception as exc:
                    runtime.health = {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}
            return redact_secrets(dict(runtime.health) or {"status": "unknown"})

    def status(self, name: str) -> dict[str, Any]:
        with self._lock:
            runtime = self._get(name)
            return {
                **runtime.definition.public_dict(), "status": runtime.status, "enabled": runtime.enabled,
                "initialized_at": runtime.initialized_at, "error": runtime.error,
                "health": redact_secrets(runtime.health), "config": redact_secrets(self._configs[name]),
            }

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self.status(name) for name in sorted(self._plugins)]

    def get(self, name: str) -> Any:
        with self._lock:
            runtime = self._get(name)
            if runtime.status != "ready" or not runtime.enabled:
                raise RegistryError(f"Plugin {name!r} is not enabled and ready")
            return runtime.instance

    def _get(self, name: str) -> PluginRuntime:
        try:
            return self._plugins[name.lower().strip()]
        except KeyError as exc:
            raise RegistryError(f"Unknown plugin: {name}") from exc


PLUGIN_REGISTRY = PluginRegistry()


__all__ = [
    "PLUGIN_REGISTRY", "PluginDefinition", "PluginRegistry", "PluginRuntime",
    "redact_secrets", "register_plugin",
]
