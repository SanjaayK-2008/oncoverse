from __future__ import annotations

from copy import deepcopy
import re
from threading import RLock
from typing import Any, Mapping

from ..core.config import deep_merge
from ..core.exceptions import ConfigurationError
from .config import load_integration_config, validate_integration_config
from .plugins import PLUGIN_REGISTRY, PluginRegistry, redact_secrets

_SECRET_KEY = re.compile(r"(?:token|secret|password|credential|api[_-]?key|private[_-]?key)", re.IGNORECASE)


class IntegrationRuntime:
    def __init__(self, config: Mapping[str, Any] | None = None, *, plugins: PluginRegistry | None = None):
        self._lock = RLock()
        self._config = validate_integration_config(config or load_integration_config())
        self.plugins = plugins or PLUGIN_REGISTRY

    @property
    def config(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._config)

    def section(self, name: str) -> dict[str, Any]:
        with self._lock:
            try:
                return deepcopy(self._config[name])
            except KeyError as exc:
                raise ConfigurationError(f"Unknown integration configuration section: {name}") from exc

    def update(self, overrides: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(overrides, Mapping):
            raise ConfigurationError("Integration overrides must be a mapping")

        def inspect_keys(value: Any, prefix: str = "") -> None:
            if isinstance(value, Mapping):
                for key, item in value.items():
                    path = f"{prefix}.{key}" if prefix else str(key)
                    name = str(key).lower().replace("-", "_")
                    if name.endswith("_env") or name.endswith("_env_vars"):
                        inspect_keys(item, path)
                        continue
                    if _SECRET_KEY.search(name):
                        raise ConfigurationError("Credentials must be supplied through environment variables, not API configuration")
                    inspect_keys(item, path)

        inspect_keys(overrides)
        normalized: dict[str, Any] = {}
        for key, value in overrides.items():
            parts = str(key).split(".")
            if any(not part for part in parts):
                raise ConfigurationError(f"Invalid integration override key: {key}")
            cursor = normalized
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = deepcopy(value)
        with self._lock:
            updated = deep_merge(self._config, normalized)
            self._config = validate_integration_config(updated)
            return redact_secrets(self._config)

    def status(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "config": redact_secrets(self.config),
            "plugins": self.plugins.list(),
        }


INTEGRATION_RUNTIME = IntegrationRuntime()


__all__ = ["INTEGRATION_RUNTIME", "IntegrationRuntime"]
