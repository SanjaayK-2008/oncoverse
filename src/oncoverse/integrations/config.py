from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from ..core.exceptions import ConfigurationError
from ..core.paths import CONFIGS_DIR, resolve_path


DEFAULT_INTEGRATION_CONFIG: dict[str, Any] = {
    "datasets": {
        "catalog_dir": "data_storage/dataset_catalog",
        "allow_pickle": False,
        "max_inspect_bytes": 100 * 1024 * 1024,
    },
    "acquisition": {
        "destination": "data_storage/downloads",
        "max_download_bytes": 2 * 1024 * 1024 * 1024,
        "allow_archives": False,
        "resume": True,
    },
    "modalities": {
        "image_backend": "pillow",
        "default_window_size": 256,
        "default_stride": 128,
    },
    "bci": {
        "read_only": True,
        "max_buffer_samples": 1_000_000,
        "recording_dir": "data_storage/bci_recordings",
    },
    "hardware": {
        "read_only": True,
        "allow_actuation": False,
        "command_timeout_seconds": 5.0,
        "max_commands_per_minute": 30,
    },
    "streaming": {
        "max_queue_size": 1024,
        "max_history": 1000,
        "reconnect_attempts": 3,
        "reconnect_delay_seconds": 1.0,
    },
    "bots": {
        "enabled": False,
        "allow_sensitive_data": False,
        "max_history": 500,
    },
    "deployment": {
        "output_dir": "artifacts/deployments",
        "benchmark_iterations": 20,
        "parity_atol": 1e-5,
        "parity_rtol": 1e-4,
    },
    "plugins": {
        "enabled": [],
    },
}


def _read_mapping(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise ConfigurationError(f"Integration configuration not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid integration YAML in {path}: {exc}") from exc
    if payload is None:
        return {}
    if not isinstance(payload, Mapping):
        raise ConfigurationError("Integration configuration root must be a mapping")
    return dict(payload)


def _merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _positive_number(value: Any, key: str, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or (value == 0 and not allow_zero):
        raise ConfigurationError(f"{key} must be a {'non-negative' if allow_zero else 'positive'} number")


def _positive_integer(value: Any, key: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigurationError(f"{key} must be a positive integer")


def validate_integration_config(config: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(config))
    for section in DEFAULT_INTEGRATION_CONFIG:
        if not isinstance(result.get(section), Mapping):
            raise ConfigurationError(f"Integration section {section!r} must be a mapping")
    for section, key in (
        ("datasets", "max_inspect_bytes"), ("acquisition", "max_download_bytes"),
        ("bci", "max_buffer_samples"), ("streaming", "max_queue_size"),
        ("streaming", "max_history"), ("bots", "max_history"),
        ("deployment", "benchmark_iterations"),
    ):
        _positive_integer(result[section][key], f"{section}.{key}")
    for section in ("datasets", "acquisition", "bci", "hardware", "bots"):
        for key in ("allow_pickle", "allow_archives", "resume", "read_only", "allow_actuation", "enabled", "allow_sensitive_data"):
            if key in result[section] and not isinstance(result[section][key], bool):
                raise ConfigurationError(f"{section}.{key} must be boolean")
    _positive_number(result["hardware"]["command_timeout_seconds"], "hardware.command_timeout_seconds")
    _positive_integer(result["hardware"]["max_commands_per_minute"], "hardware.max_commands_per_minute")
    _positive_number(result["streaming"]["reconnect_delay_seconds"], "streaming.reconnect_delay_seconds", allow_zero=True)
    if isinstance(result["streaming"]["reconnect_attempts"], bool) or not isinstance(result["streaming"]["reconnect_attempts"], int) or result["streaming"]["reconnect_attempts"] < 0:
        raise ConfigurationError("streaming.reconnect_attempts must be a non-negative integer")
    for key in ("parity_atol", "parity_rtol"):
        _positive_number(result["deployment"][key], f"deployment.{key}", allow_zero=True)
    enabled = result["plugins"]["enabled"]
    if not isinstance(enabled, list) or any(not isinstance(name, str) or not name.strip() for name in enabled):
        raise ConfigurationError("plugins.enabled must be a list of non-empty plugin names")
    return result


def apply_integration_overrides(config: Mapping[str, Any], overrides: Iterable[str] | Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(config))
    entries = overrides.items() if isinstance(overrides, Mapping) else (entry.split("=", 1) for entry in overrides)
    for entry in entries:
        if isinstance(entry, str) or len(entry) != 2:
            raise ConfigurationError("Integration overrides must be key=value strings or a mapping")
        key, raw_value = entry
        parts = str(key).split(".")
        if any(not part for part in parts):
            raise ConfigurationError(f"Invalid integration override key: {key}")
        try:
            value = yaml.safe_load(raw_value) if isinstance(raw_value, str) else deepcopy(raw_value)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid integration override value for {key}: {exc}") from exc
        cursor = result
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):
                raise ConfigurationError(f"Cannot override nested key below scalar: {key}")
        cursor[parts[-1]] = value
    return validate_integration_config(result)


def load_integration_config(
    config_path: str | Path | None = None,
    *,
    overrides: Iterable[str] | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    default_path = CONFIGS_DIR / "integrations.yaml"
    config = _merge(DEFAULT_INTEGRATION_CONFIG, _read_mapping(default_path)) if default_path.is_file() else deepcopy(DEFAULT_INTEGRATION_CONFIG)
    if config_path is not None:
        config = _merge(config, _read_mapping(resolve_path(config_path)))
    if overrides:
        config = apply_integration_overrides(config, overrides)
    return validate_integration_config(config)


__all__ = [
    "DEFAULT_INTEGRATION_CONFIG", "apply_integration_overrides", "load_integration_config",
    "validate_integration_config",
]
