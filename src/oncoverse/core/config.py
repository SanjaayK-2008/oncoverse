from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from .exceptions import ConfigurationError
from .paths import CONFIGS_DIR
from .reproducibility import validate_random_seed

LOG_LEVELS = frozenset({"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"})


@dataclass(frozen=True)
class Settings:
    environment: str = "development"
    seed: int = 42
    log_level: str = "INFO"


def load_settings() -> Settings:
    raw_seed = os.environ.get("ONCOVERSE_SEED", "42")
    try:
        seed = int(raw_seed)
    except ValueError as exc:
        raise ValueError("ONCOVERSE_SEED must be an integer") from exc
    validate_random_seed(seed)
    log_level = os.environ.get("ONCOVERSE_LOG_LEVEL", "INFO").upper()
    if log_level not in LOG_LEVELS:
        supported = ", ".join(sorted(LOG_LEVELS))
        raise ValueError(f"ONCOVERSE_LOG_LEVEL must be one of: {supported}")
    return Settings(
        environment=os.environ.get("ONCOVERSE_ENVIRONMENT", "development"),
        seed=seed,
        log_level=log_level,
    )


def deep_merge(base: Mapping[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"Configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"Configuration root must be a mapping: {path}")
    return dict(value)


def _positive_int(value: Any, key: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigurationError(f"{key} must be a positive integer")


def _fraction(value: Any, key: str, *, allow_zero: bool = False) -> None:
    lower = 0 if allow_zero else 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lower <= value < 1:
        raise ConfigurationError(f"{key} must be a fraction in [{lower}, 1)")


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    for section in ("data", "model", "training", "experiment"):
        if not isinstance(config.get(section), Mapping):
            raise ConfigurationError(f"Missing or invalid configuration section: {section}")
    seed = config["experiment"].get("seed", 42)
    validate_random_seed(seed)
    data = config["data"]
    if not isinstance(data.get("target"), str) or not data["target"].strip():
        raise ConfigurationError("data.target must be a non-empty column name")
    if "test_size" in data:
        _fraction(data["test_size"], "data.test_size", allow_zero=True)
    if "validation_size" in data:
        _fraction(data["validation_size"], "data.validation_size", allow_zero=True)
    model = config["model"]
    if not isinstance(model.get("name"), str) or not model["name"].strip():
        raise ConfigurationError("model.name must be a non-empty registry key")
    training = config["training"]
    for key in ("epochs", "batch_size"):
        if key in training:
            _positive_int(training[key], f"training.{key}")
    for key in ("learning_rate", "weight_decay"):
        if key in training and (not isinstance(training[key], (int, float)) or training[key] < 0):
            raise ConfigurationError(f"training.{key} must be non-negative")
    return dict(config)


def apply_overrides(config: Mapping[str, Any], overrides: Iterable[str] | Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(config))
    items = overrides.items() if isinstance(overrides, Mapping) else (item.split("=", 1) for item in overrides)
    for item in items:
        if isinstance(item, str):
            raise ConfigurationError(f"Invalid override: {item}")
        key, raw_value = item
        keys = str(key).split(".")
        if any(not part for part in keys):
            raise ConfigurationError(f"Invalid override key: {key}")
        try:
            value = yaml.safe_load(raw_value) if isinstance(raw_value, str) else raw_value
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid override value for {key}: {exc}") from exc
        cursor = result
        for part in keys[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):
                raise ConfigurationError(f"Cannot override nested key below scalar: {key}")
        cursor[keys[-1]] = value
    return validate_config(result)


def load_config(
    config_path: str | Path | None = None,
    *,
    config_paths: Iterable[str | Path] | None = None,
    overrides: Iterable[str] | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    default_path = CONFIGS_DIR / "default.yaml"
    paths = [default_path] if default_path.is_file() else []
    if config_paths:
        paths.extend(Path(path) for path in config_paths)
    if config_path is not None:
        candidate = Path(config_path)
        if not paths or candidate.resolve() != paths[0].resolve():
            paths.append(candidate)
    if not paths:
        paths.append(default_path)
    config: dict[str, Any] = {}
    for path in paths:
        config = deep_merge(config, _read_yaml(path))
    if overrides:
        config = apply_overrides(config, overrides)
    return validate_config(config)


def save_config_snapshot(config: Mapping[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = deepcopy(dict(config))
    payload["_snapshot"] = {"created_at": datetime.now(timezone.utc).isoformat()}
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)
    return destination
