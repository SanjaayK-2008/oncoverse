from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np
import pandas as pd


def flatten_dict(values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            result.update(flatten_dict(value, name))
        else:
            result[name] = value
    return result


def sanitize_for_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): sanitize_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def make_experiment_id(name: str) -> str:
    safe = "".join(character.lower() if character.isalnum() else "-" for character in name).strip("-")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{safe or 'experiment'}-{timestamp}"


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    started = time.perf_counter()
    result: dict[str, float] = {}
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - started


def json_default(value: Any) -> Any:
    return sanitize_for_json(value)


__all__ = ["flatten_dict", "sanitize_for_json", "make_experiment_id", "timer", "json_default", "json"]
