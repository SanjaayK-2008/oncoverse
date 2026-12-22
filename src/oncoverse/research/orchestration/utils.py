from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ...core.exceptions import ConfigurationError, DataValidationError
from ...data.loader import load_dataset
from ...data.validation import validate_or_raise
from ...utils.helpers import sanitize_for_json


def load_raw_frame(config: Mapping[str, Any]) -> pd.DataFrame:
    """Load an ExperimentRunner-compatible inline or file-backed table."""

    data = config.get("data")
    if not isinstance(data, Mapping):
        raise ConfigurationError("config.data must be a mapping")
    target = data.get("target")
    if not isinstance(target, str) or not target:
        raise ConfigurationError("config.data.target is required")
    source = data.get("path")
    if source is None:
        if "X" not in data or "y" not in data:
            raise ConfigurationError("Experiment configuration requires data.path or inline X/y")
        values = np.asarray(data["X"])
        if values.ndim != 2:
            raise DataValidationError("Inline X must be two-dimensional")
        columns = data.get("columns") or [f"feature_{index}" for index in range(values.shape[1])]
        if len(columns) != values.shape[1] or len(set(map(str, columns))) != len(columns):
            raise DataValidationError("Inline feature columns must be unique and match X width")
        frame = pd.DataFrame(values, columns=columns)
        frame[target] = np.asarray(data["y"])
    else:
        frame = load_dataset(source)
        if not isinstance(frame, pd.DataFrame):
            raise DataValidationError("Research orchestration currently requires a tabular DataFrame dataset")
    return frame.copy(deep=True)


def frame_fingerprint(frame: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype="uint64")
    digest = hashlib.sha256(hashed.tobytes())
    digest.update(json.dumps([str(column) for column in frame.columns], separators=(",", ":")).encode())
    digest.update(str(frame.shape).encode())
    return digest.hexdigest()


def split_configuration(data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(data.get(key))
        for key in (
            "test_size", "validation_size", "split_strategy", "group_column", "time_column",
        )
    }


def dataset_identity(config: Mapping[str, Any], frame: pd.DataFrame | None = None) -> dict[str, Any]:
    data = config["data"]
    if data.get("path") is not None:
        source = str(data["path"])
        loaded = frame if frame is not None else load_raw_frame(config)
        return {"kind": "path", "path": source, "fingerprint": frame_fingerprint(loaded)}
    loaded = frame if frame is not None else load_raw_frame(config)
    return {"kind": "inline", "fingerprint": frame_fingerprint(loaded), "columns": list(map(str, loaded.columns))}


def split_signature(frame: pd.DataFrame, target: str, data: Mapping[str, Any], seed: int) -> str:
    payload = {
        "split": split_configuration(data),
        "seed": int(seed),
        "target": target,
        "rows": hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype="uint64").tobytes()).hexdigest(),
        "targets": hashlib.sha256(pd.util.hash_pandas_object(frame[target], index=True).to_numpy(dtype="uint64").tobytes()).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def protocol_binding(protocol: Mapping[str, Any]) -> dict[str, Any]:
    payload = {key: protocol.get(key) for key in ("id", "project_id", "title", "random_seeds", "metrics", "validation_strategy", "test_strategy", "hyperparameters", "reproducibility")}
    payload["version"] = protocol.get("version")
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    return {"protocol_id": protocol["id"], "project_id": protocol["project_id"], "protocol_version": protocol.get("version"), "protocol_fingerprint": digest}


def set_path(config: dict[str, Any], dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    cursor = config
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            raise ConfigurationError(f"Cannot set {dotted_path}: {part} is not a mapping")
        cursor = child
    cursor[parts[-1]] = deepcopy(value)


def get_path(config: Mapping[str, Any], dotted_path: str, default: Any = None) -> Any:
    cursor: Any = config
    for part in dotted_path.split("."):
        if not isinstance(cursor, Mapping) or part not in cursor:
            return default
        cursor = cursor[part]
    return cursor


def json_ready(value: Any) -> Any:
    return sanitize_for_json(value)


def write_json(path: str | Path, payload: Any) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(json_ready(payload), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(destination)
    return destination


def write_csv(path: str | Path, rows: list[Mapping[str, Any]]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        for column in frame.columns:
            frame[column] = frame[column].map(lambda item: json.dumps(json_ready(item), sort_keys=True) if isinstance(item, (dict, list, tuple)) else item)
    frame.to_csv(destination, index=False)
    return destination


def validate_report(report: Any) -> None:
    if not report.valid:
        raise DataValidationError("; ".join(report.errors))


__all__ = [
    "dataset_identity", "frame_fingerprint", "get_path", "json_ready", "load_raw_frame", "protocol_binding",
    "set_path", "split_configuration", "split_signature", "validate_report", "write_csv", "write_json",
]
