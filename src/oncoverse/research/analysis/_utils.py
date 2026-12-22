from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import json
import math
from numbers import Integral
import re
from typing import Any

import numpy as np
import pandas as pd

from ...core.exceptions import DataValidationError
from ...core.statistics import summary_statistics
from ...integrations.datasets.workflow import identify_columns

MISSING_LABEL = "<missing>"
NO_BIOLOGICAL_INTERPRETATION = (
    "Descriptive analysis only: differences, associations, and warnings do not establish "
    "biological, clinical, or causal significance."
)

_ROLE_PATTERNS: dict[str, tuple[str, ...]] = {
    "patient": ("patient", "subject", "participant", "individual", "person"),
    "sample": ("sample", "specimen", "biosample"),
    "session": ("session", "visit", "timepoint", "encounter"),
    "cohort": ("cohort", "study", "trial", "arm", "group"),
    "site": ("site", "center", "centre", "institution", "hospital"),
    "batch": ("batch", "plate", "run", "flowcell", "lane", "extraction_batch"),
    "acquisition_source": ("acquisition", "scanner", "instrument", "device", "platform", "source"),
    "timestamp": ("timestamp", "datetime", "date", "time", "follow_up"),
}


@dataclass
class Partition:
    name: str
    frame: pd.DataFrame
    indices: np.ndarray | None = None


def as_frame(data: Any, *, columns: Sequence[Any] | None = None) -> pd.DataFrame:
    """Convert supported tabular input without changing the caller's data."""
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, np.ndarray):
        if data.ndim != 2:
            raise DataValidationError("Tabular analysis requires a two-dimensional array")
        names = list(columns) if columns is not None else [f"feature_{index}" for index in range(data.shape[1])]
        if len(names) != data.shape[1]:
            raise DataValidationError("Array column names must match the number of array columns")
        frame = pd.DataFrame(data, columns=names)
    else:
        raise DataValidationError("Analysis requires a pandas DataFrame or two-dimensional NumPy array")
    if frame.columns.has_duplicates:
        raise DataValidationError("Analysis requires unique column names")
    return frame


def resolve_column(frame: pd.DataFrame, column: Any, *, name: str = "column") -> Any:
    if isinstance(column, bool):
        raise DataValidationError(f"{name} must name a column, not a boolean")
    if isinstance(column, Integral):
        position = int(column)
        if position < 0 or position >= frame.shape[1]:
            raise DataValidationError(f"{name} position {position} is out of range")
        return frame.columns[position]
    if column not in frame.columns:
        raise DataValidationError(f"{name} '{column}' is not present in the data")
    return column


def resolve_columns(
    frame: pd.DataFrame,
    columns: Any | None,
    *,
    name: str = "columns",
    allow_empty: bool = True,
) -> list[Any]:
    if columns is None:
        return []
    if isinstance(columns, (str, Integral)) and not isinstance(columns, bool):
        requested = [columns]
    elif isinstance(columns, Sequence) and not isinstance(columns, (bytes, bytearray)):
        requested = list(columns)
    else:
        raise DataValidationError(f"{name} must be a column name or a sequence of column names")
    resolved: list[Any] = []
    for item in requested:
        column = resolve_column(frame, item, name=name)
        if column not in resolved:
            resolved.append(column)
    if not allow_empty and not resolved:
        raise DataValidationError(f"{name} must contain at least one column")
    return resolved


def _normalized_name(column: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_")


def infer_roles(
    frame: pd.DataFrame,
    *,
    target: Any | None = None,
    feature_columns: Sequence[Any] | None = None,
) -> dict[str, list[Any]]:
    """Infer data roles from existing dataset workflow heuristics plus local names."""
    target_column = None if target is None else resolve_column(frame, target, name="target")
    workflow = identify_columns(frame, target=None if target_column is None else str(target_column))
    roles: dict[str, list[Any]] = {
        "patient": [], "sample": [], "session": [], "cohort": [], "site": [],
        "batch": [], "acquisition_source": [], "timestamp": [], "group": [],
        "identifier": [], "target": [], "feature": [],
    }
    for column in frame.columns:
        normalized = _normalized_name(column)
        assigned = False
        for role, words in _ROLE_PATTERNS.items():
            if any(word in normalized for word in words):
                roles[role].append(column)
                if role in {"patient", "sample", "session", "cohort", "site", "batch", "acquisition_source"}:
                    roles["group"].append(column)
                assigned = True
                break
        generic_id = (
            normalized in {"id", "index", "record_id", "sample_id"}
            or normalized.endswith("_id")
            or normalized.endswith("_identifier")
        )
        if not assigned and generic_id:
            roles["identifier"].append(column)
            assigned = True
        if column == target_column:
            roles["target"].append(column)
            assigned = True
        if not assigned:
            roles["feature"].append(column)
    # Preserve workflow candidates for conventional trial/run identifiers.
    for role, key in (("session", "trial_columns"), ("timestamp", "timestamp_columns")):
        for column in workflow.get(key, []):
            if column not in roles[role]:
                roles[role].append(column)
    if target_column is not None and target_column not in roles["target"]:
        roles["target"].append(target_column)
    if feature_columns is not None:
        roles["feature"] = resolve_columns(frame, feature_columns, name="feature_columns", allow_empty=False)
    else:
        excluded = set(roles["target"] + roles["group"] + roles["timestamp"] + roles["identifier"])
        roles["feature"] = [column for column in frame.columns if column not in excluded]
    for role in roles:
        roles[role] = list(dict.fromkeys(roles[role]))
    return roles


def json_safe(value: Any) -> Any:
    """Return a JSON-compatible value, using null for undefined numbers."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, pd.Series):
        return json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return [json_safe(item) for item in items]
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        return json_safe(value.item())
    return str(value)


def assert_json_serializable(report: Mapping[str, Any]) -> None:
    json.dumps(json_safe(report), allow_nan=False)


def warning(
    code: str,
    message: str,
    *,
    severity: str = "warning",
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "evidence": json_safe(dict(evidence or {})),
    }


def label_key(value: Any) -> str:
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            return MISSING_LABEL
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        value = value.item()
    return str(value)


def count_values(values: Any, *, dropna: bool = False) -> dict[str, dict[str, Any]]:
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    counts = series.value_counts(dropna=dropna, sort=True)
    total = int(counts.sum())
    result: dict[str, dict[str, Any]] = {}
    for value, count in counts.items():
        key = label_key(value)
        if key in result:
            key = f"{key} [{type(value).__name__}]"
        result[key] = {"count": int(count), "proportion": float(count / total) if total else None}
    return result


def numeric_summary(values: Any, *, quantiles: Sequence[float] = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> dict[str, Any]:
    try:
        array = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return {"count": 0, "status": "not_numeric"}
    array = array[np.isfinite(array)]
    count = int(array.size)
    if not count:
        return {"count": 0, "status": "undefined"}
    base = summary_statistics(array, axis=None, ddof=0 if count == 1 else 1)
    result = {key: json_safe(value) for key, value in base.items()}
    result.update({
        "status": "ok",
        "sem": float(np.std(array, ddof=1) / np.sqrt(count)) if count > 1 else None,
        "unique": int(np.unique(array).size),
        "quantiles": {str(q): float(np.quantile(array, q)) for q in quantiles},
    })
    return result


def numeric_matrix(frame: pd.DataFrame, columns: Sequence[Any]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame(index=frame.index)
    numeric = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan)


def _canonical_cell(value: Any) -> Any:
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            return ("__missing__",)
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return ("__datetime__", value.isoformat())
    if isinstance(value, float) and value == 0.0:
        value = 0.0
    if isinstance(value, (str, int, float, bool)) or value is None:
        return ("__scalar__", value)
    return ("__repr__", repr(value))


def row_tokens(frame: pd.DataFrame) -> list[tuple[Any, ...]]:
    return [tuple(_canonical_cell(value) for value in row) for row in frame.itertuples(index=False, name=None)]


def duplicate_token_groups(tokens: Sequence[tuple[Any, ...]]) -> dict[tuple[Any, ...], list[int]]:
    groups: dict[tuple[Any, ...], list[int]] = {}
    for position, token in enumerate(tokens):
        groups.setdefault(token, []).append(position)
    return {token: positions for token, positions in groups.items() if len(positions) > 1}


def token_overlap(
    left: Sequence[tuple[Any, ...]],
    right: Sequence[tuple[Any, ...]],
) -> tuple[int, list[dict[str, Any]]]:
    right_lookup: dict[tuple[Any, ...], list[int]] = {}
    for position, token in enumerate(right):
        right_lookup.setdefault(token, []).append(position)
    evidence: list[dict[str, Any]] = []
    for left_position, token in enumerate(left):
        for right_position in right_lookup.get(token, []):
            evidence.append({"left_position": int(left_position), "right_position": int(right_position)})
    return len(evidence), evidence


def row_references(frame: pd.DataFrame, positions: Sequence[int], *, limit: int = 20) -> list[dict[str, Any]]:
    references: list[dict[str, Any]] = []
    for position in list(positions)[: max(0, int(limit))]:
        index = frame.index[int(position)]
        if isinstance(index, np.generic):
            index = index.item()
        references.append({"position": int(position), "index": json_safe(index)})
    return references


def aligned_vector(values: Any, n_samples: int, *, name: str) -> np.ndarray:
    if values is None:
        raise DataValidationError(f"{name} is required")
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must be a regular one-dimensional array") from exc
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or len(array) != n_samples:
        raise DataValidationError(f"{name} must contain one value per sample ({n_samples})")
    return array


def _index_array(values: Any, n_samples: int, *, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or len(array) != n_samples:
        raise DataValidationError(f"{name} must contain one value per sample ({n_samples})")
    return array


def resolve_partitions(
    *,
    data: Any | None = None,
    partitions: Mapping[str, Any] | None = None,
    train: Any | None = None,
    validation: Any | None = None,
    test: Any | None = None,
    train_indices: Any | None = None,
    validation_indices: Any | None = None,
    test_indices: Any | None = None,
) -> dict[str, Partition]:
    """Resolve named frames/arrays or positional indices into one representation."""
    aliases = {"val": "validation", "valid": "validation", "dev": "validation"}
    supplied = {"train": train, "validation": validation, "test": test}
    direct = {key: value for key, value in supplied.items() if value is not None}
    mapped: dict[str, Any] = {}
    if partitions is not None:
        if not isinstance(partitions, Mapping):
            raise DataValidationError("partitions must map partition names to frames or arrays")
        for key, value in partitions.items():
            name = aliases.get(str(key).lower(), str(key).lower())
            if name in mapped:
                raise DataValidationError(f"Partition '{name}' was supplied more than once")
            mapped[name] = value
    overlap = set(direct) & set(mapped)
    if overlap:
        raise DataValidationError(f"Partitions supplied twice: {sorted(overlap)}")
    mapped.update(direct)
    if not mapped:
        raise DataValidationError("At least one train, validation, or test partition is required")

    index_values = {
        "train": train_indices,
        "validation": validation_indices,
        "test": test_indices,
    }
    specified_indices = {key: value for key, value in index_values.items() if value is not None}
    if specified_indices and direct:
        raise DataValidationError("Supply partition frames or indices, not both")
    if specified_indices and data is None:
        raise DataValidationError("data is required when partition indices are supplied")
    base = as_frame(data) if data is not None else None
    if base is None and not mapped:
        raise DataValidationError("data or explicit partition frames are required")

    resolved: dict[str, Partition] = {}
    if specified_indices:
        assert base is not None
        for name in ("train", "validation", "test"):
            if name not in specified_indices:
                continue
            raw = np.asarray(specified_indices[name])
            if raw.dtype == bool:
                if raw.ndim != 1 or len(raw) != len(base):
                    raise DataValidationError(f"{name}_indices boolean mask has the wrong length")
                indices = np.flatnonzero(raw)
            else:
                if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
                    raise DataValidationError(f"{name}_indices must be a one-dimensional integer array")
                indices = raw.astype(int)
                if np.any(indices < 0) or np.any(indices >= len(base)):
                    raise DataValidationError(f"{name}_indices contains an out-of-range position")
            resolved[name] = Partition(name, base.iloc[indices].copy(), indices)
    else:
        for name, value in mapped.items():
            resolved[name] = Partition(name, as_frame(value))
    return resolved


def metadata_values(
    value: Any,
    partitions: Mapping[str, Partition],
    *,
    name: str,
) -> dict[str, np.ndarray]:
    """Resolve aligned vectors, either globally with indices or per partition."""
    if value is None:
        return {}
    if isinstance(value, Mapping) and any(str(key).lower() in partitions for key in value):
        output: dict[str, np.ndarray] = {}
        for key, item in value.items():
            partition_name = {"val": "validation", "valid": "validation"}.get(str(key).lower(), str(key).lower())
            if partition_name not in partitions:
                raise DataValidationError(f"Unknown partition '{key}' in {name}")
            output[partition_name] = aligned_vector(item, len(partitions[partition_name].frame), name=f"{name}.{partition_name}")
        return output
    vector = np.asarray(value)
    if vector.ndim != 1:
        raise DataValidationError(f"{name} must be one-dimensional or a partition mapping")
    output = {}
    for partition_name, partition in partitions.items():
        if partition.indices is None:
            raise DataValidationError(f"A shared {name} array requires index-based partitions")
        output[partition_name] = vector[partition.indices]
    return output


def normalize_group_columns(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [str(item) for item in value]
    raise DataValidationError("group columns must be a string or a sequence of strings")


def finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def most_common(items: Sequence[Any], limit: int = 20) -> list[dict[str, Any]]:
    counts = Counter(items)
    return [
        {"value": json_safe(item), "count": int(count)}
        for item, count in counts.most_common(max(0, int(limit)))
    ]


__all__ = [
    "MISSING_LABEL", "NO_BIOLOGICAL_INTERPRETATION", "Partition", "aligned_vector",
    "as_frame", "assert_json_serializable", "count_values", "duplicate_token_groups",
    "finite_or_none", "infer_roles", "json_safe", "label_key", "metadata_values",
    "most_common", "normalize_group_columns", "numeric_matrix", "numeric_summary",
    "resolve_column", "resolve_columns", "resolve_partitions", "row_references",
    "row_tokens", "token_overlap", "warning",
]
