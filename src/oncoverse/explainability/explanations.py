from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import os
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np


def _json_safe(value: Any) -> Any:
    """Return a JSON-compatible representation without losing array structure."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return _json_safe(value.detach().cpu().numpy())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


def _feature_name_list(values: Sequence[Any] | np.ndarray | None) -> list[str] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise ValueError("feature_names must be a sequence of names, not a string")
    try:
        names = list(values)
    except TypeError as exc:
        raise ValueError("feature_names must be a sequence of names") from exc
    return [str(name) for name in names]


@dataclass
class Explanation:
    """A model attribution array and the context needed to interpret it."""

    values: np.ndarray
    base_values: np.ndarray | float | None = None
    feature_names: list[str] | None = None
    kind: str = "feature_importance"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            array = np.asarray(self.values)
        except (TypeError, ValueError) as exc:
            raise ValueError("values must be a regular NumPy-compatible array") from exc
        if array.ndim == 0:
            raise ValueError("values must have at least one dimension")
        self.values = array
        if self.base_values is not None:
            try:
                self.base_values = np.asarray(self.base_values)
            except (TypeError, ValueError) as exc:
                raise ValueError("base_values must be a NumPy-compatible array or scalar") from exc
        self.feature_names = _feature_name_list(self.feature_names)
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind must be a non-empty string")
        self.kind = self.kind.strip()
        if self.metadata is None:
            self.metadata = {}
        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        self.metadata = dict(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        """Export all fields as JSON-safe Python values."""
        return {
            "values": _json_safe(self.values),
            "base_values": _json_safe(self.base_values),
            "feature_names": _json_safe(self.feature_names),
            "kind": self.kind,
            "metadata": _json_safe(self.metadata),
        }

    def export_json(self, path: str | os.PathLike[str]) -> Path:
        """Write the explanation as standards-compliant JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        return destination

    def export_csv(self, path: str | os.PathLike[str]) -> Path:
        """Write attribution values in long form, retaining sample/output axes."""
        pandas = _import_pandas()
        array = np.asarray(self.values)
        feature_axis: int | None = None
        if array.ndim == 1 and self.feature_names is not None and len(self.feature_names) == array.size:
            feature_axis = 0
        elif array.ndim >= 2 and self.feature_names is not None and len(self.feature_names) == array.shape[1]:
            feature_axis = 1

        rows: list[dict[str, Any]] = []
        for index in np.ndindex(array.shape):
            row: dict[str, Any] = {}
            if feature_axis is not None:
                row["feature"] = self.feature_names[index[feature_axis]]
                for axis, coordinate in enumerate(index):
                    if axis == feature_axis:
                        continue
                    if array.ndim == 2:
                        row["sample"] = int(coordinate)
                    elif array.ndim == 3:
                        row["sample" if axis == 0 else "output"] = int(coordinate)
                    else:
                        row[f"axis_{axis}"] = int(coordinate)
            elif array.ndim == 1:
                row["index"] = int(index[0])
            elif array.ndim == 2:
                row["sample"] = int(index[0])
                row["feature_index"] = int(index[1])
            elif array.ndim == 3:
                row["sample"] = int(index[0])
                row["row"] = int(index[1])
                row["column"] = int(index[2])
            else:
                names = ("output", "sample", "row", "column")
                for axis, coordinate in enumerate(index):
                    row[names[axis] if axis < len(names) else f"axis_{axis}"] = int(coordinate)
            row["value"] = _json_safe(array[index])

            base = self.base_values
            if base is not None:
                if base.ndim == 0:
                    row["base_value"] = _json_safe(base.item())
                elif base.ndim == 1 and array.ndim >= 1 and base.shape[0] == array.shape[0]:
                    row["base_value"] = _json_safe(base[index[0]])
                elif base.ndim == 1 and array.ndim == 3 and base.shape[0] == array.shape[2]:
                    row["base_value"] = _json_safe(base[index[2]])
                elif base.ndim == 2 and base.shape[0] == array.shape[0]:
                    output_index = index[2] if array.ndim >= 3 else 0
                    if output_index < base.shape[1]:
                        row["base_value"] = _json_safe(base[index[0], output_index])
            rows.append(row)

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        pandas.DataFrame(rows).to_csv(destination, index=False)
        return destination

    def summary(self) -> str:
        """Return a concise, non-causal description of the attribution array."""
        text = f"{self.kind}: values shape {self.values.shape}"
        if self.base_values is not None:
            text += f", base values shape {self.base_values.shape}"

        vector: np.ndarray | None = None
        if self.values.ndim == 1:
            vector = self.values
        elif self.values.ndim == 2:
            vector = np.mean(np.abs(self.values), axis=0)
        elif self.values.ndim == 3 and self.kind.lower().startswith("shap"):
            vector = np.mean(np.abs(self.values), axis=(0, 2))
        if vector is not None and vector.size and np.issubdtype(vector.dtype, np.number):
            finite = np.abs(vector[np.isfinite(vector)])
            if finite.size:
                text += f", mean absolute value {float(finite.mean()):.6g}"
            if self.feature_names is not None and len(self.feature_names) == vector.size:
                order = np.argsort(-np.abs(vector), kind="stable")[:5]
                top = ", ".join(
                    f"{self.feature_names[int(index)]}={float(vector[index]):.6g}" for index in order
                )
                text += f"; largest magnitudes: {top}"
        return text


def _import_pandas() -> Any:
    try:
        import pandas as pandas
    except ImportError as exc:  # pragma: no cover - pandas is a declared dependency
        raise ImportError("CSV explanation export requires pandas") from exc
    return pandas


def _aggregate_feature_values(
    explanation: Explanation | np.ndarray,
    *,
    feature_names: Sequence[Any] | None = None,
) -> tuple[np.ndarray, list[str]]:
    names = feature_names
    kind = ""
    if isinstance(explanation, Explanation):
        values = explanation.values
        names = explanation.feature_names if names is None else names
        kind = explanation.kind.lower()
    else:
        values = np.asarray(explanation)
    if np.iscomplexobj(values):
        raise ValueError("attribution values must be real numeric values")
    try:
        numeric = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("attribution values must be numeric") from exc

    if numeric.ndim == 1:
        vector = numeric
    elif numeric.ndim == 2:
        vector = np.mean(np.abs(numeric), axis=0)
    elif numeric.ndim == 3 and (kind.startswith("shap") or (names is not None and len(names) == numeric.shape[1])):
        vector = np.mean(np.abs(numeric), axis=(0, 2))
    else:
        raise ValueError("expected one value per feature, a sample-by-feature matrix, or SHAP values")
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError("feature attribution values must be non-empty and finite")
    labels = _feature_name_list(names)
    if labels is None:
        labels = [f"feature_{index}" for index in range(vector.size)]
    if len(labels) != vector.size:
        raise ValueError("feature_names must match the number of feature attribution values")
    return vector, labels


def _new_agg_figure(*, figsize: tuple[float, float]) -> tuple[Any, Any]:
    """Create an Agg canvas without importing pyplot or changing its backend."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize)
    FigureCanvasAgg(figure)
    return figure, figure.subplots()


def plot_feature_importance(
    explanation: Explanation | np.ndarray,
    path: str | os.PathLike[str],
    *,
    feature_names: Sequence[Any] | None = None,
    top_n: int = 20,
    title: str | None = None,
    color: str = "tab:blue",
) -> Path:
    """Save a horizontal plot of mean absolute feature attribution magnitudes."""
    if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    vector, labels = _aggregate_feature_values(explanation, feature_names=feature_names)
    order = np.argsort(-np.abs(vector), kind="stable")[: int(top_n)]
    selected = vector[order]
    selected_labels = [labels[int(index)] for index in order]
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    height = max(3.0, 0.32 * len(order) + 1.4)
    figure, axes = _new_agg_figure(figsize=(8.0, height))
    try:
        positions = np.arange(len(order))
        axes.barh(positions, selected, color=color)
        axes.set_yticks(positions, labels=selected_labels)
        axes.invert_yaxis()
        axes.set_xlabel("Attribution magnitude")
        axes.set_title(title or ("Feature attribution importance" if not isinstance(explanation, Explanation) else explanation.kind))
        axes.grid(axis="x", alpha=0.2)
        figure.tight_layout()
        figure.savefig(destination, bbox_inches="tight")
    finally:
        figure.clear()
    return destination


__all__ = ["Explanation", "plot_feature_importance"]
