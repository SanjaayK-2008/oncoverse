from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from ..core.validation import as_float_array
from .lazy import require


def to_numpy(data: Any, *, dtype=None, copy: bool = False) -> np.ndarray:
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        data = data.detach().cpu().numpy()
        copy = True
    elif hasattr(data, "to_numpy"):
        data = data.to_numpy(copy=copy)
    elif type(data).__module__.startswith("scipy.sparse") and hasattr(data, "toarray"):
        data = data.toarray()
    return np.array(data, dtype=dtype, copy=copy) if copy else np.asarray(data, dtype=dtype)


def to_dataframe(data: Any, *, columns: Iterable | None = None, index: Iterable | None = None):
    pandas = require("pandas")
    values = to_numpy(data)
    column_names = list(columns) if columns is not None else None
    if column_names is not None and len(column_names) != values.shape[-1]:
        raise ValueError("columns must match the final data dimension")
    return pandas.DataFrame(values, columns=column_names, index=index)


def to_tensor(data: Any, *, dtype=None, device: str = "cpu"):
    torch = require("torch")
    values = to_numpy(data, dtype=dtype)
    return torch.as_tensor(values, device=device)


def feature_matrix(data: Any, *, name: str = "X", ndim: int | tuple[int, ...] = (1, 2), allow_nan: bool = False) -> np.ndarray:
    values = to_numpy(data)
    if values.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain numeric values")
    return as_float_array(values, name=name, ndim=ndim, allow_nan=allow_nan)


def validate_xy(X: Any, y: Any = None, *, allow_nan: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    values = feature_matrix(X, allow_nan=allow_nan)
    if y is None:
        return values, None
    try:
        targets = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a regular one- or two-dimensional array") from exc
    if targets.ndim not in (1, 2) or targets.shape[0] != values.shape[0]:
        raise ValueError("y must have one or two dimensions and align with X rows")
    if not allow_nan and (np.issubdtype(targets.dtype, np.number) and not np.isfinite(targets).all()):
        raise ValueError("y must not contain missing or infinite numeric values")
    return values, targets


def as_3d_image(image: Any) -> np.ndarray:
    values = np.asarray(image)
    if values.ndim == 2:
        values = values[..., None]
    if values.ndim != 3:
        raise ValueError("image must have shape (height, width) or (height, width, channels)")
    return values


def concatenate_modalities(modalities: Iterable[Any], *, axis: int = 1, weights=None) -> np.ndarray:
    arrays = [feature_matrix(values, name=f"modality_{index}", ndim=2) for index, values in enumerate(modalities)]
    if not arrays:
        raise ValueError("at least one modality is required")
    if len({array.shape[0] for array in arrays}) != 1:
        raise ValueError("all modalities must have the same number of samples")
    if weights is not None:
        scales = np.asarray(weights, dtype=float)
        if scales.shape != (len(arrays),):
            raise ValueError("weights must contain one value per modality")
        arrays = [array * scale for array, scale in zip(arrays, scales)]
    return np.concatenate(arrays, axis=axis)


__all__ = [
    "as_3d_image", "concatenate_modalities", "feature_matrix", "to_dataframe",
    "to_numpy", "to_tensor", "validate_xy",
]
