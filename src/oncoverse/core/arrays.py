from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def as_float_array(values: Any, *, name: str = "values", ndim: int | None = None, allow_nan: bool = False) -> np.ndarray:
    try:
        source = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric array") from exc
    if np.iscomplexobj(source):
        raise ValueError(f"{name} must contain real numeric values")
    try:
        result = np.array(source, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if result.ndim == 0:
        raise ValueError(f"{name} must be an array, not a scalar")
    if result.size == 0:
        raise ValueError(f"{name} must not be empty")
    if ndim is not None and result.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions, got {result.ndim}")
    if np.isinf(result).any():
        raise ValueError(f"{name} contains infinite values")
    if not allow_nan and np.isnan(result).any():
        raise ValueError(f"{name} contains missing values")
    return result


def matrix_multiply(left: Any, right: Any) -> np.ndarray | float:
    a = as_float_array(left, name="left")
    b = as_float_array(right, name="right")
    if a.ndim == 1 and b.ndim == 1:
        if a.shape != b.shape:
            raise ValueError("matrix_multiply received incompatible vector dimensions")
        return float(a @ b)
    if a.ndim == 1:
        if b.ndim != 2 or a.shape[0] != b.shape[0]:
            raise ValueError("matrix_multiply received incompatible dimensions")
    elif a.ndim == 2 and b.ndim == 1:
        if a.shape[1] != b.shape[0]:
            raise ValueError("matrix_multiply received incompatible dimensions")
    elif a.ndim == 2 and b.ndim == 2:
        if a.shape[1] != b.shape[0]:
            raise ValueError("matrix_multiply received incompatible dimensions")
    else:
        raise ValueError("matrix_multiply supports vectors and matrices only")
    return a @ b


def l2_normalize(values: Any, *, axis: int | None = None) -> np.ndarray:
    array = as_float_array(values, name="values")
    if array.ndim not in (1, 2):
        raise ValueError("l2_normalize supports one- or two-dimensional arrays")
    if axis is not None:
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise ValueError("axis must be an integer or None")
        if axis not in (0, 1, -1, -2):
            raise ValueError("axis is out of bounds")
        actual_axis = axis % array.ndim
        if array.ndim == 1 and actual_axis != 0:
            raise ValueError("axis is out of bounds")
    else:
        actual_axis = 1 if array.ndim == 2 else None
    scale = np.max(np.abs(array), axis=actual_axis, keepdims=True)
    safe_scale = np.where(scale == 0, 1.0, scale)
    scaled = array / safe_scale
    norm = np.sqrt(np.sum(scaled * scaled, axis=actual_axis, keepdims=True))
    normalized = scaled / np.where(norm == 0, 1.0, norm)
    return normalized.reshape(array.shape) if axis is None else normalized


def cosine_similarity(left: Any, right: Any = None) -> np.ndarray:
    a = as_float_array(left, name="left")
    b = a if right is None else as_float_array(right, name="right")
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("cosine_similarity supports vectors and matrices")
    if a.shape[1] != b.shape[1]:
        raise ValueError("cosine_similarity inputs must have the same number of features")
    return l2_normalize(a, axis=1) @ l2_normalize(b, axis=1).T


def covariance_matrix(values: Any, *, ddof: int = 0) -> np.ndarray:
    array = as_float_array(values, name="values", ndim=2)
    if isinstance(ddof, bool) or not isinstance(ddof, int) or ddof < 0 or ddof >= array.shape[0]:
        raise ValueError("ddof must be a non-negative integer smaller than the observation count")
    centered = array - array.mean(axis=0, keepdims=True)
    return centered.T @ centered / (array.shape[0] - ddof)


def correlation_matrix(values: Any) -> np.ndarray:
    array = as_float_array(values, name="values", ndim=2)
    if array.shape[0] < 2:
        raise ValueError("correlation_matrix requires at least two observations")
    scales = array.std(axis=0, ddof=0)
    safe_scales = np.where(scales == 0, 1.0, scales)
    standardized = (array - array.mean(axis=0, keepdims=True)) / safe_scales
    result = standardized.T @ standardized / array.shape[0]
    constant = scales == 0
    result[constant, :] = 0.0
    result[:, constant] = 0.0
    np.fill_diagonal(result, np.where(constant, 0.0, 1.0))
    return np.clip(result, -1.0, 1.0)
