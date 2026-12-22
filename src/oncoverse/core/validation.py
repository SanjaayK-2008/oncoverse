import operator
from numbers import Integral

import numpy as np


def as_float_array(
    values,
    *,
    name: str = "array",
    ndim: int | tuple[int, ...] | None = None,
    allow_nan: bool = False,
    allow_inf: bool = False,
) -> np.ndarray:
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a regular numeric array") from exc

    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real numeric values")

    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain real numeric values") from exc

    if array.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if ndim is not None:
        allowed = (ndim,) if isinstance(ndim, Integral) else tuple(ndim)
        if array.ndim not in allowed:
            expected = " or ".join(str(dimension) for dimension in allowed)
            raise ValueError(f"{name} must have {expected} dimensions")
    if not allow_nan and np.isnan(array).any():
        raise ValueError(f"{name} must not contain missing values")
    if not allow_inf and np.isinf(array).any():
        raise ValueError(f"{name} must not contain infinite values")

    return array


def _normalize_axis(array: np.ndarray, axis: int | None) -> int | None:
    if axis is None:
        return None
    if isinstance(axis, (bool, np.bool_)):
        raise ValueError("axis must be an integer or None")
    try:
        normalized = operator.index(axis)
    except TypeError as exc:
        raise ValueError("axis must be an integer or None") from exc
    if not -array.ndim <= normalized < array.ndim:
        raise ValueError(f"axis {normalized} is out of bounds for a {array.ndim}D array")
    return normalized % array.ndim


def _validate_ddof(ddof: int, count: int) -> int:
    if isinstance(ddof, (bool, np.bool_)) or not isinstance(ddof, Integral):
        raise ValueError("ddof must be a non-negative integer")
    value = int(ddof)
    if value < 0 or value >= count:
        raise ValueError("ddof must be non-negative and smaller than the observation count")
    return value
