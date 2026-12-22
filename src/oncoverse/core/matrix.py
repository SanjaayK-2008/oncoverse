import numpy as np

from .validation import _normalize_axis, _validate_ddof, as_float_array


def l2_normalize(values, axis: int | None = -1) -> np.ndarray:
    array = as_float_array(values, name="values", ndim=(1, 2))
    normalized_axis = _normalize_axis(array, axis)
    magnitudes = np.max(np.abs(array), axis=normalized_axis, keepdims=True)
    scaled = np.divide(
        array,
        magnitudes,
        out=np.zeros_like(array),
        where=magnitudes != 0,
    )
    norms = np.linalg.norm(scaled, axis=normalized_axis, keepdims=True)
    return np.divide(scaled, norms, out=np.zeros_like(scaled), where=norms != 0)


def matrix_multiply(left, right) -> np.ndarray | float:
    left_array = as_float_array(left, name="left", ndim=(1, 2))
    right_array = as_float_array(right, name="right", ndim=(1, 2))
    try:
        return np.matmul(left_array, right_array)
    except ValueError as exc:
        raise ValueError("left and right have incompatible matrix dimensions") from exc


def cosine_similarity(left, right=None) -> np.ndarray:
    left_array = as_float_array(left, name="left", ndim=2)
    right_array = left_array if right is None else as_float_array(right, name="right", ndim=2)
    if left_array.shape[1] != right_array.shape[1]:
        raise ValueError("left and right must have the same number of features")
    normalized_left = l2_normalize(left_array, axis=1)
    normalized_right = l2_normalize(right_array, axis=1)
    similarities = matrix_multiply(normalized_left, normalized_right.T)
    return np.clip(similarities, -1.0, 1.0)


def covariance_matrix(values, ddof: int = 0) -> np.ndarray:
    array = as_float_array(values, name="values", ndim=2)
    validated_ddof = _validate_ddof(ddof, array.shape[0])
    centered = array - array.mean(axis=0)
    return centered.T @ centered / (array.shape[0] - validated_ddof)


def correlation_matrix(values) -> np.ndarray:
    array = as_float_array(values, name="values", ndim=2)
    if array.shape[0] < 2:
        raise ValueError("correlation_matrix requires at least two observations")
    centered = array - array.mean(axis=0)
    products = centered.T @ centered
    norms = np.sqrt(np.diag(products))
    denominators = np.outer(norms, norms)
    correlations = np.divide(
        products,
        denominators,
        out=np.zeros_like(products),
        where=denominators != 0,
    )
    return np.clip(correlations, -1.0, 1.0)
