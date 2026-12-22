from __future__ import annotations

from numbers import Real

import numpy as np

from ..core.exceptions import ConfigurationError
from .arrays import as_float_array


def _check_features(transformer: Any, X: Any, *, allow_nan: bool = False) -> np.ndarray:
    values = as_float_array(X, name="X", ndim=2, allow_nan=allow_nan)
    if not hasattr(transformer, "n_features_in_"):
        raise RuntimeError("Transformer must be fitted before use")
    if values.shape[1] != transformer.n_features_in_:
        raise ValueError(f"X has {values.shape[1]} features, expected {transformer.n_features_in_}")
    return values


class MinMaxScaler:
    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)):
        if not isinstance(feature_range, (tuple, list)) or len(feature_range) != 2:
            raise ValueError("feature_range must contain exactly two finite values")
        if any(isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) for value in feature_range):
            raise ValueError("feature_range values must be finite real numbers")
        if feature_range[0] >= feature_range[1]:
            raise ValueError("feature_range minimum must be smaller than maximum")
        self.feature_range = (float(feature_range[0]), float(feature_range[1]))

    def fit(self, X: Any, y: Any = None) -> "MinMaxScaler":
        values = as_float_array(X, name="X", ndim=2)
        self.n_features_in_ = values.shape[1]
        self.data_min_ = values.min(axis=0)
        self.data_max_ = values.max(axis=0)
        self.data_range_ = self.data_max_ - self.data_min_
        feature_min, feature_max = self.feature_range
        self.scale_ = np.divide(feature_max - feature_min, self.data_range_, out=np.zeros_like(self.data_range_), where=self.data_range_ != 0)
        self.min_ = feature_min - self.data_min_ * self.scale_
        return self

    def transform(self, X: Any) -> np.ndarray:
        values = _check_features(self, X)
        return values * self.scale_ + self.min_

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X: Any) -> np.ndarray:
        values = _check_features(self, X)
        result = np.empty_like(values)
        nonconstant = self.data_range_ != 0
        result[:, nonconstant] = (values[:, nonconstant] - self.min_[nonconstant]) / self.scale_[nonconstant]
        result[:, ~nonconstant] = self.data_min_[~nonconstant]
        return result


class StandardScaler:
    def __init__(self, *, ddof: int = 0):
        if isinstance(ddof, bool) or not isinstance(ddof, int) or ddof < 0:
            raise ValueError("ddof must be a non-negative integer")
        self.ddof = ddof

    def fit(self, X: Any, y: Any = None) -> "StandardScaler":
        values = as_float_array(X, name="X", ndim=2)
        if self.ddof >= values.shape[0]:
            raise ValueError("ddof must be smaller than the number of observations")
        self.n_features_in_ = values.shape[1]
        self.mean_ = values.mean(axis=0)
        self.var_ = values.var(axis=0, ddof=self.ddof)
        self.scale_ = np.sqrt(self.var_)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: Any) -> np.ndarray:
        return (_check_features(self, X) - self.mean_) / self.scale_

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X: Any) -> np.ndarray:
        return _check_features(self, X) * self.scale_ + self.mean_


class MissingValueImputer:
    def __init__(self, strategy: str = "mean", fill_value: float | None = None):
        if strategy not in {"mean", "median", "constant"}:
            raise ValueError("strategy must be mean, median, or constant")
        if strategy == "constant" and (fill_value is None or isinstance(fill_value, bool) or not isinstance(fill_value, Real) or not np.isfinite(fill_value)):
            raise ValueError("constant strategy requires a finite numeric fill_value")
        self.strategy = strategy
        self.fill_value = float(fill_value) if fill_value is not None else None

    def fit(self, X: Any, y: Any = None) -> "MissingValueImputer":
        values = as_float_array(X, name="X", ndim=2, allow_nan=True)
        self.n_features_in_ = values.shape[1]
        if self.strategy == "constant":
            self.statistics_ = np.full(values.shape[1], self.fill_value, dtype=float)
            return self
        all_missing = np.isnan(values).all(axis=0)
        if all_missing.any():
            raise ValueError("Cannot impute all-missing columns with mean or median; use a constant strategy")
        statistics = np.nanmean(values, axis=0) if self.strategy == "mean" else np.nanmedian(values, axis=0)
        self.statistics_ = statistics
        return self

    def transform(self, X: Any) -> np.ndarray:
        values = _check_features(self, X, allow_nan=True)
        return np.where(np.isnan(values), self.statistics_, values)

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        return self.fit(X, y).transform(X)
