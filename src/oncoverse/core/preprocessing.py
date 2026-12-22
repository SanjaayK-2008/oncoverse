import numpy as np

from .validation import _validate_ddof, as_float_array


class MinMaxScaler:
    def __init__(self, feature_range=(0.0, 1.0)):
        try:
            bounds = np.asarray(feature_range)
        except (TypeError, ValueError) as exc:
            raise ValueError("feature_range must contain two finite numbers") from exc
        if bounds.shape != (2,) or np.iscomplexobj(bounds):
            raise ValueError("feature_range must contain two finite numbers")
        try:
            lower, upper = bounds.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("feature_range must contain two finite numbers") from exc
        lower, upper = float(lower), float(upper)
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            raise ValueError("feature_range must be finite and strictly increasing")

        self.feature_range = (lower, upper)
        self.data_min_: np.ndarray | None = None
        self.data_max_: np.ndarray | None = None
        self.data_range_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.min_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def fit(self, X):
        values = as_float_array(X, name="X", ndim=2)
        self.data_min_ = values.min(axis=0)
        self.data_max_ = values.max(axis=0)
        self.data_range_ = self.data_max_ - self.data_min_
        width = self.feature_range[1] - self.feature_range[0]
        self.scale_ = np.ones_like(self.data_range_)
        np.divide(
            width,
            self.data_range_,
            out=self.scale_,
            where=self.data_range_ != 0,
        )
        self.min_ = self.feature_range[0] - self.data_min_ * self.scale_
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        if self.scale_ is None:
            raise RuntimeError("MinMaxScaler must be fitted before transform")
        values = as_float_array(X, name="X", ndim=2)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data")
        return values * self.scale_ + self.min_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        if self.scale_ is None:
            raise RuntimeError("MinMaxScaler must be fitted before inverse_transform")
        values = as_float_array(X, name="X", ndim=2)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data")
        restored = np.empty_like(values)
        nonconstant = self.data_range_ != 0
        restored[:, nonconstant] = (
            values[:, nonconstant] - self.min_[nonconstant]
        ) / self.scale_[nonconstant]
        restored[:, ~nonconstant] = self.data_min_[~nonconstant]
        return restored


class StandardScaler:
    def __init__(self, ddof: int = 0):
        if isinstance(ddof, (bool, np.bool_)) or not isinstance(ddof, (int, np.integer)):
            raise ValueError("ddof must be a non-negative integer")
        if ddof < 0:
            raise ValueError("ddof must be a non-negative integer")
        self.ddof = int(ddof)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def fit(self, X):
        values = as_float_array(X, name="X", ndim=2)
        _validate_ddof(self.ddof, values.shape[0])
        self.mean_ = values.mean(axis=0)
        scale = values.std(axis=0, ddof=self.ddof)
        self.scale_ = np.where(scale == 0, 1.0, scale)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform")
        values = as_float_array(X, name="X", ndim=2)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data")
        return (values - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("StandardScaler must be fitted before inverse_transform")
        values = as_float_array(X, name="X", ndim=2)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data")
        return values * self.scale_ + self.mean_
