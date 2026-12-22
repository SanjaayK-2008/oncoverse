from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral, Real
from typing import Any

import numpy as np

from .conversion import feature_matrix, to_numpy, validate_xy
from .contracts import EstimatorModelAdapter
from .lazy import import_api, require


def _column_list(columns: Any, name: str) -> list[Any]:
    if columns is None:
        return []
    if isinstance(columns, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of column labels, not a string")
    try:
        result = list(columns)
    except TypeError as exc:
        raise TypeError(f"{name} must be a sequence of column labels") from exc
    try:
        unique = set(result)
    except TypeError as exc:
        raise ValueError(f"{name} must contain hashable column labels") from exc
    if len(unique) != len(result):
        raise ValueError(f"{name} must not contain duplicate columns")
    return result


def build_preprocessor(
    numeric_columns: Any,
    categorical_columns: Any = (),
    imputer_strategy: str = "median",
    *,
    numeric_imputer: str | None = None,
) -> Any:
    """Build column-wise imputation, scaling, and one-hot encoding pipelines."""
    pipeline = import_api("scikit-learn", "pipeline.Pipeline")
    imputer = import_api("scikit-learn", "impute.SimpleImputer")
    scaler = import_api("scikit-learn", "preprocessing.StandardScaler")
    encoder = import_api("scikit-learn", "preprocessing.OneHotEncoder")
    transformer = import_api("scikit-learn", "compose.ColumnTransformer")
    numeric = _column_list(numeric_columns, "numeric_columns")
    categorical = _column_list(categorical_columns, "categorical_columns")
    if set(numeric) & set(categorical):
        raise ValueError("numeric_columns and categorical_columns must not overlap")
    if not numeric and not categorical:
        raise ValueError("at least one numeric or categorical column is required")
    strategy = numeric_imputer if numeric_imputer is not None else imputer_strategy
    if strategy not in {"mean", "median", "most_frequent", "constant"}:
        raise ValueError("imputer_strategy must be mean, median, most_frequent, or constant")
    transformers = []
    if numeric:
        transformers.append(
            ("numeric", pipeline([("imputer", imputer(strategy=strategy)), ("scaler", scaler())]), numeric)
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                pipeline(
                    [
                        ("imputer", imputer(strategy="most_frequent")),
                        ("encoder", encoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    return transformer(transformers, remainder="drop")


def make_estimator(
    task: str,
    name: str = "auto",
    random_state: int = 42,
    **kwargs: Any,
) -> Any:
    """Construct a native estimator for a supported tabular task."""
    if not isinstance(task, str) or not isinstance(name, str):
        raise TypeError("task and name must be strings")
    selected_task = task.lower().replace("-", "_")
    if selected_task == "anomaly_detection":
        selected_task = "anomaly"
    if selected_task not in {"classification", "regression", "clustering", "anomaly"}:
        raise ValueError("task must be classification, regression, clustering, or anomaly")
    selected_name = name.lower().replace("-", "_")
    aliases = {
        "logistic_regression": "logistic",
        "logit": "logistic",
        "rf": "random_forest",
        "randomforest": "random_forest",
        "random_forest_classifier": "random_forest",
        "random_forest_regressor": "random_forest",
        "k_means": "kmeans",
        "isolationforest": "isolation_forest",
    }
    selected_name = aliases.get(selected_name, selected_name)
    if selected_name == "auto":
        selected_name = {
            "classification": "logistic",
            "regression": "random_forest",
            "clustering": "kmeans",
            "anomaly": "isolation_forest",
        }[selected_task]
    paths = {
        ("classification", "logistic"): "linear_model.LogisticRegression",
        ("classification", "svc"): "svm.SVC",
        ("classification", "random_forest"): "ensemble.RandomForestClassifier",
        ("regression", "random_forest"): "ensemble.RandomForestRegressor",
        ("clustering", "kmeans"): "cluster.KMeans",
        ("clustering", "dbscan"): "cluster.DBSCAN",
        ("clustering", "isolation_forest"): "ensemble.IsolationForest",
        ("anomaly", "isolation_forest"): "ensemble.IsolationForest",
    }
    try:
        path = paths[(selected_task, selected_name)]
    except KeyError as exc:
        raise ValueError(f"Estimator {name!r} does not support task {task!r}") from exc
    estimator_class = import_api("scikit-learn", path)
    params = dict(kwargs)
    if selected_name in {"logistic", "svc", "random_forest", "kmeans", "isolation_forest"}:
        params.setdefault("random_state", random_state)
    if selected_name == "kmeans":
        params.setdefault("n_init", "auto")
    return estimator_class(**params)


def _is_frame(X: Any) -> bool:
    return hasattr(X, "columns") and hasattr(X, "shape") and not isinstance(X, np.ndarray)


def _is_missing_scalar(value: Any) -> bool:
    if value is None or type(value).__name__ in {"NAType", "NaTType"}:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(value))
    return False


def _target_array(y: Any, n_samples: int) -> np.ndarray:
    try:
        targets = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a regular one- or two-dimensional array") from exc
    if targets.ndim not in {1, 2} or targets.shape[0] != n_samples or targets.size == 0:
        raise ValueError("y must be non-empty and align with X rows")
    if targets.dtype.kind == "c":
        raise ValueError("y must contain real or categorical labels")
    if targets.dtype.kind in "biuf" and not np.isfinite(targets).all():
        raise ValueError("y must not contain missing or infinite values")
    if targets.dtype.kind not in "biuf" and any(_is_missing_scalar(value) for value in targets.flat):
        raise ValueError("y must not contain missing values")
    return targets


def _validate_tabular_data(X: Any, y: Any = None, *, allow_nan: bool = True):
    if not _is_frame(X):
        values, targets = validate_xy(X, y, allow_nan=allow_nan)
        return values, None if targets is None else _target_array(targets, values.shape[0])
    if len(X.shape) != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X frame must be non-empty and two-dimensional")
    columns = list(X.columns)
    try:
        duplicated = len(set(columns)) != len(columns)
    except TypeError as exc:
        raise ValueError("X frame columns must be hashable") from exc
    if duplicated:
        raise ValueError("X frame must not contain duplicate columns")
    targets = None if y is None else _target_array(y, X.shape[0])
    try:
        raw = to_numpy(X)
    except (TypeError, ValueError) as exc:
        raise ValueError("X frame must contain regular scalar values") from exc
    for value in raw.flat:
        if isinstance(value, (complex, np.complexfloating)):
            raise ValueError("X must contain real values")
        if _is_missing_scalar(value):
            if not allow_nan:
                raise ValueError("X must not contain missing values")
        elif isinstance(value, (float, np.floating)) and np.isinf(value):
            raise ValueError("X must not contain infinite values")
    return X, targets


class _TabularEstimatorAdapter(EstimatorModelAdapter):
    """Estimator adapter that preserves frames and supports backend feature-importance methods."""

    def fit(self, X: Any, y: Any = None, **kwargs: Any):
        values, targets = _validate_tabular_data(X, y, allow_nan=self.allow_nan)
        self.estimator.fit(values, targets, **kwargs)
        return self

    def predict(self, X: Any, **kwargs: Any) -> np.ndarray:
        values = _validate_tabular_data(X, allow_nan=self.allow_nan)[0]
        predictor = getattr(self.estimator, "predict", None)
        if predictor is None and hasattr(self.estimator, "fit_predict"):
            predictor = self.estimator.fit_predict
        if predictor is None:
            raise AttributeError("estimator does not expose predict or fit_predict")
        return to_numpy(predictor(values, **kwargs))

    def predict_proba(self, X: Any, **kwargs: Any) -> np.ndarray | None:
        if not hasattr(self.estimator, "predict_proba"):
            return None
        values = _validate_tabular_data(X, allow_nan=self.allow_nan)[0]
        return to_numpy(self.estimator.predict_proba(values, **kwargs))

    def feature_importances(self) -> np.ndarray | None:
        values = super().feature_importances()
        if values is None:
            getter = getattr(self.estimator, "get_feature_importance", None)
            values = None if getter is None else getter()
        return None if values is None else to_numpy(values)


def train_estimator(
    X: Any,
    y: Any = None,
    task: str = "classification",
    name: str = "auto",
    random_state: int = 42,
    *,
    return_adapter: bool = True,
    fit_params: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Fit an estimator and return its adapter or the native fitted estimator."""
    if not isinstance(return_adapter, (bool, np.bool_)):
        raise ValueError("return_adapter must be boolean")
    if fit_params is not None and not isinstance(fit_params, Mapping):
        raise TypeError("fit_params must be a mapping or None")
    estimator = make_estimator(task, name=name, random_state=random_state, **kwargs)
    adapter = _TabularEstimatorAdapter(estimator, allow_nan=True)
    normalized_task = task.lower().replace("-", "_")
    fit_target = None if normalized_task in {"clustering", "anomaly", "anomaly_detection"} else y
    adapter.fit(X, fit_target, **({} if fit_params is None else dict(fit_params)))
    return adapter if return_adapter else adapter.estimator


def select_features(
    X: Any,
    y: Any = None,
    k: int | str = 5,
    method: str = "f_classif",
    threshold: float = 0.0,
) -> np.ndarray:
    """Select features by variance or a univariate classification/regression score."""
    if not isinstance(method, str):
        raise TypeError("method must be a string")
    selected = method.lower().replace("-", "_")
    if selected == "variance":
        values = feature_matrix(X, name="X", ndim=2)
        if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, Real):
            raise ValueError("threshold must be a finite non-negative number")
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be a finite non-negative number")
        selector = import_api("scikit-learn", "feature_selection.VarianceThreshold")(
            threshold=float(threshold)
        )
        return np.asarray(selector.fit_transform(values))
    if selected not in {"f_classif", "f_regression"}:
        raise ValueError("method must be 'variance', 'f_classif', or 'f_regression'")
    values, targets = validate_xy(X, y)
    if targets.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if isinstance(k, str):
        if k != "all":
            raise ValueError("k must be a positive integer or 'all'")
    elif isinstance(k, (bool, np.bool_)) or not isinstance(k, Integral):
        raise ValueError("k must be a positive integer or 'all'")
    elif int(k) < 1 or int(k) > values.shape[1]:
        raise ValueError("k must be between one and the number of features")
    score = import_api("scikit-learn", f"feature_selection.{selected}")
    selector = import_api("scikit-learn", "feature_selection.SelectKBest")(
        score_func=score, k="all" if k == "all" else int(k)
    )
    return np.asarray(selector.fit_transform(values, targets))


def _label_vector(values: Any, name: str) -> np.ndarray:
    try:
        labels = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a regular one-dimensional array") from exc
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    return _target_array(labels, labels.shape[0])


def classification_metrics(
    y_true: Any,
    y_pred: Any,
    probabilities: Any = None,
    *,
    average: str | None = None,
) -> dict[str, Any]:
    """Compute classification scores and optional probability AUC/log loss."""
    metrics = import_api("scikit-learn", "metrics")
    true = _label_vector(y_true, "y_true")
    pred = _label_vector(y_pred, "y_pred")
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must be aligned")
    try:
        classes = np.unique(np.concatenate((true, pred)))
    except (TypeError, ValueError) as exc:
        raise ValueError("classification labels must be mutually comparable") from exc
    selected_average = average
    if selected_average is None:
        selected_average = "binary" if classes.size == 2 and np.isin(classes, [0, 1]).all() else "weighted"
    result: dict[str, Any] = {
        "accuracy": float(metrics.accuracy_score(true, pred)),
        "precision": float(metrics.precision_score(true, pred, average=selected_average, zero_division=0)),
        "recall": float(metrics.recall_score(true, pred, average=selected_average, zero_division=0)),
        "f1": float(metrics.f1_score(true, pred, average=selected_average, zero_division=0)),
        "confusion_matrix": metrics.confusion_matrix(true, pred, labels=classes).tolist(),
        "labels": classes.tolist(),
    }
    if probabilities is None:
        return result
    try:
        probs = np.asarray(probabilities, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("probabilities must be numeric") from exc
    if probs.ndim not in {1, 2} or probs.shape[0] != true.shape[0]:
        raise ValueError("probabilities must have shape (n_samples,) or (n_samples, n_classes)")
    if not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("probabilities must be finite values in [0, 1]")
    if probs.ndim == 2 and (probs.shape[1] == 0 or (probs.shape[1] > 1 and not np.allclose(probs.sum(axis=1), 1))):
        raise ValueError("multi-column probabilities must contain classes and sum to one per row")
    true_classes = np.unique(true)
    if true_classes.size < 2:
        result.update(roc_auc=None, log_loss=None)
        return result
    if probs.ndim == 1 or probs.shape[1] == 1:
        if true_classes.size != 2:
            raise ValueError("one-dimensional probabilities require a binary target")
        positive = probs if probs.ndim == 1 else probs[:, 0]
        full_probs = np.column_stack((1 - positive, positive))
        result["roc_auc"] = float(metrics.roc_auc_score(true, positive))
    else:
        if probs.shape[1] != true_classes.size:
            raise ValueError("probability columns must match the sorted classes in y_true")
        full_probs = probs
        if true_classes.size == 2:
            result["roc_auc"] = float(metrics.roc_auc_score(true, probs[:, 1]))
        else:
            result["roc_auc"] = float(
                metrics.roc_auc_score(
                    true, probs, multi_class="ovr", average="weighted", labels=true_classes
                )
            )
    result["log_loss"] = float(metrics.log_loss(true, full_probs, labels=true_classes))
    return result


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, and R-squared for aligned targets."""
    metrics = import_api("scikit-learn", "metrics")
    true = _label_vector(y_true, "y_true")
    pred = _label_vector(y_pred, "y_pred")
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must be aligned")
    if true.size < 2:
        raise ValueError("at least two samples are required for R-squared")
    mse = float(metrics.mean_squared_error(true, pred))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(metrics.mean_absolute_error(true, pred)),
        "r2": float(metrics.r2_score(true, pred)),
    }


def clustering_metrics(X: Any, labels: Any, y_true: Any = None) -> dict[str, Any]:
    """Compute cluster counts, noise, silhouette, and optional adjusted Rand score."""
    metrics = import_api("scikit-learn", "metrics")
    values = feature_matrix(X, name="X", ndim=2)
    predicted = _label_vector(labels, "labels")
    if predicted.shape[0] != values.shape[0]:
        raise ValueError("labels must align with X rows")
    noise = predicted == -1 if predicted.dtype.kind in "biuf" else np.zeros(predicted.shape, dtype=bool)
    kept_values = values[~noise]
    kept_labels = predicted[~noise]
    n_clusters = int(np.unique(kept_labels).size)
    result: dict[str, Any] = {
        "n_clusters": n_clusters,
        "n_noise": int(noise.sum()),
        "silhouette": None,
        "adjusted_rand": None,
    }
    if 2 <= n_clusters < kept_values.shape[0]:
        result["silhouette"] = float(metrics.silhouette_score(kept_values, kept_labels))
    if y_true is not None:
        reference = _label_vector(y_true, "y_true")
        if reference.shape != predicted.shape:
            raise ValueError("y_true must align with labels")
        result["adjusted_rand"] = float(metrics.adjusted_rand_score(reference, predicted))
    return result


def cross_validate_model(
    estimator: Any,
    X: Any,
    y: Any = None,
    *,
    cv: Any = 5,
    scoring: Any = None,
    groups: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run sklearn cross-validation and return its native result dictionary."""
    if not hasattr(estimator, "fit"):
        raise TypeError("estimator must expose fit")
    values, targets = _validate_tabular_data(X, y, allow_nan=True)
    group_values = None
    if groups is not None:
        group_values = np.asarray(groups)
        if group_values.ndim != 1 or group_values.shape[0] != values.shape[0]:
            raise ValueError("groups must be one-dimensional and align with X rows")
    cross_validate = import_api("scikit-learn", "model_selection.cross_validate")
    return cross_validate(
        estimator, values, targets, groups=group_values, cv=cv, scoring=scoring, **kwargs
    )


def tune_model(
    estimator: Any,
    X: Any,
    y: Any,
    param_grid: Mapping[str, Any] | None = None,
    *,
    param_distributions: Mapping[str, Any] | None = None,
    method: str = "grid",
    cv: Any = 3,
    scoring: Any = None,
    n_iter: int = 10,
    random_state: int = 42,
    groups: Any = None,
    **kwargs: Any,
) -> Any:
    """Fit GridSearchCV or RandomizedSearchCV and return the native search object."""
    if not hasattr(estimator, "fit"):
        raise TypeError("estimator must expose fit")
    if y is None:
        raise ValueError("y is required for hyperparameter tuning")
    if not isinstance(method, str) or method.lower() not in {"grid", "random"}:
        raise ValueError("method must be 'grid' or 'random'")
    selected = method.lower()
    parameters = param_grid if selected == "grid" else param_distributions
    if parameters is None:
        parameters = param_distributions if selected == "grid" else param_grid
    if not isinstance(parameters, Mapping) or not parameters:
        raise ValueError("a non-empty parameter mapping is required")
    if selected == "random" and (
        isinstance(n_iter, (bool, np.bool_)) or not isinstance(n_iter, Integral) or n_iter < 1
    ):
        raise ValueError("n_iter must be a positive integer")
    values, targets = _validate_tabular_data(X, y, allow_nan=True)
    group_values = None
    if groups is not None:
        group_values = np.asarray(groups)
        if group_values.ndim != 1 or group_values.shape[0] != values.shape[0]:
            raise ValueError("groups must be one-dimensional and align with X rows")
    if selected == "grid":
        search_class = import_api("scikit-learn", "model_selection.GridSearchCV")
        search = search_class(estimator, parameters, cv=cv, scoring=scoring, **kwargs)
    else:
        search_class = import_api("scikit-learn", "model_selection.RandomizedSearchCV")
        search = search_class(
            estimator,
            parameters,
            cv=cv,
            scoring=scoring,
            n_iter=int(n_iter),
            random_state=random_state,
            **kwargs,
        )
    return search.fit(values, targets, groups=group_values)


def make_boosting_model(
    backend: str,
    task: str = "classification",
    random_state: int = 42,
    **kwargs: Any,
) -> EstimatorModelAdapter:
    """Return an estimator adapter for XGBoost, LightGBM, or CatBoost."""
    if not isinstance(backend, str) or not isinstance(task, str):
        raise TypeError("backend and task must be strings")
    selected_backend = backend.lower().replace("-", "_")
    selected_task = task.lower()
    if selected_task not in {"classification", "regression"}:
        raise ValueError("task must be 'classification' or 'regression'")
    prefixes = {"xgboost": "XGB", "lightgbm": "LGBM", "catboost": "CatBoost"}
    if selected_backend not in prefixes:
        raise ValueError("backend must be 'xgboost', 'lightgbm', or 'catboost'")
    suffix = "Classifier" if selected_task == "classification" else "Regressor"
    model_class = import_api(selected_backend, f"{prefixes[selected_backend]}{suffix}")
    params = dict(kwargs)
    params.setdefault("random_state", random_state)
    if selected_backend == "catboost":
        params.setdefault("verbose", False)
        params.setdefault("allow_writing_files", False)
    return _TabularEstimatorAdapter(model_class(**params), allow_nan=True)


def resample_data(
    X: Any,
    y: Any,
    sampler: str = "smote",
    random_state: int = 42,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample binary or multiclass data with SMOTE or RandomUnderSampler."""
    if not isinstance(sampler, str):
        raise TypeError("sampler must be a string")
    selected = sampler.lower().replace("-", "_")
    paths = {
        "smote": "over_sampling.SMOTE",
        "random_under_sampler": "under_sampling.RandomUnderSampler",
        "randomundersampler": "under_sampling.RandomUnderSampler",
        "undersample": "under_sampling.RandomUnderSampler",
    }
    if selected not in paths:
        raise ValueError("sampler must be 'smote' or 'random_under_sampler'")
    require("imbalanced-learn")
    values, targets = validate_xy(X, y)
    if targets.ndim != 1 or np.unique(targets).size < 2:
        raise ValueError("y must be one-dimensional and contain at least two classes")
    sampler_class = import_api("imbalanced-learn", paths[selected])
    params = dict(kwargs)
    params.setdefault("random_state", random_state)
    resampled_X, resampled_y = sampler_class(**params).fit_resample(values, targets)
    return np.asarray(resampled_X), np.asarray(resampled_y)


__all__ = [
    "build_preprocessor", "classification_metrics", "clustering_metrics",
    "cross_validate_model", "make_boosting_model", "make_estimator",
    "regression_metrics", "resample_data", "select_features", "train_estimator",
    "tune_model",
]
