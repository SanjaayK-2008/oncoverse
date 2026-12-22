from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..core.exceptions import ConfigurationError, ModelError
from ..core.registry import MODEL_REGISTRY
from .base import BaseModel


class SklearnModel(BaseModel):
    model_kind = "sklearn"

    def __init__(self, estimator: Any, *, name: str, task: str = "classification"):
        if task not in {"classification", "regression"}:
            raise ConfigurationError("task must be classification or regression")
        self.estimator = estimator
        self.name = name
        self.task = task
        self.supports_probability = hasattr(estimator, "predict_proba") or (task == "regression" and hasattr(estimator, "predict"))
        self.n_features_in_ = None

    def fit(self, X: Any, y: Any = None, **kwargs: Any) -> "SklearnModel":
        if y is None:
            raise ModelError("Supervised model fitting requires targets")
        self.estimator.fit(X, y, **kwargs)
        self.n_features_in_ = getattr(self.estimator, "n_features_in_", np.asarray(X).shape[1])
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator.predict(X))

    def predict_proba(self, X: Any) -> np.ndarray:
        if not hasattr(self.estimator, "predict_proba"):
            raise ModelError(f"{self.name} does not support probability predictions")
        return np.asarray(self.estimator.predict_proba(X))

    def decision_function(self, X: Any) -> np.ndarray:
        if not hasattr(self.estimator, "decision_function"):
            raise ModelError(f"{self.name} does not expose a decision function")
        return np.asarray(self.estimator.decision_function(X))

    @property
    def classes_(self):
        return getattr(self.estimator, "classes_", None)

    def get_params(self, *, deep: bool = True) -> dict[str, Any]:
        return self.estimator.get_params(deep=deep)


def _pairs(classification: Any, regression: Any) -> tuple[Any, Any]:
    return classification, regression


def create_sklearn_model(name: str, *, task: str = "classification", params: dict[str, Any] | None = None, random_state: int = 42) -> SklearnModel:
    options = dict(params or {})
    options.setdefault("random_state", random_state)
    name = name.lower()
    if task == "classification":
        factories = {
            "logistic_regression": LogisticRegression,
            "svm": SVC,
            "random_forest": RandomForestClassifier,
            "gradient_boosting": GradientBoostingClassifier,
            "extra_trees": ExtraTreesClassifier,
            "knn": KNeighborsClassifier,
            "decision_tree": DecisionTreeClassifier,
            "naive_bayes": GaussianNB,
            "hist_gradient_boosting": HistGradientBoostingClassifier,
        }
    else:
        factories = {
            "logistic_regression": Ridge,
            "svm": SVR,
            "random_forest": RandomForestRegressor,
            "gradient_boosting": GradientBoostingRegressor,
            "extra_trees": ExtraTreesRegressor,
            "knn": KNeighborsRegressor,
            "decision_tree": DecisionTreeRegressor,
            "hist_gradient_boosting": HistGradientBoostingRegressor,
        }
    if name not in factories:
        raise ConfigurationError(f"Unknown sklearn model '{name}'. Available: {', '.join(sorted(factories))}")
    if name == "logistic_regression":
        if task == "classification":
            options.setdefault("max_iter", 2000)
            options.setdefault("class_weight", None)
        else:
            options.pop("class_weight", None)
    if name == "svm" and task == "classification":
        options.setdefault("probability", True)
    if name in {"knn", "naive_bayes"}:
        options.pop("random_state", None)
    estimator = factories[name](**options)
    return SklearnModel(estimator, name=name, task=task)


for _name in ("logistic_regression", "svm", "random_forest", "gradient_boosting", "extra_trees", "knn", "decision_tree", "naive_bayes", "hist_gradient_boosting"):
    MODEL_REGISTRY.register(_name, lambda name=_name, **kwargs: create_sklearn_model(name, **kwargs), kind="sklearn", task="classification/regression")

__all__ = ["SklearnModel", "create_sklearn_model"]
