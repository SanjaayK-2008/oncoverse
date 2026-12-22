from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import importlib
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from .conversion import to_numpy, validate_xy


@dataclass
class Prediction:
    values: np.ndarray
    probabilities: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TrainableModel(Protocol):
    def fit(self, X, y=None, **kwargs): ...
    def predict(self, X, **kwargs): ...
    def save(self, path: str | Path) -> None: ...
    @classmethod
    def load(cls, path: str | Path, **kwargs): ...


class ModelAdapter(ABC):
    @abstractmethod
    def fit(self, X, y=None, **kwargs): ...

    @abstractmethod
    def predict(self, X, **kwargs) -> np.ndarray: ...

    def predict_proba(self, X, **kwargs) -> np.ndarray | None:
        return None

    def feature_importances(self) -> np.ndarray | None:
        return None

    @abstractmethod
    def save(self, path: str | Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path, **kwargs): ...


class EstimatorModelAdapter(ModelAdapter):
    def __init__(self, estimator, *, allow_nan: bool = False):
        self.estimator = estimator
        self.allow_nan = allow_nan

    def fit(self, X, y=None, **kwargs):
        values, targets = validate_xy(X, y, allow_nan=self.allow_nan)
        self.estimator.fit(values, targets, **kwargs)
        return self

    def predict(self, X, **kwargs) -> np.ndarray:
        values = validate_xy(X, allow_nan=self.allow_nan)[0]
        return to_numpy(self.estimator.predict(values, **kwargs))

    def predict_proba(self, X, **kwargs) -> np.ndarray | None:
        if not hasattr(self.estimator, "predict_proba"):
            return None
        values = validate_xy(X, allow_nan=self.allow_nan)[0]
        return to_numpy(self.estimator.predict_proba(values, **kwargs))

    def feature_importances(self) -> np.ndarray | None:
        values = getattr(self.estimator, "feature_importances_", None)
        if values is None and hasattr(self.estimator, "coef_"):
            values = self.estimator.coef_
        return None if values is None else to_numpy(values)

    def save(self, path: str | Path) -> None:
        try:
            joblib = importlib.import_module("joblib")
        except ImportError as exc:
            raise ImportError("scikit-learn serialization requires its joblib dependency") from exc
        joblib.dump(self.estimator, path)

    @classmethod
    def load(cls, path: str | Path, **kwargs):
        try:
            joblib = importlib.import_module("joblib")
        except ImportError as exc:
            raise ImportError("scikit-learn serialization requires its joblib dependency") from exc
        return cls(joblib.load(path), **kwargs)


_ADAPTER_FACTORIES: dict[str, Callable[..., ModelAdapter]] = {}


def register_adapter(name: str, factory: Callable[..., ModelAdapter] | None = None):
    def decorator(adapter_factory):
        if not callable(adapter_factory):
            raise TypeError("adapter factory must be callable")
        _ADAPTER_FACTORIES[name] = adapter_factory
        return adapter_factory
    return decorator(factory) if factory is not None else decorator


def create_adapter(name: str, model: Any, **kwargs) -> ModelAdapter:
    try:
        factory = _ADAPTER_FACTORIES[name]
    except KeyError as exc:
        raise KeyError(f"Unknown model adapter {name!r}; registered adapters: {list_model_adapters()}") from exc
    adapter = factory(model, **kwargs)
    if not isinstance(adapter, ModelAdapter):
        raise TypeError("adapter factories must return a ModelAdapter")
    return adapter


def list_model_adapters() -> list[str]:
    return sorted(_ADAPTER_FACTORIES)


register_adapter("estimator", EstimatorModelAdapter)


__all__ = [
    "EstimatorModelAdapter", "ModelAdapter", "Prediction", "TrainableModel",
    "create_adapter", "list_model_adapters", "register_adapter",
]
