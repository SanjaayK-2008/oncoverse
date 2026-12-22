from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from .conversion import validate_xy
from .contracts import ModelAdapter, register_adapter
from .lazy import OptionalDependencyError, require


def _keras_backend():
    """Prefer standalone Keras 3, then use TensorFlow's bundled Keras."""
    try:
        return require("keras")
    except OptionalDependencyError as keras_error:
        try:
            tensorflow = require("tensorflow")
        except OptionalDependencyError:
            raise keras_error
        backend = getattr(tensorflow, "keras", None)
        if backend is None:
            raise keras_error
        return backend


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def create_keras_model(
    layer_sizes,
    input_dim: int,
    output_dim: int,
    task: str = "classification",
):
    """Create a Keras 3 Sequential model; callers compile it through the adapter."""
    keras = _keras_backend()
    input_dim = _positive_int(input_dim, "input_dim")
    output_dim = _positive_int(output_dim, "output_dim")
    if isinstance(layer_sizes, (str, bytes)):
        raise TypeError("layer_sizes must be an iterable of positive integers")
    try:
        hidden_sizes = [_positive_int(size, "layer size") for size in layer_sizes]
    except TypeError as exc:
        raise TypeError("layer_sizes must be an iterable of positive integers") from exc
    task = str(task).lower()
    if task in ("binary", "classification") and output_dim == 1:
        activation = "sigmoid"
    elif task in ("multiclass", "classification"):
        activation = "softmax"
    elif task == "regression":
        activation = "linear"
    else:
        raise ValueError("task must be 'classification', 'binary', 'multiclass', or 'regression'")
    layers = [keras.Input(shape=(input_dim,))]
    layers.extend(keras.layers.Dense(size, activation="relu") for size in hidden_sizes)
    layers.append(keras.layers.Dense(output_dim, activation=activation))
    return keras.Sequential(layers)


class KerasModelAdapter(ModelAdapter):
    """ModelAdapter for local Keras 3 models and .keras checkpoint files."""

    def __init__(
        self,
        model: Any,
        *,
        task: str = "classification",
        optimizer: str | Any = "adam",
        metrics=None,
    ):
        keras = _keras_backend()
        if not isinstance(model, keras.Model):
            raise TypeError("model must be a Keras Model")
        task = str(task).lower()
        if task not in ("classification", "binary", "multiclass", "regression"):
            raise ValueError("task must be 'classification', 'binary', 'multiclass', or 'regression'")
        if not isinstance(optimizer, str) and not callable(optimizer) and not hasattr(optimizer, "learning_rate"):
            raise TypeError("optimizer must be a name, factory, or Keras optimizer object")
        self.model = model
        self.task = task
        self.optimizer = optimizer
        self.metrics = metrics
        self.history: dict[str, list[float]] = {}
        self.epoch = 0

    @property
    def history_(self):
        return self.history

    def _output_dim(self) -> int:
        shape = self.model.output_shape
        if isinstance(shape, list):
            shape = shape[0]
        return int(shape[-1])

    def _optimizer(self, learning_rate: float):
        keras = _keras_backend()
        if not isinstance(self.optimizer, str):
            return self.optimizer
        names = {
            "adam": "Adam", "adamw": "AdamW", "sgd": "SGD",
            "rmsprop": "RMSprop", "adagrad": "Adagrad", "adadelta": "Adadelta",
        }
        key = self.optimizer.lower()
        if key not in names:
            raise ValueError(f"unknown Keras optimizer {self.optimizer!r}")
        return getattr(keras.optimizers, names[key])(learning_rate=learning_rate)

    def fit(
        self,
        X,
        y=None,
        epochs: int = 1,
        batch_size: int = 32,
        shuffle: bool = True,
        learning_rate: float = 1e-3,
        validation_split: float = 0.0,
        verbose: int = 0,
        **kwargs,
    ):
        keras = _keras_backend()
        values, targets = validate_xy(X, y)
        if targets is None:
            raise ValueError("y is required for training")
        epochs = _positive_int(epochs, "epochs")
        batch_size = _positive_int(batch_size, "batch_size")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        if not 0 <= validation_split < 1:
            raise ValueError("validation_split must be in [0, 1)")
        output_dim = self._output_dim()
        if self.task == "regression":
            loss = "mse"
        elif self.task == "binary" or (self.task == "classification" and output_dim == 1):
            loss = "binary_crossentropy"
        elif targets.ndim == 1 or targets.shape[-1] == 1:
            loss = "sparse_categorical_crossentropy"
        else:
            loss = "categorical_crossentropy"
        metrics = self.metrics
        if metrics is None:
            metrics = ["mse"] if self.task == "regression" else ["accuracy"]
        self.model.compile(optimizer=self._optimizer(float(learning_rate)), loss=loss, metrics=metrics)
        result = self.model.fit(
            values,
            targets,
            epochs=epochs,
            batch_size=batch_size,
            shuffle=shuffle,
            validation_split=validation_split,
            verbose=verbose,
            **kwargs,
        )
        self.history = result.history
        self.epoch += epochs
        return self

    def predict(self, X, batch_size: int = 32, **kwargs) -> np.ndarray:
        values = validate_xy(X)[0]
        batch_size = _positive_int(batch_size, "batch_size")
        return np.asarray(self.model.predict(values, batch_size=batch_size, **kwargs))

    def predict_proba(self, X, batch_size: int = 32, **kwargs) -> np.ndarray | None:
        if self.task == "regression":
            return None
        return self.predict(X, batch_size=batch_size, **kwargs)

    def feature_importances(self):
        return None

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        if destination.suffix.lower() != ".keras":
            raise ValueError("Keras checkpoints must use the .keras extension")
        if not destination.parent.is_dir():
            raise FileNotFoundError(f"checkpoint directory does not exist: {destination.parent}")
        self.model.save(str(destination))

    @classmethod
    def load(cls, path: str | Path, *, task: str = "classification", **kwargs):
        source = Path(path)
        if source.suffix.lower() != ".keras":
            raise ValueError("Keras checkpoints must use the .keras extension")
        if not source.is_file():
            raise FileNotFoundError(f"Keras checkpoint does not exist: {source}")
        keras = _keras_backend()
        model = keras.models.load_model(str(source), **kwargs)
        return cls(model, task=task)


register_adapter("keras", KerasModelAdapter)


__all__ = ["KerasModelAdapter", "create_keras_model"]
