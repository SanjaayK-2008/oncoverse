from __future__ import annotations

from typing import Any

from ..core.exceptions import ConfigurationError, ModelError
from ..core.registry import MODEL_REGISTRY
from . import ml_models, neural_networks
from .architectures import AttentionMLP, ImageCNN, ResidualMLP
from .base import BaseModel
from .neural_networks import BaseNeuralModel, MLP


def _neural_factory(model_class: type[BaseNeuralModel]):
    def factory(*, input_dim: int | None = None, output_dim: int | None = None, params: dict[str, Any] | None = None, **kwargs: Any):
        if input_dim is None or output_dim is None:
            raise ModelError(f"{model_class.__name__} requires input_dim and output_dim")
        options = dict(params or {})
        options.update(kwargs)
        return model_class(input_dim, output_dim, **options)
    return factory


for _name, _class in (("mlp", MLP), ("attention_mlp", AttentionMLP), ("residual_mlp", ResidualMLP), ("image_cnn", ImageCNN)):
    MODEL_REGISTRY.register(_name, _neural_factory(_class), kind="torch", task="classification/regression")


def create_model(
    config: str | dict[str, Any],
    *,
    input_dim: int | None = None,
    output_dim: int | None = None,
    task: str | None = None,
    seed: int = 42,
    params: dict[str, Any] | None = None,
) -> BaseModel | BaseNeuralModel:
    if isinstance(config, str):
        name = config
        params = dict(params or {})
    elif isinstance(config, dict):
        name = config.get("name")
        params = {**dict(config.get("params", {})), **dict(params or {})}
    else:
        raise ConfigurationError("Model config must be a registry name or mapping")
    if not name:
        raise ConfigurationError("Model configuration requires a name")
    name = str(name).lower()
    if name in {"logistic_regression", "svm", "random_forest", "gradient_boosting", "extra_trees", "knn", "decision_tree", "naive_bayes", "hist_gradient_boosting"}:
        return ml_models.create_sklearn_model(name, task=task or params.pop("task", "classification"), params=params, random_state=seed)
    if name in {"mlp", "attention_mlp", "residual_mlp", "image_cnn"}:
        neural_task = task or params.pop("task", "classification")
        factory = MODEL_REGISTRY.get(name)
        return factory(input_dim=input_dim, output_dim=output_dim, params=params, task=neural_task)
    try:
        factory = MODEL_REGISTRY.get(name)
    except KeyError as exc:
        raise ConfigurationError(f"Unknown model '{name}'") from exc
    return factory(params=params, input_dim=input_dim, output_dim=output_dim, task=task, seed=seed)


def available_models() -> dict[str, dict[str, Any]]:
    return MODEL_REGISTRY.describe()


def load_model_from_checkpoint(path: str):
    from .checkpoint import load_checkpoint
    return load_checkpoint(path)["model"]
