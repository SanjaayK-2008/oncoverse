"""Versioned registration helpers and an explicitly non-novel demonstration model."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable

import torch
from torch import nn

from ...core.exceptions import ConfigurationError, RegistryError
from ...core.registry import MODEL_REGISTRY
from ...models.neural_networks import BaseNeuralModel, initialize_weights
from ._utils import attach_config, normalize_name


@dataclass(frozen=True)
class ModelSpec:
    """Immutable description of a workbench model registration."""

    name: str
    version: str
    factory: Callable[..., Any] = field(compare=False, repr=False)
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()

    @property
    def versioned_name(self) -> str:
        return f"{self.name}@v{self.version}"

    def config(
        self,
        *,
        input_dim: int | None = None,
        output_dim: int | None = None,
        task: str | None = None,
        params: dict[str, Any] | None = None,
        versioned: bool = True,
    ) -> dict[str, Any]:
        return {
            "name": self.versioned_name if versioned else self.name,
            "params": dict(params or {}),
            "input_dim": input_dim,
            "output_dim": output_dim,
            "task": task,
        }

    def create(
        self,
        *,
        input_dim: int | None = None,
        output_dim: int | None = None,
        task: str | None = None,
        params: dict[str, Any] | None = None,
        versioned: bool = True,
    ) -> Any:
        """Construct through the existing create_model using explicit dimensions."""
        from ...models.factory import create_model
        return create_model(
            self.config(input_dim=input_dim, output_dim=output_dim, task=task, params=params, versioned=versioned),
            input_dim=input_dim, output_dim=output_dim, task=task,
        )


_MODEL_SPECS: dict[str, ModelSpec] = {}


def _validate_version(version: str) -> str:
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?", version):
        raise ConfigurationError("version must use semantic form MAJOR.MINOR.PATCH")
    return version


def register_research_model(
    name: str,
    factory: Callable[..., Any],
    *,
    version: str = "1.0.0",
    description: str = "",
    metadata: dict[str, Any] | None = None,
    replace: bool = False,
) -> ModelSpec:
    """Register a factory in MODEL_REGISTRY under primary and version-qualified aliases.

    Factories receive ``params``, ``input_dim``, ``output_dim``, ``task``, and ``seed``
    keyword arguments, matching :func:`oncoverse.models.create_model`. For torch models,
    checkpoint metadata is attached to the instance's ``get_config`` so the existing
    checkpoint loader can reconstruct it after this registration function is called.
    """
    key = normalize_name(name)
    version = _validate_version(version)
    if not callable(factory):
        raise TypeError("factory must be callable")
    aliases = (key, f"{key}@v{version}")
    collisions = [alias for alias in aliases if alias in MODEL_REGISTRY]
    if collisions and not replace:
        raise RegistryError(f"model registration already exists: {', '.join(collisions)}; pass replace=True")
    spec_metadata = dict(metadata or {})
    spec = ModelSpec(key, version, factory, description, spec_metadata, aliases)

    def registered_factory(*, params: dict[str, Any] | None = None, input_dim: int | None = None, output_dim: int | None = None, task: str | None = None, seed: int = 42, **kwargs: Any) -> Any:
        options = dict(params or {})
        options.update(kwargs)
        model = factory(params=options, input_dim=input_dim, output_dim=output_dim, task=task, seed=seed)
        if hasattr(model, "get_config"):
            attach_config(model, {
                "model": key, "registry_name": key, "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
                "research_model_version": version, "research_model": True,
            })
        return model

    registry_metadata = {
        "kind": "research", "version": version, "description": description,
        "research_model": True, **spec_metadata,
    }
    for alias in aliases:
        MODEL_REGISTRY.register(alias, registered_factory, replace=replace, **registry_metadata)
    _MODEL_SPECS[key] = spec
    return spec


def register_model_class(
    name: str,
    model_class: type[BaseNeuralModel],
    *,
    version: str = "1.0.0",
    description: str = "",
    metadata: dict[str, Any] | None = None,
    replace: bool = False,
) -> ModelSpec:
    """Register a BaseNeuralModel subclass without changing the model factory."""
    if not isinstance(model_class, type) or not issubclass(model_class, BaseNeuralModel):
        raise TypeError("model_class must be a BaseNeuralModel subclass")

    def factory(*, params: dict[str, Any] | None, input_dim: int | None, output_dim: int | None, task: str | None, seed: int) -> BaseNeuralModel:
        del seed
        if input_dim is None or output_dim is None:
            raise ConfigurationError(f"{name} requires input_dim and output_dim")
        options = dict(params or {})
        options["task"] = task or options.pop("task", "classification")
        return model_class(input_dim, output_dim, **options)

    return register_research_model(name, factory, version=version, description=description, metadata=metadata, replace=replace)


def get_model_spec(name: str) -> ModelSpec:
    key = normalize_name(name)
    if key not in _MODEL_SPECS:
        raise KeyError(f"unknown workbench model specification: {name}")
    return _MODEL_SPECS[key]


def list_research_models() -> list[dict[str, Any]]:
    return [
        {
            "name": spec.name, "version": spec.version, "versioned_name": spec.versioned_name,
            "description": spec.description, "aliases": list(spec.aliases), "metadata": dict(spec.metadata),
        }
        for spec in sorted(_MODEL_SPECS.values(), key=lambda item: item.name)
    ]


def make_model_config(
    name: str,
    *,
    input_dim: int | None = None,
    output_dim: int | None = None,
    task: str | None = None,
    params: dict[str, Any] | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Create a create_model-compatible config with an optional version pin."""
    base = name.split("@v", 1)[0]
    spec = get_model_spec(base)
    if version is not None and version != spec.version:
        raise ConfigurationError(f"requested version {version!r} is not registered; available: {spec.version}")
    result = spec.config(input_dim=input_dim, output_dim=output_dim, task=task, params=params)
    if version is None:
        result["name"] = spec.name
    return result


class _GatedResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.transform = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.gate = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(x)
        return x + torch.sigmoid(self.gate(normalized)) * self.transform(normalized)


class GatedResidualDemo(BaseNeuralModel):
    """Small gated residual MLP for research-workbench integration tests.

    This is an intentionally ordinary teaching/demo architecture. It is not a new
    architecture and no novelty or performance claim is made.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 64,
        n_blocks: int = 2,
        dropout: float = 0.1,
        task: str = "classification",
        initialization: str = "xavier",
    ):
        super().__init__(input_dim=input_dim, output_dim=output_dim, task=task)
        if hidden_dim < 1 or n_blocks < 1:
            raise ConfigurationError("hidden_dim and n_blocks must be positive")
        if not 0 <= dropout < 1:
            raise ConfigurationError("dropout must be in [0, 1)")
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.dropout_rate = float(dropout)
        self.initialization = initialization
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([_GatedResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, output_dim)
        self.apply(lambda module: initialize_weights(module, initialization))

    def latent(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.input_projection(x))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_norm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.latent(x))

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(), "hidden_dim": self.hidden_dim, "n_blocks": self.n_blocks,
            "dropout": self.dropout_rate, "initialization": self.initialization,
        }


DEMO_MODEL_NAME = "workbench_gated_residual_demo"


def register_demo_model(*, replace: bool = False) -> ModelSpec:
    """Register the non-novel demonstration architecture for create_model/Trainer."""
    return register_model_class(
        DEMO_MODEL_NAME,
        GatedResidualDemo,
        version="1.0.0",
        description="Non-novel gated residual MLP demonstrating workbench registration and checkpoint compatibility.",
        metadata={"novelty": "none; integration demonstration only"},
        replace=replace,
    )


def create_research_model(
    config: str | ModelSpec | dict[str, Any],
    *,
    input_dim: int | None = None,
    output_dim: int | None = None,
    task: str | None = None,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> Any:
    """Construct from a serializable workbench config through the existing factory."""
    from ...models.factory import create_model
    if isinstance(config, ModelSpec):
        return config.create(input_dim=input_dim, output_dim=output_dim, task=task, params=params)
    if isinstance(config, dict):
        input_dim = config.get("input_dim") if input_dim is None else input_dim
        output_dim = config.get("output_dim") if output_dim is None else output_dim
        task = config.get("task") if task is None else task
    return create_model(config, input_dim=input_dim, output_dim=output_dim, task=task, params=params, seed=seed)


__all__ = [
    "DEMO_MODEL_NAME", "GatedResidualDemo", "ModelSpec", "create_research_model", "get_model_spec",
    "list_research_models", "make_model_config", "register_demo_model",
    "register_model_class", "register_research_model",
]
