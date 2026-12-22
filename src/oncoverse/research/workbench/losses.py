"""Composable, parameterized torch losses with component-wise epoch logging."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import time
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import torch
from torch import nn

from ...core.exceptions import ConfigurationError, TrainingError
from ...core.registry import LOSS_REGISTRY
from ...core.reproducibility import set_random_seed
from ...models.checkpoint import save_checkpoint
from ...models.neural_networks import BaseNeuralModel
from ...training.callbacks import Callback, CallbackList, EarlyStopping
from ...training.engine import evaluate_one_epoch, make_loader, train_one_epoch
from ...training.losses import FocalLoss, create_loss as create_builtin_loss
from ...training.optimizer import create_optimizer, create_scheduler
from ...training.trainer import Trainer, TrainingResult
from ...utils.helpers import sanitize_for_json
from ._utils import finite_float, normalize_name


class ComponentLoss(nn.Module):
    """Extension base for losses exposing detached weighted component metrics.

    Subclasses return a differentiable scalar from ``forward`` and call
    ``_record(name, value, targets_or_batch_size)``. ``epoch_components`` then
    reports sample-weighted averages rather than only the final mini-batch.
    """

    def __init__(self) -> None:
        super().__init__()
        self._component_sums: dict[str, float] = defaultdict(float)
        self._component_samples = 0
        self.last_components: dict[str, float] = {}
        self.last_raw_components: dict[str, float] = {}

    def reset_components(self) -> None:
        self._component_sums.clear()
        self._component_samples = 0
        self.last_components = {}
        self.last_raw_components = {}

    def _record(self, name: str, value: torch.Tensor, batch_size: int, *, raw: torch.Tensor | None = None) -> None:
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError(f"loss component {name!r} must be scalar")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.last_components[name] = float(value.detach().cpu())
        self.last_raw_components[name] = float((value if raw is None else raw).detach().cpu())
        self._component_sums[name] += float(value.detach().cpu()) * batch_size
        self._component_samples = max(self._component_samples, batch_size)

    def _batch_size(self, prediction: Any, targets: Any) -> int:
        if isinstance(prediction, Mapping):
            prediction = next(iter(prediction.values()))
        if isinstance(prediction, (tuple, list)):
            prediction = prediction[0]
        if isinstance(prediction, torch.Tensor):
            return int(prediction.shape[0])
        if isinstance(targets, torch.Tensor):
            return int(targets.shape[0])
        try:
            return len(targets)
        except TypeError as exc:
            raise TypeError("cannot infer loss batch size") from exc

    def epoch_components(self) -> dict[str, float]:
        if not self._component_samples:
            return {}
        return {name: total / self._component_samples for name, total in self._component_sums.items()}


@dataclass(frozen=True)
class LossTerm:
    """One named criterion and its non-negative scalar weight."""

    name: str
    criterion: nn.Module | Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("loss term name must be a non-empty string")
        if not callable(self.criterion):
            raise TypeError("loss term criterion must be callable")
        object.__setattr__(self, "weight", finite_float(self.weight, "loss weight", minimum=0.0))


class WeightedLoss(ComponentLoss):
    """Apply a named scalar weight to an existing criterion."""

    def __init__(self, criterion: nn.Module | Callable[..., torch.Tensor], *, name: str = "objective", weight: float = 1.0):
        super().__init__()
        self.term = LossTerm(name, criterion, weight)
        if isinstance(criterion, nn.Module):
            self.criterion = criterion
        else:
            self.criterion = None

    def forward(self, prediction: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        value = self.term.criterion(prediction, targets)
        if not isinstance(value, torch.Tensor) or value.ndim != 0:
            raise ValueError("weighted loss criterion must return a scalar tensor")
        self._record(self.term.name, value * self.term.weight, self._batch_size(prediction, targets), raw=value)
        return value * self.term.weight


class CompositeLoss(ComponentLoss):
    """Sum arbitrary supervised loss terms and expose each weighted contribution."""

    def __init__(self, terms: Iterable[LossTerm | Mapping[str, Any]]):
        super().__init__()
        parsed: list[LossTerm] = []
        for item in terms:
            if isinstance(item, LossTerm):
                parsed.append(item)
            elif isinstance(item, Mapping):
                parsed.append(LossTerm(item["name"], item["criterion"], item.get("weight", 1.0)))
            else:
                raise TypeError("terms must contain LossTerm objects or mappings")
        if not parsed:
            raise ValueError("CompositeLoss requires at least one loss term")
        names = [term.name for term in parsed]
        if len(names) != len(set(names)):
            raise ValueError("loss component names must be unique")
        self.terms = nn.ModuleList([term.criterion for term in parsed if isinstance(term.criterion, nn.Module)])
        self._terms = tuple(parsed)

    @property
    def component_names(self) -> tuple[str, ...]:
        return tuple(term.name for term in self._terms)

    @classmethod
    def from_config(cls, config: Iterable[Mapping[str, Any]] | Mapping[str, Any]) -> "CompositeLoss":
        values = [config] if isinstance(config, Mapping) else config
        terms: list[LossTerm] = []
        for row in values:
            criterion = row.get("criterion", row.get("loss"))
            if criterion is None and "loss_name" in row:
                criterion = create_research_loss(row["loss_name"], **row.get("params", {}))
            if criterion is None:
                raise ConfigurationError("each composite term requires criterion or loss_name")
            terms.append(LossTerm(row["name"], criterion, row.get("weight", 1.0)))
        return cls(terms)

    def forward(self, prediction: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total = prediction.sum() * 0.0
        batch_size = self._batch_size(prediction, targets)
        for term in self._terms:
            value = term.criterion(prediction, targets)
            if not isinstance(value, torch.Tensor) or value.ndim != 0:
                raise ValueError(f"loss component {term.name!r} must return a scalar tensor")
            weighted = value * term.weight
            self._record(term.name, weighted, batch_size, raw=value)
            total = total + weighted
        return total


class MultiTaskLoss(ComponentLoss):
    """Combine named classification and regression heads from mapping outputs."""

    def __init__(
        self,
        classification: nn.Module,
        regression: nn.Module,
        *,
        classification_weight: float = 1.0,
        regression_weight: float = 1.0,
    ):
        super().__init__()
        if not isinstance(classification, nn.Module) or not isinstance(regression, nn.Module):
            raise TypeError("classification and regression criteria must be torch modules")
        self.classification = classification
        self.regression = regression
        self.classification_weight = finite_float(classification_weight, "classification_weight", minimum=0.0)
        self.regression_weight = finite_float(regression_weight, "regression_weight", minimum=0.0)

    def forward(self, prediction: Mapping[str, torch.Tensor], targets: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if not isinstance(prediction, Mapping) or not isinstance(targets, Mapping):
            raise TypeError("MultiTaskLoss requires prediction and target mappings")
        if "classification" not in prediction or "regression" not in prediction:
            raise ValueError("prediction requires 'classification' and 'regression' entries")
        if "classification" not in targets or "regression" not in targets:
            raise ValueError("targets require 'classification' and 'regression' entries")
        class_value = self.classification(prediction["classification"], targets["classification"])
        reg_value = self.regression(prediction["regression"], targets["regression"])
        batch_size = self._batch_size(prediction, targets)
        self._record("classification", class_value * self.classification_weight, batch_size, raw=class_value)
        self._record("regression", reg_value * self.regression_weight, batch_size, raw=reg_value)
        return class_value * self.classification_weight + reg_value * self.regression_weight


def create_research_loss(name: str, **kwargs: Any) -> nn.Module:
    """Resolve a workbench registration first, then fall back to built-in losses."""
    key = normalize_name(name)
    if key in LOSS_REGISTRY:
        return LOSS_REGISTRY.create(key, **kwargs)
    return create_builtin_loss(key, **kwargs)


def register_research_loss(
    name: str,
    factory: Callable[..., nn.Module],
    *,
    replace: bool = False,
    description: str = "",
    **metadata: Any,
) -> Callable[..., nn.Module]:
    """Register a criterion factory in the existing LOSS_REGISTRY."""
    key = normalize_name(name)
    if not callable(factory):
        raise TypeError("loss factory must be callable")
    return LOSS_REGISTRY.register(
        key, factory, replace=replace, description=description or "Workbench research loss",
        component_logging=True, **metadata,
    )


def register_example_losses(*, replace: bool = False) -> None:
    """Install weighted CE+focal and weighted MSE+MAE composite examples."""
    def weighted_ce_focal(*, task: str = "classification", binary: bool = False, class_weights: Any = None, focal_weight: float = 0.25, gamma: float = 2.0, **kwargs: Any) -> CompositeLoss:
        if task != "classification":
            raise ConfigurationError("weighted_ce_focal is a classification loss")
        weights = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
        cross_entropy = create_builtin_loss("binary_cross_entropy" if binary else "cross_entropy", task=task, binary=binary, class_weights=weights, **kwargs)
        return CompositeLoss([LossTerm("cross_entropy", cross_entropy), LossTerm("focal", FocalLoss(gamma=gamma, alpha=weights), focal_weight)])

    def weighted_mse_mae(*, mse_weight: float = 1.0, mae_weight: float = 0.1, **kwargs: Any) -> CompositeLoss:
        return CompositeLoss([
            LossTerm("mse", nn.MSELoss(**kwargs), mse_weight),
            LossTerm("mae", nn.L1Loss(**kwargs), mae_weight),
        ])

    register_research_loss("weighted_ce_focal", weighted_ce_focal, replace=replace)
    register_research_loss("weighted_mse_mae", weighted_mse_mae, replace=replace)
    register_research_loss("weighted_loss", lambda criterion, *, name="objective", weight=1.0, **_: WeightedLoss(criterion, name=name, weight=weight), replace=replace)


class LossComponentLogger(Callback):
    """Flatten trainer-held component dictionaries into callback/CSV metric columns."""

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, Any]) -> None:
        del epoch
        for prefix in ("train_loss_components", "val_loss_components"):
            for name, value in (metrics.get(prefix) or {}).items():
                metrics[f"{prefix}/{name}"] = float(value)


class ComponentLossTrainer(Trainer):
    """Trainer extension for registered/custom criteria with component logging.

    The ordinary Trainer remains unchanged. Use this subclass when a criterion's
    component metrics must be written into TrainingResult history/checkpoints.
    """

    def fit_with_loss(
        self,
        model: BaseNeuralModel,
        X_train: Any,
        y_train: Any,
        X_val: Any = None,
        y_val: Any = None,
        *,
        loss_fn: ComponentLoss,
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        optimizer_name: str = "adamw",
        scheduler_name: str = "plateau",
        gradient_clip: float | None = 1.0,
        early_stopping_patience: int | None = 10,
        checkpoint_name: str = "best",
        config: dict[str, Any] | None = None,
        feature_names: list[str] | None = None,
        callbacks: list[Callback] | None = None,
        verbose: bool = False,
    ) -> TrainingResult:
        if not isinstance(model, BaseNeuralModel):
            raise TrainingError("ComponentLossTrainer requires a BaseNeuralModel")
        if not isinstance(loss_fn, ComponentLoss):
            raise TypeError("loss_fn must implement ComponentLoss")
        if epochs < 1 or batch_size < 1:
            raise ConfigurationError("epochs and batch_size must be positive")
        if (X_val is None) != (y_val is None):
            raise TrainingError("validation features and targets must be supplied together")
        if model.task != self.task:
            raise ConfigurationError("model task does not match trainer task")
        set_random_seed(self.seed)
        self.stop_training = False
        self.loss_fn = loss_fn
        callback_list = CallbackList(list(callbacks or []))
        callback_list.invoke("on_train_begin", self)
        started = time.perf_counter()
        y_values = np.asarray(y_train)
        target_encoder = None
        if self.task == "classification" and y_values.dtype.kind not in "iuf":
            from sklearn.preprocessing import LabelEncoder
            target_encoder = LabelEncoder().fit(y_values)
        y_encoded = target_encoder.transform(y_values) if target_encoder is not None else y_values
        y_val_encoded = None if y_val is None else (target_encoder.transform(y_val) if target_encoder is not None else np.asarray(y_val))
        device = self.device
        model.to(device)
        loss_fn.to(device)
        generator = torch.Generator().manual_seed(self.seed)
        train_loader = make_loader(X_train, y_encoded, batch_size=batch_size, shuffle=True, generator=generator)
        val_loader = make_loader(X_val, y_val_encoded, batch_size=batch_size) if X_val is not None else None
        optimizer = create_optimizer(optimizer_name, model.parameters(), learning_rate=learning_rate, weight_decay=weight_decay)
        scheduler = create_scheduler(scheduler_name, optimizer, epochs=epochs)
        early_stopping = EarlyStopping(monitor="val_loss" if val_loader is not None else "train_loss", mode="min", patience=early_stopping_patience or 0)
        best_value = float("inf")
        best_epoch = 0
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history: list[dict[str, Any]] = []
        checkpoint_path = self.output_dir / f"{checkpoint_name}.pt"
        for epoch in range(1, epochs + 1):
            loss_fn.reset_components()
            train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, device, gradient_clip=gradient_clip, show_progress=verbose)
            row: dict[str, Any] = {
                "epoch": epoch, "train_loss": train_metrics["loss"],
                "train_loss_components": loss_fn.epoch_components(),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            monitored_value = train_metrics["loss"]
            if val_loader is not None:
                loss_fn.reset_components()
                val_metrics = evaluate_one_epoch(model, val_loader, loss_fn, device)
                row["val_loss"] = val_metrics["loss"]
                row["val_loss_components"] = loss_fn.epoch_components()
                monitored_value = val_metrics["loss"]
            history.append(row)
            if monitored_value < best_value - 1e-12:
                best_value = monitored_value
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            callback_list.invoke("on_epoch_end", self, epoch, row)
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(monitored_value)
            elif scheduler is not None:
                scheduler.step()
            if early_stopping_patience is not None and early_stopping.step(monitored_value, epoch):
                break
        model.load_state_dict(best_state)
        final_metrics = {"best_value": float(best_value), "best_epoch": best_epoch}
        save_checkpoint(
            model, checkpoint_path, config=config, metrics=final_metrics, optimizer=optimizer,
            scheduler=scheduler, epoch=best_epoch, history=history, feature_names=feature_names,
            class_names=list(target_encoder.classes_) if target_encoder is not None else [str(index) for index in range(model.output_dim)],
        )
        result = TrainingResult(model, history, best_epoch, best_value, str(checkpoint_path), target_encoder)
        result.history[-1]["elapsed_seconds"] = time.perf_counter() - started
        callback_list.invoke("on_train_end", self)
        return result


__all__ = [
    "ComponentLoss", "ComponentLossTrainer", "CompositeLoss", "LossComponentLogger",
    "LossTerm", "MultiTaskLoss", "WeightedLoss", "create_research_loss",
    "register_example_losses", "register_research_loss",
]
