from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, r2_score

from ..core.exceptions import ConfigurationError, TrainingError
from ..core.logging import get_logger
from ..core.paths import CHECKPOINTS_DIR
from ..core.reproducibility import set_random_seed
from ..data.resampling import resample_training_data
from ..models.base import BaseModel
from ..models.checkpoint import save_checkpoint
from ..models.ml_models import SklearnModel
from ..models.neural_networks import BaseNeuralModel
from ..utils.device import get_device
from ..utils.helpers import sanitize_for_json
from .callbacks import Callback, CallbackList, CSVLoggerCallback, EarlyStopping, ProgressCallback
from .engine import evaluate_one_epoch, make_loader, train_one_epoch
from .losses import class_weight_tensor, create_loss
from .optimizer import create_optimizer, create_scheduler


@dataclass
class TrainingResult:
    model: BaseModel | BaseNeuralModel
    history: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int | None = None
    best_metric: float | None = None
    checkpoint_path: str | None = None
    target_encoder: Any = None
    class_names: list[Any] | None = None
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        return sanitize_for_json({
            "status": self.status, "history": self.history, "best_epoch": self.best_epoch,
            "best_metric": self.best_metric, "checkpoint_path": self.checkpoint_path,
            "class_names": self.class_names, "model_kind": getattr(self.model, "model_kind", type(self.model).__name__),
        })


class Trainer:
    def __init__(self, *, task: str = "classification", device: str = "auto", seed: int = 42, output_dir: str | Path = CHECKPOINTS_DIR):
        if task not in {"classification", "regression"}:
            raise ConfigurationError("task must be classification or regression")
        self.task = task
        self.device = get_device(device)
        self.seed = seed
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger("trainer")
        self.stop_training = False

    def fit(
        self,
        model: BaseModel | BaseNeuralModel,
        X_train: Any,
        y_train: Any,
        X_val: Any = None,
        y_val: Any = None,
        *,
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        optimizer_name: str = "adamw",
        scheduler_name: str = "plateau",
        loss_name: str | None = None,
        class_weights: str | None = None,
        gradient_clip: float | None = 1.0,
        early_stopping_patience: int | None = 10,
        early_stopping_monitor: str = "val_loss",
        early_stopping_mode: str = "min",
        checkpoint_name: str = "best",
        preprocessor: Any = None,
        target_encoder: Any = None,
        config: dict[str, Any] | None = None,
        feature_names: list[str] | None = None,
        callbacks: list[Callback] | None = None,
        resampling: str = "none",
        verbose: bool = True,
    ) -> TrainingResult:
        if epochs < 1 or batch_size < 1:
            raise ConfigurationError("epochs and batch_size must be positive")
        if (X_val is None) != (y_val is None):
            raise TrainingError("Validation features and targets must be supplied together")
        set_random_seed(self.seed)
        self.stop_training = False
        callback_list = CallbackList(list(callbacks or []))
        callback_list.invoke("on_train_begin", self)
        started = time.perf_counter()
        if isinstance(model, SklearnModel):
            result = self._fit_sklearn(
                model, X_train, y_train, X_val, y_val, checkpoint_name, preprocessor,
                target_encoder, config, feature_names, resampling,
            )
        elif isinstance(model, BaseNeuralModel):
            result = self._fit_torch(
                model, X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size,
                learning_rate=learning_rate, weight_decay=weight_decay, optimizer_name=optimizer_name,
                scheduler_name=scheduler_name, loss_name=loss_name, class_weights=class_weights,
                gradient_clip=gradient_clip, early_stopping_patience=early_stopping_patience,
                early_stopping_monitor=early_stopping_monitor, early_stopping_mode=early_stopping_mode,
                checkpoint_name=checkpoint_name, preprocessor=preprocessor, target_encoder=target_encoder,
                config=config, feature_names=feature_names, callback_list=callback_list, verbose=verbose,
            )
        else:
            raise TrainingError(f"Unsupported model type for Trainer: {type(model).__name__}")
        result.history[-1]["elapsed_seconds"] = time.perf_counter() - started if result.history else time.perf_counter() - started
        callback_list.invoke("on_train_end", self)
        for callback in callbacks or []:
            if hasattr(callback, "close"):
                callback.close()
        return result

    def _fit_sklearn(self, model, X_train, y_train, X_val, y_val, checkpoint_name, preprocessor, target_encoder, config, feature_names, resampling) -> TrainingResult:
        X_fit, y_fit = resample_training_data(X_train, y_train, strategy=resampling, seed=self.seed)
        model.fit(X_fit, y_fit)
        train_predictions = model.predict(X_fit)
        row: dict[str, Any] = {"epoch": 1, "train_loss": None}
        if self.task == "classification":
            row["train_accuracy"] = float(accuracy_score(y_fit, train_predictions))
        else:
            row["train_r2"] = float(r2_score(y_fit, train_predictions))
        metrics: dict[str, Any] = {"train": {key: value for key, value in row.items() if key not in {"epoch", "train_loss"}}}
        if X_val is not None:
            val_predictions = model.predict(X_val)
            if self.task == "classification":
                metrics["validation"] = {"accuracy": float(accuracy_score(y_val, val_predictions))}
                row["val_accuracy"] = metrics["validation"]["accuracy"]
            else:
                metrics["validation"] = {"r2": float(r2_score(y_val, val_predictions))}
                row["val_r2"] = metrics["validation"]["r2"]
        checkpoint_path = self.output_dir / f"{checkpoint_name}.pt"
        class_names = list(model.classes_) if getattr(model, "classes_", None) is not None else None
        save_checkpoint(
            model, checkpoint_path, preprocessor=preprocessor, target_encoder=target_encoder,
            config=config, metrics=metrics, epoch=1, history=[row], feature_names=feature_names,
            class_names=class_names,
        )
        self.logger.info("Trained %s in one fit; checkpoint=%s", model.name, checkpoint_path)
        return TrainingResult(model, [row], 1, None, str(checkpoint_path), target_encoder, class_names)

    def _fit_torch(
        self, model, X_train, y_train, X_val, y_val, *, epochs, batch_size, learning_rate, weight_decay,
        optimizer_name, scheduler_name, loss_name, class_weights, gradient_clip, early_stopping_patience,
        early_stopping_monitor, early_stopping_mode, checkpoint_name, preprocessor, target_encoder, config,
        feature_names, callback_list, verbose,
    ) -> TrainingResult:
        if target_encoder is None and self.task == "classification" and np.asarray(y_train).dtype.kind not in "iuf":
            from sklearn.preprocessing import LabelEncoder
            target_encoder = LabelEncoder().fit(y_train)
        y_train_encoded = target_encoder.transform(y_train) if target_encoder is not None else np.asarray(y_train)
        y_val_encoded = target_encoder.transform(y_val) if target_encoder is not None and y_val is not None else (np.asarray(y_val) if y_val is not None else None)
        if model.task != self.task:
            raise ConfigurationError(f"Model task '{model.task}' does not match trainer task '{self.task}'")
        if self.task == "classification":
            n_classes = int(np.unique(y_train_encoded).size)
            if model.output_dim == 1 and n_classes != 2:
                raise ConfigurationError("Single-logit models are binary classifiers")
            if model.output_dim > 1 and model.output_dim != n_classes:
                raise ConfigurationError(f"Model has {model.output_dim} outputs but training data has {n_classes} classes")
        device = self.device
        model.to(device)
        generator = torch.Generator().manual_seed(self.seed)
        train_loader = make_loader(X_train, y_train_encoded, batch_size=batch_size, shuffle=True, generator=generator)
        val_loader = make_loader(X_val, y_val_encoded, batch_size=batch_size) if X_val is not None else None
        binary = model.output_dim == 1 and self.task == "classification"
        loss_name = loss_name or ("binary_cross_entropy" if binary else "cross_entropy" if self.task == "classification" else "mse")
        weights = None
        if class_weights == "balanced":
            weights = class_weight_tensor(y_train_encoded, device)
        elif isinstance(class_weights, (list, tuple, np.ndarray, torch.Tensor)):
            weights = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        loss_fn = create_loss(loss_name, task=self.task, binary=binary, class_weights=weights)
        optimizer = create_optimizer(optimizer_name, model.parameters(), learning_rate=learning_rate, weight_decay=weight_decay)
        scheduler = create_scheduler(scheduler_name, optimizer, epochs=epochs)
        monitor = early_stopping_monitor if X_val is not None or early_stopping_monitor != "val_loss" else "train_loss"
        mode = early_stopping_mode
        if monitor == "val_loss" and X_val is None:
            monitor = "train_loss"
        early_stopping = EarlyStopping(monitor=monitor, mode=mode, patience=early_stopping_patience or 0)
        best_value = float("inf") if mode == "min" else float("-inf")
        best_epoch = 0
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        history: list[dict[str, Any]] = []
        checkpoint_path = self.output_dir / f"{checkpoint_name}.pt"
        for epoch in range(1, epochs + 1):
            epoch_started = time.perf_counter()
            train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, device, gradient_clip=gradient_clip, show_progress=verbose)
            row: dict[str, Any] = {"epoch": epoch, "train_loss": train_metrics["loss"], "learning_rate": float(optimizer.param_groups[0]["lr"])}
            monitored_value = train_metrics["loss"]
            if val_loader is not None:
                val_metrics = evaluate_one_epoch(model, val_loader, loss_fn, device)
                row["val_loss"] = val_metrics["loss"]
                if monitor == "val_loss":
                    monitored_value = val_metrics["loss"]
            row["epoch_seconds"] = time.perf_counter() - epoch_started
            history.append(row)
            improved = monitored_value < best_value - 1e-12 if mode == "min" else monitored_value > best_value + 1e-12
            if improved:
                best_value = monitored_value
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                save_checkpoint(
                    model, checkpoint_path, preprocessor=preprocessor, target_encoder=target_encoder,
                    config=config, metrics={"monitor": monitor, "value": float(monitored_value)}, optimizer=optimizer,
                    scheduler=scheduler, epoch=epoch, history=history, feature_names=feature_names,
                    class_names=list(target_encoder.classes_) if target_encoder is not None else [str(index) for index in range(model.output_dim)],
                )
            callback_list.invoke("on_epoch_end", self, epoch, row)
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(monitored_value)
            elif scheduler is not None:
                scheduler.step()
            if self.stop_training or (early_stopping_patience is not None and early_stopping.step(monitored_value, epoch)):
                break
        model.load_state_dict(best_state)
        final_metrics = {"monitor": monitor, "best_value": float(best_value), "best_epoch": best_epoch}
        save_checkpoint(
            model, checkpoint_path, preprocessor=preprocessor, target_encoder=target_encoder, config=config,
            metrics=final_metrics, optimizer=optimizer, scheduler=scheduler, epoch=best_epoch, history=history,
            feature_names=feature_names,
            class_names=list(target_encoder.classes_) if target_encoder is not None else [str(index) for index in range(model.output_dim)],
        )
        self.logger.info("Training completed: epochs=%d best_epoch=%d %s=%.6f", len(history), best_epoch, monitor, best_value)
        return TrainingResult(model, history, best_epoch, best_value, str(checkpoint_path), target_encoder, list(target_encoder.classes_) if target_encoder is not None else [str(index) for index in range(model.output_dim)])


def train_model(model: BaseModel | BaseNeuralModel, X_train: Any, y_train: Any, **kwargs: Any) -> TrainingResult:
    return Trainer(**{key: kwargs.pop(key) for key in list(kwargs) if key in {"task", "device", "seed", "output_dir"}}).fit(model, X_train, y_train, **kwargs)


__all__ = ["Trainer", "TrainingResult", "train_model"]
