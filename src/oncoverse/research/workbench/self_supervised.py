"""Self-supervised pretext tasks, unlabeled data, augmentation, and transfer helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ...core.paths import CHECKPOINTS_DIR
from ...models.checkpoint import load_checkpoint, save_checkpoint
from ...models.neural_networks import BaseNeuralModel
from ...training.trainer import Trainer, TrainingResult
from ._utils import (
    as_float_tensor, finite_float, load_module_checkpoint, positive_int,
    resolve_device, save_module_checkpoint,
)
from .losses import ComponentLoss, WeightedLoss
from .representations import (
    Autoencoder, NTXentLoss, VariationalAutoencoder, extract_embeddings,
)


class UnlabeledArrayDataset(Dataset):
    """Validated map-style numeric dataset that never requires labels."""

    def __init__(self, X: Any):
        values = as_float_tensor(X).cpu()
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
            raise ValueError("X must be a non-empty two-dimensional numeric array")
        self.X = values.contiguous()

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.X[index].clone()


class GaussianNoise(nn.Module):
    def __init__(self, std: float = 0.05):
        super().__init__()
        self.std = finite_float(std, "std", minimum=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std


class FeatureMasking(nn.Module):
    def __init__(self, ratio: float = 0.15):
        super().__init__()
        self.ratio = finite_float(ratio, "ratio", minimum=0.0)
        if self.ratio >= 1:
            raise ValueError("ratio must be in [0, 1)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ratio == 0:
            return x.clone()
        mask = torch.rand(x.shape, device=x.device) >= self.ratio
        return x * mask.to(x.dtype)


class RandomScaling(nn.Module):
    def __init__(self, low: float = 0.8, high: float = 1.2):
        super().__init__()
        self.low = finite_float(low, "low")
        self.high = finite_float(high, "high")
        if self.low <= 0 or self.high < self.low:
            raise ValueError("scaling bounds require 0 < low <= high")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.empty((x.shape[0], 1), device=x.device).uniform_(self.low, self.high)
        return x * scale.to(x.dtype)


class RandomSignFlip(nn.Module):
    def __init__(self, probability: float = 0.1):
        super().__init__()
        self.probability = finite_float(probability, "probability", minimum=0.0)
        if self.probability >= 1:
            raise ValueError("probability must be in [0, 1)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        signs = torch.where(torch.rand(x.shape, device=x.device) < self.probability, -1.0, 1.0)
        return x * signs.to(x.dtype)


class AugmentationPipeline(nn.Module):
    """Composable torch-native augmentations usable in worker processes."""

    def __init__(self, operations: list[nn.Module | Callable[[torch.Tensor], torch.Tensor]]):
        super().__init__()
        if not operations:
            raise ValueError("at least one augmentation is required")
        self.module_operations = nn.ModuleList([operation for operation in operations if isinstance(operation, nn.Module)])
        self.callable_operations = tuple(operation for operation in operations if not isinstance(operation, nn.Module))
        if any(not callable(operation) for operation in operations):
            raise TypeError("all augmentations must be callable")
        # Keep the original order while registering module parameters/buffers.
        self.operations = tuple(operations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = x
        for operation in self.operations:
            value = operation(value)
        return value


def build_augmentation(
    names: str | list[str] | tuple[str, ...] | None = None,
    *,
    noise_std: float = 0.05,
    mask_ratio: float = 0.15,
    scaling: tuple[float, float] = (0.8, 1.2),
    sign_flip_probability: float = 0.1,
) -> AugmentationPipeline:
    requested = ("gaussian_noise", "feature_masking") if names is None else ((names,) if isinstance(names, str) else tuple(names))
    factories: dict[str, Callable[[], nn.Module]] = {
        "gaussian_noise": lambda: GaussianNoise(noise_std),
        "feature_masking": lambda: FeatureMasking(mask_ratio),
        "scaling": lambda: RandomScaling(*scaling),
        "sign_flip": lambda: RandomSignFlip(sign_flip_probability),
    }
    unknown = [name for name in requested if name not in factories]
    if unknown:
        raise ValueError(f"unknown augmentations: {', '.join(unknown)}")
    if not requested:
        return AugmentationPipeline([lambda x: x.clone()])
    return AugmentationPipeline([factories[name]() for name in requested])


@dataclass
class PretextTaskConfig:
    task: str = "reconstruction"
    augmentations: tuple[str, ...] = ("gaussian_noise", "feature_masking")
    mask_ratio: float = 0.15
    noise_std: float = 0.05
    temperature: float = 0.1
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    device: str = "cpu"
    seed: int = 42
    checkpoint_name: str = "pretrain"
    output_dir: str | Path = CHECKPOINTS_DIR / "research"

    def __post_init__(self) -> None:
        if self.task not in {"reconstruction", "denoising", "masking", "contrastive"}:
            raise ValueError("task must be reconstruction, denoising, masking, or contrastive")
        self.mask_ratio = finite_float(self.mask_ratio, "mask_ratio", minimum=0.0)
        self.noise_std = finite_float(self.noise_std, "noise_std", minimum=0.0)
        self.temperature = finite_float(self.temperature, "temperature", minimum=1e-8)
        self.epochs = positive_int(self.epochs, "epochs")
        self.batch_size = positive_int(self.batch_size, "batch_size")
        self.learning_rate = finite_float(self.learning_rate, "learning_rate", minimum=1e-8)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task, "augmentations": list(self.augmentations), "mask_ratio": self.mask_ratio,
            "noise_std": self.noise_std, "temperature": self.temperature, "epochs": self.epochs,
            "batch_size": self.batch_size, "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay, "device": self.device, "seed": self.seed,
        }


class PretextDataset(Dataset):
    """Create task-specific views/targets from an unlabeled feature matrix."""

    def __init__(self, X: Any, config: PretextTaskConfig):
        self.data = UnlabeledArrayDataset(X)
        self.config = config
        self.augmentation = build_augmentation(
            config.augmentations, noise_std=config.noise_std, mask_ratio=config.mask_ratio,
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Any:
        original = self.data[index]
        if self.config.task == "contrastive":
            return self.augmentation(original), self.augmentation(original)
        if self.config.task == "reconstruction":
            return original, original
        if self.config.task == "denoising":
            return self.augmentation(original), original
        return FeatureMasking(self.config.mask_ratio)(original), original


@dataclass
class PretrainingResult:
    model: nn.Module
    history: list[dict[str, Any]]
    checkpoint_path: str
    config: dict[str, Any]


def _prediction_and_targets(output: Any, targets: Any, task: str) -> tuple[Any, Any]:
    if task == "contrastive":
        if isinstance(output, Mapping):
            output = (output["view_one"], output["view_two"])
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise TypeError("contrastive model must return two projected views")
        return output, targets
    if isinstance(output, Mapping):
        if "reconstruction" not in output:
            raise ValueError("pretext model output must contain 'reconstruction'")
        output = output["reconstruction"]
    return output, targets


def pretrain_representation(
    model: nn.Module,
    X: Any,
    config: PretextTaskConfig | None = None,
    *,
    checkpoint_path: str | Path | None = None,
) -> PretrainingResult:
    """Optimize reconstruction/masking/contrastive objectives and save a checkpoint."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch module")
    config = config or PretextTaskConfig()
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    dataset = PretextDataset(X, config)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=generator, num_workers=0)
    device = resolve_device(config.device)
    model.to(device)
    criterion: ComponentLoss = NTXentLoss(config.temperature) if config.task == "contrastive" else WeightedLoss(nn.MSELoss(), name=config.task)
    criterion.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    destination = Path(checkpoint_path) if checkpoint_path is not None else Path(config.output_dir) / f"{config.checkpoint_name}.pt"
    history: list[dict[str, Any]] = []
    was_training = model.training
    try:
        for epoch in range(1, config.epochs + 1):
            criterion.reset_components()
            model.train()
            total_loss = 0.0
            samples = 0
            for batch in loader:
                moved = tuple(item.to(device) for item in batch) if isinstance(batch, (tuple, list)) else batch.to(device)
                if isinstance(moved, tuple):
                    inputs, targets = moved[0], moved[1]
                else:
                    inputs = targets = moved
                optimizer.zero_grad(set_to_none=True)
                output = model(inputs, moved[1]) if config.task == "contrastive" else model(inputs)
                prediction, target = _prediction_and_targets(output, targets, config.task)
                loss = criterion(prediction, target) if config.task == "contrastive" else criterion(prediction, target)
                if not torch.isfinite(loss):
                    raise RuntimeError("self-supervised loss became non-finite")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(inputs)
                samples += len(inputs)
            history.append({"epoch": epoch, "loss": total_loss / max(samples, 1), "components": criterion.epoch_components()})
    finally:
        model.train(was_training)
    if isinstance(model, BaseNeuralModel):
        save_checkpoint(model, destination, config={"pretext": config.to_dict()}, extra={"unlabeled_samples": len(dataset)}, history=history, epoch=config.epochs)
    else:
        config_dict = model.get_config() if callable(getattr(model, "get_config", None)) else {}
        save_module_checkpoint(model, destination, config={**config_dict, "pretext": config.to_dict()}, metadata={"unlabeled_samples": len(dataset)}, optimizer=optimizer, epoch=config.epochs, history=history)
    return PretrainingResult(model, history, str(destination), config.to_dict())


def load_pretrained_model(path: str | Path, model: nn.Module | None = None) -> tuple[nn.Module, dict[str, Any]]:
    """Load a workbench module checkpoint, optionally into a supplied architecture."""
    payload = load_module_checkpoint(path)
    if model is None:
        config = dict(payload.get("model_config") or {})
        class_name = str(payload.get("model_class", "")).rsplit(".", 1)[-1]
        constructors = {"Autoencoder": Autoencoder, "VariationalAutoencoder": VariationalAutoencoder}
        if class_name not in constructors:
            raise ValueError("supply model=... for checkpoint classes other than Autoencoder/VariationalAutoencoder")
        options = {key: value for key, value in config.items() if key != "pretext"}
        model = constructors[class_name](**options)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


@dataclass
class TransferReport:
    matched_keys: list[str] = field(default_factory=list)
    skipped_keys: dict[str, str] = field(default_factory=dict)
    missing_target_keys: list[str] = field(default_factory=list)
    unexpected_source_keys: list[str] = field(default_factory=list)
    source_metadata: dict[str, Any] = field(default_factory=dict)


def transfer_pretrained_weights(
    source: str | Path | Mapping[str, Any],
    target: nn.Module,
    *,
    key_mapping: Mapping[str, str] | None = None,
    source_prefix: str = "",
    target_prefix: str = "",
    strict: bool = False,
) -> TransferReport:
    """Copy compatible checkpoint tensors with explicit mapping and mismatch reporting."""
    if not isinstance(target, nn.Module):
        raise TypeError("target must be a torch module")
    if isinstance(source, (str, Path)):
        try:
            payload = load_module_checkpoint(source)
        except ValueError:
            payload = load_checkpoint(source)
        source_state = payload.get("model_state")
        metadata = dict(payload.get("metadata") or {})
    elif isinstance(source, Mapping):
        payload = source
        source_state = source.get("model_state", source)
        metadata = dict(source.get("metadata") or {})
    else:
        raise TypeError("source must be a checkpoint path or state mapping")
    if not isinstance(source_state, Mapping):
        raise ValueError("source checkpoint must expose a model_state mapping")
    target_state = target.state_dict()
    matched: dict[str, torch.Tensor] = {}
    skipped: dict[str, str] = {}
    used_source: set[str] = set()
    for source_key, tensor in source_state.items():
        if not isinstance(tensor, torch.Tensor):
            skipped[str(source_key)] = "not a tensor"
            continue
        if key_mapping is not None:
            if source_key not in key_mapping:
                continue
            target_key = key_mapping[source_key]
        else:
            if source_prefix and not source_key.startswith(source_prefix):
                continue
            target_key = target_prefix + source_key[len(source_prefix):]
        if target_key not in target_state:
            skipped[source_key] = f"target key {target_key!r} absent"
            continue
        if tuple(tensor.shape) != tuple(target_state[target_key].shape):
            skipped[source_key] = f"shape {tuple(tensor.shape)} != {tuple(target_state[target_key].shape)}"
            continue
        matched[target_key] = tensor.detach().cpu()
        used_source.add(source_key)
    incompatible = target.load_state_dict(matched, strict=False)
    unexpected = sorted(set(source_state) - used_source)
    if strict and (skipped or incompatible.missing_keys or incompatible.unexpected_keys):
        raise RuntimeError(f"strict transfer failed: skipped={skipped}, missing={incompatible.missing_keys}")
    return TransferReport(
        matched_keys=sorted(matched), skipped_keys=skipped,
        missing_target_keys=list(incompatible.missing_keys), unexpected_source_keys=unexpected,
        source_metadata=metadata,
    )


class LinearProbeModel(BaseNeuralModel):
    """Downstream head on frozen or trainable pretrained encoder representations."""

    def __init__(self, encoder: nn.Module, *, input_dim: int, latent_dim: int, output_dim: int, task: str = "classification", freeze_encoder: bool = True):
        super().__init__(input_dim=input_dim, output_dim=output_dim, task=task)
        self.encoder = encoder
        self.latent_dim = positive_int(latent_dim, "latent_dim")
        self.head = nn.Linear(latent_dim, output_dim)
        self.freeze_encoder = bool(freeze_encoder)
        for parameter in self.encoder.parameters():
            parameter.requires_grad = not self.freeze_encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.set_grad_enabled(not self.freeze_encoder and self.training):
            representation = self.encoder.encode(x)
        return self.head(representation)


def train_linear_probe(
    encoder: nn.Module,
    X_train: Any,
    y_train: Any,
    X_val: Any = None,
    y_val: Any = None,
    *,
    latent_dim: int,
    output_dim: int,
    task: str = "classification",
    freeze_encoder: bool = True,
    source_checkpoint: str | Path | None = None,
    **trainer_kwargs: Any,
) -> TrainingResult:
    """Train a BaseNeuralModel linear probe through the existing Trainer/checkpoint path."""
    input_dim = getattr(encoder, "input_dim", None)
    if input_dim is None:
        raise ValueError("encoder must expose input_dim or pass a wrapper with this attribute")
    model = LinearProbeModel(encoder, input_dim=input_dim, latent_dim=latent_dim, output_dim=output_dim, task=task, freeze_encoder=freeze_encoder)
    allowed = {key: trainer_kwargs.pop(key) for key in list(trainer_kwargs) if key in {"device", "seed", "output_dir"}}
    trainer = Trainer(task=task, **allowed)
    return trainer.fit(
        model, X_train, y_train, X_val, y_val,
        config={"encoder_checkpoint": str(source_checkpoint) if source_checkpoint else None, "freeze_encoder": freeze_encoder},
        **trainer_kwargs,
    )


def evaluate_downstream(
    encoder: nn.Module,
    X: Any,
    y: Any,
    *,
    task: str = "classification",
    test_size: float = 0.25,
    seed: int = 42,
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[str, Any]:
    """Extract embeddings, fit a sklearn downstream head, and return held-out metrics."""
    if task not in {"classification", "regression"}:
        raise ValueError("task must be classification or regression")
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression, Ridge
    target = np.asarray(y)
    values = np.asarray(X)
    if len(target) != len(values):
        raise ValueError("X and y must be row-aligned")
    stratify = target if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(values, target, test_size=test_size, random_state=seed, stratify=stratify)
    train_embeddings = extract_embeddings(encoder, X_train, batch_size=batch_size, device=device)
    test_embeddings = extract_embeddings(encoder, X_test, batch_size=batch_size, device=device)
    estimator = LogisticRegression(max_iter=1000) if task == "classification" else Ridge()
    estimator.fit(train_embeddings, y_train)
    predictions = estimator.predict(test_embeddings)
    if task == "classification":
        metrics = {"accuracy": float(accuracy_score(y_test, predictions)), "f1_macro": float(f1_score(y_test, predictions, average="macro"))}
        probabilities = estimator.predict_proba(test_embeddings) if hasattr(estimator, "predict_proba") else None
        if probabilities is not None and len(np.unique(y_test)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities[:, 1]))
    else:
        metrics = {"r2": float(r2_score(y_test, predictions)), "mae": float(mean_absolute_error(y_test, predictions)), "rmse": float(np.sqrt(np.mean((y_test - predictions) ** 2)))}
        probabilities = None
    return {
        "task": task, "metrics": metrics, "predictions": predictions, "probabilities": probabilities,
        "estimator": estimator, "embedding_dim": int(train_embeddings.shape[1]), "test_samples": len(y_test),
    }


__all__ = [
    "AugmentationPipeline", "FeatureMasking", "GaussianNoise", "LinearProbeModel",
    "PretextDataset", "PretextTaskConfig", "PretrainingResult", "RandomScaling",
    "RandomSignFlip", "TransferReport", "UnlabeledArrayDataset", "build_augmentation",
    "evaluate_downstream", "load_pretrained_model", "pretrain_representation",
    "train_linear_probe", "transfer_pretrained_weights",
]
