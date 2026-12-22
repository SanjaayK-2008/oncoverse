"""Transfer learning, feature extraction, freezing, and source checkpoint provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ...models.checkpoint import load_checkpoint
from ...training.trainer import Trainer, TrainingResult
from ._utils import (
    load_module_checkpoint, parameter_counts, positive_int, sha256_file,
)
from .representations import extract_embeddings
from .self_supervised import transfer_pretrained_weights


@dataclass
class TransferConfig:
    strategy: str = "feature_extraction"
    freeze_prefixes: tuple[str, ...] = ()
    trainable_prefixes: tuple[str, ...] = ()
    head_attribute: str | None = "head"
    source_prefix: str = "encoder."
    target_prefix: str = "encoder."
    unfreeze_last: int = 1
    keep_frozen_batchnorm_eval: bool = True
    strict: bool = False

    def __post_init__(self) -> None:
        if self.strategy not in {"feature_extraction", "fine_tuning", "partial"}:
            raise ValueError("strategy must be feature_extraction, fine_tuning, or partial")
        if self.unfreeze_last < 0:
            raise ValueError("unfreeze_last must be non-negative")


@dataclass
class SourceCheckpoint:
    path: str
    sha256: str
    format: str
    model_class: str
    epoch: int | None
    model_config: dict[str, Any]
    metadata: dict[str, Any]


@dataclass
class FreezeEvent:
    action: str
    trainable_parameters: int
    total_parameters: int
    trainable_prefixes: list[str]


@dataclass
class TransferResult:
    model: nn.Module
    training_result: TrainingResult
    source_checkpoint: SourceCheckpoint | None
    config: TransferConfig
    freeze_events: list[FreezeEvent] = field(default_factory=list)


def _matches(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


class TransferLearningHelper:
    """Track source weights and explicitly control parameter-level transfer state."""

    def __init__(self, model: nn.Module, config: TransferConfig | None = None):
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch module")
        self.model = model
        self.config = config or TransferConfig()
        self.source_checkpoint: SourceCheckpoint | None = None
        self.transfer_report: Any = None
        self.freeze_events: list[FreezeEvent] = []
        self._bn_hooks: list[Any] = []

    @property
    def trainable_parameters(self) -> int:
        return parameter_counts(self.model)["trainable"]

    def _event(self, action: str) -> FreezeEvent:
        counts = parameter_counts(self.model)
        prefixes = sorted({name.rsplit(".", 1)[0] if "." in name else name for name, parameter in self.model.named_parameters() if parameter.requires_grad})
        event = FreezeEvent(action, counts["trainable"], counts["total"], prefixes)
        self.freeze_events.append(event)
        self._sync_bn_hooks()
        return event

    def _sync_bn_hooks(self) -> None:
        for handle in self._bn_hooks:
            handle.remove()
        self._bn_hooks.clear()
        if not self.config.keep_frozen_batchnorm_eval:
            return
        for module in self.model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                local_trainable = any(parameter.requires_grad for parameter in module.parameters(recurse=False))
                if not local_trainable:
                    self._bn_hooks.append(module.register_forward_pre_hook(self._keep_bn_eval))

    @staticmethod
    def _keep_bn_eval(module: nn.Module, _inputs: tuple[Any, ...]) -> None:
        module.eval()

    def freeze(self) -> FreezeEvent:
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        return self._event("freeze_all")

    def unfreeze(self) -> FreezeEvent:
        for parameter in self.model.parameters():
            parameter.requires_grad = True
        return self._event("unfreeze_all")

    def set_trainable(self, prefixes: tuple[str, ...] | list[str] | str) -> FreezeEvent:
        selected = (prefixes,) if isinstance(prefixes, str) else tuple(prefixes)
        if not selected or any(not isinstance(prefix, str) or not prefix for prefix in selected):
            raise ValueError("prefixes must contain non-empty strings")
        matched: set[str] = set()
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad = _matches(name, selected)
            if parameter.requires_grad:
                matched.add(name)
        if not matched:
            raise ValueError(f"no parameters matched prefixes: {selected}")
        return self._event(f"trainable_only:{','.join(selected)}")

    def freeze_except(self, prefixes: tuple[str, ...] | list[str] | str) -> FreezeEvent:
        return self.set_trainable(prefixes)

    def freeze_through(self, boundary_module: str) -> FreezeEvent:
        names = [name for name, _ in self.model.named_children()]
        if boundary_module not in names:
            raise ValueError(f"unknown top-level boundary module {boundary_module!r}")
        index = names.index(boundary_module)
        frozen = set(names[:index + 1])
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad = name.split(".", 1)[0] not in frozen
        return self._event(f"freeze_through:{boundary_module}")

    def unfreeze_from(self, boundary_module: str) -> FreezeEvent:
        names = [name for name, _ in self.model.named_children()]
        if boundary_module not in names:
            raise ValueError(f"unknown top-level boundary module {boundary_module!r}")
        index = names.index(boundary_module)
        trainable = set(names[index:])
        for name, parameter in self.model.named_parameters():
            parameter.requires_grad = name.split(".", 1)[0] in trainable
        if self.trainable_parameters == 0:
            raise ValueError("unfreeze_from produced no trainable parameters")
        return self._event(f"unfreeze_from:{boundary_module}")

    def unfreeze_last(self, count: int | None = None) -> FreezeEvent:
        count = self.config.unfreeze_last if count is None else positive_int(count, "count", minimum=0)
        names = [name for name, _ in self.model.named_children()]
        if count > len(names):
            raise ValueError("count cannot exceed the number of top-level modules")
        selected = tuple(names[len(names) - count:]) if count else ()
        if not selected:
            return self.freeze()
        return self.set_trainable(selected)

    def configure(self, strategy: str | None = None) -> FreezeEvent:
        self.config.strategy = strategy or self.config.strategy
        if self.config.strategy == "fine_tuning":
            return self.unfreeze()
        if self.config.strategy == "feature_extraction":
            self.freeze()
            if self.config.head_attribute:
                try:
                    self.model.get_submodule(self.config.head_attribute)
                except (AttributeError, ModuleNotFoundError) as exc:
                    raise ValueError(f"head module {self.config.head_attribute!r} does not exist") from exc
                return self.set_trainable((self.config.head_attribute,))
            return self._event("feature_extraction_without_head")
        if self.config.trainable_prefixes:
            return self.set_trainable(self.config.trainable_prefixes)
        if self.config.freeze_prefixes:
            for parameter in self.model.parameters():
                parameter.requires_grad = True
            for name, parameter in self.model.named_parameters():
                if _matches(name, self.config.freeze_prefixes):
                    parameter.requires_grad = False
            return self._event(f"frozen_prefixes:{','.join(self.config.freeze_prefixes)}")
        return self.unfreeze_last()

    def load_source(self, path: str | Path, *, key_mapping: dict[str, str] | None = None) -> SourceCheckpoint:
        source = Path(path).expanduser().resolve()
        try:
            payload = load_module_checkpoint(source)
        except ValueError:
            payload = load_checkpoint(source)
        self.transfer_report = transfer_pretrained_weights(
            payload, self.model, key_mapping=key_mapping,
            source_prefix=self.config.source_prefix, target_prefix=self.config.target_prefix,
            strict=self.config.strict,
        )
        model_config = dict(payload.get("model_config") or {})
        metadata = dict(payload.get("metadata") or {})
        metadata.update(dict(payload.get("extra") or {}))
        self.source_checkpoint = SourceCheckpoint(
            path=str(source), sha256=sha256_file(source), format=str(payload.get("format", "unknown")),
            model_class=str(payload.get("model_class") or model_config.get("model_class") or model_config.get("model") or type(self.model).__name__),
            epoch=payload.get("epoch"), model_config=model_config, metadata=metadata,
        )
        return self.source_checkpoint

    def extract_features(
        self,
        X: Any,
        *,
        method: str = "encode",
        batch_size: int = 32,
        device: str = "cpu",
        layer: str | nn.Module | None = None,
    ):
        return extract_embeddings(self.model, X, method=method, layer=layer, batch_size=batch_size, device=device)

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Any = None,
        y_val: Any = None,
        *,
        strategy: str | None = None,
        **trainer_kwargs: Any,
    ) -> TransferResult:
        self.configure(strategy)
        allowed = {key: trainer_kwargs.pop(key) for key in list(trainer_kwargs) if key in {"task", "device", "seed", "output_dir"}}
        trainer = Trainer(**allowed)
        result = trainer.fit(self.model, X_train, y_train, X_val, y_val, **trainer_kwargs)
        return TransferResult(self.model, result, self.source_checkpoint, self.config, list(self.freeze_events))

    def summary(self) -> dict[str, Any]:
        return {
            "strategy": self.config.strategy, "trainable": parameter_counts(self.model),
            "source_checkpoint": None if self.source_checkpoint is None else {
                "path": self.source_checkpoint.path, "sha256": self.source_checkpoint.sha256,
                "format": self.source_checkpoint.format, "epoch": self.source_checkpoint.epoch,
            },
            "transfer": None if self.transfer_report is None else {
                "matched_keys": self.transfer_report.matched_keys,
                "skipped_keys": self.transfer_report.skipped_keys,
                "missing_target_keys": self.transfer_report.missing_target_keys,
            },
            "freeze_events": [event.__dict__ for event in self.freeze_events],
        }


class FeatureExtractor:
    """Inference-only facade over a TransferLearningHelper."""

    def __init__(self, model: nn.Module, *, source_checkpoint: str | Path | None = None):
        self.helper = TransferLearningHelper(model)
        if source_checkpoint is not None:
            self.helper.load_source(source_checkpoint)
        self.helper.freeze()
        self.model = model

    def transform(self, X: Any, **kwargs: Any):
        return self.helper.extract_features(X, **kwargs)


__all__ = [
    "FeatureExtractor", "FreezeEvent", "SourceCheckpoint", "TransferConfig",
    "TransferLearningHelper", "TransferResult",
]
