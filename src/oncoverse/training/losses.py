from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..core.exceptions import ConfigurationError
from ..core.registry import LOSS_REGISTRY


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float | list[float] | torch.Tensor | None = None, reduction: str = "mean"):
        super().__init__()
        if gamma < 0 or reduction not in {"none", "mean", "sum"}:
            raise ConfigurationError("FocalLoss requires gamma >= 0 and a valid reduction")
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32) if alpha is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.shape[1] == 1:
            probability = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
            target = targets.float().view(-1, 1)
            alpha = self.alpha
            if alpha is not None and alpha.numel() == logits.shape[1]:
                alpha_t = alpha[target.long()]
            elif alpha is not None and alpha.numel() == 1:
                alpha_t = torch.where(target == 1, alpha, 1 - alpha)
            else:
                alpha_t = 1.0
            loss = -alpha_t * (1 - probability).pow(self.gamma) * (target * probability.log() + (1 - target) * (1 - probability).log())
        else:
            log_probability = torch.log_softmax(logits, dim=1)
            probability = log_probability.exp()
            target = targets.long().view(-1)
            log_pt = log_probability.gather(1, target[:, None]).squeeze(1)
            pt = probability.gather(1, target[:, None]).squeeze(1)
            alpha = self.alpha
            alpha_t = alpha[target] if alpha is not None and alpha.numel() == logits.shape[1] else 1.0
            loss = -alpha_t * (1 - pt).pow(self.gamma) * log_pt
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class WeightedCrossEntropyLoss(nn.CrossEntropyLoss):
    pass


class BinaryCrossEntropyWithLogitsLoss(nn.BCEWithLogitsLoss):
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return super().forward(logits, targets.reshape_as(logits).to(dtype=logits.dtype))


def class_weight_tensor(y: Any, device: str | torch.device = "cpu") -> torch.Tensor:
    values = torch.as_tensor(y, dtype=torch.long).detach().cpu()
    counts = torch.bincount(values).float()
    if len(counts) < 2:
        raise ConfigurationError("Class weights require at least two classes")
    weights = counts.sum() / (len(counts) * counts.clamp_min(1))
    return weights.to(device)


def create_loss(
    name: str,
    *,
    task: str = "classification",
    binary: bool = False,
    class_weights: Any = None,
    **kwargs: Any,
) -> nn.Module:
    name = name.lower()
    weights = torch.as_tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
    if task == "regression":
        factories = {"mse": nn.MSELoss, "mae": nn.L1Loss, "huber": nn.HuberLoss, "smooth_l1": nn.SmoothL1Loss}
        if name not in factories:
            raise ConfigurationError(f"Unknown regression loss: {name}")
        return factories[name](**kwargs)
    if name in {"cross_entropy", "weighted_cross_entropy"}:
        if binary:
            pos_weight = weights[-1] / weights[0].clamp_min(1e-12) if weights is not None and weights.numel() > 1 else weights
            return BinaryCrossEntropyWithLogitsLoss(pos_weight=pos_weight, **kwargs)
        return nn.CrossEntropyLoss(weight=weights, **kwargs)
    if name in {"binary_cross_entropy", "bce"}:
        if not binary:
            raise ConfigurationError("binary_cross_entropy requires a single-logit binary model")
        pos_weight = weights[-1] / weights[0].clamp_min(1e-12) if weights is not None and weights.numel() > 1 else weights
        return BinaryCrossEntropyWithLogitsLoss(pos_weight=pos_weight, **kwargs)
    if name == "focal":
        return FocalLoss(alpha=weights, **kwargs)
    raise ConfigurationError(f"Unknown classification loss: {name}")


for _loss in ("cross_entropy", "weighted_cross_entropy", "binary_cross_entropy", "bce", "focal", "mse", "mae", "huber", "smooth_l1"):
    LOSS_REGISTRY.register(_loss, lambda name=_loss, **kwargs: create_loss(name, **kwargs), description="Built-in training loss")

__all__ = ["FocalLoss", "WeightedCrossEntropyLoss", "class_weight_tensor", "create_loss"]
