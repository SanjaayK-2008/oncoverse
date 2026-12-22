from __future__ import annotations

from typing import Any, Iterable

import torch
from torch import nn

from ..core.exceptions import ConfigurationError


def create_optimizer(name: str, parameters: Iterable[nn.Parameter], *, learning_rate: float = 1e-3, weight_decay: float = 0.0, **kwargs: Any):
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop}
    name = name.lower()
    if name not in optimizers:
        raise ConfigurationError(f"Unknown optimizer '{name}'. Available: {', '.join(sorted(optimizers))}")
    if learning_rate <= 0:
        raise ConfigurationError("learning_rate must be positive")
    return optimizers[name](parameters, lr=learning_rate, weight_decay=weight_decay, **kwargs)


def create_scheduler(name: str, optimizer: torch.optim.Optimizer, *, epochs: int = 10, **kwargs: Any):
    name = name.lower()
    if name in {"none", ""}:
        return None
    schedulers = {
        "step": torch.optim.lr_scheduler.StepLR, "plateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
        "cosine": torch.optim.lr_scheduler.CosineAnnealingLR, "exponential": torch.optim.lr_scheduler.ExponentialLR,
    }
    if name not in schedulers:
        raise ConfigurationError(f"Unknown scheduler '{name}'. Available: none, {', '.join(sorted(schedulers))}")
    if name == "cosine":
        kwargs.setdefault("T_max", max(1, epochs))
    return schedulers[name](optimizer, **kwargs)
