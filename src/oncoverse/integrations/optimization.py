from __future__ import annotations

from collections.abc import Callable, Mapping
from numbers import Integral
from typing import Any

import numpy as np

from .lazy import require


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def optimize_hyperparameters(
    objective: Callable[[Any], float],
    n_trials: int = 20,
    direction: str = "minimize",
    seed: int = 42,
    *,
    study: Any | None = None,
    sampler: Any | None = None,
    show_progress_bar: bool = False,
    optimize_kwargs: Mapping[str, Any] | None = None,
    **study_kwargs: Any,
) -> Any:
    """Run an Optuna objective and return its study."""
    if not callable(objective):
        raise TypeError("objective must be callable")
    if not isinstance(direction, str) or direction.lower() not in {"minimize", "maximize"}:
        raise ValueError("direction must be 'minimize' or 'maximize'")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(show_progress_bar, (bool, np.bool_)):
        raise ValueError("show_progress_bar must be boolean")
    if optimize_kwargs is not None and not isinstance(optimize_kwargs, Mapping):
        raise TypeError("optimize_kwargs must be a mapping or None")
    selected = direction.lower()
    trial_count = _positive_integer(n_trials, "n_trials")
    optuna = require("optuna")

    if study is None:
        selected_sampler = sampler
        if selected_sampler is None:
            selected_sampler = optuna.samplers.RandomSampler(seed=int(seed))
        study = optuna.create_study(direction=selected, sampler=selected_sampler, **study_kwargs)
    else:
        if sampler is not None or study_kwargs:
            raise ValueError("sampler and study_kwargs are only valid when creating a study")
        existing = getattr(study, "direction", None)
        existing_name = getattr(existing, "name", str(existing)).lower()
        if existing_name != selected:
            raise ValueError("direction does not match the supplied study")
    study.optimize(
        objective,
        n_trials=trial_count,
        show_progress_bar=bool(show_progress_bar),
        **dict(optimize_kwargs or {}),
    )
    return study


__all__ = ["optimize_hyperparameters"]
