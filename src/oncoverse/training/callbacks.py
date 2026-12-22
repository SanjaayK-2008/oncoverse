from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from ..core.logging import get_logger


class EarlyStopping:
    def __init__(self, *, monitor: str = "val_loss", mode: str = "min", patience: int = 10, min_delta: float = 0.0):
        if mode not in {"min", "max"} or patience < 0:
            raise ValueError("mode must be min/max and patience non-negative")
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best: float | None = None
        self.best_epoch: int | None = None
        self.wait = 0
        self.stopped_epoch: int | None = None

    def step(self, value: float, epoch: int) -> bool:
        if not math.isfinite(value):
            return False
        if self.best is None or (value < self.best - self.min_delta if self.mode == "min" else value > self.best + self.min_delta):
            self.best = float(value)
            self.best_epoch = epoch
            self.wait = 0
            return False
        self.wait += 1
        if self.wait >= self.patience:
            self.stopped_epoch = epoch
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class Callback:
    def on_train_begin(self, trainer: Any) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, Any]) -> None:
        pass


class HistoryCallback(Callback):
    def __init__(self):
        self.history: list[dict[str, Any]] = []

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, Any]) -> None:
        self.history.append({"epoch": epoch, **metrics})


class EarlyStoppingCallback(Callback):
    def __init__(self, early_stopping: EarlyStopping):
        self.early_stopping = early_stopping

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, Any]) -> None:
        value = metrics.get(self.early_stopping.monitor, metrics.get("val_loss", metrics.get("train_loss")))
        if value is not None and self.early_stopping.step(float(value), epoch):
            trainer.stop_training = True


class ProgressCallback(Callback):
    def __init__(self):
        self.logger = get_logger("training")

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, Any]) -> None:
        summary = " ".join(f"{key}={value:.5f}" if isinstance(value, float) else f"{key}={value}" for key, value in metrics.items() if key != "epoch")
        self.logger.info("epoch=%d %s", epoch, summary)


class CSVLoggerCallback(Callback):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._handle = None

    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, Any]) -> None:
        if self._writer is None:
            self._handle = self.path.open("w", encoding="utf-8", newline="")
            self._writer = csv.DictWriter(self._handle, fieldnames=list(metrics))
            self._writer.writeheader()
        self._writer.writerow(metrics)
        self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()


class CallbackList:
    def __init__(self, callbacks: list[Callback] | None = None):
        self.callbacks = list(callbacks or [])

    def invoke(self, method: str, *args: Any, **kwargs: Any) -> None:
        for callback in self.callbacks:
            getattr(callback, method)(*args, **kwargs)
