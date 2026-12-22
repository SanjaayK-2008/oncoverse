from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from pathlib import Path
import process_time
import resource
import threading
import time
from typing import Any, Callable, Iterable, Mapping

from ...core.exceptions import ConfigurationError
from ...utils.helpers import sanitize_for_json


class OrchestrationError(ConfigurationError):
    """Base error for research orchestration."""


class JobCancelled(OrchestrationError):
    """Raised at a safe boundary when a caller cancels a job."""


class TimeLimitExceeded(OrchestrationError):
    """Raised at a safe boundary when an orchestration time budget expires."""


@dataclass(frozen=True)
class ModePolicy:
    """Hard ceilings for one orchestration mode.

    Values are deliberately modest.  Callers may lower a ceiling, but may not
    silently increase it; expensive work must opt into a more permissive mode.
    """

    name: str
    max_epochs: int
    default_trials: int
    cv_folds: int
    plots: bool
    max_seconds: float
    max_runs: int
    max_trials: int
    max_evaluations: int
    max_threads: int
    memory_budget_mb: int


MODE_POLICIES: dict[str, ModePolicy] = {
    "quick": ModePolicy("quick", 1, 1, 1, False, 30.0, 4, 1, 20, 1, 1024),
    "standard": ModePolicy("standard", 3, 4, 2, True, 180.0, 32, 4, 100, 2, 2048),
    "research": ModePolicy("research", 15, 12, 5, True, 1200.0, 128, 12, 300, 4, 4096),
    "benchmark": ModePolicy("benchmark", 5, 8, 3, False, 600.0, 64, 8, 200, 2, 4096),
}


def _integer(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise OrchestrationError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(value: Any, name: str, *, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise OrchestrationError(f"{name} must be a finite number >= {minimum}")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")) or result < minimum:
        raise OrchestrationError(f"{name} must be a finite number >= {minimum}")
    return result


def resolve_policy(
    mode: str,
    *,
    max_epochs: int | None = None,
    n_trials: int | None = None,
    cv_folds: int | None = None,
    max_seconds: float | None = None,
    max_runs: int | None = None,
    max_evaluations: int | None = None,
    max_threads: int | None = None,
    generate_plots: bool | None = None,
) -> ModePolicy:
    if not isinstance(mode, str) or mode.lower() not in MODE_POLICIES:
        raise OrchestrationError(f"Unknown orchestration mode {mode!r}; choose from {sorted(MODE_POLICIES)}")
    base = MODE_POLICIES[mode.lower()]
    limits: dict[str, Any] = {
        "max_epochs": (max_epochs, base.max_epochs),
        "default_trials": (n_trials, base.default_trials),
        "cv_folds": (cv_folds, base.cv_folds),
        "max_seconds": (max_seconds, base.max_seconds),
        "max_runs": (max_runs, base.max_runs),
        "max_evaluations": (max_evaluations, base.max_evaluations),
        "max_threads": (max_threads, base.max_threads),
    }
    values: dict[str, Any] = {"name": base.name, "plots": base.plots, "memory_budget_mb": base.memory_budget_mb}
    for key, (requested, ceiling) in limits.items():
        value = ceiling if requested is None else requested
        if key in {"max_epochs", "default_trials", "cv_folds", "max_runs", "max_trials", "max_evaluations", "max_threads"}:
            value = _integer(value, key)
        else:
            value = _number(value, key, minimum=0.001)
        if value > ceiling:
            raise OrchestrationError(f"{key}={value} exceeds the {base.name} mode ceiling ({ceiling}); select a more permissive mode")
        values[key] = value
    # The trial ceiling and default are separate: a caller can request fewer
    # trials without being able to widen the mode's hard cap.
    values["max_trials"] = min(base.max_trials, _integer(n_trials, "n_trials")) if n_trials is not None else base.max_trials
    if values["default_trials"] > values["max_trials"]:
        values["default_trials"] = values["max_trials"]
    if generate_plots is not None:
        if not isinstance(generate_plots, bool):
            raise OrchestrationError("generate_plots must be boolean")
        values["plots"] = bool(generate_plots and base.plots)
    return ModePolicy(**values)


def apply_mode(config: Mapping[str, Any], policy: ModePolicy, *, epochs: int | None = None, generate_plots: bool | None = None) -> dict[str, Any]:
    result = deepcopy(dict(config))
    training = result.setdefault("training", {})
    if not isinstance(training, dict):
        raise OrchestrationError("config.training must be a mapping")
    requested_epochs = policy.max_epochs if epochs is None else _integer(epochs, "epochs")
    if requested_epochs > policy.max_epochs:
        raise OrchestrationError(f"epochs={requested_epochs} exceeds mode ceiling {policy.max_epochs}")
    configured_epochs = training.get("epochs", policy.max_epochs)
    if isinstance(configured_epochs, bool) or not isinstance(configured_epochs, Integral) or int(configured_epochs) < 1:
        raise OrchestrationError("training.epochs must be a positive integer")
    training["epochs"] = min(int(configured_epochs), requested_epochs)
    requested_plots = policy.plots if generate_plots is None else generate_plots
    if not isinstance(requested_plots, bool):
        raise OrchestrationError("generate_plots must be boolean")
    training["generate_plots"] = bool(requested_plots and policy.plots and training.get("generate_plots", True))
    experiment = result.setdefault("experiment", {})
    if not isinstance(experiment, dict):
        raise OrchestrationError("config.experiment must be a mapping")
    experiment["orchestration"] = {
        **dict(experiment.get("orchestration", {})),
        "mode": policy.name,
        "policy": asdict(policy),
    }
    return result


class JobControl:
    """Thread-safe cancellation token checked only between trials/runs."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise JobCancelled("Research job cancelled")


class JobProgress:
    """Pollable in-memory event log with optional WebSocket/API callbacks."""

    def __init__(self, job_id: str, callbacks: Iterable[Callable[[dict[str, Any]], Any]] = ()) -> None:
        self.job_id = job_id
        self._callbacks = list(callbacks)
        self._lock = threading.RLock()
        self._events: list[dict[str, Any]] = []
        self._callback_errors: list[dict[str, Any]] = []
        self._state: dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "completed": 0,
            "total": 0,
            "fraction": 0.0,
            "message": None,
            "updated_at": time.time(),
        }

    def update(self, event: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            self._state.update(sanitize_for_json(payload))
            self._state["event"] = event
            self._state["updated_at"] = time.time()
            completed = int(self._state.get("completed", 0) or 0)
            total = int(self._state.get("total", 0) or 0)
            self._state["fraction"] = float(completed / total) if total else 0.0
            item = sanitize_for_json(deepcopy(self._state))
            self._events.append(item)
            # Bounded history is suitable for long benchmark jobs and polling.
            if len(self._events) > 2000:
                del self._events[:-2000]
            snapshot = deepcopy(item)
        for callback in self._callbacks:
            try:
                callback(deepcopy(snapshot))
            except Exception as exc:  # callbacks must not corrupt experiment state
                with self._lock:
                    self._callback_errors.append({"event": event, "error": f"{type(exc).__name__}: {exc}"})
                    if len(self._callback_errors) > 100:
                        del self._callback_errors[:-100]
        return snapshot

    def snapshot(self, *, include_events: bool = True) -> dict[str, Any]:
        with self._lock:
            result = deepcopy(self._state)
            if include_events:
                result["events"] = deepcopy(self._events)
            result["callback_errors"] = deepcopy(self._callback_errors)
            return result

    @property
    def callback_errors(self) -> list[dict[str, Any]]:
        return self.snapshot(include_events=False)["callback_errors"]


@dataclass
class JobHandle:
    job_id: str
    control: JobControl = field(default_factory=JobControl)
    progress: JobProgress | None = None

    def __post_init__(self) -> None:
        if self.progress is None:
            self.progress = JobProgress(self.job_id)

    def cancel(self) -> None:
        self.control.cancel()
        self.progress.update("cancellation_requested", status="cancelling")

    def snapshot(self) -> dict[str, Any]:
        return self.progress.snapshot()


class ResourceMonitor:
    """Best-effort, dependency-free runtime and process resource metadata."""

    def __init__(self, *, memory_budget_mb: int | None = None, max_threads: int | None = None) -> None:
        self.memory_budget_mb = memory_budget_mb
        self.max_threads = max_threads
        self._started_wall = 0.0
        self._started_cpu = 0.0

    def start(self) -> "ResourceMonitor":
        self._started_wall = time.perf_counter()
        self._started_cpu = process_time()
        return self

    def snapshot(self) -> dict[str, Any]:
        usage: Any = None
        if hasattr(resource, "getrusage"):
            try:
                usage = resource.getrusage(resource.RUSAGE_SELF)
            except (OSError, ValueError):
                usage = None
        peak_rss_mb: float | None = None
        if usage is not None:
            value = float(usage.ru_maxrss)
            # Linux reports KiB; macOS reports bytes.
            peak_rss_mb = value / (1024 * 1024) if value > 10_000_000 else value / 1024
        cuda: dict[str, Any] = {"available": False}
        try:
            import torch

            cuda["available"] = bool(torch.cuda.is_available())
            if cuda["available"]:
                cuda["allocated_mb"] = float(torch.cuda.memory_allocated() / (1024 * 1024))
                cuda["reserved_mb"] = float(torch.cuda.memory_reserved() / (1024 * 1024))
        except Exception:
            pass
        return sanitize_for_json({
            "wall_seconds": time.perf_counter() - self._started_wall if self._started_wall else 0.0,
            "cpu_seconds": process_time() - self._started_cpu if self._started_cpu else 0.0,
            "peak_rss_mb": peak_rss_mb,
            "memory_budget_mb": self.memory_budget_mb,
            "memory_limit_enforced": False,
            "max_threads": self.max_threads,
            "cuda": cuda,
        })

    def finish(self) -> dict[str, Any]:
        return self.snapshot()


__all__ = [
    "JobCancelled", "JobControl", "JobHandle", "JobProgress", "MODE_POLICIES", "ModePolicy",
    "OrchestrationError", "ResourceMonitor", "TimeLimitExceeded", "apply_mode", "resolve_policy",
]
