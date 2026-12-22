from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from .lazy import import_api, require


def _tracking_uri(tracking_uri: str | Path | None) -> str:
    if tracking_uri is None:
        return (Path.cwd() / "mlruns").resolve().as_uri()
    if isinstance(tracking_uri, Path):
        return tracking_uri.expanduser().resolve().as_uri()
    if not isinstance(tracking_uri, str) or not tracking_uri.strip():
        raise ValueError("tracking_uri must be a non-empty string, Path, or None")
    return tracking_uri


def _mapping(value: Any, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


@contextmanager
def mlflow_run(
    experiment_name: str | None = None,
    tracking_uri: str | Path | None = None,
    **kwargs: Any,
) -> Iterator[Any]:
    """Start an MLflow run with local tracking unless a URI is explicit."""
    if experiment_name is not None and (not isinstance(experiment_name, str) or not experiment_name):
        raise ValueError("experiment_name must be a non-empty string or None")
    selected_uri = _tracking_uri(tracking_uri)
    mlflow = require("mlflow")
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(selected_uri)
    try:
        with mlflow.start_run(experiment_name=experiment_name, **kwargs) as run:
            yield run
    finally:
        mlflow.set_tracking_uri(previous_uri)


def log_params(parameters: Mapping[str, Any]) -> None:
    """Log parameters to the active MLflow run."""
    values = _mapping(parameters, "parameters")
    mlflow = require("mlflow")
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError("parameter names must be non-empty strings")
        mlflow.log_param(key, value)


def log_metrics(metrics: Mapping[str, float], step: int | None = None) -> None:
    """Log finite metrics to the active MLflow run."""
    values = _mapping(metrics, "metrics")
    if step is not None and (
        isinstance(step, (bool, np.bool_)) or not isinstance(step, Integral) or step < 0
    ):
        raise ValueError("step must be a non-negative integer or None")
    mlflow = require("mlflow")
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError("metric names must be non-empty strings")
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError("metric values must be finite real numbers")
        options = {} if step is None else {"step": int(step)}
        mlflow.log_metric(key, float(value), **options)


def log_artifact(path: str | Path, artifact_path: str | None = None) -> None:
    """Log a local file to the active MLflow run."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"artifact file does not exist: {target}")
    if artifact_path is not None and (not isinstance(artifact_path, str) or not artifact_path):
        raise ValueError("artifact_path must be a non-empty string or None")
    mlflow = require("mlflow")
    mlflow.log_artifact(str(target), artifact_path=artifact_path)


@contextmanager
def wandb_run(
    project: str | None = None,
    name: str | None = None,
    mode: str = "offline",
    **kwargs: Any,
) -> Iterator[Any]:
    """Start a W&B run offline by default and finish it on every exit."""
    if project is not None and (not isinstance(project, str) or not project):
        raise ValueError("project must be a non-empty string or None")
    if name is not None and (not isinstance(name, str) or not name):
        raise ValueError("name must be a non-empty string or None")
    if not isinstance(mode, str) or mode.lower() not in {"offline", "online", "disabled"}:
        raise ValueError("mode must be 'offline', 'online', or 'disabled'")
    wandb = require("wandb")
    run = wandb.init(project=project, name=name, mode=mode.lower(), **kwargs)
    try:
        yield run
    except BaseException:
        wandb.finish(exit_code=1)
        raise
    else:
        wandb.finish(exit_code=0)


def dvc_add(path: str | Path, repo_dir: str | Path = ".") -> Any:
    """Add a local path to a DVC repository."""
    repo_root = Path(repo_dir).expanduser()
    if not repo_root.is_dir():
        raise FileNotFoundError(f"DVC repository directory does not exist: {repo_root}")
    target = Path(path).expanduser()
    if not target.is_absolute():
        target = repo_root / target
    if not target.exists():
        raise FileNotFoundError(f"DVC target does not exist: {target}")
    repo_class = import_api("dvc", "repo.Repo")
    with repo_class(root_dir=str(repo_root.resolve())) as repo:
        return repo.add(str(target.resolve()))


log_parameters = log_params


__all__ = ["dvc_add", "log_artifact", "log_metrics", "log_params", "log_parameters", "mlflow_run", "wandb_run"]
