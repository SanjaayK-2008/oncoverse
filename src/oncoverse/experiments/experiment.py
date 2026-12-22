from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..core.exceptions import TrainingError
from ..core.logging import configure_logging
from ..core.paths import ARTIFACTS_DIR, CONFIGS_DIR, FIGURES_DIR, LOGS_DIR
from ..core.reproducibility import set_random_seed
from ..data.loader import dataset_summary, load_dataset
from ..data.preprocessing import create_preprocessor, encode_target
from ..data.splitting import split_dataset
from ..data.validation import validate_or_raise
from ..models.factory import create_model
from ..training.trainer import Trainer
from ..utils.helpers import sanitize_for_json
from .tracker import ExperimentTracker


class Experiment:
    def __init__(self, tracker: ExperimentTracker, record: dict[str, Any]):
        self.tracker = tracker
        self.record = record

    @property
    def experiment_id(self) -> str:
        return self.record["experiment_id"]

    def update(self, **values: Any) -> dict[str, Any]:
        self.record = self.tracker.update(self.experiment_id, **values)
        return self.record

    def log_history(self, rows: list[dict[str, Any]]) -> None:
        self.update(training_history=rows)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        self.update(metrics=metrics)

    @contextmanager
    def run(self) -> Iterator["Experiment"]:
        self.update(status="running")
        try:
            yield self
        except Exception as exc:
            self.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        else:
            self.update(status="completed")


class ExperimentRunner:
    def __init__(self, tracker: ExperimentTracker | None = None, *, artifacts_dir: Path = ARTIFACTS_DIR):
        self.tracker = tracker or ExperimentTracker()
        self.artifacts_dir = Path(artifacts_dir)
        self.checkpoints_dir = self.artifacts_dir / "checkpoints"
        self.results_dir = self.artifacts_dir / "results"
        self.figures_dir = self.artifacts_dir / "figures"
        self.logs_dir = self.artifacts_dir / "logs"
        for directory in (self.checkpoints_dir, self.results_dir, self.figures_dir, self.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def run(self, config: dict[str, Any], *, name: str | None = None) -> dict[str, Any]:
        data_config = config["data"]
        training_config = config.get("training", {})
        task = training_config.get("task", "classification")
        seed = int(config.get("experiment", {}).get("seed", 42))
        set_random_seed(seed)
        configure_logging(training_config.get("log_level", "INFO"), self.logs_dir, experiment_name=name or "experiment")
        source = data_config.get("path")
        target = data_config["target"]
        if source is None and "X" in data_config and "y" in data_config:
            import numpy as np
            import pandas as pd
            raw = pd.DataFrame(np.asarray(data_config["X"]), columns=data_config.get("columns") or [f"feature_{index}" for index in range(np.asarray(data_config["X"]).shape[1])])
            raw[target] = np.asarray(data_config["y"])
        else:
            if source is None:
                raise TrainingError("Experiment configuration requires data.path or inline X/y")
            raw = load_dataset(source)
        report = validate_or_raise(raw, target=target, schema=data_config.get("schema"))
        record = self.tracker.create(
            name or f"{config['model']['name']}-{Path(str(source)).stem if source else 'inline'}",
            config=config, dataset_info=report.to_dict(), seed=seed,
            tags=data_config.get("tags", []),
        )
        experiment = Experiment(self.tracker, record)
        with experiment.run():
            experiment.update(dataset=report.to_dict())
            frame = raw.copy()
            y = frame.pop(target).to_numpy()
            split = split_dataset(
                frame, y, test_size=data_config.get("test_size", 0.2), validation_size=data_config.get("validation_size", 0.2),
                strategy=data_config.get("split_strategy", "auto"), groups=frame[data_config["group_column"]].to_numpy() if data_config.get("group_column") else None,
                timestamps=frame[data_config["time_column"]].to_numpy() if data_config.get("time_column") else None,
                seed=seed,
            )
            preprocessing_config = dict(data_config.get("preprocessing", {}))
            preprocessing_config.setdefault("task", task)
            preprocessor = create_preprocessor(preprocessing_config)(split.X_train, split.y_train)
            X_train = preprocessor.transform(split.X_train)
            X_val = preprocessor.transform(split.X_val) if len(split.X_val) else None
            X_test = preprocessor.transform(split.X_test)
            target_encoder = None
            if task == "classification":
                y_train_encoded, target_encoder = encode_target(split.y_train)
                y_val_encoded = target_encoder.transform(split.y_val) if split.y_val is not None and len(split.y_val) else None
                y_test_encoded = target_encoder.transform(split.y_test)
            else:
                y_train_encoded = split.y_train.astype(float)
                y_val_encoded = split.y_val.astype(float) if split.y_val is not None and len(split.y_val) else None
                y_test_encoded = split.y_test.astype(float)
            model_config = config["model"]
            n_outputs = len(target_encoder.classes_) if target_encoder is not None else 1
            model = create_model(model_config, input_dim=X_train.shape[1], output_dim=n_outputs, task=task, seed=seed)
            trainer = Trainer(task=task, device=training_config.get("device", "auto"), seed=seed, output_dir=self.checkpoints_dir / experiment.experiment_id)
            result = trainer.fit(
                model, X_train, y_train_encoded, X_val, y_val_encoded,
                epochs=training_config.get("epochs", 20), batch_size=training_config.get("batch_size", 32),
                learning_rate=training_config.get("learning_rate", 1e-3), weight_decay=training_config.get("weight_decay", 0.0),
                optimizer_name=training_config.get("optimizer", "adamw"), scheduler_name=training_config.get("scheduler", "plateau"),
                loss_name=training_config.get("loss"), class_weights=training_config.get("class_weights"),
                gradient_clip=training_config.get("gradient_clip", 1.0), early_stopping_patience=training_config.get("early_stopping_patience", 10),
                early_stopping_monitor=training_config.get("early_stopping_monitor", "val_loss"), early_stopping_mode=training_config.get("early_stopping_mode", "min"),
                checkpoint_name="best", preprocessor=preprocessor, target_encoder=target_encoder, config=config,
                feature_names=preprocessor.feature_names_out_, resampling=training_config.get("resampling", "none"), verbose=training_config.get("verbose", True),
            )
            experiment.log_history(result.history)
            from ..evaluation.evaluator import evaluate_model
            evaluation_dir = self.results_dir / experiment.experiment_id
            test_metrics = evaluate_model(
                result.model, X_test, y_test_encoded, task=task, output_dir=evaluation_dir,
                prefix="test", generate_plots=training_config.get("generate_plots", True), threshold=training_config.get("threshold", 0.5),
            )
            metrics = {"test": {key: value for key, value in test_metrics.items() if key not in {"artifacts"}}}
            if X_val is not None:
                val_metrics = evaluate_model(
                    result.model, X_val, y_val_encoded, task=task, output_dir=evaluation_dir,
                    prefix="validation", generate_plots=False, threshold=training_config.get("threshold", 0.5),
                )
                metrics["validation"] = {key: value for key, value in val_metrics.items() if key not in {"artifacts"}}
            experiment.update(metrics=sanitize_for_json(metrics), checkpoint=result.checkpoint_path, plots=test_metrics.get("plot_paths", []))
        self.tracker._rebuild_index()
        return experiment.record


def run_experiment(config_path: str | Path, *, name: str | None = None, artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    from ..core.config import load_config
    config = load_config(config_path)
    return ExperimentRunner(artifacts_dir=artifacts_dir).run(config, name=name)
