from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ..core.exceptions import ConfigurationError
from ..core.paths import RESULTS_DIR
from ..utils.helpers import flatten_dict, make_experiment_id, sanitize_for_json
from ..utils.io import write_json


class ExperimentTracker:
    def __init__(self, root_dir: str | Path = RESULTS_DIR / "experiments"):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "experiments.csv"

    def _path(self, experiment_id: str) -> Path:
        if not experiment_id or "/" in experiment_id or "\\" in experiment_id:
            raise ConfigurationError("Invalid experiment identifier")
        return self.root_dir / f"{experiment_id}.json"

    def create(
        self,
        name: str,
        *,
        config: dict[str, Any] | None = None,
        dataset_info: dict[str, Any] | None = None,
        seed: int = 42,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        record = {
            "experiment_id": make_experiment_id(name), "name": name,
            "timestamp": datetime.now(timezone.utc).isoformat(), "status": "created",
            "configuration": config or {}, "dataset": dataset_info or {}, "seed": seed,
            "model_parameters": (config or {}).get("model", {}), "training_history": [],
            "metrics": {}, "checkpoint": None, "plots": [], "error": None, "tags": tags or [],
        }
        self.save(record)
        self._rebuild_index()
        return record

    def save(self, record: dict[str, Any]) -> Path:
        path = self._path(record["experiment_id"])
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_json(path, sanitize_for_json(record))
        return path

    def get(self, experiment_id: str) -> dict[str, Any]:
        import json
        path = self._path(experiment_id)
        if not path.is_file():
            raise ConfigurationError(f"Experiment not found: {experiment_id}")
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def update(self, experiment_id: str, **updates: Any) -> dict[str, Any]:
        record = self.get(experiment_id)
        record.update(sanitize_for_json(updates))
        self.save(record)
        self._rebuild_index()
        return record

    def list(self, *, status: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        import json
        records = []
        for path in sorted(self.root_dir.glob("*.json"), reverse=True):
            with path.open("r", encoding="utf-8") as handle:
                record = json.load(handle)
            if status is None or record.get("status") == status:
                records.append(record)
        return records[:limit] if limit else records

    def delete(self, experiment_id: str) -> None:
        path = self._path(experiment_id)
        if not path.is_file():
            raise ConfigurationError(f"Experiment not found: {experiment_id}")
        path.unlink()
        self._rebuild_index()

    def compare(self, experiment_ids: list[str] | None = None) -> pd.DataFrame:
        records = self.list() if experiment_ids is None else [self.get(identifier) for identifier in experiment_ids]
        rows = []
        for record in records:
            row = {"experiment_id": record["experiment_id"], "name": record["name"], "status": record["status"], "seed": record["seed"]}
            row.update({f"config.{key}": value for key, value in flatten_dict(record.get("configuration", {})).items()})
            row.update({f"metric.{key}": value for key, value in flatten_dict(record.get("metrics", {})).items()})
            row["checkpoint"] = record.get("checkpoint")
            rows.append(row)
        return pd.DataFrame(rows)

    def _rebuild_index(self) -> None:
        records = self.list()
        if not records:
            if self.index_path.exists():
                self.index_path.unlink()
            return
        rows = [{key: record.get(key) for key in ("experiment_id", "name", "timestamp", "status", "seed", "checkpoint")} for record in records]
        pd.DataFrame(rows).to_csv(self.index_path, index=False)
