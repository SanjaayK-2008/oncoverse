from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .tracker import ExperimentTracker


def compare_experiments(experiment_ids: list[str] | None = None, *, tracker: ExperimentTracker | None = None, output_path: str | Path | None = None) -> pd.DataFrame:
    tracker = tracker or ExperimentTracker()
    comparison = tracker.compare(experiment_ids)
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(destination, index=False)
    return comparison


def rank_experiments(comparison: pd.DataFrame, metric: str, *, ascending: bool = False) -> pd.DataFrame:
    if metric not in comparison.columns:
        raise KeyError(f"Metric column not found: {metric}")
    return comparison.sort_values(metric, ascending=ascending, na_position="last").reset_index(drop=True)
