from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..core.config import deep_merge
from ..experiments.experiment import ExperimentRunner
from .tracker import ExperimentTracker


def run_ablation(
    base_config: dict[str, Any],
    variations: dict[str, dict[str, Any]],
    *,
    runner: ExperimentRunner | None = None,
    tracker: ExperimentTracker | None = None,
) -> dict[str, dict[str, Any]]:
    runner = runner or ExperimentRunner(tracker=tracker)
    results: dict[str, dict[str, Any]] = {}
    for name, overrides in variations.items():
        config = deep_merge(base_config, overrides)
        results[name] = runner.run(config, name=f"ablation-{name}")
    return results


class AblationStudy:
    def __init__(self, base_config: dict[str, Any], variations: dict[str, dict[str, Any]], *, runner: ExperimentRunner | None = None):
        self.base_config = deepcopy(base_config)
        self.variations = deepcopy(variations)
        self.runner = runner or ExperimentRunner()

    def run(self) -> dict[str, dict[str, Any]]:
        return run_ablation(self.base_config, self.variations, runner=self.runner)
