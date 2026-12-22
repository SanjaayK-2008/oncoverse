"""Structured, serializable research-validation result records."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ...core.exceptions import DataValidationError


class EvidenceScope(str, Enum):
    PATIENT_SAMPLING = "patient_sampling"
    SINGLE_FIT = "single_fit"
    SEED_STABILITY = "seed_stability"
    FOLD_STABILITY = "fold_stability"
    DISTRIBUTION_SHIFT = "distribution_shift"


class InferenceStatus(str, Enum):
    OK = "ok"
    OK_WITH_ABSTENTIONS = "ok_with_abstentions"
    ALL_ABSTAINED = "all_abstained"
    EMPTY_PREDICTION_SETS = "empty_prediction_sets"
    DETERMINISTIC_NO_DROPOUT = "deterministic_no_dropout"
    UNCERTAINTY_UNAVAILABLE = "uncertainty_unavailable"


def to_jsonable(value: Any) -> Any:
    """Convert result records to strict JSON values (non-finite numbers become null)."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class SerializableMapping(Mapping[str, Any]):
    """Mapping-style access for dataclasses, plus strict JSON serialization."""

    def __getitem__(self, key: str) -> Any:
        if key not in {item.name for item in fields(self)}:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return (item.name for item in fields(self))

    def __len__(self) -> int:
        return len(fields(self))

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(asdict(self))

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


@dataclass
class ConfidenceInterval(SerializableMapping):
    level: float = 0.95
    lower: float | None = None
    upper: float | None = None
    point_estimate: float | None = None
    method: str = "unspecified"
    n_samples: int | None = None
    n_bootstrap: int | None = None
    valid_resamples: int | None = None
    seed: int | None = None
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class PracticalSignificance(SerializableMapping):
    minimum_important_difference: float | None = None
    estimated_magnitude_meets_threshold: bool | None = None
    interval_entirely_beyond_threshold: bool | None = None
    statistically_significant: bool | None = None
    classification: str = "not_assessed"
    note: str = "A minimum important difference must be specified in the metric's native units."


@dataclass
class StatisticalTestResult(SerializableMapping):
    test: str
    method: str
    statistic: float | None
    p_value: float | None
    effect_size: float | None
    effect_size_name: str
    effect_magnitude: str
    n_samples: int | None
    confidence_interval: ConfidenceInterval | None
    assumptions: list[str]
    warnings: list[str]
    practical_significance: PracticalSignificance
    evidence_scope: EvidenceScope = EvidenceScope.PATIENT_SAMPLING
    reproducibility_scope: str = "single_analysis"
    generalizability: str = "Requires independent patient populations and external validation."
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultipleTestingResult(SerializableMapping):
    method: str
    alpha: float
    p_values: list[float]
    adjusted_p_values: list[float]
    reject: list[bool]
    n_tests: int
    n_rejected: int
    assumptions: list[str]
    warnings: list[str]


@dataclass
class RunVariabilityResult(SerializableMapping):
    scope: str
    n_runs: int
    metrics: dict[str, dict[str, float | int | None]]
    assumptions: list[str]
    warnings: list[str]
    reproducibility_scope: str
    generalizability: str
    population_confidence_intervals: None = None


@dataclass
class CalibrationMetadata(SerializableMapping):
    method: str = "temperature_scaling"
    version: int = 1
    temperature: float = 1.0
    input_kind: str = "auto"
    n_classes: int = 2
    labels: list[Any] = field(default_factory=list)
    positive_label: Any = None
    n_calibration_samples: int = 0
    fitting_split: str = "validation"
    dataset_id: str | None = None
    sample_ids: list[Any] = field(default_factory=list)
    temperature_bounds: list[float] = field(default_factory=lambda: [0.05, 10.0])
    optimizer: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    reproducibility_scope: str = "single_fitted_model_and_validation_split"
    generalizability: str = "Calibration transfer must be checked on independent external data."


@dataclass
class CalibrationFitResult(SerializableMapping):
    scaler: Any = None
    metadata: CalibrationMetadata | None = None
    validation_metrics_before: dict[str, Any] = field(default_factory=dict)
    validation_metrics_after: dict[str, Any] = field(default_factory=dict)
    validation_loss_before: float | None = None
    validation_loss_after: float | None = None
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    evidence_scope: EvidenceScope = EvidenceScope.SINGLE_FIT
    reproducibility_scope: str = "single_fitted_model_and_validation_split"
    generalizability: str = "Validation improvement is not evidence of external calibration."

    def to_dict(self) -> dict[str, Any]:
        payload = SerializableMapping.to_dict(self)
        payload["scaler"] = self.scaler.state_dict() if self.scaler is not None else None
        return payload


@dataclass
class CalibrationEvaluation(SerializableMapping):
    split: str
    n_samples: int
    metrics: dict[str, Any]
    confidence_intervals: dict[str, ConfidenceInterval]
    metadata: CalibrationMetadata | None
    assumptions: list[str]
    warnings: list[str]
    evidence_scope: EvidenceScope = EvidenceScope.PATIENT_SAMPLING
    reproducibility_scope: str = "single_fitted_model_and_independent_test_split"
    generalizability: str = "Coverage of exchangeable test patients does not establish clinical certainty."


@dataclass
class EnsembleUncertainty(SerializableMapping):
    mean_probabilities: np.ndarray
    probability_variance: np.ndarray
    predictive_entropy: np.ndarray
    expected_entropy: np.ndarray
    mutual_information: np.ndarray
    total_variance: np.ndarray
    disagreement: np.ndarray
    probability_quantiles: np.ndarray
    n_models: int
    assumptions: list[str]
    warnings: list[str]
    reproducibility_scope: str = "conditional_on_fitted_ensemble"
    generalizability: str = "Disagreement is model-based, not a clinical-certainty estimate."


@dataclass
class SelectivePredictionResult(SerializableMapping):
    predictions: np.ndarray
    confidence_scores: np.ndarray
    entropy: np.ndarray
    statuses: list[str]
    accepted: np.ndarray
    coverage: float
    abstention_rate: float
    selective_accuracy: float | None
    selected_risk: float | None
    baseline_accuracy: float
    risk_reduction: float | None
    threshold: float
    criterion: str
    inference_status: InferenceStatus
    assumptions: list[str]
    warnings: list[str]
    reproducibility_scope: str = "threshold_and_evaluation_split_dependent"
    generalizability: str = "Coverage and risk must be re-estimated on independent populations."


@dataclass
class MCDropoutResult(SerializableMapping):
    mean_raw_output: np.ndarray
    raw_output_std: np.ndarray
    mean_probabilities: np.ndarray | None
    probability_variance: np.ndarray | None
    ensemble: EnsembleUncertainty | None
    n_passes: int
    inference_status: InferenceStatus
    assumptions: list[str]
    warnings: list[str]
    reproducibility_scope: str = "conditional_on_fitted_model_dropout_and_seed"
    generalizability: str = "MC dropout does not capture data shift, clinical uncertainty, or all model uncertainty."


@dataclass
class ConformalMetadata(SerializableMapping):
    method: str = "split_conformal_top_label"
    alpha: float = 0.1
    quantile: float = 1.0
    n_calibration_samples: int = 0
    labels: list[Any] = field(default_factory=list)
    calibration_ids: list[Any] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ConformalPredictionResult(SerializableMapping):
    prediction_sets: list[list[Any]]
    set_matrix: np.ndarray
    inference_status: InferenceStatus
    assumptions: list[str]
    warnings: list[str]
    metadata: ConformalMetadata | None = None
    reproducibility_scope: str = "conditional_on_fitted_model_and_calibration_split"
    generalizability: str = "Marginal exchangeability coverage is not a per-patient clinical guarantee."


@dataclass
class ConformalEvaluation(SerializableMapping):
    coverage: float
    average_set_size: float
    empty_set_rate: float
    singleton_rate: float
    n_samples: int
    target_coverage: float
    inference_status: InferenceStatus
    assumptions: list[str]
    warnings: list[str]
    generalizability: str = "Marginal coverage does not imply conditional or clinical certainty."


def _flatten(record: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in record.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(_flatten(value, name))
        elif isinstance(value, (list, tuple, set)):
            flattened[name] = json.dumps(to_jsonable(value), allow_nan=False, sort_keys=True)
        elif value is None:
            flattened[name] = ""
        else:
            flattened[name] = str(to_jsonable(value))
    return flattened


def save_result_json(result: Any, path: str | Path) -> Path:
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {destination.parent}")
    payload = result.to_dict() if hasattr(result, "to_dict") else to_jsonable(result)
    destination.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return destination


def save_results_csv(results: Sequence[Any] | Any, path: str | Path) -> Path:
    destination = Path(path)
    if not destination.parent.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {destination.parent}")
    records = list(results) if isinstance(results, (list, tuple)) else [results]
    if not records:
        raise DataValidationError("At least one result is required for CSV serialization")
    dictionaries = [
        item.to_dict() if hasattr(item, "to_dict") else to_jsonable(item)
        for item in records
    ]
    if not all(isinstance(item, Mapping) for item in dictionaries):
        raise DataValidationError("CSV rows must be result mappings")
    rows = [_flatten(item) for item in dictionaries]
    columns = sorted({key for row in rows for key in row})
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return destination


__all__ = [
    "CalibrationEvaluation", "CalibrationFitResult", "CalibrationMetadata",
    "ConfidenceInterval", "ConformalEvaluation", "ConformalMetadata",
    "ConformalPredictionResult", "EnsembleUncertainty", "EvidenceScope",
    "InferenceStatus", "MCDropoutResult", "MultipleTestingResult",
    "PracticalSignificance", "RunVariabilityResult", "SelectivePredictionResult",
    "StatisticalTestResult", "save_result_json", "save_results_csv", "to_jsonable",
]
