"""Post-hoc temperature scaling fitted only on a declared validation split."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ...core.exceptions import DataValidationError
from ...evaluation.calibration import calibration_metrics
from ...evaluation.metrics import _as_vector, _ordered_labels, bootstrap_confidence_interval
from ...integrations.deep import _resolve_device
from ...random_seeds import validate_random_seed
from ._utils import finite_float, positive_int, probability_matrix
from .results import (
    CalibrationEvaluation,
    CalibrationFitResult,
    CalibrationMetadata,
    ConfidenceInterval,
    EvidenceScope,
    SerializableMapping,
    to_jsonable,
)


CALIBRATION_CLINICAL_WARNING = (
    "Calibration measures probabilistic reliability under exchangeable evaluation data; "
    "it does not establish clinical certainty, safety, or benefit."
)


def _score_array(scores: Any, n_samples: int, *, name: str = "scores") -> np.ndarray:
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()
    try:
        array = np.asarray(scores, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"{name} must contain real numeric values") from exc
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] != n_samples or array.shape[1] == 0:
        raise DataValidationError(f"{name} must have one row per sample and at least one column")
    if not np.isfinite(array).all():
        raise DataValidationError(f"{name} must contain only finite values")
    return array


def _sample_ids(values: Any, n_samples: int) -> list[Any]:
    if values is None:
        return []
    identifiers = _as_vector(values, name="sample_ids")
    if len(identifiers) != n_samples:
        raise DataValidationError("sample_ids must align with the samples")
    if np.unique(identifiers).size != n_samples:
        raise DataValidationError("sample_ids must be unique; calibration fitting requires independent units")
    return to_jsonable(identifiers)


def _infer_input_kind(array: np.ndarray) -> tuple[str, list[str]]:
    in_unit_range = bool(np.all(array >= 0.0) and np.all(array <= 1.0))
    rows_sum_to_one = array.shape[1] == 1 or bool(np.allclose(array.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6))
    if in_unit_range and rows_sum_to_one:
        return "probabilities", [
            "Input was auto-detected as probabilities; pass input_kind='logits' for binary logits that happen to lie in [0, 1]"
        ]
    return "logits", []


def _to_logits(array: np.ndarray, kind: str, *, single_binary: bool) -> np.ndarray:
    if kind == "logits":
        return array
    if np.any(array < 0.0) or np.any(array > 1.0):
        raise DataValidationError("Probability inputs must lie within [0, 1]")
    if array.shape[1] > 1 and not np.allclose(array.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6):
        raise DataValidationError("Two-column and multiclass probability rows must sum to one")
    epsilon = np.finfo(np.float64).eps
    clipped = np.clip(array, epsilon, 1.0 - epsilon)
    if single_binary:
        return np.log(clipped / (1.0 - clipped))
    return np.log(clipped)


class TemperatureScaler:
    """A fitted scalar temperature applied before sigmoid/softmax.

    ``predict_proba`` preserves binary one-column convention. Binary two-logit
    and multiclass outputs retain their original column count and class order.
    """

    def __init__(self, metadata: CalibrationMetadata, *, temperature: float | None = None):
        if not isinstance(metadata, CalibrationMetadata):
            raise TypeError("metadata must be CalibrationMetadata")
        value = metadata.temperature if temperature is None else finite_float(temperature, "temperature")
        if not np.isfinite(value) or value <= 0:
            raise DataValidationError("temperature must be a positive finite number")
        self.temperature = float(value)
        self.metadata = metadata
        self.metadata.temperature = self.temperature

    @classmethod
    def fit(
        cls,
        y_true: Any,
        scores: Any,
        *,
        input_kind: str = "auto",
        labels: Any = None,
        fitting_split: str = "validation",
        dataset_id: str | None = None,
        sample_ids: Any = None,
        device: str | None = "cpu",
        max_iter: int = 100,
        learning_rate: float = 0.1,
        tolerance: float = 1e-7,
        temperature_bounds: tuple[float, float] = (0.05, 10.0),
        metadata: Mapping[str, Any] | None = None,
    ) -> "TemperatureScaler":
        """Fit by deterministic full-batch NLL; fitting on test/training splits is rejected."""
        import torch
        import torch.nn.functional as functional

        if fitting_split != "validation":
            raise DataValidationError("Temperature scaling must be fitted on a validation-only split")
        truth = _as_vector(y_true, name="y_true")
        array = _score_array(scores, len(truth))
        observed_labels = _ordered_labels(truth)
        if labels is None:
            ordered = observed_labels
        else:
            ordered = _as_vector(labels, name="labels")
            if not np.array_equal(ordered, observed_labels):
                raise DataValidationError("labels must match the sorted observed class labels and their probability column order")
        if len(ordered) < 2:
            raise DataValidationError("Temperature scaling requires at least two observed classes")
        n_classes = 2 if array.shape[1] == 1 else int(array.shape[1])
        if len(ordered) != n_classes:
            raise DataValidationError("Probability/logit columns must match the observed class count (one column means binary)")
        if np.unique(truth).size != len(ordered):
            raise DataValidationError("Every class must be observed in the calibration split")
        single_binary = array.shape[1] == 1
        kind = str(input_kind).strip().lower()
        if kind not in {"auto", "logits", "probabilities"}:
            raise DataValidationError("input_kind must be 'auto', 'logits', or 'probabilities'")
        notices: list[str] = []
        if kind == "auto":
            kind, auto_notices = _infer_input_kind(array)
            notices.extend(auto_notices)
        logits_numpy = _to_logits(array, kind, single_binary=single_binary)
        if kind == "probabilities" and (np.any(array <= 0.0) or np.any(array >= 1.0)):
            notices.append("Zero/one probabilities were clipped to floating-point epsilon before fitting temperature scaling")
        iterations = positive_int(max_iter, "max_iter")
        rate = finite_float(learning_rate, "learning_rate")
        tolerance_value = finite_float(tolerance, "tolerance")
        if rate <= 0 or tolerance_value < 0:
            raise DataValidationError("learning_rate must be positive and tolerance non-negative")
        try:
            lower, upper = (float(item) for item in temperature_bounds)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("temperature_bounds must contain two finite positive numbers") from exc
        if not np.isfinite([lower, upper]).all() or not 0 < lower < upper:
            raise DataValidationError("temperature_bounds must satisfy 0 < lower < upper")
        resolved_device = _resolve_device(device)
        logits = torch.as_tensor(logits_numpy, dtype=torch.float64, device=resolved_device)
        target_indices = torch.as_tensor(
            np.asarray([np.flatnonzero(ordered == value)[0] for value in truth], dtype=np.int64),
            device=resolved_device,
        )
        target_binary = torch.as_tensor((truth == ordered[1]).astype(np.float64), device=resolved_device)
        log_temperature = torch.nn.Parameter(torch.zeros((), dtype=torch.float64, device=resolved_device))
        optimizer = torch.optim.LBFGS(
            [log_temperature], lr=rate, max_iter=iterations,
            tolerance_grad=tolerance_value, tolerance_change=tolerance_value,
            line_search_fn="strong_wolfe",
        )

        def loss_tensor() -> Any:
            divisor = torch.exp(log_temperature)
            scaled = logits / divisor
            if single_binary:
                return functional.binary_cross_entropy_with_logits(scaled[:, 0], target_binary)
            return functional.cross_entropy(scaled, target_indices)

        def loss_value(temperature: float | None = None) -> float:
            if temperature is None:
                loss = loss_tensor()
            else:
                scaled = logits / temperature
                if single_binary:
                    loss = functional.binary_cross_entropy_with_logits(scaled[:, 0], target_binary)
                else:
                    loss = functional.cross_entropy(scaled, target_indices)
            return float(loss.detach().cpu())

        def closure() -> Any:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_tensor()
            loss.backward()
            return loss

        before = loss_value(1.0)
        try:
            with torch.enable_grad():
                optimizer.step(closure)
        except RuntimeError as exc:
            raise DataValidationError(f"Temperature optimization failed: {exc}") from exc
        with torch.no_grad():
            temperature = float(torch.exp(log_temperature).clamp(min=lower, max=upper).cpu())
        after = loss_value(temperature)
        if not np.isfinite([before, after]).all():
            raise DataValidationError("Temperature optimization produced a non-finite loss")
        identifiers = _sample_ids(sample_ids, len(truth))
        if len(truth) < 50:
            notices.append("Fewer than 50 calibration samples can produce an unstable temperature")
        if np.isclose(temperature, lower) or np.isclose(temperature, upper):
            notices.append("The fitted temperature reached an optimization bound; calibration may be weakly identified")
        if dataset_id is None:
            notices.append("dataset_id was not supplied; validation/test patient-level independence cannot be audited")
        optimizer_state = optimizer.state_dict().get("state", {}).get(0, {})
        n_iterations = int(optimizer_state.get("n_iter", iterations))
        if n_iterations >= iterations:
            notices.append("Temperature optimization reached max_iter; convergence is not guaranteed")
        base_metadata = {
            "temperature": temperature,
            "input_kind": kind,
            "n_classes": n_classes,
            "labels": to_jsonable(ordered),
            "positive_label": to_jsonable(ordered[1]),
            "n_calibration_samples": len(truth),
            "fitting_split": fitting_split,
            "dataset_id": dataset_id,
            "sample_ids": identifiers,
            "temperature_bounds": [lower, upper],
            "optimizer": {
                "name": "torch.optim.LBFGS", "max_iter": iterations, "learning_rate": rate,
                "tolerance": tolerance_value, "device": str(resolved_device),
                "torch_version": torch.__version__, "n_iter": n_iterations,
                "function_evaluations": int(optimizer_state.get("func_evals", 0)),
            },
        }
        if metadata:
            allowed = {item for item in CalibrationMetadata.__dataclass_fields__}
            unknown = set(metadata) - allowed
            if unknown:
                raise DataValidationError(f"Unknown calibration metadata fields: {sorted(unknown)}")
            protected = {
                "temperature", "fitting_split", "input_kind", "n_classes", "labels",
                "positive_label", "n_calibration_samples", "sample_ids",
                "temperature_bounds", "optimizer", "version", "method",
            }
            if set(metadata) & protected:
                raise DataValidationError("Caller metadata cannot override fitted shape, split, method, or optimizer fields")
            base_metadata.update(dict(metadata))
        fitted_metadata = CalibrationMetadata(**base_metadata)
        fitted_metadata.warnings = list(notices)
        scaler = cls(fitted_metadata)
        scaler.fit_notices_ = list(notices)
        scaler.fit_loss_before_ = before
        scaler.fit_loss_after_ = after
        return scaler

    def predict_proba(self, scores: Any, *, input_kind: str | None = None) -> np.ndarray:
        """Apply the fitted temperature and return finite probabilities."""
        import torch
        import torch.nn.functional as functional

        n_samples = int(len(scores)) if hasattr(scores, "__len__") else 1
        array = _score_array(scores, n_samples)
        if array.shape[1] not in ({1} if self.metadata.n_classes == 2 else {self.metadata.n_classes}):
            raise DataValidationError("Score columns do not match the fitted calibration shape")
        kind = self.metadata.input_kind if input_kind is None else str(input_kind).lower()
        if kind not in {"logits", "probabilities"}:
            raise DataValidationError("input_kind must be 'logits' or 'probabilities'")
        logits = _to_logits(array, kind, single_binary=array.shape[1] == 1)
        tensor = torch.as_tensor(logits, dtype=torch.float64)
        with torch.inference_mode():
            if tensor.shape[1] == 1:
                result = torch.sigmoid(tensor[:, 0] / self.temperature).cpu().numpy()
            else:
                result = torch.softmax(tensor / self.temperature, dim=1).cpu().numpy()
        result = np.asarray(result, dtype=np.float64)
        if not np.isfinite(result).all():
            raise DataValidationError("Temperature scaling produced non-finite probabilities")
        return result

    transform = predict_proba

    def state_dict(self) -> dict[str, Any]:
        return {"metadata": self.metadata.to_dict(), "temperature": self.temperature}

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "TemperatureScaler":
        if not isinstance(state, Mapping) or "metadata" not in state:
            raise DataValidationError("A temperature scaler state requires metadata")
        metadata = CalibrationMetadata(**dict(state["metadata"]))
        return cls(metadata, temperature=state.get("temperature", metadata.temperature))


def fit_temperature_scaling(
    y_true: Any,
    scores: Any,
    *,
    n_bins: int = 10,
    **kwargs: Any,
) -> CalibrationFitResult:
    """Fit on validation data and reuse existing calibration metrics before/after fitting."""
    scaler = TemperatureScaler.fit(y_true, scores, **kwargs)
    input_kind = kwargs.get("input_kind", "auto")
    before_probs = TemperatureScaler(
        CalibrationMetadata(
            temperature=1.0, input_kind=scaler.metadata.input_kind,
            n_classes=scaler.metadata.n_classes, labels=list(scaler.metadata.labels),
        )
    ).predict_proba(scores, input_kind=input_kind if input_kind != "auto" else None)
    before = calibration_metrics(y_true, before_probs, n_bins=n_bins)
    after = calibration_metrics(y_true, scaler.predict_proba(scores), n_bins=n_bins)
    warnings = list(scaler.fit_notices_) + list(before["warnings"]) + list(after["warnings"])
    warnings.extend([
        CALIBRATION_CLINICAL_WARNING,
        "Temperature fitting and pre/post metrics on validation data are not independent test performance",
    ])
    result = CalibrationFitResult(
        scaler=scaler, metadata=scaler.metadata,
        validation_metrics_before=before, validation_metrics_after=after,
        validation_loss_before=scaler.fit_loss_before_, validation_loss_after=scaler.fit_loss_after_,
        assumptions=[
            "The validation split was not used to train or select the base model",
            "Calibration examples are independent of model-training examples",
            "Class-column order is fixed and identical between fitting and evaluation",
        ],
        warnings=warnings,
    )
    return result


def evaluate_temperature_calibration(
    scaler: TemperatureScaler,
    y_true: Any,
    scores: Any,
    *,
    split: str = "test",
    dataset_id: str | None = None,
    sample_ids: Any = None,
    input_kind: str | None = None,
    n_bins: int = 10,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> CalibrationEvaluation:
    """Evaluate a fitted scaler on an independent test/external split, optionally with IID bootstrap CIs."""
    if not isinstance(scaler, TemperatureScaler):
        raise TypeError("scaler must be a fitted TemperatureScaler")
    if split not in {"test", "external_test"}:
        raise DataValidationError("Calibration evaluation requires split='test' or 'external_test'")
    truth = _as_vector(y_true, name="y_true")
    labels = np.asarray(scaler.metadata.labels, dtype=object)
    if labels.ndim != 1 or np.unique(truth).size != len(labels) or any(value not in set(labels) for value in truth):
        raise DataValidationError("The independent test split must contain every fitted class exactly in the declared label set")
    identifiers = _sample_ids(sample_ids, len(truth))
    overlap: set[str] = set()
    if identifiers and scaler.metadata.sample_ids:
        overlap = {str(value) for value in identifiers} & {str(value) for value in scaler.metadata.sample_ids}
        if overlap:
            raise DataValidationError("Calibration/test sample identifiers overlap; independent evaluation is not possible")
    probabilities = scaler.predict_proba(scores, input_kind=input_kind)
    metrics = calibration_metrics(truth, probabilities, n_bins=n_bins)
    notices = list(metrics["warnings"]) + list(scaler.metadata.warnings)
    assumptions = [
        "The base model and temperature were frozen before test evaluation",
        "Test patients are independent of fitting/validation patients",
        "Test sampling is exchangeable for marginal coverage and bootstrap intervals",
    ]
    if not identifiers or not scaler.metadata.sample_ids:
        notices.append("Identifier-level train/validation/test disjointness was not verified; supply unique sample_ids")
    if dataset_id is not None and dataset_id == scaler.metadata.dataset_id:
        notices.append("The same dataset_id was used for fitting and evaluation; confirm patient-level disjointness or use an external cohort")
    if split == "external_test":
        assumptions.append("External evaluation may involve distribution shift; calibration transfer is not guaranteed")
    intervals: dict[str, ConfidenceInterval] = {}
    if n_bootstrap:
        count = positive_int(n_bootstrap, "n_bootstrap")
        random_seed = validate_random_seed(seed)
        indices = np.arange(len(truth))

        def sampled_metrics(sample_indices: np.ndarray) -> dict[str, Any]:
            sampled = calibration_metrics(truth[sample_indices], probabilities[sample_indices], n_bins=n_bins)
            return {
                "ece": sampled["ece"], "mce": sampled["mce"],
                "brier_score": sampled["brier_score"], "log_loss": sampled["log_loss"],
            }

        raw = bootstrap_confidence_interval(
            sampled_metrics, data=indices, callable_uses_indices=True,
            confidence=0.95, n_bootstrap=count, seed=random_seed,
        )
        for name, values in raw["metric_intervals"].items():
            if values["lower"] is None or values["upper"] is None:
                continue
            intervals[name] = ConfidenceInterval(
                level=0.95, lower=values["lower"], upper=values["upper"],
                point_estimate=metrics.get("expected_calibration_error" if name == "ece" else name),
                method="IID percentile bootstrap on independent test patients",
                n_samples=len(truth), n_bootstrap=count,
                valid_resamples=int(raw["valid_bootstrap_samples"]), seed=random_seed,
                assumptions=assumptions, warnings=list(raw["warnings"]),
            )
        notices.extend(raw["warnings"])
        notices.append("Bootstrap CIs quantify test-patient sampling under IID assumptions, not calibration-parameter or clinical uncertainty")
    notices.append(CALIBRATION_CLINICAL_WARNING)
    return CalibrationEvaluation(
        split=split, n_samples=len(truth), metrics=metrics, confidence_intervals=intervals,
        metadata=scaler.metadata, assumptions=assumptions, warnings=notices,
        evidence_scope=EvidenceScope.DISTRIBUTION_SHIFT if split == "external_test" else EvidenceScope.PATIENT_SAMPLING,
    )


__all__ = [
    "CALIBRATION_CLINICAL_WARNING", "TemperatureScaler", "evaluate_temperature_calibration",
    "fit_temperature_scaling",
]
