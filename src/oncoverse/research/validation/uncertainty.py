"""Prediction uncertainty, MC dropout, selective prediction, and split conformal sets."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ...core.exceptions import DataValidationError
from ...evaluation.metrics import _as_vector, _ordered_labels
from ...integrations.deep import TorchModelAdapter, predict_with_mc_dropout
from ...random_seeds import validate_random_seed
from ._utils import (
    classification_probabilities,
    finite_float,
    positive_int,
    probability_level,
    probability_matrix,
)
from .results import (
    ConformalEvaluation,
    ConformalMetadata,
    ConformalPredictionResult,
    EnsembleUncertainty,
    InferenceStatus,
    MCDropoutResult,
    SelectivePredictionResult,
    to_jsonable,
)


CLINICAL_CERTAINTY_WARNING = (
    "Confidence, entropy, ensemble disagreement, MC-dropout variance, and conformal coverage "
    "are model-based statistical quantities, never clinical certainty."
)


def prediction_entropy(
    probabilities: Any,
    *,
    base: float = np.e,
    normalized: bool = False,
) -> np.ndarray:
    """Shannon entropy in bits (base=2) or nats (base=e); zero probabilities contribute zero."""
    matrix = classification_probabilities(probabilities)
    logarithm_base = finite_float(base, "base")
    if logarithm_base <= 0 or np.isclose(logarithm_base, 1.0):
        raise DataValidationError("base must be positive and different from one")
    if not isinstance(normalized, (bool, np.bool_)):
        raise DataValidationError("normalized must be boolean")
    positive = matrix > 0
    entropy = -np.sum(
        np.where(positive, matrix * np.log(np.where(positive, matrix, 1.0)), 0.0), axis=1
    ) / np.log(logarithm_base)
    if normalized:
        entropy = entropy / np.log(matrix.shape[1])
    if not np.isfinite(entropy).all():
        raise DataValidationError("Entropy must be finite")
    return entropy


def ensemble_uncertainty(
    probabilities: Any,
    *,
    model_axis: int = 0,
    quantile_level: float = 0.95,
) -> EnsembleUncertainty:
    """Summarize an ensemble shaped (models, samples, classes), or move a specified model axis."""
    if hasattr(probabilities, "detach"):
        probabilities = probabilities.detach().cpu().numpy()
    try:
        array = np.asarray(probabilities, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Ensemble probabilities must be numeric") from exc
    if array.ndim != 3:
        raise DataValidationError("Ensemble probabilities must have shape (models, samples, classes)")
    if isinstance(model_axis, (bool, np.bool_)) or not isinstance(model_axis, (int, np.integer)):
        raise DataValidationError("model_axis must be an integer")
    if not -3 <= int(model_axis) < 3:
        raise DataValidationError("model_axis is out of bounds")
    stack = np.moveaxis(array, int(model_axis), 0)
    if stack.shape[0] < 2:
        raise DataValidationError("Ensemble disagreement requires at least two models/passes")
    level = probability_level(quantile_level, "quantile_level", allow_zero=False, allow_one=False)
    matrices = [
        classification_probabilities(member, name=f"ensemble member {index}")
        for index, member in enumerate(stack)
    ]
    if len({matrix.shape for matrix in matrices}) != 1:
        raise DataValidationError("All ensemble members must have identical sample and class shapes")
    stack = np.stack(matrices, axis=0)
    mean = np.mean(stack, axis=0)
    variance = np.var(stack, axis=0, ddof=0)
    member_entropy = np.stack([prediction_entropy(member, normalized=False) for member in stack], axis=0)
    predictive = prediction_entropy(mean, normalized=False)
    expected = np.mean(member_entropy, axis=0)
    mutual_information = np.maximum(0.0, predictive - expected)
    disagreement = np.argmax(stack, axis=2) != np.argmax(mean, axis=1)[None, :]
    disagreement = np.mean(disagreement, axis=0)
    tail = (1.0 - level) / 2.0
    quantiles = np.quantile(stack, [tail, 1.0 - tail], axis=0).transpose(1, 2, 0)
    warnings = [
        "The mutual-information decomposition relies on conditional member independence and is only a heuristic when members are correlated",
        "Ensemble quantiles are conditional Monte Carlo/ensemble ranges, not patient-population confidence intervals",
        CLINICAL_CERTAINTY_WARNING,
    ]
    return EnsembleUncertainty(
        mean_probabilities=mean, probability_variance=variance,
        predictive_entropy=predictive, expected_entropy=expected,
        mutual_information=mutual_information, total_variance=np.mean(variance, axis=1),
        disagreement=disagreement, probability_quantiles=quantiles,
        n_models=int(stack.shape[0]),
        assumptions=["Ensemble members share the same class-column order", "Members are fitted before uncertainty estimation"],
        warnings=warnings,
    )


def _decision_scores(probabilities: np.ndarray, criterion: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    entropy = prediction_entropy(probabilities)
    ordered = np.sort(probabilities, axis=1)
    confidence = ordered[:, -1]
    margin = ordered[:, -1] - ordered[:, -2]
    if criterion == "confidence":
        return confidence, margin, entropy
    if criterion == "margin":
        return confidence, margin, entropy
    if criterion == "entropy":
        return confidence, margin, entropy
    raise DataValidationError("criterion must be 'confidence', 'margin', or 'entropy'")


def _target_indices(y_true: Any, probabilities: np.ndarray, labels: Any = None) -> tuple[np.ndarray, np.ndarray]:
    truth = _as_vector(y_true, name="y_true")
    if len(truth) != len(probabilities):
        raise DataValidationError("y_true and probabilities must have equal sample counts")
    ordered = _ordered_labels(truth) if labels is None else _as_vector(labels, name="labels")
    if len(ordered) != probabilities.shape[1]:
        raise DataValidationError("labels must match the probability column count")
    if np.unique(ordered).size != len(ordered):
        raise DataValidationError("labels must be unique")
    if any(value not in set(ordered) for value in truth) or np.unique(truth).size != len(ordered):
        raise DataValidationError("y_true must contain every declared class and no undeclared class")
    indices = np.asarray([np.flatnonzero(ordered == value)[0] for value in truth], dtype=int)
    return truth, indices


def choose_abstention_threshold(
    probabilities: Any,
    *,
    target_coverage: float = 0.9,
    criterion: str = "confidence",
) -> dict[str, Any]:
    """Choose a validation threshold by empirical coverage; ties can make coverage conservative."""
    matrix = classification_probabilities(probabilities)
    coverage_target = probability_level(target_coverage, "target_coverage", allow_zero=False, allow_one=True)
    confidence, margin, entropy = _decision_scores(matrix, str(criterion).lower())
    if criterion == "confidence":
        values = confidence
        threshold = float(np.quantile(values, 1.0 - coverage_target, method="higher"))
    elif criterion == "margin":
        values = margin
        threshold = float(np.quantile(values, 1.0 - coverage_target, method="higher"))
    elif criterion == "entropy":
        values = entropy
        threshold = float(np.quantile(values, coverage_target, method="lower"))
    else:
        raise DataValidationError("criterion must be 'confidence', 'margin', or 'entropy'")
    accepted = values >= threshold if criterion != "entropy" else values <= threshold
    actual_coverage = float(np.mean(accepted))
    warnings = [
        "Thresholds must be selected on validation data and evaluated on an untouched test split",
        "Empirical coverage can be optimistic after threshold tuning",
        CLINICAL_CERTAINTY_WARNING,
    ]
    if actual_coverage > coverage_target + 1e-12:
        warnings.append("Ties made actual validation coverage more conservative than the target")
    return {
        "criterion": str(criterion).lower(), "threshold": threshold,
        "target_coverage": coverage_target, "validation_coverage": actual_coverage,
        "n_validation_samples": len(matrix), "fitting_split": "validation",
        "assumptions": ["Validation patients are independent of base-model training and test patients"],
        "warnings": warnings,
    }


def selective_prediction(
    y_true: Any,
    probabilities: Any,
    *,
    threshold: float = 0.5,
    criterion: str = "confidence",
    labels: Any = None,
    minimum_coverage: float | None = None,
) -> SelectivePredictionResult:
    """Apply an abstention rule and report coverage/risk without interpreting confidence as clinical certainty."""
    matrix = classification_probabilities(probabilities)
    truth, target_indices = _target_indices(y_true, matrix, labels=labels)
    criterion_name = str(criterion).lower()
    confidence, margin, entropy = _decision_scores(matrix, criterion_name)
    if criterion_name == "entropy":
        cutoff = finite_float(threshold, "threshold")
        if cutoff < 0:
            raise DataValidationError("Entropy thresholds must be non-negative")
        accepted = entropy <= cutoff
    else:
        cutoff = probability_level(threshold, "threshold", allow_zero=True, allow_one=True)
        values = confidence if criterion_name == "confidence" else margin
        accepted = values >= cutoff
    predictions = np.argmax(matrix, axis=1)
    correct = predictions == target_indices
    coverage = float(np.mean(accepted))
    selected = int(np.sum(accepted))
    baseline_accuracy = float(np.mean(correct))
    selective_accuracy = float(np.mean(correct[accepted])) if selected else None
    selected_risk = None if selective_accuracy is None else 1.0 - selective_accuracy
    baseline_risk = 1.0 - baseline_accuracy
    risk_reduction = None if selected_risk is None or baseline_risk == 0 else (baseline_risk - selected_risk) / baseline_risk
    warnings = [
        "The abstention threshold must be fixed on validation data before independent test evaluation",
        "Accuracy conditional on acceptance can be misleading if coverage changes across populations",
        CLINICAL_CERTAINTY_WARNING,
    ]
    if minimum_coverage is not None:
        floor = probability_level(minimum_coverage, "minimum_coverage", allow_zero=True, allow_one=True)
        if coverage < floor:
            warnings.append(f"Coverage {coverage:.3f} is below the requested minimum {floor:.3f}")
    status = InferenceStatus.OK if selected == len(truth) else (
        InferenceStatus.ALL_ABSTAINED if selected == 0 else InferenceStatus.OK_WITH_ABSTENTIONS
    )
    return SelectivePredictionResult(
        predictions=predictions, confidence_scores=confidence, entropy=entropy,
        statuses=["accepted" if value else "abstained" for value in accepted], accepted=accepted,
        coverage=coverage, abstention_rate=1.0 - coverage,
        selective_accuracy=selective_accuracy, selected_risk=selected_risk,
        baseline_accuracy=baseline_accuracy, risk_reduction=risk_reduction,
        threshold=cutoff, criterion=criterion_name, inference_status=status,
        assumptions=["Threshold selection and evaluation use disjoint patient-level splits", "Coverage/risk are population-dependent"],
        warnings=warnings,
    )


def _raw_matrix(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise DataValidationError("Model outputs must be non-empty one- or two-dimensional arrays")
    if not np.isfinite(array).all():
        raise DataValidationError("Model outputs must be finite")
    return array


def _looks_like_probabilities(array: np.ndarray) -> bool:
    in_range = bool(np.all(array >= 0.0) and np.all(array <= 1.0))
    normalized = array.shape[1] == 1 or bool(np.allclose(array.sum(axis=1), 1.0, rtol=1e-6, atol=1e-6))
    return in_range and normalized


def _raw_to_probabilities(array: np.ndarray, kind: str) -> np.ndarray:
    if kind == "probabilities":
        return classification_probabilities(array)
    if kind != "logits":
        raise DataValidationError("output_kind must be 'auto', 'logits', 'probabilities', or 'raw'")
    if array.shape[1] == 1:
        positive = 1.0 / (1.0 + np.exp(-np.clip(array[:, 0], -700.0, 700.0)))
        return np.column_stack((1.0 - positive, positive))
    shifted = array - np.max(array, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def mc_dropout_uncertainty(
    model_or_adapter: Any,
    X: Any,
    *,
    samples: int = 20,
    dropout_rate: float | None = None,
    batch_size: int = 32,
    device: str | None = None,
    output_kind: str = "auto",
    seed: int = 42,
) -> MCDropoutResult:
    """Collect stochastic probability passes by reusing integrations.deep.predict_with_mc_dropout.

    The existing utility returns raw mean/std only. Calling it with one pass at a
    time preserves every stochastic probability draw, allowing probability-level
    variance and entropy decomposition instead of incorrectly softmaxing an
    averaged logit. Model modes and dropout rates are restored by that utility.
    """
    import torch

    adapter = isinstance(model_or_adapter, TorchModelAdapter)
    model = model_or_adapter.model if adapter else model_or_adapter
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model_or_adapter must be a torch.nn.Module or TorchModelAdapter")
    count = positive_int(samples, "samples", minimum=2)
    random_seed = validate_random_seed(seed)
    resolved_device = str(model_or_adapter.device if adapter and device is None else (device or "cpu"))
    kind = str(output_kind).strip().lower()
    if adapter and kind == "auto":
        loss_kind = getattr(model_or_adapter, "_loss_kind", None)
        kind = {"cross_entropy": "logits", "bce": "logits", "mse": "raw"}.get(loss_kind, "auto")
    if kind not in {"auto", "logits", "probabilities", "raw"}:
        raise DataValidationError("output_kind must be 'auto', 'logits', 'probabilities', or 'raw'")
    dropout_names = [name for name, module in model.named_modules() if "dropout" in type(module).__name__.lower()]
    warnings = [
        "MC-dropout uncertainty is conditional on one fitted model and its dropout approximation",
        "It does not capture dataset shift, label uncertainty, parameter non-identifiability, or all epistemic uncertainty",
        CLINICAL_CERTAINTY_WARNING,
    ]
    if not dropout_names:
        warnings.append("No dropout modules were detected; repeated passes may be deterministic and cannot quantify dropout uncertainty")
    if kind == "auto":
        warnings.append("Output kind was auto-detected; specify output_kind for ambiguous binary outputs")
    assumptions = ["Dropout is enabled only during stochastic passes", "Stochastic passes preserve sample order and class columns"]
    cuda_devices = list(range(torch.cuda.device_count())) if resolved_device.startswith("cuda") else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(random_seed)
        with torch.inference_mode():
            if kind == "raw":
                mean_raw, std_raw = predict_with_mc_dropout(
                    model, X, samples=count, dropout_rate=dropout_rate,
                    batch_size=batch_size, device=resolved_device,
                )
                raw_values = _raw_matrix(mean_raw)
                std_values = _raw_matrix(std_raw)
            else:
                raw_passes: list[np.ndarray] = []
                for _ in range(count):
                    mean_pass, _ = predict_with_mc_dropout(
                        model, X, samples=1, dropout_rate=dropout_rate,
                        batch_size=batch_size, device=resolved_device,
                    )
                    raw_passes.append(_raw_matrix(mean_pass))
                if len({value.shape for value in raw_passes}) != 1:
                    raise DataValidationError("MC-dropout passes must have identical output shapes")
                raw_stack = np.stack(raw_passes, axis=0)
                raw_values = np.mean(raw_stack, axis=0)
                std_values = np.std(raw_stack, axis=0, ddof=0)
                resolved_kind = kind
                if resolved_kind == "auto":
                    resolved_kind = "probabilities" if _looks_like_probabilities(raw_passes[0]) else "logits"
                probability_stack = np.stack(
                    [_raw_to_probabilities(value, resolved_kind) for value in raw_passes], axis=0
                )
    if kind == "raw":
        return MCDropoutResult(
            mean_raw_output=raw_values, raw_output_std=std_values,
            mean_probabilities=None, probability_variance=None, ensemble=None,
            n_passes=count, inference_status=InferenceStatus.UNCERTAINTY_UNAVAILABLE,
            assumptions=assumptions,
            warnings=warnings + ["Raw-output uncertainty does not provide classification entropy or abstention scores"],
        )
    ensemble = ensemble_uncertainty(probability_stack, model_axis=0)
    warnings.extend(ensemble.warnings)
    total_variance = float(np.max(ensemble.total_variance))
    if not dropout_names or total_variance <= np.finfo(float).eps:
        status = InferenceStatus.DETERMINISTIC_NO_DROPOUT if not dropout_names else InferenceStatus.UNCERTAINTY_UNAVAILABLE
        warnings.append("MC probability variance is effectively zero; uncertainty estimates are unavailable or uninformative")
    else:
        status = InferenceStatus.OK
    return MCDropoutResult(
        mean_raw_output=raw_values, raw_output_std=std_values,
        mean_probabilities=ensemble.mean_probabilities,
        probability_variance=ensemble.probability_variance, ensemble=ensemble,
        n_passes=count, inference_status=status, assumptions=assumptions, warnings=warnings,
    )


class SplitConformalClassifier:
    """Split conformal classification with nonconformity ``1 - p_true``.

    Under exchangeable calibration/test patients the prediction sets have
    finite-sample marginal coverage at least ``1-alpha``. This is not a
    conditional, per-patient, or clinical-certainty guarantee.
    """

    def __init__(self, metadata: ConformalMetadata):
        if not isinstance(metadata, ConformalMetadata):
            raise TypeError("metadata must be ConformalMetadata")
        self.metadata = metadata
        self.alpha = float(metadata.alpha)
        self.quantile = float(metadata.quantile)
        self.labels = np.asarray(metadata.labels, dtype=object)

    @classmethod
    def fit(
        cls,
        y_true: Any,
        probabilities: Any,
        *,
        alpha: float = 0.1,
        labels: Any = None,
        calibration_ids: Any = None,
        model_training_ids: Any = None,
    ) -> "SplitConformalClassifier":
        level = probability_level(alpha, "alpha", allow_zero=False, allow_one=False)
        matrix = probability_matrix(probabilities)
        truth, _ = _target_indices(y_true, matrix, labels=labels)
        ordered = _ordered_labels(truth) if labels is None else _as_vector(labels, name="labels")
        identifiers: list[Any] = []
        warnings: list[str] = []
        assumptions = [
            "Calibration and test patients are exchangeable",
            "The base model was frozen before conformal fitting",
            "The calibration split is disjoint from base-model training",
        ]
        if calibration_ids is not None:
            ids = _as_vector(calibration_ids, name="calibration_ids")
            if len(ids) != len(truth) or np.unique(ids).size != len(ids):
                raise DataValidationError("calibration_ids must be unique and aligned with the calibration samples")
            identifiers = to_jsonable(ids)
            if model_training_ids is not None:
                training_ids = _as_vector(model_training_ids, name="model_training_ids")
                overlap = {str(value) for value in ids} & {str(value) for value in training_ids}
                if overlap:
                    raise DataValidationError("Conformal calibration identifiers overlap base-model training identifiers")
        else:
            warnings.append("Identifier-level calibration/training/test disjointness was not verified")
        target_indices = np.asarray([np.flatnonzero(ordered == value)[0] for value in truth], dtype=int)
        scores = 1.0 - matrix[np.arange(len(truth)), target_indices]
        n = len(scores)
        rank = int(np.ceil((n + 1) * (1.0 - level)))
        if rank > n:
            quantile = 1.0
            warnings.append("Alpha is below the finite-sample resolution; all classes will be included to preserve coverage")
        else:
            quantile = float(np.partition(scores, rank - 1)[rank - 1])
        warnings.extend([
            "Conformal coverage is marginal over exchangeable patients and may fail under distribution shift",
            CLINICAL_CERTAINTY_WARNING,
        ])
        return cls(ConformalMetadata(
            alpha=level, quantile=quantile, n_calibration_samples=n,
            labels=to_jsonable(ordered), calibration_ids=identifiers,
            assumptions=assumptions, warnings=warnings,
        ))

    def predict(self, probabilities: Any) -> ConformalPredictionResult:
        matrix = probability_matrix(probabilities)
        if matrix.shape[1] != len(self.labels):
            raise DataValidationError("Probability columns do not match the fitted conformal class set")
        scores = 1.0 - matrix
        included = scores <= self.quantile + np.finfo(float).eps
        sets = [to_jsonable(self.labels[row]) for row in included]
        warnings = list(self.metadata.warnings)
        empty = int(np.sum(~included.any(axis=1)))
        if empty:
            warnings.append(f"{empty} conformal prediction set(s) are empty; empty sets are valid but operationally require an abstention policy")
        return ConformalPredictionResult(
            prediction_sets=sets, set_matrix=included,
            inference_status=InferenceStatus.EMPTY_PREDICTION_SETS if empty else InferenceStatus.OK,
            assumptions=list(self.metadata.assumptions), warnings=warnings, metadata=self.metadata,
        )

    def evaluate(
        self,
        y_true: Any,
        probabilities: Any,
        *,
        test_ids: Any = None,
    ) -> ConformalEvaluation:
        matrix = probability_matrix(probabilities)
        truth, target_indices = _target_indices(y_true, matrix, labels=self.labels)
        if test_ids is not None:
            identifiers = _as_vector(test_ids, name="test_ids")
            if len(identifiers) != len(truth) or np.unique(identifiers).size != len(truth):
                raise DataValidationError("test_ids must be unique and aligned")
            if self.metadata.calibration_ids:
                overlap = {str(value) for value in identifiers} & {str(value) for value in self.metadata.calibration_ids}
                if overlap:
                    raise DataValidationError("Conformal calibration and test identifiers overlap")
        prediction = self.predict(matrix)
        warnings = list(prediction.warnings)
        if test_ids is None:
            warnings.append("Test/calibration identifier disjointness was not verified")
        included = prediction.set_matrix[np.arange(len(truth)), target_indices]
        sizes = prediction.set_matrix.sum(axis=1)
        return ConformalEvaluation(
            coverage=float(np.mean(included)), average_set_size=float(np.mean(sizes)),
            empty_set_rate=float(np.mean(sizes == 0)), singleton_rate=float(np.mean(sizes == 1)),
            n_samples=len(truth), target_coverage=1.0 - self.alpha,
            inference_status=InferenceStatus.OK,
            assumptions=list(self.metadata.assumptions), warnings=warnings,
        )

    def state_dict(self) -> dict[str, Any]:
        return {"metadata": self.metadata.to_dict()}

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "SplitConformalClassifier":
        if not isinstance(state, Mapping) or "metadata" not in state:
            raise DataValidationError("A conformal state requires metadata")
        return cls(ConformalMetadata(**dict(state["metadata"])))


__all__ = [
    "CLINICAL_CERTAINTY_WARNING", "SplitConformalClassifier", "choose_abstention_threshold",
    "ensemble_uncertainty", "mc_dropout_uncertainty", "prediction_entropy", "selective_prediction",
]
