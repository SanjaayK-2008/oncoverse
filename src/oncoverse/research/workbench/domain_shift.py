"""Domain-shift metrics, source-only adaptation, and group/site evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error,
    r2_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ...models.neural_networks import BaseNeuralModel
from ...training.trainer import Trainer
from ._utils import positive_int


def _matrix(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError(f"{name} must be a two-dimensional array with at least two samples")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def rbf_mmd(
    source: Any,
    target: Any,
    *,
    gamma: float | None = None,
    permutations: int = 0,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Biased squared MMD with an RBF median-heuristic bandwidth and optional permutation p-value."""
    first = _matrix(source, "source")
    second = _matrix(target, "target")
    if first.shape[1] != second.shape[1]:
        raise ValueError("source and target must have the same feature dimension")
    permutations = positive_int(permutations, "permutations", minimum=0)
    combined = np.concatenate([first, second], axis=0)
    if len(combined) > 512:
        rng = np.random.default_rng(seed)
        combined = combined[rng.choice(len(combined), 512, replace=False)]
    distances = cdist(combined, combined, metric="sqeuclidean")
    positive = distances[distances > 0]
    median = float(np.median(positive)) if positive.size else 1.0
    selected_gamma = 1.0 / max(median, 1e-12) if gamma is None else float(gamma)
    if not np.isfinite(selected_gamma) or selected_gamma <= 0:
        raise ValueError("gamma must be positive and finite")

    def statistic(x: np.ndarray, y: np.ndarray) -> float:
        xx = np.exp(-selected_gamma * cdist(x, x, metric="sqeuclidean"))
        yy = np.exp(-selected_gamma * cdist(y, y, metric="sqeuclidean"))
        xy = np.exp(-selected_gamma * cdist(x, y, metric="sqeuclidean"))
        return max(0.0, float(xx.mean() + yy.mean() - 2 * xy.mean()))

    observed = statistic(first, second)
    p_value = None
    if permutations:
        rng = np.random.default_rng(seed)
        pooled = np.concatenate([first, second], axis=0)
        n_first = len(first)
        exceed = 0
        for _ in range(permutations):
            shuffled = rng.permutation(pooled)
            exceed += statistic(shuffled[:n_first], shuffled[n_first:]) >= observed
        p_value = (exceed + 1) / (permutations + 1)
    return {
        "mmd_squared": observed, "gamma": selected_gamma,
        "source_samples": len(first), "target_samples": len(second), "permutation_p_value": p_value,
    }


def classifier_two_sample_shift(source: Any, target: Any, *, folds: int = 5, seed: int = 42) -> dict[str, Any]:
    """Cross-validated domain-classifier accuracy/AUC; 0.5 accuracy denotes chance."""
    first = _matrix(source, "source")
    second = _matrix(target, "target")
    if first.shape[1] != second.shape[1]:
        raise ValueError("source and target must have the same feature dimension")
    folds = positive_int(folds, "folds")
    folds = min(folds, len(first), len(second))
    if folds < 2:
        raise ValueError("at least two samples per domain are required")
    X = np.concatenate([first, second], axis=0)
    y = np.concatenate([np.zeros(len(first), dtype=int), np.ones(len(second), dtype=int)])
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    probabilities = cross_val_predict(classifier, X, y, cv=cv, method="predict_proba")[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    accuracy = float(accuracy_score(y, predictions))
    auc = float(roc_auc_score(y, probabilities))
    return {
        "accuracy": accuracy, "auc": auc, "normalized_accuracy": 2 * accuracy - 1,
        "folds": folds, "note": "0.5 accuracy / 0.5 AUC indicate no detectable two-sample separation.",
    }


def feature_shift(source: Any, target: Any, *, psi_bins: int = 10) -> dict[str, Any]:
    """Per-feature Wasserstein, standardized mean, covariance, and PSI summaries."""
    first = _matrix(source, "source")
    second = _matrix(target, "target")
    if first.shape[1] != second.shape[1]:
        raise ValueError("source and target must have the same feature dimension")
    bins = positive_int(psi_bins, "psi_bins", minimum=2)
    pooled_std = np.sqrt((first.var(axis=0) + second.var(axis=0)) / 2)
    standardized_mean = np.abs(first.mean(axis=0) - second.mean(axis=0)) / np.maximum(pooled_std, 1e-12)
    correlations_first = np.corrcoef(first, rowvar=False)
    correlations_second = np.corrcoef(second, rowvar=False)
    correlations_first = np.nan_to_num(correlations_first)
    correlations_second = np.nan_to_num(correlations_second)
    covariance_distance = float(np.linalg.norm(correlations_first - correlations_second, ord="fro"))
    wasserstein = np.array([wasserstein_distance(first[:, index], second[:, index]) for index in range(first.shape[1])])
    psi = []
    epsilon = 1e-6
    for index in range(first.shape[1]):
        quantiles = np.unique(np.quantile(first[:, index], np.linspace(0, 1, bins + 1)[1:-1]))
        if not len(quantiles):
            source_counts = np.array([len(first), 0.0])
            target_counts = np.array([np.isclose(second[:, index], first[0, index]).sum(), len(second) - np.isclose(second[:, index], first[0, index]).sum()], dtype=float)
        else:
            source_counts = np.histogram(first[:, index], bins=quantiles)[0].astype(float)
            target_counts = np.histogram(second[:, index], bins=quantiles)[0].astype(float)
            source_counts = np.r_[source_counts, len(first) - source_counts.sum()]
            target_counts = np.r_[target_counts, len(second) - target_counts.sum()]
        source_fraction = np.clip(source_counts / len(first), epsilon, None)
        target_fraction = np.clip(target_counts / len(second), epsilon, None)
        psi.append(float(np.sum((target_fraction - source_fraction) * np.log(target_fraction / source_fraction))))
    return {
        "wasserstein_mean": float(wasserstein.mean()), "wasserstein_max": float(wasserstein.max()),
        "standardized_mean_difference_mean": float(standardized_mean.mean()),
        "standardized_mean_difference_max": float(standardized_mean.max()),
        "correlation_frobenius_distance": covariance_distance,
        "population_stability_index_mean": float(np.mean(psi)), "population_stability_index_max": float(np.max(psi)),
        "per_feature_psi": psi,
    }


def domain_shift_report(source: Any, target: Any, *, permutations: int = 0, seed: int = 42) -> dict[str, Any]:
    """Descriptive two-sample diagnostics; these metrics do not themselves adapt a model."""
    return {
        "mmd": rbf_mmd(source, target, permutations=permutations, seed=seed),
        "domain_classifier": classifier_two_sample_shift(source, target, seed=seed),
        "feature_shift": feature_shift(source, target),
        "interpretation": "Descriptive covariate-shift diagnostics; no domain adaptation algorithm is implied.",
    }


def _safe_roc_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float | None:
    classes = np.unique(y_true)
    try:
        if probabilities.ndim == 1 or probabilities.shape[1] == 2:
            return float(roc_auc_score(y_true, probabilities[:, 1] if probabilities.ndim == 2 else probabilities))
        if len(classes) == probabilities.shape[1]:
            return float(roc_auc_score(y_true, probabilities, multi_class="ovr", average="macro"))
    except ValueError:
        return None
    return None


def evaluate_groups(
    y_true: Any,
    y_pred: Any,
    groups: Any,
    *,
    task: str = "classification",
    probabilities: Any = None,
    minimum_group_size: int = 1,
) -> dict[str, Any]:
    """Compute overall, per-site, worst-group, and disparity metrics."""
    if task not in {"classification", "regression"}:
        raise ValueError("task must be classification or regression")
    truth = np.asarray(y_true).reshape(-1)
    prediction = np.asarray(y_pred).reshape(-1)
    group_values = np.asarray(groups).reshape(-1)
    minimum_group_size = positive_int(minimum_group_size, "minimum_group_size")
    if len(truth) != len(prediction) or len(truth) != len(group_values) or len(truth) == 0:
        raise ValueError("truth, prediction, and groups must be non-empty and row-aligned")
    probability_values = None
    if probabilities is not None:
        probability_values = np.asarray(probabilities)
        if probability_values.ndim == 1:
            probability_values = probability_values[:, None]
        if probability_values.shape[0] != len(truth):
            raise ValueError("probabilities must align with truth")

    def metrics(indices: np.ndarray) -> dict[str, float | None]:
        target = truth[indices]
        predicted = prediction[indices]
        if task == "classification":
            result: dict[str, float | None] = {
                "accuracy": float(accuracy_score(target, predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
                "f1_macro": float(f1_score(target, predicted, average="macro", zero_division=0)),
            }
            if probability_values is not None:
                result["roc_auc"] = _safe_roc_auc(target, probability_values[indices])
            return result
        result = {"mae": float(mean_absolute_error(target, predicted)), "rmse": float(np.sqrt(np.mean((target - predicted) ** 2)))}
        result["r2"] = float(r2_score(target, predicted)) if len(target) >= 2 and np.var(target) > 0 else None
        return result

    per_group: dict[str, dict[str, Any]] = {}
    eligible: list[tuple[str, np.ndarray]] = []
    for group in np.unique(group_values):
        indices = np.flatnonzero(group_values == group)
        row = {"samples": int(len(indices)), **metrics(indices)}
        per_group[str(group)] = row
        if len(indices) >= minimum_group_size:
            eligible.append((str(group), indices))
    if not eligible:
        raise ValueError("no group meets minimum_group_size")
    primary = "accuracy" if task == "classification" else "r2"
    valid = [(name, per_group[name][primary]) for name, _ in eligible if per_group[name][primary] is not None]
    worst_group = min(valid, key=lambda item: item[1])[0] if valid else None
    worst_value = min(value for _, value in valid) if valid else None
    macro_value = float(np.mean([value for _, value in valid])) if valid else None
    return {
        "task": task, "overall": metrics(np.arange(len(truth))), "groups": per_group,
        "eligible_groups": [name for name, _ in eligible], "primary_metric": primary,
        "worst_group": {"name": worst_group, "value": worst_value},
        "macro_group_value": macro_value,
        "macro_minus_worst_gap": None if macro_value is None or worst_value is None else float(macro_value - worst_value),
    }


evaluate_sites = evaluate_groups


@dataclass
class AdaptationResult:
    source_only_model: Any
    source_metrics: dict[str, Any]
    target_metrics: dict[str, Any]
    shift_report: dict[str, Any] | None
    training_result: Any = None
    method: str = "source_only"


class DomainAdaptationExperiment:
    """Source-only baseline plus optional user-supplied adaptation callback.

    No unsupervised adaptation algorithm is claimed. ``adapter`` lets a researcher
    plug in a real method receiving source data and unlabeled target features.
    """

    def __init__(
        self,
        model: Any,
        X_source: Any,
        y_source: Any,
        X_target: Any,
        y_target: Any | None = None,
        *,
        source_groups: Any = None,
        target_groups: Any = None,
        adapter: Callable[[Any, Any, Any, Any], Any] | None = None,
    ):
        self.model = model
        self.X_source = X_source
        self.y_source = y_source
        self.X_target = X_target
        self.y_target = y_target
        self.source_groups = source_groups
        self.target_groups = target_groups
        self.adapter = adapter

    def run(self, *, task: str = "classification", shift: bool = True, **fit_kwargs: Any) -> AdaptationResult:
        shift_result = domain_shift_report(self.X_source, self.X_target) if shift else None
        trainer = None
        if self.adapter is None:
            if isinstance(self.model, BaseNeuralModel):
                trainer_keys = {key: fit_kwargs.pop(key) for key in list(fit_kwargs) if key in {"device", "seed", "output_dir"}}
                trainer = Trainer(task=task, **trainer_keys)
                training_result = trainer.fit(self.model, self.X_source, self.y_source, **fit_kwargs)
            elif hasattr(self.model, "fit"):
                self.model.fit(self.X_source, self.y_source, **fit_kwargs)
                training_result = None
            else:
                raise TypeError("model must expose fit")
            method = "source_only"
        else:
            self.model = self.adapter(self.model, self.X_source, self.y_source, self.X_target)
            training_result = None
            method = "custom_adapter"
        source_prediction = self.model.predict(self.X_source)
        source_metrics = evaluate_groups(self.y_source, source_prediction, self.source_groups, task=task) if self.source_groups is not None else {"overall": {"samples": len(source_prediction)}}
        if self.y_target is None:
            target_metrics = {"target_labels_available": False}
        else:
            target_prediction = self.model.predict(self.X_target)
            target_metrics = evaluate_groups(self.y_target, target_prediction, self.target_groups, task=task) if self.target_groups is not None else {"overall": {"samples": len(target_prediction)}}
        return AdaptationResult(self.model, source_metrics, target_metrics, shift_result, training_result, method)


def leave_one_site_out(
    model_factory: Callable[[], Any],
    X: Any,
    y: Any,
    sites: Any,
    *,
    task: str = "classification",
    output_dir: str | Path,
    fit_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Functional leave-one-site-out evaluation for sklearn or BaseNeuralModel factories."""
    values = np.asarray(X)
    truth = np.asarray(y).reshape(-1)
    group_values = np.asarray(sites).reshape(-1)
    if len(values) != len(truth) or len(values) != len(group_values):
        raise ValueError("X, y, and sites must be row-aligned")
    unique_sites = np.unique(group_values)
    if len(unique_sites) < 2:
        raise ValueError("leave-one-site-out requires at least two sites")
    options = dict(fit_kwargs or {})
    site_results: dict[str, Any] = {}
    pooled_truth = []
    pooled_prediction = []
    for site in unique_sites:
        test = group_values == site
        train = ~test
        if not train.any() or not test.any():
            continue
        model = model_factory()
        kwargs = dict(options)
        if isinstance(model, BaseNeuralModel):
            trainer_keys = {key: kwargs.pop(key) for key in list(kwargs) if key in {"device", "seed", "output_dir"}}
            trainer = Trainer(task=task, output_dir=output_dir, **trainer_keys)
            result = trainer.fit(model, values[train], truth[train], checkpoint_name=f"loso_{len(site_results)}", **kwargs)
            prediction = model.predict(values[test])
        elif hasattr(model, "fit"):
            model.fit(values[train], truth[train], **kwargs)
            result = None
            prediction = np.asarray(model.predict(values[test])).reshape(-1)
        else:
            raise TypeError("model_factory must return a model exposing fit/predict")
        evaluation = evaluate_groups(truth[test], prediction, group_values[test], task=task)
        site_results[str(site)] = {"metrics": evaluation, "training_result": result, "model": model}
        pooled_truth.append(truth[test])
        pooled_prediction.append(prediction)
    pooled = evaluate_groups(np.concatenate(pooled_truth), np.concatenate(pooled_prediction), group_values, task=task)
    primary = "accuracy" if task == "classification" else "r2"
    values_by_site = [row["metrics"]["groups"][site][primary] for site, row in site_results.items() if row["metrics"]["groups"][site][primary] is not None]
    return {
        "sites": site_results, "pooled": pooled, "mean_site_metric": float(np.mean(values_by_site)) if values_by_site else None,
        "worst_site_metric": float(np.min(values_by_site)) if values_by_site else None,
        "protocol": "leave_one_site_out",
    }


class DomainGeneralizationExperiment:
    """Configuration interface around leave-one-site-out evaluation."""

    def __init__(self, model_factory: Callable[[], Any], X: Any, y: Any, sites: Any, *, task: str = "classification"):
        self.model_factory = model_factory
        self.X = X
        self.y = y
        self.sites = sites
        self.task = task

    def run(self, *, output_dir: str | Path, **fit_kwargs: Any) -> dict[str, Any]:
        return leave_one_site_out(self.model_factory, self.X, self.y, self.sites, task=self.task, output_dir=output_dir, fit_kwargs=fit_kwargs)


__all__ = [
    "AdaptationResult", "DomainAdaptationExperiment", "DomainGeneralizationExperiment",
    "classifier_two_sample_shift", "domain_shift_report", "evaluate_groups", "evaluate_sites",
    "feature_shift", "leave_one_site_out", "rbf_mmd",
]
