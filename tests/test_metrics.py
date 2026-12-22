import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oncoverse.core.exceptions import DataValidationError
from oncoverse.evaluation import (
    calibration_metrics,
    compare_models,
    compute_classification_metrics,
    compute_regression_metrics,
    cross_validate_model,
    evaluate_model,
    evaluate_predictions,
    optimize_binary_threshold,
    paired_bootstrap_test,
    summarize_cv_results,
)
from oncoverse.models import create_model
from tests.fixtures.synthetic import synthetic_array


def test_binary_classification_metrics_and_confidence_intervals():
    truth = [0, 0, 1, 1]
    predictions = [0, 1, 1, 1]
    probabilities = [0.1, 0.4, 0.35, 0.8]
    result = compute_classification_metrics(
        truth, predictions, probabilities, average="binary", n_bootstrap=40, seed=9,
    )
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["balanced_accuracy"] == pytest.approx(0.75)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(0.8)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["confidence_intervals"]["accuracy"]["lower"] <= 0.75
    assert result["confidence_intervals"]["accuracy"]["upper"] >= 0.75

    repeated = compute_classification_metrics(
        truth, predictions, probabilities, average="binary", n_bootstrap=40, seed=9,
    )
    assert repeated["confidence_intervals"] == result["confidence_intervals"]


def test_binary_threshold_optimization_and_validation():
    truth = [0, 0, 0, 1, 1, 1]
    probabilities = [0.1, 0.4, 0.45, 0.55, 0.6, 0.9]
    optimized = optimize_binary_threshold(
        truth, probabilities, metric="f1", thresholds=[0.4, 0.5, 0.6],
    )
    assert optimized["best_threshold"] == pytest.approx(0.5)
    assert optimized["best_score"] == pytest.approx(1.0)
    assert optimized["n_candidates"] == 3
    assert optimized["curve"][1]["threshold"] == pytest.approx(0.5)
    assert optimized["warnings"]

    two_column = np.column_stack((1.0 - np.asarray(probabilities), probabilities))
    assert optimize_binary_threshold(truth, two_column)["best_score"] >= optimized["best_score"]
    with pytest.raises(DataValidationError):
        optimize_binary_threshold([0, 1, 2], [0.1, 0.5, 0.9])
    with pytest.raises(DataValidationError):
        optimize_binary_threshold(truth, [0.1, 0.2])
    with pytest.raises(DataValidationError):
        optimize_binary_threshold(truth, probabilities, thresholds=[0.5, np.nan])


def test_multiclass_and_regression_metrics():
    classification = compute_classification_metrics(
        [0, 1, 2, 2], [0, 1, 1, 2], [[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]],
        average="macro", n_bootstrap=0,
    )
    assert classification["accuracy"] == pytest.approx(0.75)
    assert classification["roc_auc"] == pytest.approx(23 / 24)
    assert len(classification["per_class"]) == 3

    regression = compute_regression_metrics([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 5.0])
    assert regression["mae"] == pytest.approx(0.75)
    assert regression["mse"] == pytest.approx(0.75)
    assert regression["rmse"] == pytest.approx(np.sqrt(0.75))
    assert regression["r2"] == pytest.approx(0.4)
    assert regression["residuals_summary"]["median"] == pytest.approx(-0.5)


def test_metrics_reject_misaligned_or_invalid_inputs():
    with pytest.raises(DataValidationError):
        compute_classification_metrics([0, 1], [0], n_bootstrap=0)
    invalid_probabilities = compute_classification_metrics([0, 1], [0, 1], [0.2, np.nan], n_bootstrap=0)
    assert invalid_probabilities["roc_auc"] is None
    assert any("NaN" in notice for notice in invalid_probabilities["warnings"])
    with pytest.raises(DataValidationError):
        compute_regression_metrics([1.0, 2.0], [1.0])
    with pytest.raises(DataValidationError):
        compute_classification_metrics([0, 1], [0, 1], average="invalid", n_bootstrap=0)


def test_evaluation_writes_summary_and_plots(tmp_path: Path):
    truth = np.array([0, 0, 1, 1, 0, 1])
    probabilities = np.array([0.1, 0.3, 0.4, 0.8, 0.2, 0.7])
    predictions = (probabilities >= 0.5).astype(int)
    result = evaluate_predictions(
        truth, predictions, probabilities, output_dir=tmp_path, prefix="synthetic", generate_plots=True, n_bootstrap=0,
    )
    summary_path = Path(result["summary_path"])
    assert summary_path.is_file()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["metrics"]["accuracy"] == pytest.approx(5 / 6)
    assert len(result["plot_paths"]) >= 3
    assert all(path.is_file() and path.stat().st_size > 0 for path in result["plot_paths"])


def test_calibration_and_paired_statistical_comparison():
    truth = np.array([0, 0, 1, 1, 0, 1])
    probabilities = np.array([0.1, 0.3, 0.4, 0.8, 0.2, 0.7])
    calibration = calibration_metrics(truth, probabilities, n_bins=4)
    assert 0.0 <= calibration["expected_calibration_error"] <= 1.0
    assert calibration["brier_score"] >= 0.0
    assert calibration["brier_skill_score"] is not None

    predictions_a = (probabilities >= 0.5).astype(int)
    predictions_b = np.array([0, 0, 0, 0, 0, 1])
    comparison = paired_bootstrap_test(
        truth, predictions_a, predictions_b, metric="accuracy", n_bootstrap=80, seed=5,
    )
    assert comparison["metric"] == "accuracy"
    assert comparison["observed_difference"] == pytest.approx(1 / 6)
    assert 0.0 <= comparison["p_value"] <= 1.0
    assert compare_models(
        {"model_a": predictions_a, "model_b": predictions_b},
        metric="accuracy", n_bootstrap=40, seed=5, y_true=truth,
    )["metric"] == "accuracy"


def test_cross_validation_and_model_evaluation():
    X, y = synthetic_array(120, 5, seed=13)
    result = cross_validate_model(LogisticRegression(max_iter=1000), X, y, cv=3, scoring="accuracy", seed=13)
    summary = summarize_cv_results(result)
    assert len(result["fold_results"]) == 3
    assert summary["n_folds"] == 3
    assert 0.0 <= summary["mean"]["accuracy"] <= 1.0

    model = create_model("logistic_regression").fit(X, y)
    evaluated = evaluate_model(model, X, y, generate_plots=False, n_bootstrap=0)
    assert evaluated["metrics"]["accuracy"] >= 0.5
    assert evaluated["metrics"]["roc_auc"] is not None


def test_grouped_cross_validation_keeps_groups_separate():
    X, y = synthetic_array(90, 4, seed=17)
    groups = np.repeat(np.arange(9), 10)
    result = cross_validate_model(LogisticRegression(max_iter=1000), X, y, cv=3, groups=groups, seed=17)
    for fold in result["fold_results"]:
        train_groups = set(groups[fold["train_indices"]])
        test_groups = set(groups[fold["test_indices"]])
        assert train_groups.isdisjoint(test_groups)


def test_cross_validation_fits_preprocessing_inside_each_training_fold():
    X, y = synthetic_array(120, 5, seed=23)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    result = cross_validate_model(pipeline, X, y, cv=3, seed=23, return_estimator=True)
    for fold, estimator in zip(result["fold_results"], result["estimators"]):
        train_indices = np.asarray(fold["train_indices"])
        np.testing.assert_allclose(
            estimator.named_steps["standardscaler"].mean_,
            X[train_indices].mean(axis=0),
            rtol=1e-6,
            atol=1e-6,
        )
