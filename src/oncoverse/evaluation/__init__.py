"""Model evaluation, calibration, statistical comparison, and validation tools."""

from .calibration import (
    brier_score_skill,
    calibration_curve_data,
    calibration_metrics,
    expected_calibration_error,
)
from .cross_validation import cross_validate_model, summarize_cv_results
from .evaluator import Evaluator, evaluate_model, evaluate_predictions
from .metrics import (
    bootstrap_confidence_interval,
    compute_classification_metrics,
    compute_metrics,
    compute_regression_metrics,
    confusion_matrix_data,
    optimize_binary_threshold,
    precision_recall_curve_points,
    roc_curve_points,
)
from .statistical_tests import compare_models, paired_bootstrap_test


__all__ = [
    "compute_classification_metrics",
    "compute_regression_metrics",
    "compute_metrics",
    "optimize_binary_threshold",
    "bootstrap_confidence_interval",
    "roc_curve_points",
    "precision_recall_curve_points",
    "confusion_matrix_data",
    "evaluate_predictions",
    "evaluate_model",
    "Evaluator",
    "cross_validate_model",
    "summarize_cv_results",
    "calibration_curve_data",
    "expected_calibration_error",
    "brier_score_skill",
    "calibration_metrics",
    "paired_bootstrap_test",
    "compare_models",
]
