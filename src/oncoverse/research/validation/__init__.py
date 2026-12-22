"""Advanced statistical validation, calibration, and uncertainty for OncoVerse.

All APIs are research utilities. They do not modify existing inference or
evaluation behavior, and model confidence must never be presented as clinical
certainty.
"""
from ._utils import classification_probabilities, probability_matrix
from .calibration import (
    CALIBRATION_CLINICAL_WARNING,
    TemperatureScaler,
    evaluate_temperature_calibration,
    fit_temperature_scaling,
)
from .results import (
    CalibrationEvaluation,
    CalibrationFitResult,
    CalibrationMetadata,
    ConfidenceInterval,
    ConformalEvaluation,
    ConformalMetadata,
    ConformalPredictionResult,
    EnsembleUncertainty,
    EvidenceScope,
    InferenceStatus,
    MCDropoutResult,
    MultipleTestingResult,
    PracticalSignificance,
    RunVariabilityResult,
    SelectivePredictionResult,
    StatisticalTestResult,
    save_result_json,
    save_results_csv,
    to_jsonable,
)
from .statistical import (
    CLINICAL_CERTAINTY_WARNING,
    INDEPENDENCE_WARNING,
    OVERLAPPING_FOLD_WARNING,
    REPEATED_SEED_WARNING,
    bootstrap_mean_ci,
    bootstrap_metric_ci,
    check_ttest_assumptions,
    compare_models_statistically,
    correct_multiple_tests,
    independent_t_test,
    mcnemar_test,
    paired_bootstrap_comparison,
    paired_t_test,
    permutation_test,
    summarize_fold_variance,
    summarize_run_variability,
    summarize_seed_variance,
    wilcoxon_signed_rank_test,
)
from .uncertainty import (
    SplitConformalClassifier,
    choose_abstention_threshold,
    ensemble_uncertainty,
    mc_dropout_uncertainty,
    prediction_entropy,
    selective_prediction,
)


__all__ = [
    "CALIBRATION_CLINICAL_WARNING", "CLINICAL_CERTAINTY_WARNING", "INDEPENDENCE_WARNING",
    "OVERLAPPING_FOLD_WARNING", "REPEATED_SEED_WARNING", "CalibrationEvaluation",
    "CalibrationFitResult", "CalibrationMetadata", "ConfidenceInterval", "ConformalEvaluation",
    "ConformalMetadata", "ConformalPredictionResult", "EnsembleUncertainty", "EvidenceScope",
    "InferenceStatus", "MCDropoutResult", "MultipleTestingResult", "PracticalSignificance",
    "RunVariabilityResult", "SelectivePredictionResult", "SplitConformalClassifier",
    "StatisticalTestResult", "TemperatureScaler", "bootstrap_mean_ci", "bootstrap_metric_ci",
    "check_ttest_assumptions", "choose_abstention_threshold", "classification_probabilities",
    "compare_models_statistically", "correct_multiple_tests", "ensemble_uncertainty",
    "evaluate_temperature_calibration", "fit_temperature_scaling", "independent_t_test",
    "mcnemar_test", "mc_dropout_uncertainty", "paired_bootstrap_comparison", "paired_t_test",
    "permutation_test", "prediction_entropy", "probability_matrix", "save_result_json",
    "save_results_csv", "selective_prediction", "summarize_fold_variance",
    "summarize_run_variability", "summarize_seed_variance", "to_jsonable",
    "wilcoxon_signed_rank_test",
]
