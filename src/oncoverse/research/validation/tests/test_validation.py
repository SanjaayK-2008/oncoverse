"""Synthetic-only direct tests for research validation infrastructure."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from scipy import stats
from sklearn.linear_model import LogisticRegression

from oncoverse.core.exceptions import DataValidationError
from oncoverse.evaluation.cross_validation import cross_validate_model
from oncoverse.integrations.deep import TorchModelAdapter
from oncoverse.research.validation import (
    SplitConformalClassifier,
    TemperatureScaler,
    bootstrap_mean_ci,
    check_ttest_assumptions,
    choose_abstention_threshold,
    compare_models_statistically,
    correct_multiple_tests,
    ensemble_uncertainty,
    evaluate_temperature_calibration,
    fit_temperature_scaling,
    independent_t_test,
    mcnemar_test,
    mc_dropout_uncertainty,
    paired_bootstrap_comparison,
    paired_t_test,
    permutation_test,
    prediction_entropy,
    save_result_json,
    save_results_csv,
    selective_prediction,
    summarize_fold_variance,
    summarize_seed_variance,
    wilcoxon_signed_rank_test,
)


def test_multiple_testing_corrections_have_exact_expected_values():
    p_values = [0.01, 0.04, 0.03, 0.2]
    bonferroni = correct_multiple_tests(p_values, method="bonferroni", alpha=0.05)
    holm = correct_multiple_tests(p_values, method="holm", alpha=0.05)
    bh = correct_multiple_tests(p_values, method="benjamini-hochberg", alpha=0.1)
    assert bonferroni.adjusted_p_values == pytest.approx([0.04, 0.16, 0.12, 0.8])
    assert holm.adjusted_p_values == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert bh.adjusted_p_values == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert bonferroni.reject == [True, False, False, False]
    assert holm.reject == [True, False, False, False]
    assert bh.reject == [True, True, True, False]
    with pytest.raises(DataValidationError):
        correct_multiple_tests([0.1, np.nan])
    with pytest.raises(DataValidationError):
        correct_multiple_tests([])


def test_bootstrap_paired_t_wilcoxon_permutation_and_mcnemar():
    a = np.array([2.1, 3.4, 1.2, 4.8, 2.9, 3.3, 5.1, 2.7, 4.0, 3.8])
    b = np.array([1.0, 2.8, 1.8, 3.7, 2.1, 3.0, 4.4, 2.9, 3.1, 3.2])
    paired = paired_t_test(a, b, minimum_important_difference=0.2)
    expected = stats.ttest_rel(a, b)
    assert paired.statistic == pytest.approx(expected.statistic)
    assert paired.p_value == pytest.approx(expected.pvalue)
    assert paired.effect_size_name == "cohens_dz"
    assert paired.confidence_interval.lower < paired.confidence_interval.upper
    assert paired.practical_significance.minimum_important_difference == 0.2

    signed_rank = wilcoxon_signed_rank_test(a, b)
    expected_rank = stats.wilcoxon(a, b)
    assert signed_rank.p_value == pytest.approx(expected_rank.pvalue)
    assert -1 <= signed_rank.effect_size <= 1
    assert any("symmetry" in warning.lower() for warning in signed_rank.warnings)

    permuted = permutation_test(a, b, paired=True, n_resamples=511, seed=11)
    assert 0 < permuted.p_value <= 1
    assert permuted.details["seed"] == 11
    assert permuted.confidence_interval is not None

    truth = np.zeros(20, dtype=int)
    pred_a = truth.copy()
    pred_b = np.ones(20, dtype=int)
    pred_a[:10] = 1
    pred_b[[2, 3, 12, 13]] = 0
    mcnemar = mcnemar_test(truth, pred_a, pred_b, n_bootstrap=100, seed=3)
    assert mcnemar.details["model_a_only_correct"] == 8
    assert mcnemar.details["model_b_only_correct"] == 2
    assert mcnemar.p_value == pytest.approx(stats.binomtest(2, 10, 0.5).pvalue)


def test_paired_bootstrap_and_model_comparison_reuse_existing_apis():
    truth = np.tile([0, 1], 30)
    rng = np.random.default_rng(9)
    probabilities_a = np.clip(0.55 + 0.25 * truth + rng.normal(0, 0.15, 60), 0.01, 0.99)
    probabilities_b = np.clip(0.5 + 0.12 * truth + rng.normal(0, 0.15, 60), 0.01, 0.99)
    predictions_a = (probabilities_a >= 0.5).astype(int)
    predictions_b = (probabilities_b >= 0.5).astype(int)
    result = paired_bootstrap_comparison(
        truth, predictions_a, predictions_b, metric="accuracy",
        n_bootstrap=200, seed=5, minimum_important_difference=0.05,
    )
    assert result.test == "paired_bootstrap_comparison"
    assert result.confidence_interval.valid_resamples == 200
    report = compare_models_statistically(
        {"a": {"y_true": truth, "predictions": predictions_a},
         "b": {"y_true": truth, "predictions": predictions_b},
         "c": {"y_true": truth, "predictions": predictions_b}},
        metric="accuracy", correction="holm", n_bootstrap=100, seed=4,
    )
    assert report["multiple_testing"].method == "Holm"
    assert len(report["comparisons"]) == 3


def test_assumption_warnings_and_independence_guards():
    rng = np.random.default_rng(17)
    group_a = rng.exponential(size=120)
    group_b = rng.exponential(scale=8.0, size=100)
    diagnostics = check_ttest_assumptions(group_a, group_b, equal_var=True)
    assert any("normality" in warning.lower() for warning in diagnostics["warnings"])
    assert any("equal variances" in warning.lower() for warning in diagnostics["warnings"])
    welch = independent_t_test(group_a, group_b, equal_var=False)
    student = independent_t_test(group_a, group_b, equal_var=True)
    assert welch.method.startswith("Welch")
    assert any("welch" in warning.lower() for warning in student.warnings)
    with pytest.raises(DataValidationError, match="independent"):
        paired_t_test([1, 2, 3], [0, 1, 1], independent_units=False)
    with pytest.raises(DataValidationError, match="unique"):
        paired_t_test([1, 2, 3], [0, 1, 1], unit_ids=[1, 1, 2])
    with pytest.raises(DataValidationError, match="equal sample counts"):
        paired_t_test([1, 2, 3], [0, 1])


def test_seed_and_fold_variance_are_descriptive_not_population_inference():
    seeds = {
        1: {"metrics": {"auc": 0.81, "loss": 0.24}},
        2: {"metrics": {"auc": 0.84, "loss": 0.22}},
        3: {"metrics": {"auc": 0.83, "loss": 0.23}},
    }
    result = summarize_seed_variance(seeds)
    assert result.metrics["metrics.auc"]["variance"] == pytest.approx(np.var([0.81, 0.84, 0.83], ddof=1))
    assert any("not independent patient populations" in warning for warning in result.warnings)
    assert result.population_confidence_intervals is None

    rng = np.random.default_rng(21)
    X = rng.normal(size=(120, 4))
    y = (X[:, 0] + 0.4 * X[:, 1] + rng.normal(0, 0.5, 120) > 0).astype(int)
    cv = cross_validate_model(
        LogisticRegression(max_iter=300, random_state=2), X, y,
        task="classification", cv=4, scoring={"auc": "roc_auc"}, seed=2,
    )
    folds = summarize_fold_variance(cv["fold_metrics"])
    auc = folds.metrics["score::auc"]
    values = [fold["scores"]["auc"] for fold in cv["fold_metrics"]]
    assert auc["variance"] == pytest.approx(np.var(values, ddof=1))
    assert any("overlapping training sets" in warning for warning in folds.warnings)


def test_temperature_scaling_validation_only_and_independent_test_evaluation():
    rng = np.random.default_rng(31)
    latent = rng.normal(size=500)
    y = (latent + rng.normal(0, 0.6, 500) > 0).astype(int)
    logits = (3.0 * latent)[:, None]
    fitted = fit_temperature_scaling(
        y[:250], logits[:250], input_kind="logits", n_bins=5,
        sample_ids=[f"patient-{index}" for index in range(250)], dataset_id="synthetic-cohort",
    )
    assert fitted.metadata.fitting_split == "validation"
    assert 0.05 < fitted.scaler.temperature < 10.0
    assert fitted.validation_loss_after <= fitted.validation_loss_before + 1e-8
    assert np.isfinite(fitted.validation_metrics_after["ece"])
    assert fitted.to_dict()["scaler"]["temperature"] == pytest.approx(fitted.scaler.temperature)
    restored = TemperatureScaler.from_state_dict(fitted.scaler.state_dict())
    assert restored.predict_proba(logits[:5]) == pytest.approx(fitted.scaler.predict_proba(logits[:5]))

    evaluation = evaluate_temperature_calibration(
        fitted.scaler, y[250:], logits[250:],
        sample_ids=[f"patient-{index}" for index in range(250, 500)],
        n_bins=5, n_bootstrap=40, seed=6,
    )
    assert evaluation.metrics["brier_score"] is not None
    assert "brier_score" in evaluation.confidence_intervals
    assert any("clinical certainty" in warning.lower() for warning in evaluation.warnings)
    with pytest.raises(DataValidationError, match="overlap"):
        evaluate_temperature_calibration(fitted.scaler, y[:5], logits[:5], sample_ids=[f"patient-{index}" for index in range(5)])
    with pytest.raises(DataValidationError, match="validation-only"):
        fit_temperature_scaling(y, logits, fitting_split="test")


def test_multiclass_probability_temperature_scaling_preserves_shape():
    rng = np.random.default_rng(41)
    probabilities = rng.dirichlet([0.7, 0.7, 0.7], size=180)
    y = np.argmax(probabilities, axis=1)
    y[:30] = np.tile([0, 1, 2], 10)
    probabilities[:30] = 0.05
    probabilities[np.arange(30), y[:30]] = 0.9
    fitted = fit_temperature_scaling(y, probabilities, input_kind="probabilities", n_bins=5)
    transformed = fitted.scaler.predict_proba(probabilities)
    assert transformed.shape == probabilities.shape
    assert np.allclose(transformed.sum(axis=1), 1.0)
    assert fitted.metadata.n_classes == 3


def test_entropy_ensemble_disagreement_and_selective_prediction():
    assert prediction_entropy([[0.5, 0.5], [0.99, 0.01]], base=2) == pytest.approx(
        [1.0, -(0.99 * np.log2(0.99) + 0.01 * np.log2(0.01))]
    )
    assert prediction_entropy([[0.5, 0.5]], normalized=True)[0] == pytest.approx(1.0)
    probabilities = np.array([
        [0.9, 0.1], [0.1, 0.9], [0.9, 0.1],
        [0.8, 0.2], [0.2, 0.8], [0.8, 0.2],
        [0.7, 0.3], [0.3, 0.7], [0.7, 0.3],
    ])
    ensemble = ensemble_uncertainty(np.stack([
        probabilities[0::3], probabilities[1::3], probabilities[2::3],
    ], axis=0))
    assert ensemble.disagreement[0] == pytest.approx(1 / 3)
    assert np.all(ensemble.probability_variance >= 0)
    assert np.all(ensemble.probability_quantiles[..., 0] <= ensemble.probability_quantiles[..., 1])
    y = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0])
    chosen = choose_abstention_threshold(probabilities[:, 1], target_coverage=0.6)
    assert chosen["validation_coverage"] >= 0.6
    selected = selective_prediction(y, probabilities[:, 1], threshold=chosen["threshold"])
    assert selected.coverage == pytest.approx(chosen["validation_coverage"])
    assert selected.inference_status.value in {"ok", "ok_with_abstentions", "all_abstained"}
    assert any("never clinical certainty" in warning.lower() for warning in selected.warnings)
    by_entropy = selective_prediction(y, probabilities, criterion="entropy", threshold=np.log(2))
    assert np.all(by_entropy.accepted == (by_entropy.entropy <= np.log(2)))


def test_mc_dropout_is_seeded_and_supports_adapter_and_module():
    import torch

    class SyntheticDropout(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)
            self.dropout = torch.nn.Dropout(0.4)

        def forward(self, values):
            return self.dropout(self.linear(values))

    torch.manual_seed(4)
    model = SyntheticDropout()
    adapter = TorchModelAdapter(model, loss="cross_entropy", device="cpu", seed=4)
    X = np.random.default_rng(51).normal(size=(12, 3))
    first = mc_dropout_uncertainty(adapter, X, samples=8, batch_size=4, seed=77)
    second = mc_dropout_uncertainty(model, X, samples=8, batch_size=4, seed=77, output_kind="logits")
    assert first.mean_probabilities == pytest.approx(second.mean_probabilities)
    assert first.probability_variance == pytest.approx(second.probability_variance)
    assert np.max(first.probability_variance) > 0
    assert first.inference_status.value == "ok"
    assert first.ensemble.n_models == 8
    assert model.training and model.dropout.training

    deterministic = torch.nn.Sequential(torch.nn.Linear(3, 2))
    no_dropout = mc_dropout_uncertainty(
        deterministic, X, samples=3, seed=2, output_kind="logits",
    )
    assert no_dropout.inference_status.value == "deterministic_no_dropout"
    assert any("no dropout" in warning.lower() for warning in no_dropout.warnings)


def test_split_conformal_sets_and_independence_checks():
    rng = np.random.default_rng(61)
    calibration = rng.dirichlet([2.0, 2.0], size=100)
    calibration_y = (rng.random(100) < calibration[:, 1]).astype(int)
    conformal = SplitConformalClassifier.fit(
        calibration_y, calibration, alpha=0.1,
        calibration_ids=[f"cal-{index}" for index in range(100)],
        model_training_ids=[f"train-{index}" for index in range(50)],
    )
    test_probabilities = np.tile([[0.95, 0.05], [0.05, 0.95]], (50, 1))
    test_y = np.tile([0, 1], 50)
    prediction = conformal.predict(test_probabilities)
    evaluation = conformal.evaluate(
        test_y, test_probabilities, test_ids=[f"test-{index}" for index in range(100)],
    )
    assert prediction.set_matrix.shape == (100, 2)
    assert evaluation.coverage >= 0.9
    assert evaluation.average_set_size >= 1.0
    restored = SplitConformalClassifier.from_state_dict(conformal.state_dict())
    assert restored.predict(test_probabilities).set_matrix.tolist() == prediction.set_matrix.tolist()
    with pytest.raises(DataValidationError, match="overlap"):
        conformal.evaluate(test_y, test_probabilities, test_ids=[f"cal-{index}" for index in range(100)])


def test_json_csv_serialization_and_input_validation(tmp_path):
    result = paired_t_test([1, 2, 4, 3], [0, 1, 1, 2])
    json_path = save_result_json(result, tmp_path / "result.json")
    csv_path = save_results_csv([result, result], tmp_path / "results.csv")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["test"] == "paired_t"
    assert payload["effect_size_name"] == "cohens_dz"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["test"] == "paired_t"

    with pytest.raises(DataValidationError):
        prediction_entropy([[0.2, np.nan]])
    with pytest.raises(DataValidationError):
        ensemble_uncertainty(np.ones((4, 2)))
    with pytest.raises(DataValidationError):
        selective_prediction([0, 1], [[0.8, 0.2]])
