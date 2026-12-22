"""Statistical validation with explicit assumptions and evidence boundaries.

The module wraps OncoVerse's existing bootstrap and paired-model comparison
routines and adds exact/permutation tests, assumption diagnostics, effect sizes,
multiplicity control, and descriptive seed/fold variability.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

import numpy as np
from scipy import stats

from ...core.exceptions import DataValidationError
from ...core.statistics import summary_statistics
from ...evaluation.cross_validation import summarize_cv_results
from ...evaluation.metrics import (
    _as_vector,
    _numeric_vector,
    bootstrap_confidence_interval,
)
from ...evaluation.statistical_tests import compare_models, paired_bootstrap_test
from ...random_seeds import validate_random_seed
from ._utils import finite_or_none, finite_float, positive_int, probability_level
from .results import (
    ConfidenceInterval,
    EvidenceScope,
    MultipleTestingResult,
    PracticalSignificance,
    RunVariabilityResult,
    StatisticalTestResult,
)


INDEPENDENCE_WARNING = (
    "Independence between sampling units cannot be verified from arrays alone; "
    "use one row per independent patient/group and a design that prevents leakage."
)
REPEATED_SEED_WARNING = (
    "Repeated seeds on one dataset are not independent patient populations. "
    "Seed variability measures algorithmic reproducibility, not population uncertainty."
)
OVERLAPPING_FOLD_WARNING = (
    "Cross-validation folds reuse patients and have overlapping training sets. "
    "Fold variability measures split sensitivity, not independent replication."
)
CLINICAL_CERTAINTY_WARNING = (
    "Statistical significance, confidence, and calibration do not establish clinical certainty."
)


def _alpha(value: Any) -> float:
    return probability_level(value, "alpha", allow_zero=False, allow_one=False)


def _alternative(value: str) -> str:
    if value not in {"two-sided", "less", "greater"}:
        raise DataValidationError("alternative must be 'two-sided', 'less', or 'greater'")
    return value


def _paired_numeric(a: Any, b: Any, *, name_a: str = "a", name_b: str = "b") -> tuple[np.ndarray, np.ndarray]:
    first = _numeric_vector(a, name=name_a)
    second = _numeric_vector(b, name=name_b)
    if len(first) != len(second):
        raise DataValidationError(f"{name_a} and {name_b} must have equal sample counts")
    return first, second


def _independence(
    *,
    independent_units: bool,
    unit_ids: Any,
    n_samples: int,
) -> tuple[list[str], list[str]]:
    if not isinstance(independent_units, (bool, np.bool_)):
        raise DataValidationError("independent_units must be boolean")
    if not independent_units:
        raise DataValidationError(
            "This inferential test requires independent sampling units; aggregate repeated "
            "measurements or use a cluster/repeated-measures method."
        )
    assumptions = ["Sampling units are independent and identically distributed under the null."]
    warnings = [INDEPENDENCE_WARNING]
    if unit_ids is not None:
        identifiers = _as_vector(unit_ids, name="unit_ids")
        if len(identifiers) != n_samples:
            raise DataValidationError("unit_ids must align with the samples")
        if np.unique(identifiers).size != n_samples:
            raise DataValidationError(
                "unit_ids must be unique; repeated patients/groups require aggregation or a clustered method"
            )
        assumptions.append("Unique unit identifiers were supplied; the independence design remains a caller assertion.")
    return assumptions, warnings


def _effect_magnitude(value: float | None, name: str) -> str:
    if value is None or not np.isfinite(value):
        return "undefined"
    magnitude = abs(float(value))
    if "rank" in name:
        thresholds = (0.1, 0.3, 0.5)
    elif name in {"cohens_d", "hedges_g", "cohens_dz"}:
        thresholds = (0.2, 0.5, 0.8)
    else:
        return "metric_dependent"
    if magnitude < thresholds[0]:
        return "negligible"
    if magnitude < thresholds[1]:
        return "small"
    if magnitude < thresholds[2]:
        return "medium"
    return "large"


def _practical(
    *,
    p_value: float | None,
    effect: float | None,
    interval: ConfidenceInterval | None,
    minimum_important_difference: float | None,
    alpha: float,
) -> PracticalSignificance:
    if minimum_important_difference is None:
        return PracticalSignificance(statistically_significant=None if p_value is None else p_value < alpha)
    threshold = finite_float(minimum_important_difference, "minimum_important_difference")
    if threshold <= 0:
        raise DataValidationError("minimum_important_difference must be positive")
    significant = None if p_value is None else bool(p_value < alpha)
    meets = None if effect is None or not np.isfinite(effect) else bool(abs(effect) >= threshold)
    beyond = None
    if interval is not None and interval.lower is not None and interval.upper is not None:
        beyond = bool(interval.lower > threshold or interval.upper < -threshold)
    if significant and beyond:
        label = "statistically_and_practically_significant"
    elif significant and meets:
        label = "statistically_significant_practical_uncertain"
    elif significant:
        label = "statistically_significant_only"
    elif beyond:
        label = "practically_large_but_statistically_uncertain"
    elif meets:
        label = "practical_estimate_without_statistical_support"
    else:
        label = "neither_demonstrated"
    return PracticalSignificance(
        minimum_important_difference=threshold,
        estimated_magnitude_meets_threshold=meets,
        interval_entirely_beyond_threshold=beyond,
        statistically_significant=significant,
        classification=label,
        note="The practical threshold is supplied in the effect's native units; conventions are not clinical standards.",
    )


def _shapiro(values: np.ndarray, *, name: str, alpha: float) -> tuple[float | None, list[str]]:
    notices: list[str] = []
    if len(values) < 3:
        return None, [f"Shapiro-Wilk normality was not checked for {name} with fewer than three values"]
    if np.ptp(values) == 0:
        return None, [f"Shapiro-Wilk normality is undefined for constant {name}"]
    if len(values) > 5000:
        return None, [f"Shapiro-Wilk normality was skipped for {name} with more than 5000 values"]
    result = stats.shapiro(values)
    p_value = finite_or_none(result.pvalue)
    if p_value is not None and p_value < alpha:
        notices.append(f"Shapiro-Wilk rejects normality for {name} (p={p_value:.3g}); consider a robust/permutation method")
    notices.append("Failure to reject normality does not prove normality; inspect plots and consider robust methods")
    return p_value, notices


def check_ttest_assumptions(
    a: Any,
    b: Any = None,
    *,
    paired: bool = False,
    equal_var: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Report normality and variance diagnostics without deciding validity automatically."""
    level = _alpha(alpha)
    first = _numeric_vector(a, name="a")
    second = None if b is None else _numeric_vector(b, name="b")
    if paired:
        if second is None:
            raise DataValidationError("paired assumption checks require both a and b")
        first, second = _paired_numeric(first, second)
        target = first - second
        normality_p, notices = _shapiro(target, name="paired differences", alpha=level)
        return {
            "paired": True,
            "n": len(target),
            "shapiro_differences_p": normality_p,
            "levene_p": None,
            "warnings": notices + [INDEPENDENCE_WARNING],
            "assumptions": ["Paired differences are independent across pairs", "Differences are approximately normal for a t-test"],
        }
    if second is None:
        raise DataValidationError("independent assumption checks require both a and b")
    p_a, notices_a = _shapiro(first, name="group a", alpha=level)
    p_b, notices_b = _shapiro(second, name="group b", alpha=level)
    levene_p = None
    if len(first) >= 2 and len(second) >= 2 and (np.ptp(first) > 0 or np.ptp(second) > 0):
        levene_p = finite_or_none(stats.levene(first, second, center="median").pvalue)
        if levene_p is not None and levene_p < level:
            notices_a.append(
                f"Brown-Forsythe/median-centered Levene rejects equal variances (p={levene_p:.3g}); "
                "prefer Welch's t-test"
            )
    elif equal_var:
        notices_a.append("Equal-variance diagnostics are undefined for constant groups")
    if min(len(first), len(second)) < 20:
        notices_a.append("Small groups make normality and variance diagnostics unreliable")
    return {
        "paired": False,
        "n_a": len(first),
        "n_b": len(second),
        "shapiro_a_p": p_a,
        "shapiro_b_p": p_b,
        "levene_p": levene_p,
        "equal_var_requested": bool(equal_var),
        "warnings": notices_a + notices_b + [INDEPENDENCE_WARNING],
        "assumptions": [
            "Groups are independent",
            "Approximate normality is required for exact t inference",
            "Student's t-test additionally requires equal variances; Welch's does not",
        ],
    }


def bootstrap_mean_ci(
    values: Any,
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
    independent_units: bool = True,
    unit_ids: Any = None,
) -> ConfidenceInterval:
    """IID percentile bootstrap for a mean, delegating resampling to evaluation.metrics."""
    numeric = _numeric_vector(values, name="values")
    assumptions, warnings = _independence(
        independent_units=independent_units, unit_ids=unit_ids, n_samples=len(numeric)
    )
    if len(numeric) < 2:
        warnings.append("A one-observation bootstrap cannot estimate sampling variability")
    raw = bootstrap_confidence_interval(
        numeric, confidence=confidence, n_bootstrap=n_bootstrap, seed=seed
    )
    return ConfidenceInterval(
        level=float(raw["confidence"]),
        lower=raw["lower"],
        upper=raw["upper"],
        point_estimate=raw["point_estimate"],
        method="percentile bootstrap (IID patient-level resampling)",
        n_samples=len(numeric),
        n_bootstrap=int(raw["n_bootstrap"]),
        valid_resamples=int(raw["valid_bootstrap_samples"]),
        seed=int(seed),
        assumptions=assumptions,
        warnings=warnings + list(raw["warnings"]),
    )


def bootstrap_metric_ci(
    metric: Any,
    *,
    data: Any = None,
    y_true: Any = None,
    y_pred: Any = None,
    callable_uses_indices: bool = False,
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
    independent_units: bool = True,
    unit_ids: Any = None,
) -> ConfidenceInterval:
    """Wrap the existing metric bootstrap while retaining its valid-resample count."""
    if not callable(metric):
        raise DataValidationError("metric must be callable")
    if data is None and y_true is None:
        raise DataValidationError("data or aligned y_true/y_pred are required")
    if data is not None:
        try:
            array = np.asarray(data)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("data must be a regular array") from exc
        if array.ndim == 0 or len(array) == 0:
            raise DataValidationError("data must contain at least one sample")
        if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
            raise DataValidationError("Numeric data must contain only finite values")
        sample_count = len(array)
    else:
        truth = _as_vector(y_true, name="y_true")
        pred = _as_vector(y_pred, name="y_pred")
        if len(truth) != len(pred):
            raise DataValidationError("y_true and y_pred must align")
        sample_count = len(truth)
    assumptions, warnings = _independence(
        independent_units=independent_units, unit_ids=unit_ids, n_samples=sample_count
    )
    raw = bootstrap_confidence_interval(
        metric,
        data=data,
        y_true=y_true,
        y_pred=y_pred,
        callable_uses_indices=callable_uses_indices,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    if raw.get("metric_intervals"):
        raise DataValidationError("Use calibration evaluation for multi-metric bootstrap intervals")
    return ConfidenceInterval(
        level=float(raw["confidence"]),
        lower=raw["lower"],
        upper=raw["upper"],
        point_estimate=raw["point_estimate"],
        method=str(raw["method"]),
        n_samples=sample_count,
        n_bootstrap=int(raw["n_bootstrap"]),
        valid_resamples=int(raw["valid_bootstrap_samples"]),
        seed=int(seed),
        assumptions=assumptions,
        warnings=warnings + list(raw["warnings"]),
    )


def paired_t_test(
    a: Any,
    b: Any,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    minimum_important_difference: float | None = None,
    independent_units: bool = True,
    unit_ids: Any = None,
    check_assumptions: bool = True,
) -> StatisticalTestResult:
    """Paired t-test on within-unit differences, with a t interval and Cohen's dz."""
    first, second = _paired_numeric(a, b)
    if len(first) < 2:
        raise DataValidationError("A paired t-test requires at least two pairs")
    level, alt = _alpha(alpha), _alternative(alternative)
    assumptions, warnings = _independence(
        independent_units=independent_units, unit_ids=unit_ids, n_samples=len(first)
    )
    diagnostics = check_ttest_assumptions(first, second, paired=True, alpha=level) if check_assumptions else {}
    if diagnostics:
        assumptions.extend(diagnostics["assumptions"])
        warnings.extend(diagnostics["warnings"])
    differences = first - second
    mean = float(np.mean(differences))
    sd = float(np.std(differences, ddof=1))
    se = sd / np.sqrt(len(differences))
    if se > 0:
        low, high = stats.t.interval(level, len(differences) - 1, loc=mean, scale=se)
        interval = ConfidenceInterval(
            level=level, lower=float(low), upper=float(high), point_estimate=mean,
            method="Student t interval for the mean paired difference", n_samples=len(differences),
            assumptions=["Independent pairs", "Paired differences approximately normal"],
            warnings=list(diagnostics.get("warnings", [])),
        )
    else:
        interval = ConfidenceInterval(
            level=level, lower=mean, upper=mean, point_estimate=mean,
            method="degenerate interval for constant paired differences", n_samples=len(differences),
            warnings=["Paired differences have zero variance; the interval is degenerate"],
        )
        warnings.append("Paired differences have zero variance; the t effect size is undefined")
    result = stats.ttest_rel(first, second, alternative=alt)
    effect = mean / sd if sd > 0 else None
    return StatisticalTestResult(
        test="paired_t", method="paired Student t-test", statistic=finite_or_none(result.statistic),
        p_value=finite_or_none(result.pvalue), effect_size=effect, effect_size_name="cohens_dz",
        effect_magnitude=_effect_magnitude(effect, "cohens_dz"), n_samples=len(first),
        confidence_interval=interval, assumptions=assumptions, warnings=warnings,
        practical_significance=_practical(
            p_value=finite_or_none(result.pvalue), effect=mean, interval=interval,
            minimum_important_difference=minimum_important_difference, alpha=level,
        ),
        details={"mean_difference": mean, "sd_difference": sd, "df": len(first) - 1, "assumption_checks": diagnostics},
    )


def wilcoxon_signed_rank_test(
    a: Any,
    b: Any,
    *,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    minimum_important_difference: float | None = None,
    independent_units: bool = True,
    unit_ids: Any = None,
) -> StatisticalTestResult:
    """Wilcoxon signed-rank test with rank-biserial effect and symmetry warning."""
    first, second = _paired_numeric(a, b)
    if len(first) < 2:
        raise DataValidationError("Wilcoxon signed-rank requires at least two pairs")
    level, alt = _alpha(alpha), _alternative(alternative)
    assumptions, warnings = _independence(
        independent_units=independent_units, unit_ids=unit_ids, n_samples=len(first)
    )
    assumptions.append("The distribution of paired differences is symmetric under the null")
    warnings.append("Symmetry of paired differences is assumed and must be checked graphically; Wilcoxon does not test means")
    differences = first - second
    nonzero = differences[differences != 0]
    if nonzero.size == 0:
        statistic = 0.0
        p_value = 1.0
        rank_biserial = 0.0
        warnings.append("All paired differences are zero; the Wilcoxon result is uninformative")
    else:
        result = stats.wilcoxon(differences, alternative=alt, zero_method="wilcox")
        statistic = finite_or_none(result.statistic)
        p_value = finite_or_none(result.pvalue)
        ranks = stats.rankdata(np.abs(nonzero))
        positive = float(ranks[nonzero > 0].sum())
        negative = float(ranks[nonzero < 0].sum())
        rank_biserial = (positive - negative) / (positive + negative)
        if nonzero.size < 10:
            warnings.append("Fewer than ten nonzero differences make signed-rank inference unstable")
        if len(np.unique(nonzero)) < len(nonzero):
            warnings.append("Tied nonzero differences require the tied-rank approximation")
    return StatisticalTestResult(
        test="wilcoxon_signed_rank", method="Wilcoxon signed-rank", statistic=statistic,
        p_value=p_value, effect_size=rank_biserial, effect_size_name="rank_biserial",
        effect_magnitude=_effect_magnitude(rank_biserial, "rank_biserial"), n_samples=len(first),
        confidence_interval=None,
        assumptions=assumptions, warnings=warnings,
        practical_significance=_practical(
            p_value=p_value, effect=float(np.mean(differences)), interval=None,
            minimum_important_difference=minimum_important_difference, alpha=level,
        ),
        details={
            "nonzero_pairs": int(nonzero.size), "zero_pairs": int(len(differences) - nonzero.size),
            "hodges_lehmann_location": float(np.median(((differences[:, None] + differences[None, :]) / 2.0).ravel())),
            "note": "Hodges-Lehmann location is descriptive; no confidence interval is claimed here.",
        },
    )


def independent_t_test(
    a: Any,
    b: Any,
    *,
    equal_var: bool = False,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    minimum_important_difference: float | None = None,
    independent_units: bool = True,
    unit_ids: Any = None,
    check_assumptions: bool = True,
) -> StatisticalTestResult:
    """Welch (default) or Student independent t-test with standardized effect size."""
    first = _numeric_vector(a, name="a")
    second = _numeric_vector(b, name="b")
    if len(first) < 2 or len(second) < 2:
        raise DataValidationError("Independent t-tests require at least two observations per group")
    if not isinstance(equal_var, (bool, np.bool_)):
        raise DataValidationError("equal_var must be boolean")
    level, alt = _alpha(alpha), _alternative(alternative)
    identifiers = None
    assumptions, warnings = _independence(
        independent_units=independent_units, unit_ids=unit_ids, n_samples=len(first) + len(second)
    )
    diagnostics = check_ttest_assumptions(
        first, second, equal_var=bool(equal_var), alpha=level
    ) if check_assumptions else {}
    if diagnostics:
        assumptions.extend(diagnostics["assumptions"])
        warnings.extend(diagnostics["warnings"])
    result = stats.ttest_ind(first, second, equal_var=bool(equal_var), alternative=alt)
    mean_difference = float(np.mean(first) - np.mean(second))
    n_a, n_b = len(first), len(second)
    var_a, var_b = float(np.var(first, ddof=1)), float(np.var(second, ddof=1))
    if equal_var:
        df = n_a + n_b - 2
        pooled_variance = ((n_a - 1) * var_a + (n_b - 1) * var_b) / df
        se = np.sqrt(pooled_variance * (1.0 / n_a + 1.0 / n_b))
        raw_effect = mean_difference / np.sqrt(pooled_variance) if pooled_variance > 0 else None
        effect_name = "hedges_g"
    else:
        se_squared = var_a / n_a + var_b / n_b
        se = np.sqrt(se_squared)
        df = se_squared**2 / ((var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1))
        average_variance = (var_a + var_b) / 2.0
        raw_effect = mean_difference / np.sqrt(average_variance) if average_variance > 0 else None
        effect_name = "hedges_g"
    effect = None
    if raw_effect is not None and np.isfinite(raw_effect) and df > 1:
        effect = float(raw_effect * (1.0 - 3.0 / (4.0 * df - 1.0)))
    if se > 0 and np.isfinite(df):
        low, high = stats.t.interval(level, df, loc=mean_difference, scale=se)
        interval = ConfidenceInterval(
            level=level, lower=float(low), upper=float(high), point_estimate=mean_difference,
            method="Student pooled-variance interval" if equal_var else "Welch-Satterthwaite interval",
            n_samples=n_a + n_b, assumptions=list(assumptions), warnings=list(warnings),
        )
    else:
        interval = ConfidenceInterval(
            level=level, lower=mean_difference, upper=mean_difference, point_estimate=mean_difference,
            method="degenerate interval", n_samples=n_a + n_b,
            warnings=["Group variances or Welch degrees of freedom are degenerate"],
        )
        warnings.append("The standardized effect or interval is undefined for degenerate group variances")
    if equal_var and diagnostics.get("levene_p") is not None and diagnostics["levene_p"] < level:
        warnings.append("Student's t-test was requested despite rejected equal variances; Welch's t-test is preferred")
    return StatisticalTestResult(
        test="independent_t", method="Student independent t-test" if equal_var else "Welch independent t-test",
        statistic=finite_or_none(result.statistic), p_value=finite_or_none(result.pvalue),
        effect_size=effect, effect_size_name=effect_name,
        effect_magnitude=_effect_magnitude(effect, effect_name), n_samples=n_a + n_b,
        confidence_interval=interval, assumptions=assumptions, warnings=warnings,
        practical_significance=_practical(
            p_value=finite_or_none(result.pvalue), effect=mean_difference, interval=interval,
            minimum_important_difference=minimum_important_difference, alpha=level,
        ),
        details={"mean_a": float(np.mean(first)), "mean_b": float(np.mean(second)),
                 "mean_difference": mean_difference, "df": float(df), "assumption_checks": diagnostics},
    )


def mcnemar_test(
    y_true: Any,
    predictions_a: Any,
    predictions_b: Any,
    *,
    exact: bool = True,
    correction: bool = True,
    alpha: float = 0.05,
    minimum_important_difference: float | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    independent_units: bool = True,
    unit_ids: Any = None,
) -> StatisticalTestResult:
    """Paired McNemar test on correctness with an IID bootstrap accuracy-difference CI."""
    truth = _as_vector(y_true, name="y_true")
    pred_a = _as_vector(predictions_a, name="predictions_a")
    pred_b = _as_vector(predictions_b, name="predictions_b")
    if len(truth) != len(pred_a) or len(truth) != len(pred_b):
        raise DataValidationError("y_true and both prediction vectors must align")
    if len(truth) < 1:
        raise DataValidationError("McNemar requires at least one paired observation")
    if not isinstance(exact, (bool, np.bool_)) or not isinstance(correction, (bool, np.bool_)):
        raise DataValidationError("exact and correction must be boolean")
    level = _alpha(alpha)
    assumptions, warnings = _independence(
        independent_units=independent_units, unit_ids=unit_ids, n_samples=len(truth)
    )
    correct_a = np.asarray(truth == pred_a, dtype=int)
    correct_b = np.asarray(truth == pred_b, dtype=int)
    b_count = int(np.sum((correct_a == 1) & (correct_b == 0)))
    c_count = int(np.sum((correct_a == 0) & (correct_b == 1)))
    discordant = b_count + c_count
    if discordant == 0:
        statistic, p_value = 0.0, 1.0
        warnings.append("No discordant paired outcomes; McNemar has no information about a difference")
    elif exact:
        statistic = float(min(b_count, c_count))
        p_value = float(stats.binomtest(min(b_count, c_count), discordant, p=0.5, alternative="two-sided").pvalue)
    else:
        numerator = (abs(b_count - c_count) - (1 if correction and b_count != c_count else 0)) ** 2
        statistic = float(numerator / discordant)
        p_value = float(stats.chi2.sf(statistic, 1))
        if discordant < 25:
            warnings.append("Fewer than 25 discordant pairs make the chi-square approximation unreliable; prefer exact McNemar")
    difference = float(np.mean(correct_a - correct_b))
    interval = bootstrap_mean_ci(
        correct_a - correct_b, confidence=level, n_bootstrap=n_bootstrap, seed=seed,
        independent_units=True, unit_ids=unit_ids,
    )
    odds_ratio = (b_count / c_count) if c_count else None
    if c_count == 0 and b_count > 0:
        warnings.append("The discordant-pair odds ratio is infinite and is represented as undefined")
    assumptions.append("McNemar tests paired binary correctness/marginal homogeneity, not calibration or clinical benefit")
    return StatisticalTestResult(
        test="mcnemar", method="exact binomial McNemar" if exact else "chi-square McNemar",
        statistic=statistic, p_value=p_value, effect_size=difference,
        effect_size_name="accuracy_difference", effect_magnitude="metric_dependent", n_samples=len(truth),
        confidence_interval=interval, assumptions=assumptions,
        warnings=warnings + list(interval.warnings),
        practical_significance=_practical(
            p_value=p_value, effect=difference, interval=interval,
            minimum_important_difference=minimum_important_difference, alpha=level,
        ),
        details={"model_a_only_correct": b_count, "model_b_only_correct": c_count,
                 "discordant_pairs": discordant, "accuracy_a": float(np.mean(correct_a)),
                 "accuracy_b": float(np.mean(correct_b)), "discordant_odds_ratio_a_over_b": odds_ratio},
    )


def permutation_test(
    a: Any,
    b: Any,
    *,
    paired: bool = True,
    alternative: str = "two-sided",
    n_resamples: int = 9999,
    alpha: float = 0.05,
    minimum_important_difference: float | None = None,
    seed: int = 42,
    independent_units: bool = True,
    unit_ids: Any = None,
) -> StatisticalTestResult:
    """SciPy permutation test of a mean difference (sign-flip when paired).

    SciPy enumerates the exact randomization distribution when feasible and uses
    the plus-one Monte Carlo correction otherwise. The null requires
    exchangeability, which is stronger than independence alone.
    """
    first = _numeric_vector(a, name="a")
    second = _numeric_vector(b, name="b")
    if not isinstance(paired, (bool, np.bool_)):
        raise DataValidationError("paired must be boolean")
    if paired:
        first, second = _paired_numeric(first, second)
        if len(first) < 2:
            raise DataValidationError("A paired permutation test requires at least two pairs")
        n_samples = len(first)
    else:
        if len(first) < 2 or len(second) < 2:
            raise DataValidationError("An independent permutation test requires at least two observations per group")
        n_samples = len(first) + len(second)
    level, alt = _alpha(alpha), _alternative(alternative)
    count = positive_int(n_resamples, "n_resamples", minimum=99)
    random_seed = validate_random_seed(seed)
    assumptions, warnings = _independence(
        independent_units=independent_units, unit_ids=unit_ids, n_samples=n_samples
    )
    assumptions.append("Observations or paired sign differences are exchangeable under the sharp null")
    warnings.append("Permutation inference assumes exchangeability; confounding or structured sampling can invalidate it")
    result = stats.permutation_test(
        (first, second),
        statistic=lambda x, y: float(np.mean(x - y)),
        permutation_type="pairings" if paired else "independent",
        n_resamples=count,
        alternative=alt,
        random_state=np.random.default_rng(random_seed),
        vectorized=False,
    )
    mean_difference = float(np.mean(first - second)) if paired else float(np.mean(first) - np.mean(second))
    if paired:
        differences = first - second
        sd = float(np.std(differences, ddof=1))
        effect = mean_difference / sd if sd > 0 else None
        effect_name = "cohens_dz"
        interval = bootstrap_mean_ci(
            differences, confidence=level, n_bootstrap=min(count, 1000), seed=random_seed,
            independent_units=True, unit_ids=unit_ids,
        ) if count else None
        warnings.extend(interval.warnings)
    else:
        var_a, var_b = float(np.var(first, ddof=1)), float(np.var(second, ddof=1))
        pooled = ((len(first) - 1) * var_a + (len(second) - 1) * var_b) / (n_samples - 2)
        effect = mean_difference / np.sqrt(pooled) if pooled > 0 else None
        effect_name = "cohens_d"
        interval = None
        warnings.append("No unpaired permutation confidence interval is claimed; the p-value and effect are reported separately")
    p_value = finite_or_none(result.pvalue)
    return StatisticalTestResult(
        test="permutation_mean_difference",
        method="paired sign-flip permutation" if paired else "independent label permutation",
        statistic=finite_or_none(result.statistic), p_value=p_value, effect_size=effect,
        effect_size_name=effect_name, effect_magnitude=_effect_magnitude(effect, effect_name),
        n_samples=n_samples, confidence_interval=interval, assumptions=assumptions, warnings=warnings,
        practical_significance=_practical(
            p_value=p_value, effect=mean_difference, interval=interval,
            minimum_important_difference=minimum_important_difference, alpha=level,
        ),
        details={"observed_mean_difference": mean_difference, "n_resamples": count, "seed": random_seed,
                 "null_distribution_size": len(np.asarray(result.null_distribution))},
    )


def paired_bootstrap_comparison(
    y_true: Any,
    predictions_a: Any,
    predictions_b: Any,
    *,
    metric: str = "roc_auc",
    probabilities_a: Any = None,
    probabilities_b: Any = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
    minimum_important_difference: float | None = None,
    independent_units: bool = True,
    unit_ids: Any = None,
) -> StatisticalTestResult:
    """Structured wrapper around the existing paired metric bootstrap."""
    truth = _as_vector(y_true, name="y_true")
    assumptions, warnings = _independence(
        independent_units=independent_units, unit_ids=unit_ids, n_samples=len(truth)
    )
    raw = paired_bootstrap_test(
        truth, predictions_a, predictions_b, metric=metric,
        probabilities_a=probabilities_a, probabilities_b=probabilities_b,
        n_bootstrap=n_bootstrap, seed=seed, confidence=confidence,
    )
    warnings.extend(raw["warnings"])
    warnings.append(
        "The existing bootstrap sign-proportion p-value is a Monte Carlo approximation without a "
        "continuity correction; prefer exact/permutation tests for strongly discrete outcomes"
    )
    interval = ConfidenceInterval(
        level=float(raw["confidence"]), lower=raw["ci_lower"], upper=raw["ci_upper"],
        point_estimate=raw["observed_difference"], method=str(raw["method"]),
        n_samples=len(truth), n_bootstrap=int(raw["n_bootstrap"]),
        valid_resamples=int(raw["valid_bootstrap_samples"]), seed=int(seed),
        assumptions=assumptions, warnings=list(raw["warnings"]),
    )
    difference = raw["observed_difference"]
    return StatisticalTestResult(
        test="paired_bootstrap_comparison", method=str(raw["method"]), statistic=difference,
        p_value=raw["p_value"], effect_size=difference, effect_size_name=f"{metric}_difference",
        effect_magnitude="metric_dependent", n_samples=len(truth), confidence_interval=interval,
        assumptions=assumptions + ["Both models are evaluated on identical resampled patients"],
        warnings=warnings,
        practical_significance=_practical(
            p_value=raw["p_value"], effect=difference, interval=interval,
            minimum_important_difference=minimum_important_difference, alpha=0.05,
        ),
        details={key: raw[key] for key in ("metric", "observed_a", "observed_b", "observed_difference")},
    )


def correct_multiple_tests(
    p_values: Sequence[float],
    *,
    method: str = "holm",
    alpha: float = 0.05,
) -> MultipleTestingResult:
    """Bonferroni, Holm, or Benjamini-Hochberg adjustment for one declared test family."""
    try:
        raw = np.asarray(list(p_values), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("p_values must be a sequence of finite numbers") from exc
    if raw.ndim != 1 or raw.size == 0:
        raise DataValidationError("p_values must be a non-empty one-dimensional sequence")
    if not np.isfinite(raw).all() or np.any(raw < 0) or np.any(raw > 1):
        raise DataValidationError("p_values must be finite and within [0, 1]")
    level = _alpha(alpha)
    normalized = str(method).strip().lower().replace("_", "-")
    aliases = {"bonferroni": "bonferroni", "holm": "holm", "bh": "bh",
               "benjamini-hochberg": "bh", "fdr-bh": "bh"}
    if normalized not in aliases:
        raise DataValidationError("method must be 'bonferroni', 'holm', or 'benjamini-hochberg'")
    selected = aliases[normalized]
    m = len(raw)
    order = np.argsort(raw, kind="mergesort")
    sorted_p = raw[order]
    if selected == "bonferroni":
        adjusted_sorted = np.minimum(1.0, sorted_p * m)
        assumptions = ["Bonferroni controls family-wise error under arbitrary dependence"]
    elif selected == "holm":
        adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(sorted_p * (m - np.arange(m))))
        assumptions = ["Holm controls family-wise error under arbitrary dependence"]
    else:
        ranks = np.arange(1, m + 1)
        adjusted_sorted = np.minimum(1.0, np.minimum.accumulate((sorted_p * m / ranks)[::-1])[::-1])
        assumptions = ["BH controls the false discovery rate under independence or positive dependence"]
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return MultipleTestingResult(
        method={"bonferroni": "Bonferroni", "holm": "Holm", "bh": "Benjamini-Hochberg"}[selected],
        alpha=level, p_values=raw.tolist(), adjusted_p_values=adjusted.tolist(),
        reject=(adjusted <= level).tolist(), n_tests=m, n_rejected=int(np.sum(adjusted <= level)),
        assumptions=assumptions,
        warnings=["The test family must be declared independently of the observed results; post-hoc selection invalidates correction"],
    )


def compare_models_statistically(
    results: Mapping[str, Any],
    *,
    metric: str = "roc_auc",
    correction: str = "holm",
    alpha: float = 0.05,
    minimum_important_difference: float | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    y_true: Any = None,
) -> dict[str, Any]:
    """Reuse compare_models, then replace its Bonferroni-only report with the requested family correction."""
    raw = compare_models(results, metric=metric, n_bootstrap=n_bootstrap, seed=seed, y_true=y_true)
    comparisons = raw["comparisons"]
    p_values = [item["p_value"] for item in comparisons if item["p_value"] is not None]
    adjusted = correct_multiple_tests(p_values, method=correction, alpha=alpha) if p_values else None
    structured: dict[str, StatisticalTestResult] = {}
    valid_index = 0
    for item in comparisons:
        difference = item["observed_difference"]
        interval = ConfidenceInterval(
            level=float(item["confidence"]), lower=item["ci_lower"], upper=item["ci_upper"],
            point_estimate=difference, method=str(item["method"]), n_bootstrap=int(item["n_bootstrap"]),
            valid_resamples=int(item["valid_bootstrap_samples"]), warnings=list(item["warnings"]),
        )
        if item["p_value"] is None:
            adjusted_p = None
        else:
            adjusted_p = adjusted.adjusted_p_values[valid_index]
            valid_index += 1
        record = StatisticalTestResult(
            test="paired_bootstrap_comparison", method=str(item["method"]), statistic=difference,
            p_value=item["p_value"], effect_size=difference,
            effect_size_name=f"{item['metric']}_difference", effect_magnitude="metric_dependent",
            n_samples=len(_as_vector(y_true, name="y_true")) if y_true is not None else None,
            confidence_interval=interval,
            assumptions=["Identical patient resamples for both models", "Models' errors are paired within patients"],
            warnings=list(item["warnings"]) + ["Existing bootstrap p-values are Monte Carlo approximations"],
            practical_significance=_practical(
                p_value=item["p_value"], effect=difference, interval=interval,
                minimum_important_difference=minimum_important_difference, alpha=_alpha(alpha),
            ),
            details={"model_a": item["model_a"], "model_b": item["model_b"],
                     "metric": item["metric"], "adjusted_p_value": adjusted_p},
        )
        structured[f"{item['model_a']}_vs_{item['model_b']}"] = record
    return {"comparisons": structured, "multiple_testing": adjusted,
            "warnings": list(raw["warnings"]) + ([] if adjusted is None else adjusted.warnings)}


def _run_payloads(results: Any) -> tuple[list[str], list[dict[str, Any]]]:
    if isinstance(results, Mapping):
        names = [str(name) for name in results]
        payloads = list(results.values())
    elif isinstance(results, (list, tuple)):
        names = [f"run_{index + 1}" for index in range(len(results))]
        payloads = list(results)
    else:
        raise DataValidationError("results must map run labels to metric mappings or be a sequence of mappings")
    if not payloads:
        raise DataValidationError("results must contain at least one run")
    if len(set(names)) != len(names):
        raise DataValidationError("Run labels must be unique after string conversion")
    if not all(isinstance(payload, Mapping) for payload in payloads):
        raise DataValidationError("Every run must be a metric mapping")
    return names, [dict(payload) for payload in payloads]


def _seed_metric_values(payloads: list[dict[str, Any]]) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {}
    for payload in payloads:
        flattened: dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, Mapping):
                for nested_key, nested_value in value.items():
                    if not isinstance(nested_value, Mapping):
                        flattened[f"{key}.{nested_key}"] = nested_value
            else:
                flattened[str(key)] = value
        for name, value in flattened.items():
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                raise DataValidationError(f"Run metric '{name}' contains a non-finite value")
            numeric = finite_or_none(value)
            if numeric is not None:
                values.setdefault(name, []).append(numeric)
    if not values:
        raise DataValidationError("No finite scalar run metrics were found")
    return values


def summarize_run_variability(
    results: Any,
    *,
    scope: str = "seed",
    task: str = "classification",
) -> RunVariabilityResult:
    """Descriptive variability over seeds or folds, never a patient-population CI."""
    selected = str(scope).strip().lower()
    if selected not in {"seed", "fold"}:
        raise DataValidationError("scope must be 'seed' or 'fold'")
    if task not in {"classification", "regression"}:
        raise DataValidationError("task must be 'classification' or 'regression'")
    names, payloads = _run_payloads(results)
    metrics: dict[str, dict[str, float | int | None]] = {}
    warnings = [REPEATED_SEED_WARNING if selected == "seed" else OVERLAPPING_FOLD_WARNING]
    warnings.append("Descriptive run variance is not an independent-sample confidence interval or hypothesis test")
    if selected == "fold":
        existing = summarize_cv_results({"fold_metrics": payloads}, task=task)
        for name, record in existing["mean_std"].items():
            count = int(record["n_folds"])
            population_variance = float(record["std"]) ** 2
            sample_variance = population_variance * count / (count - 1) if count > 1 else None
            metrics[name] = {
                "n_runs": count, "mean": record["mean"], "variance": sample_variance,
                "std": None if sample_variance is None else float(np.sqrt(sample_variance)),
                "min": record["min"], "max": record["max"], "median": None,
            }
    else:
        for name, run_values in _seed_metric_values(payloads).items():
            array = np.asarray(run_values, dtype=float)
            ddof = 1 if len(array) > 1 else 0
            summary = summary_statistics(array, axis=0, ddof=ddof)
            metrics[name] = {
                "n_runs": len(array), "mean": float(summary["mean"]),
                "variance": float(summary["variance"]), "std": float(summary["std"]),
                "min": float(summary["min"]), "max": float(summary["max"]),
                "median": float(summary["median"]),
            }
    if not metrics:
        raise DataValidationError("No finite scalar fold metrics were found")
    assumptions = ["All runs use comparable data, preprocessing, metrics, and split definitions"]
    return RunVariabilityResult(
        scope=selected, n_runs=len(names), metrics=metrics, assumptions=assumptions,
        warnings=warnings,
        reproducibility_scope="algorithmic_seed_stability" if selected == "seed" else "cross_validation_split_stability",
        generalizability=(
            "Independent patient cohorts and external validation are required for population generalization."
            if selected == "seed" else
            "Fold overlap precludes treating folds as independent replications; use nested CV and external validation."
        ),
    )


def summarize_seed_variance(results: Any) -> RunVariabilityResult:
    return summarize_run_variability(results, scope="seed")


def summarize_fold_variance(results: Any, *, task: str = "classification") -> RunVariabilityResult:
    return summarize_run_variability(results, scope="fold", task=task)


__all__ = [
    "CLINICAL_CERTAINTY_WARNING", "INDEPENDENCE_WARNING", "OVERLAPPING_FOLD_WARNING",
    "REPEATED_SEED_WARNING", "bootstrap_mean_ci", "bootstrap_metric_ci",
    "check_ttest_assumptions", "compare_models_statistically", "correct_multiple_tests",
    "independent_t_test", "mcnemar_test", "paired_bootstrap_comparison", "paired_t_test",
    "permutation_test", "summarize_fold_variance", "summarize_run_variability",
    "summarize_seed_variance", "wilcoxon_signed_rank_test",
]
