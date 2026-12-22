from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.feature_selection import VarianceThreshold

from ...core.exceptions import DataValidationError
from ...data.validation import validate_dataset
from ._utils import (
    MISSING_LABEL,
    NO_BIOLOGICAL_INTERPRETATION,
    as_frame,
    assert_json_serializable,
    count_values,
    duplicate_token_groups,
    infer_roles,
    json_safe,
    label_key,
    most_common,
    numeric_matrix,
    numeric_summary,
    resolve_column,
    resolve_columns,
    row_references,
    row_tokens,
    warning,
)


def _categorical_summary(series: pd.Series, max_levels: int) -> dict[str, Any]:
    counts = count_values(series, dropna=False)
    observed = series.dropna()
    probabilities = np.asarray([item["count"] for item in counts.values()], dtype=float)
    if probabilities.sum():
        probabilities /= probabilities.sum()
    positive = probabilities[probabilities > 0]
    entropy = float(-(positive * np.log(positive)).sum()) if positive.size else None
    normalized_entropy = float(entropy / math.log(len(positive))) if entropy is not None and len(positive) > 1 else (0.0 if entropy == 0 else None)
    listed = list(counts.items())
    return {
        "count": int(series.notna().sum()),
        "n_missing": int(series.isna().sum()),
        "n_unique": int(observed.nunique()),
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "top_values": dict(listed[: max(0, int(max_levels))]),
        "omitted_levels": max(0, len(listed) - max(0, int(max_levels))),
        "singleton_count": int((series.value_counts(dropna=True) == 1).sum()),
    }


def _distribution_summary(
    frame: pd.DataFrame,
    numeric_columns: Sequence[Any],
    *,
    histogram_bins: int,
    shapiro_max_rows: int,
    task: str | None,
    target: Any | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    numeric: dict[str, Any] = {}
    notices: list[dict[str, Any]] = []
    for column in numeric_columns:
        series = frame[column]
        values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        item: dict[str, Any] = {
            "n_finite": int(len(values)),
            "n_missing": int(series.isna().sum()),
            "n_infinite": int(np.isinf(pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)).sum()),
            "skew": float(skew(values, bias=False)) if len(values) >= 3 and np.unique(values).size > 1 else None,
            "excess_kurtosis": float(kurtosis(values, fisher=True, bias=False)) if len(values) >= 4 and np.unique(values).size > 1 else None,
        }
        if len(values):
            bins = min(max(2, int(histogram_bins)), max(2, int(np.sqrt(len(values)))))
            counts, edges = np.histogram(values, bins=bins)
            item["histogram"] = {
                "bin_edges": edges.tolist(),
                "counts": counts.tolist(),
                "proportions": (counts / counts.sum()).tolist(),
                "method": "equal-width bins",
            }
        else:
            item["histogram"] = None
        if len(values) >= 3 and len(values) <= shapiro_max_rows and np.unique(values).size > 1:
            from scipy.stats import shapiro
            statistic, p_value = shapiro(values)
            item["normality_screen"] = {
                "method": "Shapiro-Wilk",
                "statistic": float(statistic),
                "p_value": float(p_value),
                "note": "Exploratory normality screen only; not a distributional or biological conclusion",
            }
        else:
            item["normality_screen"] = {
                "status": "not_computed",
                "reason": "Requires at least three nonconstant finite values within the configured row limit",
            }
        numeric[str(column)] = item
        if item["n_infinite"]:
            notices.append(warning(
                "infinite_values", f"Numeric column '{column}' contains infinite values",
                evidence={"column": str(column), "count": item["n_infinite"]},
            ))
        if len(values) < 30:
            notices.append(warning(
                "small_numeric_sample", f"Numeric column '{column}' has fewer than 30 finite values",
                evidence={"column": str(column), "n_finite": len(values)},
            ))
    target_summary: dict[str, Any] = {"available": target is not None}
    if target is not None:
        target_series = frame[target]
        target_kind = task
        if target_kind is None:
            target_kind = "classification" if not pd.api.types.is_numeric_dtype(target_series) or target_series.nunique(dropna=True) <= 20 else "regression"
        target_summary.update({
            "column": str(target),
            "kind": target_kind,
            "counts": count_values(target_series, dropna=False),
            "n_unique": int(target_series.nunique(dropna=True)),
            "n_missing": int(target_series.isna().sum()),
        })
        if target_kind == "regression" or pd.api.types.is_numeric_dtype(target_series):
            values = pd.to_numeric(target_series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            target_summary["numeric"] = numeric_summary(values)
    return {"numeric": numeric, "target": target_summary}, notices


def _missingness_summary(frame: pd.DataFrame, max_patterns: int) -> dict[str, Any]:
    missing = frame.isna()
    pattern_frame = missing.astype(np.uint8)
    pattern_tokens = row_tokens(pattern_frame)
    grouped: dict[tuple[Any, ...], list[int]] = {}
    for position, token in enumerate(pattern_tokens):
        grouped.setdefault(token, []).append(position)
    patterns = sorted(grouped.items(), key=lambda item: (-len(item[1]), repr(item[0])))
    pattern_records = []
    for token, positions in patterns[: max(0, int(max_patterns))]:
        columns = [str(column) for column, flag in zip(frame.columns, token) if flag == ("__scalar__", 1)]
        pattern_records.append({
            "n_samples": len(positions),
            "fraction": float(len(positions) / len(frame)) if len(frame) else None,
            "missing_columns": columns,
            "row_references": row_references(frame, positions, limit=5),
        })
    by_column = {
        str(column): {
            "n_missing": int(missing[column].sum()),
            "fraction": float(missing[column].mean()) if len(frame) else None,
            "dtype": str(frame[column].dtype),
        }
        for column in frame.columns
    }
    return {
        "total_cells": int(frame.size),
        "missing_cells": int(missing.sum().sum()),
        "fraction": float(missing.sum().sum() / frame.size) if frame.size else None,
        "rows_with_missing": int(missing.any(axis=1).sum()),
        "complete_rows": int((~missing.any(axis=1)).sum()),
        "columns_with_missing": int(missing.any(axis=0).sum()),
        "by_column": by_column,
        "patterns": pattern_records,
        "pattern_count": len(grouped),
        "patterns_truncated": len(grouped) > len(pattern_records),
        "note": "Missingness patterns alone do not identify a missing-data mechanism",
    }


def _outlier_summary(
    frame: pd.DataFrame,
    numeric_columns: Sequence[Any],
    *,
    iqr_multiplier: float,
    zscore_threshold: float,
    max_rows_per_column: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    notices: list[dict[str, Any]] = []
    for column in numeric_columns:
        numeric = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        values = numeric.to_numpy(dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            results[str(column)] = {"status": "undefined", "n_finite": 0}
            continue
        observed = values[finite]
        q1, q3 = np.quantile(observed, [0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        iqr_mask = finite & ((values < lower) | (values > upper))
        zscore_mask = np.zeros(len(frame), dtype=bool)
        if len(observed) > 1 and np.std(observed, ddof=1) > 0:
            zscores = np.abs((values - np.mean(observed)) / np.std(observed, ddof=1))
            zscore_mask = finite & (zscores > zscore_threshold)
        union = iqr_mask | zscore_mask
        positions = np.flatnonzero(union)
        results[str(column)] = {
            "method": "IQR fences and robust-to-extreme z-score threshold",
            "n_finite": int(finite.sum()),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower_fence": float(lower),
            "upper_fence": float(upper),
            "iqr_outlier_count": int(iqr_mask.sum()),
            "zscore_outlier_count": int(zscore_mask.sum()),
            "union_outlier_count": int(union.sum()),
            "fraction": float(union.mean()) if len(frame) else None,
            "rows": row_references(frame, positions, limit=max_rows_per_column),
            "rows_truncated": int(union.sum()) > max_rows_per_column,
        }
        if union.any():
            notices.append(warning(
                "outliers_detected", f"Numeric column '{column}' contains values flagged by descriptive outlier rules",
                evidence={"column": str(column), "count": int(union.sum()), "methods": ["IQR", "z-score"]},
            ))
    return {"by_column": results, "warnings": notices, "note": "Outlier flags are screening heuristics, not evidence of invalid measurements"}


def _correlation_summary(
    frame: pd.DataFrame,
    numeric_columns: Sequence[Any],
    target: Any | None,
    *,
    max_matrix_features: int,
    max_pairs: int,
    high_correlation_threshold: float,
    min_complete_rows: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    columns = list(numeric_columns)
    matrix_columns = columns[: max(0, int(max_matrix_features))]
    values = numeric_matrix(frame, matrix_columns)
    pearson = values.corr(method="pearson", min_periods=min_complete_rows)
    spearman = values.corr(method="spearman", min_periods=min_complete_rows)
    pairs: list[dict[str, Any]] = []
    for left, right in combinations(matrix_columns, 2):
        complete = values[[left, right]].dropna()
        if len(complete) < min_complete_rows:
            continue
        pearson_value = pearson.loc[left, right]
        spearman_value = spearman.loc[left, right]
        pairs.append({
            "left": str(left),
            "right": str(right),
            "n_complete": int(len(complete)),
            "pearson": None if pd.isna(pearson_value) else float(pearson_value),
            "spearman": None if pd.isna(spearman_value) else float(spearman_value),
            "absolute_pearson": None if pd.isna(pearson_value) else abs(float(pearson_value)),
            "absolute_spearman": None if pd.isna(spearman_value) else abs(float(spearman_value)),
        })
    pairs.sort(key=lambda item: max(item["absolute_pearson"] or 0.0, item["absolute_spearman"] or 0.0), reverse=True)
    high_pairs = [
        item for item in pairs
        if max(item["absolute_pearson"] or 0.0, item["absolute_spearman"] or 0.0) >= high_correlation_threshold
    ]
    target_associations: dict[str, Any] = {}
    if target is not None:
        target_series = frame[target]
        if pd.api.types.is_numeric_dtype(target_series):
            target_numeric = pd.to_numeric(target_series, errors="coerce").replace([np.inf, -np.inf], np.nan)
            for column in columns:
                complete = pd.concat([numeric_matrix(frame, [column])[column], target_numeric], axis=1).dropna()
                if len(complete) < min_complete_rows:
                    target_associations[str(column)] = {"status": "insufficient_complete_rows"}
                    continue
                x = complete.iloc[:, 0].to_numpy(dtype=float)
                y = complete.iloc[:, 1].to_numpy(dtype=float)
                if np.std(x) == 0 or np.std(y) == 0:
                    target_associations[str(column)] = {"status": "undefined_constant_input"}
                else:
                    target_associations[str(column)] = {
                        "status": "ok", "method": "Pearson", "n_complete": int(len(complete)),
                        "correlation": float(np.corrcoef(x, y)[0, 1]),
                    }
        elif target_series.nunique(dropna=True) <= 50:
            for column in columns:
                complete = pd.concat([numeric_matrix(frame, [column])[column], target_series], axis=1).dropna()
                groups = [subset.iloc[:, 0].to_numpy(dtype=float) for _, subset in complete.groupby(complete.columns[1], dropna=False)]
                groups = [group for group in groups if len(group)]
                if len(groups) < 2 or sum(map(len, groups)) < min_complete_rows:
                    target_associations[str(column)] = {"status": "insufficient_complete_rows"}
                    continue
                all_values = np.concatenate(groups)
                total_ss = float(((all_values - all_values.mean()) ** 2).sum())
                between_ss = sum(len(group) * (group.mean() - all_values.mean()) ** 2 for group in groups)
                eta_squared = between_ss / total_ss if total_ss > 0 else None
                target_associations[str(column)] = {
                    "status": "ok", "method": "eta_squared_descriptive", "n_complete": int(len(complete)),
                    "eta_squared": eta_squared,
                    "note": "Arbitrary category ordering is not assumed; association is not causal or biological evidence",
                }
    notices = [warning(
        "high_feature_correlation", "Highly correlated numeric feature pair detected",
        evidence={"left": item["left"], "right": item["right"], "absolute_pearson": item["absolute_pearson"], "absolute_spearman": item["absolute_spearman"]},
    ) for item in high_pairs[:20]]
    return {
        "pearson": {"columns": [str(column) for column in matrix_columns], "matrix": pearson.to_numpy().tolist()},
        "spearman": {"columns": [str(column) for column in matrix_columns], "matrix": spearman.to_numpy().tolist()},
        "pair_count": len(pairs),
        "top_pairs": pairs[: max(0, int(max_pairs))],
        "high_correlation_pairs": high_pairs,
        "high_correlation_threshold": float(high_correlation_threshold),
        "target_associations": target_associations,
        "matrix_truncated": len(matrix_columns) < len(columns),
        "omitted_matrix_features": max(0, len(columns) - len(matrix_columns)),
        "note": "Pairwise-complete correlations can use different row sets across pairs",
    }, notices


def _multicollinearity_summary(
    frame: pd.DataFrame,
    numeric_columns: Sequence[Any],
    correlation: Mapping[str, Any],
    *,
    vif_threshold: float,
    max_vif_features: int,
) -> dict[str, Any]:
    columns = list(numeric_columns)[: max(0, int(max_vif_features))]
    values = numeric_matrix(frame, columns)
    complete = values.dropna()
    vif: dict[str, Any] = {}
    if len(columns) > 1 and len(complete) > len(columns) + 1:
        array = complete.to_numpy(dtype=float)
        varying = np.std(array, axis=0) > 0
        for position, column in enumerate(columns):
            if not varying[position]:
                vif[str(column)] = {"value": None, "status": "undefined_constant"}
                continue
            other = np.flatnonzero(varying & (np.arange(len(columns)) != position))
            if not len(other):
                vif[str(column)] = {"value": 1.0, "status": "ok"}
                continue
            design = np.column_stack([np.ones(len(array)), array[:, other]])
            target_values = array[:, position]
            coefficients, _, rank, _ = np.linalg.lstsq(design, target_values, rcond=None)
            residual = target_values - design @ coefficients
            total_ss = float(((target_values - target_values.mean()) ** 2).sum())
            residual_ss = float((residual ** 2).sum())
            r_squared = 1.0 - residual_ss / total_ss if total_ss > 0 else 1.0
            value = 1.0 / max(1e-12, 1.0 - r_squared)
            vif[str(column)] = {
                "value": float(value) if np.isfinite(value) else None,
                "status": "ok" if rank == design.shape[1] else "rank_deficient",
                "r_squared": float(r_squared),
                "n_complete": int(len(complete)),
            }
    else:
        for column in columns:
            vif[str(column)] = {"value": None, "status": "insufficient_complete_rows"}
    high_vif = [{"column": column, **item} for column, item in vif.items() if item["value"] is not None and item["value"] >= vif_threshold]
    standardized = complete.to_numpy(dtype=float)
    condition_number = None
    effective_rank = None
    if standardized.shape[1] > 1:
        scales = np.std(standardized, axis=0)
        varying = scales > 0
        if varying.sum() > 1:
            scaled = (standardized[:, varying] - standardized[:, varying].mean(axis=0)) / scales[varying]
            eigenvalues = np.linalg.svd(scaled, compute_uv=False) ** 2
            condition_number = float(eigenvalues.max() / max(eigenvalues.min(), np.finfo(float).eps))
            probabilities = eigenvalues / eigenvalues.sum()
            positive = probabilities[probabilities > 0]
            effective_rank = float(np.exp(-(positive * np.log(positive)).sum()))
    return {
        "method": "VIF from complete-case auxiliary regressions; condition number from standardized singular values",
        "vif_threshold": float(vif_threshold),
        "vif": vif,
        "high_vif": high_vif,
        "condition_number": condition_number,
        "effective_rank_from_singular_values": effective_rank,
        "n_complete": int(len(complete)),
        "features_truncated": len(columns) < len(numeric_columns),
        "high_correlation_pairs": correlation.get("high_correlation_pairs", []),
        "limitations": ["Complete-case VIF can be unstable with missing data or more features than rows", "VIF and condition numbers are screening diagnostics"],
    }


def _redundancy_summary(
    frame: pd.DataFrame,
    feature_columns: Sequence[Any],
    correlation: Mapping[str, Any],
    *,
    high_correlation_threshold: float,
) -> dict[str, Any]:
    columns = list(feature_columns)
    tokens = row_tokens(frame.loc[:, columns]) if columns else []
    duplicate_groups = duplicate_token_groups(tokens)
    exact_groups = [
        {
            "columns": [str(columns[position]) for position in positions],
            "n_samples": int(len(positions)),
        }
        for positions in duplicate_groups.values()
    ]
    high_pairs = correlation.get("high_correlation_pairs", [])
    near_redundant = [
        item for item in high_pairs
        if max(item.get("absolute_pearson") or 0.0, item.get("absolute_spearman") or 0.0) >= high_correlation_threshold
    ]
    constant_columns = [str(column) for column in columns if frame[column].nunique(dropna=True) <= 1]
    return {
        "exact_duplicate_feature_groups": exact_groups,
        "near_redundant_pairs": near_redundant,
        "constant_or_single_level_features": constant_columns,
        "duplicate_rows_across_features": int(frame.loc[:, columns].duplicated().sum()) if columns else 0,
        "threshold": float(high_correlation_threshold),
    }


def _dimensionality_summary(
    frame: pd.DataFrame,
    numeric_columns: Sequence[Any],
    *,
    max_rows: int,
    max_features: int,
) -> dict[str, Any]:
    columns = list(numeric_columns)[: max(0, int(max_features))]
    values = numeric_matrix(frame, columns)
    varying = [column for column in columns if values[column].nunique(dropna=True) > 1]
    if not varying or len(frame) < 2:
        return {"status": "undefined", "reason": "At least two varying numeric features and two rows are required"}
    sampled = values[varying]
    if len(sampled) > max_rows:
        sampled = sampled.iloc[np.linspace(0, len(sampled) - 1, max_rows, dtype=int)]
    filled = sampled.fillna(sampled.median()).fillna(0.0).to_numpy(dtype=float)
    scales = np.std(filled, axis=0)
    scales = np.where(scales > 0, scales, 1.0)
    standardized = (filled - filled.mean(axis=0)) / scales
    singular_values = np.linalg.svd(standardized, compute_uv=False)
    eigenvalues = singular_values ** 2
    rank = int(np.linalg.matrix_rank(standardized))
    total = float(eigenvalues.sum())
    probabilities = eigenvalues / total if total > 0 else np.asarray([])
    positive = probabilities[probabilities > 0]
    entropy_rank = float(np.exp(-(positive * np.log(positive)).sum())) if positive.size else None
    participation_ratio = float(total ** 2 / (eigenvalues ** 2).sum()) if total > 0 else None
    cumulative = np.cumsum(eigenvalues) / total if total > 0 else np.asarray([])
    components = {
        str(threshold): int(np.searchsorted(cumulative, threshold) + 1) if cumulative.size else None
        for threshold in (0.5, 0.9, 0.95, 0.99)
    }
    return {
        "status": "ok",
        "n_samples_used": int(len(filled)),
        "n_features_used": int(len(varying)),
        "rank": rank,
        "effective_rank_entropy": entropy_rank,
        "participation_ratio": participation_ratio,
        "components_for_explained_variance": components,
        "explained_variance_ratio": json_safe(probabilities[: min(50, len(probabilities))]),
        "singular_values": json_safe(singular_values[: min(50, len(singular_values))]),
        "sample_to_feature_ratio": float(len(frame) / len(varying)),
        "truncated_rows": len(values) > len(sampled),
        "truncated_features": len(numeric_columns) > len(columns),
        "method": "SVD of median-imputed, standardized numeric features (constant features excluded)",
        "limitations": ["Median imputation and deterministic row subsampling can affect rank diagnostics", "Effective rank is not a sample-size guarantee"],
    }


def _effective_sample_size_summary(
    frame: pd.DataFrame,
    feature_columns: Sequence[Any],
    group_columns: Sequence[Any],
    target: Any | None,
    *,
    intraclass_correlation: float | None,
) -> dict[str, Any]:
    features = list(feature_columns)
    complete_rows = int(frame.loc[:, features].dropna().shape[0]) if features else 0
    duplicate_rows = int(frame.loc[:, features].duplicated().sum()) if features else 0
    group_ess: dict[str, Any] = {}
    for column in group_columns:
        sizes = frame.groupby(column, dropna=True).size().to_numpy(dtype=float)
        kish = float(sizes.sum() ** 2 / (sizes ** 2).sum()) if sizes.size else None
        item: dict[str, Any] = {
            "n_groups": int(len(sizes)),
            "largest_group": int(sizes.max()) if sizes.size else None,
            "median_group_size": float(np.median(sizes)) if sizes.size else None,
            "kish_effective_n": kish,
        }
        if intraclass_correlation is not None and sizes.size:
            mean_size = float(sizes.mean())
            design_effect = 1.0 + (mean_size - 1.0) * intraclass_correlation
            item.update({
                "assumed_intraclass_correlation": float(intraclass_correlation),
                "mean_cluster_size": mean_size,
                "design_effect": float(design_effect),
                "icc_adjusted_n": float(len(frame) / design_effect) if design_effect > 0 else None,
            })
        group_ess[str(column)] = item
    target_info: dict[str, Any] = {"available": target is not None}
    if target is not None:
        counts = frame[target].value_counts(dropna=True)
        proportions = counts / counts.sum() if counts.sum() else counts
        entropy = float(-(proportions[proportions > 0] * np.log(proportions[proportions > 0])).sum()) if counts.sum() else None
        target_info.update({
            "n_nonmissing": int(counts.sum()),
            "n_classes": int(len(counts)),
            "smallest_class_count": int(counts.min()) if len(counts) else None,
            "largest_class_count": int(counts.max()) if len(counts) else None,
            "imbalance_ratio": float(counts.max() / counts.min()) if len(counts) > 1 and counts.min() > 0 else None,
            "class_entropy": entropy,
            "effective_number_of_classes": float(np.exp(entropy)) if entropy is not None else None,
            "binary_harmonic_class_n": float(2 * counts.iloc[0] * counts.iloc[1] / counts.sum()) if len(counts) == 2 else None,
        })
    return {
        "row_count": int(len(frame)),
        "unique_feature_rows": int(len(frame) - duplicate_rows) if features else None,
        "duplicate_adjusted_row_count": int(len(frame) - duplicate_rows) if features else None,
        "complete_case_rows": complete_rows,
        "complete_case_fraction": float(complete_rows / len(frame)) if len(frame) else None,
        "observations_per_feature": float(complete_rows / len(features)) if features else None,
        "group_adjusted": group_ess,
        "target": target_info,
        "icc_note": "ICC-adjusted values are computed only from a user-supplied ICC; no ICC is inferred from descriptive groups",
        "limitations": ["These are design diagnostics, not guarantees of statistical power or biological replication"],
    }


def _sample_summary(frame: pd.DataFrame, numeric_columns: Sequence[Any], max_rows: int) -> dict[str, Any]:
    numeric = numeric_matrix(frame, numeric_columns)
    sample_frame = pd.DataFrame(index=frame.index)
    sample_frame["numeric_count"] = numeric.notna().sum(axis=1)
    sample_frame["numeric_missing_count"] = numeric.isna().sum(axis=1)
    sample_frame["numeric_mean"] = numeric.mean(axis=1)
    sample_frame["numeric_std"] = numeric.std(axis=1, ddof=1)
    sample_frame["numeric_min"] = numeric.min(axis=1)
    sample_frame["numeric_max"] = numeric.max(axis=1)
    sample_frame["all_columns_missing_count"] = frame.isna().sum(axis=1)
    sample_frame["all_columns_missing_fraction"] = frame.isna().mean(axis=1)
    summaries = {column: numeric_summary(sample_frame[column]) for column in sample_frame.columns}
    displayed = sample_frame.iloc[: max(0, int(max_rows))].copy()
    records = []
    for position, (index, row) in enumerate(displayed.iterrows()):
        records.append({
            "position": position,
            "index": json_safe(index.item() if isinstance(index, np.generic) else index),
            **{key: json_safe(value) for key, value in row.items()},
        })
    return {
        "aggregate": summaries,
        "per_sample": records,
        "per_sample_truncated": len(sample_frame) > len(records),
        "max_rows": int(max_rows),
    }


def characterize_dataset(
    data: Any,
    *,
    target: Any | None = None,
    task: str | None = None,
    feature_columns: Sequence[Any] | None = None,
    group_columns: Sequence[Any] | str | None = None,
    max_categorical_levels: int = 50,
    max_missing_patterns: int = 20,
    max_sample_rows: int = 1000,
    max_correlation_pairs: int = 100,
    max_matrix_features: int = 100,
    max_vif_features: int = 50,
    pca_max_rows: int = 5000,
    pca_max_features: int = 200,
    histogram_bins: int = 20,
    shapiro_max_rows: int = 5000,
    iqr_multiplier: float = 1.5,
    zscore_threshold: float = 3.0,
    near_zero_variance_absolute: float = 1e-12,
    near_zero_variance_relative: float = 1e-12,
    high_correlation_threshold: float = 0.9,
    vif_threshold: float = 10.0,
    imbalance_warning_threshold: float = 4.0,
    intraclass_correlation: float | None = None,
    max_outlier_rows: int = 50,
    max_cohort_groups: int = 100,
) -> dict[str, Any]:
    """Characterize tabular data with JSON-safe descriptive diagnostics and caveats."""
    if task not in {None, "classification", "regression"}:
        raise DataValidationError("task must be 'classification', 'regression', or None")
    if not 0 < high_correlation_threshold <= 1:
        raise DataValidationError("high_correlation_threshold must be in (0, 1]")
    if vif_threshold <= 0 or iqr_multiplier <= 0 or zscore_threshold <= 0:
        raise DataValidationError("VIF, IQR, and z-score thresholds must be positive")
    if intraclass_correlation is not None and not 0 <= intraclass_correlation <= 1:
        raise DataValidationError("intraclass_correlation must be in [0, 1]")
    frame = as_frame(data)
    target_column = None if target is None else resolve_column(frame, target, name="target")
    roles = infer_roles(frame, target=target_column, feature_columns=feature_columns)
    if target_column is not None and target_column in roles["feature"]:
        raise DataValidationError("The target must not also be listed as a feature")
    if isinstance(group_columns, str):
        requested_groups = [group_columns]
    elif group_columns is None:
        requested_groups = list(roles["group"])
    else:
        requested_groups = list(group_columns)
    groups = resolve_columns(frame, requested_groups, name="group_columns")
    features = list(roles["feature"])
    numeric_columns = [column for column in features if pd.api.types.is_numeric_dtype(frame[column])]
    categorical_columns = [column for column in features if column not in numeric_columns]
    if target_column is not None and pd.api.types.is_numeric_dtype(frame[target_column]) and target_column not in numeric_columns:
        numeric_columns.append(target_column)
    validation_target = None if target_column is None else str(target_column)
    validation = validate_dataset(frame, target=validation_target, min_samples=1).to_dict()
    notices: list[dict[str, Any]] = list(validation["warnings"] and [warning("input_validation", item, severity="warning") for item in validation["warnings"]] or [])
    notices.extend(warning("input_validation_error", item, severity="error") for item in validation["errors"])

    descriptive_numeric = {str(column): numeric_summary(frame[column]) for column in numeric_columns}
    descriptive_categorical = {str(column): _categorical_summary(frame[column], max_categorical_levels) for column in categorical_columns}
    distribution, distribution_notices = _distribution_summary(
        frame, numeric_columns, histogram_bins=histogram_bins, shapiro_max_rows=shapiro_max_rows,
        task=task, target=target_column,
    )
    notices.extend(distribution_notices)
    missingness = _missingness_summary(frame, max_missing_patterns)
    if missingness["missing_cells"]:
        notices.append(warning(
            "missing_values", "Dataset contains missing values",
            evidence={"missing_cells": missingness["missing_cells"], "rows_with_missing": missingness["rows_with_missing"]},
        ))
    outliers = _outlier_summary(
        frame, numeric_columns, iqr_multiplier=iqr_multiplier, zscore_threshold=zscore_threshold,
        max_rows_per_column=max_outlier_rows,
    )
    notices.extend(outliers["warnings"])
    correlation, correlation_notices = _correlation_summary(
        frame, numeric_columns, target_column, max_matrix_features=max_matrix_features,
        max_pairs=max_correlation_pairs, high_correlation_threshold=high_correlation_threshold,
        min_complete_rows=3,
    )
    notices.extend(correlation_notices)
    multicollinearity = _multicollinearity_summary(
        frame, numeric_columns, correlation, vif_threshold=vif_threshold, max_vif_features=max_vif_features,
    )
    if multicollinearity["high_vif"]:
        notices.append(warning(
            "high_vif", "One or more numeric features have high variance-inflation factors",
            evidence={"columns": [item["column"] for item in multicollinearity["high_vif"]], "threshold": float(vif_threshold)},
        ))
    variance_records: dict[str, Any] = {}
    near_zero_columns: list[str] = []
    constant_columns: list[str] = []
    for column in numeric_columns:
        values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        variance = float(np.var(values, ddof=1)) if len(values) > 1 else None
        mean_square = float(np.mean(values) ** 2) if len(values) else 0.0
        relative_threshold = near_zero_variance_absolute + near_zero_variance_relative * mean_square
        constant = int(np.unique(values).size) <= 1
        near_zero = variance is not None and variance <= relative_threshold
        variance_records[str(column)] = {
            "n_finite": int(len(values)),
            "variance": variance,
            "std": math.sqrt(variance) if variance is not None else None,
            "mean_square": mean_square,
            "threshold": float(relative_threshold),
            "constant": constant,
            "near_zero": near_zero,
        }
        if constant:
            constant_columns.append(str(column))
        elif near_zero:
            near_zero_columns.append(str(column))
    variance = {
        "by_column": variance_records,
        "constant_columns": constant_columns,
        "near_zero_variance_columns": near_zero_columns,
        "variance_threshold": {
            "absolute": float(near_zero_variance_absolute),
            "relative_to_mean_squared": float(near_zero_variance_relative),
        },
    }
    if constant_columns or near_zero_columns:
        notices.append(warning(
            "low_variance_features", "Constant or near-zero-variance numeric features detected",
            evidence={"constant": constant_columns, "near_zero": near_zero_columns},
        ))
    redundancy = _redundancy_summary(
        frame, features, correlation, high_correlation_threshold=high_correlation_threshold,
    )
    if redundancy["exact_duplicate_feature_groups"] or redundancy["near_redundant_pairs"]:
        notices.append(warning(
            "redundant_features", "Exact or highly correlated feature redundancy detected",
            evidence={
                "exact_groups": len(redundancy["exact_duplicate_feature_groups"]),
                "near_redundant_pairs": len(redundancy["near_redundant_pairs"]),
            },
        ))

    from .cohorts import summarize_cohorts
    cohort_composition = summarize_cohorts(
        frame, target=target_column, group_columns=groups, max_groups=max_cohort_groups,
    )
    notices.extend(cohort_composition.get("warnings", []))
    effective_sample_size = _effective_sample_size_summary(
        frame, features, groups, target_column, intraclass_correlation=intraclass_correlation,
    )
    if target_column is not None:
        target_info = effective_sample_size["target"]
        ratio = target_info.get("imbalance_ratio")
        if ratio is not None and ratio >= imbalance_warning_threshold:
            notices.append(warning(
                "class_imbalance", "Target classes are imbalanced by the configured descriptive threshold",
                evidence={"imbalance_ratio": ratio, "threshold": float(imbalance_warning_threshold), "smallest_class_count": target_info["smallest_class_count"]},
            ))
        elif target_info.get("n_classes") == 1:
            notices.append(warning("single_target_class", "Target contains fewer than two observed classes"))
    dimensionality = _dimensionality_summary(
        frame, numeric_columns, max_rows=pca_max_rows, max_features=pca_max_features,
    )
    if dimensionality.get("status") == "ok" and dimensionality["sample_to_feature_ratio"] < 1:
        notices.append(warning(
            "high_dimensionality", "There are fewer rows than varying numeric features; rank and model variance require attention",
            evidence={"n_samples": int(len(frame)), "n_varying_features": dimensionality["n_features_used"]},
        ))
    sample_summary = _sample_summary(frame, numeric_columns, max_sample_rows)
    selector = VarianceThreshold(threshold=0.0)
    try:
        selector.fit(numeric_matrix(frame, numeric_columns).fillna(0.0))
        sklearn_variance_support = [str(column) for column, keep in zip(numeric_columns, selector.get_support()) if keep]
    except (ValueError, TypeError):
        sklearn_variance_support = []
    report = {
        "schema_version": 1,
        "analysis_type": "dataset_characterization",
        "input": {
            "type": type(data).__name__,
            "shape": [int(frame.shape[0]), int(frame.shape[1])],
            "n_samples": int(len(frame)),
            "n_columns": int(frame.shape[1]),
            "n_features": int(len(features)),
            "memory_bytes": int(frame.memory_usage(deep=True).sum()),
        },
        "target": None if target_column is None else str(target_column),
        "task": task,
        "column_roles": {role: [str(column) for column in columns] for role, columns in roles.items()},
        "feature_columns": [str(column) for column in features],
        "numeric_columns": [str(column) for column in numeric_columns],
        "categorical_columns": [str(column) for column in categorical_columns],
        "group_columns": [str(column) for column in groups],
        "validation": validation,
        "descriptive": {"numeric": descriptive_numeric, "categorical": descriptive_categorical},
        "distribution": distribution,
        "missingness": missingness,
        "outliers": outliers,
        "class_imbalance": effective_sample_size["target"],
        "variance": {**variance, "sklearn_variance_threshold_support": sklearn_variance_support},
        "correlation": correlation,
        "multicollinearity": multicollinearity,
        "redundancy": redundancy,
        "cohort_composition": cohort_composition,
        "sample_summary": sample_summary,
        "dimensionality": dimensionality,
        "effective_sample_size": effective_sample_size,
        "warnings": notices,
        "limitations": [
            "All statistics are descriptive or heuristic; no biological, clinical, or causal significance is inferred",
            "Missing-data mechanisms, outlier validity, and sampling independence cannot be established from the table alone",
            "Pairwise-complete correlations and VIF may use different subsets of rows",
            "Effective sample-size diagnostics do not guarantee adequate power",
        ],
        "interpretation": NO_BIOLOGICAL_INTERPRETATION,
    }
    report = json_safe(report)
    assert_json_serializable(report)
    return report


__all__ = ["characterize_dataset"]
