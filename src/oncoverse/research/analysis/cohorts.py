from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from ...core.exceptions import DataValidationError
from ...data.validation import validate_dataset
from ._utils import (
    MISSING_LABEL,
    NO_BIOLOGICAL_INTERPRETATION,
    Partition,
    as_frame,
    count_values,
    infer_roles,
    json_safe,
    label_key,
    numeric_matrix,
    numeric_summary,
    resolve_column,
    resolve_columns,
    resolve_partitions,
    warning,
)


def _target_composition(frame: pd.DataFrame, target: Any | None) -> dict[str, Any]:
    if target is None:
        return {"available": False, "status": "not_requested"}
    if target not in frame.columns:
        return {"available": False, "status": "missing_column"}
    counts = count_values(frame[target], dropna=False)
    observed = frame[target].dropna()
    return {
        "available": True,
        "status": "ok",
        "counts": counts,
        "n_missing": int(frame[target].isna().sum()),
        "n_classes": int(observed.nunique()),
    }


def summarize_cohorts(
    data: Any,
    *,
    target: Any | None = None,
    group_columns: Sequence[Any] | str | None = None,
    max_groups: int = 100,
    max_group_features: int = 20,
) -> dict[str, Any]:
    """Summarize cohort/group composition, missingness, targets, and repeated samples."""
    frame = as_frame(data)
    target_column = None if target is None else resolve_column(frame, target, name="target")
    roles = infer_roles(frame, target=target_column)
    if isinstance(group_columns, str):
        requested_groups = [group_columns]
    elif group_columns is None:
        requested_groups = list(roles["group"])
    else:
        requested_groups = list(group_columns)
    groups = resolve_columns(frame, requested_groups, name="group_columns")
    numeric_features = [column for column in roles["feature"] if pd.api.types.is_numeric_dtype(frame[column])]
    numeric_features = numeric_features[: max(0, int(max_group_features))]
    entity_roles = ("patient", "sample", "session")
    notices: list[dict[str, Any]] = []
    if not groups:
        notices.append(warning("no_group_columns", "No patient, sample, session, cohort, site, batch, or source columns were identified"))
    if target_column is not None and frame[target_column].isna().any():
        notices.append(warning("missing_target", "Target values are missing; target compositions include a missing category"))

    group_reports: list[dict[str, Any]] = []
    for column in groups:
        group_frame = frame.copy()
        group_frame["__group_value__"] = frame[column].map(label_key)
        ordered_values = list(group_frame["__group_value__"].value_counts(dropna=False).index)
        truncated = len(ordered_values) > max_groups
        entity_counts: dict[str, int | None] = {}
        for role in entity_roles:
            candidates = [item for item in roles[role] if item != column]
            entity_counts[role] = int(frame[candidates[0]].nunique(dropna=True)) if candidates else None
        records: list[dict[str, Any]] = []
        for value in ordered_values[: max(0, int(max_groups))]:
            subset = group_frame.loc[group_frame["__group_value__"] == value]
            item: dict[str, Any] = {
                "value": value,
                "n_samples": int(len(subset)),
                "fraction": float(len(subset) / len(frame)) if len(frame) else None,
                "missing_cells": int(subset.isna().sum().sum()),
                "missing_fraction": float(subset.isna().sum().sum() / subset.size) if subset.size else None,
                "target": _target_composition(subset, target_column),
                "unique_entities": {
                    role: (int(subset[candidate].nunique(dropna=True)) if candidate in subset else None)
                    for role, candidate in {
                        role: next((item for item in roles[role] if item != column), None)
                        for role in entity_roles
                    }.items()
                },
            }
            if numeric_features:
                values = numeric_matrix(subset, numeric_features)
                item["numeric_features"] = {
                    str(feature): {
                        "n": int(values[feature].notna().sum()),
                        "mean": numeric_summary(values[feature])["mean"],
                        "median": numeric_summary(values[feature])["median"],
                        "std": numeric_summary(values[feature])["std"],
                    }
                    for feature in numeric_features
                }
            records.append(item)
        report = {
            "column": str(column),
            "roles": [role for role, columns in roles.items() if column in columns],
            "n_groups": int(frame[column].nunique(dropna=True)),
            "n_missing_group_ids": int(frame[column].isna().sum()),
            "unique_entities_in_dataset": entity_counts,
            "groups": records,
            "truncated": truncated,
            "omitted_groups": max(0, len(ordered_values) - len(records)),
            "target": _target_composition(frame, target_column),
        }
        group_reports.append(report)
        if frame[column].isna().any():
            notices.append(warning(
                "missing_group_id", f"Grouping column '{column}' has missing identifiers",
                evidence={"column": str(column), "n_missing": int(frame[column].isna().sum())},
            ))
        if truncated:
            notices.append(warning(
                "group_list_truncated", f"Group listing for '{column}' was truncated",
                evidence={"column": str(column), "n_groups": report["n_groups"], "max_groups": int(max_groups)},
            ))

    entity_summaries: list[dict[str, Any]] = []
    for role in entity_roles:
        columns = [column for column in roles[role] if column in groups]
        if not columns:
            continue
        column = columns[0]
        entity_frame = frame.assign(__entity__=frame[column].map(label_key))
        sizes = entity_frame.groupby("__entity__", dropna=False).size()
        target_counts: list[int] = []
        if target_column is not None:
            target_counts = [
                int(subset[target_column].nunique(dropna=True))
                for _, subset in entity_frame.groupby("__entity__", dropna=False)
            ]
        entity_summaries.append({
            "role": role,
            "column": str(column),
            "n_entities": int(frame[column].nunique(dropna=True)),
            "n_missing_entity_ids": int(frame[column].isna().sum()),
            "samples_per_entity": numeric_summary(sizes),
            "repeated_entities": int((sizes > 1).sum()),
            "target_unique_values_per_entity": most_common_dict(target_counts),
            "target_inconsistent_entities": int(sum(count > 1 for count in target_counts)),
        })

    validation = validate_dataset(frame, target=None if target_column is None else str(target_column), min_samples=1).to_dict()
    return json_safe({
        "schema_version": 1,
        "analysis_type": "cohort_group_analysis",
        "n_samples": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "target": None if target_column is None else str(target_column),
        "column_roles": {role: [str(column) for column in columns] for role, columns in roles.items()},
        "group_columns": [str(column) for column in groups],
        "groups": group_reports,
        "entity_summaries": entity_summaries,
        "validation": validation,
        "warnings": notices,
        "interpretation": NO_BIOLOGICAL_INTERPRETATION,
    })


def most_common_dict(values: Sequence[Any], limit: int = 20) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return [
        {"value": key, "count": count, "fraction": float(count / len(values)) if values else None}
        for key, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def _partition_summary(partition: Partition, target: Any | None, group_columns: Sequence[Any]) -> dict[str, Any]:
    frame = partition.frame
    missing = frame.isna()
    return {
        "n_samples": int(len(frame)),
        "n_columns": int(frame.shape[1]),
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_cells": int(missing.sum().sum()),
        "missing_fraction": float(missing.sum().sum() / frame.size) if frame.size else None,
        "rows_with_missing": int(missing.any(axis=1).sum()),
        "columns_with_missing": int(missing.any(axis=0).sum()),
        "target": _target_composition(frame, target),
        "group_counts": {
            str(column): {
                "n_groups": int(frame[column].nunique(dropna=True)),
                "n_missing": int(frame[column].isna().sum()),
                "counts": count_values(frame[column], dropna=False),
            }
            for column in group_columns if column in frame.columns
        },
        "numeric_summary": {
            str(column): numeric_summary(numeric_matrix(frame, [column])[column])
            for column in frame.columns
            if pd.api.types.is_numeric_dtype(frame[column]) and column != target
        },
    }


def _categorical_difference(left: pd.Series, right: pd.Series) -> dict[str, Any]:
    left_counts = left.map(label_key).value_counts(dropna=False)
    right_counts = right.map(label_key).value_counts(dropna=False)
    labels = sorted(set(left_counts.index) | set(right_counts.index), key=str)
    left_total = int(left_counts.sum())
    right_total = int(right_counts.sum())
    rows: list[dict[str, Any]] = []
    total_variation = 0.0
    for label in labels:
        left_count = int(left_counts.get(label, 0))
        right_count = int(right_counts.get(label, 0))
        left_fraction = left_count / left_total if left_total else None
        right_fraction = right_count / right_total if right_total else None
        if left_fraction is not None and right_fraction is not None:
            total_variation += 0.5 * abs(left_fraction - right_fraction)
        rows.append({
            "value": label,
            "left_count": left_count,
            "right_count": right_count,
            "left_proportion": left_fraction,
            "right_proportion": right_fraction,
            "proportion_difference": None if left_fraction is None or right_fraction is None else right_fraction - left_fraction,
        })
    return {
        "total_variation_distance": float(total_variation),
        "left_n": left_total,
        "right_n": right_total,
        "left_only": [label for label in labels if left_counts.get(label, 0) and not right_counts.get(label, 0)],
        "right_only": [label for label in labels if right_counts.get(label, 0) and not left_counts.get(label, 0)],
        "counts": rows,
    }


def _numeric_difference(left: pd.Series, right: pd.Series) -> dict[str, Any]:
    left_values = pd.to_numeric(left, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    right_values = pd.to_numeric(right, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    left_summary = numeric_summary(left_values)
    right_summary = numeric_summary(right_values)
    smd = None
    if len(left_values) > 1 and len(right_values) > 1:
        pooled_variance = (np.var(left_values, ddof=1) + np.var(right_values, ddof=1)) / 2.0
        if pooled_variance > 0:
            smd = float((np.mean(right_values) - np.mean(left_values)) / np.sqrt(pooled_variance))
    distance = None
    if len(left_values) and len(right_values):
        distance = float(wasserstein_distance(left_values, right_values))
    return {
        "left_n": int(len(left_values)),
        "right_n": int(len(right_values)),
        "left": left_summary,
        "right": right_summary,
        "mean_difference": (
            float(np.mean(right_values) - np.mean(left_values)) if len(left_values) and len(right_values) else None
        ),
        "standardized_mean_difference": smd,
        "absolute_standardized_mean_difference": None if smd is None else abs(smd),
        "wasserstein_distance": distance,
        "missing_fraction_difference": float(right.isna().mean() - left.isna().mean()),
    }


def compare_partitions(
    data: Any | None = None,
    *,
    partitions: Mapping[str, Any] | None = None,
    train: Any | None = None,
    validation: Any | None = None,
    test: Any | None = None,
    train_indices: Any | None = None,
    validation_indices: Any | None = None,
    test_indices: Any | None = None,
    target: Any | None = None,
    feature_columns: Sequence[Any] | None = None,
    group_columns: Sequence[Any] | str | None = None,
    max_features: int = 100,
    smd_warning_threshold: float = 0.1,
    categorical_warning_threshold: float = 0.2,
) -> dict[str, Any]:
    """Compare descriptive train/validation/test distributions without significance claims."""
    resolved = resolve_partitions(
        data=data, partitions=partitions, train=train, validation=validation, test=test,
        train_indices=train_indices, validation_indices=validation_indices, test_indices=test_indices,
    )
    if len(resolved) < 2:
        raise DataValidationError("Partition comparison requires at least two partitions")
    reference = next(iter(resolved.values()))
    target_column = None
    if target is not None:
        target_column = resolve_column(reference.frame, target, name="target")
        for partition in resolved.values():
            if target_column not in partition.frame.columns:
                raise DataValidationError(f"Target '{target_column}' is missing from partition '{partition.name}'")
    roles = infer_roles(reference.frame, target=target_column)
    if isinstance(group_columns, str):
        requested_groups = [group_columns]
    elif group_columns is None:
        requested_groups = list(roles["group"])
    else:
        requested_groups = list(group_columns)
    groups = resolve_columns(reference.frame, requested_groups, name="group_columns")
    for partition in resolved.values():
        missing_groups = [column for column in groups if column not in partition.frame.columns]
        if missing_groups:
            raise DataValidationError(f"Group columns missing from partition '{partition.name}': {missing_groups}")

    common = set(reference.frame.columns)
    for partition in resolved.values():
        common &= set(partition.frame.columns)
    if feature_columns is not None:
        requested_features = resolve_columns(reference.frame, feature_columns, name="feature_columns", allow_empty=False)
    else:
        requested_features = [column for column in roles["feature"] if column in common]
    common_features = [column for column in requested_features if column in common]
    numeric_features = [
        column for column in common_features
        if all(pd.api.types.is_numeric_dtype(partition.frame[column]) for partition in resolved.values())
    ][: max(0, int(max_features))]
    categorical_features = [column for column in common_features if column not in numeric_features]
    notices: list[dict[str, Any]] = []
    if len(common_features) < len(requested_features):
        notices.append(warning("features_omitted", "Some requested features are absent from at least one partition and were omitted"))
    if len(numeric_features) < max(0, int(max_features)):
        numeric_truncated = len([column for column in common_features if all(pd.api.types.is_numeric_dtype(p.frame[column]) for p in resolved.values())]) > len(numeric_features)
        if numeric_truncated:
            notices.append(warning("numeric_features_truncated", "Numeric feature comparison was truncated", evidence={"max_features": int(max_features)}))

    pairwise: dict[str, Any] = {}
    names = list(resolved)
    reference_name = "train" if "train" in resolved else names[0]
    for name in names:
        if name == reference_name:
            continue
        left = resolved[reference_name]
        right = resolved[name]
        numeric_results: dict[str, Any] = {}
        categorical_results: dict[str, Any] = {}
        for column in numeric_features:
            result = _numeric_difference(left.frame[column], right.frame[column])
            numeric_results[str(column)] = result
            smd = result["absolute_standardized_mean_difference"]
            if smd is not None and smd >= smd_warning_threshold:
                notices.append(warning(
                    "numeric_partition_difference", f"Feature '{column}' has a descriptive standardized partition difference",
                    evidence={"partitions": [reference_name, name], "column": str(column), "absolute_smd": smd, "threshold": float(smd_warning_threshold)},
                ))
        for column in categorical_features:
            result = _categorical_difference(left.frame[column], right.frame[column])
            categorical_results[str(column)] = result
            if result["total_variation_distance"] >= categorical_warning_threshold:
                notices.append(warning(
                    "categorical_partition_difference", f"Feature '{column}' has a descriptive categorical partition difference",
                    evidence={"partitions": [reference_name, name], "column": str(column), "total_variation": result["total_variation_distance"]},
                ))
        group_results = {
            str(column): _categorical_difference(left.frame[column], right.frame[column])
            for column in groups
        }
        target_result = None
        if target_column is not None:
            target_result = _categorical_difference(left.frame[target_column], right.frame[target_column])
            if target_result["total_variation_distance"] >= categorical_warning_threshold:
                notices.append(warning(
                    "target_partition_difference", "Target composition differs descriptively between partitions",
                    evidence={"partitions": [reference_name, name], "total_variation": target_result["total_variation_distance"]},
                ))
        missingness = {
            str(column): {
                "left_fraction": float(left.frame[column].isna().mean()) if len(left.frame) else None,
                "right_fraction": float(right.frame[column].isna().mean()) if len(right.frame) else None,
            }
            for column in sorted(common, key=str)
        }
        pairwise[f"{reference_name}_vs_{name}"] = {
            "reference": reference_name,
            "comparison": name,
            "numeric_features": numeric_results,
            "categorical_features": categorical_results,
            "group_composition": group_results,
            "target_composition": target_result,
            "missingness": missingness,
            "largest_numeric_differences": sorted(
                [
                    {"column": column, "absolute_smd": result["absolute_standardized_mean_difference"], "wasserstein_distance": result["wasserstein_distance"]}
                    for column, result in numeric_results.items()
                    if result["absolute_standardized_mean_difference"] is not None
                ],
                key=lambda item: item["absolute_smd"], reverse=True,
            )[:20],
        }

    return json_safe({
        "schema_version": 1,
        "analysis_type": "partition_comparison",
        "reference_partition": reference_name,
        "partitions": {
            name: _partition_summary(partition, target_column, groups)
            for name, partition in resolved.items()
        },
        "feature_columns": [str(column) for column in common_features],
        "numeric_features": [str(column) for column in numeric_features],
        "categorical_features": [str(column) for column in categorical_features],
        "group_columns": [str(column) for column in groups],
        "pairwise": pairwise,
        "warnings": notices,
        "methods": {
            "numeric": ["mean/median/quantile summaries", "standardized mean difference", "Wasserstein distance"],
            "categorical": ["category counts/proportions", "total variation distance"],
            "inference": "No hypothesis tests or biological significance claims are made",
        },
        "interpretation": NO_BIOLOGICAL_INTERPRETATION,
    })


__all__ = ["compare_partitions", "summarize_cohorts"]
