from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from ...core.exceptions import DataValidationError
from ._utils import Partition, json_safe, row_references

_LEAKAGE_SCOPES = {"all", "full", "global", "entire", "dataset", "before_split", "pre_split", "pretrain", "train_val_test", "train_validation_test"}
_TRAIN_SCOPES = {"train", "training", "train_only", "training_only"}
_EVAL_SCOPES = {"val", "validation", "valid", "test", "testing", "evaluation", "holdout"}


def _event(
    code: str,
    *,
    potential_severity: str,
    status: str,
    message: str,
    evidence: Mapping[str, Any] | None = None,
    remediation: str = "Fit every learned step inside each training fold and transform validation/test data without refitting.",
    affected_columns: Sequence[Any] | None = None,
    affected_rows: Sequence[int] | None = None,
    affected_groups: Sequence[Any] | None = None,
) -> dict[str, Any]:
    return {
        "code": code,
        "potential_severity": potential_severity,
        "status": status,
        "message": message,
        "evidence": json_safe(dict(evidence or {})),
        "remediation": remediation,
        "affected_columns": [str(column) for column in (affected_columns or [])],
        "affected_rows": [int(row) for row in (affected_rows or [])],
        "affected_groups": [str(group) for group in (affected_groups or [])],
    }


def metadata_steps(metadata: Any) -> list[dict[str, Any]]:
    """Normalize common metadata shapes into named step mappings."""
    if metadata is None:
        return []
    if isinstance(metadata, Mapping):
        if "steps" in metadata:
            steps = metadata["steps"]
            if isinstance(steps, Mapping):
                return [{"name": str(name), **dict(value)} for name, value in steps.items() if isinstance(value, Mapping)]
            if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes, bytearray)):
                return [dict(step) for step in steps if isinstance(step, Mapping)]
            raise DataValidationError("metadata.steps must be a mapping or sequence of mappings")
        step_keys = {"name", "transformer", "kind", "type", "fit_on", "fitted_on", "fit_partition", "fit_scope", "fit_indices", "fit_data", "learned", "stateless", "training_only", "n_samples_seen", "n_samples_seen_"}
        if set(metadata) & step_keys:
            return [dict(metadata)]
        return [{"name": str(name), **dict(value)} for name, value in metadata.items() if isinstance(value, Mapping)]
    if isinstance(metadata, Sequence) and not isinstance(metadata, (str, bytes, bytearray)):
        steps = []
        for index, step in enumerate(metadata):
            if not isinstance(step, Mapping):
                raise DataValidationError("Every preprocessing metadata step must be a mapping")
            item = dict(step)
            item.setdefault("name", f"step_{index}")
            steps.append(item)
        return steps
    raise DataValidationError("Metadata must be a mapping or a sequence of step mappings")


def _scope_values(step: Mapping[str, Any]) -> tuple[list[str], bool]:
    value = next((step[key] for key in ("fit_on", "fitted_on", "fit_partition", "fit_scope", "scope", "fit_data") if key in step), None)
    if value is None:
        return [], False
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = list(value)
    else:
        values = [value]
    normalized = [str(item).strip().lower().replace("-", "_").replace(" ", "_") for item in values]
    return normalized, True


def _metadata_fit_events(
    steps: Sequence[Mapping[str, Any]],
    partitions: Mapping[str, Partition],
    *,
    category: str,
    train_name: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    events: list[dict[str, Any]] = []
    confirmed: list[str] = []
    train = partitions.get(train_name)
    for step in steps:
        name = str(step.get("name", step.get("transformer", step.get("kind", "step"))))
        learned = bool(step.get("learned", not bool(step.get("stateless", False))))
        if not learned or step.get("stateless") is True:
            confirmed.append(name)
            continue
        scopes, has_scope = _scope_values(step)
        unsafe_scope = any(scope in _LEAKAGE_SCOPES or scope in _EVAL_SCOPES for scope in scopes)
        safe_scope = bool(scopes) and all(scope in _TRAIN_SCOPES for scope in scopes)
        if unsafe_scope:
            events.append(_event(
                f"{category}_fit_outside_training", potential_severity="error", status="fail",
                message=f"{category.capitalize()} step '{name}' declares a fit scope outside training only",
                evidence={"step": name, "fit_scope": scopes},
            ))
        elif safe_scope:
            confirmed.append(name)
        elif has_scope:
            events.append(_event(
                f"{category}_fit_scope_unrecognized", potential_severity="warning", status="unknown",
                message=f"{category.capitalize()} step '{name}' has an unrecognized fit scope",
                evidence={"step": name, "fit_scope": scopes},
            ))
        if step.get("training_only") is False:
            events.append(_event(
                f"{category}_not_training_only", potential_severity="error", status="fail",
                message=f"{category.capitalize()} step '{name}' explicitly declares training_only=False",
                evidence={"step": name},
            ))
        fit_indices = step.get("fit_indices", step.get("fit_row_indices"))
        if fit_indices is not None:
            try:
                indices = np.asarray(fit_indices, dtype=int)
            except (TypeError, ValueError):
                events.append(_event(
                    f"{category}_fit_indices_invalid", potential_severity="warning", status="unknown",
                    message=f"{category.capitalize()} step '{name}' has non-integer fit indices",
                    evidence={"step": name},
                ))
                indices = None
            if indices is not None:
                if indices.ndim != 1:
                    events.append(_event(
                        f"{category}_fit_indices_invalid", potential_severity="warning", status="unknown",
                        message=f"{category.capitalize()} step '{name}' fit indices must be one-dimensional",
                        evidence={"step": name},
                    ))
                elif train is None:
                    events.append(_event(
                        f"{category}_fit_indices_unverifiable", potential_severity="info", status="unknown",
                        message=f"{category.capitalize()} step '{name}' has fit indices but no training partition indices",
                        evidence={"step": name, "n_fit_indices": int(len(indices))},
                    ))
                elif train.indices is None:
                    events.append(_event(
                        f"{category}_fit_indices_unverifiable", potential_severity="info", status="unknown",
                        message=f"{category.capitalize()} step '{name}' fit indices cannot be mapped to explicit frame partitions",
                        evidence={"step": name, "n_fit_indices": int(len(indices))},
                    ))
                else:
                    outside = sorted(set(indices.tolist()) - set(train.indices.tolist()))
                    if outside:
                        events.append(_event(
                            f"{category}_fit_indices_outside_training", potential_severity="error", status="fail",
                            message=f"{category.capitalize()} step '{name}' was fit on rows outside training",
                            evidence={"step": name, "n_outside": len(outside), "outside_positions": outside[:20]},
                            affected_rows=outside[:20],
                        ))
                    else:
                        confirmed.append(name)
        count = step.get("n_samples_seen", step.get("n_samples_seen_"))
        if count is not None and train is not None:
            try:
                numeric_count = float(np.asarray(count).reshape(-1)[0])
            except (TypeError, ValueError, IndexError):
                numeric_count = None
            if numeric_count is not None and numeric_count > len(train.frame):
                events.append(_event(
                    f"{category}_fit_count_exceeds_training", potential_severity="error", status="fail",
                    message=f"{category.capitalize()} step '{name}' reports more fitted samples than training contains",
                    evidence={"step": name, "n_samples_seen": numeric_count, "n_train": int(len(train.frame))},
                ))
            elif numeric_count is not None and numeric_count == len(train.frame) and name not in confirmed:
                events.append(_event(
                    f"{category}_fit_count_only", potential_severity="info", status="unknown",
                    message=f"{category.capitalize()} step '{name}' fit count is consistent with training size but row identity is not inspectable",
                    evidence={"step": name, "n_samples_seen": numeric_count, "n_train": int(len(train.frame))},
                ))
    return events, list(dict.fromkeys(confirmed))


def _feature_values(train: pd.DataFrame, feature_names: Any) -> pd.DataFrame | None:
    names = list(feature_names)
    if not names or not all(name in train.columns for name in names):
        return None
    return train.loc[:, names].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _state_matches(estimator: Any, train: pd.DataFrame) -> tuple[str, dict[str, Any]]:
    """Inspect fitted numeric/category state only when original feature names align."""
    names = getattr(estimator, "feature_names_in_", None)
    if names is None:
        return "unknown", {"reason": "Original feature names are not recorded on the transformer"}
    values = _feature_values(train, names)
    if values is None:
        return "unknown", {"reason": "Recorded feature names do not align with training columns"}
    array = values.to_numpy(dtype=float)
    if isinstance(estimator, StandardScaler):
        expected = np.nanmean(array, axis=0)
        actual = np.asarray(getattr(estimator, "mean_", []))
        matched = actual.shape == expected.shape and np.allclose(actual, expected, rtol=1e-7, atol=1e-9, equal_nan=True)
        return ("verified", {"attribute": "mean_", "matches_training": bool(matched)}) if matched else ("unknown", {"attribute": "mean_", "matches_training": False})
    if isinstance(estimator, SimpleImputer):
        strategy = getattr(estimator, "strategy", None)
        if strategy == "constant":
            expected = np.full(array.shape[1], getattr(estimator, "fill_value", np.nan), dtype=float)
        elif strategy in {"mean", "median"}:
            function = np.nanmean if strategy == "mean" else np.nanmedian
            expected = function(array, axis=0)
        elif strategy == "most_frequent":
            expected = np.asarray([values[column].mode(dropna=True).iloc[0] if not values[column].mode(dropna=True).empty else np.nan for column in values.columns])
        else:
            return "unknown", {"reason": f"Unsupported imputer strategy '{strategy}'"}
        actual = np.asarray(getattr(estimator, "statistics_", []), dtype=float)
        matched = actual.shape == expected.shape and np.allclose(actual, expected, rtol=1e-7, atol=1e-9, equal_nan=True)
        return ("verified", {"attribute": "statistics_", "strategy": strategy, "matches_training": bool(matched)}) if matched else ("unknown", {"attribute": "statistics_", "matches_training": False})
    if isinstance(estimator, MinMaxScaler):
        expected_min = np.nanmin(array, axis=0)
        expected_max = np.nanmax(array, axis=0)
        actual_min = np.asarray(getattr(estimator, "data_min_", []))
        actual_max = np.asarray(getattr(estimator, "data_max_", []))
        matched = actual_min.shape == expected_min.shape and actual_max.shape == expected_max.shape and np.allclose(actual_min, expected_min, equal_nan=True) and np.allclose(actual_max, expected_max, equal_nan=True)
        return ("verified", {"attributes": ["data_min_", "data_max_"], "matches_training": bool(matched)}) if matched else ("unknown", {"attributes": ["data_min_", "data_max_"], "matches_training": False})
    if isinstance(estimator, MaxAbsScaler):
        expected = np.nanmax(np.abs(array), axis=0)
        actual = np.asarray(getattr(estimator, "max_abs_", []))
        matched = actual.shape == expected.shape and np.allclose(actual, expected, equal_nan=True)
        return ("verified", {"attribute": "max_abs_", "matches_training": bool(matched)}) if matched else ("unknown", {"attribute": "max_abs_", "matches_training": False})
    if isinstance(estimator, RobustScaler):
        expected = np.nanmedian(array, axis=0)
        actual = np.asarray(getattr(estimator, "center_", []))
        matched = actual.shape == expected.shape and np.allclose(actual, expected, equal_nan=True)
        return ("verified", {"attribute": "center_", "matches_training": bool(matched)}) if matched else ("unknown", {"attribute": "center_", "matches_training": False})
    if isinstance(estimator, (OneHotEncoder, OrdinalEncoder)):
        actual_categories = getattr(estimator, "categories_", None)
        if actual_categories is None:
            return "unknown", {"reason": "Encoder categories are unavailable"}
        matched = len(actual_categories) == len(names)
        for position, column in enumerate(names):
            expected_values = np.sort(train[column].dropna().unique())
            actual_values = np.asarray(actual_categories[position])
            try:
                if not np.array_equal(actual_values, expected_values):
                    matched = False
            except (TypeError, ValueError):
                matched = False
        return ("verified", {"attribute": "categories_", "matches_training": matched}) if matched else ("unknown", {"attribute": "categories_", "matches_training": False})
    if estimator.__class__.__name__ == "OutlierClipper":
        expected_lower = np.nanquantile(array, getattr(estimator, "lower_quantile", 0.01), axis=0)
        expected_upper = np.nanquantile(array, getattr(estimator, "upper_quantile", 0.99), axis=0)
        actual_lower = np.asarray(getattr(estimator, "lower_", []))
        actual_upper = np.asarray(getattr(estimator, "upper_", []))
        matched = actual_lower.shape == expected_lower.shape and actual_upper.shape == expected_upper.shape and np.allclose(actual_lower, expected_lower, equal_nan=True) and np.allclose(actual_upper, expected_upper, equal_nan=True)
        return ("verified", {"attributes": ["lower_", "upper_"], "matches_training": bool(matched)}) if matched else ("unknown", {"attributes": ["lower_", "upper_"], "matches_training": False})
    return "unknown", {"reason": f"No supported state comparison for {estimator.__class__.__name__}"}


def _walk_estimators(estimator: Any, prefix: str = "") -> list[tuple[str, Any]]:
    output = [(prefix or estimator.__class__.__name__, estimator)]
    if isinstance(estimator, Pipeline):
        for name, step in estimator.steps:
            output.extend(_walk_estimators(step, f"{prefix}.{name}" if prefix else name))
    elif isinstance(estimator, ColumnTransformer):
        for name, transformer, _ in estimator.transformers_:
            if transformer not in {"drop", "passthrough"}:
                output.extend(_walk_estimators(transformer, f"{prefix}.{name}" if prefix else str(name)))
    elif hasattr(estimator, "transformer"):
        output.extend(_walk_estimators(estimator.transformer, f"{prefix}.transformer" if prefix else "transformer"))
    return output


def _object_events(estimator: Any, partitions: Mapping[str, Partition], train_name: str) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    events: list[dict[str, Any]] = []
    verified: list[str] = []
    unknown: list[str] = []
    train = partitions.get(train_name)
    if train is None:
        return events, verified, unknown
    for path, item in _walk_estimators(estimator):
        count = getattr(item, "n_samples_seen_", None)
        if count is not None:
            try:
                numeric_count = float(np.asarray(count).reshape(-1)[0])
            except (TypeError, ValueError, IndexError):
                numeric_count = None
            if numeric_count is not None and numeric_count > len(train.frame):
                events.append(_event(
                    "preprocessing_fit_count_exceeds_training", potential_severity="error", status="fail",
                    message=f"Transformer '{path}' reports more fitted samples than the training partition contains",
                    evidence={"transformer": path, "n_samples_seen": numeric_count, "n_train": int(len(train.frame))},
                ))
        status, evidence = _state_matches(item, train.frame)
        if status == "verified":
            verified.append(path)
        else:
            unknown.append(path)
    return events, verified, unknown


def _preprocessor_mapping(preprocessors: Any, partitions: Mapping[str, Partition]) -> dict[str, Any]:
    if preprocessors is None:
        return {}
    if isinstance(preprocessors, Mapping) and any(str(key).lower() in partitions for key in preprocessors):
        return {str(key).lower(): value for key, value in preprocessors.items()}
    return {"train": preprocessors}


def audit_preprocessing_fit(
    partitions: Mapping[str, Partition],
    *,
    preprocessing_metadata: Any = None,
    preprocessors: Any = None,
    train_name: str = "train",
) -> dict[str, Any]:
    steps = metadata_steps(preprocessing_metadata)
    events, confirmed = _metadata_fit_events(steps, partitions, category="preprocessing", train_name=train_name)
    objects = _preprocessor_mapping(preprocessors, partitions)
    verified: list[str] = []
    unknown: list[str] = []
    for name, estimator in objects.items():
        object_events, object_verified, object_unknown = _object_events(estimator, partitions, train_name)
        events.extend(object_events)
        verified.extend(f"{name}:{path}" for path in object_verified)
        unknown.extend(f"{name}:{path}" for path in object_unknown)
    if not steps and not objects:
        status = "unknown"
        events.append(_event(
            "preprocessing_fit_unknown", potential_severity="info", status="unknown",
            message="No preprocessing metadata or fitted transformer was supplied; training-only fitting cannot be verified",
            evidence={},
            remediation="Provide fit_partition/fit_indices or a fitted transformer with inspectable training-derived state.",
        ))
    elif events or unknown:
        status = "fail" if any(item["status"] == "fail" for item in events) else "unknown"
    else:
        status = "pass"
    if status != "unknown" and not events:
        events.append(_event(
            "preprocessing_fit_training_only", potential_severity="info", status="pass",
            message="Available evidence is consistent with training-only preprocessing",
            evidence={"confirmed_metadata_steps": confirmed, "verified_transformer_state": verified},
            remediation="Keep learned preprocessing inside each training fold.",
        ))
    return json_safe({
        "status": status,
        "findings": events,
        "summary": {
            "metadata_steps": len(steps),
            "confirmed_metadata_steps": confirmed,
            "verified_transformer_state": verified,
            "unknown_transformer_state": unknown,
            "fitted_objects_supplied": len(objects),
        },
        "limitations": ["Metadata is declarative evidence, not proof of execution", "A fit count alone does not establish row identity", "Only supported fitted attributes with aligned original feature names are compared"],
    })


def audit_feature_selection(
    partitions: Mapping[str, Partition],
    *,
    selection_metadata: Any = None,
    selectors: Any = None,
    preprocessing_metadata: Any = None,
    train_name: str = "train",
) -> dict[str, Any]:
    preprocessing_steps = metadata_steps(preprocessing_metadata)
    embedded = [step for step in preprocessing_steps if any(word in str(step).lower() for word in ("select", "selector"))]
    steps = metadata_steps(selection_metadata) or embedded
    events, confirmed = _metadata_fit_events(steps, partitions, category="feature_selection", train_name=train_name)
    if selectors is not None and not steps:
        events.append(_event(
            "feature_selection_fit_unknown", potential_severity="info", status="unknown",
            message="A fitted selector was supplied without selection-fit metadata; its training-only fit cannot be established from selection support alone",
            remediation="Record selector fit_partition and fold-specific fit_indices, or fit selection inside the training pipeline.",
        ))
    if not steps and selectors is None:
        return json_safe({
            "status": "not_applicable", "findings": [],
            "summary": {"selection_configured": False},
            "limitations": ["No feature-selection metadata or selector was supplied"],
        })
    status = "fail" if any(item["status"] == "fail" for item in events) else ("unknown" if events or selectors is not None and not confirmed else "pass")
    if status == "pass":
        events.append(_event(
            "feature_selection_training_only", potential_severity="info", status="pass",
            message="Feature-selection metadata is consistent with training-only fitting",
            evidence={"confirmed_steps": confirmed},
        ))
    return json_safe({
        "status": status, "findings": events,
        "summary": {"selection_configured": True, "metadata_steps": len(steps), "confirmed_steps": confirmed},
        "limitations": ["Selected feature support does not reveal which rows or targets were used during selection"],
    })


def audit_normalization(
    *,
    preprocessing_metadata: Any = None,
    normalization_metadata: Any = None,
    train_name: str = "train",
) -> dict[str, Any]:
    metadata = normalization_metadata if normalization_metadata is not None else preprocessing_metadata
    steps = metadata_steps(metadata)
    relevant = [
        step for step in steps
        if any(word in str(step).lower() for word in ("normal", "scaler", "scaling", "standard", "minmax", "robust", "zscore"))
    ]
    events: list[dict[str, Any]] = []
    for step in relevant:
        name = str(step.get("name", "normalization"))
        scopes, has_scope = _scope_values(step)
        if any(scope in _LEAKAGE_SCOPES for scope in scopes) or step.get("cross_sample") is True and step.get("training_only") is not True:
            events.append(_event(
                "inappropriate_normalization", potential_severity="error", status="fail",
                message=f"Normalization step '{name}' may use cross-partition or pre-split statistics",
                evidence={"step": name, "fit_scope": scopes, "cross_sample": step.get("cross_sample")},
                remediation="Compute normalization parameters on training data only and reuse them for validation/test data.",
            ))
        elif step.get("axis") == 1 or str(step.get("normalization", "")).lower() in {"per_sample", "row", "rowwise", "l2"}:
            events.append(_event(
                "row_normalization_review", potential_severity="warning", status="warning",
                message=f"Normalization step '{name}' is row/sample-wise; appropriateness depends on the data and model",
                evidence={"step": name, "axis": step.get("axis"), "normalization": step.get("normalization")},
                remediation="Confirm that within-row normalization is intended and does not combine held-out samples.",
            ))
        elif has_scope and all(scope in _TRAIN_SCOPES for scope in scopes):
            events.append(_event(
                "normalization_training_only", potential_severity="info", status="pass",
                message=f"Normalization step '{name}' declares training-only statistics",
                evidence={"step": name, "fit_scope": scopes},
            ))
        else:
            events.append(_event(
                "normalization_fit_unknown", potential_severity="info", status="unknown",
                message=f"Normalization step '{name}' lacks an inspectable training-only fit scope",
                evidence={"step": name},
            ))
    if not relevant:
        return {"status": "not_applicable", "findings": [], "summary": {"normalization_configured": False}, "limitations": ["No normalization step was identified in metadata"]}
    status = "fail" if any(item["status"] == "fail" for item in events) else ("unknown" if any(item["status"] == "unknown" for item in events) else "pass")
    return json_safe({
        "status": status, "findings": events,
        "summary": {"normalization_configured": True, "steps": len(relevant), "training_partition": train_name},
        "limitations": ["Row-wise normalization is flagged for review, not presumed invalid"],
    })


def audit_augmentation(augmentation_metadata: Any) -> dict[str, Any]:
    steps = metadata_steps(augmentation_metadata)
    if not steps:
        return {"status": "not_applicable", "findings": [], "summary": {"augmentation_configured": False}, "limitations": ["No augmentation metadata was supplied"]}
    events: list[dict[str, Any]] = []
    for step in steps:
        name = str(step.get("name", "augmentation"))
        scopes, _ = _scope_values(step)
        applied = step.get("applied_to", step.get("partitions", []))
        if isinstance(applied, str):
            applied = [applied]
        applied = [str(item).lower() for item in applied]
        if step.get("before_split") is True or any(scope in _LEAKAGE_SCOPES for scope in scopes):
            events.append(_event(
                "augmentation_before_split", potential_severity="error", status="fail",
                message=f"Augmentation step '{name}' is configured before splitting or on all data",
                evidence={"step": name, "fit_scope": scopes, "before_split": step.get("before_split")},
                remediation="Split original samples first, then augment only the training fold while keeping groups intact.",
            ))
        elif step.get("copies_training_samples") is True or step.get("train_sample_copies_in_eval") is True:
            events.append(_event(
                "augmentation_cross_partition_copies", potential_severity="error", status="fail",
                message=f"Augmentation step '{name}' may place copies of training samples in evaluation partitions",
                evidence={"step": name, "applied_to": applied},
                remediation="Keep derived training augmentations in training and audit duplicate fingerprints across partitions.",
            ))
        elif any(item in _EVAL_SCOPES for item in applied) and step.get("training_derived") is not False:
            events.append(_event(
                "augmentation_evaluation_review", potential_severity="warning", status="warning",
                message=f"Augmentation step '{name}' is applied to evaluation data; training-derived transforms require review",
                evidence={"step": name, "applied_to": applied},
                remediation="Separate training augmentation from evaluation-time transforms and document the latter explicitly.",
            ))
        elif not scopes and not applied:
            events.append(_event(
                "augmentation_scope_unknown", potential_severity="info", status="unknown",
                message=f"Augmentation step '{name}' has no inspectable partition scope",
                evidence={"step": name},
            ))
        else:
            events.append(_event(
                "augmentation_training_only", potential_severity="info", status="pass",
                message=f"Augmentation step '{name}' declares a training-only scope",
                evidence={"step": name, "fit_scope": scopes, "applied_to": applied},
            ))
    status = "fail" if any(item["status"] == "fail" for item in events) else ("unknown" if any(item["status"] == "unknown" for item in events) else "pass")
    return json_safe({
        "status": status, "findings": events,
        "summary": {"augmentation_configured": True, "steps": len(steps)},
        "limitations": ["Metadata cannot reveal undisclosed augmentations or derived-sample copying"],
    })


__all__ = ["audit_augmentation", "audit_feature_selection", "audit_normalization", "audit_preprocessing_fit", "metadata_steps"]
