from __future__ import annotations

from numbers import Integral
from typing import Any, Callable

import numpy as np

from ..core.exceptions import ExplainabilityError
from .base import BaseExplainer, _feature_names, _to_numpy, _unwrap_model
from .explanations import Explanation


def _numeric_vector(values: Any, *, name: str) -> np.ndarray:
    if hasattr(values, "toarray"):
        values = values.toarray()
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError(f"{name} must be a regular numeric array") from exc
    if np.iscomplexobj(array):
        raise ExplainabilityError(f"{name} must contain real numeric values")
    try:
        array = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError(f"{name} must contain numeric values") from exc
    if array.ndim != 1 or array.size == 0:
        raise ExplainabilityError(f"{name} must be a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise ExplainabilityError(f"{name} must contain only finite values")
    return array


def _infer_names(model: Any, candidate: Any, X: Any, count: int) -> list[str] | None:
    for source in (model, candidate):
        names = getattr(source, "feature_names_in_", None)
        if names is not None:
            return _feature_names(names, expected=count)
    columns = getattr(X, "columns", None)
    if columns is not None:
        return _feature_names(columns, expected=count)
    return None


def _tabular_shape(X: Any) -> tuple[int, int]:
    values = _to_numpy(X)
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError("X must be a rectangular tabular array") from exc
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ExplainabilityError(f"X must be two-dimensional tabular data; received shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ExplainabilityError("X must contain at least one sample and one feature")
    return int(array.shape[0]), int(array.shape[1])


class TreeFeatureImportance(BaseExplainer):
    """Expose a fitted tree estimator's native impurity-based importances."""

    modality = "tabular"

    def __init__(self, model: Any = None):
        self.model = model

    def check_compatibility(self, model: Any, modality: str | None = None) -> bool:
        candidate = _unwrap_model(model)
        super().check_compatibility(candidate, modality)
        importances = getattr(candidate, "feature_importances_", None)
        if importances is None:
            raise ExplainabilityError(
                f"{type(candidate).__name__} is not a compatible fitted tree estimator; "
                "a feature_importances_ attribute is required"
            )
        _numeric_vector(importances, name="feature_importances_")
        return True

    def explain(
        self,
        model: Any = None,
        X: Any = None,
        y: Any = None,
        *,
        feature_names: list[str] | np.ndarray | None = None,
    ) -> Explanation:
        """Return native tree importances; X is optional and used only for validation."""
        supplied_model = self.model if model is None else model
        candidate = self._resolve_model(supplied_model)
        self.check_compatibility(candidate)
        values = _numeric_vector(getattr(candidate, "feature_importances_"), name="feature_importances_")
        count = int(values.size)
        fitted_count = getattr(candidate, "n_features_in_", count)
        if int(fitted_count) != count:
            raise ExplainabilityError("The estimator's feature_importances_ shape is incompatible with n_features_in_")
        if X is not None:
            _, input_count = _tabular_shape(X)
            if input_count != count:
                raise ExplainabilityError(
                    f"X has {input_count} features but the fitted tree expects {count}"
                )
        names = (
            _feature_names(feature_names, expected=count)
            if feature_names is not None
            else _infer_names(supplied_model, candidate, X, count)
        )
        return Explanation(
            values=np.array(values, copy=True),
            feature_names=names,
            kind="tree_feature_importance",
            metadata={
                "method": "impurity_based_feature_importance",
                "source": "feature_importances_",
                "model_type": type(candidate).__name__,
                "n_features": count,
            },
        )


class CoefficientFeatureImportance(BaseExplainer):
    """Expose coefficient magnitudes, averaging outputs for multi-output models."""

    modality = "tabular"

    def __init__(self, model: Any = None):
        self.model = model

    def check_compatibility(self, model: Any, modality: str | None = None) -> bool:
        candidate = _unwrap_model(model)
        super().check_compatibility(candidate, modality)
        coefficients = getattr(candidate, "coef_", None)
        if coefficients is None:
            raise ExplainabilityError(
                f"{type(candidate).__name__} is not a compatible fitted linear estimator; "
                "a coef_ attribute is required"
            )
        if hasattr(coefficients, "toarray"):
            coefficients = coefficients.toarray()
        try:
            array = np.asarray(coefficients)
        except (TypeError, ValueError) as exc:
            raise ExplainabilityError("coef_ must be a regular numeric array") from exc
        if array.ndim not in (1, 2) or array.size == 0 or np.iscomplexobj(array):
            raise ExplainabilityError("coef_ must be a non-empty real one- or two-dimensional array")
        return True

    def explain(
        self,
        model: Any = None,
        X: Any = None,
        y: Any = None,
        *,
        feature_names: list[str] | np.ndarray | None = None,
    ) -> Explanation:
        """Return absolute coefficients, averaged across outputs when necessary."""
        supplied_model = self.model if model is None else model
        candidate = self._resolve_model(supplied_model)
        self.check_compatibility(candidate)
        coefficients = getattr(candidate, "coef_")
        if hasattr(coefficients, "toarray"):
            coefficients = coefficients.toarray()
        try:
            array = np.asarray(coefficients, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ExplainabilityError("coef_ must contain numeric values") from exc
        if not np.isfinite(array).all():
            raise ExplainabilityError("coef_ must contain only finite values")
        coefficient_shape = tuple(int(size) for size in array.shape)
        if array.ndim == 1:
            values = np.abs(array)
            aggregation = "absolute"
            n_outputs = 1
        else:
            values = np.mean(np.abs(array), axis=0)
            aggregation = "mean_absolute_across_outputs"
            n_outputs = int(array.shape[0])
        count = int(values.size)
        fitted_count = getattr(candidate, "n_features_in_", count)
        if int(fitted_count) != count:
            raise ExplainabilityError("The estimator's coef_ shape is incompatible with n_features_in_")
        if X is not None:
            _, input_count = _tabular_shape(X)
            if input_count != count:
                raise ExplainabilityError(
                    f"X has {input_count} features but the fitted linear estimator expects {count}"
                )
        names = (
            _feature_names(feature_names, expected=count)
            if feature_names is not None
            else _infer_names(supplied_model, candidate, X, count)
        )
        classes = getattr(candidate, "classes_", None)
        metadata: dict[str, Any] = {
            "method": "coefficient_magnitude",
            "source": "coef_",
            "aggregation": aggregation,
            "coefficient_shape": coefficient_shape,
            "n_outputs": n_outputs,
            "model_type": type(candidate).__name__,
            "n_features": count,
            "intercept": getattr(candidate, "intercept_", None),
        }
        if classes is not None:
            metadata["classes"] = np.asarray(classes).tolist()
        return Explanation(
            values=np.array(values, copy=True),
            feature_names=names,
            kind="coefficient_importance",
            metadata=metadata,
        )


class PermutationImportanceExplainer(BaseExplainer):
    """Compute held-out permutation importance with scikit-learn.

    X and y must be validation data drawn only from the training partition. The
    method cannot verify data provenance; passing the final test set would leak
    evaluation information into model interpretation.
    """

    modality = "tabular"

    def __init__(
        self,
        *,
        scoring: str | Callable[..., Any] | None = None,
        n_jobs: int | None = None,
    ):
        if scoring is not None and not isinstance(scoring, str) and not callable(scoring):
            raise ValueError("scoring must be a scorer name, callable, or None")
        if not isinstance(scoring, str) or scoring.strip():
            self.scoring = scoring
        else:
            raise ValueError("scoring must not be an empty string")
        self.n_jobs = n_jobs

    def check_compatibility(self, model: Any, modality: str | None = None) -> bool:
        candidate = _unwrap_model(model)
        super().check_compatibility(candidate, modality)
        if not callable(getattr(candidate, "predict", None)):
            raise ExplainabilityError(
                f"Permutation importance requires a fitted estimator with predict(); "
                f"got {type(candidate).__name__}"
            )
        return True

    def explain(
        self,
        model: Any,
        X: Any,
        y: Any = None,
        *,
        feature_names: list[str] | np.ndarray | None = None,
        n_repeats: int = 10,
        random_state: int | np.random.RandomState | None = 42,
    ) -> Explanation:
        """Return mean decrease in the selected validation score for each feature."""
        candidate = self._resolve_model(model)
        self.check_compatibility(candidate)
        if y is None:
            raise ExplainabilityError("Permutation importance requires validation targets y")
        if isinstance(n_repeats, (bool, np.bool_)) or not isinstance(n_repeats, Integral) or n_repeats < 1:
            raise ValueError("n_repeats must be a positive integer")
        if isinstance(random_state, (bool, np.bool_)):
            raise ValueError("random_state must be a non-negative integer, RandomState, or None")
        if isinstance(random_state, Integral):
            random_state = int(random_state)
            if not 0 <= random_state <= 2**32 - 1:
                raise ValueError("random_state must be between 0 and 2**32 - 1")
        elif random_state is not None and not isinstance(random_state, np.random.RandomState):
            raise ValueError("random_state must be a non-negative integer, RandomState, or None")

        values = _to_numpy(X)
        if hasattr(values, "toarray"):
            # Permutation importance supports sparse matrices directly.
            if values.ndim != 2:
                raise ExplainabilityError("X must be two-dimensional tabular data")
            count = int(values.shape[1])
            sample_count = int(values.shape[0])
        else:
            try:
                array = np.asarray(values)
            except (TypeError, ValueError) as exc:
                raise ExplainabilityError("X must be a rectangular tabular array") from exc
            if array.ndim != 2:
                raise ExplainabilityError(f"X must be two-dimensional tabular data; received shape {array.shape}")
            if np.iscomplexobj(array):
                raise ExplainabilityError("X must contain real numeric values")
            values = array
            sample_count, count = (int(size) for size in array.shape)
        if sample_count == 0 or count == 0:
            raise ExplainabilityError("X must contain at least one sample and one feature")
        targets = _to_numpy(y)
        try:
            targets = np.asarray(targets)
        except (TypeError, ValueError) as exc:
            raise ExplainabilityError("y must be a regular one- or two-dimensional array") from exc
        if targets.ndim not in (1, 2) or targets.shape[0] != sample_count:
            raise ExplainabilityError("y must have one or two dimensions and align with X rows")

        try:
            from sklearn.base import is_classifier, is_regressor
            from sklearn.inspection import permutation_importance
            from sklearn.utils.validation import check_is_fitted
        except ImportError as exc:
            raise ExplainabilityError("Permutation importance requires a compatible scikit-learn installation") from exc
        try:
            check_is_fitted(candidate)
        except Exception as exc:
            raise ExplainabilityError(f"{type(candidate).__name__} must be fitted before permutation importance") from exc

        scoring = self.scoring
        if scoring is None:
            if is_classifier(candidate):
                scoring = "accuracy"
            elif is_regressor(candidate):
                scoring = "r2"
        scoring_name = scoring if isinstance(scoring, str) else getattr(scoring, "__name__", "estimator.score")
        try:
            result = permutation_importance(
                candidate,
                values,
                targets,
                scoring=scoring,
                n_repeats=int(n_repeats),
                random_state=random_state,
                n_jobs=self.n_jobs,
            )
        except Exception as exc:
            raise ExplainabilityError(
                f"Could not compute permutation importance with scoring {scoring_name!r}: {exc}"
            ) from exc
        means = np.asarray(result.importances_mean, dtype=np.float64)
        deviations = np.asarray(result.importances_std, dtype=np.float64)
        if means.shape != (count,) or not np.isfinite(means).all() or not np.isfinite(deviations).all():
            raise ExplainabilityError("scikit-learn returned invalid permutation importance values")
        names = (
            _feature_names(feature_names, expected=count)
            if feature_names is not None
            else _infer_names(model, candidate, X, count)
        )
        return Explanation(
            values=means,
            feature_names=names,
            kind="permutation_importance",
            metadata={
                "method": "permutation_importance",
                "scoring": scoring_name,
                "n_repeats": int(n_repeats),
                "random_state": None if random_state is None else (
                    int(random_state) if isinstance(random_state, Integral) else "RandomState instance"
                ),
                "importances_std": deviations,
                "validation_requirement": "use only validation data from the training partition",
                "model_type": type(candidate).__name__,
                "n_validation_samples": sample_count,
                "n_features": count,
            },
        )


def create_explainer(name: str, **kwargs: Any) -> BaseExplainer:
    """Create one of the public explanation methods."""
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    key = name.strip().lower().replace("-", "_")
    if key == "feature_importance":
        return TreeFeatureImportance(**kwargs)
    if key == "permutation_importance":
        return PermutationImportanceExplainer(**kwargs)
    if key == "shap":
        from .shap_analysis import ShapExplainer

        return ShapExplainer(**kwargs)
    if key == "captum":
        from .captum_analysis import CaptumExplainer

        return CaptumExplainer(**kwargs)
    if key == "gradcam":
        from .gradcam import GradCAM

        return GradCAM(**kwargs)
    raise ValueError(
        f"Unknown explainer {name!r}; choose from feature_importance, "
        "permutation_importance, shap, captum, or gradcam"
    )


__all__ = [
    "CoefficientFeatureImportance",
    "PermutationImportanceExplainer",
    "TreeFeatureImportance",
    "create_explainer",
]
