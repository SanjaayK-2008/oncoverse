from __future__ import annotations

from contextlib import contextmanager
import importlib
from numbers import Integral
import random
from typing import Any, Iterator

import numpy as np

from ..core.exceptions import ExplainabilityError
from .base import BaseExplainer, _feature_names, _to_numpy, _unwrap_model
from .explanations import Explanation, plot_feature_importance


@contextmanager
def _preserve_random_state() -> Iterator[None]:
    """Prevent SHAP implementations from leaving global RNG state changed."""
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def _load_shap() -> Any:
    try:
        module = importlib.import_module("shap")
    except Exception as exc:
        raise ExplainabilityError(
            "SHAP explanations require a compatible 'shap' installation; "
            f"the module could not be imported: {exc}"
        ) from exc
    return module


def _is_tree_model(model: Any) -> bool:
    module = type(model).__module__.lower()
    if module.startswith(("sklearn.tree", "sklearn.ensemble", "xgboost", "lightgbm", "catboost")):
        return True
    return callable(getattr(model, "get_booster", None))


def _numeric_matrix(
    values: Any,
    *,
    name: str,
    allow_single_sample: bool = False,
) -> np.ndarray:
    raw = _to_numpy(values)
    if hasattr(raw, "toarray"):
        raw = raw.toarray()
    try:
        array = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError(f"{name} must be a rectangular numeric array") from exc
    if np.iscomplexobj(array):
        raise ExplainabilityError(f"{name} must contain real numeric values")
    try:
        array = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError(f"{name} must contain numeric values") from exc
    if allow_single_sample and array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ExplainabilityError(
            f"{name} must be two-dimensional tabular data; received shape {array.shape}"
        )
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ExplainabilityError(f"{name} must contain at least one sample and one feature")
    if not np.isfinite(array).all():
        raise ExplainabilityError(f"{name} must contain only finite values")
    return array


def _prediction_function(model: Any) -> tuple[Any, str]:
    predict_proba = getattr(model, "predict_proba", None)
    if callable(predict_proba):
        try:
            from sklearn.base import is_classifier

            if is_classifier(model):
                return predict_proba, "probability"
        except (ImportError, TypeError, AttributeError):
            pass
    predict = getattr(model, "predict", None)
    if callable(predict):
        return predict, "prediction"
    if callable(model):
        return model, "callable_output"
    raise ExplainabilityError("SHAP requires a callable model or an estimator with predict/predict_proba")


def _sample_background(
    shap: Any,
    values: np.ndarray,
    *,
    limit: int,
    random_state: int | None,
) -> np.ndarray:
    if values.shape[0] <= limit:
        return np.array(values, copy=True)
    seed = 0 if random_state is None else int(random_state)
    try:
        sampled = shap.sample(values, nsamples=limit, random_state=seed)
        return np.asarray(sampled, dtype=np.float64)
    except Exception:
        generator = np.random.RandomState(seed)
        indices = generator.choice(values.shape[0], size=limit, replace=False)
        return np.array(values[indices], copy=True)


def _normalize_shap_values(raw: Any, *, n_samples: int, n_features: int) -> np.ndarray:
    if isinstance(raw, (list, tuple)) and raw:
        arrays = [np.asarray(item) for item in raw]
        if all(item.shape == (n_samples, n_features) for item in arrays):
            raw = np.stack(arrays, axis=-1)
        elif all(item.shape == (n_features,) for item in arrays):
            raw = np.stack(arrays, axis=0)
    try:
        values = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError("SHAP returned an invalid attribution array") from exc
    if np.iscomplexobj(values):
        raise ExplainabilityError("SHAP returned complex attribution values")
    try:
        values = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError("SHAP returned non-numeric attribution values") from exc

    if values.ndim == 1 and values.size == n_features:
        values = values.reshape(1, n_features)
    elif values.ndim == 2 and values.shape != (n_samples, n_features):
        raise ExplainabilityError(
            f"SHAP returned values with shape {values.shape}; expected {(n_samples, n_features)}"
        )
    elif values.ndim == 3:
        if values.shape[:2] == (n_samples, n_features):
            pass
        elif values.shape[1:] == (n_samples, n_features):
            values = np.moveaxis(values, 0, -1)
        elif values.shape[0] == n_samples and values.shape[2] == n_features:
            values = np.moveaxis(values, 1, -1)
        else:
            raise ExplainabilityError(
                f"SHAP returned an unsupported multi-output shape {values.shape}"
            )
    elif values.ndim not in (1, 2):
        raise ExplainabilityError(f"SHAP returned an unsupported attribution shape {values.shape}")
    if values.shape[0] != n_samples or values.shape[1] != n_features:
        raise ExplainabilityError(
            f"SHAP values {values.shape} do not align with X {(n_samples, n_features)}"
        )
    if values.size == 0 or not np.isfinite(values).all():
        raise ExplainabilityError("SHAP returned empty or non-finite attribution values")
    return values


def _normalize_base_values(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    try:
        values = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError("SHAP returned invalid base values") from exc
    if values.ndim > 2 or values.size == 0 or not np.isfinite(values).all():
        raise ExplainabilityError("SHAP base values must be finite and at most two-dimensional")
    return values


def _select_output(
    values: np.ndarray,
    base_values: np.ndarray | None,
    *,
    class_index: int | None,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    if class_index is None:
        return values, base_values
    if isinstance(class_index, (bool, np.bool_)) or not isinstance(class_index, Integral):
        raise ValueError("class_index must be an integer or None")
    index = int(class_index)
    output_count = values.shape[2] if values.ndim == 3 else 1
    if not 0 <= index < output_count:
        raise ValueError(f"class_index {index} is out of range for {output_count} output(s)")
    selected = values[..., index] if values.ndim == 3 else values
    selected_base = base_values
    if base_values is not None:
        if base_values.ndim == 0:
            selected_base = base_values
        elif base_values.ndim == 1 and base_values.size == output_count and output_count > 1:
            selected_base = base_values[index]
        elif base_values.ndim == 2 and base_values.shape[0] == n_samples and base_values.shape[1] == output_count:
            selected_base = base_values[:, index]
    return selected, selected_base


def _global_magnitude(values: np.ndarray) -> np.ndarray:
    if values.ndim == 1:
        return np.abs(values)
    axes = tuple(axis for axis in range(values.ndim) if axis != 1) if values.ndim > 1 else None
    if axes is None:
        return np.abs(values)
    return np.mean(np.abs(values), axis=axes)


class ShapExplainer(BaseExplainer):
    """Lazy SHAP adapter for fitted tabular models.

    Tree models use TreeExplainer. Other models use PermutationExplainer when a
    background is available and KernelExplainer otherwise; in the latter case a
    deterministic sample of X is used as the background and recorded in metadata.
    """

    modality = "tabular"

    def __init__(
        self,
        model: Any = None,
        *,
        algorithm: str = "auto",
        feature_names: list[str] | np.ndarray | None = None,
        background_size: int = 100,
        max_evals: int | str = "auto",
        random_state: int | None = 42,
        **explainer_kwargs: Any,
    ):
        if not isinstance(algorithm, str):
            raise ValueError("algorithm must be 'auto', 'tree', 'permutation', or 'kernel'")
        normalized = algorithm.strip().lower().replace("-", "_")
        if normalized not in {"auto", "tree", "permutation", "kernel"}:
            raise ValueError("algorithm must be 'auto', 'tree', 'permutation', or 'kernel'")
        if isinstance(background_size, (bool, np.bool_)) or not isinstance(background_size, Integral) or background_size < 1:
            raise ValueError("background_size must be a positive integer")
        if max_evals != "auto" and (
            isinstance(max_evals, (bool, np.bool_)) or not isinstance(max_evals, Integral) or max_evals < 1
        ):
            raise ValueError("max_evals must be 'auto' or a positive integer")
        if random_state is not None and (
            isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, Integral)
            or not 0 <= int(random_state) <= 2**32 - 1
        ):
            raise ValueError("random_state must be None or an integer between 0 and 2**32 - 1")
        if feature_names is not None:
            if isinstance(feature_names, (str, bytes)):
                raise ValueError("feature_names must be a sequence of names")
            try:
                feature_names = [str(name) for name in feature_names]
            except TypeError as exc:
                raise ValueError("feature_names must be a sequence of names") from exc
        self.model = model
        self.algorithm = normalized
        self.feature_names = feature_names
        self.background_size = int(background_size)
        self.max_evals = "auto" if max_evals == "auto" else int(max_evals)
        self.random_state = None if random_state is None else int(random_state)
        self.explainer_kwargs = dict(explainer_kwargs)
        self._last_explanation: Explanation | None = None
        self._last_data: np.ndarray | None = None

    def check_compatibility(self, model: Any, modality: str | None = None) -> bool:
        candidate = _unwrap_model(model)
        super().check_compatibility(candidate, modality)
        if not callable(candidate) and not callable(getattr(candidate, "predict", None)):
            raise ExplainabilityError(
                "SHAP requires a callable fitted model or an estimator with predict/predict_proba"
            )
        return True

    def explain(
        self,
        X: Any,
        background: Any = None,
        *,
        model: Any = None,
        feature_names: list[str] | np.ndarray | None = None,
        class_index: int | None = None,
        **kwargs: Any,
    ) -> Explanation:
        """Compute local SHAP values and include mean-absolute global importance."""
        supplied_model = self.model if model is None else model
        candidate = self._resolve_model(supplied_model)
        self.check_compatibility(candidate)
        values = _numeric_matrix(X, name="X", allow_single_sample=True)
        n_samples, n_features = (int(size) for size in values.shape)
        names = _feature_names(
            self.feature_names if feature_names is None else feature_names,
            expected=n_features,
        )
        if names is None:
            names = _feature_names(getattr(candidate, "feature_names_in_", None), expected=n_features)
        if names is None:
            names = _feature_names(getattr(X, "columns", None), expected=n_features)

        shap = _load_shap()
        algorithm = self.algorithm
        if algorithm == "auto":
            algorithm = "tree" if _is_tree_model(candidate) else "permutation"
        background_values: np.ndarray | None = None
        background_source = "none"
        if background is not None:
            background_values = _numeric_matrix(background, name="background")
            if background_values.shape[1] != n_features:
                raise ExplainabilityError("background must have the same number of features as X")
            if background_values.shape[0] > self.background_size:
                background_values = _sample_background(
                    shap,
                    background_values,
                    limit=self.background_size,
                    random_state=self.random_state,
                )
            background_source = "provided"
        elif algorithm != "tree":
            background_values = _sample_background(
                shap,
                values,
                limit=self.background_size,
                random_state=self.random_state,
            )
            background_source = "X_sample"

        raw_values: Any
        raw_base: Any
        output_kind = "model_output"
        try:
            with _preserve_random_state():
                if algorithm == "tree":
                    if not callable(getattr(shap, "TreeExplainer", None)):
                        raise ExplainabilityError("The installed SHAP version does not provide TreeExplainer")
                    options = dict(self.explainer_kwargs)
                    if background_values is not None:
                        options.setdefault("data", background_values)
                    if names is not None:
                        options.setdefault("feature_names", names)
                    explainer = shap.TreeExplainer(candidate, **options)
                    raw_values = explainer.shap_values(values, **kwargs)
                    raw_base = getattr(explainer, "expected_value", None)
                else:
                    function, output_kind = _prediction_function(candidate)
                    if background_values is None:  # defensive; non-tree paths always create one
                        raise ExplainabilityError("A background sample is required for model-agnostic SHAP")
                    options = dict(self.explainer_kwargs)
                    if names is not None:
                        options.setdefault("feature_names", names)
                    if algorithm == "permutation":
                        maskers = getattr(shap, "maskers", None)
                        independent = getattr(maskers, "Independent", None)
                        permutation = getattr(shap, "PermutationExplainer", None)
                        if not callable(independent) or not callable(permutation):
                            raise ExplainabilityError(
                                "The installed SHAP version does not provide PermutationExplainer"
                            )
                        masker = independent(background_values, max_samples=self.background_size)
                        options.setdefault("seed", self.random_state)
                        explainer = permutation(function, masker, **options)
                        call_options = dict(kwargs)
                        call_options.setdefault("max_evals", self.max_evals)
                        call_options.setdefault("silent", True)
                        explained = explainer(values, **call_options)
                        raw_values = getattr(explained, "values", explained)
                        raw_base = getattr(explained, "base_values", getattr(explainer, "expected_value", None))
                    elif algorithm == "kernel":
                        kernel = getattr(shap, "KernelExplainer", None)
                        if not callable(kernel):
                            raise ExplainabilityError("The installed SHAP version does not provide KernelExplainer")
                        options.setdefault("nsamples", self.max_evals)
                        explainer = kernel(function, background_values, **options)
                        raw_values = explainer.shap_values(values, **kwargs)
                        raw_base = getattr(explainer, "expected_value", None)
                    else:  # constructor validation should make this unreachable
                        raise ExplainabilityError(f"Unsupported SHAP algorithm {algorithm!r}")
        except ExplainabilityError:
            raise
        except Exception as exc:
            raise ExplainabilityError(
                f"SHAP could not explain {type(candidate).__name__} with {algorithm}: {exc}"
            ) from exc

        attributions = _normalize_shap_values(raw_values, n_samples=n_samples, n_features=n_features)
        base_values = _normalize_base_values(raw_base)
        attributions, base_values = _select_output(
            attributions,
            base_values,
            class_index=class_index,
            n_samples=n_samples,
        )
        output_count = attributions.shape[2] if attributions.ndim == 3 else 1
        classes = getattr(candidate, "classes_", None)
        if classes is not None:
            try:
                class_labels = np.asarray(classes).tolist()
            except (TypeError, ValueError):
                class_labels = None
        else:
            class_labels = None
        if class_labels is None or len(class_labels) != output_count:
            class_labels = list(range(output_count))
        global_importance = _global_magnitude(attributions)
        metadata: dict[str, Any] = {
            "method": "shap",
            "algorithm": algorithm,
            "model_type": type(candidate).__name__,
            "output": output_kind,
            "output_names": class_labels,
            "selected_output": None if class_index is None else int(class_index),
            "n_samples": n_samples,
            "n_features": n_features,
            "background_source": background_source,
            "background_samples": None if background_values is None else int(background_values.shape[0]),
            "global_importance": global_importance,
            "global_aggregation": "mean_absolute_over_samples_and_outputs",
            "max_evals": self.max_evals,
            "random_state": self.random_state,
            "shap_version": getattr(shap, "__version__", None),
        }
        explanation = Explanation(
            values=attributions,
            base_values=base_values,
            feature_names=names,
            kind="shap",
            metadata=metadata,
        )
        self._last_explanation = explanation
        self._last_data = np.array(values, copy=True)
        return explanation

    def _source_explanation(self, explanation: Explanation | None) -> Explanation:
        source = self._last_explanation if explanation is None else explanation
        if source is None:
            raise ExplainabilityError("Call explain() before extracting a local or global explanation")
        if not isinstance(source, Explanation):
            raise TypeError("explanation must be an Explanation instance")
        return source

    def local_explanation(
        self,
        index: int = 0,
        *,
        explanation: Explanation | None = None,
        class_index: int | None = None,
    ) -> Explanation:
        """Extract one sample's local SHAP attribution as an Explanation."""
        source = self._source_explanation(explanation)
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral):
            raise ValueError("index must be an integer")
        index = int(index)
        if not 0 <= index < source.values.shape[0]:
            raise ValueError(f"index {index} is out of range for {source.values.shape[0]} samples")
        values, base_values = _select_output(
            source.values,
            source.base_values,
            class_index=class_index,
            n_samples=source.values.shape[0],
        )
        local_values = values[index]
        local_base = base_values
        if base_values is not None:
            if base_values.ndim == 0:
                local_base = base_values
            elif base_values.ndim == 1 and base_values.shape[0] == source.values.shape[0]:
                local_base = base_values[index]
            elif base_values.ndim == 2 and base_values.shape[0] == source.values.shape[0]:
                local_base = base_values[index]
        metadata = dict(source.metadata)
        metadata["sample_index"] = index
        metadata["selected_output"] = None if class_index is None else int(class_index)
        return Explanation(
            values=np.array(local_values, copy=True),
            base_values=local_base,
            feature_names=source.feature_names,
            kind="shap_local",
            metadata=metadata,
        )

    def global_explanation(self, *, explanation: Explanation | None = None) -> Explanation:
        """Extract mean absolute SHAP importance for each feature."""
        source = self._source_explanation(explanation)
        if source.values.ndim not in (2, 3) or source.values.shape[1] == 0:
            raise ExplainabilityError("Global SHAP extraction requires sample-by-feature attribution values")
        importance = _global_magnitude(source.values)
        metadata = dict(source.metadata)
        metadata["global_aggregation"] = "mean_absolute_over_samples_and_outputs"
        return Explanation(
            values=np.array(importance, copy=True),
            feature_names=source.feature_names,
            kind="shap_global_importance",
            metadata=metadata,
        )

    def plot_summary(
        self,
        path: Any,
        *,
        explanation: Explanation | None = None,
        top_n: int = 20,
        title: str | None = None,
    ) -> Any:
        """Save a global SHAP magnitude summary using a non-interactive canvas."""
        source = self._source_explanation(explanation)
        return plot_shap_summary(source, path, top_n=top_n, title=title)

    extract_local = local_explanation
    extract_global = global_explanation


def plot_shap_summary(
    explanation: Explanation,
    path: Any,
    *,
    top_n: int = 20,
    title: str | None = None,
) -> Any:
    """Save a SHAP summary of mean absolute attribution by feature."""
    if not isinstance(explanation, Explanation):
        raise TypeError("explanation must be an Explanation instance")
    return plot_feature_importance(
        explanation,
        path,
        top_n=top_n,
        title=title or "SHAP summary (mean absolute SHAP value)",
    )


__all__ = ["ShapExplainer", "plot_shap_summary"]
