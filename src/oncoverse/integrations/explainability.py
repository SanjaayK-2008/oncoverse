from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np

from .conversion import feature_matrix, to_numpy, to_tensor
from .lazy import import_api, require


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _wrapped_model(model: Any) -> Any:
    estimator = getattr(model, "estimator", None)
    if estimator is not None:
        return estimator
    return getattr(model, "model", model)


def _tree_like(model: Any) -> bool:
    module = type(model).__module__.lower()
    return module.startswith(("sklearn.tree", "sklearn.ensemble", "xgboost", "lightgbm", "catboost"))


def shap_explain(
    model: Any,
    X: Any,
    background: Any | None = None,
    algorithm: str = "auto",
    **kwargs: Any,
) -> Any:
    """Explain a fitted model with SHAP's callable Explainer or TreeExplainer."""
    if not isinstance(algorithm, str) or algorithm.lower() not in {"auto", "tree", "explainer"}:
        raise ValueError("algorithm must be 'auto', 'tree', or 'explainer'")
    algorithm = algorithm.lower()
    values = feature_matrix(X, name="X", ndim=(1, 2))
    background_values = None
    if background is not None:
        background_values = feature_matrix(background, name="background", ndim=(1, 2))
    candidate = _wrapped_model(model)
    require("shap")

    if algorithm == "tree" or (algorithm == "auto" and _tree_like(candidate)):
        explainer = import_api("shap", "TreeExplainer")(candidate, data=background_values, **kwargs)
        explained = explainer.shap_values(values)
        result = {"values": np.asarray(explained), "data": values, "algorithm": "tree"}
        base_values = getattr(explainer, "expected_value", None)
        if base_values is not None:
            result["base_values"] = np.asarray(base_values)
        return result

    options = dict(kwargs)
    options.setdefault("algorithm", "auto")
    if background_values is not None:
        options["masker"] = background_values
    return import_api("shap", "Explainer")(candidate, **options)(values)


def captum_attribute(
    method: str,
    model: Any,
    inputs: Any,
    target: Any | None = None,
    baselines: Any | None = None,
    layer: Any | None = None,
    n_steps: int = 50,
    **kwargs: Any,
) -> Any:
    """Compute a Captum attribution for a PyTorch model or wrapped module."""
    methods = {
        "integrated_gradients": "IntegratedGradients",
        "integratedgradients": "IntegratedGradients",
        "saliency": "Saliency",
        "deeplift": "DeepLift",
        "layergradcam": "LayerGradCam",
        "layer_grad_cam": "LayerGradCam",
        "gradcam": "LayerGradCam",
    }
    if not isinstance(method, str):
        raise ValueError(f"method must be one of {', '.join(methods)}")
    selected = method.lower().replace("-", "_").replace(" ", "_")
    if selected not in methods:
        raise ValueError(f"method must be one of {', '.join(methods)}")
    steps = _positive_integer(n_steps, "n_steps")
    if selected in {"saliency", "layergradcam", "layer_grad_cam", "gradcam"} and baselines is not None:
        raise ValueError(f"baselines are not supported for {method}")

    require("captum")
    torch = require("torch")
    candidate = _wrapped_model(model)
    if not isinstance(candidate, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module or an adapter wrapping one")
    parameter = next(candidate.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
    input_values = feature_matrix(inputs, name="inputs", ndim=(1, 2, 3, 4))
    input_tensor = to_tensor(input_values, dtype=dtype, device=str(device))
    baseline_tensor = None
    if baselines is not None:
        baseline_values = to_numpy(baselines)
        if baseline_values.dtype.kind not in "biuf" or not np.isfinite(baseline_values).all():
            raise ValueError("baselines must contain finite real numeric values")
        if baseline_values.ndim > input_values.ndim:
            raise ValueError("baselines must be broadcastable to inputs")
        baseline_tensor = to_tensor(baseline_values, dtype=dtype, device=str(device))
    if selected in {"layergradcam", "layer_grad_cam", "gradcam"} and not isinstance(layer, torch.nn.Module):
        raise ValueError("LayerGradCam requires layer to be a torch.nn.Module")

    attribute_class = import_api("captum", f"attr.{methods[selected]}")
    options = dict(kwargs)
    if target is not None:
        options["target"] = target
    if selected in {"integrated_gradients", "integratedgradients"}:
        options["n_steps"] = steps
        if baseline_tensor is not None:
            options["baselines"] = baseline_tensor
    elif selected == "deeplift" and baseline_tensor is not None:
        options["baselines"] = baseline_tensor

    was_training = candidate.training
    candidate.eval()
    try:
        attributor = attribute_class(candidate, layer) if methods[selected] == "LayerGradCam" else attribute_class(candidate)
        return attributor.attribute(input_tensor, **options)
    finally:
        candidate.train(was_training)


def uncertainty_summary(predictions: Any) -> dict[str, Any]:
    """Summarize prediction draws over their first axis."""
    values = feature_matrix(predictions, name="predictions", ndim=(1, 2, 3))
    return {
        "n_samples": int(values.shape[0]),
        "mean": np.mean(values, axis=0),
        "std": np.std(values, axis=0),
        "median": np.median(values, axis=0),
        "q05": np.quantile(values, 0.05, axis=0),
        "q95": np.quantile(values, 0.95, axis=0),
    }


__all__ = ["captum_attribute", "shap_explain", "uncertainty_summary"]
