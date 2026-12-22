from __future__ import annotations

from numbers import Integral
from typing import Any

import numpy as np

from ..core.exceptions import ExplainabilityError
from .base import BaseExplainer, _to_numpy
from .explanations import Explanation


class CaptumExplainer(BaseExplainer):
    """Compute gradient attributions for compatible PyTorch tabular models."""

    modality = "tabular"

    def __init__(
        self,
        model: Any = None,
        *,
        method: str = "integrated_gradients",
        n_steps: int = 32,
        random_state: int | None = 42,
    ):
        if not isinstance(method, str):
            raise ValueError("method must be a string")
        normalized = method.strip().lower().replace("-", "_")
        if normalized not in {"integrated_gradients", "saliency", "input_x_gradient"}:
            raise ValueError("method must be integrated_gradients, saliency, or input_x_gradient")
        if isinstance(n_steps, bool) or not isinstance(n_steps, Integral) or n_steps < 1:
            raise ValueError("n_steps must be a positive integer")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, Integral)
            or not 0 <= int(random_state) <= 2**32 - 1
        ):
            raise ValueError("random_state must be None or an integer between 0 and 2**32 - 1")
        self.model = model
        self.method = normalized
        self.n_steps = int(n_steps)
        self.random_state = None if random_state is None else int(random_state)

    def check_compatibility(self, model: Any, modality: str | None = None) -> bool:
        candidate = model
        super().check_compatibility(candidate, modality)
        try:
            import torch
        except ImportError as exc:
            raise ExplainabilityError("Captum attribution requires PyTorch") from exc
        if not isinstance(candidate, torch.nn.Module):
            raise ExplainabilityError(f"Captum attribution requires a PyTorch module; got {type(candidate).__name__}")
        if not callable(getattr(candidate, "forward", None)):
            raise ExplainabilityError("The PyTorch model must implement forward()")
        return True

    def explain(
        self,
        X: Any,
        target: int | list[int] | np.ndarray | None = None,
        *,
        model: Any = None,
    ) -> Explanation:
        supplied_model = self.model if model is None else model
        candidate = supplied_model
        for _ in range(12):
            if getattr(candidate, "model_kind", None) != "torch":
                break
            wrapped = getattr(candidate, "model", None) or getattr(candidate, "module", None)
            if wrapped is None or wrapped is candidate:
                break
            candidate = wrapped
        self.check_compatibility(candidate)
        try:
            import torch
            from captum.attr import InputXGradient, IntegratedGradients, Saliency
        except ImportError as exc:
            raise ExplainabilityError("Captum attribution requires the captum package") from exc

        try:
            values = _to_numpy(X)
            array = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise ExplainabilityError("Captum attribution requires a rectangular numeric array") from exc
        if array.ndim != 2 or array.size == 0 or np.iscomplexobj(array):
            raise ExplainabilityError("Captum tabular attribution requires a non-empty two-dimensional real array")
        try:
            array = np.asarray(array, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ExplainabilityError("Captum attribution input must contain numeric values") from exc
        if not np.isfinite(array).all():
            raise ExplainabilityError("Captum attribution input must contain only finite values")

        parameter = next(candidate.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
        inputs = torch.as_tensor(array, dtype=dtype, device=device).detach().clone().requires_grad_(True)
        training_states = {module: module.training for module in candidate.modules()}
        try:
            candidate.eval()
            with torch.no_grad():
                output = candidate(inputs)
            if not isinstance(output, torch.Tensor) or output.ndim != 2 or output.shape[0] != inputs.shape[0] or output.shape[1] < 1:
                raise ExplainabilityError(
                    "Captum attribution requires model output shaped (batch, classes); "
                    f"got {getattr(output, 'shape', None)}"
                )
            class_count = int(output.shape[1])
            if target is None:
                targets = output.argmax(dim=1).detach().to(dtype=torch.long)
            elif isinstance(target, (bool, np.bool_)) or not isinstance(target, Integral):
                try:
                    raw_targets = np.asarray(target)
                except (TypeError, ValueError) as exc:
                    raise ExplainabilityError("target must be an integer, a per-sample integer sequence, or None") from exc
                if raw_targets.ndim != 1 or raw_targets.shape[0] != inputs.shape[0] or raw_targets.dtype.kind not in "iu":
                    raise ExplainabilityError("target sequence must contain one integer per input sample")
                targets = torch.as_tensor(raw_targets, dtype=torch.long, device=device)
            else:
                targets = torch.full((inputs.shape[0],), int(target), dtype=torch.long, device=device)
            if bool((targets < 0).any()) or bool((targets >= class_count).any()):
                raise ExplainabilityError(f"target values must be between 0 and {class_count - 1}")

            factories = {
                "integrated_gradients": IntegratedGradients,
                "saliency": Saliency,
                "input_x_gradient": InputXGradient,
            }
            explainer = factories[self.method](candidate)
            options: dict[str, Any] = {"target": targets}
            if self.method == "integrated_gradients":
                options["n_steps"] = self.n_steps
            with torch.enable_grad():
                attributions = explainer.attribute(inputs, **options)
            array_values = np.asarray(_to_numpy(attributions), dtype=np.float64)
        except ExplainabilityError:
            raise
        except Exception as exc:
            raise ExplainabilityError(
                f"Captum {self.method} could not explain {type(candidate).__name__}: {exc}"
            ) from exc
        finally:
            for module, state in training_states.items():
                module.train(state)

        if array_values.shape != array.shape or not np.isfinite(array_values).all():
            raise ExplainabilityError(
                f"Captum returned invalid attribution shape {array_values.shape}; expected {array.shape}"
            )
        return Explanation(
            values=array_values,
            feature_names=[str(index) for index in range(array.shape[1])],
            kind=f"captum_{self.method}",
            metadata={
                "method": self.method,
                "n_samples": int(array.shape[0]),
                "n_features": int(array.shape[1]),
                "n_classes": class_count,
                "targets": targets.detach().cpu().tolist(),
                "n_steps": self.n_steps if self.method == "integrated_gradients" else None,
                "model_type": type(candidate).__name__,
            },
        )


__all__ = ["CaptumExplainer"]
