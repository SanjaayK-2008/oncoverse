from __future__ import annotations

from collections.abc import Mapping
import importlib
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from ..core.exceptions import ExplainabilityError
from .base import BaseExplainer, _to_numpy, _unwrap_model
from .explanations import Explanation


def _load_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except Exception as exc:
        raise ExplainabilityError(
            f"Grad-CAM requires a compatible PyTorch installation; torch could not be imported: {exc}"
        ) from exc


def _output_tensor(output: Any, torch: Any) -> Any:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, Mapping):
        for key in ("logits", "scores", "output", "predictions"):
            value = output.get(key)
            if isinstance(value, torch.Tensor):
                return value
    if isinstance(output, (tuple, list)) and output:
        return _output_tensor(output[0], torch)
    raise ExplainabilityError("The model output must contain a tensor of class logits or scores")


def _model_device_and_dtype(model: Any, torch: Any) -> tuple[Any, Any]:
    reference = next(model.parameters(), None)
    if reference is None or not reference.is_floating_point():
        buffer = next(model.buffers(), None)
        if buffer is not None and buffer.is_floating_point():
            reference = buffer
    if reference is None:
        return torch.device("cpu"), torch.float32
    return reference.device, reference.dtype if reference.is_floating_point() else torch.float32


def _prepare_input(X: Any, model: Any, torch: Any) -> Any:
    if isinstance(X, torch.Tensor):
        raw = X.detach().cpu().numpy()
    else:
        raw = _to_numpy(X)
    try:
        array = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityError("X must be a rectangular NCHW image array") from exc
    if array.ndim != 4:
        raise ExplainabilityError(
            f"Grad-CAM requires 4D NCHW input with shape (batch, channels, height, width); got {array.shape}"
        )
    if array.dtype.kind not in "biuf" or np.iscomplexobj(array):
        raise ExplainabilityError("X must contain real numeric image values")
    if array.size == 0 or not np.isfinite(array).all():
        raise ExplainabilityError("X must contain non-empty finite image values")
    device, dtype = _model_device_and_dtype(model, torch)
    tensor = torch.as_tensor(np.array(array, copy=True), device=device, dtype=dtype)
    tensor = tensor.detach().clone().requires_grad_(True)
    return tensor


def _class_targets(
    target_class: Any,
    logits: Any,
    torch: Any,
    *,
    batch_size: int,
    all_classes: bool,
) -> list[Any] | None:
    if not isinstance(all_classes, (bool, np.bool_)):
        raise ValueError("all_classes must be boolean")
    if logits.ndim == 1:
        if logits.shape[0] != batch_size:
            raise ExplainabilityError("Model output does not align with the input batch")
        logits = logits.unsqueeze(1)
    if logits.ndim != 2 or logits.shape[0] != batch_size or logits.shape[1] == 0:
        raise ExplainabilityError(
            "Grad-CAM class attribution requires model output shaped (batch, classes) or (batch,)"
        )
    if not bool(torch.isfinite(logits).all()):
        raise ExplainabilityError("Model logits contain non-finite values")
    count = int(logits.shape[1])
    if all_classes:
        if target_class is not None:
            raise ValueError("target_class must be None when all_classes=True")
        return None
    if target_class is None:
        return [int(value) for value in torch.argmax(logits, dim=1).detach().cpu().tolist()]
    if isinstance(target_class, (bool, np.bool_)):
        raise ValueError("target_class must be an integer, a per-sample integer sequence, or None")
    if isinstance(target_class, Integral):
        targets = np.full(batch_size, int(target_class), dtype=np.int64)
    else:
        raw = _to_numpy(target_class)
        try:
            targets = np.asarray(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("target_class must be an integer or a per-sample integer sequence") from exc
        if targets.ndim != 1 or targets.shape[0] != batch_size or targets.dtype.kind not in "iu":
            raise ValueError("target_class sequence must contain one integer per input sample")
        targets = targets.astype(np.int64, copy=False)
    if np.any(targets < 0) or np.any(targets >= count):
        raise ValueError(f"target_class values must be between 0 and {count - 1}")
    return [int(value) for value in targets]


class GradCAM(BaseExplainer):
    """Grad-CAM for convolutional PyTorch image classifiers.

    A target layer may be supplied explicitly, returned by a model method such
    as get_gradcam_target_layer(), or inferred as the last Conv2d layer.
    """

    modality = "image"

    def __init__(
        self,
        model: Any = None,
        target_layer: Any = None,
        *,
        target_layer_method: str | None = None,
    ):
        if target_layer_method is not None and (
            not isinstance(target_layer_method, str) or not target_layer_method.strip()
        ):
            raise ValueError("target_layer_method must be a non-empty method name or None")
        self.model = model
        self.target_layer = target_layer
        self.target_layer_method = target_layer_method

    def check_compatibility(self, model: Any, modality: str | None = None) -> bool:
        candidate = _unwrap_model(model)
        super().check_compatibility(candidate, modality)
        torch = _load_torch()
        if not isinstance(candidate, torch.nn.Module):
            raise ExplainabilityError(
                f"Grad-CAM requires a PyTorch convolutional image model; got {type(candidate).__name__}"
            )
        convolutions = [module for module in candidate.modules() if isinstance(module, torch.nn.Conv2d)]
        if not convolutions:
            raise ExplainabilityError(
                "Grad-CAM requires a convolutional image model with at least one Conv2d layer; "
                "tabular and fully connected models are not supported"
            )
        return True

    def _resolve_target_layer(self, model: Any, torch: Any, explicit: Any) -> tuple[Any, str]:
        named = dict(model.named_modules())
        layer = self.target_layer if explicit is None else explicit
        if isinstance(layer, str):
            try:
                layer = model.get_submodule(layer)
            except (AttributeError, KeyError) as exc:
                raise ExplainabilityError(f"Target layer {layer!r} does not exist in the model") from exc
        if layer is None:
            method_names = (
                (self.target_layer_method,)
                if self.target_layer_method is not None
                else (
                    "get_gradcam_target_layer",
                    "gradcam_target_layer",
                    "get_target_layer",
                    "target_layer",
                )
            )
            for method_name in method_names:
                attribute = getattr(model, method_name, None)
                if not callable(attribute):
                    continue
                try:
                    selected = attribute()
                except Exception as exc:
                    raise ExplainabilityError(f"Model method {method_name}() could not select a target layer") from exc
                if selected is not None:
                    layer = selected
                    break
                if self.target_layer_method is not None:
                    raise ExplainabilityError(f"Model method {method_name}() returned no target layer")
        if isinstance(layer, str):
            try:
                layer = model.get_submodule(layer)
            except (AttributeError, KeyError) as exc:
                raise ExplainabilityError(f"Target layer {layer!r} does not exist in the model") from exc
        if layer is None:
            convolutions = [module for module in model.modules() if isinstance(module, torch.nn.Conv2d)]
            layer = convolutions[-1]
        if not isinstance(layer, torch.nn.Module):
            raise ExplainabilityError("The Grad-CAM target layer must be a torch.nn.Module or module name")
        if not any(module is layer for module in model.modules()):
            raise ExplainabilityError("The Grad-CAM target layer is not part of the supplied model")
        layer_name = next((name for name, module in named.items() if module is layer), type(layer).__name__)
        return layer, layer_name

    def explain(
        self,
        X: Any,
        target_class: Any = None,
        *,
        all_classes: bool = False,
        model: Any = None,
        target_layer: Any = None,
    ) -> Explanation:
        """Compute normalized Grad-CAM maps at the input image resolution."""
        supplied_model = self.model if model is None else model
        candidate = self._resolve_model(supplied_model)
        self.check_compatibility(candidate)
        torch = _load_torch()
        layer, layer_name = self._resolve_target_layer(candidate, torch, target_layer)
        inputs = _prepare_input(X, candidate, torch)
        batch_size, _, height, width = (int(size) for size in inputs.shape)
        captured: dict[str, Any] = {"activation": None, "gradient": None}

        def forward_hook(module: Any, inputs_to_layer: Any, output: Any) -> None:
            if not isinstance(output, torch.Tensor):
                raise ExplainabilityError("The selected Grad-CAM layer must return a tensor")
            captured["activation"] = output

        def full_backward_hook(module: Any, grad_inputs: Any, grad_outputs: Any) -> None:
            gradient = grad_outputs[0] if grad_outputs else None
            if gradient is None:
                raise ExplainabilityError("The selected Grad-CAM layer received no output gradient")
            captured["gradient"] = gradient

        handles: list[Any] = []
        training_states = {module: module.training for module in candidate.modules()}
        try:
            handles.append(layer.register_forward_hook(forward_hook))
            if callable(getattr(layer, "register_full_backward_hook", None)):
                handles.append(layer.register_full_backward_hook(full_backward_hook))
            else:  # compatibility with older PyTorch releases
                def legacy_hook(module: Any, grad_inputs: Any, grad_outputs: Any) -> None:
                    full_backward_hook(module, grad_inputs, grad_outputs)

                handles.append(layer.register_backward_hook(legacy_hook))
            candidate.eval()
            with torch.enable_grad():
                output = _output_tensor(candidate(inputs), torch)
                if output.ndim == 1:
                    output = output.unsqueeze(1)
                if output.ndim != 2 or output.shape[0] != batch_size:
                    raise ExplainabilityError(
                        "Grad-CAM class attribution requires model output shaped (batch, classes) or (batch,)"
                    )
                targets = _class_targets(
                    target_class,
                    output,
                    torch,
                    batch_size=batch_size,
                    all_classes=bool(all_classes),
                )
                class_indices = list(range(int(output.shape[1]))) if targets is None else targets
                if targets is None:
                    scores = [output[:, class_index].sum() for class_index in class_indices]
                else:
                    target_tensor = torch.as_tensor(
                        targets, device=output.device, dtype=torch.long
                    ).unsqueeze(1)
                    scores = [output.gather(1, target_tensor).sum()]
                maps: list[Any] = []
                for position, score in enumerate(scores):
                    captured["gradient"] = None
                    retain_graph = position < len(scores) - 1
                    try:
                        _, activation_gradient = torch.autograd.grad(
                            score,
                            (inputs, captured["activation"]),
                            retain_graph=retain_graph,
                            create_graph=False,
                            allow_unused=False,
                        )
                    except Exception as exc:
                        raise ExplainabilityError(
                            "Grad-CAM could not backpropagate to the selected convolutional layer; "
                            "ensure the layer is on the active computation path"
                        ) from exc
                    activation = captured["activation"]
                    gradient = captured["gradient"] if captured["gradient"] is not None else activation_gradient
                    if activation.ndim != 4 or gradient.shape != activation.shape:
                        raise ExplainabilityError(
                            "Grad-CAM requires a 4D NCHW convolutional activation and matching gradient; "
                            f"got activation {tuple(activation.shape)} and gradient {tuple(gradient.shape)}"
                        )
                    weights = gradient.detach().float().mean(dim=(2, 3), keepdim=True)
                    attribution = (activation.detach().float() * weights).sum(dim=1, keepdim=True)
                    attribution = torch.relu(attribution)
                    attribution = torch.nn.functional.interpolate(
                        attribution,
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(1)
                    minimum = attribution.amin(dim=(-2, -1), keepdim=True)
                    maximum = attribution.amax(dim=(-2, -1), keepdim=True)
                    span = maximum - minimum
                    normalized = torch.where(
                        span > 0,
                        (attribution - minimum) / torch.where(span > 0, span, torch.ones_like(span)),
                        torch.zeros_like(attribution),
                    )
                    if not bool(torch.isfinite(normalized).all()):
                        raise ExplainabilityError("Grad-CAM produced non-finite attribution values")
                    maps.append(normalized.detach().cpu().numpy().astype(np.float32, copy=False))
        except ExplainabilityError:
            raise
        except Exception as exc:
            raise ExplainabilityError(f"Grad-CAM failed for {type(candidate).__name__}: {exc}") from exc
        finally:
            for handle in reversed(handles):
                handle.remove()
            for module, was_training in training_states.items():
                module.training = was_training
            captured["activation"] = None
            captured["gradient"] = None

        values = np.stack(maps, axis=1) if targets is None else maps[0]
        metadata: dict[str, Any] = {
            "method": "gradcam",
            "model_type": type(candidate).__name__,
            "target_layer": layer_name,
            "input_shape": (batch_size, int(inputs.shape[1]), height, width),
            "num_classes": int(output.shape[1]),
            "all_classes": bool(all_classes),
            "target_classes": None if targets is None else [int(value) for value in targets],
            "normalization": "min_max_per_map_after_relu",
        }
        return Explanation(values=values, kind="gradcam", metadata=metadata)


def _display_image(image: Any) -> np.ndarray:
    raw = _to_numpy(image)
    try:
        array = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("image must be a regular numeric array") from exc
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3 and array.shape[0] in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.ndim not in (2, 3) or np.iscomplexobj(array) or array.dtype.kind not in "biuf":
        raise ValueError("image must be a finite HWC or CHW numeric array")
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("image must contain finite values")
    array = np.asarray(array, dtype=np.float64)
    minimum = float(array.min())
    maximum = float(array.max())
    if maximum > minimum:
        array = (array - minimum) / (maximum - minimum)
    else:
        array = np.zeros_like(array)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    elif array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    elif array.shape[-1] not in (3, 4):
        raise ValueError("image must have one, three, or four channels")
    return array


def plot_gradcam(
    attribution: Explanation | np.ndarray,
    path: str | Path,
    *,
    image: Any = None,
    class_index: int | None = None,
    sample_index: int = 0,
    alpha: float = 0.4,
    cmap: str = "jet",
    title: str | None = None,
) -> Path:
    """Save a Grad-CAM heatmap, optionally overlaid on the source image."""
    values = attribution.values if isinstance(attribution, Explanation) else np.asarray(attribution)
    if np.iscomplexobj(values):
        raise ValueError("attribution must contain real numeric values")
    try:
        values = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("attribution must be numeric") from exc
    if values.ndim == 2:
        maps = values[None, ...]
    elif values.ndim == 3:
        maps = values
    elif values.ndim == 4:
        if class_index is None:
            raise ValueError("class_index is required for attribution shaped (batch, classes, height, width)")
        if isinstance(class_index, (bool, np.bool_)) or not isinstance(class_index, Integral):
            raise ValueError("class_index must be an integer")
        class_index = int(class_index)
        if not 0 <= class_index < values.shape[1]:
            raise ValueError("class_index is out of range")
        maps = values[:, class_index]
    else:
        raise ValueError("attribution must be a 2D map or a batch of 2D/3D maps")
    if isinstance(sample_index, (bool, np.bool_)) or not isinstance(sample_index, Integral):
        raise ValueError("sample_index must be an integer")
    sample_index = int(sample_index)
    if not 0 <= sample_index < maps.shape[0]:
        raise ValueError("sample_index is out of range")
    heatmap = maps[sample_index]
    if heatmap.ndim != 2 or heatmap.size == 0 or not np.isfinite(heatmap).all():
        raise ValueError("attribution must be a non-empty finite two-dimensional map")
    if not isinstance(alpha, Real) or isinstance(alpha, (bool, np.bool_)) or not 0 <= float(alpha) <= 1:
        raise ValueError("alpha must be between 0 and 1")

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_image = None
    if image is not None:
        raw_image = np.asarray(_to_numpy(image))
        if raw_image.ndim == 4:
            if not 0 <= sample_index < raw_image.shape[0]:
                raise ValueError("sample_index is out of range for image")
            raw_image = raw_image[sample_index]
        source_image = _display_image(raw_image)
    if source_image is not None and source_image.shape[:2] != heatmap.shape:
        raise ValueError("image spatial dimensions must match the Grad-CAM attribution")
    figure = Figure(figsize=(8.0, 4.0) if source_image is not None else (6.0, 5.0))
    FigureCanvasAgg(figure)
    try:
        if source_image is None:
            axes = figure.subplots()
            handle = axes.imshow(heatmap, cmap=cmap, vmin=0.0, vmax=1.0)
            axes.set_title(title or "Grad-CAM attribution")
            axes.axis("off")
            figure.colorbar(handle, ax=axes, fraction=0.046, pad=0.04)
        else:
            axes = figure.subplots(1, 2)
            axes[0].imshow(source_image)
            axes[0].set_title("Input image")
            axes[0].axis("off")
            axes[1].imshow(source_image)
            handle = axes[1].imshow(
                heatmap,
                cmap=cmap,
                vmin=0.0,
                vmax=1.0,
                alpha=float(alpha),
            )
            axes[1].set_title(title or "Grad-CAM overlay")
            axes[1].axis("off")
            figure.colorbar(handle, ax=axes[1], fraction=0.046, pad=0.04)
        figure.tight_layout()
        figure.savefig(destination, bbox_inches="tight")
    finally:
        figure.clear()
    return destination


__all__ = ["GradCAM", "plot_gradcam"]
