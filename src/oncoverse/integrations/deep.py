from __future__ import annotations

import inspect
import random
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .conversion import to_numpy
from .contracts import ModelAdapter, register_adapter
from .lazy import import_api, require


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _safe_value(value: Any) -> Any:
    """Convert metadata to values accepted by weights-only torch loading."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _safe_value(value.tolist())
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("checkpoint metadata keys must be strings")
        return {key: _safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_value(item) for item in value]
    raise TypeError(f"unsupported checkpoint metadata type: {type(value).__name__}")


def _resolve_device(device: str | None = "auto") -> Any:
    torch = require("torch")
    requested = "auto" if device is None else str(device).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            requested = "mps"
        elif getattr(torch, "xpu", None) and torch.xpu.is_available():
            requested = "xpu"
        else:
            requested = "cpu"
    try:
        resolved = torch.device(requested)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"unknown torch device {device!r}") from exc
    available = resolved.type == "cpu"
    if resolved.type == "cuda":
        available = torch.cuda.is_available()
    elif resolved.type == "mps":
        available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    elif resolved.type == "xpu":
        available = bool(getattr(torch, "xpu", None) and torch.xpu.is_available())
    if not available:
        raise RuntimeError(f"PyTorch device {requested!r} is unavailable")
    return resolved


def _set_seed(seed: int | None) -> None:
    if seed is None:
        return
    seed = _positive_int(seed, "seed", minimum=0)
    random.seed(seed)
    np.random.seed(seed)
    torch = require("torch")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_to_device(value: Any, device: Any) -> Any:
    torch = require("torch")
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


def _output_tensor(output: Any) -> Any:
    torch = require("torch")
    if isinstance(output, torch.Tensor):
        return output
    for attribute in ("logits", "last_hidden_state", "features"):
        value = getattr(output, attribute, None)
        if isinstance(value, torch.Tensor):
            return value
    if isinstance(output, dict):
        for key in ("logits", "last_hidden_state", "features"):
            if isinstance(output.get(key), torch.Tensor):
                return output[key]
        for value in output.values():
            if isinstance(value, torch.Tensor):
                return value
    if isinstance(output, (tuple, list)) and output:
        return _output_tensor(output[0])
    raise TypeError("model output must contain a tensor")


def _tensor_to_numpy(value: Any) -> np.ndarray:
    value = value.detach().cpu()
    try:
        array = value.numpy()
    except TypeError:
        array = value.float().numpy()
    if array.ndim == 0:
        array = array.reshape(1)
    return np.array(array, copy=True)


def _call_model(model: Any, batch: Any) -> Any:
    if isinstance(batch, dict):
        return model(**batch)
    if isinstance(batch, (tuple, list)):
        return model(*batch)
    return model(batch)


class ArrayDataset:
    """Finite NumPy map-style dataset compatible with torch DataLoader."""

    def __init__(self, X: Any, y: Any = None):
        values = to_numpy(X)
        if values.ndim == 0 or values.size == 0:
            raise ValueError("X must be a non-empty array with a sample dimension")
        if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
            raise ValueError("X must contain finite real numeric values")
        self.X = values
        self.y = None
        if y is not None:
            targets = to_numpy(y)
            if targets.ndim not in (1, 2) or targets.shape[0] != values.shape[0]:
                raise ValueError("y must have one or two dimensions and align with X rows")
            if targets.dtype.kind not in "biuf" or not np.isfinite(targets).all():
                raise ValueError("y must contain finite real numeric values")
            self.y = targets

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.X[index] if self.y is None else (self.X[index], self.y[index])
        try:
            index = int(index.__index__())
        except (AttributeError, TypeError) as exc:
            raise TypeError("dataset indices must be integers or slices") from exc
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("dataset index out of range")
        return self.X[index] if self.y is None else (self.X[index], self.y[index])


NumpyDataset = ArrayDataset


def make_dataloader(
    X: Any,
    y: Any = None,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    device: str | None = "cpu",
    *,
    seed: int | None = None,
    generator: Any = None,
):
    """Create a DataLoader whose batches are moved to the requested device."""
    torch = require("torch")
    batch_size = _positive_int(batch_size, "batch_size")
    num_workers = _positive_int(num_workers, "num_workers", minimum=0)
    if not isinstance(shuffle, (bool, np.bool_)):
        raise ValueError("shuffle must be boolean")
    if isinstance(X, ArrayDataset):
        if y is not None:
            raise ValueError("y must be None when X is an ArrayDataset")
        dataset = X
    else:
        dataset = ArrayDataset(X, y)
    resolved = _resolve_device(device)
    if seed is not None:
        _set_seed(seed)
        if generator is None:
            generator = torch.Generator().manual_seed(int(seed))
    base = torch.utils.data.DataLoader

    class DeviceDataLoader(base):
        def __iter__(self):
            for batch in super().__iter__():
                yield _move_to_device(batch, resolved)

    return DeviceDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=bool(shuffle),
        num_workers=num_workers,
        pin_memory=resolved.type == "cuda",
        generator=generator,
    )


class TorchModelAdapter(ModelAdapter):
    """Train and infer a torch module using state_dict-only checkpoints."""

    _LOSSES = ("cross_entropy", "bce", "mse")

    def __init__(
        self,
        model: Any,
        loss: str | Callable = "cross_entropy",
        optimizer: str | Any = "adam",
        scheduler: Callable | Any | None = None,
        device: str | None = "auto",
        metadata: dict[str, Any] | None = None,
        *,
        seed: int | None = None,
        optimizer_kwargs: dict[str, Any] | None = None,
    ):
        torch = require("torch")
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if seed is not None:
            seed = _positive_int(seed, "seed", minimum=0)
        _set_seed(seed)
        self.model = model
        self.device = _resolve_device(device)
        self.model.to(self.device)
        if isinstance(loss, str):
            key = loss.lower()
            if key not in self._LOSSES:
                raise ValueError(f"loss must be one of {self._LOSSES} or a callable")
            criterion = {
                "cross_entropy": torch.nn.CrossEntropyLoss,
                "bce": torch.nn.BCEWithLogitsLoss,
                "mse": torch.nn.MSELoss,
            }[key]()
            self._loss_kind = key
            loss_name = key
        elif callable(loss):
            criterion = loss
            class_name = type(loss).__name__.lower()
            self._loss_kind = next((
                kind for token, kind in (
                    ("crossentropy", "cross_entropy"),
                    ("binary", "bce"),
                    ("bce", "bce"),
                    ("mse", "mse"),
                    ("meansquared", "mse"),
                ) if token in class_name
            ), None)
            loss_name = type(loss).__name__
        else:
            raise TypeError("loss must be a supported string or callable")
        if isinstance(criterion, torch.nn.Module):
            criterion.to(self.device)
        self.loss = criterion
        self.loss_name = loss_name

        optimizer_classes = {
            "adam": torch.optim.Adam, "adamw": torch.optim.AdamW,
            "sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop,
            "adagrad": torch.optim.Adagrad, "adadelta": torch.optim.Adadelta,
            "adamax": torch.optim.Adamax, "asgd": torch.optim.ASGD,
            "rprop": torch.optim.Rprop, "nadam": torch.optim.NAdam,
        }
        if optimizer_kwargs is not None and not isinstance(optimizer_kwargs, dict):
            raise TypeError("optimizer_kwargs must be a dictionary")
        if isinstance(optimizer, str):
            key = optimizer.lower()
            if key not in optimizer_classes:
                raise ValueError(f"unknown optimizer {optimizer!r}")
            self.optimizer = optimizer_classes[key](
                model.parameters(), **(optimizer_kwargs or {})
            )
            self.optimizer_name = key
        elif isinstance(optimizer, torch.optim.Optimizer):
            self.optimizer = optimizer
            self.optimizer_name = type(optimizer).__name__
        else:
            raise TypeError("optimizer must be a name or torch.optim.Optimizer")

        if scheduler is None:
            self.scheduler = None
        elif callable(scheduler) and not hasattr(scheduler, "state_dict"):
            self.scheduler = scheduler(self.optimizer)
            if not hasattr(self.scheduler, "step"):
                raise TypeError("scheduler factory must return an object with step()")
        elif hasattr(scheduler, "step") and hasattr(scheduler, "state_dict"):
            self.scheduler = scheduler
        else:
            raise TypeError("scheduler must be a factory or scheduler object")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary")
        self.metadata = _safe_value(metadata or {})
        self.seed = seed
        self.history: list[dict[str, float | int]] = []
        self.epoch = 0

    @property
    def history_(self):
        return self.history

    def _make_dataset(self, X, y=None):
        return ArrayDataset(X, y)

    def _loader(self, X, y=None, *, batch_size: int, shuffle: bool = False, seed=None):
        torch = require("torch")
        dataset = self._make_dataset(X, y)
        generator = None
        if seed is not None:
            generator = torch.Generator().manual_seed(int(seed))
        if isinstance(dataset, ArrayDataset):
            return make_dataloader(
                dataset, batch_size=batch_size, shuffle=shuffle,
                device="cpu", generator=generator,
            )
        return torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle,
            num_workers=0, generator=generator,
        )

    def _input_tensor(self, batch: Any) -> Any:
        torch = require("torch")
        dtype = next(
            (parameter.dtype for parameter in self.model.parameters()
             if parameter.is_floating_point()),
            torch.get_default_dtype(),
        )

        def convert(value):
            if isinstance(value, torch.Tensor):
                if not value.is_floating_point() and dtype.is_floating_point:
                    return value.to(device=self.device, dtype=dtype)
                return value.to(self.device)
            array = np.asarray(value)
            if array.dtype.kind not in "biuf":
                raise ValueError("model inputs must be real numeric values")
            return torch.as_tensor(array, dtype=dtype, device=self.device)

        if isinstance(batch, dict):
            return {key: convert(value) for key, value in batch.items()}
        if isinstance(batch, (tuple, list)):
            return tuple(convert(value) for value in batch)
        return convert(batch)

    def _target_tensor(self, prediction: Any, target: Any) -> Any:
        torch = require("torch")
        target = torch.as_tensor(target, device=self.device)
        if self._loss_kind == "cross_entropy":
            target = target.long()
            if target.ndim > 1 and target.shape[-1] == 1:
                target = target.squeeze(-1)
            if target.ndim != 1:
                raise ValueError("cross_entropy targets must be class indices")
        elif self._loss_kind in ("bce", "mse"):
            target = target.to(dtype=prediction.dtype)
            if prediction.ndim > 1 and prediction.shape[-1] == 1 and target.ndim == 1:
                target = target.unsqueeze(-1)
        return target

    def fit(
        self,
        X,
        y=None,
        epochs: int = 1,
        batch_size: int = 32,
        shuffle: bool = True,
        learning_rate: float = 1e-3,
        clip_grad: float | None = None,
        *,
        seed: int | None = None,
    ):
        torch = require("torch")
        if y is None:
            raise ValueError("y is required for training")
        epochs = _positive_int(epochs, "epochs")
        batch_size = _positive_int(batch_size, "batch_size")
        if not isinstance(learning_rate, Real) or not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        if clip_grad is not None and (
            not isinstance(clip_grad, Real) or not np.isfinite(clip_grad) or clip_grad <= 0
        ):
            raise ValueError("clip_grad must be a positive finite number or None")
        seed = self.seed if seed is None else _positive_int(seed, "seed", minimum=0)
        _set_seed(seed)
        for group in self.optimizer.param_groups:
            group["lr"] = float(learning_rate)
        loader = self._loader(X, y, batch_size=batch_size, shuffle=shuffle, seed=seed)
        self.model.train()
        with torch.enable_grad():
            for _ in range(epochs):
                total_loss, count = 0.0, 0
                for batch_x, batch_y in loader:
                    batch_x = self._input_tensor(batch_x)
                    self.optimizer.zero_grad(set_to_none=True)
                    prediction = _output_tensor(_call_model(self.model, batch_x))
                    target = self._target_tensor(prediction, batch_y)
                    loss = self.loss(prediction, target)
                    if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                        raise TypeError("loss must return a scalar tensor")
                    loss.backward()
                    if clip_grad is not None:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(clip_grad))
                    self.optimizer.step()
                    size = int(target.shape[0])
                    total_loss += float(loss.detach().cpu()) * size
                    count += size
                if not count:
                    raise ValueError("X must contain at least one sample")
                mean_loss = total_loss / count
                if self.scheduler is not None:
                    if type(self.scheduler).__name__ == "ReduceLROnPlateau":
                        self.scheduler.step(mean_loss)
                    else:
                        self.scheduler.step()
                self.history.append({
                    "epoch": self.epoch + 1,
                    "loss": mean_loss,
                    "learning_rate": float(self.optimizer.param_groups[-1]["lr"]),
                })
                self.epoch += 1
        return self

    def _predict_tensor(self, X, batch_size: int = 32) -> np.ndarray:
        torch = require("torch")
        batch_size = _positive_int(batch_size, "batch_size")
        loader = self._loader(X, batch_size=batch_size)
        outputs = []
        self.model.eval()
        with torch.inference_mode():
            for batch in loader:
                batch_x = batch[0] if isinstance(batch, (tuple, list)) else batch
                output = _output_tensor(_call_model(self.model, self._input_tensor(batch_x)))
                outputs.append(output.reshape(1) if output.ndim == 0 else output)
        if not outputs:
            raise ValueError("X must contain at least one sample")
        return _tensor_to_numpy(torch.cat(outputs, dim=0))

    def predict(self, X, batch_size: int = 32) -> np.ndarray:
        """Return raw model outputs (logits for classification)."""
        return self._predict_tensor(X, batch_size=batch_size)

    def predict_proba(self, X, batch_size: int = 32) -> np.ndarray | None:
        torch = require("torch")
        values = self.predict(X, batch_size=batch_size)
        if self._loss_kind == "mse":
            return None
        tensor = torch.as_tensor(values, device=self.device)
        if self._loss_kind == "cross_entropy":
            probabilities = torch.softmax(tensor, dim=-1)
        elif self._loss_kind == "bce":
            probabilities = torch.sigmoid(tensor)
        elif values.shape[-1] == 1:
            probabilities = torch.sigmoid(tensor)
        else:
            probabilities = torch.softmax(tensor, dim=-1)
        return _tensor_to_numpy(probabilities)

    def feature_importances(self) -> np.ndarray | None:
        values = getattr(self.model, "feature_importances_", None)
        if values is None:
            extractor = getattr(self.model, "feature_importances", None)
            values = extractor() if callable(extractor) else None
        return None if values is None else to_numpy(values)

    def extract_features(
        self,
        X,
        layer: str | Any | None = None,
        batch_size: int = 32,
        *,
        feature_layer: Callable[[Any, Any], Any] | None = None,
    ) -> np.ndarray:
        """Flatten hooked outputs or call feature_layer with ``(model, batch)`` or ``(batch)``."""
        torch = require("torch")
        batch_size = _positive_int(batch_size, "batch_size")
        if feature_layer is not None and layer is not None:
            raise ValueError("pass either layer or feature_layer, not both")
        handle, captured = None, []
        if feature_layer is not None:
            if not callable(feature_layer):
                raise TypeError("feature_layer must be callable")
        elif layer is not None:
            if isinstance(layer, str):
                try:
                    target = self.model.get_submodule(layer)
                except (AttributeError, ModuleNotFoundError) as exc:
                    raise ValueError(f"unknown model layer {layer!r}") from exc
            elif isinstance(layer, torch.nn.Module):
                target = layer
            else:
                raise TypeError("layer must be a layer name or torch.nn.Module")

            def hook(_module, _inputs, output):
                captured.append(_output_tensor(output).detach())

            handle = target.register_forward_hook(hook)
        loader = self._loader(X, batch_size=batch_size)
        features = []
        self.model.eval()
        try:
            with torch.inference_mode():
                for batch in loader:
                    captured.clear()
                    batch_x = batch[0] if isinstance(batch, (tuple, list)) else batch
                    batch_x = self._input_tensor(batch_x)
                    if feature_layer is not None:
                        try:
                            inspect.signature(feature_layer).bind(self.model, batch_x)
                        except (TypeError, ValueError):
                            value = _output_tensor(feature_layer(batch_x))
                        else:
                            value = _output_tensor(feature_layer(self.model, batch_x))
                    else:
                        _call_model(self.model, batch_x)
                        if not captured:
                            raise ValueError("the selected layer did not run during forward")
                        value = captured[-1]
                    features.append(value.reshape(value.shape[0], -1))
        finally:
            if handle is not None:
                handle.remove()
        if not features:
            raise ValueError("X must contain at least one sample")
        return _tensor_to_numpy(torch.cat(features, dim=0))

    def predict_with_uncertainty(
        self, X, samples: int = 20, dropout_rate: float | None = None,
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return MC-dropout output mean and standard deviation."""
        return predict_with_mc_dropout(
            self.model, X, samples=samples, dropout_rate=dropout_rate,
            batch_size=batch_size, device=str(self.device),
        )

    def save(self, path: str | Path) -> None:
        torch = require("torch")
        destination = Path(path)
        if not destination.parent.is_dir():
            raise FileNotFoundError(f"checkpoint directory does not exist: {destination.parent}")
        checkpoint = {
            "format": "oncoverse.torch.checkpoint", "version": 1,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": None if self.scheduler is None else self.scheduler.state_dict(),
            "epoch": self.epoch, "history": _safe_value(self.history),
            "metadata": _safe_value(self.metadata), "loss_name": self.loss_name,
            "optimizer_name": self.optimizer_name, "seed": self.seed,
        }
        torch.save(checkpoint, destination)

    @classmethod
    def load(
        cls,
        path: str | Path,
        model: Any,
        *,
        loss: str | Callable | None = None,
        optimizer: str | Any | None = None,
        scheduler: Callable | Any | None = None,
        device: str | None = "cpu",
        map_location: str | None = None,
        strict: bool = True,
        **kwargs,
    ):
        checkpoint = load_torch_checkpoint(path, map_location=map_location or device or "cpu")
        if loss is None:
            loss = checkpoint.get("loss_name")
            if loss not in cls._LOSSES:
                raise ValueError("this checkpoint used a callable loss; pass loss=... when loading")
        adapter = cls(
            model,
            loss=loss,
            optimizer=checkpoint.get("optimizer_name", "adam") if optimizer is None else optimizer,
            scheduler=scheduler,
            device=device,
            metadata=checkpoint["metadata"],
            seed=checkpoint.get("seed"),
            **kwargs,
        )
        adapter.model.load_state_dict(checkpoint["model_state"], strict=strict)
        adapter.optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint["scheduler_state"] is not None:
            if adapter.scheduler is None:
                raise ValueError("this checkpoint contains scheduler state; pass scheduler=...")
            adapter.scheduler.load_state_dict(checkpoint["scheduler_state"])
        adapter.epoch = checkpoint["epoch"]
        adapter.history = checkpoint["history"]
        return adapter


register_adapter("torch", TorchModelAdapter)


def load_torch_checkpoint(path: str | Path, *, map_location: str | None = "cpu") -> dict[str, Any]:
    """Load an OncoVerse torch checkpoint with weights-only deserialization."""
    torch = require("torch")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {source}")
    checkpoint = torch.load(source, map_location=map_location or "cpu", weights_only=True)
    required = ("model_state", "optimizer_state", "scheduler_state", "epoch", "history", "metadata")
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != "oncoverse.torch.checkpoint":
        raise ValueError("not an OncoVerse torch checkpoint")
    if checkpoint.get("version") != 1 or any(key not in checkpoint for key in required):
        raise ValueError("unsupported or incomplete OncoVerse torch checkpoint")
    if not isinstance(checkpoint["model_state"], dict) or not isinstance(checkpoint["optimizer_state"], dict):
        raise ValueError("checkpoint model and optimizer states must be dictionaries")
    if not isinstance(checkpoint["epoch"], int) or checkpoint["epoch"] < 0:
        raise ValueError("checkpoint epoch must be a non-negative integer")
    if not isinstance(checkpoint["history"], list) or not isinstance(checkpoint["metadata"], dict):
        raise ValueError("checkpoint history and metadata have invalid types")
    return checkpoint


def train_model(
    model: Any, X, y, *, epochs: int = 1, batch_size: int = 32,
    shuffle: bool = True, learning_rate: float = 1e-3,
    clip_grad: float | None = None, seed: int | None = None, **kwargs,
) -> TorchModelAdapter:
    """Construct a TorchModelAdapter and fit it in one call."""
    return TorchModelAdapter(model, seed=seed, **kwargs).fit(
        X, y, epochs=epochs, batch_size=batch_size, shuffle=shuffle,
        learning_rate=learning_rate, clip_grad=clip_grad, seed=seed,
    )


def predict_with_mc_dropout(
    model: Any,
    X,
    samples: int = 20,
    dropout_rate: float | None = None,
    batch_size: int = 32,
    device: str | None = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Return CPU mean and standard deviation over stochastic dropout passes."""
    torch = require("torch")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    samples = _positive_int(samples, "samples")
    batch_size = _positive_int(batch_size, "batch_size")
    if dropout_rate is not None and (
        not isinstance(dropout_rate, Real) or not np.isfinite(dropout_rate)
        or not 0 <= dropout_rate < 1
    ):
        raise ValueError("dropout_rate must be in [0, 1)")
    resolved = _resolve_device(device)
    model.to(resolved)
    dropout_types = (
        torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.Dropout3d,
        torch.nn.AlphaDropout, torch.nn.FeatureAlphaDropout,
    )
    dropout_modules = [module for module in model.modules() if isinstance(module, dropout_types)]
    original_training = {module: module.training for module in model.modules()}
    original_rates = {module: module.p for module in dropout_modules}
    loader = make_dataloader(X, batch_size=batch_size, device=str(resolved))
    total = squares = None
    try:
        model.eval()
        for module in dropout_modules:
            module.train()
            if dropout_rate is not None:
                module.p = float(dropout_rate)
        with torch.inference_mode():
            for _ in range(samples):
                outputs = []
                for batch in loader:
                    batch_x = batch[0] if isinstance(batch, (tuple, list)) else batch
                    parameter = next(model.parameters(), None)
                    if parameter is not None:
                        batch_x = batch_x.to(device=parameter.device, dtype=parameter.dtype)
                    outputs.append(_output_tensor(_call_model(model, batch_x)))
                output = torch.cat(outputs, dim=0)
                total = output if total is None else total + output
                squares = output.square() if squares is None else squares + output.square()
    finally:
        for module, training in original_training.items():
            module.training = training
        for module, rate in original_rates.items():
            module.p = rate
    mean = total / samples
    variance = (squares / samples - mean.square()).clamp_min(0)
    return _tensor_to_numpy(mean), _tensor_to_numpy(variance.sqrt())


class TorchMetrics:
    """Stateful torchmetrics wrapper with update, compute, and reset methods."""

    _ALIASES = {
        "accuracy": ("classification", "MulticlassAccuracy", True),
        "binary_accuracy": ("classification", "BinaryAccuracy", False),
        "multiclass_accuracy": ("classification", "MulticlassAccuracy", True),
        "mse": ("regression", "MeanSquaredError", False),
        "mean_squared_error": ("regression", "MeanSquaredError", False),
        "mae": ("regression", "MeanAbsoluteError", False),
        "mean_absolute_error": ("regression", "MeanAbsoluteError", False),
        "auc": ("classification", "AUROC", False),
        "auroc": ("classification", "AUROC", False),
        "f1": ("classification", "F1Score", False),
        "precision": ("classification", "Precision", False),
        "recall": ("classification", "Recall", False),
    }

    def __init__(
        self, metric: str | Any, *, num_classes: int | None = None,
        device: str | None = "auto", **kwargs,
    ):
        torch = require("torch")
        classification = None
        if isinstance(metric, str):
            if not metric:
                raise ValueError("metric must not be empty")
            key = metric.lower().replace("-", "_")
            if key in self._ALIASES:
                module, class_name, classification = self._ALIASES[key]
                path = f"{module}.{class_name}"
            elif "." in metric:
                path = metric
                classification = path.startswith("classification.")
            elif metric in {
                "MeanSquaredError", "MeanAbsoluteError", "PearsonCorrCoef",
                "SpearmanCorrCoef", "R2Score",
            }:
                path = f"regression.{metric}"
                classification = False
            else:
                path = f"classification.{metric}"
                classification = True
            class_name = path.rsplit(".", 1)[-1]
            if num_classes is not None and classification and class_name != "BinaryAccuracy":
                kwargs.setdefault("num_classes", _positive_int(num_classes, "num_classes", minimum=2))
            metric = import_api("torchmetrics", path)(**kwargs)
        elif num_classes is not None:
            raise ValueError("num_classes is only supported with a metric class name")
        if not all(hasattr(metric, name) for name in ("update", "compute", "reset", "to")):
            raise TypeError("metric must be a torchmetrics metric or metric class name")
        self.metric = metric.to(_resolve_device(device))
        self.classification = classification
        self.device = self.metric.device

    def update(self, y_true: Any, y_pred: Any):
        """Accumulate one batch and return this wrapper."""
        torch = require("torch")
        truth = to_numpy(y_true)
        prediction = to_numpy(y_pred)
        if self.classification is None:
            name = type(self.metric).__name__.lower()
            self.classification = "classification" in type(self.metric).__module__ or any(
                token in name for token in ("accuracy", "auc", "auroc", "f1", "precision", "recall")
            )
        dtype = torch.long if self.classification else torch.float32
        target = torch.as_tensor(truth, dtype=dtype, device=self.device)
        values = torch.as_tensor(prediction, dtype=torch.float32, device=self.device)
        self.metric.update(values, target)
        return self

    def compute(self):
        """Return the accumulated scalar or CPU NumPy array."""
        value = self.metric.compute().detach().cpu()
        try:
            array = value.numpy()
        except TypeError:
            array = value.float().numpy()
        return float(array) if array.ndim == 0 else np.array(array, copy=True)

    def reset(self):
        """Clear accumulated metric state."""
        self.metric.reset()
        return self

    def __call__(self, y_true: Any, y_pred: Any):
        return self.update(y_true, y_pred).compute()


def torchmetrics_metric(
    name: str, y_true: Any, y_pred: Any, *, num_classes: int | None = None,
    device: str | None = "auto", **kwargs,
):
    """Evaluate a fresh stateful torchmetrics metric."""
    return TorchMetrics(
        name, num_classes=num_classes, device=device, **kwargs
    ).update(y_true, y_pred).compute()


__all__ = [
    "ArrayDataset", "NumpyDataset", "TorchMetrics", "TorchModelAdapter",
    "load_torch_checkpoint", "make_dataloader", "predict_with_mc_dropout",
    "torchmetrics_metric", "train_model",
]
