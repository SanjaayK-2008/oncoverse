from __future__ import annotations

import inspect
from pathlib import Path
import re
from typing import Any, Iterable
from urllib.parse import unquote, urlparse

import numpy as np

from .conversion import to_numpy
from .deep import _move_to_device, _output_tensor, _positive_int, _resolve_device, _tensor_to_numpy
from .lazy import import_api, require


def _local_file(path: str | Path, kind: str) -> Path:
    text = str(path)
    if "://" in text and not text.startswith("file://"):
        raise ValueError(f"only local {kind} paths are supported; remote paths are disabled")
    if text.startswith("file://"):
        raw_path = unquote(urlparse(text).path)
        if len(raw_path) > 2 and raw_path.startswith("/") and raw_path[2] == ":":
            raw_path = raw_path[1:]
        source = Path(raw_path).expanduser()
    else:
        source = Path(text).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"local {kind} file does not exist: {source}")
    return source


def _local_model_path(local_path: str | Path) -> Path:
    text = str(local_path)
    if "://" in text:
        raise ValueError("only existing local model directories are supported; remote paths are disabled")
    path = Path(local_path).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"local model directory does not exist: {path}")
    return path


def _weights_enum(name: str, factory: Any) -> Any:
    parameter = inspect.signature(factory).parameters.get("weights")
    match = re.search(r"([A-Za-z_]\w*Weights)", str(getattr(parameter, "annotation", "")))
    if match is None:
        raise TypeError(f"could not resolve the local weights enum for torchvision model {name!r}")
    return import_api("torchvision", f"models.{match.group(1)}")


def _local_weights_file(weights: Any, weights_path: str | Path | None) -> Path:
    torch = require("torch")
    if weights_path is not None:
        return _local_file(weights_path, "weights")
    url = str(getattr(weights, "url", ""))
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return _local_file(url, "weights")
    if parsed.scheme in ("http", "https"):
        cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(parsed.path).name
        if cached.is_file():
            return cached
    raise ValueError(
        "non-None weights require an existing local weights_path or cached file; "
        "automatic downloads are disabled"
    )


def torchvision_model(
    name: str = "resnet18",
    weights: Any = None,
    num_classes: int | None = None,
    *,
    weights_path: str | Path | None = None,
    strict: bool = True,
    **kwargs,
):
    """Construct torchvision locally, optionally loading a local weights enum checkpoint."""
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a torchvision model name")
    if num_classes is not None:
        num_classes = _positive_int(num_classes, "num_classes")
    models = import_api("torchvision", "models")
    factory = getattr(models, name, None)
    if not callable(factory):
        raise ValueError(f"unknown torchvision model {name!r}")
    if weights is None and weights_path is not None:
        raise ValueError("weights_path requires a non-None weights enum")
    if weights is not None:
        enum = _weights_enum(name, factory)
        if not isinstance(weights, enum):
            raise TypeError(f"weights must be an instance of {enum.__name__}")
        source = _local_weights_file(weights, weights_path)
    kwargs.update(weights=None, progress=False)
    if num_classes is not None:
        kwargs["num_classes"] = num_classes
    model = factory(**kwargs)
    if weights is not None:
        torch = require("torch")
        state = torch.load(source, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model_state", state))
        if not isinstance(state, dict):
            raise ValueError("local torchvision weights must contain a state dictionary")
        model.load_state_dict(state, strict=strict)
    return model


def timm_model(
    name: str = "resnet18",
    num_classes: int | None = None,
    pretrained: bool = False,
    features_only: bool = False,
    **kwargs,
):
    """Construct a timm model without pretrained downloads."""
    if pretrained:
        raise ValueError("pretrained downloads are disabled; use pretrained=False")
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a timm model name")
    if num_classes is not None:
        num_classes = _positive_int(num_classes, "num_classes")
    if not isinstance(features_only, (bool, np.bool_)):
        raise ValueError("features_only must be boolean")
    kwargs.update(pretrained=False, features_only=bool(features_only))
    if num_classes is not None:
        kwargs["num_classes"] = num_classes
    return import_api("timm", "create_model")(name, **kwargs)


def extract_timm_features(model: Any, inputs: Any, *, device: str | None = "auto") -> np.ndarray:
    """Run timm forward_features and return a CPU NumPy feature array."""
    torch = require("torch")
    extractor = getattr(model, "forward_features", None)
    if not callable(extractor):
        raise TypeError("model must expose forward_features()")
    resolved = _resolve_device(device)
    model.to(resolved).eval()
    tensor = torch.as_tensor(to_numpy(inputs), device=resolved)
    parameter = next(model.parameters(), None)
    if parameter is not None:
        tensor = tensor.to(dtype=parameter.dtype)
    with torch.inference_mode():
        return _tensor_to_numpy(extractor(tensor))


def transformer_text_encoder(
    local_path: str | Path,
    task: str = "feature-extraction",
    *,
    local_files_only: bool = True,
    **kwargs,
):
    """Load AutoTokenizer and AutoModel from an existing local directory."""
    if task != "feature-extraction":
        raise ValueError("AutoModel supports the 'feature-extraction' task only")
    if not local_files_only:
        raise ValueError("remote transformer loading is disabled")
    path = _local_model_path(local_path)
    options = dict(kwargs)
    options.update(local_files_only=True, trust_remote_code=False)
    tokenizer = import_api("transformers", "AutoTokenizer").from_pretrained(path, **options)
    model = import_api("transformers", "AutoModel").from_pretrained(path, **options)
    model.eval()
    return tokenizer, model


def transformer_image_encoder(
    local_path: str | Path,
    *,
    local_files_only: bool = True,
    **kwargs,
):
    """Load AutoImageProcessor and AutoModel from an existing local directory."""
    if not local_files_only:
        raise ValueError("remote transformer loading is disabled")
    path = _local_model_path(local_path)
    options = dict(kwargs)
    options.update(local_files_only=True, trust_remote_code=False)
    processor = import_api("transformers", "AutoImageProcessor").from_pretrained(path, **options)
    model = import_api("transformers", "AutoModel").from_pretrained(path, **options)
    model.eval()
    return processor, model


def _text_list(texts: str | Iterable[str]) -> list[str]:
    values = [texts] if isinstance(texts, str) else list(texts)
    if not values or not all(isinstance(text, str) for text in values):
        raise ValueError("texts must contain at least one string")
    return values


def encode_transformer_text(
    tokenizer: Any,
    model: Any,
    texts: str | Iterable[str],
    *,
    batch_size: int = 32,
    max_length: int | None = 512,
    pooling: str = "mean",
    normalize: bool = False,
    device: str | None = "auto",
) -> np.ndarray:
    """Return CPU token embeddings using mean, CLS, or unpooled representations."""
    torch = require("torch")
    values = _text_list(texts)
    batch_size = _positive_int(batch_size, "batch_size")
    if pooling not in ("mean", "cls", "none"):
        raise ValueError("pooling must be 'mean', 'cls', or 'none'")
    if max_length is not None:
        max_length = _positive_int(max_length, "max_length")
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("normalize must be boolean")
    resolved = _resolve_device(device)
    model.to(resolved).eval()
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            encoded = tokenizer(
                values[start:start + batch_size], padding=True,
                truncation=max_length is not None, max_length=max_length,
                return_tensors="pt",
            )
            encoded = _move_to_device(encoded, resolved)
            hidden = _output_tensor(model(**encoded))
            if pooling == "cls":
                hidden = hidden[:, 0, :]
            elif pooling == "mean":
                mask = encoded.get("attention_mask") if isinstance(encoded, dict) else None
                if mask is None:
                    hidden = hidden.mean(dim=1)
                else:
                    weights = mask.unsqueeze(-1).to(dtype=hidden.dtype)
                    hidden = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
            if normalize:
                hidden = hidden / hidden.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            embeddings.append(hidden)
    return _tensor_to_numpy(torch.cat(embeddings, dim=0))


def infer_transformer_image(
    model: Any,
    processor: Any,
    images: Any,
    *,
    batch_size: int = 32,
    device: str | None = "auto",
) -> np.ndarray:
    """Return CPU last-hidden-state features for local image inputs."""
    torch = require("torch")
    batch_size = _positive_int(batch_size, "batch_size")
    if isinstance(images, np.ndarray) and images.ndim == 4:
        values = list(images)
    elif isinstance(images, (list, tuple)):
        values = list(images)
    else:
        values = [images]
    if not values:
        raise ValueError("images must not be empty")
    resolved = _resolve_device(device)
    model.to(resolved).eval()
    features = []
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            encoded = processor(images=values[start:start + batch_size], return_tensors="pt")
            encoded = _move_to_device(encoded, resolved)
            features.append(_output_tensor(model(**encoded)))
    return _tensor_to_numpy(torch.cat(features, dim=0))


class TransformerAdapter:
    """Inference adapter for locally loaded text or image transformer features."""

    def __init__(
        self, model: Any, *, tokenizer: Any = None, processor: Any = None,
        device: str | None = "auto",
    ):
        torch = require("torch")
        if not isinstance(model, torch.nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if (tokenizer is None) == (processor is None):
            raise ValueError("provide exactly one of tokenizer or processor")
        self.model, self.tokenizer, self.processor = model, tokenizer, processor
        self.device = _resolve_device(device)

    @classmethod
    def from_pretrained(cls, local_path: str | Path, modality: str = "text", **kwargs):
        """Load a local text or image transformer and wrap it for inference."""
        device = kwargs.pop("device", "auto")
        if modality == "text":
            tokenizer, model = transformer_text_encoder(local_path, **kwargs)
            return cls(model, tokenizer=tokenizer, device=device)
        if modality == "image":
            processor, model = transformer_image_encoder(local_path, **kwargs)
            return cls(model, processor=processor, device=device)
        raise ValueError("modality must be 'text' or 'image'")

    def extract_features(self, data: Any, **kwargs) -> np.ndarray:
        """Extract CPU features from text or image inputs."""
        kwargs.setdefault("device", str(self.device))
        if self.tokenizer is not None:
            return encode_transformer_text(self.tokenizer, self.model, data, **kwargs)
        return infer_transformer_image(self.model, self.processor, data, **kwargs)

    predict = extract_features


__all__ = [
    "TransformerAdapter", "encode_transformer_text", "extract_timm_features",
    "infer_transformer_image", "timm_model", "torchvision_model",
    "transformer_image_encoder", "transformer_text_encoder",
]
