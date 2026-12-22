from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from ..core.exceptions import ExplainabilityError
from .explanations import Explanation


def _unwrap_model(model: Any) -> Any:
    """Unwrap OncoVerse model adapters without traversing estimator internals."""
    candidate = model
    seen: set[int] = set()
    for _ in range(12):
        if candidate is None or id(candidate) in seen:
            break
        seen.add(id(candidate))
        if getattr(candidate, "model_kind", None) not in {"sklearn", "torch"}:
            break
        wrapped = None
        for attribute in ("estimator", "model", "module"):
            value = getattr(candidate, attribute, None)
            if value is not None and value is not candidate:
                wrapped = value
                break
        if wrapped is None:
            break
        candidate = wrapped
    return candidate


def _normalize_modality(modality: str) -> str:
    if not isinstance(modality, str):
        raise ExplainabilityError("modality must be a string")
    normalized = modality.strip().lower().replace("-", "_")
    aliases = {
        "table": "tabular",
        "features": "tabular",
        "feature": "tabular",
        "image": "image",
        "images": "image",
        "vision": "image",
        "visual": "image",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"tabular", "image"}:
        raise ExplainabilityError(f"Unsupported modality {modality!r}; expected 'tabular' or 'image'")
    return normalized


def _to_numpy(values: Any) -> Any:
    if hasattr(values, "detach") and hasattr(values, "cpu"):
        return values.detach().cpu().numpy()
    if hasattr(values, "to_numpy"):
        return values.to_numpy()
    if type(values).__module__.startswith("scipy.sparse") and hasattr(values, "toarray"):
        return values.toarray()
    return values


def _feature_names(values: Any, *, expected: int) -> list[str] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise ValueError("feature_names must be a sequence of names, not a string")
    try:
        names = [str(name) for name in values]
    except TypeError as exc:
        raise ValueError("feature_names must be a sequence of names") from exc
    if len(names) != expected:
        raise ValueError(f"feature_names must contain exactly {expected} names")
    return names


class BaseExplainer(ABC):
    """Common compatibility checks for model-attribution methods."""

    modality: ClassVar[str] = "tabular"

    @abstractmethod
    def explain(self, *args: Any, **kwargs: Any) -> Explanation:
        """Compute attribution values for a compatible fitted model."""
        raise NotImplementedError

    def check_compatibility(self, model: Any, modality: str | None = None) -> bool:
        """Validate the modality and raise a domain error when it is unsupported."""
        if model is None:
            raise ExplainabilityError(f"{type(self).__name__} requires a model")
        expected = _normalize_modality(self.modality)
        if modality is not None:
            actual = _normalize_modality(modality)
            if actual != expected:
                raise ExplainabilityError(
                    f"{type(self).__name__} supports {expected} models/data only; "
                    f"received modality {actual!r}"
                )
        return True

    def _resolve_model(self, model: Any) -> Any:
        candidate = _unwrap_model(model)
        self.check_compatibility(candidate)
        return candidate


__all__ = ["BaseExplainer"]
