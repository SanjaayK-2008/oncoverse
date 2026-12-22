from __future__ import annotations

from typing import Any, Callable, Generic, TypeVar

from .exceptions import RegistryError

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, name: str):
        self.name = name
        self._items: dict[str, T] = {}
        self._metadata: dict[str, dict[str, Any]] = {}

    def register(self, name: str, item: T | None = None, *, replace: bool = False, **metadata: Any):
        def decorator(value: T) -> T:
            key = name.lower().strip()
            if not key:
                raise RegistryError(f"{self.name} registration requires a non-empty name")
            if key in self._items and not replace:
                raise RegistryError(f"{self.name} item already registered: {name}")
            self._items[key] = value
            self._metadata[key] = metadata
            return value
        return decorator(item) if item is not None else decorator

    def get(self, name: str) -> T:
        try:
            return self._items[name.lower().strip()]
        except KeyError as exc:
            available = ", ".join(self.names()) or "none"
            raise RegistryError(f"Unknown {self.name} item '{name}'. Available: {available}") from exc

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        factory: Callable[..., Any] = self.get(name)  # type: ignore[assignment]
        return factory(*args, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._items)

    def describe(self) -> dict[str, dict[str, Any]]:
        return {name: dict(self._metadata[name]) for name in self.names()}

    def __contains__(self, name: str) -> bool:
        return name.lower().strip() in self._items

    def __len__(self) -> int:
        return len(self._items)


MODEL_REGISTRY = Registry("model")
DATASET_REGISTRY = Registry("dataset")
PREPROCESSOR_REGISTRY = Registry("preprocessor")
LOSS_REGISTRY = Registry("loss")
METRIC_REGISTRY = Registry("metric")
EXPERIMENT_REGISTRY = Registry("experiment")
