"""Synchronized multimodal datasets that keep modality boundaries intact."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from ...core.exceptions import DataValidationError
from ..signals import SignalArray
from .base import AlignmentInfo, ArrayDataset, DatasetView, ModalityDataset, build_alignment, dataset_alignment
from .imaging import ImageDataset
from .sequence import MolecularDataset, SequenceDataset
from .tabular import ClinicalDataset, TabularDataset
from .timeseries import TimeSeriesDataset


_RESERVED_NAMES = {"target", "__metadata__"}
_ALIGNMENT_MODES = {"sample", "subject", "subject_session"}


def _dataset_targets(dataset: Any) -> np.ndarray | None:
    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = getattr(dataset, "y", None)
    return None if targets is None else np.asarray(targets)


def _validate_targets(targets: Any, n_samples: int) -> np.ndarray:
    try:
        values = np.asarray(targets)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("targets must be a regular one- or two-dimensional array") from exc
    if values.ndim not in (1, 2) or len(values) != n_samples or values.size == 0:
        raise DataValidationError("targets must be non-empty and align with synchronized samples")
    if values.dtype.kind in "fc" and not np.isfinite(values).all():
        raise DataValidationError("targets must not contain missing or infinite values")
    if values.dtype.kind == "O":
        for value in values.flat:
            if bool(pd.isna(value)):
                raise DataValidationError("targets must not contain missing values")
    return values.copy()


class _DatasetProxy(ModalityDataset):
    """Expose any torch Dataset through the common alignment/view contract."""

    def __init__(self, dataset: Dataset) -> None:
        if not isinstance(dataset, Dataset):
            raise DataValidationError("modality datasets must implement torch.utils.data.Dataset")
        alignment = dataset_alignment(dataset)
        native = getattr(dataset, "X", getattr(dataset, "native_data", None))
        super().__init__(
            native,
            n_samples=alignment.n_samples,
            metadata=alignment.metadata,
            sample_ids=alignment.sample_ids,
            subject_ids=alignment.subject_ids,
            session_ids=alignment.session_ids,
            attrs={"wrapped_dataset": type(dataset).__name__},
        )
        self.dataset = dataset
        self.modality = str(getattr(dataset, "modality", "dataset"))

    def __getitem__(self, index: int) -> Any:
        return self.dataset[index]

    def __getattr__(self, name: str) -> Any:
        dataset = self.__dict__.get("dataset")
        if dataset is None:
            raise AttributeError(name)
        return getattr(dataset, name)


def _build_spec(spec: Any, defaults: Mapping[str, Any]) -> Any:
    if isinstance(spec, Dataset):
        return spec
    if not isinstance(spec, Mapping) or not any(key in spec for key in ("type", "kind", "data", "records", "path", "counts")):
        return ArrayDataset(spec, **{key: value for key, value in defaults.items() if key in {"metadata", "sample_ids", "subject_ids", "session_ids", "attrs"}})
    options = dict(spec)
    if "type" in options and "kind" in options:
        raise DataValidationError("modality configuration cannot contain both type and kind")
    kind = str(options.pop("type", options.pop("kind", "array"))).lower().replace("-", "_")
    data = options.pop("data", None)
    if "records" in options:
        if data is not None:
            raise DataValidationError("supply data or records, not both")
        data = options.pop("records")
    if "counts" in options:
        if data is not None:
            raise DataValidationError("supply data or counts, not both")
        data = options.pop("counts")
    path = options.pop("path", None)
    if path is not None:
        if data is not None:
            raise DataValidationError("supply inline data or a local path, not both")
        data = path
    if data is None:
        raise DataValidationError("modality configuration requires data, records, counts, or path")
    for key in ("metadata", "sample_ids", "subject_ids", "session_ids", "attrs"):
        if key not in options and key in defaults:
            options[key] = defaults[key]
    if kind in {"array", "generic"}:
        return ArrayDataset(data, **options)
    if kind in {"tabular", "clinical"}:
        constructor = ClinicalDataset if kind == "clinical" else TabularDataset
        return constructor(data, **options)
    if kind in {"image", "imaging"}:
        return ImageDataset(data, **options)
    if kind in {"sequence", "fasta", "biological_sequence"}:
        if path is not None:
            return SequenceDataset.from_fasta(path, **options)
        return SequenceDataset(data, **options)
    if kind in {"molecular", "genomics", "genomic"}:
        return MolecularDataset(data, **options)
    if kind in {"timeseries", "time_series", "eeg", "signal"}:
        return TimeSeriesDataset(data, **options)
    raise DataValidationError(f"unknown modality type {kind!r}")


def _apply_container_metadata(dataset: ModalityDataset, defaults: Mapping[str, Any]) -> ModalityDataset:
    supplied = any(defaults.get(key) is not None for key in ("metadata", "sample_ids", "subject_ids", "session_ids"))
    if not supplied:
        return dataset
    info = build_alignment(
        len(dataset),
        metadata=defaults.get("metadata"),
        sample_ids=defaults.get("sample_ids") if defaults.get("sample_ids") is not None else dataset.sample_ids,
        subject_ids=defaults.get("subject_ids") if defaults.get("subject_ids") is not None else dataset.subject_ids,
        session_ids=defaults.get("session_ids") if defaults.get("session_ids") is not None else dataset.session_ids,
    )
    merged = dataset.metadata.copy()
    generated_samples = tuple(f"sample_{index}" for index in range(len(dataset)))
    if defaults.get("sample_ids") is not None and dataset.sample_ids != info.sample_ids and dataset.sample_ids != generated_samples:
        raise DataValidationError("container sample_ids disagree with modality sample_ids")
    if defaults.get("subject_ids") is not None and dataset.subject_ids is not None and dataset.subject_ids != info.subject_ids:
        raise DataValidationError("container subject_ids disagree with modality subject_ids")
    if defaults.get("session_ids") is not None and dataset.session_ids is not None and dataset.session_ids != info.session_ids:
        raise DataValidationError("container session_ids disagree with modality session_ids")
    merged["sample_id"] = list(info.sample_ids)
    if info.subject_ids is not None:
        merged["subject_id"] = list(info.subject_ids)
    if info.session_ids is not None:
        merged["session_id"] = list(info.session_ids)
    for column in info.metadata.columns:
        if column in {"sample_id", "subject_id", "session_id"}:
            continue
        if column in merged.columns and not merged[column].equals(info.metadata[column]):
            raise DataValidationError(f"container metadata column {column!r} disagrees with modality metadata")
        merged[column] = info.metadata[column].to_numpy(copy=True)
    return DatasetView(
        dataset,
        range(len(dataset)),
        metadata=merged,
        sample_ids=info.sample_ids,
        subject_ids=info.subject_ids,
        session_ids=info.session_ids,
        attrs=defaults.get("attrs"),
    )


def _coerce_dataset(value: Any, defaults: Mapping[str, Any]) -> ModalityDataset:
    if isinstance(value, ModalityDataset):
        return _apply_container_metadata(value, defaults)
    if isinstance(value, Dataset):
        return _apply_container_metadata(_DatasetProxy(value), defaults)
    if isinstance(value, SignalArray):
        dataset = TimeSeriesDataset(value, **{key: item for key, item in defaults.items() if key in {"metadata", "sample_ids", "subject_ids", "session_ids", "attrs"}})
        return _apply_container_metadata(dataset, defaults)
    return _apply_container_metadata(_build_spec(value, defaults), defaults)


class MultimodalDataset(Dataset):
    """Synchronized mapping of modality names to independent datasets.

    Items are dictionaries such as ``{"clinical": tensor, "image": tensor}``;
    modalities are never flattened. Targets use the reserved ``"target"`` key and
    optional row metadata uses ``"__metadata__"``. By default, differently
    ordered modalities are safely reindexed by sample ID. Set ``reorder=False``
    to require identical order.
    """

    def __init__(
        self,
        modalities: Mapping[str, Any],
        *,
        targets: Any = None,
        task: str = "classification",
        alignment: str = "sample",
        reorder: bool = True,
        metadata: Any = None,
        sample_ids: Any = None,
        subject_ids: Any = None,
        session_ids: Any = None,
        return_targets: bool = True,
        return_metadata: bool = False,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(modalities, Mapping) or not modalities:
            raise DataValidationError("modalities must be a non-empty mapping")
        if any(not isinstance(name, str) or not name or name in _RESERVED_NAMES for name in modalities):
            raise DataValidationError("modality names must be non-empty and cannot use reserved keys")
        if alignment not in _ALIGNMENT_MODES:
            raise DataValidationError("alignment must be 'sample', 'subject', or 'subject_session'")
        if not isinstance(reorder, (bool, np.bool_)):
            raise DataValidationError("reorder must be boolean")
        if not isinstance(return_targets, (bool, np.bool_)) or not isinstance(return_metadata, (bool, np.bool_)):
            raise DataValidationError("return_targets and return_metadata must be boolean")
        if task not in {"classification", "regression"}:
            raise DataValidationError("task must be classification or regression")
        if attrs is not None and not isinstance(attrs, Mapping):
            raise DataValidationError("attrs must be a mapping or None")
        defaults = {
            "metadata": metadata,
            "sample_ids": sample_ids,
            "subject_ids": subject_ids,
            "session_ids": session_ids,
            "attrs": attrs,
        }
        sources = {name: _coerce_dataset(value, defaults) for name, value in modalities.items()}
        ordered_names = [name for name in sources if not getattr(sources[name], "positional_ids", False)]
        ordered_names.extend(name for name in sources if getattr(sources[name], "positional_ids", False))
        reference_name = ordered_names[0]
        reference_found = False
        for candidate_name in ordered_names:
            try:
                candidate_keys = dataset_alignment(sources[candidate_name]).keys(alignment)
            except DataValidationError:
                continue
            if len(set(candidate_keys)) == len(candidate_keys):
                reference_name = candidate_name
                reference_found = True
                break
        if not reference_found:
            raise DataValidationError(f"no modality provides unique {alignment} alignment keys")
        reference = dataset_alignment(sources[reference_name])
        reference_keys = reference.keys(alignment)
        synchronized: dict[str, ModalityDataset] = {}
        modality_metadata: dict[str, pd.DataFrame] = {}
        for name, source in sources.items():
            if getattr(source, "positional_ids", False) and len(source) == len(reference_keys):
                positional_metadata = source.metadata.copy()
                positional_metadata["sample_id"] = list(reference.sample_ids)
                if reference.subject_ids is not None:
                    positional_metadata["subject_id"] = list(reference.subject_ids)
                if reference.session_ids is not None:
                    positional_metadata["session_id"] = list(reference.session_ids)
                source = DatasetView(
                    source,
                    range(len(source)),
                    metadata=positional_metadata,
                    sample_ids=reference.sample_ids,
                    subject_ids=reference.subject_ids,
                    session_ids=reference.session_ids,
                )
            info = dataset_alignment(source)
            keys = info.keys(alignment)
            if len(set(keys)) != len(keys):
                raise DataValidationError(f"modality {name!r} has duplicate {alignment} alignment keys")
            if set(keys) != set(reference_keys):
                raise DataValidationError(f"modality {name!r} does not contain the same {alignment} keys as the reference modality")
            if keys == reference_keys:
                synchronized[name] = source
            else:
                if not reorder:
                    raise DataValidationError(f"modality {name!r} is out of order; set reorder=True to synchronize by {alignment}")
                positions = {key: index for index, key in enumerate(keys)}
                indices = [positions[key] for key in reference_keys]
                synchronized[name] = DatasetView(source, indices)
            modality_metadata[name] = synchronized[name].metadata.copy()
        container_alignment = build_alignment(
            len(reference_keys),
            metadata=metadata,
            sample_ids=reference.sample_ids,
            subject_ids=reference.subject_ids,
            session_ids=reference.session_ids,
        )
        inferred_targets: list[tuple[str, np.ndarray]] = []
        for name, source in synchronized.items():
            source_targets = _dataset_targets(source)
            if source_targets is not None:
                inferred_targets.append((name, source_targets))
        selected_targets = targets
        target_source: str | None = None
        if selected_targets is None and inferred_targets:
            target_source, selected_targets = inferred_targets[0]
            for name, candidate in inferred_targets[1:]:
                if candidate.shape != selected_targets.shape or not np.array_equal(candidate, selected_targets):
                    raise DataValidationError(f"modality {name!r} has targets that disagree with {target_source!r}")
        validated_targets = None if selected_targets is None else _validate_targets(selected_targets, len(reference_keys))
        if validated_targets is not None:
            for name, candidate in inferred_targets:
                if candidate.shape != validated_targets.shape or not np.array_equal(candidate, validated_targets):
                    raise DataValidationError(f"explicit targets disagree with targets from modality {name!r}")
        self.targets = validated_targets
        self.target_source = target_source
        self.modalities = synchronized
        self.native_data = dict(synchronized)
        self.modality_metadata = modality_metadata
        self.alignment = container_alignment
        self.metadata = container_alignment.metadata
        self.sample_ids = container_alignment.sample_ids
        self.subject_ids = container_alignment.subject_ids
        self.session_ids = container_alignment.session_ids
        self.task = task
        self.alignment_mode = alignment
        self.reorder = bool(reorder)
        self.return_targets = bool(return_targets)
        self.return_metadata = bool(return_metadata)
        self.attrs = dict(attrs or {})

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> MultimodalDataset:
        """Build synchronized datasets from declarative modality configurations."""
        if not isinstance(config, Mapping):
            raise DataValidationError("multimodal configuration must be a mapping")
        options = dict(config)
        if "modalities" not in options:
            raise DataValidationError("multimodal configuration requires a modalities mapping")
        specs = options.pop("modalities")
        if not isinstance(specs, Mapping) or not specs:
            raise DataValidationError("modalities configuration must be a non-empty mapping")
        defaults = {key: options[key] for key in ("metadata", "sample_ids", "subject_ids", "session_ids", "attrs") if key in options}
        built = {name: _build_spec(spec, defaults) for name, spec in specs.items()}
        return cls(built, **options)

    @property
    def modality_names(self) -> tuple[str, ...]:
        return tuple(self.modalities)

    @property
    def n_samples(self) -> int:
        return self.alignment.n_samples

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not isinstance(index, Integral) or isinstance(index, (bool, np.bool_)):
            raise TypeError("dataset indices must be integers")
        normalized = int(index)
        if normalized < 0:
            normalized += len(self)
        if not 0 <= normalized < len(self):
            raise IndexError("dataset index out of range")
        item: dict[str, Any] = {}
        for name, dataset in self.modalities.items():
            value = dataset[normalized]
            if _dataset_targets(dataset) is not None and isinstance(value, tuple) and len(value) == 2:
                value = value[0]
            item[name] = value
        if self.targets is not None and self.return_targets:
            item["target"] = self.targets[normalized].copy() if isinstance(self.targets[normalized], np.ndarray) else self.targets[normalized]
        if self.return_metadata:
            item["__metadata__"] = {
                "sample_id": self.sample_ids[normalized],
                "subject_id": None if self.subject_ids is None else self.subject_ids[normalized],
                "session_id": None if self.session_ids is None else self.session_ids[normalized],
                "metadata": self.metadata.iloc[normalized].to_dict(),
            }
        return item

    def subset(self, indices: Sequence[int]) -> MultimodalDataset:
        raw = list(indices)
        if not raw or any(not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) for value in raw):
            raise DataValidationError("subset indices must be a non-empty integer sequence")
        normalized = np.asarray(raw, dtype=np.int64)
        if np.any(normalized < 0) or np.any(normalized >= len(self)) or len(set(normalized.tolist())) != len(normalized):
            raise DataValidationError("subset indices must be unique and inside the dataset")
        views = {name: DatasetView(dataset, normalized) for name, dataset in self.modalities.items()}
        return MultimodalDataset(
            views,
            targets=None if self.targets is None else self.targets[normalized],
            task=self.task,
            alignment=self.alignment_mode,
            reorder=self.reorder,
            metadata=self.metadata.iloc[normalized].copy(),
            return_targets=self.return_targets,
            return_metadata=self.return_metadata,
            attrs=self.attrs,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "n_samples": len(self),
            "modality_names": list(self.modality_names),
            "alignment": self.alignment_mode,
            "n_subjects": self.alignment.n_subjects,
            "n_sessions": self.alignment.n_sessions,
            "has_targets": self.targets is not None,
            "modalities": {name: dataset.describe() for name, dataset in self.modalities.items()},
        }

    @staticmethod
    def collate_fn(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return collate_multimodal(batch)


def _collate(values: list[Any]) -> Any:
    if not values:
        raise DataValidationError("cannot collate an empty multimodal batch")
    try:
        import torch
    except ImportError as exc:
        raise DataValidationError("PyTorch is required for multimodal batching") from exc
    if all(isinstance(value, Mapping) for value in values):
        keys = list(values[0].keys())
        if any(list(value.keys()) != keys for value in values):
            raise DataValidationError("multimodal batch dictionaries have inconsistent keys")
        return {key: _collate([value[key] for value in values]) for key in keys}
    if all(isinstance(value, tuple) for value in values):
        lengths = {len(value) for value in values}
        if len(lengths) != 1:
            raise DataValidationError("tuple modality outputs must have consistent lengths")
        return tuple(_collate([value[index] for value in values]) for index in range(len(values[0])))
    if all(isinstance(value, torch.Tensor) for value in values):
        return torch.stack(values, dim=0)
    if all(isinstance(value, np.ndarray) for value in values):
        try:
            stacked = np.stack(values, axis=0)
        except ValueError as exc:
            raise DataValidationError("modality arrays must have compatible shapes within a batch") from exc
        if stacked.dtype.kind in "biuf":
            return torch.as_tensor(stacked)
        return [value.copy() for value in values]
    if all(value is None for value in values):
        return [None] * len(values)
    if all(isinstance(value, (str, bytes)) for value in values):
        return list(values)
    try:
        return torch.utils.data.default_collate(values)
    except (TypeError, ValueError, RuntimeError):
        return list(values)


def collate_multimodal(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate nested modality mappings while retaining native sequence records."""
    if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)) or not batch:
        raise DataValidationError("multimodal batch must be a non-empty sequence")
    if not all(isinstance(item, Mapping) for item in batch):
        raise DataValidationError("every multimodal batch item must be a mapping")
    return _collate(list(batch))


__all__ = ["MultimodalDataset", "collate_multimodal"]
