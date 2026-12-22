"""Shared modality dataset contracts and explicit sample-alignment utilities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from ...core.exceptions import DataValidationError


def _ids(values: Any, n_samples: int, name: str, *, unique: bool, allow_missing: bool) -> tuple[Any, ...] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)) or np.isscalar(values):
        raise DataValidationError(f"{name} must be a sequence with one value per sample")
    try:
        result = tuple(value.item() if isinstance(value, np.generic) else value for value in values)
    except TypeError as exc:
        raise DataValidationError(f"{name} must be a sequence with one value per sample") from exc
    if len(result) != n_samples:
        raise DataValidationError(f"{name} has {len(result)} values but data has {n_samples} samples")
    for value in result:
        try:
            missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            missing = False
        if missing and not allow_missing:
            raise DataValidationError(f"{name} must not contain missing values")
        try:
            hash(value)
        except TypeError as exc:
            raise DataValidationError(f"{name} values must be hashable") from exc
    if unique and len(set(result)) != len(result):
        raise DataValidationError(f"{name} values must be unique")
    return result


def _metadata_frame(metadata: Any, n_samples: int) -> pd.DataFrame:
    if metadata is None:
        frame = pd.DataFrame(index=pd.RangeIndex(n_samples))
    elif isinstance(metadata, pd.DataFrame):
        frame = metadata.copy(deep=True)
    elif isinstance(metadata, Mapping):
        if all(np.isscalar(value) for value in metadata.values()):
            frame = pd.DataFrame({key: [value] * n_samples for key, value in metadata.items()})
        else:
            try:
                frame = pd.DataFrame(metadata)
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"metadata must be tabular: {exc}") from exc
    else:
        try:
            frame = pd.DataFrame(metadata)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"metadata must be tabular: {exc}") from exc
    if len(frame) != n_samples:
        raise DataValidationError(f"metadata has {len(frame)} rows but data has {n_samples} samples")
    if not frame.index.is_unique:
        raise DataValidationError("metadata index must be unique")
    if not frame.columns.is_unique:
        raise DataValidationError("metadata column names must be unique")
    return frame


def _column_ids(frame: pd.DataFrame, name: str) -> tuple[Any, ...] | None:
    return tuple(frame[name].tolist()) if name in frame.columns else None


@dataclass(frozen=True)
class AlignmentInfo:
    """Canonical sample, subject, and session identifiers for one modality."""

    sample_ids: tuple[Any, ...]
    subject_ids: tuple[Any, ...] | None
    session_ids: tuple[Any, ...] | None
    metadata: pd.DataFrame

    @property
    def n_samples(self) -> int:
        return len(self.sample_ids)

    @property
    def n_subjects(self) -> int | None:
        return None if self.subject_ids is None else len(set(self.subject_ids))

    @property
    def n_sessions(self) -> int | None:
        return None if self.session_ids is None else len(set(self.session_ids))

    def keys(self, by: str = "sample") -> tuple[tuple[Any, ...], ...]:
        if by == "sample":
            return tuple((value,) for value in self.sample_ids)
        if by == "subject":
            if self.subject_ids is None:
                raise DataValidationError("subject IDs are required for subject alignment")
            if any(bool(pd.isna(value)) for value in self.subject_ids):
                raise DataValidationError("subject IDs must not contain missing values for alignment")
            return tuple((value,) for value in self.subject_ids)
        if by == "subject_session":
            if self.subject_ids is None or self.session_ids is None:
                raise DataValidationError("subject and session IDs are required for subject_session alignment")
            if any(bool(pd.isna(value)) for value in (*self.subject_ids, *self.session_ids)):
                raise DataValidationError("subject and session IDs must not contain missing values for alignment")
            return tuple(zip(self.subject_ids, self.session_ids))
        raise DataValidationError("alignment must be 'sample', 'subject', or 'subject_session'")


def build_alignment(
    n_samples: int,
    *,
    metadata: Any = None,
    sample_ids: Any = None,
    subject_ids: Any = None,
    session_ids: Any = None,
    use_metadata_index: bool = False,
) -> AlignmentInfo:
    """Normalize and validate identifiers without changing native feature data."""
    if n_samples < 1:
        raise DataValidationError("a modality dataset must contain at least one sample")
    frame = _metadata_frame(metadata, n_samples)
    if sample_ids is None:
        sample_ids = _column_ids(frame, "sample_id")
    if subject_ids is None:
        subject_ids = _column_ids(frame, "subject_id")
    if session_ids is None:
        session_ids = _column_ids(frame, "session_id")
    if sample_ids is None:
        if use_metadata_index and not frame.index.equals(pd.RangeIndex(n_samples)):
            sample_ids = tuple(frame.index.tolist())
        else:
            sample_ids = tuple(f"sample_{index}" for index in range(n_samples))
    normalized_samples = _ids(sample_ids, n_samples, "sample_ids", unique=True, allow_missing=False)
    normalized_subjects = _ids(subject_ids, n_samples, "subject_ids", unique=False, allow_missing=True)
    normalized_sessions = _ids(session_ids, n_samples, "session_ids", unique=False, allow_missing=True)
    assert normalized_samples is not None
    for column, values in (
        ("sample_id", normalized_samples),
        ("subject_id", normalized_subjects),
        ("session_id", normalized_sessions),
    ):
        if values is None:
            continue
        if column in frame.columns:
            existing = _ids(_column_ids(frame, column), n_samples, column, unique=column == "sample_id", allow_missing=column != "sample_id")
            if tuple(existing or ()) != tuple(values):
                raise DataValidationError(f"explicit IDs disagree with metadata column {column!r}")
        frame[column] = list(values)
    return AlignmentInfo(normalized_samples, normalized_subjects, normalized_sessions, frame)


def dataset_alignment(dataset: Any) -> AlignmentInfo:
    """Return alignment metadata from a modality, view, or plain Dataset."""
    if isinstance(dataset, AlignmentInfo):
        return dataset
    if hasattr(dataset, "alignment") and isinstance(dataset.alignment, AlignmentInfo):
        return dataset.alignment
    sample_ids = getattr(dataset, "sample_ids", None)
    subject_ids = getattr(dataset, "subject_ids", None)
    session_ids = getattr(dataset, "session_ids", None)
    metadata = getattr(dataset, "metadata", None)
    try:
        n_samples = len(dataset)
    except TypeError as exc:
        raise DataValidationError("modality data must be sized or implement torch Dataset") from exc
    if sample_ids is None and not isinstance(metadata, (pd.DataFrame, Mapping, type(None))):
        metadata = None
    return build_alignment(
        n_samples,
        metadata=metadata,
        sample_ids=sample_ids,
        subject_ids=subject_ids,
        session_ids=session_ids,
    )


class ModalityDataset(Dataset):
    """Base Dataset preserving native data, tabular metadata, and alignment IDs."""

    modality = "base"

    def __init__(
        self,
        native_data: Any,
        *,
        n_samples: int | None = None,
        metadata: Any = None,
        sample_ids: Any = None,
        subject_ids: Any = None,
        session_ids: Any = None,
        attrs: Mapping[str, Any] | None = None,
        use_metadata_index: bool = False,
    ) -> None:
        if n_samples is None:
            try:
                inferred = len(native_data)
            except TypeError as exc:
                raise DataValidationError("native modality data must be sized or n_samples must be supplied") from exc
            count = inferred
        else:
            count = n_samples
        if not isinstance(count, Integral) or isinstance(count, (bool, np.bool_)) or count < 1:
            raise DataValidationError("n_samples must be a positive integer")
        if attrs is not None and not isinstance(attrs, Mapping):
            raise DataValidationError("attrs must be a mapping or None")
        self.native_data = native_data
        self.attrs = dict(attrs or {})
        self.alignment = build_alignment(
            int(count),
            metadata=metadata,
            sample_ids=sample_ids,
            subject_ids=subject_ids,
            session_ids=session_ids,
            use_metadata_index=use_metadata_index,
        )
        self.metadata = self.alignment.metadata

    @property
    def n_samples(self) -> int:
        return self.alignment.n_samples

    @property
    def sample_ids(self) -> tuple[Any, ...]:
        return self.alignment.sample_ids

    @property
    def subject_ids(self) -> tuple[Any, ...] | None:
        return self.alignment.subject_ids

    @property
    def session_ids(self) -> tuple[Any, ...] | None:
        return self.alignment.session_ids

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError

    def alignment_keys(self, by: str = "sample") -> tuple[tuple[Any, ...], ...]:
        return self.alignment.keys(by)

    def validate_alignment(self, other: Any, *, by: str = "sample", allow_reorder: bool = False) -> bool:
        """Validate exact key order, or key equality when reordering is allowed."""
        if not isinstance(allow_reorder, (bool, np.bool_)):
            raise DataValidationError("allow_reorder must be boolean")
        left = self.alignment.keys(by)
        right = dataset_alignment(other).keys(by)
        if left == right:
            return True
        if allow_reorder and len(left) == len(set(left)) and set(left) == set(right):
            return True
        raise DataValidationError(f"modalities are not aligned by {by}")

    def describe(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "n_samples": self.n_samples,
            "n_subjects": self.alignment.n_subjects,
            "n_sessions": self.alignment.n_sessions,
            "native_type": type(self.native_data).__name__,
            "metadata_columns": [str(column) for column in self.metadata.columns],
        }


class ArrayDataset(ModalityDataset):
    """Generic first-axis sample container for arrays, frames, or native records."""

    modality = "array"

    def __init__(self, data: Any, *, transform: Any = None, **kwargs: Any) -> None:
        if isinstance(data, (str, bytes)) or np.isscalar(data):
            raise DataValidationError("ArrayDataset requires a non-scalar sample collection")
        if transform is not None and not callable(transform):
            raise DataValidationError("transform must be callable or None")
        metadata_has_ids = False
        if kwargs.get("metadata") is None and isinstance(data, pd.DataFrame):
            id_columns = [column for column in ("sample_id", "subject_id", "session_id") if column in data.columns]
            if id_columns:
                kwargs["metadata"] = data[id_columns].copy()
        if isinstance(kwargs.get("metadata"), pd.DataFrame):
            metadata_has_ids = "sample_id" in kwargs["metadata"].columns
        elif isinstance(kwargs.get("metadata"), Mapping):
            metadata_has_ids = "sample_id" in kwargs["metadata"]
        custom_index = isinstance(data, pd.DataFrame) and not data.index.equals(pd.RangeIndex(len(data)))
        if kwargs.get("sample_ids") is None and isinstance(data, pd.DataFrame) and "sample_id" in data.columns:
            kwargs["sample_ids"] = tuple(data["sample_id"].tolist())
            metadata_has_ids = True
        self.positional_ids = kwargs.get("sample_ids") is None and not metadata_has_ids and not custom_index
        kwargs.setdefault("use_metadata_index", True)
        super().__init__(data, **kwargs)
        self.transform = transform

    @property
    def shape(self) -> tuple[int, ...]:
        if isinstance(self.native_data, pd.DataFrame):
            return tuple(self.native_data.shape)
        return tuple(np.asarray(self.native_data).shape)

    def __getitem__(self, index: int) -> Any:
        if not isinstance(index, Integral) or isinstance(index, (bool, np.bool_)):
            raise TypeError("dataset indices must be integers")
        normalized = int(index)
        if normalized < 0:
            normalized += self.n_samples
        if not 0 <= normalized < self.n_samples:
            raise IndexError("dataset index out of range")
        value = self.native_data.iloc[normalized].to_numpy() if isinstance(self.native_data, pd.DataFrame) else self.native_data[normalized]
        if isinstance(value, np.ndarray):
            value = value.copy()
        return self.transform(value) if self.transform is not None else value


class DatasetView(ModalityDataset):
    """A synchronized view that delegates transforms to an independent dataset."""

    def __init__(
        self,
        dataset: ModalityDataset,
        indices: Sequence[int],
        *,
        attrs: Mapping[str, Any] | None = None,
        metadata: Any = None,
        sample_ids: Any = None,
        subject_ids: Any = None,
        session_ids: Any = None,
    ) -> None:
        if not isinstance(dataset, ModalityDataset):
            raise DataValidationError("DatasetView requires a ModalityDataset")
        try:
            raw = list(indices)
        except TypeError as exc:
            raise DataValidationError("indices must be an integer sequence") from exc
        if not raw or any(not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) for value in raw):
            raise DataValidationError("indices must be a non-empty integer sequence")
        normalized = np.asarray(raw, dtype=np.int64)
        if np.any(normalized < 0) or np.any(normalized >= len(dataset)):
            raise DataValidationError("dataset view indices are out of range")
        if len(set(normalized.tolist())) != len(normalized):
            raise DataValidationError("dataset view indices must be unique")
        native = dataset.native_data
        if isinstance(native, pd.DataFrame):
            native_subset = native.iloc[normalized].copy()
        elif isinstance(native, np.ndarray):
            native_subset = native[normalized].copy()
        elif isinstance(native, (list, tuple)):
            native_subset = type(native)(native[int(index)] for index in normalized)
        else:
            native_subset = native
        selected_metadata = dataset.metadata.iloc[normalized].copy() if metadata is None else metadata
        selected_samples = tuple(dataset.sample_ids[int(index)] for index in normalized) if sample_ids is None else sample_ids
        selected_subjects = None if dataset.subject_ids is None else tuple(dataset.subject_ids[int(index)] for index in normalized)
        if subject_ids is not None:
            selected_subjects = subject_ids
        selected_sessions = None if dataset.session_ids is None else tuple(dataset.session_ids[int(index)] for index in normalized)
        if session_ids is not None:
            selected_sessions = session_ids
        super().__init__(
            native_subset,
            n_samples=len(normalized),
            metadata=selected_metadata,
            sample_ids=selected_samples,
            subject_ids=selected_subjects,
            session_ids=selected_sessions,
            attrs={**dataset.attrs, **(attrs or {}), "view_of": type(dataset).__name__},
        )
        self.source_dataset = dataset
        self.original_indices = normalized
        self.modality = dataset.modality

    def __getitem__(self, index: int) -> Any:
        return self.source_dataset[int(self.original_indices[index])]

    @property
    def targets(self) -> np.ndarray | None:
        """Return source targets in view order, when the source exposes them."""
        targets = getattr(self.source_dataset, "targets", None)
        if targets is None:
            targets = getattr(self.source_dataset, "y", None)
        if targets is None:
            return None
        try:
            values = np.asarray(targets)
        except (TypeError, ValueError) as exc:
            raise DataValidationError("dataset targets must be a regular array") from exc
        if values.ndim not in (1, 2) or len(values) != len(self.source_dataset):
            raise DataValidationError("dataset targets must align with source samples")
        return values[self.original_indices].copy()

    @property
    def y(self) -> np.ndarray | None:
        return self.targets

    def __getattr__(self, name: str) -> Any:
        source = self.__dict__.get("source_dataset")
        if source is None:
            raise AttributeError(name)
        return getattr(source, name)


__all__ = ["AlignmentInfo", "ArrayDataset", "DatasetView", "ModalityDataset", "build_alignment", "dataset_alignment"]
