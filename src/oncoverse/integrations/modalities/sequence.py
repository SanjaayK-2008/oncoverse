"""Biological sequence and molecular modality containers.

Biopython is only imported when FASTA parsing or sequence operations require it.
Native sequence strings and SeqRecord objects are retained by SequenceDataset.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import importlib
from typing import Any

import numpy as np
import pandas as pd

from ...core.exceptions import DataValidationError, DependencyError
from ..genomics import create_anndata
from ..lazy import OptionalDependencyError, require
from .base import ModalityDataset
from .tabular import TabularDataset


def _biopython(submodule: str) -> Any:
    """Import a Biopython submodule lazily with OncoVerse dependency errors."""
    try:
        require("biopython")
        return importlib.import_module(f"Bio.{submodule}")
    except (OptionalDependencyError, ImportError) as exc:
        raise DependencyError(f"Biopython is required for sequence operations: {exc}") from exc


def _is_record(value: Any) -> bool:
    return hasattr(value, "seq") and hasattr(value, "id")


def _sequence_text(record: Any) -> str:
    if isinstance(record, str):
        text = record
    elif _is_record(record):
        text = str(record.seq)
    else:
        raise DataValidationError("sequence records must be strings or Biopython SeqRecord objects")
    if not text or not text.strip():
        raise DataValidationError("sequence records must not be empty")
    return text


def _copy_record(record: Any) -> Any:
    return record.copy() if hasattr(record, "copy") else record


class SequenceDataset(ModalityDataset):
    """Dataset of native sequence records with FASTA/statistics convenience APIs."""

    modality = "sequence"

    def __init__(
        self,
        records: Any,
        *,
        metadata: Any = None,
        sample_ids: Any = None,
        subject_ids: Any = None,
        session_ids: Any = None,
        transform: Any = None,
        return_metadata: bool = False,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(records, (str, bytes)) or _is_record(records):
            values = [records]
        else:
            try:
                values = list(records)
            except TypeError as exc:
                raise DataValidationError("records must be a sequence string, SeqRecord, or iterable of records") from exc
        if not values:
            raise DataValidationError("sequence dataset must contain at least one record")
        for record in values:
            _sequence_text(record)
        if transform is not None and not callable(transform):
            raise DataValidationError("transform must be callable or None")
        if not isinstance(return_metadata, (bool, np.bool_)):
            raise DataValidationError("return_metadata must be boolean")
        if sample_ids is None and all(_is_record(record) and str(record.id) for record in values):
            sample_ids = [str(record.id) for record in values]
        self.records = list(values)
        self.transform = transform
        self.return_metadata = bool(return_metadata)
        super().__init__(
            self.records,
            metadata=metadata,
            sample_ids=sample_ids,
            subject_ids=subject_ids,
            session_ids=session_ids,
            attrs=attrs,
        )

    @classmethod
    def from_fasta(cls, path: Any, **kwargs: Any) -> SequenceDataset:
        """Parse a local FASTA file lazily through the existing genomics adapter."""
        try:
            records = list(_biopython("SeqIO").parse(path, "fasta"))
        except DependencyError:
            raise
        except (OSError, TypeError, ValueError) as exc:
            raise DataValidationError(f"FASTA parsing failed: {exc}") from exc
        return cls(records, **kwargs)

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(len(_sequence_text(record)) for record in self.records)

    def __getitem__(self, index: int) -> Any:
        if not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_)):
            raise TypeError("dataset indices must be integers")
        normalized = int(index)
        if normalized < 0:
            normalized += len(self)
        if not 0 <= normalized < len(self):
            raise IndexError("dataset index out of range")
        value = _copy_record(self.records[normalized])
        if self.transform is not None:
            try:
                value = self.transform(value)
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"sequence transform failed: {exc}") from exc
        if self.return_metadata:
            return {
                "sequence": value,
                "sample_id": self.sample_ids[normalized],
                "subject_id": None if self.subject_ids is None else self.subject_ids[normalized],
                "session_id": None if self.session_ids is None else self.session_ids[normalized],
                "metadata": self.metadata.iloc[normalized].to_dict(),
            }
        return value

    def statistics(self) -> pd.DataFrame:
        """Return sequence length, GC fraction, and residue counts with sample IDs."""
        seq_type = _biopython("Seq").Seq
        rows = []
        for record in self.records:
            text = str(seq_type(_sequence_text(record))).upper()
            gc_fraction = (text.count("G") + text.count("C")) / len(text)
            rows.append({
                "length": len(text),
                "gc_fraction": gc_fraction,
                "gc_percent": 100.0 * gc_fraction,
                "base_counts": dict(sorted(Counter(text).items())),
            })
        return pd.DataFrame(rows, index=pd.Index(self.sample_ids, name="sample_id"))

    def reverse_complement(self, index: int) -> str:
        seq = _biopython("Seq").Seq(_sequence_text(self.records[index]))
        return str(seq.reverse_complement())

    def translate(self, index: int, *, table: str = "Standard") -> str:
        seq = _biopython("Seq").Seq(_sequence_text(self.records[index]))
        if len(seq) % 3:
            raise DataValidationError("sequence length must be a multiple of three for translation")
        try:
            return str(seq.translate(table=table))
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"sequence translation failed: {exc}") from exc


class MolecularDataset(TabularDataset):
    """Sample-by-feature molecular matrix with optional count constraints."""

    modality = "molecular"

    def __init__(
        self,
        data: pd.DataFrame | np.ndarray,
        targets: Any = None,
        *,
        nonnegative: bool = True,
        integer_counts: bool = False,
        feature_names: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> None:
        if not isinstance(nonnegative, (bool, np.bool_)) or not isinstance(integer_counts, (bool, np.bool_)):
            raise DataValidationError("nonnegative and integer_counts must be boolean")
        values = data.to_numpy() if isinstance(data, pd.DataFrame) else np.asarray(data)
        if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
            raise DataValidationError("molecular data must contain finite real numeric values")
        if nonnegative and np.any(values < 0):
            raise DataValidationError("molecular values must be non-negative")
        if integer_counts and not np.equal(values, np.floor(values)).all():
            raise DataValidationError("integer_counts=True requires integer-valued molecular counts")
        super().__init__(data, targets, feature_names=feature_names, **kwargs)
        self.nonnegative = bool(nonnegative)
        self.integer_counts = bool(integer_counts)

    @property
    def counts(self) -> np.ndarray:
        return self.features

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return self.feature_names

    def to_anndata(self, *, var: Any = None, **kwargs: Any) -> Any:
        """Create AnnData lazily while retaining sample and feature labels."""
        if var is None and self.feature_names is not None:
            try:
                var = pd.DataFrame(index=pd.Index(self.feature_names))
            except (TypeError, ValueError) as exc:
                raise DataValidationError("molecular feature names cannot form an AnnData variable index") from exc
        obs = self.metadata.copy()
        obs.index = pd.Index(
            self.native_data.index if isinstance(self.native_data, pd.DataFrame) else self.sample_ids,
            name="sample_id",
        )
        try:
            return create_anndata(self.native_data, obs, var=var, **kwargs)
        except OptionalDependencyError as exc:
            raise DependencyError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"AnnData construction failed: {exc}") from exc


GenomicsDataset = MolecularDataset


__all__ = ["GenomicsDataset", "MolecularDataset", "SequenceDataset"]
