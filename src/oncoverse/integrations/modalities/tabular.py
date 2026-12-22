"""Clinical and tabular modality datasets built on OncoVerse preprocessing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ...core.exceptions import ConfigurationError, DataValidationError
from ...data.datasets import OncoDataset
from ...data.preprocessing import TabularPreprocessor, create_preprocessor
from .base import ModalityDataset


class TabularDataset(ModalityDataset):
    """Native table plus an :class:`OncoDataset` over existing preprocessing.

    Numeric tables can be wrapped directly. Mixed-type tables must use a fitted
    ``TabularPreprocessor`` or explicitly request fitting via
    ``preprocessor_config`` and ``fit_preprocessor=True``. Fit preprocessing on
    training data only and reuse the fitted object for validation/test datasets.
    """

    modality = "tabular"

    def __init__(
        self,
        data: pd.DataFrame | np.ndarray,
        targets: Any = None,
        *,
        preprocessor: TabularPreprocessor | None = None,
        preprocessor_config: Mapping[str, Any] | None = None,
        fit_preprocessor: bool = False,
        task: str = "classification",
        transform: Any = None,
        feature_names: Sequence[str] | None = None,
        metadata: Any = None,
        sample_ids: Any = None,
        subject_ids: Any = None,
        session_ids: Any = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(data, (pd.DataFrame, np.ndarray)):
            raise DataValidationError("tabular data must be a pandas DataFrame or NumPy array")
        if isinstance(data, pd.DataFrame):
            if not data.columns.is_unique:
                raise DataValidationError("tabular column names must be unique")
            native = data.copy(deep=True)
        else:
            if data.ndim != 2 or data.shape[0] < 1 or data.shape[1] < 1:
                raise DataValidationError("tabular arrays must be non-empty and two-dimensional")
            native = np.array(data, copy=True)
        if preprocessor is not None and preprocessor_config is not None:
            raise DataValidationError("supply a fitted preprocessor or preprocessor_config, not both")
        if not isinstance(fit_preprocessor, (bool, np.bool_)):
            raise DataValidationError("fit_preprocessor must be boolean")
        if transform is not None and not callable(transform):
            raise DataValidationError("transform must be callable or None")
        if feature_names is not None:
            if isinstance(feature_names, (str, bytes)):
                raise DataValidationError("feature_names must be a sequence")
            names = tuple(str(name) for name in feature_names)
            if len(names) != native.shape[1] or len(set(names)) != native.shape[1] or any(not name for name in names):
                raise DataValidationError("feature_names must contain one unique non-empty name per feature")
        else:
            names = tuple(str(column) for column in native.columns) if isinstance(native, pd.DataFrame) else tuple(
                f"feature_{index}" for index in range(native.shape[1])
            )
        fitted = preprocessor
        if preprocessor_config is not None:
            if not isinstance(native, pd.DataFrame):
                raise DataValidationError("preprocessor_config requires a pandas DataFrame")
            if not fit_preprocessor:
                raise DataValidationError(
                    "preprocessor_config requires fit_preprocessor=True; for held-out data pass a fitted preprocessor"
                )
            try:
                fitted = create_preprocessor(dict(preprocessor_config))(native, targets)
            except ConfigurationError:
                raise
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"tabular preprocessing failed: {exc}") from exc
        if fitted is not None:
            if not isinstance(native, pd.DataFrame):
                raise DataValidationError("a TabularPreprocessor requires a pandas DataFrame")
            if not callable(getattr(fitted, "transform", None)):
                raise DataValidationError("preprocessor must expose a fitted transform method")
            try:
                transformed = np.asarray(fitted.transform(native), dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise DataValidationError(f"tabular preprocessing failed: {exc}") from exc
            output_names = tuple(str(name) for name in getattr(fitted, "feature_names_out_", names))
        else:
            transformed = native.to_numpy() if isinstance(native, pd.DataFrame) else native
            try:
                transformed = np.asarray(transformed)
            except (TypeError, ValueError) as exc:
                raise DataValidationError("tabular data must be a regular numeric matrix") from exc
            output_names = names
        if transformed.ndim != 2 or transformed.shape[0] != len(native) or transformed.shape[1] < 1:
            raise DataValidationError("preprocessed tabular data must be a non-empty sample-by-feature matrix")
        if transformed.dtype.kind not in "biuf" or not np.isfinite(transformed).all():
            raise DataValidationError(
                "tabular features must be finite numeric values; use a fitted TabularPreprocessor for mixed/categorical data"
            )
        transformed = np.array(transformed, dtype=np.float64, copy=True)
        try:
            self.onco_dataset = OncoDataset(transformed, targets, task=task, transform=transform)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"invalid tabular targets or task: {exc}") from exc
        self.preprocessor = fitted
        self.feature_names = output_names
        super().__init__(
            native,
            n_samples=len(native),
            metadata=metadata,
            sample_ids=sample_ids,
            subject_ids=subject_ids,
            session_ids=session_ids,
            attrs=attrs,
            use_metadata_index=True,
        )

    @property
    def features(self) -> np.ndarray:
        return self.onco_dataset.X

    @property
    def targets(self) -> np.ndarray | None:
        return self.onco_dataset.y

    @property
    def n_features(self) -> int:
        return int(self.features.shape[1])

    @property
    def n_classes(self) -> int | None:
        return self.onco_dataset.n_classes

    def __getitem__(self, index: int) -> Any:
        return self.onco_dataset[index]


class ClinicalDataset(TabularDataset):
    """Clinical table using the same leakage-safe preprocessing contract."""

    modality = "clinical"


__all__ = ["ClinicalDataset", "TabularDataset"]
