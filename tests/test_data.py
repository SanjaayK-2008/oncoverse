import numpy as np
import pandas as pd
import pytest

from oncoverse.core.exceptions import DataValidationError
from oncoverse.data import create_preprocessor, dataset_summary, load_dataset, split_dataset, validate_dataset, validate_or_raise
from tests.fixtures.synthetic import synthetic_frame


def test_csv_loading_summary_and_validation(tmp_path):
    frame = synthetic_frame(120, 6)
    path = tmp_path / "synthetic.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path)
    summary = dataset_summary(loaded, target="label")
    report = validate_dataset(loaded, target="label")
    assert summary["n_samples"] == 120
    assert sum(summary["class_distribution"].values()) == 120
    assert set(summary["class_distribution"]) == {"positive", "negative"}
    assert report.valid
    assert loaded.attrs.get("synthetic") is None


def test_preprocessing_is_fitted_on_training_only():
    train = pd.DataFrame({"numeric": [0.0, 10.0], "category": ["a", "b"]})
    validation = pd.DataFrame({"numeric": [100.0], "category": ["a"]})
    preprocessor = create_preprocessor({"scaling": "standard"})(train, np.array([0, 1]))
    transformed = preprocessor.transform(validation)
    assert transformed.shape[1] == 3
    np.testing.assert_allclose(transformed[0, 0], 19.0)
    assert preprocessor.feature_names_out_


def test_feature_selection_uses_targets():
    frame = synthetic_frame(100, 6)
    y = (frame.pop("label") == "positive").astype(int).to_numpy()
    preprocessor = create_preprocessor({"feature_selection_k": 4})(frame, y)
    assert preprocessor.transform(frame).shape[1] == 4


def test_stratified_group_and_time_splits():
    frame = synthetic_frame(120, 5)
    y = frame.pop("label").to_numpy()
    stratified = split_dataset(frame, y, strategy="stratified", seed=3)
    assert set(stratified.y_train) == set(stratified.y_test)
    groups = np.repeat(np.arange(6), 20)
    grouped = split_dataset(frame, y, groups=groups, strategy="group", seed=3)
    assert set(grouped.groups_train).isdisjoint(set(grouped.groups_test))
    timestamps = pd.date_range("2020-01-01", periods=len(frame), freq="D")
    ordered = pd.DataFrame({"time_feature": np.arange(len(frame), dtype=float)})
    temporal = split_dataset(ordered, y, timestamps=timestamps, strategy="time")
    assert temporal.X_train["time_feature"].max() < temporal.X_test["time_feature"].min()


def test_invalid_target_and_infinity_are_reported():
    frame = synthetic_frame(30, 3)
    report = validate_dataset(frame, target="missing")
    assert not report.valid
    frame.loc[0, "feature_0"] = np.inf
    with pytest.raises(DataValidationError):
        validate_or_raise(frame, target="label", allow_missing=False)
