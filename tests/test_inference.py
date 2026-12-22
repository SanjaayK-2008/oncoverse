from pathlib import Path

import numpy as np
import pandas as pd

from oncoverse.data import create_preprocessor
from oncoverse.inference import Predictor
from oncoverse.models import create_model, save_checkpoint
from tests.fixtures.synthetic import synthetic_frame


def test_predictor_applies_saved_preprocessing_and_exports(tmp_path: Path):
    frame = synthetic_frame(160, 5)
    y = frame.pop("label").to_numpy()
    preprocessor = create_preprocessor()(frame, y)
    X = preprocessor.transform(frame)
    model = create_model("logistic_regression").fit(X, y)
    checkpoint = save_checkpoint(model, tmp_path / "model.pt", preprocessor=preprocessor, class_names=list(model.classes_))
    predictor = Predictor(checkpoint)
    sample = frame.iloc[:5].copy()
    records = predictor.predict_records(sample)
    assert len(records) == 5
    assert all(record["prediction"] in {"positive", "negative"} for record in records)
    np.testing.assert_allclose(predictor.predict_proba(sample).sum(axis=1), 1.0, atol=1e-6)
    output = predictor.export(sample, tmp_path / "predictions.csv")
    exported = pd.read_csv(output)
    assert len(exported) == 5
