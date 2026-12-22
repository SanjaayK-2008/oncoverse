import numpy as np
import pandas as pd
import pytest
import torch

from oncoverse.data import create_preprocessor
from oncoverse.models import available_models, create_model, load_checkpoint, save_checkpoint
from tests.fixtures.synthetic import synthetic_array, synthetic_frame


def test_sklearn_factory_and_prediction():
    X, y = synthetic_array(100, 5)
    model = create_model("logistic_regression")
    model.fit(X, y)
    assert model.predict(X).shape == (100,)
    assert model.predict_proba(X).shape == (100, 2)
    assert "logistic_regression" in available_models()


def test_neural_forward_and_probabilities():
    X, _ = synthetic_array(16, 5)
    for name in ("mlp", "attention_mlp", "residual_mlp"):
        params = {"hidden_dim": 16, "n_blocks": 1, "dropout": 0.1} if name == "residual_mlp" else {"hidden_dims": [16, 8], "dropout": 0.1}
        model = create_model({"name": name, "params": params}, input_dim=5, output_dim=2)
        assert model(torch.as_tensor(X)).shape == (16, 2)
        probabilities = model.predict_proba(X, batch_size=4)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_checkpoint_roundtrip_includes_preprocessor(tmp_path):
    frame = synthetic_frame(120, 5)
    y = frame.pop("label").to_numpy()
    preprocessor = create_preprocessor()(frame, y)
    X = preprocessor.transform(frame)
    model = create_model({"name": "mlp", "params": {"hidden_dims": [16], "dropout": 0.0, "batch_norm": False}}, input_dim=X.shape[1], output_dim=2)
    path = save_checkpoint(model, tmp_path / "model.pt", preprocessor=preprocessor, feature_names=preprocessor.feature_names_out_)
    restored = load_checkpoint(path)
    assert restored["preprocessor"] is not None
    np.testing.assert_allclose(model.predict_proba(X), restored["model"].predict_proba(X), atol=1e-6)
