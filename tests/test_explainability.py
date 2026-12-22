from pathlib import Path

import numpy as np
import pytest
import torch

from oncoverse.core.exceptions import ExplainabilityError
from oncoverse.explainability import (
    CaptumExplainer,
    CoefficientFeatureImportance,
    Explanation,
    GradCAM,
    PermutationImportanceExplainer,
    ShapExplainer,
    TreeFeatureImportance,
)
from oncoverse.models import ImageCNN, MLP, create_model
from tests.fixtures.synthetic import synthetic_array


def fitted_models():
    X, y = synthetic_array(120, 5, seed=11)
    return X, y, create_model("logistic_regression").fit(X, y), create_model("random_forest", params={"n_estimators": 20}).fit(X, y)


def test_tree_coefficient_and_permutation_importance():
    X, y, linear, tree = fitted_models()
    names = [f"feature_{index}" for index in range(X.shape[1])]

    tree_explanation = TreeFeatureImportance().explain(tree, X, feature_names=names)
    assert tree_explanation.kind == "tree_feature_importance"
    assert tree_explanation.values.shape == (X.shape[1],)
    assert tree_explanation.feature_names == names
    np.testing.assert_allclose(tree_explanation.values.sum(), 1.0, atol=1e-6)

    coefficient_explanation = CoefficientFeatureImportance().explain(linear, X, feature_names=names)
    assert coefficient_explanation.values.shape == (X.shape[1],)
    assert np.all(coefficient_explanation.values >= 0)

    permutation_explanation = PermutationImportanceExplainer().explain(
        linear, X[:30], y[:30], feature_names=names, n_repeats=2, random_state=7,
    )
    assert permutation_explanation.kind == "permutation_importance"
    assert permutation_explanation.values.shape == (X.shape[1],)
    assert np.isfinite(permutation_explanation.values).all()


def test_explanation_json_and_csv_exports(tmp_path: Path):
    explanation = Explanation(
        values=np.array([[0.2, -0.1], [0.3, 0.4]]),
        feature_names=["a", "b"],
        kind="synthetic_test",
        metadata={"synthetic": True},
    )
    json_path = explanation.export_json(tmp_path / "explanation.json")
    csv_path = explanation.export_csv(tmp_path / "explanation.csv")
    assert json_path.is_file()
    assert csv_path.is_file()
    assert '"synthetic": true' in json_path.read_text(encoding="utf-8")
    assert "feature,sample,value" in csv_path.read_text(encoding="utf-8")


def test_shap_tree_explanations_and_local_global_views():
    X, _, _, tree = fitted_models()
    explainer = ShapExplainer(tree, algorithm="tree", feature_names=[f"f{index}" for index in range(X.shape[1])])
    explanation = explainer.explain(X[:8])
    assert explanation.kind == "shap"
    assert explanation.values.shape == (8, X.shape[1], 2)
    assert np.isfinite(explanation.values).all()

    local = explainer.local_explanation(0, class_index=0)
    assert local.values.shape[-1] == X.shape[1]
    global_explanation = explainer.global_explanation()
    assert global_explanation.values.shape == (X.shape[1],)


def test_captum_integrated_gradients_for_synthetic_tabular_inputs():
    torch.manual_seed(3)
    model = MLP(input_dim=5, output_dim=2, hidden_dims=(8,), dropout=0.0)
    X = np.random.default_rng(3).normal(size=(4, 5)).astype(np.float32)
    explanation = CaptumExplainer(model, method="integrated_gradients", n_steps=16).explain(X, target=1)
    assert explanation.kind == "captum_integrated_gradients"
    assert explanation.values.shape == X.shape
    assert np.isfinite(explanation.values).all()
    assert explanation.metadata["targets"] == [1, 1, 1, 1]

    with pytest.raises(ExplainabilityError):
        CaptumExplainer("not-a-model").explain(X)


def test_gradcam_produces_input_resolution_maps_for_synthetic_images():
    torch.manual_seed(7)
    model = ImageCNN(input_dim=32 * 32, output_dim=2, in_channels=3, channels=(4, 8), dropout=0.0)
    images = torch.randn(2, 3, 32, 32)
    explanation = GradCAM(model).explain(images, target_class=0)
    assert explanation.kind == "gradcam"
    assert explanation.values.shape[-2:] == (32, 32)
    assert np.isfinite(explanation.values).all()
    assert np.all(explanation.values >= 0)
    assert explanation.values.sum() > 0

    with pytest.raises(ExplainabilityError):
        GradCAM(model).explain(images, target_class=3)
