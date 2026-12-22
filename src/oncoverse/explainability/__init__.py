"""Model explanation and attribution utilities."""

from ..core.exceptions import ExplainabilityError
from .base import BaseExplainer
from .captum_analysis import CaptumExplainer
from .explanations import Explanation, plot_feature_importance
from .feature_importance import (
    CoefficientFeatureImportance,
    PermutationImportanceExplainer,
    TreeFeatureImportance,
    create_explainer,
)
from .gradcam import GradCAM, plot_gradcam
from .shap_analysis import ShapExplainer, plot_shap_summary

__all__ = [
    "BaseExplainer",
    "CaptumExplainer",
    "CoefficientFeatureImportance",
    "ExplainabilityError",
    "Explanation",
    "GradCAM",
    "PermutationImportanceExplainer",
    "ShapExplainer",
    "TreeFeatureImportance",
    "create_explainer",
    "plot_feature_importance",
    "plot_gradcam",
    "plot_shap_summary",
]
