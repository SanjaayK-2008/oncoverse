"""Advanced model research workbench.

All components are isolated from core training/model modules. Model and loss
registrations are opt-in; graph construction alone requires PyTorch Geometric.
"""

from .analysis import (
    ActivationCapture, activation_capture, analyze_model, capture_activations,
    complexity_report, estimate_memory, gradient_statistics, inspect_layers,
    is_sklearn_model, summarize_model,
)
from .domain_shift import (
    AdaptationResult, DomainAdaptationExperiment, DomainGeneralizationExperiment,
    classifier_two_sample_shift, domain_shift_report, evaluate_groups, evaluate_sites,
    feature_shift, leave_one_site_out, rbf_mmd,
)
from .graphs import (
    GraphExperiment, GraphExperimentResult, GraphResearchModel, GraphSpec,
    build_graph_data, gene_graph, molecular_graph, patient_graph, pyg_available,
)
from .losses import (
    ComponentLoss, ComponentLossTrainer, CompositeLoss, LossComponentLogger, LossTerm,
    MultiTaskLoss, WeightedLoss, create_research_loss, register_example_losses,
    register_research_loss,
)
from .multimodal_fusion import (
    CrossModalAttention, CrossModalOutput, EarlyFusion, IntermediateFusion, LateFusion,
    MissingModalityError, ModalityBatch, ModalityEncoder, SharedLatentFusion,
    fuse_modality_arrays,
)
from .registration import (
    DEMO_MODEL_NAME, GatedResidualDemo, ModelSpec, get_model_spec, list_research_models,
    make_model_config, register_demo_model, register_model_class, register_research_model,
)
from .representations import (
    Autoencoder, NTXentLoss, ProjectionHead, SupervisedContrastiveLoss, TwoViewEncoder,
    VAELoss, VICRegLoss, VariationalAutoencoder, compare_representations,
    extract_embeddings, linear_cka,
)
from .self_supervised import (
    AugmentationPipeline, FeatureMasking, GaussianNoise, LinearProbeModel,
    PretextDataset, PretextTaskConfig, PretrainingResult, RandomScaling, RandomSignFlip,
    TransferReport, UnlabeledArrayDataset, build_augmentation, evaluate_downstream,
    load_pretrained_model, pretrain_representation, train_linear_probe,
    transfer_pretrained_weights,
)
from .transfer import (
    FeatureExtractor, FreezeEvent, SourceCheckpoint, TransferConfig,
    TransferLearningHelper, TransferResult,
)

__all__ = [
    "ActivationCapture", "AdaptationResult", "AugmentationPipeline", "Autoencoder",
    "ComponentLoss", "ComponentLossTrainer", "CompositeLoss", "CrossModalAttention",
    "CrossModalOutput", "DEMO_MODEL_NAME", "DomainAdaptationExperiment",
    "DomainGeneralizationExperiment", "EarlyFusion", "FeatureExtractor", "FeatureMasking",
    "FreezeEvent", "GaussianNoise", "GatedResidualDemo", "GraphExperiment",
    "GraphExperimentResult", "GraphResearchModel", "GraphSpec", "IntermediateFusion",
    "LateFusion", "LinearProbeModel", "LossComponentLogger", "LossTerm",
    "MissingModalityError", "ModalityBatch", "ModalityEncoder", "MultiTaskLoss",
    "NTXentLoss", "PretextDataset", "PretextTaskConfig", "PretrainingResult",
    "ProjectionHead", "RandomScaling", "RandomSignFlip", "SharedLatentFusion",
    "SourceCheckpoint", "SupervisedContrastiveLoss", "TransferConfig",
    "TransferLearningHelper", "TransferReport", "TransferResult", "TwoViewEncoder",
    "UnlabeledArrayDataset", "VAELoss", "VICRegLoss", "VariationalAutoencoder",
    "WeightedLoss", "activation_capture", "analyze_model", "build_augmentation",
    "build_graph_data", "capture_activations", "classifier_two_sample_shift",
    "compare_representations", "complexity_report", "create_research_loss",
    "domain_shift_report", "evaluate_downstream", "evaluate_groups", "evaluate_sites",
    "estimate_memory", "extract_embeddings", "feature_shift", "gene_graph",
    "get_model_spec", "gradient_statistics", "inspect_layers", "is_sklearn_model",
    "leave_one_site_out", "linear_cka", "list_research_models", "load_pretrained_model",
    "make_model_config", "molecular_graph", "patient_graph", "pretrain_representation",
    "pyg_available", "register_demo_model", "register_example_losses",
    "register_model_class", "register_research_loss", "register_research_model", "rbf_mmd",
    "summarize_model", "train_linear_probe", "transfer_pretrained_weights",
    "fuse_modality_arrays",
]
