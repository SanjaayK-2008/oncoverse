"""Optional molecular/gene/patient graph components built on existing graph adapters.

Importing this module does not require PyTorch Geometric. Constructing graph data or
models calls the existing lazy adapters and raises their explicit dependency error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ...integrations.graphs import create_pyg_model, make_pyg_data, train_pyg_model
from ...integrations.lazy import import_api
from ._utils import positive_int, save_module_checkpoint


def pyg_available() -> bool:
    try:
        return importlib.util.find_spec("torch_geometric") is not None
    except (ImportError, ValueError):
        return False


@dataclass
class GraphSpec:
    """Framework-neutral description of a molecular, gene, or patient graph."""

    graph_type: str
    node_features: Any
    edge_index: Any
    edge_attr: Any = None
    y: Any = None
    batch: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.graph_type not in {"molecular", "gene", "patient"}:
            raise ValueError("graph_type must be molecular, gene, or patient")
        features = np.asarray(self.node_features)
        if features.ndim != 2 or features.shape[0] < 1 or features.shape[1] < 1:
            raise ValueError("node_features must be a non-empty two-dimensional array")
        if features.dtype.kind not in "biuf" or not np.isfinite(features).all():
            raise ValueError("node_features must contain finite real numeric values")
        edges = np.asarray(self.edge_index)
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("edge_index must have shape (2, number_of_edges)")
        if edges.dtype.kind not in "iu":
            raise ValueError("edge_index must contain integer indices")
        if edges.size and ((edges < 0) | (edges >= features.shape[0])).any():
            raise ValueError("edge_index contains out-of-range node indices")
        if self.edge_attr is not None:
            attributes = np.asarray(self.edge_attr)
            if attributes.shape[0] != edges.shape[1]:
                raise ValueError("edge_attr rows must align with edge_index columns")


def molecular_graph(node_features: Any, edge_index: Any, *, edge_attr: Any = None, y: Any = None, metadata: dict[str, Any] | None = None) -> GraphSpec:
    """Describe a molecular atom/bond graph (RDKit parsing is deliberately not claimed)."""
    return GraphSpec("molecular", node_features, edge_index, edge_attr=edge_attr, y=y, metadata=metadata or {})


def gene_graph(node_features: Any, edge_index: Any, *, edge_attr: Any = None, y: Any = None, metadata: dict[str, Any] | None = None) -> GraphSpec:
    """Describe a gene interaction/coexpression graph."""
    return GraphSpec("gene", node_features, edge_index, edge_attr=edge_attr, y=y, metadata=metadata or {})


def patient_graph(node_features: Any, edge_index: Any, *, edge_attr: Any = None, y: Any = None, batch: Any = None, metadata: dict[str, Any] | None = None) -> GraphSpec:
    """Describe a patient similarity/care-network graph, optionally batched."""
    return GraphSpec("patient", node_features, edge_index, edge_attr=edge_attr, y=y, batch=batch, metadata=metadata or {})


def build_graph_data(spec: GraphSpec):
    """Convert a GraphSpec to PyG Data; raises a clear error if PyG is absent."""
    if not isinstance(spec, GraphSpec):
        raise TypeError("spec must be a GraphSpec")
    data = make_pyg_data(spec.node_features, spec.edge_index, edge_attr=spec.edge_attr, y=spec.y, batch=spec.batch)
    data.graph_type = spec.graph_type
    data.research_metadata = dict(spec.metadata)
    return data


class GraphResearchModel(nn.Module):
    """GCN/GAT/SAGE wrapper with explicit node- versus graph-level output semantics."""

    def __init__(
        self,
        *,
        graph_type: str = "molecular",
        task: str = "graph_classification",
        kind: str = "gcn",
        in_channels: int = 1,
        out_channels: int = 1,
        hidden_channels: int = 32,
        num_layers: int = 2,
        heads: int = 1,
    ):
        super().__init__()
        if graph_type not in {"molecular", "gene", "patient"}:
            raise ValueError("graph_type must be molecular, gene, or patient")
        if task not in {"node_classification", "graph_classification"}:
            raise ValueError("task must be node_classification or graph_classification")
        self.graph_type = graph_type
        self.task = task
        self.kind = kind
        self.in_channels = positive_int(in_channels, "in_channels")
        self.out_channels = positive_int(out_channels, "out_channels")
        self.hidden_channels = positive_int(hidden_channels, "hidden_channels")
        self.num_layers = positive_int(num_layers, "num_layers")
        self.heads = positive_int(heads, "heads")
        # This is the optional dependency boundary; construction is intentionally lazy.
        self.backbone = create_pyg_model(kind, self.in_channels, self.out_channels, self.hidden_channels, self.num_layers, self.heads)
        if task == "graph_classification":
            self.pool = import_api("torch-geometric", "nn.global_mean_pool")

    def encode(self, data: Any) -> torch.Tensor:
        output = self.backbone(data)
        batch = getattr(data, "batch", None)
        if self.task == "graph_classification" and batch is None:
            batch = torch.zeros(output.shape[0], dtype=torch.long, device=output.device)
        if self.task == "graph_classification":
            return self.pool(output, batch)
        return output

    def forward(self, data: Any) -> torch.Tensor:
        return self.encode(data)

    def get_config(self) -> dict[str, Any]:
        return {
            "graph_type": self.graph_type, "task": self.task, "kind": self.kind,
            "in_channels": self.in_channels, "out_channels": self.out_channels,
            "hidden_channels": self.hidden_channels, "num_layers": self.num_layers, "heads": self.heads,
        }


@dataclass
class GraphExperimentResult:
    history: list[dict[str, Any]]
    predictions: np.ndarray
    metrics: dict[str, float]
    checkpoint_path: str | None = None


class GraphExperiment:
    """Functional training/evaluation interface using the existing PyG adapter."""

    def __init__(self, model: GraphResearchModel, *, device: str = "auto"):
        if not isinstance(model, GraphResearchModel):
            raise TypeError("model must be a GraphResearchModel")
        self.model = model
        self.device = device

    def fit(
        self,
        data: Any,
        *,
        epochs: int = 5,
        lr: float = 0.01,
        checkpoint_path: str | Path | None = None,
    ) -> GraphExperimentResult:
        history, predictions = train_pyg_model(self.model, data, task=self.model.task, epochs=epochs, lr=lr, device=self.device)
        metrics: dict[str, float] = {}
        labels = getattr(data, "y", None)
        if labels is not None:
            from sklearn.metrics import accuracy_score, f1_score
            target = np.asarray(labels.detach().cpu() if isinstance(labels, torch.Tensor) else labels).reshape(-1)
            metrics = {"accuracy": float(accuracy_score(target, predictions)), "f1_macro": float(f1_score(target, predictions, average="macro"))}
        destination = None
        if checkpoint_path is not None:
            destination = str(save_module_checkpoint(self.model, checkpoint_path, config=self.model.get_config(), epoch=epochs, history=history))
        return GraphExperimentResult(history, predictions, metrics, destination)

    def predict(self, data: Any) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            return self.model(data).argmax(dim=-1).detach().cpu().numpy()


__all__ = [
    "GraphExperiment", "GraphExperimentResult", "GraphResearchModel", "GraphSpec",
    "build_graph_data", "gene_graph", "molecular_graph", "patient_graph", "pyg_available",
]
