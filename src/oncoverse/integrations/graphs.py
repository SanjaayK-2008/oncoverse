"""Lazy NetworkX, PyTorch Geometric, and DGL graph adapters."""

from __future__ import annotations

from collections.abc import Mapping
import math
import operator
from typing import Any

from .compatibility import detect_device
from .conversion import to_numpy
from .lazy import import_api, require


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        normalized = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if normalized < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return int(normalized)


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return normalized


def _numeric_array(values: Any, name: str, ndim: int | tuple[int, ...], allow_empty: bool = False):
    numpy = require("numpy")
    array = to_numpy(values)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numeric values")
    allowed = (ndim,) if isinstance(ndim, int) else tuple(ndim)
    if array.ndim not in allowed:
        raise ValueError(f"{name} must have {' or '.join(map(str, allowed))} dimensions")
    if not allow_empty and not array.size:
        raise ValueError(f"{name} must not be empty")
    array = numpy.asarray(array, dtype=float)
    if not numpy.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _features(values: Any) -> Any:
    return _numeric_array(values, "node_features", 2)


def _coo_edges(source: Any, target: Any, n_nodes: int):
    numpy = require("numpy")
    sources, targets = to_numpy(source), to_numpy(target)
    if sources.ndim != 1 or targets.ndim != 1 or len(sources) != len(targets):
        raise ValueError("source and target must be one-dimensional arrays of equal length")
    if not sources.size:
        return numpy.empty(0, dtype=numpy.int64), numpy.empty(0, dtype=numpy.int64)
    if sources.dtype.kind not in "iu" or targets.dtype.kind not in "iu":
        raise ValueError("source and target must contain integer node indices")
    if ((sources < 0) | (sources >= n_nodes) | (targets < 0) | (targets >= n_nodes)).any():
        raise ValueError("edge indices must refer to existing nodes")
    return numpy.asarray(sources, dtype=numpy.int64), numpy.asarray(targets, dtype=numpy.int64)


def _pyg_edge_index(edge_index: Any, n_nodes: int):
    numpy = require("numpy")
    edges = to_numpy(edge_index)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, number_of_edges)")
    if not edges.size:
        return numpy.empty((2, 0), dtype=numpy.int64)
    if edges.dtype.kind not in "iu":
        raise ValueError("edge_index must contain integer node indices")
    if ((edges < 0) | (edges >= n_nodes)).any():
        raise ValueError("edge_index contains an out-of-range node index")
    return numpy.asarray(edges, dtype=numpy.int64)


def _require_graph(graph: Any) -> None:
    required = ("nodes", "edges", "number_of_nodes", "number_of_edges", "is_directed")
    if any(not hasattr(graph, name) for name in required):
        raise ValueError("graph must be a NetworkX-like graph")


def _classification_targets(labels: Any, name: str = "labels"):
    numpy = require("numpy")
    values = to_numpy(labels)
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1 or not values.size:
        raise ValueError(f"{name} must be a non-empty one-dimensional target vector")
    if values.dtype.kind not in "biu":
        raise ValueError(f"{name} must contain integer class indices")
    return numpy.asarray(values, dtype=numpy.int64)


def adjacency_to_graph(
    adjacency,
    *,
    threshold: float | None = 0.0,
    directed: bool = False,
    create_using=None,
):
    """Build a weighted NetworkX graph from a finite square adjacency matrix."""
    networkx = require("networkx")
    numpy = require("numpy")
    matrix = _numeric_array(adjacency, "adjacency", 2, allow_empty=True)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be square")
    if not isinstance(directed, bool):
        raise ValueError("directed must be a boolean")
    if threshold is not None:
        if isinstance(threshold, bool):
            raise ValueError("threshold must be a finite number or None")
        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("threshold must be a finite number or None") from exc
        if not math.isfinite(threshold):
            raise ValueError("threshold must be a finite number or None")
    if create_using is None:
        graph = networkx.DiGraph() if directed else networkx.Graph()
    else:
        graph = create_using() if isinstance(create_using, type) else create_using
        if not hasattr(graph, "add_nodes_from") or not hasattr(graph, "add_edge") or not hasattr(graph, "is_directed"):
            raise ValueError("create_using must be a NetworkX graph class or instance")
    if graph.is_directed() != directed:
        raise ValueError("create_using direction does not match directed")
    if not directed and not numpy.allclose(matrix, matrix.T):
        raise ValueError("undirected adjacency must be symmetric")
    graph.add_nodes_from(range(matrix.shape[0]))
    selected = matrix > threshold if threshold is not None else matrix != 0
    if directed:
        rows, columns = numpy.nonzero(selected)
    else:
        rows, columns = numpy.triu_indices(matrix.shape[0])
        keep = selected[rows, columns]
        rows, columns = rows[keep], columns[keep]
    for row, column in zip(rows, columns):
        graph.add_edge(int(row), int(column), weight=float(matrix[row, column]))
    return graph


def add_graph_attributes(
    graph,
    node_attributes: Mapping[Any, Mapping[str, Any]] | None = None,
    edge_attributes: Mapping[tuple[Any, Any], Mapping[str, Any]] | None = None,
    **graph_attributes,
):
    """Set validated node/edge attributes and graph metadata, returning the graph."""
    _require_graph(graph)
    graph.graph.update(graph_attributes)
    if node_attributes is not None:
        if not isinstance(node_attributes, Mapping):
            raise ValueError("node_attributes must map nodes to attribute mappings")
        for node, attributes in node_attributes.items():
            if node not in graph:
                raise ValueError(f"node {node!r} is absent from the graph")
            if not isinstance(attributes, Mapping):
                raise ValueError("each node attribute value must be a mapping")
            graph.nodes[node].update(attributes)
    if edge_attributes is not None:
        if not isinstance(edge_attributes, Mapping):
            raise ValueError("edge_attributes must map edges to attribute mappings")
        for edge, attributes in edge_attributes.items():
            if not isinstance(edge, tuple) or len(edge) != 2 or not graph.has_edge(*edge):
                raise ValueError(f"edge {edge!r} is absent from the graph")
            if not isinstance(attributes, Mapping):
                raise ValueError("each edge attribute value must be a mapping")
            graph.edges[edge].update(attributes)
    return graph


def graph_summary(graph) -> dict[str, Any]:
    """Return graph size, direction, density, and self-loop count."""
    networkx = require("networkx")
    _require_graph(graph)
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "directed": bool(graph.is_directed()),
        "density": float(networkx.density(graph)),
        "self_loops": int(networkx.number_of_selfloops(graph)),
    }


def centrality_metrics(graph) -> dict[str, dict[Any, float]]:
    """Return degree, betweenness, and closeness centrality by node."""
    networkx = require("networkx")
    _require_graph(graph)
    return {
        "degree": networkx.degree_centrality(graph),
        "betweenness": networkx.betweenness_centrality(graph),
        "closeness": networkx.closeness_centrality(graph),
    }


def page_rank(graph, *, alpha: float = 0.85, **kwargs) -> dict[Any, float]:
    """Return weighted NetworkX PageRank scores keyed by node."""
    networkx = require("networkx")
    _require_graph(graph)
    try:
        alpha = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be finite and between zero and one") from exc
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and between zero and one")
    return networkx.pagerank(graph, alpha=alpha, **kwargs)


def louvain_communities(graph, *, resolution: float = 1.0, seed: int | None = 42) -> list[set[Any]]:
    """Detect weighted Louvain communities, treating directed graphs as undirected."""
    networkx = require("networkx")
    _require_graph(graph)
    resolution = _positive_number(resolution, "resolution")
    if seed is not None:
        seed = _integer(seed, "seed")
    if graph.is_directed():
        graph = graph.to_undirected()
    return networkx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)


def graph_to_edge_index(graph, *, n_nodes: int | None = None):
    """Convert graph edges to a 2-by-E int64 array in graph node order."""
    numpy = require("numpy")
    _require_graph(graph)
    count = graph.number_of_nodes()
    if n_nodes is not None:
        n_nodes = _integer(n_nodes, "n_nodes")
        if n_nodes < count:
            raise ValueError("n_nodes cannot be smaller than the graph node count")
    nodes = list(graph.nodes)
    indices = {node: index for index, node in enumerate(nodes)}
    edges = [(indices[source], indices[target]) for source, target in graph.edges]
    if not edges:
        return numpy.empty((2, 0), dtype=numpy.int64)
    return numpy.asarray(edges, dtype=numpy.int64).T


def make_pyg_data(node_features, edge_index, *, edge_attr=None, y=None, batch=None):
    """Construct a torch-geometric Data object after node/edge alignment checks."""
    data_type = import_api("torch-geometric", "data.Data")
    torch = require("torch")
    features = _features(node_features)
    edges = _pyg_edge_index(edge_index, features.shape[0])
    kwargs = {
        "x": torch.as_tensor(features, dtype=torch.float32),
        "edge_index": torch.as_tensor(edges, dtype=torch.long),
    }
    if edge_attr is not None:
        attributes = _numeric_array(edge_attr, "edge_attr", (1, 2, 3), allow_empty=True)
        if attributes.shape[0] != edges.shape[1]:
            raise ValueError("edge_attr rows must align with edge_index columns")
        kwargs["edge_attr"] = torch.as_tensor(attributes, dtype=torch.float32)
    if y is not None:
        labels = to_numpy(y)
        if labels.ndim == 0:
            labels = labels.reshape(1)
        if labels.ndim not in (1, 2) or not labels.size:
            raise ValueError("y must be a non-empty one- or two-dimensional array")
        if labels.dtype.kind not in "biuf":
            raise ValueError("y must contain numeric values")
        if labels.dtype.kind == "f":
            numpy = require("numpy")
            if not numpy.isfinite(labels).all():
                raise ValueError("y must contain finite values")
        dtype = torch.long if labels.dtype.kind in "biu" else torch.float32
        kwargs["y"] = torch.as_tensor(labels, dtype=dtype)
    if batch is not None:
        memberships = to_numpy(batch)
        if memberships.ndim != 1 or len(memberships) != features.shape[0] or memberships.dtype.kind not in "iu":
            raise ValueError("batch must contain one integer graph index per node")
        if memberships.size and (memberships < 0).any():
            raise ValueError("batch graph indices must be non-negative")
        kwargs["batch"] = torch.as_tensor(memberships, dtype=torch.long)
    return data_type(**kwargs)


def create_pyg_model(
    kind: str = "gcn",
    in_channels: int = 1,
    out_channels: int = 1,
    hidden_channels: int = 32,
    num_layers: int = 2,
    heads: int = 1,
):
    """Create a PyG GCN/GAT/SAGE model with global mean pooling for graph tasks."""
    global_mean_pool = import_api("torch-geometric", "nn.global_mean_pool")
    if not isinstance(kind, str) or kind.lower() not in {"gcn", "gat", "sage"}:
        raise ValueError("kind must be 'gcn', 'gat', or 'sage'")
    kind = kind.lower()
    convolution = import_api("torch-geometric", {"gcn": "nn.GCNConv", "gat": "nn.GATConv", "sage": "nn.SAGEConv"}[kind])
    torch = require("torch")
    in_channels = _integer(in_channels, "in_channels", 1)
    out_channels = _integer(out_channels, "out_channels", 1)
    hidden_channels = _integer(hidden_channels, "hidden_channels", 1)
    num_layers = _integer(num_layers, "num_layers", 1)
    heads = _integer(heads, "heads", 1)
    if kind == "gat" and (hidden_channels % heads or out_channels % heads):
        raise ValueError("GAT hidden_channels and out_channels must be divisible by heads")

    class GNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.convs = torch.nn.ModuleList()
            widths = [hidden_channels] * (num_layers - 1) + [out_channels]
            current = in_channels
            for width in widths:
                if kind == "gat":
                    layer = convolution(current, width // heads, heads=heads)
                else:
                    layer = convolution(current, width)
                self.convs.append(layer)
                current = width

        def forward(self, data):
            x, edge_index = data.x, data.edge_index
            for index, layer in enumerate(self.convs):
                x = layer(x, edge_index)
                if index < len(self.convs) - 1:
                    x = torch.nn.functional.relu(x)
            batch = getattr(data, "batch", None)
            return global_mean_pool(x, batch) if batch is not None else x

        def pool(self, x, batch=None):
            if batch is None:
                batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            return global_mean_pool(x, batch)

    return GNN()


def _validate_pyg_data(data: Any) -> None:
    torch = require("torch")
    if not hasattr(data, "x") or not hasattr(data, "edge_index"):
        raise ValueError("data must expose x and edge_index")
    if not isinstance(data.x, torch.Tensor) or data.x.ndim != 2 or not data.x.shape[0] or not data.x.shape[1]:
        raise ValueError("data.x must be a non-empty two-dimensional tensor")
    if not data.x.is_floating_point() or not torch.isfinite(data.x).all():
        raise ValueError("data.x must contain finite floating-point features")
    if not isinstance(data.edge_index, torch.Tensor) or data.edge_index.ndim != 2 or data.edge_index.shape[0] != 2:
        raise ValueError("data.edge_index must have shape (2, number_of_edges)")
    if data.edge_index.dtype != torch.long:
        raise ValueError("data.edge_index must use torch.long")
    if data.edge_index.numel() and ((data.edge_index < 0) | (data.edge_index >= data.x.shape[0])).any():
        raise ValueError("data.edge_index contains an out-of-range node index")
    batch = getattr(data, "batch", None)
    if batch is not None:
        if not isinstance(batch, torch.Tensor) or batch.ndim != 1 or len(batch) != data.x.shape[0] or batch.dtype != torch.long:
            raise ValueError("data.batch must contain one torch.long graph index per node")
        if batch.numel() and (batch < 0).any():
            raise ValueError("data.batch graph indices must be non-negative")


def train_pyg_model(
    model,
    data,
    *,
    task: str = "node_classification",
    epochs: int = 5,
    lr: float = 0.01,
    device: str = "auto",
):
    """Train a PyG classifier with backpropagation and return losses and class predictions."""
    global_mean_pool = import_api("torch-geometric", "nn.global_mean_pool")
    torch = require("torch")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if task not in {"node_classification", "graph_classification"}:
        raise ValueError("task must be 'node_classification' or 'graph_classification'")
    epochs = _integer(epochs, "epochs", 1)
    lr = _positive_number(lr, "lr")
    _validate_pyg_data(data)
    labels = getattr(data, "y", None)
    if labels is None:
        raise ValueError("data.y is required for training")
    target_values = _classification_targets(labels, "data.y")
    batch = getattr(data, "batch", None)
    n_graphs = int(batch.max().item()) + 1 if batch is not None else 1
    expected = data.x.shape[0] if task == "node_classification" else n_graphs
    if len(target_values) != expected:
        raise ValueError("data.y must align with nodes or batched graphs")
    selected_device = detect_device("torch", requested=device).device
    data, model = data.to(selected_device), model.to(selected_device)
    target = torch.as_tensor(target_values, dtype=torch.long, device=selected_device)

    def forward():
        output = model(data)
        if task == "graph_classification" and batch is None:
            output = global_mean_pool(output, torch.zeros(output.shape[0], dtype=torch.long, device=output.device))
        return output

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = torch.nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = forward()
        if output.ndim != 2 or output.shape[0] != expected:
            raise ValueError("model output must align with the requested prediction rows")
        if target.numel() and target.max().item() >= output.shape[1]:
            raise ValueError("data.y contains a class index outside the model output dimension")
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss.detach().cpu())})
    model.eval()
    with torch.no_grad():
        prediction = forward().argmax(dim=-1).detach().cpu().numpy()
    return history, prediction


def create_dgl_graph(node_features, source, target=None, *, edge_weight=None):
    """Create a DGL graph from features and COO or 2-by-E edges."""
    dgl = require("dgl")
    torch = require("torch")
    features = _features(node_features)
    if target is None:
        edges = _pyg_edge_index(source, features.shape[0])
        sources, targets = edges[0], edges[1]
    else:
        sources, targets = _coo_edges(source, target, features.shape[0])
    graph = dgl.graph((sources, targets), num_nodes=features.shape[0])
    graph.ndata["feat"] = torch.as_tensor(features, dtype=torch.float32)
    if edge_weight is not None:
        weights = _numeric_array(edge_weight, "edge_weight", 1, allow_empty=True)
        if len(weights) != len(sources):
            raise ValueError("edge_weight must align with graph edges")
        graph.edata["weight"] = torch.as_tensor(weights, dtype=torch.float32)
    return graph


def create_dgl_model(
    kind: str = "gcn",
    in_channels: int = 1,
    out_channels: int = 1,
    hidden_channels: int = 32,
    heads: int = 1,
):
    """Create a two-layer DGL GraphConv/GATConv/SAGEConv node classifier."""
    dgl = require("dgl")
    if not isinstance(kind, str) or kind.lower() not in {"gcn", "gat", "sage"}:
        raise ValueError("kind must be 'gcn', 'gat', or 'sage'")
    kind = kind.lower()
    convolution = import_api("dgl", {"gcn": "nn.GraphConv", "gat": "nn.GATConv", "sage": "nn.SAGEConv"}[kind])
    torch = require("torch")
    in_channels = _integer(in_channels, "in_channels", 1)
    out_channels = _integer(out_channels, "out_channels", 1)
    hidden_channels = _integer(hidden_channels, "hidden_channels", 1)
    heads = _integer(heads, "heads", 1)
    if kind == "gat" and (hidden_channels % heads or out_channels % heads):
        raise ValueError("GAT hidden_channels and out_channels must be divisible by heads")

    class GNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "gat":
                self.first = convolution(in_channels, hidden_channels // heads, num_heads=heads, allow_zero_in_degree=True)
                self.second = convolution(hidden_channels, out_channels // heads, num_heads=heads, allow_zero_in_degree=True)
            else:
                self.first = convolution(in_channels, hidden_channels)
                self.second = convolution(hidden_channels, out_channels)

        @staticmethod
        def _apply(layer, graph, features):
            output = layer(graph, features)
            return output.reshape(output.shape[0], -1) if output.ndim == 3 else output

        def forward(self, graph):
            features = graph.ndata["feat"]
            features = torch.nn.functional.relu(self._apply(self.first, graph, features))
            return self._apply(self.second, graph, features)

        def pool(self, graph, features):
            return dgl.mean_nodes(graph, features)

    return GNN()


def train_dgl_model(
    model,
    graph,
    labels,
    *,
    task: str = "node_classification",
    epochs: int = 5,
    lr: float = 0.01,
    device: str = "auto",
):
    """Train a DGL classifier with backpropagation and return losses and class predictions."""
    dgl = require("dgl")
    torch = require("torch")
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if task not in {"node_classification", "graph_classification"}:
        raise ValueError("task must be 'node_classification' or 'graph_classification'")
    if not hasattr(graph, "ndata") or "feat" not in graph.ndata:
        raise ValueError("graph.ndata['feat'] is required for training")
    features = graph.ndata["feat"]
    if not isinstance(features, torch.Tensor) or features.ndim != 2 or not features.shape[0] or not features.shape[1]:
        raise ValueError("graph node features must be a non-empty two-dimensional tensor")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError("graph node features must be finite floating-point values")
    epochs = _integer(epochs, "epochs", 1)
    lr = _positive_number(lr, "lr")
    target_values = _classification_targets(labels)
    expected = graph.num_nodes() if task == "node_classification" else graph.batch_size
    if len(target_values) != expected:
        raise ValueError("labels must align with graph nodes or batched graphs")
    selected_device = detect_device("torch", requested=device).device
    graph, model = graph.to(selected_device), model.to(selected_device)
    target = torch.as_tensor(target_values, dtype=torch.long, device=selected_device)

    def forward():
        output = model(graph)
        if task == "graph_classification":
            output = model.pool(graph, output) if hasattr(model, "pool") else dgl.mean_nodes(graph, output)
        return output

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = torch.nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = forward()
        if output.ndim != 2 or output.shape[0] != expected:
            raise ValueError("model output must align with the requested prediction rows")
        if target.numel() and target.max().item() >= output.shape[1]:
            raise ValueError("labels contain a class index outside the model output dimension")
        loss = loss_function(output, target)
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss.detach().cpu())})
    model.eval()
    with torch.no_grad():
        prediction = forward().argmax(dim=-1).detach().cpu().numpy()
    return history, prediction


__all__ = [
    "add_graph_attributes", "adjacency_to_graph", "centrality_metrics",
    "create_dgl_graph", "create_dgl_model", "create_pyg_model", "graph_summary",
    "graph_to_edge_index", "louvain_communities", "make_pyg_data", "page_rank",
    "train_dgl_model", "train_pyg_model",
]
