"""Autoencoders, variational objectives, contrastive learning, and representation metrics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ._utils import as_float_tensor, positive_int, resolve_device, tensor_stats, to_numpy
from .losses import ComponentLoss


def _mlp(dimensions: list[int], *, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index, (input_dim, output_dim) in enumerate(zip(dimensions, dimensions[1:])):
        layers.append(nn.Linear(input_dim, output_dim))
        if index < len(dimensions) - 2:
            layers.extend([nn.GELU(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)


class Autoencoder(nn.Module):
    """Feed-forward denoising-capable autoencoder with explicit encode/decode APIs."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        *,
        hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        dropout: float = 0.0,
        output_activation: str | None = None,
    ):
        super().__init__()
        self.input_dim = positive_int(input_dim, "input_dim")
        self.latent_dim = positive_int(latent_dim, "latent_dim")
        self.hidden_dims = tuple(positive_int(value, "hidden dimension") for value in hidden_dims)
        if not self.hidden_dims:
            raise ValueError("hidden_dims must not be empty")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if output_activation not in {None, "sigmoid", "tanh"}:
            raise ValueError("output_activation must be None, 'sigmoid', or 'tanh'")
        self.dropout_rate = float(dropout)
        self.output_activation = output_activation
        self.encoder = _mlp([self.input_dim, *self.hidden_dims, self.latent_dim], dropout=dropout)
        reverse = list(reversed(self.hidden_dims))
        self.decoder = _mlp([self.latent_dim, *reverse, self.input_dim], dropout=dropout)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        reconstruction = self.decoder(latent)
        if self.output_activation == "sigmoid":
            return torch.sigmoid(reconstruction)
        if self.output_activation == "tanh":
            return torch.tanh(reconstruction)
        return reconstruction

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        latent = self.encode(x)
        return {"latent": latent, "reconstruction": self.decode(latent)}

    def get_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim, "latent_dim": self.latent_dim,
            "hidden_dims": list(self.hidden_dims), "dropout": self.dropout_rate,
            "output_activation": self.output_activation,
        }


class VariationalAutoencoder(nn.Module):
    """Gaussian VAE using a reparameterized latent and an explicit beta objective."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        *,
        hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        dropout: float = 0.0,
        output_activation: str | None = None,
    ):
        super().__init__()
        self.input_dim = positive_int(input_dim, "input_dim")
        self.latent_dim = positive_int(latent_dim, "latent_dim")
        self.hidden_dims = tuple(positive_int(value, "hidden dimension") for value in hidden_dims)
        if not self.hidden_dims:
            raise ValueError("hidden_dims must not be empty")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if output_activation not in {None, "sigmoid", "tanh"}:
            raise ValueError("output_activation must be None, 'sigmoid', or 'tanh'")
        self.dropout_rate = float(dropout)
        self.output_activation = output_activation
        self.encoder = _mlp([self.input_dim, *self.hidden_dims, 2 * self.latent_dim], dropout=dropout)
        self.decoder = _mlp([self.latent_dim, *list(reversed(self.hidden_dims)), self.input_dim], dropout=dropout)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if mu.shape != logvar.shape:
            raise ValueError("mu and logvar must have identical shapes")
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x).chunk(2, dim=-1)
        return mu, logvar.clamp(-10.0, 10.0)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        reconstruction = self.decoder(latent)
        if self.output_activation == "sigmoid":
            return torch.sigmoid(reconstruction)
        if self.output_activation == "tanh":
            return torch.tanh(reconstruction)
        return reconstruction

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode(x)
        latent = self.reparameterize(mu, logvar)
        return {"reconstruction": self.decode(latent), "latent": latent, "mu": mu, "logvar": logvar}

    def get_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim, "latent_dim": self.latent_dim,
            "hidden_dims": list(self.hidden_dims), "dropout": self.dropout_rate,
            "output_activation": self.output_activation,
        }


class VAELoss(ComponentLoss):
    """Beta-VAE reconstruction plus KL loss with component-wise reporting."""

    def __init__(self, *, beta: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.beta = finite_nonnegative(beta, "beta")
        if reduction not in {"mean", "sum"}:
            raise ValueError("reduction must be 'mean' or 'sum'")
        self.reduction = reduction

    def forward(self, prediction: Mapping[str, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        if not isinstance(prediction, Mapping) or not {"reconstruction", "mu", "logvar"}.issubset(prediction):
            raise ValueError("VAELoss requires reconstruction, mu, and logvar")
        reconstruction = F.mse_loss(prediction["reconstruction"], targets, reduction=self.reduction)
        mu, logvar = prediction["mu"], prediction["logvar"]
        kl_per_sample = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=-1)
        kl = kl_per_sample.mean() if self.reduction == "mean" else kl_per_sample.sum()
        weighted_kl = self.beta * kl
        batch_size = int(targets.shape[0])
        self._record("reconstruction", reconstruction, batch_size)
        self._record("kl", weighted_kl, batch_size, raw=kl)
        return reconstruction + weighted_kl


def finite_nonnegative(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and non-negative") from exc
    if not np.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, *, hidden_dim: int = 128, output_dim: int = 64):
        super().__init__()
        self.input_dim = positive_int(input_dim, "input_dim")
        self.hidden_dim = positive_int(hidden_dim, "hidden_dim")
        self.output_dim = positive_int(output_dim, "output_dim")
        self.network = nn.Sequential(nn.Linear(self.input_dim, self.hidden_dim), nn.GELU(), nn.Linear(self.hidden_dim, self.output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TwoViewEncoder(nn.Module):
    """Encoder/projector infrastructure returning normalized representations for two views."""

    def __init__(self, encoder: nn.Module, projector: ProjectionHead, *, normalize: bool = True):
        super().__init__()
        if not isinstance(encoder, nn.Module) or not isinstance(projector, nn.Module):
            raise TypeError("encoder and projector must be torch modules")
        self.encoder = encoder
        self.projector = projector
        self.normalize = bool(normalize)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        output = self.encoder(x)
        if isinstance(output, Mapping):
            output = output.get("latent", output.get("features"))
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise TypeError("encoder must return a tensor or mapping containing one")
        return output

    def project(self, x: torch.Tensor) -> torch.Tensor:
        projected = self.projector(x)
        return F.normalize(projected, dim=-1) if self.normalize else projected

    def forward(self, view_one: torch.Tensor, view_two: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.project(self.encode(view_one)), self.project(self.encode(view_two))


class NTXentLoss(ComponentLoss):
    """Symmetric normalized temperature-scaled cross entropy for paired views."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = finite_positive(temperature, "temperature")

    def forward(self, projection_one: torch.Tensor, projection_two: torch.Tensor) -> torch.Tensor:
        if projection_one.ndim != 2 or projection_two.ndim != 2:
            raise ValueError("contrastive projections must be two-dimensional")
        if projection_one.shape != projection_two.shape or projection_one.shape[0] < 2:
            raise ValueError("projection views must have identical non-trivial shapes")
        z_one = F.normalize(projection_one.float(), dim=-1)
        z_two = F.normalize(projection_two.float(), dim=-1)
        representations = torch.cat([z_one, z_two], dim=0)
        logits = representations @ representations.T / self.temperature
        self_mask = torch.eye(len(representations), dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(self_mask, torch.finfo(logits.dtype).min)
        batch = projection_one.shape[0]
        labels = (torch.arange(batch, device=logits.device) + batch) % (2 * batch)
        loss = 0.5 * (F.cross_entropy(logits[:batch], labels[:batch]) + F.cross_entropy(logits[batch:], labels[batch:]))
        positive_mask = torch.zeros_like(logits, dtype=torch.bool)
        positive_mask[:batch, batch:] = torch.eye(batch, dtype=torch.bool, device=logits.device)
        positive_mask[batch:, :batch] = torch.eye(batch, dtype=torch.bool, device=logits.device)
        negative_mask = ~(self_mask | positive_mask)
        positive = logits[positive_mask].mean()
        negative = logits[negative_mask].mean()
        self._record("ntxent", loss, batch)
        self._record("positive_logit", positive, batch)
        self._record("negative_logit", negative, batch)
        return loss


class SupervisedContrastiveLoss(ComponentLoss):
    """Supervised contrastive objective; labels=None reduces to NT-Xent."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = finite_positive(temperature, "temperature")
        self.ntxent = NTXentLoss(temperature)

    def forward(self, projection_one: torch.Tensor, projection_two: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        if labels is None:
            return self.ntxent(projection_one, projection_two)
        if projection_one.shape != projection_two.shape or projection_one.shape[0] != labels.numel():
            raise ValueError("views and labels must be row-aligned")
        if projection_one.shape[0] < 2:
            raise ValueError("supervised contrastive learning requires at least two samples")
        representations = F.normalize(torch.cat([projection_one, projection_two], dim=0).float(), dim=-1)
        duplicated_labels = torch.cat([labels, labels], dim=0)
        logits = representations @ representations.T / self.temperature
        logits = logits.masked_fill(torch.eye(len(logits), dtype=torch.bool, device=logits.device), torch.finfo(logits.dtype).min)
        positive_mask = duplicated_labels[:, None] == duplicated_labels[None, :]
        positive_mask.fill_diagonal_(False)
        if not positive_mask.any(dim=1).all():
            raise ValueError("every sample needs at least one same-class positive")
        log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        per_sample = -(positive_mask * log_probability).sum(dim=1) / positive_mask.sum(dim=1)
        loss = per_sample.mean()
        self._record("supcon", loss, int(labels.numel()))
        return loss


class VICRegLoss(ComponentLoss):
    """Variance-invariance-covariance regularization for two representations."""

    def __init__(self, *, invariance_weight: float = 25.0, variance_weight: float = 25.0, covariance_weight: float = 1.0, eps: float = 1e-4):
        super().__init__()
        self.invariance_weight = finite_nonnegative(invariance_weight, "invariance_weight")
        self.variance_weight = finite_nonnegative(variance_weight, "variance_weight")
        self.covariance_weight = finite_nonnegative(covariance_weight, "covariance_weight")
        self.eps = finite_positive(eps, "eps")

    @staticmethod
    def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
        return x.flatten()[:-1].view(x.shape[0] - 1, x.shape[1] + 1)[:, 1:].flatten()

    def forward(self, projection_one: torch.Tensor, projection_two: torch.Tensor) -> torch.Tensor:
        if projection_one.shape != projection_two.shape or projection_one.shape[0] < 2:
            raise ValueError("VICReg requires identical views with at least two samples")
        invariance = F.mse_loss(projection_one, projection_two)
        variance = 0.0
        covariance = 0.0
        for representation in (projection_one, projection_two):
            centered = representation - representation.mean(dim=0)
            std = torch.sqrt(centered.square().mean(dim=0) + self.eps)
            variance = variance + F.relu(1.0 - std).mean()
            covariance = covariance + self._off_diagonal(centered.T @ centered / (representation.shape[0] - 1)).square().sum() / representation.shape[1]
        variance = variance / 2
        covariance = covariance / 2
        batch = int(projection_one.shape[0])
        weighted_invariance = self.invariance_weight * invariance
        weighted_variance = self.variance_weight * variance
        weighted_covariance = self.covariance_weight * covariance
        self._record("invariance", weighted_invariance, batch, raw=invariance)
        self._record("variance", weighted_variance, batch, raw=variance)
        self._record("covariance", weighted_covariance, batch, raw=covariance)
        return weighted_invariance + weighted_variance + weighted_covariance


def finite_positive(value: Any, name: str) -> float:
    result = finite_nonnegative(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _extract_output(output: Any, key: str) -> torch.Tensor:
    if isinstance(output, Mapping):
        if key not in output:
            raise KeyError(f"output does not contain {key!r}")
        output = output[key]
    if isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise TypeError("representation output must be a tensor")
    return output


def extract_embeddings(
    model: nn.Module,
    X: Any,
    *,
    method: str | Callable[[nn.Module, torch.Tensor], Any] = "encode",
    output_key: str = "latent",
    layer: str | nn.Module | None = None,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
    flatten: bool = True,
    normalize: bool = False,
) -> np.ndarray:
    """Extract batched encode/forward/callable or hooked representations as NumPy."""
    if not isinstance(model, nn.Module):
        transformer = getattr(model, "transform", None)
        if callable(transformer):
            return np.asarray(transformer(X), dtype=np.float32)
        for name in ("decision_function", "predict_proba"):
            function = getattr(model, name, None)
            if callable(function):
                return np.asarray(function(X), dtype=np.float32)
        raise TypeError("model must be a torch module or expose transform/decision_function/predict_proba")
    batch_size = positive_int(batch_size, "batch_size")
    if layer is not None:
        if method != "encode":
            raise ValueError("pass either method or layer, not both")
        from .analysis import capture_activations
        values = capture_activations(model, X, layer, batch_size=batch_size, device=device)
        result = next(iter(values.values()))
        return F.normalize(torch.as_tensor(result), dim=1).numpy() if normalize else result
    values = as_float_tensor(X)
    if values.ndim != 2:
        raise ValueError("X must be a two-dimensional feature array")
    selected = resolve_device(device)
    parameter = next(model.parameters(), None)
    dtype = parameter.dtype if parameter is not None and parameter.is_floating_point() else torch.float32
    model.to(selected)
    was_training = model.training
    outputs: list[torch.Tensor] = []
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, len(values), batch_size):
                batch = values[start:start + batch_size].to(selected, dtype=dtype)
                if callable(method):
                    output = method(model, batch)
                elif method == "encode":
                    encoder = getattr(model, "encode", None)
                    if not callable(encoder):
                        raise AttributeError("model does not expose encode(); choose method='forward'")
                    output = encoder(batch)
                elif method == "forward":
                    output = model(batch)
                else:
                    raise ValueError("method must be 'encode', 'forward', or a callable")
                tensor = _extract_output(output, output_key).detach().cpu()
                if flatten and tensor.ndim > 2:
                    tensor = tensor.reshape(tensor.shape[0], -1)
                outputs.append(tensor)
    finally:
        model.train(was_training)
    if not outputs:
        return np.empty((0, 0), dtype=np.float32)
    result = torch.cat(outputs, dim=0)
    if normalize:
        result = F.normalize(result.float(), dim=1)
    return to_numpy(result)


def _effective_rank(values: np.ndarray) -> float:
    matrix = values.astype(np.float64, copy=False)
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(matrix, compute_uv=False)
    if not len(singular) or singular[0] <= 0:
        return 0.0
    probabilities = singular ** 2 / np.sum(singular ** 2)
    probabilities = probabilities[probabilities > 0]
    return float(np.exp(-np.sum(probabilities * np.log(probabilities))))


def linear_cka(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Centered linear CKA between row-aligned representations."""
    first = _validate_representation(reference, "reference")
    second = _validate_representation(candidate, "candidate")
    if first.shape[0] != second.shape[0] or first.shape[0] < 2:
        raise ValueError("representations must be row-aligned with at least two samples")
    first = first.astype(np.float64) - first.astype(np.float64).mean(axis=0, keepdims=True)
    second = second.astype(np.float64) - second.astype(np.float64).mean(axis=0, keepdims=True)
    gram_one = first @ first.T
    gram_two = second @ second.T
    denominator = np.linalg.norm(gram_one) * np.linalg.norm(gram_two)
    return float(np.sum(gram_one * gram_two) / denominator) if denominator > 0 else 0.0


def _validate_representation(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty two-dimensional representation")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def compare_representations(
    reference: Any,
    candidate: Any,
    labels: Any = None,
    *,
    n_neighbors: int = 5,
) -> dict[str, Any]:
    """Compare geometry, effective rank, local neighborhoods, CKA, and optional labels."""
    first = _validate_representation(reference, "reference")
    second = _validate_representation(candidate, "candidate")
    if first.shape[0] != second.shape[0]:
        raise ValueError("reference and candidate must have equal sample counts")
    n_samples = first.shape[0]
    k = min(positive_int(n_neighbors, "n_neighbors"), n_samples - 1)
    if k < 1:
        raise ValueError("at least two samples are required for neighborhood comparison")
    from sklearn.neighbors import NearestNeighbors
    neighbors_one = NearestNeighbors(n_neighbors=k + 1).fit(first).kneighbors(first, return_distance=False)[:, 1:]
    neighbors_two = NearestNeighbors(n_neighbors=k + 1).fit(second).kneighbors(second, return_distance=False)[:, 1:]
    overlap = np.mean([len(set(a) & set(b)) / k for a, b in zip(neighbors_one, neighbors_two)])
    result: dict[str, Any] = {
        "samples": n_samples,
        "linear_cka": linear_cka(first, second),
        "effective_rank": {"reference": _effective_rank(first), "candidate": _effective_rank(second)},
        "mean_feature_variance": {"reference": float(first.var(axis=0).mean()), "candidate": float(second.var(axis=0).mean())},
        "mean_sample_norm": {"reference": float(np.linalg.norm(first, axis=1).mean()), "candidate": float(np.linalg.norm(second, axis=1).mean())},
        "neighbor_overlap_at_k": {"k": k, "value": float(overlap)},
    }
    if labels is not None:
        target = np.asarray(labels)
        if target.ndim != 1 or len(target) != n_samples:
            raise ValueError("labels must be one-dimensional and row-aligned")
        classes, counts = np.unique(target, return_counts=True)
        label_metrics: dict[str, Any] = {"classes": len(classes)}
        if 2 <= len(classes) < n_samples:
            from sklearn.metrics import silhouette_score
            from sklearn.model_selection import StratifiedKFold, cross_val_score
            from sklearn.neighbors import KNeighborsClassifier
            label_metrics["silhouette"] = {
                "reference": float(silhouette_score(first, target)),
                "candidate": float(silhouette_score(second, target)),
            }
            if counts.min() >= 2:
                folds = min(3, int(counts.min()))
                classifier = KNeighborsClassifier(n_neighbors=k)
                cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
                label_metrics["knn_cv_accuracy"] = {
                    "reference": float(cross_val_score(classifier, first, target, cv=cv).mean()),
                    "candidate": float(cross_val_score(KNeighborsClassifier(n_neighbors=k), second, target, cv=cv).mean()),
                }
        result["label_metrics"] = label_metrics
    return result


__all__ = [
    "Autoencoder", "NTXentLoss", "ProjectionHead", "SupervisedContrastiveLoss",
    "TwoViewEncoder", "VAELoss", "VICRegLoss", "VariationalAutoencoder",
    "compare_representations", "extract_embeddings", "linear_cka",
]
