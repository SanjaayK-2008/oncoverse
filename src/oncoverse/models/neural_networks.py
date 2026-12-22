from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from ..core.exceptions import ConfigurationError, ModelError
from ..utils.device import get_device


def _activation(name: str) -> nn.Module:
    activations = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh, "leaky_relu": nn.LeakyReLU, "elu": nn.ELU}
    if name not in activations:
        raise ConfigurationError(f"Unknown activation '{name}'. Available: {', '.join(sorted(activations))}")
    return activations[name]()


def initialize_weights(module: nn.Module, method: str = "xavier") -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        if method == "xavier":
            nn.init.xavier_uniform_(module.weight)
        elif method == "kaiming":
            nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        elif method == "orthogonal":
            nn.init.orthogonal_(module.weight)
        elif method == "normal":
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        else:
            raise ConfigurationError(f"Unknown weight initialization method: {method}")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class BaseNeuralModel(nn.Module):
    model_kind = "torch"

    def __init__(self, *, input_dim: int, output_dim: int, task: str = "classification"):
        super().__init__()
        if input_dim < 1 or output_dim < 1:
            raise ConfigurationError("input_dim and output_dim must be positive")
        if task not in {"classification", "regression"}:
            raise ConfigurationError("task must be classification or regression")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.task = task
        self.supports_probability = task == "classification"

    def get_config(self) -> dict[str, Any]:
        return {"model": type(self).__name__, "input_dim": self.input_dim, "output_dim": self.output_dim, "task": self.task}

    def predict_proba(self, X: Any, *, device: str = "cpu", batch_size: int = 1024) -> np.ndarray:
        if self.task != "classification":
            raise ModelError("Probability predictions are only available for classification")
        probabilities = self._forward_batches(X, device=device, batch_size=batch_size, probability=True)
        if self.output_dim == 1:
            positive = probabilities.reshape(-1)
            return np.column_stack([1 - positive, positive])
        return probabilities

    def predict(self, X: Any, *, device: str = "cpu", batch_size: int = 1024, threshold: float = 0.5) -> np.ndarray:
        output = self._forward_batches(X, device=device, batch_size=batch_size, probability=False)
        if self.task == "regression":
            return output.reshape(-1)
        if self.output_dim == 1:
            return (output.reshape(-1) >= threshold).astype(np.int64)
        return np.argmax(output, axis=1).astype(np.int64)

    @torch.no_grad()
    def _forward_batches(self, X: Any, *, device: str, batch_size: int, probability: bool) -> np.ndarray:
        if isinstance(X, torch.Tensor):
            values = X.detach().cpu().numpy()
        else:
            values = np.asarray(X, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.input_dim:
            raise ModelError(f"Expected a 2D array with {self.input_dim} features, got {values.shape}")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        selected_device = get_device(device)
        was_training = self.training
        self.eval()
        outputs: list[np.ndarray] = []
        try:
            for start in range(0, len(values), batch_size):
                batch = torch.as_tensor(values[start:start + batch_size], dtype=torch.float32, device=selected_device)
                logits = self(batch)
                if probability:
                    if self.output_dim == 1:
                        result = torch.sigmoid(logits)
                    else:
                        result = torch.softmax(logits, dim=1)
                else:
                    result = logits
                outputs.append(result.detach().cpu().numpy())
        finally:
            self.train(was_training)
        return np.concatenate(outputs, axis=0) if outputs else np.empty((0, self.output_dim), dtype=np.float32)


class MLP(BaseNeuralModel):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dims: list[int] | tuple[int, ...] = (128, 64),
        activation: str = "relu",
        dropout: float = 0.2,
        batch_norm: bool = True,
        initialization: str = "xavier",
        task: str = "classification",
    ):
        super().__init__(input_dim=input_dim, output_dim=output_dim, task=task)
        if not hidden_dims or any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in hidden_dims):
            raise ConfigurationError("hidden_dims must contain positive integers")
        if not 0 <= dropout < 1:
            raise ConfigurationError("dropout must be in [0, 1)")
        self.hidden_dims = tuple(hidden_dims)
        self.activation_name = activation
        self.dropout_rate = dropout
        self.use_batch_norm = batch_norm
        self.initialization = initialization
        layers: list[nn.Module] = []
        previous = input_dim
        for size in hidden_dims:
            layers.append(nn.Linear(previous, size))
            if batch_norm:
                layers.append(nn.BatchNorm1d(size))
            layers.append(_activation(activation))
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = size
        layers.append(nn.Linear(previous, output_dim))
        self.network = nn.Sequential(*layers)
        self.apply(lambda module: initialize_weights(module, initialization))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(), "hidden_dims": list(self.hidden_dims), "activation": self.activation_name,
            "dropout": self.dropout_rate, "batch_norm": self.use_batch_norm, "initialization": self.initialization,
        }
