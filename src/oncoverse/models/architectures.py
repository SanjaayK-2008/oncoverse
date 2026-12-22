from __future__ import annotations

import torch
from torch import nn

from ..core.exceptions import ConfigurationError
from .neural_networks import BaseNeuralModel, MLP, _activation, initialize_weights


class AttentionMLP(BaseNeuralModel):
    def __init__(self, input_dim: int, output_dim: int, *, hidden_dims=(128, 64), attention_dim=32, dropout=0.2, task="classification", **mlp_kwargs):
        super().__init__(input_dim=input_dim, output_dim=output_dim, task=task)
        self.attention = nn.Sequential(nn.Linear(input_dim, attention_dim), nn.Tanh(), nn.Linear(attention_dim, input_dim), nn.Sigmoid())
        self.mlp = MLP(input_dim, output_dim, hidden_dims=hidden_dims, dropout=dropout, task=task, **mlp_kwargs)
        self.apply(lambda module: initialize_weights(module, mlp_kwargs.get("initialization", "xavier")))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x * self.attention(x))

    def get_config(self) -> dict[str, Any]:
        return {**self.mlp.get_config(), "model": "AttentionMLP", "attention_dim": self.attention[0].out_features}


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(nn.Linear(width, width), nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width), nn.BatchNorm1d(width))
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class ResidualMLP(BaseNeuralModel):
    def __init__(self, input_dim: int, output_dim: int, *, hidden_dim=128, n_blocks=2, dropout=0.1, task="classification", initialization="xavier"):
        super().__init__(input_dim=input_dim, output_dim=output_dim, task=task)
        if hidden_dim < 1 or n_blocks < 1:
            raise ConfigurationError("hidden_dim and n_blocks must be positive")
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout_rate = dropout
        self.initialization = initialization
        self.apply(lambda module: initialize_weights(module, initialization))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = _activation("gelu")(self.input_projection(x))
        return self.output_layer(self.blocks(hidden))

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "model": "ResidualMLP", "hidden_dim": self.hidden_dim, "n_blocks": self.n_blocks, "dropout": self.dropout_rate, "initialization": self.initialization}


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(torch.relu(self.bn(self.conv(x))))


class ImageCNN(BaseNeuralModel):
    def __init__(self, input_dim: int, output_dim: int, *, in_channels=1, channels=(16, 32, 64), dropout=0.3, task="classification", initialization="xavier"):
        super().__init__(input_dim=input_dim, output_dim=output_dim, task=task)
        if in_channels < 1 or not channels:
            raise ConfigurationError("in_channels must be positive and channels cannot be empty")
        blocks: list[nn.Module] = []
        previous = in_channels
        for channel in channels:
            blocks.append(ConvBlock(previous, channel))
            previous = channel
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(previous, output_dim))
        self.in_channels = in_channels
        self.channels = tuple(channels)
        self.dropout_rate = dropout
        self.initialization = initialization
        self.apply(lambda module: initialize_weights(module, initialization))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ConfigurationError("ImageCNN expects NCHW image tensors")
        return self.classifier(self.pool(self.features(x)))

    def target_layer(self) -> nn.Module:
        return self.features[-1].conv

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "model": "ImageCNN", "in_channels": self.in_channels, "channels": list(self.channels), "dropout": self.dropout_rate, "initialization": self.initialization}


def build_multilayer_perceptron(input_dim: int, output_dim: int, **kwargs: Any) -> MLP:
    return MLP(input_dim, output_dim, **kwargs)


def build_attention_network(input_dim: int, output_dim: int, **kwargs: Any) -> AttentionMLP:
    return AttentionMLP(input_dim, output_dim, **kwargs)


def build_residual_network(input_dim: int, output_dim: int, **kwargs: Any) -> ResidualMLP:
    return ResidualMLP(input_dim, output_dim, **kwargs)
