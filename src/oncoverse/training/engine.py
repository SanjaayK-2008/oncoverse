from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from ..utils.device import get_device


def make_loader(X: Any, y: Any, *, batch_size: int, shuffle: bool = False, generator: torch.Generator | None = None) -> DataLoader:
    features = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    if y is None:
        dataset = TensorDataset(features)
    else:
        dtype = torch.long if np.asarray(y).dtype.kind in "iu" else torch.float32
        targets = torch.as_tensor(np.asarray(y), dtype=dtype)
        dataset = TensorDataset(features, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None, drop_last=False)


@torch.no_grad()
def evaluate_one_epoch(model: torch.nn.Module, dataloader: DataLoader, loss_fn: torch.nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in dataloader:
        inputs = batch[0].to(device)
        targets = batch[1].to(device) if len(batch) > 1 else None
        outputs = model(inputs)
        if targets is None:
            continue
        loss = loss_fn(outputs, targets)
        total_loss += float(loss.detach()) * len(inputs)
        total_samples += len(inputs)
    return {"loss": total_loss / max(total_samples, 1), "samples": float(total_samples)}


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    *,
    gradient_clip: float | None = None,
    show_progress: bool = False,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    iterator = tqdm(dataloader, leave=False, disable=not show_progress, desc="training")
    for batch in iterator:
        inputs = batch[0].to(device, non_blocking=True)
        targets = batch[1].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss became non-finite; check inputs and learning rate")
        loss.backward()
        if gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        total_loss += float(loss.detach()) * len(inputs)
        total_samples += len(inputs)
        if show_progress:
            iterator.set_postfix(loss=float(loss.detach()))
    return {"loss": total_loss / max(total_samples, 1), "samples": float(total_samples)}


@torch.no_grad()
def predict_torch(model: torch.nn.Module, X: Any, *, device: str | torch.device = "cpu", batch_size: int = 1024) -> np.ndarray:
    selected_device = get_device(device)
    model.eval()
    model.to(selected_device)
    outputs: list[np.ndarray] = []
    values = np.asarray(X, dtype=np.float32)
    for start in range(0, len(values), batch_size):
        batch = torch.as_tensor(values[start:start + batch_size], dtype=torch.float32, device=selected_device)
        outputs.append(model(batch).detach().cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty((0,), dtype=np.float32)
