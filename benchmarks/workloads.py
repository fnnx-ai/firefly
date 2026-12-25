"""Equivalent Firefly and PyTorch models with matching state dictionary keys."""

from dataclasses import dataclass
from typing import cast

import torch

import firefly as ff


class FireflyAttention(ff.nn.Module):
    attention: ff.nn.MultiheadAttention

    def __init__(self) -> None:
        super().__init__()
        self.attention = ff.nn.MultiheadAttention(128, 4, batch_first=True)

    def forward(self, x: ff.Tensor) -> ff.Tensor:
        result, _ = self.attention(x, x, x, need_weights=False)
        return cast(ff.Tensor, result)


class TorchAttention(torch.nn.Module):
    attention: torch.nn.MultiheadAttention

    def __init__(self) -> None:
        super().__init__()
        self.attention = torch.nn.MultiheadAttention(128, 4, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result, _ = self.attention(x, x, x, need_weights=False)
        return cast(torch.Tensor, result)


class FireflyScan(ff.nn.Module):
    projection: ff.nn.Linear

    def __init__(self) -> None:
        super().__init__()
        self.projection = ff.nn.Linear(128, 64)

    def step(self, state: ff.Tensor, item: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
        updated = ff.tanh(self.projection(ff.concat((state, item), axis=1)))
        return updated, updated

    def forward(self, x: ff.Tensor) -> ff.Tensor:
        initial = ff.constant_of_shape([x.shape[0], 64])
        _, history = ff.scan(self.step, initial, x, axis=1)
        return history


class TorchScan(torch.nn.Module):
    projection: torch.nn.Linear

    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(128, 64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = x.new_zeros((x.shape[0], 64))
        history = []
        for item in x.unbind(dim=1):
            state = torch.tanh(self.projection(torch.cat((state, item), dim=1)))
            history.append(state)
        return torch.stack(history, dim=1)


@dataclass(frozen=True)
class Workload:
    shape: tuple[int, ...]
    firefly: ff.nn.Module
    torch_model: torch.nn.Module


def build(name: str) -> Workload:
    if name in ("mlp-small", "mlp-large"):
        batch, width = (1, 128) if name == "mlp-small" else (256, 512)
        return Workload(
            (batch, width),
            ff.nn.Sequential(
                ff.nn.Linear(width, 2 * width),
                ff.nn.ReLU(),
                ff.nn.Linear(2 * width, width),
            ),
            torch.nn.Sequential(
                torch.nn.Linear(width, 2 * width),
                torch.nn.ReLU(),
                torch.nn.Linear(2 * width, width),
            ),
        )
    if name == "cnn":
        return Workload(
            (4, 3, 16, 16),
            ff.nn.Sequential(
                ff.nn.Conv2d(3, 8, 3, padding=1), ff.nn.ReLU(), ff.nn.AvgPool2d(2)
            ),
            torch.nn.Sequential(
                torch.nn.Conv2d(3, 8, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.AvgPool2d(2),
            ),
        )
    if name == "attention":
        return Workload((4, 64, 128), FireflyAttention(), TorchAttention())
    if name == "scan":
        return Workload((8, 16, 64), FireflyScan(), TorchScan())
    raise ValueError(f"Unknown workload {name!r}")
