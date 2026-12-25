from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
from tests.parity.harness import (
    Tolerance,
    assert_close,
    copy_module_state,
)

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch", reason="torch parity suite requires torch")

type ModelFactory = Callable[[], tuple[ff.nn.Module, torch.nn.Module]]

FLOAT64_TRAINING = Tolerance(rtol=1e-8, atol=1e-10)
FLOAT32_TRAINING = Tolerance(rtol=3e-5, atol=3e-6)


@dataclass(frozen=True, slots=True)
class TrainingCase:
    name: str
    factory: ModelFactory
    inputs: np.ndarray
    targets: np.ndarray
    steps: int
    learning_rate: float
    tolerance: Tolerance


def _normal(
    shape: tuple[int, ...],
    seed: int,
    *,
    dtype: type[np.float32] | type[np.float64] = np.float64,
) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape).astype(dtype)


TRAINING_CASES = (
    TrainingCase(
        "mlp_float64_thirty_steps",
        lambda: (
            ff.nn.Sequential(
                ff.nn.Linear(4, 7, dtype=ff.float64),
                ff.nn.GELU(approximate="none"),
                ff.nn.Linear(7, 3, dtype=ff.float64),
            ),
            torch.nn.Sequential(
                torch.nn.Linear(4, 7, dtype=torch.float64),
                torch.nn.GELU(approximate="none"),
                torch.nn.Linear(7, 3, dtype=torch.float64),
            ),
        ),
        _normal((6, 4), 921),
        _normal((6, 3), 922),
        30,
        0.02,
        FLOAT64_TRAINING,
    ),
    TrainingCase(
        "cnn_float64",
        lambda: (
            ff.nn.Sequential(
                ff.nn.Conv2d(2, 3, 3, padding=1, dtype=ff.float64),
                ff.nn.ReLU(),
                ff.nn.AvgPool2d(2),
                ff.nn.Flatten(),
                ff.nn.Linear(12, 2, dtype=ff.float64),
            ),
            torch.nn.Sequential(
                torch.nn.Conv2d(2, 3, 3, padding=1, dtype=torch.float64),
                torch.nn.ReLU(),
                torch.nn.AvgPool2d(2),
                torch.nn.Flatten(),
                torch.nn.Linear(12, 2, dtype=torch.float64),
            ),
        ),
        _normal((3, 2, 4, 4), 923),
        _normal((3, 2), 924),
        10,
        0.01,
        FLOAT64_TRAINING,
    ),
    TrainingCase(
        "transformer_float32",
        lambda: (
            ff.nn.TransformerEncoderLayer(
                4,
                2,
                dim_feedforward=7,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                dtype=ff.float32,
            ),
            torch.nn.TransformerEncoderLayer(
                4,
                2,
                dim_feedforward=7,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                dtype=torch.float32,
            ),
        ),
        _normal((2, 3, 4), 925, dtype=np.float32),
        _normal((2, 3, 4), 926, dtype=np.float32),
        10,
        0.005,
        FLOAT32_TRAINING,
    ),
)


@pytest.mark.parametrize("case", TRAINING_CASES, ids=lambda case: case.name)
def test_end_to_end_training_matches_torch(case: TrainingCase) -> None:
    module, reference = case.factory()
    copy_module_state(module, reference)
    actual_inputs = ff.tensor(case.inputs)
    actual_targets = ff.tensor(case.targets)
    expected_inputs = torch.from_numpy(case.inputs.copy())
    expected_targets = torch.from_numpy(case.targets.copy())
    actual_optimizer = ff.optim.SGD(
        module.parameters(),
        lr=case.learning_rate,
        momentum=0.6,
    )
    expected_optimizer = torch.optim.SGD(
        reference.parameters(),
        lr=case.learning_rate,
        momentum=0.6,
    )

    for _ in range(case.steps):
        actual_prediction = module(actual_inputs)
        expected_prediction = reference(expected_inputs)
        assert isinstance(actual_prediction, ff.Tensor)
        assert isinstance(expected_prediction, torch.Tensor)
        actual_loss = ff.mse_loss(actual_prediction, actual_targets)
        expected_loss = torch.nn.functional.mse_loss(
            expected_prediction,
            expected_targets,
        )

        assert_close(
            actual_loss.numpy(),
            expected_loss.detach().cpu().numpy(),
            tolerance=case.tolerance,
        )
        actual_loss.backward()
        torch.autograd.backward(expected_loss)
        actual_optimizer.step()
        expected_optimizer.step()
        actual_optimizer.zero_grad()
        expected_optimizer.zero_grad()

    actual_state = module.state_dict()
    expected_state = reference.state_dict()
    assert actual_state.keys() == expected_state.keys()
    for name, actual_value in actual_state.items():
        assert_close(
            actual_value,
            expected_state[name].detach().cpu().numpy(),
            tolerance=case.tolerance,
        )
