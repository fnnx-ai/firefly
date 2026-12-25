from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
from tests.parity.harness import assert_close

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch", reason="torch parity suite requires torch")

type FireflyOptimizerFactory = Callable[
    [Iterable[ff.Parameter]],
    ff.optim.Optimizer,
]
type TorchOptimizerFactory = Callable[
    [Iterable[torch.Tensor]],
    torch.optim.Optimizer,
]


@dataclass(frozen=True, slots=True)
class OptimizerCase:
    name: str
    firefly_factory: FireflyOptimizerFactory
    torch_factory: TorchOptimizerFactory


OPTIMIZER_CASES = (
    OptimizerCase(
        "sgd",
        lambda parameters: ff.optim.SGD(
            parameters,
            lr=0.03,
            weight_decay=0.02,
        ),
        lambda parameters: torch.optim.SGD(
            parameters,
            lr=0.03,
            weight_decay=0.02,
        ),
    ),
    OptimizerCase(
        "sgd_momentum",
        lambda parameters: ff.optim.SGD(
            parameters,
            lr=0.03,
            momentum=0.8,
            weight_decay=0.02,
        ),
        lambda parameters: torch.optim.SGD(
            parameters,
            lr=0.03,
            momentum=0.8,
            weight_decay=0.02,
        ),
    ),
    OptimizerCase(
        "adam",
        lambda parameters: ff.optim.Adam(
            parameters,
            lr=0.01,
            betas=(0.7, 0.85),
            eps=1e-7,
            weight_decay=0.02,
        ),
        lambda parameters: torch.optim.Adam(
            parameters,
            lr=0.01,
            betas=(0.7, 0.85),
            eps=1e-7,
            weight_decay=0.02,
        ),
    ),
    OptimizerCase(
        "adamw",
        lambda parameters: ff.optim.AdamW(
            parameters,
            lr=0.01,
            betas=(0.7, 0.85),
            eps=1e-7,
            weight_decay=0.02,
        ),
        lambda parameters: torch.optim.AdamW(
            parameters,
            lr=0.01,
            betas=(0.7, 0.85),
            eps=1e-7,
            weight_decay=0.02,
        ),
    ),
)


@pytest.mark.parametrize("case", OPTIMIZER_CASES, ids=lambda case: case.name)
def test_optimizer_trajectory_matches_torch_for_twenty_steps(
    case: OptimizerCase,
) -> None:
    random = np.random.default_rng(901)
    initial_values = (
        random.normal(size=(2, 3)),
        random.normal(size=(4,)),
    )
    actual_parameters = tuple(
        ff.Parameter(value.copy(), dtype=ff.float64) for value in initial_values
    )
    expected_parameters = tuple(
        torch.tensor(value.copy(), dtype=torch.float64, requires_grad=True)
        for value in initial_values
    )
    actual_optimizer = case.firefly_factory(actual_parameters)
    expected_optimizer = case.torch_factory(expected_parameters)
    gradient_sequence = tuple(
        tuple(random.normal(size=value.shape) for value in initial_values)
        for _ in range(20)
    )

    for gradients in gradient_sequence:
        actual_objective = sum(
            (
                ff.reduce_sum(parameter * gradient)
                for parameter, gradient in zip(
                    actual_parameters,
                    gradients,
                    strict=True,
                )
            ),
            start=ff.tensor(np.asarray(0.0, dtype=np.float64)),
        )
        actual_objective.backward()
        for parameter, gradient in zip(
            expected_parameters,
            gradients,
            strict=True,
        ):
            parameter.grad = torch.from_numpy(gradient.copy())

        actual_optimizer.step()
        expected_optimizer.step()

        for actual_parameter, expected_parameter in zip(
            actual_parameters,
            expected_parameters,
            strict=True,
        ):
            assert_close(
                actual_parameter.numpy(),
                expected_parameter.detach().cpu().numpy(),
            )
        actual_optimizer.zero_grad()
        expected_optimizer.zero_grad()

    assert actual_optimizer.step_count == 20


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_sgd_preserves_momentum_while_disabled(device: str) -> None:
    initial = np.asarray([0.3, -0.5], dtype=np.float32)
    param = ff.Parameter(initial, device=device)
    ref = torch.tensor(initial, requires_grad=True)
    optimizer = ff.optim.SGD([param], lr=0.1)
    reference = torch.optim.SGD([ref], lr=0.1)
    rng = np.random.default_rng(128)

    for momentum, decay in [(0.0, 0.0), (0.9, 0.0), (0.0, 0.05), (0.8, 0.01)] * 4:
        optimizer.momentum = momentum
        optimizer.weight_decay = decay
        reference.param_groups[0].update(momentum=momentum, weight_decay=decay)
        optimizer.zero_grad()
        reference.zero_grad()
        data = rng.standard_normal(initial.shape, dtype=np.float32)
        (param * data).sum().backward()
        torch.autograd.backward((ref * torch.from_numpy(data)).sum())
        optimizer.step()
        reference.step()
        assert param.grad is not None
        assert ref.grad is not None
        assert_close(param.grad.numpy(), ref.grad.numpy())
        assert_close(param.numpy(), ref.detach().numpy())
