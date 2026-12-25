from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest

import firefly as ff
from tests.parity.harness import (
    FLOAT32,
    Tolerance,
    assert_close,
    torch_onnx_layer_norm,
)

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch", reason="torch parity suite requires torch")

type FireflyCall = Callable[
    [tuple[ff.Tensor, ...]],
    ff.Tensor | tuple[ff.Tensor, ...],
]
type TorchCall = Callable[
    [tuple[torch.Tensor, ...]],
    torch.Tensor | tuple[torch.Tensor, ...],
]


@dataclass(frozen=True, slots=True)
class FunctionalCase:
    name: str
    firefly_call: FireflyCall
    torch_call: TorchCall
    inputs: tuple[np.ndarray, ...]
    differentiable: tuple[bool, ...]
    tolerance: Tolerance | None = None


def _normal(
    shape: tuple[int, ...],
    seed: int,
    *,
    dtype: npt.DTypeLike = np.float64,
) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape).astype(dtype)


def _positive(shape: tuple[int, ...], seed: int) -> np.ndarray:
    return np.abs(_normal(shape, seed)) + 0.5


FUNCTIONAL_CASES = (
    FunctionalCase(
        "linear",
        lambda values: ff.nn.functional.linear(*values),
        lambda values: torch.nn.functional.linear(*values),
        (
            _normal((2, 4), 851),
            _normal((3, 4), 852),
            _normal((3,), 853),
        ),
        (True, True, True),
    ),
    FunctionalCase(
        "conv1d",
        lambda values: ff.nn.functional.conv1d(
            values[0],
            values[1],
            values[2],
            stride=1,
            padding=1,
        ),
        lambda values: torch.nn.functional.conv1d(
            values[0],
            values[1],
            values[2],
            stride=1,
            padding=1,
        ),
        (
            _normal((2, 2, 5), 854),
            _normal((3, 2, 3), 855),
            _normal((3,), 856),
        ),
        (True, True, True),
    ),
    FunctionalCase(
        "conv2d",
        lambda values: ff.nn.functional.conv2d(
            values[0],
            values[1],
            values[2],
            stride=1,
            padding=1,
        ),
        lambda values: torch.nn.functional.conv2d(
            values[0],
            values[1],
            values[2],
            stride=1,
            padding=1,
        ),
        (
            _normal((2, 2, 4, 5), 857),
            _normal((3, 2, 3, 3), 858),
            _normal((3,), 859),
        ),
        (True, True, True),
    ),
    FunctionalCase(
        "conv_transpose2d",
        lambda values: ff.nn.functional.conv_transpose2d(
            values[0],
            values[1],
            values[2],
            stride=2,
            padding=1,
            output_padding=1,
        ),
        lambda values: torch.nn.functional.conv_transpose2d(
            values[0],
            values[1],
            values[2],
            stride=2,
            padding=1,
            output_padding=1,
        ),
        (
            _normal((2, 2, 3, 4), 860),
            _normal((2, 3, 3, 3), 861),
            _normal((3,), 862),
        ),
        (True, True, True),
    ),
    FunctionalCase(
        "max_pool2d",
        lambda values: ff.nn.functional.max_pool2d(
            values[0],
            2,
            stride=1,
        ),
        lambda values: torch.nn.functional.max_pool2d(
            values[0],
            2,
            stride=1,
        ),
        (_normal((2, 3, 4, 5), 863),),
        (True,),
    ),
    FunctionalCase(
        "avg_pool2d",
        lambda values: ff.nn.functional.avg_pool2d(
            values[0],
            2,
            stride=1,
            padding=1,
        ),
        lambda values: torch.nn.functional.avg_pool2d(
            values[0],
            2,
            stride=1,
            padding=1,
        ),
        (_normal((2, 3, 4, 5), 864),),
        (True,),
    ),
    FunctionalCase(
        "global_avg_pool2d",
        lambda values: ff.nn.functional.global_avg_pool2d(values[0]),
        lambda values: torch.nn.functional.adaptive_avg_pool2d(values[0], (1, 1)),
        (_normal((2, 3, 4, 5), 865),),
        (True,),
    ),
    FunctionalCase(
        "batch_norm",
        lambda values: ff.nn.functional.batch_norm(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            training=True,
            momentum=0.2,
            eps=1e-5,
        ),
        lambda values: torch.nn.functional.batch_norm(
            values[0],
            values[1],
            values[2],
            values[3],
            values[4],
            training=True,
            momentum=0.2,
            eps=1e-5,
        ),
        (
            _normal((3, 4, 5), 866),
            _normal((4,), 867),
            _positive((4,), 868),
            _normal((4,), 869),
            _normal((4,), 870),
        ),
        (True, False, False, True, True),
    ),
    FunctionalCase(
        "layer_norm_onnx_stash_type",
        lambda values: ff.nn.functional.layer_norm(
            values[0],
            (3, 4),
            values[1],
            values[2],
            eps=1e-6,
        ),
        lambda values: torch_onnx_layer_norm(
            values[0],
            (3, 4),
            values[1],
            values[2],
            eps=1e-6,
        ),
        (
            _normal((2, 5, 3, 4), 871),
            _normal((3, 4), 872),
            _normal((3, 4), 873),
        ),
        (True, True, True),
        FLOAT32,
    ),
    FunctionalCase(
        "rms_norm",
        lambda values: ff.nn.functional.rms_norm(
            values[0],
            4,
            values[1],
            eps=1e-6,
        ),
        lambda values: torch.nn.functional.rms_norm(
            values[0],
            (4,),
            values[1],
            eps=1e-6,
        ),
        (_normal((2, 3, 4), 874), _normal((4,), 875)),
        (True, True),
    ),
    FunctionalCase(
        "embedding",
        lambda values: ff.nn.functional.embedding(values[0], values[1]),
        lambda values: torch.nn.functional.embedding(values[0], values[1]),
        (
            np.asarray([[0, 2, 4], [1, 2, 5]], dtype=np.int64),
            _normal((6, 4), 876),
        ),
        (False, True),
    ),
    FunctionalCase(
        "dropout_eval",
        lambda values: ff.nn.functional.dropout(
            values[0],
            p=0.35,
            training=False,
        ),
        lambda values: torch.nn.functional.dropout(
            values[0],
            p=0.35,
            training=False,
        ),
        (_normal((2, 3, 4), 877),),
        (True,),
    ),
    FunctionalCase(
        "relu",
        lambda values: ff.nn.functional.relu(values[0]),
        lambda values: torch.nn.functional.relu(values[0]),
        (_normal((2, 3, 4), 878),),
        (True,),
    ),
    FunctionalCase(
        "leaky_relu",
        lambda values: ff.nn.functional.leaky_relu(values[0], negative_slope=0.2),
        lambda values: torch.nn.functional.leaky_relu(
            values[0],
            negative_slope=0.2,
        ),
        (_normal((2, 3, 4), 879),),
        (True,),
    ),
    FunctionalCase(
        "gelu_exact",
        lambda values: ff.nn.functional.gelu(values[0], approximate="none"),
        lambda values: torch.nn.functional.gelu(values[0], approximate="none"),
        (_normal((2, 3, 4), 880),),
        (True,),
    ),
    FunctionalCase(
        "gelu_tanh",
        lambda values: ff.nn.functional.gelu(values[0], approximate="tanh"),
        lambda values: torch.nn.functional.gelu(values[0], approximate="tanh"),
        (_normal((2, 3, 4), 881),),
        (True,),
    ),
    FunctionalCase(
        "silu",
        lambda values: ff.nn.functional.silu(values[0]),
        lambda values: torch.nn.functional.silu(values[0]),
        (_normal((2, 3, 4), 882),),
        (True,),
    ),
    FunctionalCase(
        "sigmoid",
        lambda values: ff.nn.functional.sigmoid(values[0]),
        lambda values: torch.sigmoid(values[0]),
        (_normal((2, 3, 4), 883),),
        (True,),
    ),
    FunctionalCase(
        "tanh",
        lambda values: ff.nn.functional.tanh(values[0]),
        lambda values: torch.tanh(values[0]),
        (_normal((2, 3, 4), 884),),
        (True,),
    ),
    FunctionalCase(
        "softmax",
        lambda values: ff.nn.functional.softmax(values[0], dim=-1),
        lambda values: torch.nn.functional.softmax(values[0], dim=-1),
        (_normal((2, 3, 4), 885),),
        (True,),
    ),
    FunctionalCase(
        "cross_entropy",
        lambda values: ff.nn.functional.cross_entropy(values[0], values[1]),
        lambda values: torch.nn.functional.cross_entropy(values[0], values[1]),
        (
            _normal((4, 5), 886),
            np.asarray([1, 3, 0, 2], dtype=np.int64),
        ),
        (True, False),
    ),
    FunctionalCase(
        "mse_loss",
        lambda values: ff.nn.functional.mse_loss(values[0], values[1]),
        lambda values: torch.nn.functional.mse_loss(values[0], values[1]),
        (_normal((3, 4), 887), _normal((3, 4), 888)),
        (True, True),
    ),
    FunctionalCase(
        "l1_loss",
        lambda values: ff.nn.functional.l1_loss(values[0], values[1]),
        lambda values: torch.nn.functional.l1_loss(values[0], values[1]),
        (_normal((3, 4), 889), _normal((3, 4), 890)),
        (True, True),
    ),
)


@pytest.mark.parametrize("case", FUNCTIONAL_CASES, ids=lambda case: case.name)
def test_functional_forward_and_backward_match_torch(case: FunctionalCase) -> None:
    actual_inputs = tuple(
        ff.tensor(value, requires_grad=differentiable)
        for value, differentiable in zip(
            case.inputs,
            case.differentiable,
            strict=True,
        )
    )
    expected_inputs = tuple(
        torch.from_numpy(value.copy()).requires_grad_(differentiable)
        for value, differentiable in zip(
            case.inputs,
            case.differentiable,
            strict=True,
        )
    )

    actual_result = case.firefly_call(actual_inputs)
    expected_result = case.torch_call(expected_inputs)
    actual_output = (
        actual_result[0] if isinstance(actual_result, tuple) else actual_result
    )
    expected_output = (
        expected_result[0] if isinstance(expected_result, tuple) else expected_result
    )

    assert_close(
        actual_output.numpy(),
        expected_output.detach().cpu().numpy(),
        tolerance=case.tolerance,
    )
    upstream = (
        np.random.default_rng(891)
        .normal(size=actual_output.shape)
        .astype(actual_output.numpy().dtype)
    )
    ff.reduce_sum(actual_output * upstream).backward()
    torch.autograd.backward(expected_output, torch.from_numpy(upstream))

    for actual_input, expected_input, differentiable in zip(
        actual_inputs,
        expected_inputs,
        case.differentiable,
        strict=True,
    ):
        if not differentiable:
            continue
        assert actual_input.grad is not None
        assert expected_input.grad is not None
        assert_close(
            actual_input.grad.numpy(),
            expected_input.grad.detach().cpu().numpy(),
            tolerance=case.tolerance,
        )
