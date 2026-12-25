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
    assert_parameter_gradients,
    copy_module_state,
)

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch", reason="torch parity suite requires torch")

type LayerFactory = Callable[[], tuple[ff.nn.Module, torch.nn.Module]]


@dataclass(frozen=True, slots=True)
class LayerCase:
    name: str
    factory: LayerFactory
    values: np.ndarray
    tolerance: Tolerance | None = None


def _normal(
    shape: tuple[int, ...],
    seed: int,
    *,
    dtype: npt.DTypeLike = np.float64,
) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape).astype(dtype)


LAYER_CASES = (
    LayerCase(
        "linear",
        lambda: (
            ff.nn.Linear(4, 3, dtype=ff.float64),
            torch.nn.Linear(4, 3, dtype=torch.float64),
        ),
        _normal((2, 4), 801),
    ),
    LayerCase(
        "conv1d",
        lambda: (
            ff.nn.Conv1d(2, 3, 3, padding=1, dtype=ff.float64),
            torch.nn.Conv1d(2, 3, 3, padding=1, dtype=torch.float64),
        ),
        _normal((2, 2, 5), 802),
    ),
    LayerCase(
        "conv2d",
        lambda: (
            ff.nn.Conv2d(2, 3, 3, padding=1, dtype=ff.float64),
            torch.nn.Conv2d(2, 3, 3, padding=1, dtype=torch.float64),
        ),
        _normal((2, 2, 4, 5), 803),
    ),
    LayerCase(
        "conv_transpose2d",
        lambda: (
            ff.nn.ConvTranspose2d(
                2,
                3,
                3,
                stride=2,
                padding=1,
                output_padding=1,
                dtype=ff.float64,
            ),
            torch.nn.ConvTranspose2d(
                2,
                3,
                3,
                stride=2,
                padding=1,
                output_padding=1,
                dtype=torch.float64,
            ),
        ),
        _normal((2, 2, 3, 4), 804),
    ),
    LayerCase(
        "max_pool2d",
        lambda: (ff.nn.MaxPool2d(2, stride=1), torch.nn.MaxPool2d(2, stride=1)),
        _normal((2, 3, 4, 5), 805),
    ),
    LayerCase(
        "avg_pool2d",
        lambda: (
            ff.nn.AvgPool2d(2, stride=1, padding=1),
            torch.nn.AvgPool2d(2, stride=1, padding=1),
        ),
        _normal((2, 3, 4, 5), 806),
    ),
    LayerCase(
        "global_avg_pool2d",
        lambda: (
            ff.nn.GlobalAvgPool2d(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
        ),
        _normal((2, 3, 4, 5), 807),
    ),
    LayerCase(
        "batch_norm1d",
        lambda: (
            ff.nn.BatchNorm1d(3, eps=1e-5, dtype=ff.float64),
            torch.nn.BatchNorm1d(3, eps=1e-5, dtype=torch.float64),
        ),
        _normal((3, 3, 5), 808),
    ),
    LayerCase(
        "batch_norm2d",
        lambda: (
            ff.nn.BatchNorm2d(3, eps=1e-5, dtype=ff.float64),
            torch.nn.BatchNorm2d(3, eps=1e-5, dtype=torch.float64),
        ),
        _normal((2, 3, 4, 5), 809),
    ),
    LayerCase(
        "layer_norm",
        lambda: (
            ff.nn.LayerNorm((3, 4), eps=1e-5, dtype=ff.float32),
            torch.nn.LayerNorm((3, 4), eps=1e-5, dtype=torch.float32),
        ),
        _normal((2, 5, 3, 4), 810, dtype=np.dtype(np.float32)),
        FLOAT32,
    ),
    LayerCase(
        "rms_norm",
        lambda: (
            ff.nn.RMSNorm(4, eps=1e-6, dtype=ff.float64),
            torch.nn.RMSNorm(4, eps=1e-6, dtype=torch.float64),
        ),
        _normal((2, 3, 4), 811),
    ),
    LayerCase(
        "dropout_eval",
        lambda: (
            ff.nn.Dropout(0.35).eval(),
            torch.nn.Dropout(0.35).eval(),
        ),
        _normal((2, 3, 4), 812),
    ),
    LayerCase(
        "relu",
        lambda: (ff.nn.ReLU(), torch.nn.ReLU()),
        _normal((2, 3, 4), 813),
    ),
    LayerCase(
        "leaky_relu",
        lambda: (ff.nn.LeakyReLU(0.2), torch.nn.LeakyReLU(0.2)),
        _normal((2, 3, 4), 814),
    ),
    LayerCase(
        "gelu_exact",
        lambda: (
            ff.nn.GELU(approximate="none"),
            torch.nn.GELU(approximate="none"),
        ),
        _normal((2, 3, 4), 815),
    ),
    LayerCase(
        "gelu_tanh",
        lambda: (
            ff.nn.GELU(approximate="tanh"),
            torch.nn.GELU(approximate="tanh"),
        ),
        _normal((2, 3, 4), 816),
    ),
    LayerCase(
        "silu",
        lambda: (ff.nn.SiLU(), torch.nn.SiLU()),
        _normal((2, 3, 4), 817),
    ),
    LayerCase(
        "sigmoid",
        lambda: (ff.nn.Sigmoid(), torch.nn.Sigmoid()),
        _normal((2, 3, 4), 818),
    ),
    LayerCase(
        "tanh",
        lambda: (ff.nn.Tanh(), torch.nn.Tanh()),
        _normal((2, 3, 4), 819),
    ),
    LayerCase(
        "softmax",
        lambda: (ff.nn.Softmax(dim=-1), torch.nn.Softmax(dim=-1)),
        _normal((2, 3, 4), 820),
    ),
    LayerCase(
        "flatten",
        lambda: (ff.nn.Flatten(1, 2), torch.nn.Flatten(1, 2)),
        _normal((2, 3, 4, 5), 821),
    ),
    LayerCase(
        "identity",
        lambda: (ff.nn.Identity(), torch.nn.Identity()),
        _normal((2, 3, 4), 822),
    ),
    LayerCase(
        "sequential",
        lambda: (
            ff.nn.Sequential(
                ff.nn.Linear(4, 6, dtype=ff.float64),
                ff.nn.GELU(approximate="none"),
                ff.nn.Linear(6, 3, dtype=ff.float64),
            ),
            torch.nn.Sequential(
                torch.nn.Linear(4, 6, dtype=torch.float64),
                torch.nn.GELU(approximate="none"),
                torch.nn.Linear(6, 3, dtype=torch.float64),
            ),
        ),
        _normal((2, 4), 823),
    ),
    LayerCase(
        "transformer_encoder_layer",
        lambda: (
            ff.nn.TransformerEncoderLayer(
                6,
                2,
                dim_feedforward=10,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                dtype=ff.float32,
            ),
            torch.nn.TransformerEncoderLayer(
                6,
                2,
                dim_feedforward=10,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                dtype=torch.float32,
            ),
        ),
        _normal((2, 4, 6), 824, dtype=np.dtype(np.float32)),
        FLOAT32,
    ),
)


@pytest.mark.parametrize("case", LAYER_CASES, ids=lambda case: case.name)
def test_layer_forward_and_backward_match_torch(case: LayerCase) -> None:
    module, reference = case.factory()
    copy_module_state(module, reference)
    actual_input = ff.tensor(case.values, requires_grad=True)
    expected_input = torch.from_numpy(case.values.copy()).requires_grad_(True)

    actual_output = module(actual_input)
    expected_output = reference(expected_input)

    assert isinstance(actual_output, ff.Tensor)
    assert isinstance(expected_output, torch.Tensor)
    assert_close(
        actual_output.numpy(),
        expected_output.detach().cpu().numpy(),
        tolerance=case.tolerance,
    )
    upstream = (
        np.random.default_rng(825)
        .normal(size=actual_output.shape)
        .astype(case.values.dtype)
    )
    ff.reduce_sum(actual_output * upstream).backward()
    torch.autograd.backward(expected_output, torch.from_numpy(upstream))

    assert actual_input.grad is not None
    assert expected_input.grad is not None
    assert_close(
        actual_input.grad.numpy(),
        expected_input.grad.detach().cpu().numpy(),
        tolerance=case.tolerance,
    )
    assert_parameter_gradients(module, reference, tolerance=case.tolerance)


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_embedding_forward_and_padding_gradient_match_torch(
    index_dtype: npt.DTypeLike,
) -> None:
    module = ff.nn.Embedding(7, 4, padding_idx=0, dtype=ff.float64)
    reference = torch.nn.Embedding(7, 4, padding_idx=0, dtype=torch.float64)
    with torch.no_grad():
        reference.weight[0] = torch.tensor(
            [1.5, -2.0, 0.25, 3.0],
            dtype=torch.float64,
        )
    copy_module_state(module, reference)
    indices = np.asarray([[0, 1, 2], [2, 4, 1]], dtype=index_dtype)

    actual_output = module(indices)
    expected_output = reference(torch.from_numpy(indices))
    upstream = _normal(actual_output.shape, 826)
    ff.reduce_sum(actual_output * upstream).backward()
    expected_output.backward(torch.from_numpy(upstream))

    assert_close(actual_output.numpy(), expected_output.detach().cpu().numpy())
    assert_parameter_gradients(module, reference)
    assert module.weight.grad is not None
    np.testing.assert_array_equal(module.weight.grad.numpy()[0], np.zeros(4))


def test_multihead_attention_forward_and_backward_match_torch() -> None:
    module = ff.nn.MultiheadAttention(
        6,
        2,
        dropout=0.0,
        batch_first=True,
        dtype=ff.float64,
    )
    reference = torch.nn.MultiheadAttention(
        6,
        2,
        dropout=0.0,
        batch_first=True,
        dtype=torch.float64,
    )
    copy_module_state(module, reference)
    values = (
        _normal((2, 3, 6), 827),
        _normal((2, 4, 6), 828),
        _normal((2, 4, 6), 829),
    )
    actual_inputs = tuple(ff.tensor(value, requires_grad=True) for value in values)
    expected_inputs = tuple(
        torch.from_numpy(value.copy()).requires_grad_(True) for value in values
    )

    actual_output, actual_weights = module(*actual_inputs)
    expected_output, expected_weights = reference(*expected_inputs)

    assert actual_weights is not None
    assert expected_weights is not None
    assert_close(actual_output.numpy(), expected_output.detach().cpu().numpy())
    assert_close(actual_weights.numpy(), expected_weights.detach().cpu().numpy())
    output_upstream = _normal(actual_output.shape, 830)
    weight_upstream = _normal(actual_weights.shape, 831)
    (
        ff.reduce_sum(actual_output * output_upstream)
        + ff.reduce_sum(actual_weights * weight_upstream)
    ).backward()
    (
        (expected_output * torch.from_numpy(output_upstream)).sum()
        + (expected_weights * torch.from_numpy(weight_upstream)).sum()
    ).backward()

    for actual_input, expected_input in zip(
        actual_inputs,
        expected_inputs,
        strict=True,
    ):
        assert actual_input.grad is not None
        assert expected_input.grad is not None
        assert_close(
            actual_input.grad.numpy(),
            expected_input.grad.detach().cpu().numpy(),
        )
    assert_parameter_gradients(module, reference)


@pytest.mark.parametrize("loss_name", ["cross_entropy", "mse", "l1"])
def test_loss_module_forward_and_backward_match_torch(loss_name: str) -> None:
    if loss_name == "cross_entropy":
        module: ff.nn.Module = ff.nn.CrossEntropyLoss()
        reference: torch.nn.Module = torch.nn.CrossEntropyLoss()
        actual_input = ff.tensor(_normal((4, 5), 832), requires_grad=True)
        expected_input = torch.from_numpy(actual_input.numpy()).requires_grad_(True)
        labels = np.asarray([1, 3, 0, 2], dtype=np.int64)
        actual_target = ff.tensor(labels)
        expected_target = torch.from_numpy(labels)
    else:
        module = ff.nn.MSELoss() if loss_name == "mse" else ff.nn.L1Loss()
        reference = torch.nn.MSELoss() if loss_name == "mse" else torch.nn.L1Loss()
        actual_input = ff.tensor(_normal((3, 4), 833), requires_grad=True)
        expected_input = torch.from_numpy(actual_input.numpy()).requires_grad_(True)
        targets = _normal((3, 4), 834)
        actual_target = ff.tensor(targets, requires_grad=True)
        expected_target = torch.from_numpy(targets.copy()).requires_grad_(True)

    actual_loss = module(actual_input, actual_target)
    expected_loss = reference(expected_input, expected_target)
    assert isinstance(actual_loss, ff.Tensor)
    assert isinstance(expected_loss, torch.Tensor)
    assert_close(actual_loss.numpy(), expected_loss.detach().cpu().numpy())
    actual_loss.backward()
    torch.autograd.backward(expected_loss)

    assert actual_input.grad is not None
    assert expected_input.grad is not None
    assert_close(
        actual_input.grad.numpy(),
        expected_input.grad.detach().cpu().numpy(),
    )
    if loss_name != "cross_entropy":
        assert actual_target.grad is not None
        assert expected_target.grad is not None
        assert_close(
            actual_target.grad.numpy(),
            expected_target.grad.detach().cpu().numpy(),
        )


def test_module_containers_register_the_same_state_as_torch() -> None:
    module_list = ff.nn.ModuleList(
        [ff.nn.Linear(3, 4, dtype=ff.float64), ff.nn.Linear(4, 2, dtype=ff.float64)]
    )
    reference_list = torch.nn.ModuleList(
        [
            torch.nn.Linear(3, 4, dtype=torch.float64),
            torch.nn.Linear(4, 2, dtype=torch.float64),
        ]
    )
    module_dict = ff.nn.ModuleDict({"projection": ff.nn.Linear(3, 2, dtype=ff.float64)})
    reference_dict = torch.nn.ModuleDict(
        {"projection": torch.nn.Linear(3, 2, dtype=torch.float64)}
    )

    copy_module_state(module_list, reference_list)
    copy_module_state(module_dict, reference_dict)

    assert module_list.state_dict().keys() == reference_list.state_dict().keys()
    assert module_dict.state_dict().keys() == reference_dict.state_dict().keys()
