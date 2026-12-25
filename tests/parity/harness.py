from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

import firefly as ff

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, slots=True)
class Tolerance:
    rtol: float
    atol: float


FLOAT16 = Tolerance(rtol=5e-3, atol=5e-3)
FLOAT32 = Tolerance(rtol=1e-5, atol=1e-6)
FLOAT64 = Tolerance(rtol=1e-9, atol=1e-10)

_DTYPE_TOLERANCES = {
    np.dtype(np.float16): FLOAT16,
    np.dtype(np.float32): FLOAT32,
    np.dtype(np.float64): FLOAT64,
}


def assert_close(
    actual: npt.ArrayLike,
    expected: npt.ArrayLike,
    *,
    tolerance: Tolerance | None = None,
) -> None:
    actual_array = np.asarray(actual)
    expected_array = np.asarray(expected)
    if actual_array.shape != expected_array.shape:
        raise AssertionError(
            f"Array shapes differ: {actual_array.shape} != {expected_array.shape}"
        )
    resolved = tolerance or _DTYPE_TOLERANCES.get(
        np.result_type(actual_array.dtype, expected_array.dtype),
        FLOAT64,
    )
    np.testing.assert_allclose(
        actual_array,
        expected_array,
        rtol=resolved.rtol,
        atol=resolved.atol,
        equal_nan=False,
    )


def copy_module_state(
    module: ff.nn.Module,
    reference: torch.nn.Module,
) -> None:
    state = {
        name: value.detach().cpu().numpy()
        for name, value in reference.state_dict().items()
    }
    if module.state_dict().keys() != state.keys():
        raise AssertionError(
            "Firefly and torch state keys differ: "
            f"{module.state_dict().keys()} != {state.keys()}"
        )
    module.load_state_dict(state)


def assert_parameter_gradients(
    module: ff.nn.Module,
    reference: torch.nn.Module,
    *,
    tolerance: Tolerance | None = None,
) -> None:
    actual_parameters = dict(module.named_parameters())
    expected_parameters = dict(reference.named_parameters())
    if actual_parameters.keys() != expected_parameters.keys():
        raise AssertionError(
            "Firefly and torch parameter keys differ: "
            f"{actual_parameters.keys()} != {expected_parameters.keys()}"
        )
    for name, parameter in actual_parameters.items():
        actual_gradient = parameter.grad
        expected_gradient = expected_parameters[name].grad
        if actual_gradient is None or expected_gradient is None:
            raise AssertionError(f"Missing gradient for parameter {name!r}")
        assert_close(
            actual_gradient.numpy(),
            expected_gradient.detach().cpu().numpy(),
            tolerance=tolerance,
        )


def torch_onnx_layer_norm(
    value: torch.Tensor,
    normalized_shape: tuple[int, ...],
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    eps: float,
) -> torch.Tensor:
    import torch.nn.functional as torch_functional

    normalized = torch_functional.layer_norm(
        value.float(),
        normalized_shape,
        weight=None,
        bias=None,
        eps=eps,
    ).to(dtype=value.dtype)
    if weight is not None:
        normalized = normalized * weight
    if bias is not None:
        normalized = normalized + bias
    return normalized
