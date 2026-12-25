from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast

import numpy as np
from fnnx.runtime import Runtime  # type: ignore[import-untyped]

import firefly as ff

type Array = np.ndarray[Any, np.dtype[Any]]


@dataclass(frozen=True, slots=True)
class ExampleArguments:
    smoke: bool
    output: Path
    device: str


def parse_arguments(default_name: str) -> ExampleArguments:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("numpy", "ort:cpu"), default="numpy")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(f"{default_name}.fnnx"),
    )
    namespace = parser.parse_args()
    return ExampleArguments(
        smoke=cast(bool, namespace.smoke),
        device=cast(str, namespace.device),
        output=cast(Path, namespace.output),
    )


def emit_result(result: Mapping[str, object]) -> None:
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


def save_and_verify(
    model: ff.nn.Module,
    path: Path,
    inputs: Mapping[str, Array],
    *,
    output_names: Sequence[str] | None = None,
    static: bool = False,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = _named_outputs(model(**inputs), output_names)
    ff.save(
        model,
        path,
        inputs=inputs,
        output_names=output_names,
        static=static,
    )
    after_save = _named_outputs(model(**inputs), output_names)
    for name, value in expected.items():
        np.testing.assert_allclose(after_save[name], value, rtol=1e-5, atol=1e-6)
    if find_spec("onnxruntime") is None:
        restored = ff.load(path, parameters="none")
        result = restored(**inputs)
        tensors = result if isinstance(result, tuple) else (result,)
        actual = {
            name: tensor.numpy()
            for name, tensor in zip(restored.output_names, tensors, strict=True)
        }
    else:
        actual = cast(
            dict[str, Array],
            Runtime(str(path)).compute(dict(inputs), {}),
        )
    if actual.keys() != expected.keys():
        raise AssertionError(
            f"runtime outputs {sorted(actual)} do not match {sorted(expected)}"
        )

    maximum_error = 0.0
    for name, expected_value in expected.items():
        actual_value = np.asarray(actual[name])
        np.testing.assert_allclose(
            actual_value,
            expected_value,
            rtol=rtol,
            atol=atol,
        )
        if actual_value.size:
            maximum_error = max(
                maximum_error,
                float(np.max(np.abs(actual_value - expected_value))),
            )
    return maximum_error


def _named_outputs(
    result: object,
    output_names: Sequence[str] | None,
) -> dict[str, Array]:
    if isinstance(result, ff.Tensor):
        names = ("output",) if output_names is None else tuple(output_names)
        if len(names) != 1:
            raise ValueError("one Tensor output requires exactly one output name")
        return {names[0]: result.numpy()}
    if isinstance(result, Mapping):
        if output_names is not None and tuple(result) != tuple(output_names):
            raise ValueError("output_names must match mapping output names")
        if any(not isinstance(value, ff.Tensor) for value in result.values()):
            raise TypeError("example models must return Tensor values")
        tensors = cast(Mapping[str, ff.Tensor], result)
        return {name: value.numpy() for name, value in tensors.items()}
    raise TypeError("example models must return a Tensor or a mapping of Tensors")


def train_steps(
    optimizer: ff.optim.Optimizer, loss_fn: Callable[[], ff.Tensor], steps: int
) -> tuple[float, float]:
    initial = float(loss_fn().item())
    for _ in range(steps):
        optimizer.zero_grad()
        loss_fn().backward()
        optimizer.step()
    final = float(loss_fn().item())
    if not final < initial:
        raise AssertionError(f"Training loss did not decrease ({initial} to {final})")
    return initial, final
