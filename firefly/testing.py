"""Check numerical agreement between backends on the same graph."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
import numpy.typing as npt

from firefly.backends import get_backend
from firefly.ir import Array, Graph
from firefly.placement import Placement, parse_placement


@dataclass(frozen=True, slots=True)
class OutputComparison:
    output_name: str
    placement: str
    max_abs_difference: float
    tolerance: float
    passed: bool


@dataclass(frozen=True, slots=True)
class BackendComparisonReport:
    reference_placement: str
    outputs: tuple[OutputComparison, ...]

    @property
    def passed(self) -> bool:
        return all(output.passed for output in self.outputs)


def compare_backends(
    graph: Graph,
    inputs: Mapping[str, npt.ArrayLike],
    placements: Sequence[str | Placement] = ("numpy", "ort:cpu"),
    *,
    tolerance: float = 1e-5,
) -> BackendComparisonReport:
    """Compare graph outputs across devices using the first placement as reference."""
    if not isinstance(graph, Graph):
        raise TypeError("graph must be a Graph")
    resolved = tuple(parse_placement(placement) for placement in placements)
    if len(resolved) < 2:
        raise ValueError("placements must contain at least two backends")
    names = tuple(str(placement) for placement in resolved)
    if len(set(names)) != len(names):
        raise ValueError("placements must not contain duplicates")
    resolved_tolerance = _tolerance(tolerance)

    results = tuple(_run(graph, inputs, placement) for placement in resolved)
    reference = results[0]
    comparisons = tuple(
        OutputComparison(
            output.name,
            placement_name,
            difference,
            resolved_tolerance,
            difference <= resolved_tolerance,
        )
        for placement_name, candidate in zip(names[1:], results[1:], strict=True)
        for output, expected, actual in zip(
            graph.outputs,
            reference,
            candidate,
            strict=True,
        )
        for difference in (_max_abs_difference(expected, actual),)
    )
    return BackendComparisonReport(names[0], comparisons)


def _run(
    graph: Graph,
    inputs: Mapping[str, npt.ArrayLike],
    placement: Placement,
) -> tuple[Array, ...]:
    backend = get_backend(placement.backend)
    executable = backend.compile(graph, device=placement.backend_device)
    stored = {
        name: backend.store(value, device=placement.backend_device)
        for name, value in inputs.items()
    }
    return tuple(
        backend.to_numpy(output) for output in backend.execute(executable, stored)
    )


def _max_abs_difference(expected: Array, actual: Array) -> float:
    if expected.shape != actual.shape:
        return float("inf")
    if np.array_equal(expected, actual, equal_nan=True):
        return 0.0
    if expected.size == 0:
        return 0.0
    difference = np.abs(
        expected.astype(np.float64) - actual.astype(np.float64),
    )
    maximum = float(np.max(difference))
    return maximum if isfinite(maximum) else float("inf")


def _tolerance(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("tolerance must be a real number")
    resolved = float(value)
    if not isfinite(resolved) or resolved < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    return resolved


__all__ = [
    "BackendComparisonReport",
    "OutputComparison",
    "compare_backends",
]
