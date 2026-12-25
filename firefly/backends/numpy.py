from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar, cast

import numpy as np
import numpy.typing as npt

from firefly.dtypes import DType, normalize_dtype
from firefly.ir.model import Array, AttributeValue, Graph, Node, Value
from firefly.ir.reference import ReferenceKernel, ReferenceKernelContext
from firefly.ir.registry import OPERATOR_REGISTRY

from .base import (
    BackendCapabilities,
    BackendCapabilityError,
    BackendExecutionError,
    CompiledGraph,
)

type RandomStateData = tuple[str, Array, int, int, float]


@dataclass(frozen=True, slots=True)
class _CompiledNode:
    node: Node
    kernel: ReferenceKernel
    attributes: Mapping[str, AttributeValue]
    random_state: np.random.RandomState | None
    bodies: Mapping[str, NumpyExecutable]


@dataclass(frozen=True, slots=True)
class NumpyExecutable:
    graph: Graph
    _nodes: tuple[_CompiledNode, ...]
    _initializers: Mapping[str, Array]

    def run(self, inputs: Mapping[str, Array]) -> tuple[Array, ...]:
        values = dict(self._initializers)
        values.update(_validate_inputs(self.graph, inputs))
        for compiled_node in self._nodes:
            node = compiled_node.node
            kernel_inputs = tuple(
                None if value is None else values[value.name] for value in node.inputs
            )
            context = ReferenceKernelContext(
                node.op_type,
                kernel_inputs,
                compiled_node.attributes,
                node.outputs,
                compiled_node.random_state,
                values,
                compiled_node.bodies,
            )
            try:
                outputs = compiled_node.kernel(context)
                checked = _validate_outputs(node, outputs)
            except BackendExecutionError:
                raise
            except Exception as error:
                raise BackendExecutionError(
                    f"{node.label}: NumPy execution failed: {error}"
                ) from error
            values.update(
                (output.name, data)
                for output, data in zip(node.outputs, checked, strict=True)
            )
        return tuple(values[output.name] for output in self.graph.outputs)

    def _rng_states(self) -> dict[int, RandomStateData]:
        return {
            index: _copy_random_state(compiled.random_state)
            for index, compiled in enumerate(self._nodes)
            if compiled.random_state is not None
        }

    def _restore_rng_states(
        self,
        states: Mapping[int, RandomStateData],
    ) -> None:
        for index, state in states.items():
            if not 0 <= index < len(self._nodes):
                continue
            random_state = self._nodes[index].random_state
            if random_state is not None:
                random_state.set_state(state)


class NumpyBackend:
    name: ClassVar[str] = "numpy"

    def __init__(self) -> None:
        self._compile_count = 0

    @property
    def capabilities(self) -> BackendCapabilities:
        return _NUMPY_CAPABILITIES

    @property
    def compile_count(self) -> int:
        return self._compile_count

    def store(
        self,
        value: npt.ArrayLike,
        *,
        device: str = "cpu",
    ) -> Array:
        self._validate_device(device)
        array = np.asarray(value)
        try:
            dtype = normalize_dtype(array.dtype)
        except TypeError as error:
            raise BackendCapabilityError(
                f"The numpy backend does not support dtype {array.dtype}."
            ) from error
        if dtype not in self.capabilities.dtypes:
            raise BackendCapabilityError(
                f"The numpy backend does not support dtype {dtype.value}."
            )
        return np.array(array, copy=True)

    def compile(
        self,
        graph: Graph,
        *,
        device: str = "cpu",
    ) -> NumpyExecutable:
        if not isinstance(graph, Graph):
            raise TypeError("graph must be a Graph")
        self._validate_device(device)
        unsupported = tuple(
            node
            for node in graph.walk_nodes()
            if node.op_type not in self.capabilities.operators
        )
        if unsupported:
            labels = "; ".join(node.label for node in unsupported)
            raise BackendCapabilityError(
                f"The numpy backend does not support {labels}."
            )

        nodes = tuple(_compile_node(node) for node in graph.nodes)
        initializers = MappingProxyType(
            {
                initializer.name: np.array(initializer.data, copy=True)
                for initializer in graph.initializers
            }
        )
        executable = NumpyExecutable(graph, nodes, initializers)
        self._compile_count += 1
        return executable

    def execute(
        self,
        executable: CompiledGraph[Array],
        inputs: Mapping[str, Array],
    ) -> tuple[Array, ...]:
        return executable.run(inputs)

    def transfer(
        self,
        storage: Array,
        *,
        device: str,
    ) -> Array:
        self._validate_device(device)
        if not isinstance(storage, np.ndarray):
            raise TypeError("storage must be a numpy.ndarray")
        return self.store(storage, device=device)

    def to_numpy(self, storage: Array) -> Array:
        if not isinstance(storage, np.ndarray):
            raise TypeError("storage must be a numpy.ndarray")
        return np.array(storage, copy=True)

    def _validate_device(self, device: str) -> None:
        if device not in self.capabilities.devices:
            raise BackendCapabilityError(
                f"The numpy backend does not support device {device!r}."
            )


def _compile_node(node: Node) -> _CompiledNode:
    operator = OPERATOR_REGISTRY[node.op_type]
    kernel = operator.reference_kernel
    if kernel is None:
        raise BackendCapabilityError(
            f"The numpy backend does not support {node.label}."
        )
    attributes = dict(node.attributes)
    for name, schema in operator.attributes.items():
        if name not in attributes and schema.has_default:
            default = schema.default
            if default is not None:
                attributes[name] = default
    seed_value = attributes.get("seed")
    seed = seed_value if type(seed_value) is int else None
    random_state = np.random.RandomState(seed) if node.op_type == "Dropout" else None
    return _CompiledNode(
        node,
        kernel,
        MappingProxyType(attributes),
        random_state,
        {
            name: NumpyBackend().compile(body)
            for name, body in attributes.items()
            if isinstance(body, Graph)
        },
    )


def _copy_random_state(random_state: np.random.RandomState) -> RandomStateData:
    state = cast(
        tuple[str, Array, int, int, float],
        random_state.get_state(legacy=True),
    )
    algorithm, keys, position, has_gauss, cached_gaussian = state
    return (
        algorithm,
        np.array(keys, dtype=np.uint32, copy=True),
        position,
        has_gauss,
        cached_gaussian,
    )


def _validate_inputs(
    graph: Graph,
    inputs: Mapping[str, Array],
) -> dict[str, Array]:
    expected = {value.name: value for value in (*graph.inputs, *graph.captures)}
    missing = sorted(set(expected) - set(inputs))
    unexpected = sorted(set(inputs) - set(expected))
    errors: list[str] = []
    if missing:
        errors.append(_name_error("missing input", missing))
    if unexpected:
        errors.append(_name_error("unexpected input", unexpected))
    if errors:
        raise BackendExecutionError("; ".join(errors) + ".")

    checked: dict[str, Array] = {}
    for name, value in expected.items():
        array = inputs[name]
        if not isinstance(array, np.ndarray):
            raise BackendExecutionError(
                f"Input {name!r} storage must be a numpy.ndarray."
            )
        try:
            dtype = normalize_dtype(array.dtype)
        except TypeError as error:
            raise BackendExecutionError(
                f"Input {name!r} has unsupported dtype {array.dtype}."
            ) from error
        if dtype is not value.dtype:
            raise BackendExecutionError(
                f"Input {name!r} has dtype {dtype.value}, expected {value.dtype.value}."
            )
        if array.shape != value.shape:
            raise BackendExecutionError(
                f"Input {name!r} has shape {array.shape}, expected {value.shape}."
            )
        checked[name] = array
    return checked


def _validate_outputs(
    node: Node,
    outputs: tuple[Array, ...],
) -> tuple[Array, ...]:
    if len(outputs) != len(node.outputs):
        raise BackendExecutionError(
            f"{node.label}: kernel returned {len(outputs)} outputs, "
            f"expected {len(node.outputs)}."
        )
    return tuple(
        _validate_output(node, value, output)
        for value, output in zip(outputs, node.outputs, strict=True)
    )


def _validate_output(node: Node, value: Array, expected: Value) -> Array:
    array = np.asarray(value)
    expected_dtype = np.dtype(expected.dtype.value)
    if array.dtype != expected_dtype:
        array = array.astype(expected_dtype)
    if array.shape != expected.shape:
        raise BackendExecutionError(
            f"{node.label}: output {expected.name!r} has shape {array.shape}, "
            f"expected {expected.shape}."
        )
    return array


def _name_error(prefix: str, names: list[str]) -> str:
    label = "inputs" if len(names) > 1 else "input"
    return f"{prefix.removesuffix(' input')} {label} " + ", ".join(
        repr(name) for name in names
    )


_NUMPY_CAPABILITIES = BackendCapabilities(
    operators=frozenset(
        name
        for name, operator in OPERATOR_REGISTRY.items()
        if operator.reference_kernel is not None
    ),
    dtypes=frozenset(DType),
    devices=frozenset(("cpu",)),
)
