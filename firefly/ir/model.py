from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Self

import numpy as np
import numpy.typing as npt

from firefly.dtypes import DType, DTypeLike, normalize_dtype

type Shape = tuple[int, ...]
type Array = np.ndarray[Any, np.dtype[Any]]
type AttributeValue = (
    float
    | int
    | str
    | tuple[float, ...]
    | tuple[int, ...]
    | tuple[str, ...]
    | Array
    | Graph
)


@dataclass(frozen=True, slots=True, init=False)
class Value:
    name: str
    dtype: DType
    shape: Shape

    def __init__(
        self,
        name: str,
        dtype: DTypeLike,
        shape: Sequence[int],
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("A value name must be a non-empty string.")

        concrete_shape = tuple(shape)
        for dimension in concrete_shape:
            if type(dimension) is not int or dimension < 0:
                raise ValueError(
                    f"Value {name!r} has invalid dimension {dimension!r}; "
                    "dimensions must be non-negative integers."
                )

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "dtype", normalize_dtype(dtype))
        object.__setattr__(self, "shape", concrete_shape)


@dataclass(frozen=True, slots=True)
class Initializer:
    value: Value
    data: Array = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise TypeError("Initializer data must be a numpy.ndarray.")

        data_dtype = normalize_dtype(self.data.dtype)
        if data_dtype is not self.value.dtype or self.data.shape != self.value.shape:
            raise ValueError(
                f"Initializer {self.value.name!r} data has dtype {data_dtype.value} "
                f"and shape {self.data.shape}, but its value declares dtype "
                f"{self.value.dtype.value} and shape {self.value.shape}."
            )

    @classmethod
    def from_array(cls, name: str, data: npt.ArrayLike) -> Self:
        array = np.asarray(data)
        return cls(Value(name, array.dtype, array.shape), array)

    @property
    def name(self) -> str:
        return self.value.name


@dataclass(frozen=True, slots=True)
class Node:
    op_type: str
    inputs: tuple[Value | None, ...]
    outputs: tuple[Value, ...]
    attributes: Mapping[str, AttributeValue] = field(default_factory=dict)
    name: str | None = None
    module_path: str | None = None
    source_location: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.op_type, str) or not self.op_type:
            raise ValueError("A node operator type must be a non-empty string.")
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ValueError("A node name must be a non-empty string when provided.")
        if self.module_path is not None and not isinstance(self.module_path, str):
            raise TypeError("A node module path must be a string when provided.")
        if self.source_location is not None and not isinstance(
            self.source_location, str
        ):
            raise TypeError("A node source location must be a string when provided.")

        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(
            self,
            "attributes",
            MappingProxyType(dict(self.attributes)),
        )

    @property
    def dependencies(self) -> tuple[Value | None, ...]:
        if not self.attributes:
            return self.inputs
        captures = dict.fromkeys(
            value
            for body in self.attributes.values()
            if isinstance(body, Graph)
            for value in body.captures
        )
        return (*self.inputs, *captures)

    @property
    def label(self) -> str:
        if self.name is not None:
            return f"node {self.name!r} ({self.op_type})"
        if self.module_path is not None:
            return f"node in module {self.module_path!r} ({self.op_type})"
        if self.outputs:
            return f"node producing {self.outputs[0].name!r} ({self.op_type})"
        return f"{self.op_type} node"


@dataclass(frozen=True, slots=True)
class Graph:
    inputs: tuple[Value, ...]
    outputs: tuple[Value, ...]
    nodes: tuple[Node, ...]
    initializers: tuple[Initializer, ...] = ()
    name: str | None = None
    captures: tuple[Value, ...] = ()

    def __post_init__(self) -> None:
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ValueError("A graph name must be a non-empty string when provided.")

        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "initializers", tuple(self.initializers))
        object.__setattr__(self, "captures", tuple(self.captures))
        self.validate()

    def walk_nodes(self) -> Iterator[Node]:
        for node in self.nodes:
            yield node
            for body in node.attributes.values():
                if isinstance(body, Graph):
                    yield from body.walk_nodes()

    def validate(self) -> None:
        from firefly.ir.validation import validate_graph

        validate_graph(self)

    def rebind(self, bindings: Mapping[str, Value]) -> "Graph":
        swaps = {v.name: bindings[v.name] for v in self.captures if v.name in bindings}

        def mapped(value: Value) -> Value:
            return swaps.get(value.name, value)

        return replace(
            self,
            captures=tuple(mapped(v) for v in self.captures),
            outputs=tuple(mapped(v) for v in self.outputs),
            nodes=tuple(
                replace(
                    node,
                    inputs=tuple(None if v is None else mapped(v) for v in node.inputs),
                    attributes=rebind_captures(node.attributes, swaps),
                )
                for node in self.nodes
            ),
        )


def rebind_captures(
    attributes: Mapping[str, AttributeValue],
    bindings: Mapping[str, Value],
) -> Mapping[str, AttributeValue]:
    if not bindings:
        return attributes
    return {
        name: body.rebind(bindings) if isinstance(body, Graph) else body
        for name, body in attributes.items()
    }
