from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol, cast

import numpy as np

from firefly.ir.model import Array, AttributeValue, Value


class _Body(Protocol):
    def run(self, inputs: Mapping[str, Array]) -> tuple[Array, ...]: ...


@dataclass(frozen=True, slots=True)
class ReferenceKernelContext:
    op_type: str
    inputs: tuple[Array | None, ...]
    attributes: Mapping[str, AttributeValue]
    outputs: tuple[Value, ...]
    random_state: np.random.RandomState | None = None
    scope: Mapping[str, Array] = field(default_factory=dict)
    bodies: Mapping[str, _Body] = field(default_factory=dict)

    def input(self, index: int) -> Array:
        value = self.inputs[index]
        if value is None:
            raise ValueError(f"Required input at index {index} is omitted.")
        return value

    def int_attribute(self, name: str) -> int:
        value = self.attributes[name]
        if type(value) is not int:
            raise TypeError(f"Attribute {name!r} must be an integer.")
        return value

    def float_attribute(self, name: str) -> float:
        value = self.attributes[name]
        if type(value) is not float:
            raise TypeError(f"Attribute {name!r} must be a float.")
        return value

    def ints_attribute(self, name: str) -> tuple[int, ...]:
        value = self.attributes[name]
        if not isinstance(value, tuple) or any(type(item) is not int for item in value):
            raise TypeError(f"Attribute {name!r} must contain integers.")
        return cast(tuple[int, ...], value)

    def string_attribute(self, name: str) -> str:
        value = self.attributes[name]
        if type(value) is not str:
            raise TypeError(f"Attribute {name!r} must be a string.")
        return value


class ReferenceKernel(Protocol):
    def __call__(self, context: ReferenceKernelContext) -> tuple[Array, ...]: ...
