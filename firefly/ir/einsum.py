from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from string import ascii_lowercase

from firefly.ir.model import Shape


@dataclass(frozen=True, slots=True)
class Equation:
    inputs: tuple[str, ...]
    output: str
    shape: Shape

    @property
    def explicit(self) -> str:
        return f"{','.join(self.inputs)}->{self.output}"


def parse_equation(equation: str, shapes: Sequence[Shape]) -> Equation:
    lhs, explicit, rhs = equation.replace(" ", "").partition("->")
    operands = lhs.split(",")
    if len(operands) != len(shapes):
        raise ValueError(f"expected {len(operands)} operands, got {len(shapes)}")
    for term in (*operands, rhs):
        if term.count("...") > 1 or set(term.replace("...", "")) - set(ascii_lowercase):
            raise ValueError(f"invalid term {term!r} in equation {equation!r}")

    labels = Counter(char for char in lhs if char in ascii_lowercase)
    batch = _ellipsis(operands, shapes, labels)
    inputs = tuple(term.replace("...", batch) for term in operands)
    dimensions = _dimensions(inputs, shapes)
    if "..." in rhs and "..." not in lhs:
        raise ValueError("output ellipsis has no matching input")
    output = (
        rhs.replace("...", batch)
        if explicit
        else batch + "".join(sorted(key for key, n in labels.items() if n == 1))
    )
    if len(set(output)) != len(output) or set(output) - dimensions.keys():
        raise ValueError(f"invalid output labels in equation {equation!r}")
    return Equation(inputs, output, tuple(dimensions[key] for key in output))


def _dimensions(inputs: Sequence[str], shapes: Sequence[Shape]) -> dict[str, int]:
    dimensions: dict[str, int] = {}
    for term, shape in zip(inputs, shapes, strict=True):
        if len(term) != len(shape):
            raise ValueError(f"term {term!r} does not match shape {shape}")
        local: dict[str, int] = {}
        for label, size in zip(term, shape, strict=True):
            if local.setdefault(label, size) != size:
                raise ValueError(f"diagonal {label!r} requires equal dimensions")
            previous = dimensions.get(label, 1)
            if previous != size and size != 1 and previous != 1:
                raise ValueError(f"dimension {label!r} has sizes {previous} and {size}")
            dimensions[label] = size if previous == 1 else previous
    return dimensions


def _ellipsis(
    operands: Sequence[str], shapes: Sequence[Shape], labels: Counter[str]
) -> str:
    ranks = {
        len(shape) - len(term) + 3
        for term, shape in zip(operands, shapes, strict=True)
        if "..." in term
    }
    if len(ranks) > 1:
        raise ValueError("ONNX ellipses must cover the same number of dimensions")
    rank = next(iter(ranks), 0)
    available = "".join(char for char in ascii_lowercase if char not in labels)
    if not 0 <= rank <= len(available):
        raise ValueError(f"cannot represent ellipsis with {rank} dimensions")
    return available[:rank]
