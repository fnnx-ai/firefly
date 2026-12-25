from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.util import find_spec
from typing import Final, Literal

type BackendName = Literal["numpy", "ort"]
type DeviceName = Literal["cpu", "cuda"]

_PLACEMENT_FORMAT: Final[str] = "'numpy', 'ort:cpu', 'ort:cuda', or 'ort:cuda:<index>'"
_PLACEMENT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:numpy(?::cpu)?|ort(?::cpu|:cuda(?::(?P<index>[0-9]+))?)?)"
)
_DEFAULT_PLACEMENT: ContextVar[Placement | None]


@dataclass(frozen=True, slots=True)
class Placement:
    """A backend and device. NumPy runs on CPU. ORT supports CPU and CUDA."""

    backend: BackendName
    device: DeviceName
    index: int | None = None

    def __post_init__(self) -> None:
        if self.backend not in ("numpy", "ort"):
            raise ValueError(f"Unsupported placement backend {self.backend!r}.")
        if self.device not in ("cpu", "cuda"):
            raise ValueError(f"Unsupported placement device {self.device!r}.")
        if self.index is not None and type(self.index) is not int:
            raise TypeError("A placement device index must be an integer.")
        if self.backend == "numpy" and (self.device != "cpu" or self.index is not None):
            raise ValueError("The numpy backend only supports an unindexed CPU device.")
        if self.backend == "ort" and self.device == "cpu" and self.index is not None:
            raise ValueError("ORT CPU placements cannot include a device index.")
        if self.index is not None and self.index < 0:
            raise ValueError("A placement device index must be non-negative.")

    def __str__(self) -> str:
        if self.backend == "numpy":
            return "numpy"
        placement = f"{self.backend}:{self.device}"
        if self.index is not None:
            return f"{placement}:{self.index}"
        return placement

    @property
    def backend_device(self) -> str:
        if self.index is None:
            return self.device
        return f"{self.device}:{self.index}"


def parse_placement(value: str | Placement) -> Placement:
    if isinstance(value, Placement):
        return value
    if not isinstance(value, str):
        raise TypeError("placement must be a string or Placement")

    match = _PLACEMENT_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError(f"Invalid placement {value!r}. Expected {_PLACEMENT_FORMAT}.")
    if value.startswith("numpy"):
        return Placement("numpy", "cpu")
    if ":cuda" not in value:
        return Placement("ort", "cpu")

    index = match.group("index")
    return Placement("ort", "cuda", int(index) if index is not None else None)


_DEFAULT_PLACEMENT = ContextVar("firefly_default_placement", default=None)


def get_default_device() -> Placement:
    """Return the active device. The default is ORT CPU if installed, else NumPy."""
    configured = _DEFAULT_PLACEMENT.get()
    if configured is not None:
        return configured

    from firefly.backends.runtime import has_backend

    if find_spec("onnxruntime") is not None and has_backend("ort"):
        return Placement("ort", "cpu")
    return Placement("numpy", "cpu")


@contextmanager
def default_device(placement: str | Placement) -> Iterator[None]:
    """Set the device for new tensors and layers within a with block.

    Use 'numpy' or 'ort:cpu' on CPU. For GPU execution use 'ort:cuda:0' with
    the ONNX Runtime CUDA provider. Existing tensors keep their device.
    """
    resolved = parse_placement(placement)
    token = _DEFAULT_PLACEMENT.set(resolved)
    try:
        yield
    finally:
        _DEFAULT_PLACEMENT.reset(token)
