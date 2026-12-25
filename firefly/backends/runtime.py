from importlib.util import find_spec
from typing import Any

from .base import Backend
from .numpy import NumpyBackend

_BACKENDS: dict[str, Backend[Any]] = {"numpy": NumpyBackend()}


def get_backend(name: str) -> Backend[Any]:
    try:
        return _BACKENDS[name]
    except KeyError as error:
        raise ValueError(
            f"Backend {name!r} is not available. "
            f"Available backends: {', '.join(sorted(_BACKENDS))}."
        ) from error


def has_backend(name: str) -> bool:
    return name in _BACKENDS


def register_backend(backend: Backend[Any]) -> None:
    if backend.name in _BACKENDS:
        raise ValueError(f"Backend {backend.name!r} is already registered.")
    _BACKENDS[backend.name] = backend


if find_spec("onnxruntime") is not None:
    from .ort import OrtBackend

    _BACKENDS["ort"] = OrtBackend()
