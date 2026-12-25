from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Real
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
import numpy.typing as npt

from firefly.dtypes import DTypeLike
from firefly.ir import Array
from firefly.placement import Placement, get_default_device, parse_placement
from firefly.tensor import _GRAPH_CAPTURE, _TRACE_SCOPE, Parameter, Tensor, _module_path

if TYPE_CHECKING:
    from firefly.optim.optimizer import Optimizer
    from firefly.optim.schedules import Schedule

type _Registry = (
    dict[str, Parameter | None] | dict[str, Tensor | None] | dict[str, Module | None]
)
type _LogValue = Tensor | int | float

_TRACED_MODULE_PATHS: ContextVar[Mapping[int, str] | None] = ContextVar(
    "firefly_traced_module_paths",
    default=None,
)
_LOG_SINK: ContextVar[Callable[[str, _LogValue], None] | None] = ContextVar(
    "firefly_log_sink",
    default=None,
)


class Module:
    """Define forward() and call the module to build the graph.

    Call super().__init__() before assigning parameters and child modules.
    Assign ff.Parameter for trainable state and use register_buffer() for
    persistent tensors such as running statistics.
    """

    training: bool
    _parameters: dict[str, Parameter | None]
    _buffers: dict[str, Tensor | None]
    _modules: dict[str, Module | None]

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def forward(
        self,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        raise NotImplementedError(
            f"Module {type(self).__name__} does not implement forward()."
        )

    def training_step(
        self,
        batch: Any,  # noqa: ANN401
    ) -> Tensor | Mapping[str, Tensor]:
        """Return a scalar loss or a mapping with a 'loss' tensor for ff.Trainer."""
        del batch
        raise NotImplementedError(
            f"Module {type(self).__name__} does not implement training_step()."
        )

    def validation_step(
        self,
        batch: Any,  # noqa: ANN401
    ) -> Tensor | Mapping[str, Tensor] | None:
        """Optionally return a scalar validation loss. Use self.log for metrics."""
        del batch
        return None

    def configure_optimizers(
        self,
    ) -> Optimizer | tuple[Optimizer, Schedule]:
        """Return an optimizer or an (optimizer, learning rate schedule) pair."""
        raise NotImplementedError(
            f"Module {type(self).__name__} does not implement configure_optimizers()."
        )

    def log(self, name: str, value: Tensor | int | float) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Metric names must be non-empty strings.")
        if not isinstance(value, (Tensor, Real)):
            raise TypeError("Metric values must be scalar numbers or Tensors.")
        sink = _LOG_SINK.get()
        if sink is None:
            raise RuntimeError("self.log() can only be used inside a Trainer step.")
        sink(name, value)

    def __call__(
        self,
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        if (capture := _GRAPH_CAPTURE.get()) is not None:
            capture.observe(self)
        paths = _TRACED_MODULE_PATHS.get()
        path = None if paths is None else paths.get(id(self))
        if path is None:
            return self.forward(*args, **kwargs)
        with _module_path(path):
            return self.forward(*args, **kwargs)

    def __setattr__(self, name: str, value: object) -> None:
        parameters = cast(
            dict[str, Parameter | None] | None,
            self.__dict__.get("_parameters"),
        )
        buffers = cast(
            dict[str, Tensor | None] | None,
            self.__dict__.get("_buffers"),
        )
        modules = cast(
            dict[str, Module | None] | None,
            self.__dict__.get("_modules"),
        )

        if isinstance(value, Parameter):
            parameters = _initialized_registry(parameters, name)
            _remove_registration(name, buffers, modules)
            parameters[name] = value
        elif isinstance(value, Module):
            modules = _initialized_registry(modules, name)
            _remove_registration(name, parameters, buffers)
            modules[name] = value
        elif parameters is not None and name in parameters:
            if value is not None:
                raise TypeError(
                    f"Cannot assign {type(value).__name__} to parameter {name!r}."
                )
            parameters[name] = None
        elif buffers is not None and name in buffers:
            if value is not None and not isinstance(value, Tensor):
                raise TypeError(
                    f"Cannot assign {type(value).__name__} to buffer {name!r}."
                )
            if (scope := _TRACE_SCOPE.get()) is not None:
                scope.record(self, name, buffers[name], value)
            buffers[name] = value
        elif modules is not None and name in modules:
            if value is not None:
                raise TypeError(
                    f"Cannot assign {type(value).__name__} to module {name!r}."
                )
            modules[name] = None

        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        for registry_name in ("_parameters", "_buffers", "_modules"):
            registry = self.__dict__.get(registry_name)
            if registry is not None:
                registry.pop(name, None)
        object.__delattr__(self, name)

    def register_parameter(
        self,
        name: str,
        parameter: Parameter | None,
    ) -> None:
        _validate_member_name(self, name)
        if parameter is not None and not isinstance(parameter, Parameter):
            raise TypeError("parameter must be a Parameter or None")
        if parameter is None:
            _remove_registration(name, self._buffers, self._modules)
            self._parameters[name] = None
            object.__setattr__(self, name, None)
            return
        setattr(self, name, parameter)

    def register_buffer(
        self,
        name: str,
        tensor: Tensor | None,
    ) -> None:
        """Save and move this tensor with the module, outside the optimizer."""
        _validate_member_name(self, name)
        if tensor is not None and not isinstance(tensor, Tensor):
            raise TypeError("buffer must be a Tensor or None")
        _remove_registration(name, self._parameters, self._modules)
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def add_module(self, name: str, module: Module | None) -> None:
        _validate_member_name(self, name)
        if module is not None and not isinstance(module, Module):
            raise TypeError("module must be a Module or None")
        if module is None:
            _remove_registration(name, self._parameters, self._buffers)
            self._modules[name] = None
            object.__setattr__(self, name, None)
            return
        setattr(self, name, module)

    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:
        for _, parameter in self.named_parameters(recurse=recurse):
            yield parameter

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        *,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, Parameter]]:
        seen: set[int] = set()
        yield from self._named_parameters(prefix, recurse, remove_duplicate, seen)

    def _named_parameters(
        self,
        prefix: str,
        recurse: bool,
        remove_duplicate: bool,
        seen: set[int],
    ) -> Iterator[tuple[str, Parameter]]:
        for name, parameter in self._parameters.items():
            if parameter is None:
                continue
            identity = id(parameter)
            if remove_duplicate and identity in seen:
                continue
            seen.add(identity)
            yield _join_name(prefix, name), parameter
        if recurse:
            for name, module in self._modules.items():
                if module is not None:
                    yield from module._named_parameters(
                        _join_name(prefix, name),
                        True,
                        remove_duplicate,
                        seen,
                    )

    def buffers(self, recurse: bool = True) -> Iterator[Tensor]:
        for _, buffer in self.named_buffers(recurse=recurse):
            yield buffer

    def named_buffers(
        self,
        prefix: str = "",
        recurse: bool = True,
        *,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, Tensor]]:
        seen: set[int] = set()
        yield from self._named_buffers(prefix, recurse, remove_duplicate, seen)

    def _named_buffers(
        self,
        prefix: str,
        recurse: bool,
        remove_duplicate: bool,
        seen: set[int],
    ) -> Iterator[tuple[str, Tensor]]:
        for name, buffer in self._buffers.items():
            if buffer is None:
                continue
            identity = id(buffer)
            if remove_duplicate and identity in seen:
                continue
            seen.add(identity)
            yield _join_name(prefix, name), buffer
        if recurse:
            for name, module in self._modules.items():
                if module is not None:
                    yield from module._named_buffers(
                        _join_name(prefix, name),
                        True,
                        remove_duplicate,
                        seen,
                    )

    def children(self) -> Iterator[Module]:
        yield from (module for module in self._modules.values() if module is not None)

    def named_children(self) -> Iterator[tuple[str, Module]]:
        for name, module in self._modules.items():
            if module is not None:
                yield name, module

    def modules(self) -> Iterator[Module]:
        seen: set[int] = set()
        yield from self._modules_recursive(seen)

    def _modules_recursive(self, seen: set[int]) -> Iterator[Module]:
        identity = id(self)
        if identity in seen:
            return
        seen.add(identity)
        yield self
        for module in self.children():
            yield from module._modules_recursive(seen)

    def train(self, mode: bool = True) -> Self:
        if type(mode) is not bool:
            raise TypeError("mode must be a bool")
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> Self:
        """Set this module and its children to evaluation mode. Gradients stay on."""
        return self.train(False)

    def state_dict(self) -> dict[str, Array]:
        """Return named parameters and buffers as NumPy arrays."""
        state: dict[str, Array] = {}
        for name, parameter in self.named_parameters(remove_duplicate=False):
            state[name] = parameter.numpy()
        for name, buffer in self.named_buffers(remove_duplicate=False):
            state[name] = buffer.numpy()
        return state

    def load_state_dict(
        self,
        state_dict: Mapping[str, npt.ArrayLike],
        *,
        strict: bool = True,
    ) -> None:
        entries = {
            name: (module, member_name, value)
            for name, module, member_name, value in self._state_entries()
        }
        provided = set(state_dict)
        expected = set(entries)
        missing = sorted(expected - provided)
        unexpected = sorted(provided - expected)
        mismatched = [
            (name, entries[name][2].shape, np.asarray(state_dict[name]).shape)
            for name in sorted(expected & provided)
            if np.asarray(state_dict[name]).shape != entries[name][2].shape
        ]
        errors: list[str] = []
        if strict and missing:
            errors.append("missing keys: " + ", ".join(repr(name) for name in missing))
        if strict and unexpected:
            errors.append(
                "unexpected keys: " + ", ".join(repr(name) for name in unexpected)
            )
        if mismatched:
            errors.append(
                "shape mismatches: "
                + ", ".join(
                    f"{name!r} expected {expected_shape}, received {actual_shape}"
                    for name, expected_shape, actual_shape in mismatched
                )
            )
        if errors:
            raise ValueError("Error loading state_dict: " + "; ".join(errors) + ".")

        for name in sorted(expected & provided):
            module, member_name, current = entries[name]
            array = np.asarray(state_dict[name], dtype=np.dtype(current.dtype.value))
            if isinstance(current, Parameter):
                current._replace_leaf_storage(array)
            else:
                replacement = _buffer(
                    array,
                    dtype=current.dtype,
                    device=current.placement,
                )
                module.register_buffer(member_name, replacement)

    def _state_entries(
        self,
        prefix: str = "",
    ) -> Iterator[tuple[str, Module, str, Tensor]]:
        for name, parameter in self._parameters.items():
            if parameter is not None:
                yield _join_name(prefix, name), self, name, parameter
        for name, buffer in self._buffers.items():
            if buffer is not None:
                yield _join_name(prefix, name), self, name, buffer
        for name, module in self._modules.items():
            if module is not None:
                yield from module._state_entries(_join_name(prefix, name))

    def to(self, placement: str | Placement) -> Self:
        """Move parameters and buffers in place before creating the optimizer."""
        target = parse_placement(placement)
        moved: dict[int, Tensor] = {}
        self._move_to(target, moved)
        return self

    def _move_to(self, placement: Placement, moved: dict[int, Tensor]) -> None:
        for name, parameter in tuple(self._parameters.items()):
            if parameter is None:
                continue
            replacement = moved.get(id(parameter))
            if replacement is None:
                replacement = parameter.to(placement)
                moved[id(parameter)] = replacement
            setattr(self, name, replacement)
        for name, buffer in tuple(self._buffers.items()):
            if buffer is None:
                continue
            replacement = moved.get(id(buffer))
            if replacement is None:
                replacement = buffer.to(placement)
                moved[id(buffer)] = replacement
            self.register_buffer(name, replacement)
        for module in self.children():
            module._move_to(placement, moved)


def _buffer(
    data: npt.ArrayLike,
    *,
    dtype: DTypeLike | None = None,
    device: str | Placement | None = None,
) -> Tensor:
    placement = get_default_device() if device is None else parse_placement(device)
    return Tensor._constant(data, placement, dtype=dtype)


@contextmanager
def _trace_module_paths(module: Module) -> Iterator[None]:
    paths: dict[int, str] = {}
    _collect_module_paths(module, "", paths)
    token = _TRACED_MODULE_PATHS.set(paths)
    try:
        yield
    finally:
        _TRACED_MODULE_PATHS.reset(token)


@contextmanager
def _capture_logs() -> Iterator[list[tuple[str, _LogValue]]]:
    values: list[tuple[str, _LogValue]] = []

    def capture(name: str, value: _LogValue) -> None:
        values.append((name, value))

    token = _LOG_SINK.set(capture)
    try:
        yield values
    finally:
        _LOG_SINK.reset(token)


def _collect_module_paths(
    module: Module,
    path: str,
    paths: dict[int, str],
) -> None:
    identity = id(module)
    if identity in paths:
        return
    paths[identity] = path
    for name, child in module.named_children():
        _collect_module_paths(child, _join_name(path, name), paths)


def _validate_member_name(module: Module, name: str) -> None:
    if not isinstance(name, str) or not name:
        raise ValueError("Module member names must be non-empty strings.")
    if "." in name:
        raise ValueError(f"Module member name {name!r} cannot contain '.'.")
    if hasattr(module, name) and not any(
        name in registry
        for registry in (module._parameters, module._buffers, module._modules)
    ):
        raise KeyError(f"Attribute {name!r} already exists.")


def _initialized_registry[T](registry: T | None, name: str) -> T:
    if registry is None:
        raise AttributeError(
            f"Cannot assign registered member {name!r} before Module.__init__()."
        )
    return registry


def _remove_registration(
    name: str,
    *registries: _Registry | None,
) -> None:
    for registry in registries:
        if registry is not None:
            registry.pop(name, None)


def _join_name(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name
