from __future__ import annotations

import inspect
import warnings
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import wraps
from typing import cast
from weakref import WeakSet

import numpy as np

from firefly.backends import Backend, get_backend
from firefly.control import _BodyTrace
from firefly.dtypes import DType
from firefly.ir import Value
from firefly.nn.module import _TRACED_MODULE_PATHS, Module
from firefly.optim.optimizer import Optimizer, _Assignment
from firefly.placement import Placement, get_default_device
from firefly.tensor import (
    _GRAPH_CAPTURE,
    _TRACE_SCOPE,
    Parameter,
    Tensor,
    _CachedExecutable,
    _compile_trace,
    _dropout_masks,
    _DropoutMask,
    _Leaf,
    _materialize_storage,
    _next_seed,
    _storage_for_placement,
    _store_array,
    _trace,
)

type _Source = int | _Leaf
type _Key = tuple[object, ...]
_MAX_SIGNATURES = 16
_OPTION_TYPES = (int, float, str, bytes, type(None), Placement, np.number, np.bool_)


def _map_tree(value: object, visit: Callable[[object], object]) -> object:
    if isinstance(value, tuple):
        return tuple(_map_tree(item, visit) for item in value)
    if isinstance(value, list):
        return [_map_tree(item, visit) for item in value]
    if isinstance(value, dict):
        return {key: _map_tree(item, visit) for key, item in value.items()}
    return visit(value)


def _tensor_key(tensor: Tensor, inputs: Mapping[_Leaf, int]) -> _Key:
    leaf = tensor._expression.leaf
    return (
        tensor._expression,
        tensor.placement,
        tensor.requires_grad,
        inputs.get(leaf) if leaf is not None else None,
    )


def _module_key(module: Module, inputs: Mapping[_Leaf, int]) -> _Key:
    options: list[object] = []
    for name, value in vars(module).items():
        if isinstance(value, Optimizer):
            options.append((name, _optimizer_key(value)))
        elif name.startswith("_") or name == "training":
            continue
        elif isinstance(value, _OPTION_TYPES):
            options.append((name, type(value), value))
        elif isinstance(value, tuple) and all(
            isinstance(item, _OPTION_TYPES) for item in value
        ):
            options.append((name, tuple((type(item), item) for item in value)))
    return (
        id(module),
        module.training,
        tuple(
            (name, p._expression, p.requires_grad) if p is not None else (name, None)
            for name, p in module._parameters.items()
        ),
        tuple(
            (name, _tensor_key(b, inputs) if b is not None else None)
            for name, b in module._buffers.items()
        ),
        tuple((name, id(child)) for name, child in module._modules.items()),
        tuple(options),
    )


def _optimizer_key(optimizer: Optimizer) -> _Key:
    options = optimizer._hyperparameters()
    options.pop("lr", None)
    return id(optimizer), tuple(options.items())


class _Arguments:
    def __init__(self) -> None:
        self.leaves: dict[_Leaf, int] = {}
        self.modules: dict[int, Module] = {}
        self.parts: list[object] = [get_default_device()]

    def bind_state(self, state: tuple[object, ...]) -> None:
        for captured in state:
            if isinstance(captured, (Module, Optimizer)):
                self.bind(captured)
            elif isinstance(captured, Tensor):
                self.parts.append(_tensor_key(captured, self.leaves))
        self.parts.extend(
            _module_key(module, self.leaves) for module in self.modules.values()
        )

    def _bind_tensor(self, value: Tensor) -> Tensor:
        leaf = value._expression.leaf
        if leaf is None:
            if value.requires_grad:
                raise ValueError(
                    "Pass leaf tensors to @ff.graph or move the differentiable "
                    "expression inside the function."
                )
            (storage,) = _materialize_storage((value,))
            value = Tensor._from_storage(storage, value.placement, value.value)
            leaf = value._expression.leaf
            assert leaf is not None
        index = self.leaves.setdefault(leaf, len(self.leaves))
        self.parts.append(
            (
                Tensor,
                index,
                value.shape,
                value.dtype,
                value.placement,
                value.requires_grad,
                id(value) if isinstance(value, Parameter) else None,
            )
        )
        return value

    def bind(self, value: object) -> object:
        if isinstance(value, (tuple, list)):
            self.parts.append((type(value), len(value)))
            items = [self.bind(item) for item in value]
            return tuple(items) if isinstance(value, tuple) else items
        if isinstance(value, dict):
            self.parts.append((dict, tuple(value)))
            return {k: self.bind(item) for k, item in value.items()}
        if isinstance(value, np.ndarray):
            value = Tensor(value)
        if isinstance(value, Tensor):
            return self._bind_tensor(value)
        if isinstance(value, Module):
            self.parts.append((Module, id(value)))
            for module in value.modules():
                self.modules[id(module)] = module
        elif isinstance(value, Optimizer):
            self.parts.append(_optimizer_key(value))
        elif isinstance(
            value, (bool, int, float, str, bytes, type(None), Placement, np.generic)
        ):
            self.parts.append((type(value), value))
        else:
            raise TypeError(f"Unsupported @ff.graph argument: {type(value).__name__}")
        return value


class _Capture(_BodyTrace):
    def __init__(self, arguments: _Arguments) -> None:
        super().__init__()
        self.arguments: Mapping[_Leaf, int] = arguments.leaves
        self.modules: set[int] = set(arguments.modules)
        self.indirect: list[tuple[Module, _Key]] = []
        self.gradients: dict[_Leaf, Tensor | None] = {}
        self.previous: dict[_Leaf, _Leaf] = {}
        self.detached: dict[_Leaf, _Leaf] = {}
        self.zeroed: set[_Leaf] = set()
        self.checked: set[_Leaf] = set()
        self.rates: dict[DType, Tensor] = {}
        self.optimizer: Optimizer | None = None
        self.assignments: tuple[_Assignment, ...] = ()
        self.seeds: list[int] = []

    def observe(self, module: Module) -> None:
        if id(module) not in self.modules:
            self.modules.add(id(module))
            self.indirect.append((module, _module_key(module, self.arguments)))

    def detach(self, leaf: _Leaf) -> Tensor:
        alias = Tensor._from_storage(leaf.storage, leaf.storage_placement, leaf.value)
        # A detached parameter stays a live input even inside a control-flow body.
        alias._expression.scope = self
        assert alias._expression.leaf is not None
        self.detached[alias._expression.leaf] = leaf
        return alias

    def zero_grad(self, optimizer: Optimizer, set_to_none: bool) -> None:
        if self.optimizer is not None:
            raise RuntimeError("Call zero_grad() before step() in @ff.graph")
        for parameter in optimizer._parameters:
            leaf = parameter._expression.leaf
            assert leaf is not None
            self.gradients[leaf] = None
            if set_to_none:
                self.zeroed.discard(leaf)
                continue
            self.zeroed.add(leaf)
            if leaf.grad is not None:
                self.gradients[leaf] = Tensor(
                    np.zeros(parameter.shape, dtype=parameter.dtype.value),
                    device=parameter.placement,
                )

    def _prior_gradient(self, leaf: _Leaf, like: Tensor) -> Tensor:
        prior = Tensor(
            np.zeros(like.shape, dtype=like.dtype.value), device=like.placement
        )
        assert prior._expression.leaf is not None
        self.previous[prior._expression.leaf] = leaf
        return prior

    def gradient(self, leaf: _Leaf) -> Tensor | None:
        # An unused parameter with a zero gradient can still update momentum.
        if leaf in self.zeroed or leaf not in self.gradients:
            self.checked.add(leaf)
        if leaf not in self.gradients and leaf.grad is not None:
            self.gradients[leaf] = self._prior_gradient(leaf, leaf.grad)
        return self.gradients.get(leaf)

    def add_gradient(self, leaf: _Leaf, gradient: Tensor) -> None:
        if self.optimizer is not None:
            raise RuntimeError("Call backward() before step() in @ff.graph")
        if leaf in self.zeroed:
            self.zeroed.remove(leaf)
            old = None
        elif leaf in self.gradients:
            old = self.gradients[leaf]
        else:
            old = self._prior_gradient(leaf, gradient)
        self.gradients[leaf] = gradient if old is None else old + gradient

    def step(self, optimizer: Optimizer) -> None:
        if self.optimizer is not None:
            raise RuntimeError("@ff.graph supports one optimizer step per call")
        groups = optimizer._active_parameter_groups()
        if len(groups) != 1:
            raise RuntimeError(
                "@ff.graph requires gradients on one device before optimizer.step()"
            )
        ((placement, active),) = groups.items()
        self.assignments = optimizer._step_assignments(placement, tuple(active))
        self.optimizer = optimizer

    def buffer_updates(self) -> tuple[_Assignment, ...]:
        updates = []
        for (module, name), original in self.buffers.items():
            if original._expression.leaf is None:
                raise ValueError(f"Updating buffer {name!r} requires a leaf tensor.")
            value = module._buffers[name]
            assert value is not None
            updates.append(_Assignment(original, value))
        return tuple(updates)

    def restore_buffers(self) -> None:
        for (module, name), original in self.buffers.items():
            module._buffers[name] = original
            object.__setattr__(module, name, original)


@dataclass(frozen=True, slots=True)
class _Result:
    index: int


class _Outputs:
    def __init__(self) -> None:
        self.tensors: list[Tensor] = []
        self.indices: dict[str, int] = {}

    def add(self, tensor: Tensor) -> int:
        index = self.indices.setdefault(tensor.name, len(self.tensors))
        if index == len(self.tensors):
            self.tensors.append(tensor)
        elif self.tensors[index]._expression is not tensor._expression:
            raise ValueError(f"Different @ff.graph outputs named {tensor.name!r}")
        return index

    def encode(self, value: object) -> object:
        if isinstance(value, Tensor):
            return _Result(self.add(value))
        if isinstance(value, (str, int, float, type(None))):
            return value
        raise TypeError(f"Unsupported @ff.graph return value: {type(value).__name__}")


def _source(leaf: _Leaf, arguments: Mapping[_Leaf, int]) -> _Source:
    return arguments.get(leaf, leaf)


def _resolve(source: _Source, inputs: tuple[_Leaf, ...]) -> _Leaf:
    return source if isinstance(source, _Leaf) else inputs[source]


class _Plan:
    updates: tuple[tuple[Tensor, int], ...]
    gradients: tuple[tuple[_Source, int | None], ...]
    gradient_checks: tuple[tuple[_Source, bool], ...]
    result: object
    optimizer: Optimizer | None
    indirect: tuple[tuple[Module, _Key], ...]
    options: _Key | None
    rates: tuple[_Leaf, ...]
    lr: float | None
    placement: Placement
    specs: tuple[Value, ...]
    backend: Backend[object]
    compiled: _CachedExecutable
    seeds: tuple[int, ...]
    masks: tuple[tuple[_DropoutMask, int | None], ...]
    sources: tuple[_Source, ...]
    previous: dict[int, _Source]

    def __init__(self, capture: _Capture, result: object) -> None:
        arguments = capture.arguments
        outputs = _Outputs()
        assignments = (*capture.assignments, *capture.buffer_updates())
        self.updates = tuple((a.target, outputs.add(a.value)) for a in assignments)
        self.gradients = tuple(
            (_source(leaf, arguments), None if grad is None else outputs.add(grad))
            for leaf, grad in capture.gradients.items()
        )
        self.gradient_checks = tuple(
            (_source(leaf, arguments), leaf.grad is not None)
            for leaf in capture.checked | capture.zeroed
        )
        self.result = _map_tree(result, outputs.encode)
        if not outputs.tensors:
            raise ValueError("@ff.graph needs a tensor output or state update")
        self.optimizer = capture.optimizer
        self.indirect = tuple(capture.indirect)
        self.options = (
            _optimizer_key(self.optimizer) if self.optimizer is not None else None
        )
        self.rates = tuple(
            t._expression.leaf
            for t in capture.rates.values()
            if t._expression.leaf is not None
        )
        self.lr = self.optimizer.lr if self.optimizer is not None else None
        self._compile(capture, outputs.tensors)

    def _compile(self, capture: _Capture, tensors: list[Tensor]) -> None:
        self.placement = tensors[0].placement
        trace = _trace(tensors, materialize_initializers=False)
        graph = trace.graph
        self.specs = graph.outputs
        self.backend = get_backend(self.placement.backend)
        masks = _dropout_masks(graph)
        self.compiled = _compile_trace(trace, self.placement, masks)
        self.seeds = tuple(capture.seeds)
        slots = {seed: i for i, seed in enumerate(self.seeds)}
        self.masks = tuple(
            (
                mask,
                slots.get(mask.seed)
                if graph.nodes[index].name in trace.framework_seeded_nodes
                else None,
            )
            for index, mask in masks.items()
        )
        leaves = {leaf.value.name: leaf for leaf in trace.leaves}
        ordered = [leaves[value.name] for value in graph.inputs]
        ordered.extend(leaves[init.name] for init in graph.initializers)
        self.sources = tuple(
            _source(capture.detached.get(leaf, leaf), capture.arguments)
            for leaf in ordered
        )
        self.previous = {
            i: _source(capture.previous[leaf], capture.arguments)
            for i, leaf in enumerate(ordered)
            if leaf in capture.previous
        }

    def valid(self, inputs: tuple[_Leaf, ...], arguments: Mapping[_Leaf, int]) -> bool:
        return (
            self.backend is get_backend(self.placement.backend)
            and (
                self.optimizer is None or self.options == _optimizer_key(self.optimizer)
            )
            and all(
                _module_key(module, arguments) == state
                for module, state in self.indirect
            )
            and all(
                (_resolve(source, inputs).grad is not None) == present
                for source, present in self.gradient_checks
            )
        )

    def _feeds(self, inputs: tuple[_Leaf, ...], first: bool) -> dict[str, object]:
        if self.optimizer is not None and self.optimizer.lr != self.lr:
            for rate in self.rates:
                rate.storage = _store_array(
                    np.asarray(self.optimizer.lr, dtype=rate.value.dtype.value),
                    rate.storage_placement,
                )
            self.lr = self.optimizer.lr
        storage = []
        for source in self.sources:
            leaf = _resolve(source, inputs)
            storage.append(
                _storage_for_placement(
                    leaf.storage, leaf.storage_placement, self.placement
                )
            )
        for index, target in self.previous.items():
            previous = _resolve(target, inputs).grad
            if previous is None:
                continue
            prior = previous._expression.leaf
            if prior is None:
                (storage[index],) = _materialize_storage((previous,))
            else:
                storage[index] = _storage_for_placement(
                    prior.storage, prior.storage_placement, self.placement
                )
        # Backward and returned metrics can reference the same random draw.
        seeds = self.seeds if first else tuple(_next_seed() for _ in self.seeds)
        for mask, slot in self.masks:
            seed = mask.seed if slot is None else seeds[slot]
            storage.extend(_store_array(a, self.placement) for a in mask.draw(seed))
        return dict(zip(self.compiled.input_names, storage, strict=True))

    def run(self, inputs: tuple[_Leaf, ...], first: bool) -> object:
        feeds = self._feeds(inputs, first)
        values = self.backend.execute(self.compiled.executable, feeds)
        for target, index in self.updates:
            target._replace_leaf_backend_storage(values[index], self.placement)
        for source, slot in self.gradients:
            leaf = _resolve(source, inputs)
            leaf.grad = (
                None
                if slot is None
                else Tensor._from_storage(
                    values[slot], self.placement, self.specs[slot]
                )
            )
        if self.optimizer is not None:
            self.optimizer._step_count += 1

        def decode(value: object) -> object:
            if isinstance(value, _Result):
                i = value.index
                return Tensor._from_storage(values[i], self.placement, self.specs[i])
            return value

        return _map_tree(self.result, decode)


def _capture(
    function: Callable[..., object],
    bound: inspect.BoundArguments,
    arguments: _Arguments,
) -> _Plan:
    capture = _Capture(arguments)
    token = _GRAPH_CAPTURE.set(capture)
    scope = _TRACE_SCOPE.set(capture)
    try:
        result = function(*bound.args, **bound.kwargs)
        return _Plan(capture, result)
    finally:
        _TRACE_SCOPE.reset(scope)
        _GRAPH_CAPTURE.reset(token)
        capture.restore_buffers()
        capture.arguments = {}
        capture.gradients.clear()
        capture.rates.clear()
        capture.assignments = ()


class _Cache:
    def __init__(self) -> None:
        self.plans: OrderedDict[_Key, _Plan] = OrderedDict()
        self.retraces: int = 0
        _CACHES.add(self)


_CACHES: WeakSet[_Cache] = WeakSet()


def _clear_graph_caches() -> None:
    for cache in _CACHES:
        cache.plans.clear()
        cache.retraces = 0


def _state_reader(function: Callable[..., object]) -> Callable[[], tuple[object, ...]]:
    if isinstance(function, Module):
        return lambda: (function,)
    owner = getattr(function, "__self__", None)
    target = function.__func__ if inspect.ismethod(function) else function
    if not inspect.isfunction(target):
        return lambda: (owner,)
    cells = target.__closure__ or ()
    namespace = target.__globals__
    names: tuple[str, ...] | None = None

    def read() -> tuple[object, ...]:
        nonlocal names
        # Inspect bytecode once, but read current bindings on every call.
        if names is None:
            names = tuple(inspect.getclosurevars(target).globals)
        return (
            owner,
            *(cell.cell_contents for cell in cells),
            *(namespace.get(name) for name in names),
        )

    return read


def graph[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Use @ff.graph to cache a function or a complete training step by signature.

    Tensor shapes, dtypes, devices, gradient flags and Python argument values
    determine reuse. NumPy arguments become tensors on the default device.
    Changes to training mode or public scalar settings on a module, including
    tuples of scalars, select a matching trace or capture a new one. Pass values
    that change every step as tensors to avoid repeated retracing.

    Python side effects run only during tracing. Use ff.cond for runtime branches.
    Read results with item() or numpy() outside the function. Call ff.clear_cache()
    after changing other captured Python state.

    For training on one device, call optimizer.zero_grad(), compute the loss,
    call loss.backward() and finish with one optimizer.step(). Returned tensors
    are detached snapshots of the values before the update.
    """
    signature = inspect.signature(function)
    state = _state_reader(function)
    cache = _Cache()
    label = getattr(function, "__qualname__", type(function).__name__)

    @wraps(function, updated=())
    def replay(*args: P.args, **kwargs: P.kwargs) -> R:
        if _TRACE_SCOPE.get() is not None or _TRACED_MODULE_PATHS.get() is not None:
            return function(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = _Arguments()
        for name, value in bound.arguments.items():
            bound.arguments[name] = arguments.bind(value)
        arguments.bind_state(state())
        key = tuple(arguments.parts)
        inputs = tuple(arguments.leaves)
        cached = cache.plans.get(key)
        if cached is not None and cached.valid(inputs, arguments.leaves):
            cache.plans.move_to_end(key)
            cache.retraces = 0
            return cast(R, cached.run(inputs, first=False))

        plan = _capture(function, bound, arguments)
        if cache.plans:
            cache.retraces += 1
            if cache.retraces == 3:
                warnings.warn(
                    f"{label} retraced on three consecutive calls. "
                    "Check changing shapes, dtypes, devices or Python arguments. "
                    "Pass changing scalar values as tensors.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        result = plan.run(inputs, first=True)
        cache.plans[key] = plan
        if len(cache.plans) > _MAX_SIGNATURES:
            cache.plans.popitem(last=False)
        return cast(R, result)

    return replay
