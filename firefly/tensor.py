from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from threading import Lock
from types import EllipsisType
from typing import TYPE_CHECKING, Any, NoReturn, cast

import numpy as np
import numpy.typing as npt

from firefly.backends import CompiledGraph, get_backend
from firefly.backends.numpy import NumpyExecutable, RandomStateData
from firefly.dtypes import DType, DTypeLike, float32, int64, normalize_dtype
from firefly.ir import (
    Array,
    AttributeValue,
    Graph,
    Initializer,
    Node,
    Value,
)
from firefly.placement import Placement, get_default_device, parse_placement

if TYPE_CHECKING:
    from firefly._graph import _Capture
    from firefly.control import _BodyTrace

type TensorLike = Tensor | npt.ArrayLike
type IndexComponent = (
    int | np.integer[Any] | slice | EllipsisType | Tensor | list[int] | Array | None
)
type TensorIndex = IndexComponent | tuple[IndexComponent, ...]
type Scalar = bool | int | float
type _CachePart = bool | bytes | float | int | str | tuple["_CachePart", ...] | None


@dataclass(slots=True, eq=False)
class _Leaf:
    value: Value
    storage: object
    storage_placement: Placement
    initializer_data: Array | None
    initializer: bool
    requires_grad: bool
    grad: Tensor | None = None


@dataclass(slots=True, eq=False)
class _Operation:
    node: Node
    dependencies: tuple[_Expression | None, ...]
    framework_seeded: bool = False


_TRACE_SCOPE: ContextVar[_BodyTrace | None] = ContextVar(
    "firefly_trace_scope", default=None
)
_GRAPH_CAPTURE: ContextVar[_Capture | None] = ContextVar(
    "firefly_graph_capture", default=None
)


def _training_capture() -> _Capture | None:
    capture = _GRAPH_CAPTURE.get()
    if capture is not None and _TRACE_SCOPE.get() is not capture:
        raise RuntimeError(
            "Call backward() and optimizer methods outside cond, scan and loop bodies."
        )
    return capture


@dataclass(slots=True, eq=False)
class _Expression:
    value: Value
    leaf: _Leaf | None = None
    operation: _Operation | None = None
    scope: _BodyTrace | None = field(default_factory=_TRACE_SCOPE.get)


@dataclass(frozen=True, slots=True)
class _Trace:
    graph: Graph
    storage: tuple[object, ...]
    storage_placements: tuple[Placement, ...]
    framework_seeded_nodes: frozenset[str]
    leaves: Mapping[_Leaf, _Expression]
    operations: Mapping[int, _Operation]


@dataclass(slots=True)
class _TraceState:
    inputs: list[Value] = field(default_factory=list)
    initializers: list[Initializer] = field(default_factory=list)
    input_storage: list[object] = field(default_factory=list)
    initializer_storage: list[object] = field(default_factory=list)
    input_storage_placements: list[Placement] = field(default_factory=list)
    initializer_storage_placements: list[Placement] = field(default_factory=list)
    nodes: list[Node] = field(default_factory=list)
    framework_seeded_nodes: set[str] = field(default_factory=set)
    leaves: dict[_Leaf, _Expression] = field(default_factory=dict)
    operations: dict[int, _Operation] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _CachedExecutable:
    executable: CompiledGraph[Any]
    input_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _FrameworkRngState:
    global_seed: int
    next_random_op: int
    initializer: RandomStateData
    dropout: Mapping[str, RandomStateData]


_NAME_LOCK = Lock()
_NEXT_NAME = 0
_SEED_LOCK = Lock()
_GLOBAL_SEED = 0
_NEXT_RANDOM_OP = 0
_INITIALIZER_RANDOM_STATE = np.random.RandomState(0)
_CURRENT_MODULE_PATH: ContextVar[str | None] = ContextVar(
    "firefly_current_module_path",
    default=None,
)
_CACHE_LIMIT = 64
_EXECUTABLE_CACHE: OrderedDict[
    tuple[int, str, _CachePart],
    _CachedExecutable,
] = OrderedDict()
_RESTORED_NUMPY_RANDOM_STATES: dict[str, RandomStateData] = {}


class Tensor:
    """A value in a lazy graph. Reading its shape or dtype needs no execution.

    Use item() or numpy() to evaluate the graph against current parameter
    values. Use ff.eval to read multiple results in a single execution.
    """

    __array_priority__ = 1000
    __hash__ = object.__hash__

    _expression: _Expression
    _placement: Placement
    _requires_grad: bool

    def __init__(
        self,
        data: TensorLike,
        *,
        dtype: DTypeLike | None = None,
        device: str | Placement | None = None,
        requires_grad: bool = False,
        name: str | None = None,
    ) -> None:
        placement = _resolve_placement(data, device)
        if isinstance(data, Tensor) and _GRAPH_CAPTURE.get() is not None:
            if name is not None or requires_grad != data.requires_grad:
                raise ValueError(
                    "Set names and requires_grad on inputs outside @ff.graph."
                )
            if dtype is not None and normalize_dtype(dtype) != data.dtype:
                from firefly.functional import cast as tensor_cast

                data = tensor_cast(data, dtype)
            self._expression = data._expression
            self._placement = placement
            self._requires_grad = requires_grad
            return
        array = _as_array(data, dtype)
        value = Value(name or _new_name("input"), array.dtype, array.shape)
        _validate_requires_grad(requires_grad, value.dtype)
        leaf = _Leaf(
            value,
            _store_array(array, placement),
            placement,
            None,
            initializer=False,
            requires_grad=requires_grad,
        )
        self._expression = _Expression(value, leaf=leaf)
        self._placement = placement
        self.requires_grad = requires_grad

    @classmethod
    def _from_expression(
        cls,
        expression: _Expression,
        placement: Placement,
        *,
        requires_grad: bool,
    ) -> Tensor:
        tensor = cls.__new__(cls)
        tensor._expression = expression
        tensor._placement = placement
        tensor.requires_grad = requires_grad
        return tensor

    @classmethod
    def _constant(
        cls,
        data: npt.ArrayLike,
        placement: Placement,
        *,
        dtype: DTypeLike | None = None,
    ) -> Tensor:
        array = _as_array(data, dtype)
        value = Value(_new_name("constant"), array.dtype, array.shape)
        leaf = _Leaf(
            value,
            _store_array(array, placement),
            placement,
            array,
            initializer=True,
            requires_grad=False,
        )
        return cls._from_expression(
            _Expression(value, leaf=leaf),
            placement,
            requires_grad=False,
        )

    @classmethod
    def _from_storage(
        cls,
        storage: object,
        placement: Placement,
        specification: Value,
    ) -> Tensor:
        value = Value(_new_name("storage"), specification.dtype, specification.shape)
        leaf = _Leaf(
            value,
            storage,
            placement,
            None,
            initializer=False,
            requires_grad=False,
        )
        return cls._from_expression(
            _Expression(value, leaf=leaf),
            placement,
            requires_grad=False,
        )

    @property
    def dtype(self) -> DType:
        return self._expression.value.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._expression.value.shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def name(self) -> str:
        return self._expression.value.name

    @property
    def value(self) -> Value:
        return self._expression.value

    @property
    def placement(self) -> Placement:
        return self._placement

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        _validate_requires_grad(value, self.dtype)
        self._requires_grad = value
        leaf = self._expression.leaf
        if leaf is not None:
            leaf.requires_grad = value

    @property
    def grad(self) -> Tensor | None:
        """Accumulated gradient for a leaf tensor, or None before backward()."""
        leaf = self._expression.leaf
        if leaf is not None and (capture := _GRAPH_CAPTURE.get()) is not None:
            return capture.gradient(leaf)
        return None if leaf is None else leaf.grad

    @property
    def device(self) -> str:
        return str(self._placement)

    @property
    def graph(self) -> Graph:
        """Return the ONNX operator graph needed to compute this tensor."""
        return _trace((self,)).graph

    def numpy(self) -> Array:
        """Evaluate on the tensor's device and return a NumPy array on the CPU."""
        leaf = self._expression.leaf
        if (
            leaf is not None
            and _GRAPH_CAPTURE.get() is None
            and self.placement == leaf.storage_placement
        ):
            return _storage_to_numpy(leaf.storage, self.placement)
        return np.array(_materialize((self,))[0], copy=True)

    def item(self) -> Scalar:
        """Evaluate a one-element tensor outside graph capture."""
        if int(np.prod(self.shape)) != 1:
            raise ValueError(
                f"Only a one-element tensor can be converted to a scalar; "
                f"received shape {self.shape}."
            )
        return cast(Scalar, self.numpy().item())

    def tolist(self) -> object:
        return self.numpy().tolist()

    def backward(self, gradient: TensorLike | None = None) -> None:
        """Accumulate gradients on leaves with requires_grad=True.

        For a non-scalar result, supply an upstream gradient of the same
        shape and dtype. Clear previous gradients with optimizer.zero_grad().
        """
        from firefly.autograd import backward

        backward(self, gradient)

    def to(self, placement: str | Placement) -> Tensor:
        """Target a device for evaluation while keeping this tensor unchanged."""
        target = parse_placement(placement)
        if target == self._placement:
            return self
        return Tensor._from_expression(
            self._expression,
            target,
            requires_grad=self.requires_grad,
        )

    def _replace_leaf_storage(self, data: npt.ArrayLike) -> None:
        leaf = self._expression.leaf
        if leaf is None:
            raise ValueError(f"Tensor {self.name!r} is not a leaf tensor.")
        array = _as_array(data, self.dtype)
        if array.shape != self.shape:
            raise ValueError(
                f"Tensor {self.name!r} expects shape {self.shape}, "
                f"received {array.shape}."
            )
        leaf.storage = _store_array(array, leaf.storage_placement)
        if leaf.initializer:
            leaf.initializer_data = array

    def _replace_leaf_backend_storage(
        self,
        storage: object,
        placement: Placement,
    ) -> None:
        leaf = self._expression.leaf
        if leaf is None:
            raise ValueError(f"Tensor {self.name!r} is not a leaf tensor.")
        if placement != self.placement:
            raise ValueError(
                f"Tensor {self.name!r} is on {self.placement}, "
                f"received storage on {placement}."
            )
        leaf.storage = storage
        leaf.storage_placement = placement

    def __getitem__(self, key: TensorIndex) -> Tensor:
        from firefly.tensor_ops import getitem

        return getitem(self, key)

    def chunk(self, chunks: int, axis: int = 0) -> tuple[Tensor, ...]:
        from firefly.tensor_ops import chunk

        return chunk(self, chunks, axis)

    def broadcast_to(self, shape: Sequence[int]) -> Tensor:
        from firefly.tensor_ops import broadcast_to

        return broadcast_to(self, shape)

    def repeat_interleave(
        self, repeats: int | Sequence[int], axis: int | None = None
    ) -> Tensor:
        from firefly.tensor_ops import repeat_interleave

        return repeat_interleave(self, repeats, axis)

    def masked_fill(self, mask: TensorLike, value: Scalar | Tensor) -> Tensor:
        from firefly.tensor_ops import masked_fill

        return masked_fill(self, mask, value)

    def tril(self, diagonal: int = 0) -> Tensor:
        from firefly.tensor_ops import tril

        return tril(self, diagonal)

    def reshape(self, shape: Sequence[int]) -> Tensor:
        from firefly.functional import reshape

        return reshape(self, shape)

    def transpose(self, *axes: int) -> Tensor:
        from firefly.functional import transpose

        return transpose(self, axes or None)

    def sum(
        self,
        axis: int | Sequence[int] | None = None,
        *,
        keepdims: bool = False,
    ) -> Tensor:
        from firefly.functional import reduce_sum

        return reduce_sum(self, axis, keepdims=keepdims)

    def mean(
        self,
        axis: int | Sequence[int] | None = None,
        *,
        keepdims: bool = False,
    ) -> Tensor:
        from firefly.functional import reduce_mean

        return reduce_mean(self, axis, keepdims=keepdims)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(shape={self.shape}, dtype={self.dtype.value}, "
            f"device={str(self.placement)!r}, requires_grad={self.requires_grad})"
        )

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "The truth value of a lazy Tensor is undefined. "
            "Use ff.cond for runtime branching or .item() for scalar evaluation."
        )

    def __add__(self, other: TensorLike) -> Tensor:
        from firefly.functional import add

        return add(self, other)

    def __radd__(self, other: TensorLike) -> Tensor:
        from firefly.functional import add

        return add(other, self)

    def __sub__(self, other: TensorLike) -> Tensor:
        from firefly.functional import sub

        return sub(self, other)

    def __rsub__(self, other: TensorLike) -> Tensor:
        from firefly.functional import sub

        return sub(other, self)

    def __mul__(self, other: TensorLike) -> Tensor:
        from firefly.functional import mul

        return mul(self, other)

    def __rmul__(self, other: TensorLike) -> Tensor:
        from firefly.functional import mul

        return mul(other, self)

    def __truediv__(self, other: TensorLike) -> Tensor:
        from firefly.functional import div

        return div(self, other)

    def __rtruediv__(self, other: TensorLike) -> Tensor:
        from firefly.functional import div

        return div(other, self)

    def __pow__(self, other: TensorLike) -> Tensor:
        from firefly.functional import pow as power

        return power(self, other)

    def __rpow__(self, other: TensorLike) -> Tensor:
        from firefly.functional import pow as power

        return power(other, self)

    def __matmul__(self, other: TensorLike) -> Tensor:
        from firefly.functional import matmul

        return matmul(self, other)

    def __rmatmul__(self, other: TensorLike) -> Tensor:
        from firefly.functional import matmul

        return matmul(other, self)

    def __neg__(self) -> Tensor:
        from firefly.functional import neg

        return neg(self)

    def __abs__(self) -> Tensor:
        from firefly.functional import abs as absolute

        return absolute(self)

    def __eq__(self, other: object) -> Tensor:  # type: ignore[override]
        from firefly.functional import equal

        return equal(self, cast(TensorLike, other))

    def __ne__(self, other: object) -> Tensor:  # type: ignore[override]
        from firefly.functional import not_

        return not_(self == other)

    def __lt__(self, other: TensorLike) -> Tensor:
        from firefly.functional import less

        return less(self, other)

    def __le__(self, other: TensorLike) -> Tensor:
        from firefly.functional import greater, not_

        return not_(greater(self, other))

    def __gt__(self, other: TensorLike) -> Tensor:
        from firefly.functional import greater

        return greater(self, other)

    def __ge__(self, other: TensorLike) -> Tensor:
        from firefly.functional import less, not_

        return not_(less(self, other))

    def __and__(self, other: TensorLike) -> Tensor:
        from firefly.functional import and_

        return and_(self, other)

    def __rand__(self, other: TensorLike) -> Tensor:
        from firefly.functional import and_

        return and_(other, self)

    def __or__(self, other: TensorLike) -> Tensor:
        from firefly.functional import and_, not_

        return not_(and_(not_(self), not_(_as_tensor_like(other, self.placement))))

    def __ror__(self, other: TensorLike) -> Tensor:
        return self | other

    def __invert__(self) -> Tensor:
        from firefly.functional import not_

        return not_(self)


class Parameter(Tensor):
    """A trainable leaf registered by assigning it to an ff.nn.Module."""

    def __init__(
        self,
        data: TensorLike,
        *,
        dtype: DTypeLike | None = None,
        device: str | Placement | None = None,
        requires_grad: bool = True,
        name: str | None = None,
    ) -> None:
        placement = _resolve_placement(data, device)
        array = _as_array(data, dtype)
        value = Value(name or _new_name("parameter"), array.dtype, array.shape)
        _validate_requires_grad(requires_grad, value.dtype)
        leaf = _Leaf(
            value,
            _store_array(array, placement),
            placement,
            array,
            initializer=True,
            requires_grad=requires_grad,
        )
        self._expression = _Expression(value, leaf=leaf)
        self._placement = placement
        self.requires_grad = requires_grad

    def to(self, placement: str | Placement) -> Parameter:
        target = parse_placement(placement)
        if target == self._placement:
            return self
        leaf = self._expression.leaf
        if leaf is None:
            raise RuntimeError(f"Parameter {self.name!r} is not a leaf tensor.")
        moved = _storage_for_placement(
            leaf.storage,
            leaf.storage_placement,
            target,
        )
        parameter = Parameter.__new__(Parameter)
        parameter._expression = _Expression(
            leaf.value,
            leaf=_Leaf(
                leaf.value,
                moved,
                target,
                leaf.initializer_data,
                initializer=True,
                requires_grad=self.requires_grad,
            ),
        )
        parameter._placement = target
        parameter.requires_grad = self.requires_grad
        return parameter


def tensor(
    data: TensorLike,
    *,
    dtype: DTypeLike | None = None,
    device: str | Placement | None = None,
    requires_grad: bool = False,
    name: str | None = None,
) -> Tensor:
    """Create a tensor from Python or NumPy data on the selected device.

    Use float32 or float64 for gradients. NumPy arrays keep their dtype
    unless dtype is set explicitly.
    """
    if (
        isinstance(data, Tensor)
        and dtype is None
        and device is None
        and requires_grad == data.requires_grad
        and name is None
    ):
        return data
    return Tensor(
        data,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        name=name,
    )


def evaluate(
    *tensors: Tensor,
) -> Array | tuple[Array, ...]:
    """Evaluate shared operations once. Return one array or a tuple in input order."""
    if not tensors:
        raise ValueError("ff.eval requires at least one Tensor.")
    outputs = tuple(np.array(output, copy=True) for output in _materialize(tensors))
    if len(outputs) == 1:
        return outputs[0]
    return outputs


def clear_cache() -> None:
    """Release traced functions and graph executables, including ORT sessions."""
    from firefly._graph import _clear_graph_caches

    _EXECUTABLE_CACHE.clear()
    _clear_graph_caches()


def manual_seed(seed: int) -> None:
    """Reset Firefly initialization and dropout streams and clear cached graphs."""
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 2**32 - 1")

    global _GLOBAL_SEED, _NEXT_RANDOM_OP
    with _SEED_LOCK:
        _GLOBAL_SEED = seed
        _NEXT_RANDOM_OP = 0
        _INITIALIZER_RANDOM_STATE.seed(seed)
        clear_cache()
        _RESTORED_NUMPY_RANDOM_STATES.clear()


def _next_seed() -> int:
    global _NEXT_RANDOM_OP
    with _SEED_LOCK:
        seed = (_GLOBAL_SEED + _NEXT_RANDOM_OP) % 2**32
        _NEXT_RANDOM_OP += 1
    if (capture := _GRAPH_CAPTURE.get()) is not None:
        capture.seeds.append(seed)
    return seed


def _random_uniform(
    low: float,
    high: float,
    shape: Sequence[int],
) -> Array:
    with _SEED_LOCK:
        values = _INITIALIZER_RANDOM_STATE.uniform(low, high, tuple(shape))
    return np.asarray(values)


def _random_normal(
    mean: float,
    standard_deviation: float,
    shape: Sequence[int],
) -> Array:
    with _SEED_LOCK:
        values = _INITIALIZER_RANDOM_STATE.normal(
            mean,
            standard_deviation,
            tuple(shape),
        )
    return np.asarray(values)


def _snapshot_rng_state() -> _FrameworkRngState:
    with _SEED_LOCK:
        initializer = _copy_random_state(
            cast(
                tuple[object, ...],
                _INITIALIZER_RANDOM_STATE.get_state(legacy=True),
            )
        )
        dropout: dict[str, RandomStateData] = {}
        for (_, device, graph_key), cached in _EXECUTABLE_CACHE.items():
            if not isinstance(cached.executable, NumpyExecutable):
                continue
            prefix = _numpy_rng_prefix(device, graph_key)
            for index, state in cached.executable._rng_states().items():
                dropout[f"{prefix}.{index}"] = state
        return _FrameworkRngState(
            _GLOBAL_SEED,
            _NEXT_RANDOM_OP,
            initializer,
            dropout,
        )


def _restore_rng_state(state: _FrameworkRngState) -> None:
    global _GLOBAL_SEED, _NEXT_RANDOM_OP
    with _SEED_LOCK:
        _GLOBAL_SEED = state.global_seed
        _NEXT_RANDOM_OP = state.next_random_op
        _INITIALIZER_RANDOM_STATE.set_state(state.initializer)
        clear_cache()
        _RESTORED_NUMPY_RANDOM_STATES.clear()
        _RESTORED_NUMPY_RANDOM_STATES.update(state.dropout)


def _copy_random_state(state: tuple[object, ...]) -> RandomStateData:
    algorithm, keys, position, has_gauss, cached_gaussian = state
    return (
        cast(str, algorithm),
        np.array(keys, dtype=np.uint32, copy=True),
        cast(int, position),
        cast(int, has_gauss),
        cast(float, cached_gaussian),
    )


def _new_name(prefix: str) -> str:
    global _NEXT_NAME
    with _NAME_LOCK:
        index = _NEXT_NAME
        _NEXT_NAME += 1
    return f"{prefix}_{index}"


@contextmanager
def _module_path(path: str | None) -> Iterator[None]:
    token = _CURRENT_MODULE_PATH.set(path)
    try:
        yield
    finally:
        _CURRENT_MODULE_PATH.reset(token)


def _current_module_path() -> str | None:
    return _CURRENT_MODULE_PATH.get()


def _as_array(
    data: TensorLike,
    dtype: DTypeLike | None,
) -> Array:
    source = data.numpy() if isinstance(data, Tensor) else data

    if dtype is not None:
        normalized = normalize_dtype(dtype)
        return np.array(source, dtype=np.dtype(normalized.value), copy=True)

    array = np.asarray(source)
    if not isinstance(source, np.ndarray) and array.dtype.kind == "f":
        array = array.astype(np.dtype(float32.value))
    elif not isinstance(source, np.ndarray) and array.dtype.kind in "iu":
        array = array.astype(np.dtype(int64.value))
    normalize_dtype(array.dtype)
    return np.array(array, copy=True)


def _store_array(array: Array, placement: Placement) -> object:
    backend = get_backend(placement.backend)
    return backend.store(array, device=placement.backend_device)


def _storage_to_numpy(storage: object, placement: Placement) -> Array:
    if isinstance(storage, np.ndarray):
        return np.array(storage, copy=True)
    backend = get_backend(placement.backend)
    return backend.to_numpy(storage)


def _storage_for_placement(
    storage: object,
    source: Placement,
    target: Placement,
) -> object:
    target_backend = get_backend(target.backend)
    if source == target:
        if isinstance(storage, np.ndarray) and target.backend != "numpy":
            return target_backend.store(storage, device=target.backend_device)
        return storage
    if source.backend == target.backend and not isinstance(storage, np.ndarray):
        return target_backend.transfer(storage, device=target.backend_device)
    array = _storage_to_numpy(storage, source)
    return target_backend.store(array, device=target.backend_device)


def _leaf_array(
    leaf: _Leaf,
    *,
    materialize: bool = False,
) -> Array:
    if not materialize and leaf.initializer_data is not None:
        return np.array(leaf.initializer_data, copy=True)
    array = _storage_to_numpy(leaf.storage, leaf.storage_placement)
    if leaf.initializer:
        leaf.initializer_data = array
    return array


def _inference_initializer(leaf: _Leaf) -> Initializer:
    # Internal shape inference only reads this data. Public graphs still
    # materialize independent snapshots of the current backend storage.
    data = leaf.initializer_data
    return Initializer(leaf.value, _leaf_array(leaf) if data is None else data)


def _validate_requires_grad(requires_grad: bool, dtype: DType) -> None:
    if type(requires_grad) is not bool:
        raise TypeError("requires_grad must be a bool")
    if requires_grad and dtype not in {DType.FLOAT32, DType.FLOAT64}:
        raise ValueError(
            "requires_grad is supported only for float32 and float64 "
            "floating-point tensors."
        )


def _as_tensor_like(value: TensorLike, placement: Placement) -> Tensor:
    if isinstance(value, Tensor):
        return value
    return Tensor._constant(value, placement)


def _trace(
    outputs: Sequence[Tensor],
    *,
    materialize_initializers: bool = True,
) -> _Trace:
    if not outputs:
        raise ValueError("At least one output Tensor is required.")
    placement = outputs[0].placement
    for output in outputs[1:]:
        if output.placement != placement:
            raise ValueError(
                "Cannot evaluate tensors on mixed placements "
                f"{placement} and {output.placement}."
            )

    state = _TraceState()
    for output in outputs:
        _visit_expression(
            output._expression,
            state,
            materialize_initializers=materialize_initializers,
        )

    graph = Graph(
        inputs=tuple(state.inputs),
        outputs=tuple(output.value for output in outputs),
        nodes=tuple(state.nodes),
        initializers=tuple(state.initializers),
    )
    return _Trace(
        graph,
        (*state.input_storage, *state.initializer_storage),
        (
            *state.input_storage_placements,
            *state.initializer_storage_placements,
        ),
        frozenset(state.framework_seeded_nodes),
        state.leaves,
        state.operations,
    )


def _visit_expression(
    expression: _Expression,
    state: _TraceState,
    *,
    materialize_initializers: bool,
) -> None:
    leaf = expression.leaf
    if leaf is not None:
        if leaf in state.leaves:
            return
        state.leaves[leaf] = expression
        if leaf.initializer:
            state.initializers.append(
                Initializer(leaf.value, _leaf_array(leaf, materialize=True))
                if materialize_initializers
                else _inference_initializer(leaf)
            )
            state.initializer_storage.append(leaf.storage)
            state.initializer_storage_placements.append(leaf.storage_placement)
        else:
            state.inputs.append(leaf.value)
            state.input_storage.append(leaf.storage)
            state.input_storage_placements.append(leaf.storage_placement)
        return

    operation = expression.operation
    if operation is None:
        raise RuntimeError(f"Tensor value {expression.value.name!r} has no producer.")
    identity = id(operation.node)
    if identity in state.operations:
        return
    for dependency in operation.dependencies:
        if dependency is not None:
            _visit_expression(
                dependency,
                state,
                materialize_initializers=materialize_initializers,
            )
    state.operations[identity] = operation
    state.nodes.append(operation.node)
    if operation.framework_seeded:
        if operation.node.name is None:
            raise RuntimeError("Framework-seeded Dropout nodes require a name.")
        state.framework_seeded_nodes.add(operation.node.name)


def _materialize(outputs: Sequence[Tensor]) -> tuple[Array, ...]:
    storage = _materialize_storage(outputs)
    placement = outputs[0].placement
    return tuple(
        np.array(value, copy=True)
        if isinstance(value, np.ndarray)
        else get_backend(placement.backend).to_numpy(value)
        for value in storage
    )


def _materialize_storage(outputs: Sequence[Tensor]) -> tuple[object, ...]:
    if _GRAPH_CAPTURE.get() is not None:
        raise RuntimeError(
            "Cannot read tensor values inside @ff.graph. Return a tensor and "
            "read it after the call, or use ff.cond for a data-dependent branch."
        )
    trace = _trace(outputs, materialize_initializers=False)
    return _execute_trace(trace, outputs[0].placement)


def _execute_trace(trace: _Trace, placement: Placement) -> tuple[object, ...]:
    graph = trace.graph
    if not graph.nodes:
        by_name = {
            value.name: (storage, source)
            for value, storage, source in zip(
                (*graph.inputs, *(item.value for item in graph.initializers)),
                trace.storage,
                trace.storage_placements,
                strict=True,
            )
        }
        return tuple(
            _storage_for_placement(*by_name[output.name], placement)
            for output in graph.outputs
        )

    masks = _dropout_masks(graph)
    cached = _compile_trace(trace, placement, masks)
    storage = tuple(
        _storage_for_placement(value, source, placement)
        for value, source in zip(
            trace.storage,
            trace.storage_placements,
            strict=True,
        )
    )
    if masks:
        storage += tuple(
            _store_array(array, placement)
            for mask in masks.values()
            for array in mask.draw(mask.seed)
        )
    feeds = dict(zip(cached.input_names, storage, strict=True))
    return get_backend(placement.backend).execute(cached.executable, feeds)


def _compile_trace(
    trace: _Trace, placement: Placement, masks: Mapping[int, _DropoutMask]
) -> _CachedExecutable:
    graph = trace.graph
    backend = get_backend(placement.backend)
    graph_key = _graph_cache_key(graph, trace)
    if masks:
        graph_key = (graph_key, tuple(masks))
    key = (
        id(backend),
        placement.backend_device,
        graph_key,
    )
    cached = _EXECUTABLE_CACHE.get(key)
    if cached is None:
        execution_graph = Graph(
            inputs=(*graph.inputs, *(item.value for item in graph.initializers)),
            outputs=graph.outputs,
            nodes=graph.nodes,
        )
        if masks:
            execution_graph = _with_dropout_feeds(execution_graph, masks)
        executable = backend.compile(
            execution_graph,
            device=placement.backend_device,
        )
        _apply_restored_rng_state(
            executable,
            placement.backend_device,
            graph_key,
        )
        cached = _CachedExecutable(
            executable,
            tuple(value.name for value in execution_graph.inputs),
        )
        _EXECUTABLE_CACHE[key] = cached
        if len(_EXECUTABLE_CACHE) > _CACHE_LIMIT:
            _EXECUTABLE_CACHE.popitem(last=False)
    else:
        _EXECUTABLE_CACHE.move_to_end(key)

    return cached


@dataclass(frozen=True, slots=True)
class _DropoutMask:
    output: Value
    ratio: Array
    seed: int
    return_mask: bool

    def draw(self, seed: int) -> tuple[Array, ...]:
        mask = np.random.default_rng(seed).random(self.output.shape) >= float(
            self.ratio.item()
        )
        scale = np.reciprocal(np.ones_like(self.ratio) - self.ratio)
        multiplier = np.asarray(mask * scale, dtype=self.output.dtype.value)
        return (multiplier, np.asarray(mask)) if self.return_mask else (multiplier,)


def _dropout_masks(graph: Graph) -> dict[int, _DropoutMask]:
    # Materializations of the same lazy forward must agree, even when backward
    # or a metric is compiled into a separate session with its own RNG stream.
    masks: dict[int, _DropoutMask] = {}
    constants = {item.name: item.data for item in graph.initializers}
    for index, node in enumerate(graph.nodes):
        if node.op_type != "Dropout" or len(node.inputs) < 3:
            continue
        _, ratio, training = node.inputs
        if training is None or training.name not in constants:
            continue
        if not constants[training.name].item():
            continue
        if ratio is not None and ratio.name not in constants:
            continue
        output = node.outputs[0]
        ratio_value = (
            constants[ratio.name]
            if ratio is not None
            else np.asarray(0.5, dtype=output.dtype.value)
        )
        probability = float(ratio_value.item())
        if not 0 <= probability < 1:
            raise ValueError(f"Dropout ratio must be in [0, 1), got {probability}.")
        seed = cast(int, node.attributes["seed"])
        masks[index] = _DropoutMask(output, ratio_value, seed, len(node.outputs) == 2)
    return masks


def _with_dropout_feeds(graph: Graph, masks: Mapping[int, _DropoutMask]) -> Graph:
    inputs = list(graph.inputs)
    nodes: list[Node] = []
    for index, node in enumerate(graph.nodes):
        if index not in masks:
            nodes.append(node)
            continue
        output = node.outputs[0]
        multiplier = Value(_new_name("scale_mask"), output.dtype, output.shape)
        inputs.append(multiplier)
        nodes.append(Node("Mul", (node.inputs[0], multiplier), (output,)))
        if len(node.outputs) == 2:
            inputs.append(node.outputs[1])
    return Graph(tuple(inputs), graph.outputs, tuple(nodes))


def _apply_restored_rng_state(
    executable: CompiledGraph[Any],
    device: str,
    graph_key: _CachePart,
) -> None:
    if not isinstance(executable, NumpyExecutable):
        return
    prefix = _numpy_rng_prefix(device, graph_key)
    states = {
        int(stream.removeprefix(f"{prefix}.")): state
        for stream, state in _RESTORED_NUMPY_RANDOM_STATES.items()
        if stream.startswith(f"{prefix}.")
    }
    executable._restore_rng_states(states)


def _numpy_rng_prefix(device: str, graph_key: _CachePart) -> str:
    identity = repr(("numpy", device, graph_key)).encode()
    return sha256(identity).hexdigest()


def _graph_cache_key(
    graph: Graph, trace: _Trace, *, nested: bool = False
) -> _CachePart:
    value_ids: dict[str, int] = {}
    next_value_id = 0
    input_specs: list[_CachePart] = []
    for value in (
        *graph.inputs,
        *graph.captures,
        *(i.value for i in graph.initializers),
    ):
        value_ids[value.name] = next_value_id
        next_value_id += 1
        input_specs.append((value.dtype.value, *value.shape))

    node_specs: list[_CachePart] = []
    for node in graph.nodes:
        input_ids = tuple(
            None if value is None else value_ids[value.name] for value in node.inputs
        )
        output_specs: list[_CachePart] = []
        for output in node.outputs:
            value_ids[output.name] = next_value_id
            next_value_id += 1
            output_specs.append((output.dtype.value, *output.shape))
        attributes = tuple(
            (
                name,
                (
                    tuple(value_ids[v.name] for v in value.captures),
                    _graph_cache_key(value, trace, nested=True),
                )
                if isinstance(value, Graph)
                else _attribute_cache_part(value),
            )
            for name, value in sorted(node.attributes.items())
            if not (
                node.name in trace.framework_seeded_nodes
                and node.op_type == "Dropout"
                and name == "seed"
            )
        )
        node_specs.append(
            (
                node.op_type,
                input_ids,
                tuple(output_specs),
                attributes,
            )
        )
    output_ids = tuple(value_ids[output.name] for output in graph.outputs)
    return (
        tuple(input_specs),
        tuple(node_specs),
        output_ids,
        # Top-level initializers are feeds. Nested initializers are compiled in.
        tuple(_attribute_cache_part(i.data) for i in graph.initializers)
        if nested
        else (),
        False if nested else _training_mode(graph, trace),
    )


def _attribute_cache_part(value: AttributeValue) -> _CachePart:
    if isinstance(value, Graph):
        raise TypeError("Graph attributes require a recursive cache key")
    if isinstance(value, np.ndarray):
        return (value.dtype.str, *value.shape, value.tobytes())
    if isinstance(value, tuple):
        return tuple(cast(_CachePart, item) for item in value)
    return value


def _resolve_placement(
    data: TensorLike,
    device: str | Placement | None,
) -> Placement:
    if device is not None:
        return parse_placement(device)
    if isinstance(data, Tensor):
        return data.placement
    return get_default_device()


def _training_mode(graph: Graph, trace: _Trace) -> bool:
    storage = {
        value.name: (data, placement)
        for value, data, placement in zip(
            (*graph.inputs, *(item.value for item in graph.initializers)),
            trace.storage,
            trace.storage_placements,
            strict=True,
        )
    }
    for node in graph.nodes:
        if node.op_type == "BatchNormalization":
            if node.attributes.get("training_mode", 0) == 1:
                return True
        elif node.op_type == "Dropout" and len(node.inputs) > 2:
            training = node.inputs[2]
            stored = None if training is None else storage.get(training.name)
            training_data = None if stored is None else _storage_to_numpy(*stored)
            if training_data is not None and bool(training_data.item()):
                return True
    return False
