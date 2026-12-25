from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

import numpy as np

from firefly.dtypes import DType, int64
from firefly.functional import apply, dropout, expand, gather, identity
from firefly.ir import AttributeValue, Graph, Initializer, Node, Value
from firefly.placement import Placement
from firefly.tensor import (
    _TRACE_SCOPE,
    Tensor,
    _Expression,
    _leaf_array,
    _materialize_storage,
    _new_name,
)

if TYPE_CHECKING:
    from firefly.nn.module import Module

type BufferKey = tuple[Module, str]
type Tensors = Tensor | tuple[Tensor, ...]


def _flat(value: Tensors, label: str) -> tuple[Tensor, ...]:
    if isinstance(value, Tensor):
        return (value,)
    if (
        not isinstance(value, tuple)
        or not value
        or not all(isinstance(t, Tensor) for t in value)
    ):
        raise TypeError(f"{label} must be a Tensor or a nonempty tuple of Tensors")
    return value


def _pack(values: tuple[Tensor, ...], single: bool) -> Tensors:
    return values[0] if single else values


def _placeholder(dtype: DType, shape: tuple[int, ...], placement: Placement) -> Tensor:
    value = Value(_new_name("argument"), dtype, shape)
    return Tensor._from_expression(
        _Expression(value),
        placement,
        requires_grad=dtype in {DType.FLOAT32, DType.FLOAT64},
    )


class _BodyTrace:
    parent: _BodyTrace | None
    length: int | None
    iteration: Tensor | None
    state_count: int | None

    def __init__(
        self,
        *,
        length: int | None = None,
        iteration: Tensor | None = None,
        state_count: int | None = None,
    ) -> None:
        self.parent = _TRACE_SCOPE.get()
        self.length = length
        self.iteration = iteration
        self.state_count = state_count
        self.buffers: dict[BufferKey, Tensor] = {}
        self.masks: list[Tensor] = []
        self.mask_args: list[Tensor] = []

    def record(
        self, module: Module, name: str, old: Tensor | None, new: Tensor | None
    ) -> None:
        if (
            old is None
            or new is None
            or (old.shape, old.dtype, old.placement)
            != (new.shape, new.dtype, new.placement)
        ):
            raise ValueError(
                f"Control flow must preserve buffer {name!r} shape, dtype and placement"
            )
        self.buffers.setdefault((module, name), old)

    def multiplier(
        self,
        source: Tensor,
        probability: float,
        seed: int | None,
        shape: tuple[int, ...],
    ) -> Tensor:
        if self.iteration is not None and self.length is None:
            raise ValueError("Training Dropout requires a loop with max_steps")
        # Hoist a single seeded draw through all enclosing control-flow bodies.
        batch = shape if self.length is None else (self.length, *shape)
        token = _TRACE_SCOPE.set(self.parent)
        try:
            if self.parent is None:
                one = Tensor._constant(1, source.placement, dtype=source.dtype)
                ones = expand(one, np.asarray(batch, dtype=np.int64)) if batch else one
                mask = dropout(ones, probability, seed=seed)
            else:
                mask = self.parent.multiplier(source, probability, seed, batch)
        finally:
            _TRACE_SCOPE.reset(token)
        if self.iteration is not None:
            return gather(mask, self.iteration)
        if self.length is None:
            return mask
        arg = _placeholder(source.dtype, shape, source.placement)
        self.masks.append(mask)
        self.mask_args.append(arg)
        return arg


def _commit(buffers: dict[BufferKey, Tensor], outputs: tuple[Tensor, ...]) -> None:
    if not buffers:
        return
    if _TRACE_SCOPE.get() is None:
        # Snapshot final values before any optimizer step changes the lazy graph.
        outputs = tuple(
            Tensor._from_storage(storage, value.placement, value.value)
            for storage, value in zip(
                _materialize_storage(outputs), outputs, strict=True
            )
        )
    for (module, name), value in zip(buffers, outputs, strict=True):
        setattr(module, name, value)


def _trace_body(
    arguments: tuple[Tensor, ...],
    function: Callable[[], tuple[Tensor, ...]],
    placement: Placement,
    captures: dict[str, _Expression],
    scope: _BodyTrace | None = None,
) -> Graph:
    scope = scope or _BodyTrace()
    token = _TRACE_SCOPE.set(scope)
    try:
        results = function()
        updates = tuple(
            cast(Tensor, module._buffers[name]) for module, name in scope.buffers
        )
        if scope.state_count is None:
            results = (*results, *updates)
        else:
            arguments = (*arguments, *scope.mask_args)
            offset = scope.state_count + (1 if scope.iteration is not None else 0)
            results = (*results[:offset], *updates, *results[offset:])
        if any(t.placement != placement for t in (*arguments, *results)):
            raise ValueError("Control-flow tensors must share a placement")
        # ONNX branch results must have a local producer and unique names.
        seen: set[str] = set()
        outputs: list[Tensor] = []
        for t in results:
            if t.name in seen or t._expression.scope is not scope:
                t = identity(t)
            seen.add(t.name)
            outputs.append(t)
    finally:
        for (module, name), original in scope.buffers.items():
            module._buffers[name] = original
            object.__setattr__(module, name, original)
        _TRACE_SCOPE.reset(token)

    body = _collect_body(arguments, outputs, scope, captures)
    if scope.state_count is None or not scope.buffers:
        return body
    bindings = {
        old.name: replace(old.value, name=_new_name("buffer"))
        for old in scope.buffers.values()
    }
    if len(bindings) != len(scope.buffers):
        raise ValueError("Updated control-flow buffers must have distinct storage")
    rebound = body.rebind(bindings)
    pos = scope.state_count + (2 if scope.iteration is not None else 0)
    return replace(
        rebound,
        inputs=(*body.inputs[:pos], *bindings.values(), *body.inputs[pos:]),
        captures=tuple(v for v in body.captures if v.name not in bindings),
    )


def _collect_body(
    arguments: tuple[Tensor, ...],
    outputs: list[Tensor],
    scope: _BodyTrace,
    captures: dict[str, _Expression],
) -> Graph:
    nodes: list[Node] = []
    constants: list[Initializer] = []
    external: dict[str, Value] = {}
    visited = {t.name for t in arguments}

    def visit(expr: _Expression) -> None:
        value = expr.value
        if value.name in visited:
            return
        visited.add(value.name)
        if expr.scope is not scope:
            if captures.setdefault(value.name, expr) is not expr:
                raise ValueError(f"Different tensors captured under {value.name!r}")
            external[value.name] = value
        elif expr.leaf is not None:
            if expr.leaf.requires_grad:
                raise ValueError("Create trainable parameters outside control flow")
            constants.append(Initializer(value, _leaf_array(expr.leaf)))
        else:
            assert expr.operation is not None
            node = expr.operation.node
            visited.update(v.name for v in node.outputs)
            for dependency in expr.operation.dependencies:
                if dependency is not None:
                    visit(dependency)
            nodes.append(node)

    for output in outputs:
        visit(output._expression)
    return Graph(
        tuple(t.value for t in arguments),
        tuple(t.value for t in outputs),
        tuple(nodes),
        tuple(constants),
        captures=tuple(external.values()),
    )


def _align_branch(
    branch: Graph,
    scope: _BodyTrace,
    buffers: dict[BufferKey, Tensor],
    captures: dict[str, _Expression],
) -> Graph:
    count = len(branch.outputs) - len(scope.buffers)
    updates = dict(zip(scope.buffers, branch.outputs[count:], strict=True))
    nodes = list(branch.nodes)
    external = list(branch.captures)
    for key, old in buffers.items():
        if key in updates:
            continue
        captures[old.name] = old._expression
        if old.value not in external:
            external.append(old.value)
        updates[key] = replace(old.value, name=_new_name("unchanged"))
        nodes.append(Node("Identity", (old.value,), (updates[key],)))
    return replace(
        branch,
        nodes=tuple(nodes),
        captures=tuple(external),
        outputs=(*branch.outputs[:count], *(updates[key] for key in buffers)),
    )


def cond[T: Tensors](
    predicate: Tensor, true_fn: Callable[[], T], false_fn: Callable[[], T]
) -> T:
    """Use a scalar boolean tensor for conditional control flow at runtime.

    Both zero-argument functions are traced. They must return matching tensors
    or tuples with the same shapes and dtypes. Only the selected branch runs.
    For elementwise selection use ff.where. For iteration see ff.scan and ff.loop.
    """
    if (
        not isinstance(predicate, Tensor)
        or predicate.dtype != DType.BOOL
        or predicate.shape
    ):
        raise ValueError("cond requires a scalar bool tensor")
    captures: dict[str, _Expression] = {}
    branches: dict[str, Graph] = {}
    scopes: dict[str, _BodyTrace] = {}
    buffers: dict[BufferKey, Tensor] = {}
    structure: list[bool] = []

    def trace(fn: Callable[[], T]) -> tuple[Tensor, ...]:
        output = fn()
        structure.append(isinstance(output, Tensor))
        return _flat(output, "branch output")

    for name, fn in (("then_branch", true_fn), ("else_branch", false_fn)):
        scopes[name] = _BodyTrace()
        branches[name] = _trace_body(
            (), partial(trace, fn), predicate.placement, captures, scopes[name]
        )
        buffers.update(scopes[name].buffers)
    if buffers:
        for name, branch in branches.items():
            branches[name] = _align_branch(branch, scopes[name], buffers, captures)
    if structure[0] != structure[1]:
        raise ValueError("Branches must return the same structure")
    result = _flat(
        apply("If", predicate, attributes=branches, _captures=captures), "output"
    )
    count = len(result) - len(buffers)
    _commit(buffers, result[count:])
    return cast(T, _pack(result[:count], structure[0]))


def scan[S: Tensors, X: Tensors, Y: Tensors](
    step: Callable[[S, X], tuple[S, Y]],
    initial: S,
    xs: X,
    *,
    axis: int = 0,
    output_axis: int | None = None,
    reverse: bool = False,
) -> tuple[S, Y]:
    """Run a recurrent step over a sequence and return final state and stacked outputs.

    step(state, item) returns (next_state, output). State shapes and dtypes
    stay fixed. For multiple sequences, pass a tuple with equal lengths along
    axis. Outputs use that axis unless output_axis is set. A reverse scan
    processes items backwards and returns outputs in input order.
    """
    states = _flat(initial, "initial")
    sequences = _flat(xs, "xs")
    placement = states[0].placement
    if type(axis) is not int or any(not -t.ndim <= axis < t.ndim for t in sequences):
        raise ValueError("Scan axis out of range")
    if type(reverse) is not bool:
        raise TypeError("reverse must be a bool")
    state_args = tuple(_placeholder(t.dtype, t.shape, placement) for t in states)
    item_args = tuple(
        _placeholder(
            t.dtype, t.shape[: axis % t.ndim] + t.shape[axis % t.ndim + 1 :], placement
        )
        for t in sequences
    )
    single_output = False

    def trace() -> tuple[Tensor, ...]:
        nonlocal single_output
        state, output = step(
            cast(S, _pack(state_args, isinstance(initial, Tensor))),
            cast(X, _pack(item_args, isinstance(xs, Tensor))),
        )
        if isinstance(state, Tensor) != isinstance(initial, Tensor) or len(
            _flat(state, "state")
        ) != len(states):
            raise ValueError("Scan must preserve the state structure")
        single_output = isinstance(output, Tensor)
        return (*_flat(state, "state"), *_flat(output, "output"))

    captures: dict[str, _Expression] = {}
    scope = _BodyTrace(length=sequences[0].shape[axis], state_count=len(states))
    body = _trace_body((*state_args, *item_args), trace, placement, captures, scope)
    num_states = len(states) + len(scope.buffers)
    count = len(body.outputs) - num_states
    attributes: dict[str, AttributeValue] = {
        "num_scan_inputs": len(sequences) + len(scope.masks),
        "body": body,
        "scan_input_axes": (axis,) * len(sequences) + (0,) * len(scope.masks),
        "scan_output_axes": (axis if output_axis is None else output_axis,) * count,
        "scan_input_directions": (int(reverse),) * len(sequences)
        + (0,) * len(scope.masks),
        "scan_output_directions": (int(reverse),) * count,
    }
    result = _flat(
        apply(
            "Scan",
            *states,
            *scope.buffers.values(),
            *sequences,
            *scope.masks,
            attributes=attributes,
            _captures=captures,
        ),
        "output",
    )
    _commit(scope.buffers, result[len(states) : num_states])
    return cast(S, _pack(result[: len(states)], isinstance(initial, Tensor))), cast(
        Y, _pack(result[num_states:], single_output)
    )


def loop[S: Tensors](
    step: Callable[[Tensor, S], tuple[Tensor, S]],
    initial: S,
    *,
    max_steps: int | None = None,
    condition: Tensor | None = None,
) -> S:
    """Repeat a step until it returns false or reaches max_steps.

    step(iteration, state) returns (continue_flag, next_state). The index is
    a zero-based int64 tensor and the flag is a scalar boolean tensor. A false
    initial condition skips the loop. Training and C export require max_steps.
    """
    if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
        raise ValueError("max_steps must be a nonnegative integer")
    states = _flat(initial, "initial")
    placement = states[0].placement
    iteration = _placeholder(int64, (), placement)
    active = _placeholder(DType.BOOL, (), placement)
    args = tuple(_placeholder(t.dtype, t.shape, placement) for t in states)

    def trace() -> tuple[Tensor, ...]:
        predicate, state = step(
            iteration, cast(S, _pack(args, isinstance(initial, Tensor)))
        )
        if not isinstance(predicate, Tensor):
            raise TypeError("Loop condition must be a scalar bool tensor")
        if isinstance(state, Tensor) != isinstance(initial, Tensor):
            raise ValueError("Loop must preserve the state structure")
        return (predicate, *_flat(state, "state"))

    captures: dict[str, _Expression] = {}
    scope = _BodyTrace(length=max_steps, iteration=iteration, state_count=len(args))
    body = _trace_body((iteration, active, *args), trace, placement, captures, scope)
    if condition is None:
        condition = Tensor._constant(np.asarray(True), placement)
    result = apply(
        "Loop",
        None if max_steps is None else np.int64(max_steps),
        condition,
        *states,
        *scope.buffers.values(),
        attributes={"body": body},
        _captures=captures,
    )
    values = _flat(result, "output")
    _commit(scope.buffers, values[len(states) :])
    return cast(S, _pack(values[: len(states)], isinstance(initial, Tensor)))
