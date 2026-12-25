from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

from firefly.dtypes import float32, float64
from firefly.ir.control import _options
from firefly.ir.gradients import (
    BackwardGraphBuilder,
    InputGradients,
    OutputGradients,
    _input,
    _op,
    _propagate_gradients,
    _values_reachable_from_targets,
)
from firefly.ir.model import AttributeValue, Graph, Node, Value


def _floating(values: Sequence[Value]) -> tuple[Value, ...]:
    return tuple(v for v in values if v.dtype in (float32, float64))


def _vjp(
    builder: BackwardGraphBuilder,
    targets: Sequence[Value],
    seeds: Mapping[str, Value],
) -> dict[str, Value]:
    gradients = dict(seeds)
    needed = _values_reachable_from_targets(builder.graph, {v.name for v in targets})
    _propagate_gradients(builder, builder.graph, gradients, needed)
    return {
        v.name: gradients[v.name] if v.name in gradients else builder.zeros_like(v)
        for v in targets
    }


def _finish(
    builder: BackwardGraphBuilder,
    outputs: Sequence[Value],
) -> Graph:
    # Each returned gradient must have its own local definition, including passthroughs.
    results = tuple(_op(builder, "Identity", v) for v in outputs)
    return replace(
        builder.graph,
        outputs=results,
        nodes=tuple(builder.nodes),
        initializers=tuple(builder.initializers),
    )


def _if_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    captures = tuple(v for v in node.dependencies[1:] if v is not None)
    targets = _floating(captures)
    if not targets:
        return (None,) * len(node.dependencies)
    attrs: dict[str, AttributeValue] = {}
    for key in ("then_branch", "else_branch"):
        body = cast(Graph, node.attributes[key])
        seeds = {
            v.name: g
            for v, g in zip(body.outputs, gradients, strict=True)
            if g is not None
        }
        local = BackwardGraphBuilder(
            replace(
                body, captures=tuple(dict.fromkeys((*body.captures, *seeds.values())))
            )
        )
        result = _vjp(local, targets, seeds)
        attrs[key] = _finish(local, tuple(result.values()))
    outputs = builder.add_node("If", node.inputs[0], attributes=attrs)
    by_value = dict(zip(targets, outputs, strict=True))
    return (None, *(by_value.get(v) for v in captures))


def _state_history(
    builder: BackwardGraphBuilder,
    node: Node,
    body: Graph,
    states: int,
) -> tuple[Value, ...]:
    # Emit the incoming states as additional sequence outputs for reverse mode.
    local = BackwardGraphBuilder(body)
    history = tuple(_op(local, "Identity", s) for s in body.inputs[:states])
    attrs = dict(node.attributes)
    attrs["body"] = replace(
        body, outputs=(*body.outputs, *history), nodes=tuple(local.nodes)
    )
    for key in ("scan_output_axes", "scan_output_directions"):
        attrs[key] = (
            *_options(attrs, key, len(body.outputs) - states),
            *((0,) * states),
        )
    outputs = builder.add_node("Scan", *node.inputs, attributes=attrs)
    # Share the augmented forward scan with any downstream loss that needs its results.
    for index, candidate in enumerate(builder.nodes[:-1]):
        if candidate is node:
            augmented = builder.nodes.pop()
            builder.nodes[index] = replace(
                augmented, outputs=(*node.outputs, *outputs[len(node.outputs) :])
            )
            break
    return outputs[len(node.outputs) :]


def _scan_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    attrs = node.attributes
    body = cast(Graph, attrs["body"])
    count = cast(int, attrs["num_scan_inputs"])
    n = len(body.inputs) - count
    m = len(body.outputs) - n
    sequences = tuple(_input(node, i) for i in range(n, len(node.inputs)))
    input_axes = _options(attrs, "scan_input_axes", count)
    if sequences[0].shape[input_axes[0]] == 0:
        return (*gradients[:n], *((None,) * (len(node.dependencies) - n)))
    history = _state_history(builder, node, body, n)
    input_dirs = _options(attrs, "scan_input_directions", count)
    out_axes = _options(attrs, "scan_output_axes", m)
    out_dirs = _options(attrs, "scan_output_directions", m)

    local = BackwardGraphBuilder(body)
    initial: list[Value] = []
    carry: list[Value] = []
    seeds: dict[str, Value] = {}
    for index, output in enumerate(body.outputs[:n]):
        if output.dtype not in (float32, float64):
            continue
        initial.append(gradients[index] or builder.zeros_like(node.outputs[index]))
        arg = replace(output, name=local._new_name("state_adj"))
        carry.append(arg)
        seeds[output.name] = arg
    parameters = _floating(body.captures)
    for param in parameters:
        initial.append(builder.zeros_like(param))
        carry.append(replace(param, name=local._new_name("capture_adj")))

    slices: list[Value] = []
    inputs = [*history, *sequences]
    axes = [*[0] * n, *input_axes]
    directions = [*[1] * n, *(1 - d for d in input_dirs)]
    for i, output in enumerate(body.outputs[n:]):
        gradient = gradients[n + i]
        if gradient is None:
            continue
        arg = replace(output, name=local._new_name("output_adj"))
        seeds[output.name] = arg
        slices.append(arg)
        inputs.append(gradient)
        axes.append(out_axes[i])
        directions.append(1 - out_dirs[i])

    targets = _floating((*body.inputs, *body.captures))
    local.graph = replace(body, inputs=(*carry, *body.inputs, *slices))
    result = _vjp(local, targets, seeds)
    state_grads = [result[v.name] for v in _floating(body.inputs[:n])]
    for i, param in enumerate(parameters):
        state_grads.append(
            _op(
                local,
                "Add",
                carry[len(carry) - len(parameters) + i],
                result[param.name],
            )
        )
    seq_indices = [i for i, v in enumerate(body.inputs[n:]) if v.name in result]
    seq_grads = [result[body.inputs[n + i].name] for i in seq_indices]
    reverse_body = _finish(local, (*state_grads, *seq_grads))
    reverse_attrs: dict[str, AttributeValue] = {
        "body": reverse_body,
        "num_scan_inputs": len(inputs),
        "scan_input_axes": tuple(axes),
        "scan_input_directions": tuple(directions),
    }
    if seq_indices:
        reverse_attrs["scan_output_axes"] = tuple(input_axes[i] for i in seq_indices)
        reverse_attrs["scan_output_directions"] = tuple(
            1 - input_dirs[i] for i in seq_indices
        )
    outputs = builder.add_node("Scan", *initial, *inputs, attributes=reverse_attrs)
    order = (*_floating(body.inputs[:n]), *parameters, *_floating(body.inputs[n:]))
    mapping = dict(zip(order, outputs, strict=True))
    return tuple(mapping.get(v) for v in (*body.inputs, *body.captures))


def _loop_history(
    builder: BackwardGraphBuilder,
    node: Node,
    body: Graph,
    bound: int,
) -> tuple[Value, tuple[Value, ...]]:
    # Carry the actual trip count and save the incoming state at each executed
    # iteration. A fixed capacity keeps all Loop-carried tensor shapes static.
    local = BackwardGraphBuilder(body)
    step = body.inputs[0]
    count = replace(step, name=local._new_name("count"))
    completed = _op(local, "Add", step, local.scalar(1, step))
    slot = _op(local, "Unsqueeze", step, local.shape_value((0,)))
    args = [count]
    updates = [completed]
    initial = [builder.scalar(0, step)]
    saved: list[Value] = []
    outputs = [replace(step, name=builder._new_name("loop_count"))]
    forwarded = {
        op.outputs[0]: op.inputs[0] for op in body.nodes if op.op_type == "Identity"
    }
    setup = len(builder.nodes)
    for i, state in enumerate(body.inputs[2:]):
        result = body.outputs[i + 1]
        if result == state or forwarded.get(result) == state:
            saved.append(_input(node, i + 2))
            continue
        history = Value(local._new_name("history"), state.dtype, (bound, *state.shape))
        args.append(history)
        initial.append(builder.zeros_like(state, shape=history.shape))
        updates.append(_op(local, "ScatterND", history, slot, state))
        recorded = replace(history, name=builder._new_name("loop_history"))
        outputs.append(recorded)
        saved.append(recorded)

    augmented = replace(
        body,
        inputs=(*body.inputs, *args),
        outputs=(*body.outputs, *updates),
        nodes=tuple(local.nodes),
        initializers=tuple(local.initializers),
    )
    forward = replace(
        node,
        inputs=(*node.inputs, *initial),
        outputs=(*node.outputs, *outputs),
        attributes={"body": augmented},
    )
    # The loss may still reference the original outputs. Replace its producer
    # in place and schedule history initialization before that same Loop.
    position = next(i for i, candidate in enumerate(builder.nodes) if candidate is node)
    allocations = builder.nodes[setup:]
    del builder.nodes[setup:]
    builder.nodes[position : position + 1] = [*allocations, forward]
    return outputs[0], tuple(saved)


def _reverse_loop_body(body: Graph, last: Value, saved: tuple[Value, ...]) -> Graph:
    step, active, *states = body.inputs
    captures = tuple(dict.fromkeys((*body.captures, last, *saved)))
    local = BackwardGraphBuilder(body)
    local._names.update(v.name for v in captures)
    reverse_step = replace(step, name=local._new_name("reverse_step"))
    restore = [Node("Sub", (last, reverse_step), (step,))]
    for state, source in zip(states, saved, strict=True):
        if source.shape == state.shape:
            restore.append(Node("Identity", (source,), (state,)))
        else:
            restore.append(Node("Gather", (source, step), (state,)))

    targets = _floating((*states, *body.captures))
    carry = {v: replace(v, name=local._new_name("adjoint")) for v in targets}
    seeds = {
        output.name: carry[state]
        for state, output in zip(states, body.outputs[1:], strict=True)
        if state in carry
    }
    # Differentiate only the original step. History reads are inputs to its VJP.
    result = _vjp(local, targets, seeds)
    for param in _floating(body.captures):
        result[param.name] = _op(local, "Add", carry[param], result[param.name])
    local.graph = Graph(
        (reverse_step, active, *carry.values()), (), (), captures=captures
    )
    local.nodes[:0] = restore
    return _finish(local, (active, *result.values()))


def _loop_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    bound = builder.initializer_data(node.inputs[0])
    if bound is None:
        raise ValueError(
            "Loop differentiation requires a constant max_steps bound. "
            "Unbounded loops support inference only."
        )
    body = cast(Graph, node.attributes["body"])
    if int(bound) <= 0:
        return (None, None, *gradients, *[None] * len(body.captures))

    count, history = _loop_history(builder, node, body, int(bound))
    last = _op(builder, "Sub", count, builder.scalar(1, count))
    reverse = _reverse_loop_body(body, last, history)
    states = body.inputs[2:]
    targets = _floating((*states, *body.captures))
    initial = [
        grad or builder.zeros_like(state)
        for state, grad in zip(states, gradients, strict=True)
        if state in targets
    ]
    initial.extend(builder.zeros_like(param) for param in _floating(body.captures))
    outputs = builder.add_node(
        "Loop", count, node.inputs[1], *initial, attributes={"body": reverse}
    )
    mapping = dict(zip(targets, outputs, strict=True))
    return (None, None, *(mapping.get(v) for v in (*states, *body.captures)))


def control_gradients(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    if node.op_type == "If":
        return _if_gradient(builder, node, gradients)
    if node.op_type == "Scan":
        return _scan_gradient(builder, node, gradients)
    return _loop_gradient(builder, node, gradients)
