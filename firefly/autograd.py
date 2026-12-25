from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import numpy.typing as npt

from firefly.ir import Graph, Node, Value
from firefly.ir.gradients import build_backward_graph
from firefly.ir.model import rebind_captures
from firefly.placement import Placement
from firefly.tensor import (
    Tensor,
    TensorLike,
    _Expression,
    _Leaf,
    _new_name,
    _Operation,
    _store_array,
    _Trace,
    _trace,
    _training_capture,
)


def backward(tensor: Tensor, gradient: TensorLike | None = None) -> None:
    if not tensor.requires_grad:
        raise RuntimeError(f"Tensor {tensor.name!r} does not require gradients.")
    if isinstance(gradient, Tensor) and gradient.placement != tensor.placement:
        raise ValueError("The output gradient and tensor must use the same placement.")
    capture = _training_capture()
    trace = _trace((tensor,), materialize_initializers=False)
    leaves = tuple(leaf for leaf in trace.leaves if leaf.requires_grad)
    if not leaves:
        raise RuntimeError("The tensor graph has no leaves that require gradients.")
    graph = trace.graph
    upstream = None
    output_gradients: dict[str, npt.ArrayLike | Value] | None = None
    if capture is not None and isinstance(gradient, Tensor):
        seed = Value(_new_name("upstream"), gradient.dtype, gradient.shape)
        graph = replace(graph, inputs=(*graph.inputs, seed))
        upstream = (seed, gradient._expression)
        output_gradients = {tensor.name: seed}
    elif gradient is not None:
        output_gradients = {tensor.name: _gradient_array(tensor, gradient)}
    backward_graph = build_backward_graph(
        graph,
        tuple(leaf.value for leaf in leaves),
        output_gradients=output_gradients,
    )
    gradients = _backward_expressions(trace, backward_graph, tensor.placement, upstream)
    for leaf, expression in zip(
        leaves,
        gradients,
        strict=True,
    ):
        current = Tensor._from_expression(
            expression,
            tensor.placement,
            requires_grad=False,
        )
        if capture is not None:
            capture.add_gradient(leaf, current)
            continue
        if leaf.grad is not None:
            current = leaf.grad + current
        leaf.grad = current


def _gradient_array(tensor: Tensor, gradient: TensorLike) -> npt.NDArray[np.generic]:
    if isinstance(gradient, Tensor):
        array = gradient.numpy()
    else:
        array = np.asarray(gradient, dtype=np.dtype(tensor.dtype.value))
    if array.shape != tensor.shape:
        raise ValueError(
            f"Gradient shape {array.shape} does not match tensor shape {tensor.shape}."
        )
    if array.dtype != np.dtype(tensor.dtype.value):
        raise TypeError(
            f"Gradient dtype {array.dtype} does not match tensor dtype "
            f"{tensor.dtype.value}."
        )
    return array


def _backward_expressions(
    trace: _Trace,
    graph: Graph,
    placement: Placement,
    upstream: tuple[Value, _Expression] | None,
) -> tuple[_Expression, ...]:
    expressions = {leaf.value.name: expr for leaf, expr in trace.leaves.items()}
    if upstream is not None:
        seed, expression = upstream
        expressions[seed.name] = expression
    for initializer in graph.initializers:
        if initializer.name in expressions:
            continue
        value = Value(
            _new_name("autograd_constant"),
            initializer.value.dtype,
            initializer.value.shape,
        )
        leaf = _Leaf(
            value,
            _store_array(initializer.data, placement),
            placement,
            np.array(initializer.data, copy=True),
            initializer=True,
            requires_grad=False,
        )
        expressions[initializer.name] = _Expression(value, leaf=leaf)

    for node in graph.nodes:
        # Backprop can extend forward nodes with extra outputs. Share unchanged
        # producers with the loss and metrics when evaluated in the same graph.
        original = trace.operations.get(id(node))
        if original is not None and all(
            v is None or v is expressions[v.name].value for v in node.dependencies
        ):
            for value in node.outputs:
                expressions[value.name] = _Expression(value, operation=original)
            continue
        dependencies = tuple(
            None if value is None else expressions[value.name]
            for value in node.dependencies
        )
        outputs = tuple(
            Value(_new_name("autograd_value"), value.dtype, value.shape)
            for value in node.outputs
        )
        traced_node = Node(
            node.op_type,
            tuple(
                None if dependency is None else dependency.value
                for dependency in dependencies[: len(node.inputs)]
            ),
            outputs,
            rebind_captures(
                node.attributes,
                {
                    v.name: expressions[v.name].value
                    for v in node.dependencies[len(node.inputs) :]
                    if v is not None
                },
            ),
            name=_new_name("autograd_node"),
            module_path=node.module_path,
            source_location=node.source_location,
        )
        operation = _Operation(
            traced_node,
            dependencies,
            framework_seeded=node.name in trace.framework_seeded_nodes,
        )
        for source, value in zip(node.outputs, outputs, strict=True):
            expressions[source.name] = _Expression(value, operation=operation)
    return tuple(expressions[value.name] for value in graph.outputs)


__all__: Sequence[str] = ("backward", "build_backward_graph")
