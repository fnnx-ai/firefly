from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import pi, prod, sqrt
from typing import cast

import numpy as np
import numpy.typing as npt

from firefly.dtypes import DType, float32, float64, normalize_dtype
from firefly.ir.model import Array, AttributeValue, Graph, Initializer, Node, Value
from firefly.ir.spatial import grid_sample_gradient, resize_gradient

type InputGradients = tuple[Value | None, ...]
type OutputGradients = tuple[Value | None, ...]
type GradientRule = Callable[
    ["BackwardGraphBuilder", Node, OutputGradients],
    InputGradients,
]

_TRAINING_DTYPES = frozenset((float32, float64))
_ONNX_DTYPES: Mapping[DType, int] = {
    DType.FLOAT32: 1,
    DType.UINT8: 2,
    DType.INT8: 3,
    DType.INT32: 6,
    DType.INT64: 7,
    DType.BOOL: 9,
    DType.FLOAT16: 10,
    DType.FLOAT64: 11,
}


class BackwardGraphBuilder:
    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.nodes = list(graph.nodes)
        self._extended_nodes: dict[int, Node] = {}
        self.initializers = list(graph.initializers)
        self._initializers = {
            initializer.name: initializer for initializer in graph.initializers
        }
        self._names = {
            value.name
            for value in (
                *graph.inputs,
                *graph.captures,
                *(initializer.value for initializer in graph.initializers),
                *(output for node in graph.nodes for output in node.outputs),
            )
        }
        self._next_name = 0

    def add_node(
        self,
        op_type: str,
        *inputs: Value | None,
        attributes: Mapping[str, AttributeValue] | None = None,
        output_count: int | None = None,
    ) -> tuple[Value, ...]:
        from firefly.ir.inference import infer_outputs

        inferred = infer_outputs(
            op_type,
            tuple(self._inference_input(value) for value in inputs),
            attributes,
            output_count=output_count,
        )
        outputs = tuple(
            Value(
                self._new_name(f"{op_type.lower()}_grad"),
                specification.dtype,
                specification.shape,
            )
            for specification in inferred
        )
        node = Node(
            op_type,
            tuple(inputs),
            outputs,
            attributes or {},
            name=self._new_name(f"{op_type.lower()}_backward"),
        )
        self.nodes.append(node)
        return outputs

    def expose_output(self, node: Node, index: int) -> Value:
        from firefly.ir.inference import infer_outputs

        current = self._extended_nodes.get(id(node), node)
        if index < len(current.outputs):
            return current.outputs[index]
        inferred = infer_outputs(
            current.op_type,
            tuple(self._inference_input(value) for value in current.inputs),
            current.attributes,
            output_count=index + 1,
        )
        outputs = (
            *current.outputs,
            *(
                Value(
                    self._new_name(f"{current.op_type.lower()}_forward"),
                    specification.dtype,
                    specification.shape,
                )
                for specification in inferred[len(current.outputs) :]
            ),
        )
        replacement = Node(
            current.op_type,
            current.inputs,
            outputs,
            current.attributes,
            name=current.name,
            module_path=current.module_path,
            source_location=current.source_location,
        )
        for position, candidate in enumerate(self.nodes):
            if candidate is current:
                self.nodes[position] = replacement
                break
        else:
            raise RuntimeError(f"{node.label}: forward node is absent.")
        self._extended_nodes[id(node)] = replacement
        return replacement.outputs[index]

    def add_initializer(
        self,
        data: npt.ArrayLike,
        *,
        dtype: DType | None = None,
        prefix: str = "gradient_constant",
    ) -> Value:
        array = np.asarray(
            data,
            dtype=None if dtype is None else np.dtype(dtype.value),
        )
        normalize_dtype(array.dtype)
        initializer = Initializer.from_array(self._new_name(prefix), array)
        self.initializers.append(initializer)
        self._initializers[initializer.name] = initializer
        return initializer.value

    def initializer_data(self, value: Value | None) -> Array | None:
        if value is None:
            return None
        initializer = self._initializers.get(value.name)
        return None if initializer is None else initializer.data

    def scalar(self, value: float | int, like: Value) -> Value:
        return self.add_initializer(
            np.asarray(value, dtype=np.dtype(like.dtype.value)),
            prefix="gradient_scalar",
        )

    def cast_like(self, value: Value, like: Value) -> Value:
        if value.dtype is like.dtype:
            return value
        return _op(
            self,
            "Cast",
            value,
            attributes={"to": _ONNX_DTYPES[like.dtype]},
        )

    def shape_value(self, shape: Sequence[int]) -> Value:
        return self.add_initializer(
            np.asarray(tuple(shape), dtype=np.int64),
            prefix="gradient_shape",
        )

    def zeros_like(self, value: Value, *, shape: Sequence[int] | None = None) -> Value:
        return _one(
            self.add_node(
                "ConstantOfShape",
                self.shape_value(value.shape if shape is None else shape),
                attributes={
                    "value": np.asarray([0], dtype=np.dtype(value.dtype.value))
                },
            )
        )

    def ones_like(self, value: Value) -> Value:
        return _one(
            self.add_node(
                "ConstantOfShape",
                self.shape_value(value.shape),
                attributes={
                    "value": np.asarray([1], dtype=np.dtype(value.dtype.value))
                },
            )
        )

    def reshape_like(self, gradient: Value, value: Value) -> Value:
        if gradient.shape == value.shape:
            return gradient
        return _op(self, "Reshape", gradient, self.shape_value(value.shape))

    def unbroadcast(self, gradient: Value, value: Value) -> Value:
        if gradient.shape == value.shape:
            return gradient
        if len(gradient.shape) < len(value.shape):
            raise RuntimeError(
                f"Cannot reduce gradient shape {gradient.shape} to {value.shape}."
            )

        leading = len(gradient.shape) - len(value.shape)
        padded_shape = (1,) * leading + value.shape
        axes = tuple(
            axis
            for axis, (gradient_size, value_size) in enumerate(
                zip(gradient.shape, padded_shape, strict=True)
            )
            if axis < leading or (value_size == 1 and gradient_size != 1)
        )
        reduced = gradient
        if axes:
            reduced = _op(
                self,
                "ReduceSum",
                reduced,
                self.add_initializer(np.asarray(axes, dtype=np.int64)),
                attributes={"keepdims": 1, "noop_with_empty_axes": 0},
            )
        return self.reshape_like(reduced, value)

    def expand_reduction_gradient(self, gradient: Value, node: Node) -> Value:
        source = _input(node, 0)
        axes = self.reduction_axes(node)
        if not axes and _int_attribute(node, "noop_with_empty_axes", 0) == 1:
            return gradient
        expanded = gradient
        if gradient.shape and _int_attribute(node, "keepdims", 1) == 0:
            expanded = _op(
                self,
                "Unsqueeze",
                expanded,
                self.add_initializer(np.asarray(axes, dtype=np.int64)),
            )
        return _op(self, "Expand", expanded, self.shape_value(source.shape))

    def reduction_axes(self, node: Node) -> tuple[int, ...]:
        source = _input(node, 0)
        axes_input = node.inputs[1] if len(node.inputs) > 1 else None
        if axes_input is None:
            return tuple(range(len(source.shape)))
        axes_data = self.initializer_data(axes_input)
        if axes_data is None:
            raise NotImplementedError(
                f"{node.label}: gradients require reduction axes to be constant."
            )
        return tuple(
            int(axis) % len(source.shape) for axis in np.asarray(axes_data).reshape(-1)
        )

    def transpose_last_two(self, value: Value) -> Value:
        if len(value.shape) < 2:
            raise RuntimeError(
                f"Cannot transpose the last two axes of shape {value.shape}."
            )
        permutation = list(range(len(value.shape)))
        permutation[-2], permutation[-1] = permutation[-1], permutation[-2]
        return _op(
            self,
            "Transpose",
            value,
            attributes={"perm": tuple(permutation)},
        )

    def slice_gradient(self, gradient: Value, node: Node) -> Value:
        source = _input(node, 0)
        starts = self._constant_ints(node, 1, "starts")
        ends = self._constant_ints(node, 2, "ends")
        axes = (
            tuple(range(len(starts)))
            if len(node.inputs) < 4 or node.inputs[3] is None
            else self._constant_ints(node, 3, "axes")
        )
        steps = (
            (1,) * len(starts)
            if len(node.inputs) < 5 or node.inputs[4] is None
            else self._constant_ints(node, 4, "steps")
        )
        if 0 in gradient.shape:
            return self.zeros_like(source)
        if all(step == 1 for step in steps):
            before = [0] * len(source.shape)
            after = [0] * len(source.shape)
            for start, end, axis in zip(starts, ends, axes, strict=True):
                size = source.shape[axis]
                left, right, _ = slice(start, end).indices(size)
                before[axis] = left
                after[axis] = size - right
            return _op(
                self,
                "Pad",
                gradient,
                self.shape_value((*before, *after)),
                attributes={"mode": "constant"},
            )
        selectors = [np.arange(size, dtype=np.int64) for size in source.shape]
        for start, end, axis, step in zip(
            starts,
            ends,
            axes,
            steps,
            strict=True,
        ):
            normalized_axis = axis % len(source.shape)
            selectors[normalized_axis] = selectors[normalized_axis][
                slice(start, end, step)
            ]
        coordinates = _coordinate_product(selectors)
        if coordinates.shape[:-1] != gradient.shape:
            raise RuntimeError(
                f"{node.label}: slice gradient indices have shape "
                f"{coordinates.shape[:-1]}, expected {gradient.shape}."
            )
        return self._scatter_flat_gradient(gradient, source, coordinates)

    def pad_gradients(self, gradient: Value, node: Node) -> InputGradients:
        source = _input(node, 0)
        pads = self._constant_ints(node, 1, "pads")
        axes = (
            tuple(range(len(source.shape)))
            if len(node.inputs) < 4 or node.inputs[3] is None
            else self._constant_ints(node, 3, "axes")
        )
        if len(pads) != 2 * len(axes):
            raise RuntimeError(f"{node.label}: pads and axes have incompatible sizes.")

        begin = pads[: len(axes)]
        end = pads[len(axes) :]
        by_axis = {
            axis % len(source.shape): (before, after)
            for axis, before, after in zip(axes, begin, end, strict=True)
        }
        mode = cast(str, node.attributes.get("mode", "constant"))
        selectors = [
            _padded_axis_indices(size, *by_axis.get(axis, (0, 0)), mode, node)
            for axis, size in enumerate(source.shape)
        ]

        coordinates = _coordinate_product(selectors)
        if coordinates.shape[:-1] != gradient.shape:
            raise RuntimeError(
                f"{node.label}: pad gradient indices have shape "
                f"{coordinates.shape[:-1]}, expected {gradient.shape}."
            )
        flat_coordinates = coordinates.reshape(-1, len(source.shape))
        valid = np.all(flat_coordinates >= 0, axis=1)
        source_gradient = self._scatter_selected_gradient(
            gradient,
            source,
            flat_coordinates[valid],
            np.flatnonzero(valid),
        )

        value_gradient: Value | None = None
        constant_value = node.inputs[2] if len(node.inputs) > 2 else None
        if constant_value is not None and mode == "constant":
            invalid_positions = np.flatnonzero(~valid)
            if invalid_positions.size:
                selected = self._select_flat_gradient(
                    gradient,
                    invalid_positions,
                )
                value_gradient = _op(
                    self,
                    "ReduceSum",
                    selected,
                    attributes={"keepdims": 0, "noop_with_empty_axes": 0},
                )
                value_gradient = self.reshape_like(value_gradient, constant_value)
            else:
                value_gradient = self.zeros_like(constant_value)
        return (source_gradient, None, value_gradient, None)[: len(node.inputs)]

    def _scatter_flat_gradient(
        self,
        gradient: Value,
        source: Value,
        coordinates: Array,
    ) -> Value:
        flat_coordinates = coordinates.reshape(-1, len(source.shape))
        positions = np.arange(flat_coordinates.shape[0], dtype=np.int64)
        return self._scatter_selected_gradient(
            gradient,
            source,
            flat_coordinates,
            positions,
        )

    def _scatter_selected_gradient(
        self,
        gradient: Value,
        source: Value,
        coordinates: Array,
        positions: Array,
    ) -> Value:
        updates = self._select_flat_gradient(gradient, positions)
        return _op(
            self,
            "ScatterND",
            self.zeros_like(source),
            self.add_initializer(coordinates.astype(np.int64, copy=False)),
            updates,
            attributes={"reduction": "add"},
        )

    def _select_flat_gradient(
        self,
        gradient: Value,
        positions: Array,
    ) -> Value:
        flattened = _op(
            self,
            "Reshape",
            gradient,
            self.shape_value((prod(gradient.shape),)),
            attributes={"allowzero": 1},
        )
        return _op(
            self,
            "Gather",
            flattened,
            self.add_initializer(positions.astype(np.int64, copy=False)),
            attributes={"axis": 0},
        )

    def _constant_ints(
        self,
        node: Node,
        index: int,
        label: str,
    ) -> tuple[int, ...]:
        value = node.inputs[index] if index < len(node.inputs) else None
        data = self.initializer_data(value)
        if data is None:
            raise NotImplementedError(
                f"{node.label}: gradients require {label} to be constant."
            )
        return tuple(int(item) for item in np.asarray(data).reshape(-1))

    def _inference_input(self, value: Value | None) -> Value | Initializer | None:
        if value is None:
            return None
        return self._initializers.get(value.name, value)

    def _new_name(self, prefix: str) -> str:
        while True:
            name = f"{prefix}_{self._next_name}"
            self._next_name += 1
            if name not in self._names:
                self._names.add(name)
                return name


def build_backward_graph(
    graph: Graph,
    wrt: Sequence[Value],
    *,
    output_gradients: Mapping[str, npt.ArrayLike | Value] | None = None,
) -> Graph:
    target_names = _validate_targets(graph, wrt)
    builder = BackwardGraphBuilder(graph)
    gradients = _seed_output_gradients(builder, graph, output_gradients)
    needed_values = _values_reachable_from_targets(graph, target_names)
    _propagate_gradients(builder, graph, gradients, needed_values)
    raw_outputs = tuple(
        gradients[target.name]
        if target.name in gradients
        else builder.zeros_like(target)
        for target in wrt
    )
    outputs: list[Value] = []
    output_names: set[str] = set()
    for output in raw_outputs:
        if output.name in output_names:
            output = _op(builder, "Identity", output)
        outputs.append(output)
        output_names.add(output.name)
    return Graph(
        inputs=graph.inputs,
        outputs=tuple(outputs),
        nodes=tuple(builder.nodes),
        initializers=tuple(builder.initializers),
        name=None if graph.name is None else f"{graph.name}_backward",
    )


def _validate_targets(graph: Graph, wrt: Sequence[Value]) -> set[str]:
    if not wrt:
        raise ValueError("At least one differentiation target is required.")
    produced = {
        value.name: value
        for value in (
            *graph.inputs,
            *(initializer.value for initializer in graph.initializers),
            *(output for node in graph.nodes for output in node.outputs),
        )
    }
    target_names: set[str] = set()
    for target in wrt:
        produced_target = produced.get(target.name)
        if produced_target != target:
            raise ValueError(
                f"Differentiation target {target.name!r} is not produced by the graph."
            )
        if target.name in target_names:
            raise ValueError(
                f"Differentiation target {target.name!r} is listed more than once."
            )
        if target.dtype not in _TRAINING_DTYPES:
            raise TypeError(
                f"Gradients require float32 or float64 targets; "
                f"{target.name!r} has dtype {target.dtype.value}."
            )
        target_names.add(target.name)
    return target_names


def _seed_output_gradients(
    builder: BackwardGraphBuilder,
    graph: Graph,
    output_gradients: Mapping[str, npt.ArrayLike | Value] | None,
) -> dict[str, Value]:
    gradients: dict[str, Value] = {}
    provided = dict(output_gradients or {})
    unknown_outputs = sorted(set(provided) - {value.name for value in graph.outputs})
    if unknown_outputs:
        raise ValueError(
            "Output gradients were provided for unknown graph outputs: "
            + ", ".join(repr(name) for name in unknown_outputs)
            + "."
        )
    if output_gradients is None:
        if len(graph.outputs) != 1 or prod(graph.outputs[0].shape) != 1:
            raise RuntimeError(
                "An explicit output gradient is required for a non-scalar graph."
            )
        output = graph.outputs[0]
        if output.dtype not in _TRAINING_DTYPES:
            raise TypeError("Only floating-point graph outputs can be differentiated.")
        gradients[output.name] = builder.add_initializer(
            np.ones(output.shape, dtype=output.dtype.value), prefix="output_gradient"
        )
    else:
        for output in graph.outputs:
            if output.name not in provided:
                continue
            gradients[output.name] = _output_gradient(
                builder, output, provided[output.name]
            )
        if not gradients:
            raise ValueError("At least one output gradient is required.")
    return gradients


def _output_gradient(
    builder: BackwardGraphBuilder, output: Value, raw: npt.ArrayLike | Value
) -> Value:
    gradient = raw if isinstance(raw, Value) else np.asarray(raw)
    if gradient.shape != output.shape:
        raise ValueError(
            f"Gradient for output {output.name!r} has shape {gradient.shape}, "
            f"expected {output.shape}."
        )
    if normalize_dtype(gradient.dtype) is not output.dtype:
        raise TypeError(
            f"Gradient for output {output.name!r} has dtype {gradient.dtype}, "
            f"expected {output.dtype.value}."
        )
    if isinstance(gradient, Value):
        if gradient not in builder.graph.inputs:
            raise ValueError("A symbolic output gradient must be a graph input.")
        return gradient
    return builder.add_initializer(gradient, prefix="output_gradient")


def _propagate_gradients(
    builder: BackwardGraphBuilder,
    graph: Graph,
    gradients: dict[str, Value],
    needed_values: set[str],
) -> None:
    from firefly.ir.registry import OPERATOR_REGISTRY

    for node in reversed(graph.nodes):
        output_grads = tuple(gradients.get(output.name) for output in node.outputs)
        if not any(gradient is not None for gradient in output_grads):
            continue
        needed_inputs = tuple(
            value
            for value in node.dependencies
            if value is not None and value.name in needed_values
        )
        if not needed_inputs:
            continue
        rule = OPERATOR_REGISTRY[node.op_type].gradient_rule
        if rule is None:
            continue
        input_grads = rule(builder, node, output_grads)
        if len(input_grads) != len(node.dependencies):
            raise RuntimeError(
                f"{node.label}: gradient rule returned {len(input_grads)} inputs, "
                f"expected {len(node.dependencies)}."
            )
        for index, (value, gradient) in enumerate(
            zip(node.dependencies, input_grads, strict=True)
        ):
            if value is None or gradient is None or value.name not in needed_values:
                continue
            surrogate_quantized_gradient = (
                node.op_type == "DequantizeLinear"
                and index == 0
                and gradient.dtype in _TRAINING_DTYPES
            )
            if value.dtype not in _TRAINING_DTYPES and not surrogate_quantized_gradient:
                continue
            if gradient.shape != value.shape or (
                not surrogate_quantized_gradient and gradient.dtype is not value.dtype
            ):
                raise RuntimeError(
                    f"{node.label}: gradient for {value.name!r} has dtype "
                    f"{gradient.dtype.value} and shape {gradient.shape}, expected "
                    f"{value.dtype.value} and {value.shape}."
                )
            previous = gradients.get(value.name)
            gradients[value.name] = (
                gradient
                if previous is None
                else _op(builder, "Add", previous, gradient)
            )


def _control_flow(
    builder: BackwardGraphBuilder, node: Node, gradients: OutputGradients
) -> InputGradients:
    from firefly.ir.control_gradients import control_gradients

    return control_gradients(builder, node, gradients)


def gradient_rule(name: str) -> GradientRule | None:
    if name in {"If", "Scan", "Loop"}:
        return _control_flow
    rule = _GRADIENT_RULES.get(name)
    if rule is not None:
        return rule
    if name in _NON_DIFFERENTIABLE_OPERATORS:
        return None
    raise ValueError(f"Operator {name!r} has no gradient classification.")


def _values_reachable_from_targets(
    graph: Graph,
    targets: set[str],
) -> set[str]:
    reachable = set(targets)
    for node in graph.nodes:
        if any(
            value is not None and value.name in reachable for value in node.dependencies
        ):
            reachable.update(output.name for output in node.outputs)
    return reachable


def _coordinate_product(selectors: Sequence[Array]) -> Array:
    if not selectors:
        return np.empty((0,), dtype=np.int64)
    coordinates = np.meshgrid(*selectors, indexing="ij")
    return np.stack(coordinates, axis=-1).astype(np.int64, copy=False)


def _padded_axis_indices(
    size: int,
    before: int,
    after: int,
    mode: str,
    node: Node,
) -> Array:
    start = min(max(-before, 0), size)
    stop = max(start, size - max(-after, 0))
    values = np.arange(start, stop, dtype=np.int64)
    positive_padding = (max(before, 0), max(after, 0))
    if positive_padding == (0, 0):
        return values
    if mode == "constant":
        return np.pad(
            values,
            positive_padding,
            mode="constant",
            constant_values=-1,
        )
    if mode == "edge":
        return np.pad(values, positive_padding, mode="edge")
    if mode == "reflect":
        return np.pad(values, positive_padding, mode="reflect")
    if mode == "wrap":
        return np.pad(values, positive_padding, mode="wrap")
    raise RuntimeError(f"{node.label}: unsupported pad mode {mode!r}.")


def _one(values: tuple[Value, ...]) -> Value:
    if len(values) != 1:
        raise RuntimeError(f"Expected one gradient value, received {len(values)}.")
    return values[0]


def _op(
    builder: BackwardGraphBuilder,
    op_type: str,
    *inputs: Value | None,
    attributes: Mapping[str, AttributeValue] | None = None,
) -> Value:
    return _one(builder.add_node(op_type, *inputs, attributes=attributes))


def _input(node: Node, index: int) -> Value:
    value = node.inputs[index]
    if value is None:
        raise RuntimeError(f"{node.label}: required input {index} is absent.")
    return value


def _int_attribute(node: Node, name: str, default: int) -> int:
    value = node.attributes.get(name, default)
    if type(value) is not int:
        raise RuntimeError(f"{node.label}: attribute {name!r} must be an integer.")
    return value


def _float_attribute(node: Node, name: str, default: float) -> float:
    value = node.attributes.get(name, default)
    if type(value) is not float:
        raise RuntimeError(f"{node.label}: attribute {name!r} must be a float.")
    return value


def _tuple_attribute(
    node: Node,
    name: str,
    default: tuple[int, ...],
) -> tuple[int, ...]:
    value = node.attributes.get(name, default)
    if not isinstance(value, tuple) or any(type(item) is not int for item in value):
        raise RuntimeError(f"{node.label}: attribute {name!r} must contain integers.")
    return cast(tuple[int, ...], value)


def _string_attribute(node: Node, name: str, default: str) -> str:
    value = node.attributes.get(name, default)
    if type(value) is not str:
        raise RuntimeError(f"{node.label}: attribute {name!r} must be a string.")
    return value


def _reduce_sum(
    builder: BackwardGraphBuilder,
    value: Value,
    axes: Sequence[int],
    *,
    keepdims: bool = False,
) -> Value:
    return _op(
        builder,
        "ReduceSum",
        value,
        builder.add_initializer(np.asarray(tuple(axes), dtype=np.int64)),
        attributes={
            "keepdims": int(keepdims),
            "noop_with_empty_axes": 0,
        },
    )


def _reduce_mean(
    builder: BackwardGraphBuilder,
    value: Value,
    axes: Sequence[int],
    *,
    keepdims: bool = False,
) -> Value:
    return _op(
        builder,
        "ReduceMean",
        value,
        builder.add_initializer(np.asarray(tuple(axes), dtype=np.int64)),
        attributes={
            "keepdims": int(keepdims),
            "noop_with_empty_axes": 0,
        },
    )


def _add_optional(
    builder: BackwardGraphBuilder,
    left: Value | None,
    right: Value,
) -> Value:
    return right if left is None else _op(builder, "Add", left, right)


def _upstream(gradients: OutputGradients, index: int = 0) -> Value:
    gradient = gradients[index]
    if gradient is None:
        raise RuntimeError(f"Required output gradient {index} is absent.")
    return gradient


def _identity_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    del builder, node
    return (_upstream(gradients),)


def _abs_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    return (_op(builder, "Mul", _upstream(gradients), _op(builder, "Sign", source)),)


def _add_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    upstream = _upstream(gradients)
    return tuple(
        builder.unbroadcast(upstream, _input(node, index)) for index in range(2)
    )


def _sub_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    upstream = _upstream(gradients)
    return (
        builder.unbroadcast(upstream, _input(node, 0)),
        builder.unbroadcast(_op(builder, "Neg", upstream), _input(node, 1)),
    )


def _mul_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    left, right = _input(node, 0), _input(node, 1)
    upstream = _upstream(gradients)
    return (
        builder.unbroadcast(_op(builder, "Mul", upstream, right), left),
        builder.unbroadcast(_op(builder, "Mul", upstream, left), right),
    )


def _div_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    left, right = _input(node, 0), _input(node, 1)
    upstream = _upstream(gradients)
    left_gradient = _op(builder, "Div", upstream, right)
    right_gradient = _op(
        builder,
        "Neg",
        _op(
            builder,
            "Div",
            _op(builder, "Mul", upstream, left),
            _op(builder, "Mul", right, right),
        ),
    )
    return (
        builder.unbroadcast(left_gradient, left),
        builder.unbroadcast(right_gradient, right),
    )


def _pow_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    base, exponent = _input(node, 0), _input(node, 1)
    upstream = _upstream(gradients)
    base_gradient: Value | None = None
    exponent_gradient: Value | None = None
    if base.dtype in _TRAINING_DTYPES:
        exponent_for_gradient = builder.cast_like(exponent, base)
        exponent_minus_one = _op(
            builder,
            "Sub",
            exponent,
            builder.scalar(1.0, exponent),
        )
        base_gradient = builder.unbroadcast(
            _op(
                builder,
                "Mul",
                _op(builder, "Mul", upstream, exponent_for_gradient),
                _op(builder, "Pow", base, exponent_minus_one),
            ),
            base,
        )
    if exponent.dtype in _TRAINING_DTYPES:
        unbroadcast_gradient = builder.unbroadcast(
            _op(
                builder,
                "Mul",
                _op(builder, "Mul", upstream, node.outputs[0]),
                _op(builder, "Log", base),
            ),
            exponent,
        )
        exponent_gradient = builder.cast_like(unbroadcast_gradient, exponent)
    return base_gradient, exponent_gradient


def _cast_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    if (
        source.dtype not in _TRAINING_DTYPES
        or node.outputs[0].dtype not in _TRAINING_DTYPES
    ):
        return (None,)
    return (
        _op(
            builder,
            "Cast",
            _upstream(gradients),
            attributes={"to": _ONNX_DTYPES[source.dtype]},
        ),
    )


def _clip_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    upstream = _upstream(gradients)
    source_gradient = upstream
    minimum = node.inputs[1] if len(node.inputs) > 1 else None
    maximum = node.inputs[2] if len(node.inputs) > 2 else None
    if minimum is not None:
        source_gradient = _op(
            builder,
            "Where",
            _op(builder, "Greater", source, minimum),
            source_gradient,
            builder.zeros_like(source_gradient),
        )
    if maximum is not None:
        source_gradient = _op(
            builder,
            "Where",
            _op(builder, "Less", source, maximum),
            source_gradient,
            builder.zeros_like(source_gradient),
        )

    minimum_gradient = (
        None
        if minimum is None
        else builder.unbroadcast(
            _op(
                builder,
                "Where",
                _op(builder, "Less", source, minimum),
                upstream,
                builder.zeros_like(upstream),
            ),
            minimum,
        )
    )
    maximum_gradient = (
        None
        if maximum is None
        else builder.unbroadcast(
            _op(
                builder,
                "Where",
                _op(builder, "Greater", source, maximum),
                upstream,
                builder.zeros_like(upstream),
            ),
            maximum,
        )
    )
    return (source_gradient, minimum_gradient, maximum_gradient)[: len(node.inputs)]


def _cos_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    return (
        _op(
            builder,
            "Neg",
            _op(builder, "Mul", _upstream(gradients), _op(builder, "Sin", source)),
        ),
    )


def _erf_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    squared = _op(builder, "Mul", source, source)
    derivative = _op(
        builder,
        "Mul",
        builder.scalar(2.0 / sqrt(pi), source),
        _op(builder, "Exp", _op(builder, "Neg", squared)),
    )
    return (_op(builder, "Mul", _upstream(gradients), derivative),)


def _exp_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return (_op(builder, "Mul", _upstream(gradients), node.outputs[0]),)


def _leaky_relu_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    upstream = _upstream(gradients)
    zero = builder.scalar(0.0, source)
    alpha = builder.scalar(cast(float, node.attributes.get("alpha", 0.01)), source)
    return (
        _op(
            builder,
            "Where",
            _op(builder, "Greater", source, zero),
            upstream,
            _op(builder, "Mul", upstream, alpha),
        ),
    )


def _log_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return (_op(builder, "Div", _upstream(gradients), _input(node, 0)),)


def _neg_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    del node
    return (_op(builder, "Neg", _upstream(gradients)),)


def _reciprocal_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    output = node.outputs[0]
    return (
        _op(
            builder,
            "Neg",
            _op(
                builder,
                "Mul",
                _upstream(gradients),
                _op(builder, "Mul", output, output),
            ),
        ),
    )


def _relu_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    upstream = _upstream(gradients)
    zero = builder.scalar(0.0, source)
    return (
        _op(
            builder,
            "Where",
            _op(builder, "Greater", source, zero),
            upstream,
            builder.zeros_like(upstream),
        ),
    )


def _sigmoid_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    output = node.outputs[0]
    derivative = _op(
        builder,
        "Mul",
        output,
        _op(builder, "Sub", builder.scalar(1.0, output), output),
    )
    return (_op(builder, "Mul", _upstream(gradients), derivative),)


def _sign_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    del gradients
    return (builder.zeros_like(_input(node, 0)),)


def _sin_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return (
        _op(
            builder,
            "Mul",
            _upstream(gradients),
            _op(builder, "Cos", _input(node, 0)),
        ),
    )


def _sqrt_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    output = node.outputs[0]
    return (
        _op(
            builder,
            "Div",
            _upstream(gradients),
            _op(builder, "Mul", builder.scalar(2.0, output), output),
        ),
    )


def _tanh_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    output = node.outputs[0]
    derivative = _op(
        builder,
        "Sub",
        builder.scalar(1.0, output),
        _op(builder, "Mul", output, output),
    )
    return (_op(builder, "Mul", _upstream(gradients), derivative),)


def _where_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    condition = _input(node, 0)
    left = _input(node, 1)
    right = _input(node, 2)
    upstream = _upstream(gradients)
    zero = builder.zeros_like(upstream)
    return (
        None,
        builder.unbroadcast(
            _op(builder, "Where", condition, upstream, zero),
            left,
        ),
        builder.unbroadcast(
            _op(builder, "Where", condition, zero, upstream),
            right,
        ),
    )


def _einsum_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    from firefly.ir.einsum import parse_equation

    operands = tuple(value for value in node.inputs if value is not None)
    equation = parse_equation(
        _string_attribute(node, "equation", ""), tuple(x.shape for x in operands)
    )
    result: list[Value] = []
    for index, term in enumerate(equation.inputs):
        labels = (
            equation.output,
            *equation.inputs[:index],
            *equation.inputs[index + 1 :],
        )
        values = (_upstream(gradients), *operands[:index], *operands[index + 1 :])
        result.append(
            _einsum_operand_gradient(builder, term, operands[index], labels, values)
        )
    return tuple(result)


def _einsum_operand_gradient(
    builder: BackwardGraphBuilder,
    term: str,
    operand: Value,
    labels: tuple[str, ...],
    values: tuple[Value, ...],
) -> Value:
    # Contract all other operands. Labels reduced from this operand alone
    # disappear from the contraction and must be broadcast back afterwards.
    unique = "".join(dict.fromkeys(term))
    shape = tuple(operand.shape[term.index(label)] for label in unique)
    available = set("".join(labels))
    output = "".join(label for label in unique if label in available)
    gradient = (
        values[0]
        if labels == (output,)
        else _op(
            builder,
            "Einsum",
            *values,
            attributes={"equation": f"{','.join(labels)}->{output}"},
        )
    )
    missing = tuple(i for i, label in enumerate(unique) if label not in available)
    if missing:
        gradient = _op(builder, "Unsqueeze", gradient, builder.shape_value(missing))
    if gradient.shape != shape:
        gradient = _op(builder, "Expand", gradient, builder.shape_value(shape))
        gradient = builder.unbroadcast(
            gradient, Value(operand.name, operand.dtype, shape)
        )
    if unique == term:
        return gradient
    coordinates = np.indices(shape, dtype=np.int64)
    diagonal = np.stack([coordinates[unique.index(label)] for label in term], axis=-1)
    return _op(
        builder,
        "ScatterND",
        builder.zeros_like(operand),
        builder.add_initializer(diagonal),
        gradient,
    )


def _matmul_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    left, right = _input(node, 0), _input(node, 1)
    upstream = _upstream(gradients)
    if len(left.shape) == 1 and len(right.shape) == 1:
        return (
            _op(builder, "Mul", upstream, right),
            _op(builder, "Mul", upstream, left),
        )

    effective_left = left
    effective_right = right
    effective_upstream = upstream
    if len(left.shape) == 1:
        effective_left = _op(
            builder,
            "Unsqueeze",
            left,
            builder.add_initializer(np.asarray([0], dtype=np.int64)),
        )
        effective_upstream = _op(
            builder,
            "Unsqueeze",
            effective_upstream,
            builder.add_initializer(np.asarray([-2], dtype=np.int64)),
        )
    if len(right.shape) == 1:
        effective_right = _op(
            builder,
            "Unsqueeze",
            right,
            builder.add_initializer(np.asarray([-1], dtype=np.int64)),
        )
        effective_upstream = _op(
            builder,
            "Unsqueeze",
            effective_upstream,
            builder.add_initializer(np.asarray([-1], dtype=np.int64)),
        )

    left_gradient = _op(
        builder,
        "MatMul",
        effective_upstream,
        builder.transpose_last_two(effective_right),
    )
    right_gradient = _op(
        builder,
        "MatMul",
        builder.transpose_last_two(effective_left),
        effective_upstream,
    )
    if len(left.shape) == 1:
        left_gradient = _op(
            builder,
            "Squeeze",
            left_gradient,
            builder.add_initializer(np.asarray([-2], dtype=np.int64)),
        )
    if len(right.shape) == 1:
        right_gradient = _op(
            builder,
            "Squeeze",
            right_gradient,
            builder.add_initializer(np.asarray([-1], dtype=np.int64)),
        )
    return (
        builder.unbroadcast(left_gradient, left),
        builder.unbroadcast(right_gradient, right),
    )


def _gemm_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    left, right = _input(node, 0), _input(node, 1)
    upstream = _upstream(gradients)
    transpose_left = _int_attribute(node, "transA", 0) == 1
    transpose_right = _int_attribute(node, "transB", 0) == 1
    effective_left = builder.transpose_last_two(left) if transpose_left else left
    effective_right = builder.transpose_last_two(right) if transpose_right else right
    alpha = builder.scalar(cast(float, node.attributes.get("alpha", 1.0)), upstream)

    left_gradient = _op(
        builder,
        "Mul",
        alpha,
        _op(
            builder,
            "MatMul",
            upstream,
            builder.transpose_last_two(effective_right),
        ),
    )
    right_gradient = _op(
        builder,
        "Mul",
        alpha,
        _op(
            builder,
            "MatMul",
            builder.transpose_last_two(effective_left),
            upstream,
        ),
    )
    if transpose_left:
        left_gradient = builder.transpose_last_two(left_gradient)
    if transpose_right:
        right_gradient = builder.transpose_last_two(right_gradient)

    bias_gradient: Value | None = None
    if len(node.inputs) > 2 and node.inputs[2] is not None:
        bias = _input(node, 2)
        beta = builder.scalar(
            cast(float, node.attributes.get("beta", 1.0)),
            upstream,
        )
        bias_gradient = builder.unbroadcast(
            _op(builder, "Mul", upstream, beta),
            bias,
        )
    return (left_gradient, right_gradient, bias_gradient)[: len(node.inputs)]


def _conv_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    weight = _input(node, 1)
    upstream = _upstream(gradients)
    kernel, dilations, strides, pads, group = _conv_parameters(
        node,
        source,
        weight,
        node.outputs[0],
        transposed=False,
    )
    output_padding = tuple(
        source.shape[axis + 2]
        - (
            strides[axis] * (upstream.shape[axis + 2] - 1)
            + dilations[axis] * (kernel[axis] - 1)
            + 1
            - pads[axis]
            - pads[axis + len(kernel)]
        )
        for axis in range(len(kernel))
    )
    source_gradient_attributes = _convolution_attributes(
        kernel,
        dilations,
        strides,
        pads,
        group,
    )
    if any(output_padding):
        source_gradient_attributes["output_padding"] = output_padding
    source_gradient = _op(
        builder,
        "ConvTranspose",
        upstream,
        weight,
        attributes=source_gradient_attributes,
    )
    weight_gradient = _conv_weight_gradient(
        builder,
        source,
        upstream,
        weight,
        kernel,
        dilations,
        strides,
        pads,
        group,
    )
    bias_gradient = (
        _conv_bias_gradient(builder, upstream, _input(node, 2))
        if len(node.inputs) > 2 and node.inputs[2] is not None
        else None
    )
    return (source_gradient, weight_gradient, bias_gradient)[: len(node.inputs)]


def _conv_transpose_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    weight = _input(node, 1)
    upstream = _upstream(gradients)
    kernel, dilations, strides, pads, group = _conv_parameters(
        node,
        source,
        weight,
        node.outputs[0],
        transposed=True,
    )
    source_gradient = _op(
        builder,
        "Conv",
        upstream,
        weight,
        attributes=_convolution_attributes(
            kernel,
            dilations,
            strides,
            pads,
            group,
        ),
    )
    weight_gradient = _conv_weight_gradient(
        builder,
        upstream,
        source,
        weight,
        kernel,
        dilations,
        strides,
        pads,
        group,
    )
    bias_gradient = (
        _conv_bias_gradient(builder, upstream, _input(node, 2))
        if len(node.inputs) > 2 and node.inputs[2] is not None
        else None
    )
    return (source_gradient, weight_gradient, bias_gradient)[: len(node.inputs)]


def _conv_parameters(
    node: Node,
    source: Value,
    weight: Value,
    output: Value,
    *,
    transposed: bool,
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    int,
]:
    spatial_rank = len(source.shape) - 2
    kernel = _tuple_attribute(node, "kernel_shape", weight.shape[2:])
    dilations = _tuple_attribute(node, "dilations", (1,) * spatial_rank)
    strides = _tuple_attribute(node, "strides", (1,) * spatial_rank)
    pads = (
        _transposed_convolution_pads(
            node,
            source.shape[2:],
            output.shape[2:],
            kernel,
            dilations,
            strides,
        )
        if transposed
        else _forward_convolution_pads(
            node,
            source.shape[2:],
            output.shape[2:],
            kernel,
            dilations,
            strides,
        )
    )
    return kernel, dilations, strides, pads, _int_attribute(node, "group", 1)


def _forward_convolution_pads(
    node: Node,
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    kernel: Sequence[int],
    dilations: Sequence[int],
    strides: Sequence[int],
) -> tuple[int, ...]:
    spatial_rank = len(input_shape)
    auto_pad = _string_attribute(node, "auto_pad", "NOTSET")
    if auto_pad == "NOTSET":
        return _tuple_attribute(node, "pads", (0,) * (2 * spatial_rank))
    if auto_pad == "VALID":
        return (0,) * (2 * spatial_rank)
    totals = tuple(
        max(
            (output_shape[axis] - 1) * strides[axis]
            + dilations[axis] * (kernel[axis] - 1)
            + 1
            - input_shape[axis],
            0,
        )
        for axis in range(spatial_rank)
    )
    if auto_pad == "SAME_UPPER":
        heads = tuple(total // 2 for total in totals)
    else:
        heads = tuple(total - total // 2 for total in totals)
    return (*heads, *(total - head for total, head in zip(totals, heads, strict=True)))


def _transposed_convolution_pads(
    node: Node,
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    kernel: Sequence[int],
    dilations: Sequence[int],
    strides: Sequence[int],
) -> tuple[int, ...]:
    spatial_rank = len(input_shape)
    auto_pad = _string_attribute(node, "auto_pad", "NOTSET")
    if "output_shape" not in node.attributes and auto_pad not in (
        "SAME_UPPER",
        "SAME_LOWER",
    ):
        if auto_pad == "VALID":
            return (0,) * (2 * spatial_rank)
        return _tuple_attribute(node, "pads", (0,) * (2 * spatial_rank))
    output_padding = _tuple_attribute(
        node,
        "output_padding",
        (0,) * spatial_rank,
    )
    totals = tuple(
        strides[axis] * (input_shape[axis] - 1)
        + output_padding[axis]
        + dilations[axis] * (kernel[axis] - 1)
        + 1
        - output_shape[axis]
        for axis in range(spatial_rank)
    )
    if auto_pad == "SAME_UPPER":
        heads = tuple(total // 2 for total in totals)
    else:
        heads = tuple(total - total // 2 for total in totals)
    return (*heads, *(total - head for total, head in zip(totals, heads, strict=True)))


def _convolution_attributes(
    kernel: Sequence[int],
    dilations: Sequence[int],
    strides: Sequence[int],
    pads: Sequence[int],
    group: int,
) -> dict[str, AttributeValue]:
    return {
        "auto_pad": "NOTSET",
        "dilations": tuple(dilations),
        "group": group,
        "kernel_shape": tuple(kernel),
        "pads": tuple(pads),
        "strides": tuple(strides),
    }


def _conv_weight_gradient(
    builder: BackwardGraphBuilder,
    source: Value,
    upstream: Value,
    weight: Value,
    kernel: Sequence[int],
    dilations: Sequence[int],
    strides: Sequence[int],
    pads: Sequence[int],
    group: int,
) -> Value:
    if not prod(source.shape) or not prod(upstream.shape):
        return builder.zeros_like(weight)

    # In the weight gradient the reduction is over the batch and output
    # positions. Swap batch and channels, and exchange stride and dilation.
    batch, channels, *spatial = source.shape
    perm = (1, 0, *range(2, len(source.shape)))
    if group == 1:
        data = _op(builder, "Transpose", source, attributes={"perm": perm})
    else:
        # Keep each group's batch contiguous in the convolution's channel axis.
        split = _op(
            builder,
            "Reshape",
            source,
            builder.shape_value((batch, group, channels // group, *spatial)),
        )
        grouped = _op(
            builder,
            "Transpose",
            split,
            attributes={"perm": (2, 1, 0, *range(3, len(split.shape)))},
        )
        data = _op(
            builder,
            "Reshape",
            grouped,
            builder.shape_value((channels // group, group * batch, *spatial)),
        )

    filters = _op(builder, "Transpose", upstream, attributes={"perm": perm})
    gradient = _op(
        builder,
        "Conv",
        data,
        filters,
        attributes=_convolution_attributes(
            upstream.shape[2:], strides, dilations, pads, group
        ),
    )
    # A non-divisible forward stride leaves trailing positions outside the kernel.
    if gradient.shape[2:] != tuple(kernel):
        gradient = _op(
            builder,
            "Slice",
            gradient,
            builder.shape_value((0,) * len(kernel)),
            builder.shape_value(kernel),
            builder.shape_value(range(2, len(weight.shape))),
        )
    return _op(builder, "Transpose", gradient, attributes={"perm": perm})


def _conv_bias_gradient(
    builder: BackwardGraphBuilder,
    upstream: Value,
    bias: Value,
) -> Value:
    reduced = _reduce_sum(
        builder,
        upstream,
        (0, *range(2, len(upstream.shape))),
    )
    return builder.cast_like(reduced, bias)


def _average_pool_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    upstream = _upstream(gradients)
    spatial_rank = len(source.shape) - 2
    kernel = _tuple_attribute(node, "kernel_shape", ())
    dilations = _tuple_attribute(node, "dilations", (1,) * spatial_rank)
    strides = _tuple_attribute(node, "strides", (1,) * spatial_rank)
    pads = _forward_convolution_pads(
        node,
        source.shape[2:],
        upstream.shape[2:],
        kernel,
        dilations,
        strides,
    )
    if 0 in source.shape or 0 in upstream.shape:
        return (builder.zeros_like(source),)
    if (
        strides == kernel
        and dilations == (1,) * spatial_rank
        and not any(pads)
        and not _int_attribute(node, "ceil_mode", 0)
    ):
        # Each upstream value supplies one disjoint block of input gradients.
        blocks = tuple(zip(upstream.shape[2:], kernel, strict=True))
        tiled = tuple(dim for pair in blocks for dim in pair)
        covered = (*source.shape[:2], *(n * width for n, width in blocks))
        axes = tuple(range(3, 2 * spatial_rank + 2, 2))
        scaled = _op(builder, "Div", upstream, builder.scalar(prod(kernel), source))
        separated = _op(builder, "Unsqueeze", scaled, builder.shape_value(axes))
        expanded = _op(
            builder,
            "Expand",
            separated,
            builder.shape_value((*source.shape[:2], *tiled)),
        )
        result = _op(builder, "Reshape", expanded, builder.shape_value(covered))
        if covered != source.shape:
            tail = tuple(
                n - used for n, used in zip(source.shape, covered, strict=True)
            )
            result = _op(
                builder, "Pad", result, builder.shape_value((0,) * len(tail) + tail)
            )
        return (result,)

    routing = _average_pool_routing(
        source.shape[2:],
        upstream.shape[2:],
        kernel,
        dilations,
        strides,
        pads,
        count_include_pad=bool(_int_attribute(node, "count_include_pad", 0)),
        dtype=np.dtype(source.dtype.value),
    )
    flattened = _op(
        builder,
        "Reshape",
        upstream,
        builder.shape_value(
            (source.shape[0] * source.shape[1], prod(upstream.shape[2:]))
        ),
    )
    source_gradient = _op(
        builder,
        "Reshape",
        _op(
            builder,
            "MatMul",
            flattened,
            builder.add_initializer(routing),
        ),
        builder.shape_value(source.shape),
    )
    return (source_gradient,)


def _average_pool_routing(
    input_shape: Sequence[int],
    output_shape: Sequence[int],
    kernel: Sequence[int],
    dilations: Sequence[int],
    strides: Sequence[int],
    pads: Sequence[int],
    *,
    count_include_pad: bool,
    dtype: np.dtype[np.generic],
) -> Array:
    routing = np.zeros(
        (prod(output_shape), prod(input_shape)),
        dtype=dtype,
    )
    spatial_rank = len(input_shape)
    for output_index in np.ndindex(tuple(output_shape)):
        selected: list[tuple[int, ...]] = []
        count = 0
        for kernel_index in np.ndindex(tuple(kernel)):
            input_index = tuple(
                output_index[axis] * strides[axis]
                - pads[axis]
                + kernel_index[axis] * dilations[axis]
                for axis in range(spatial_rank)
            )
            if all(
                0 <= input_index[axis] < input_shape[axis]
                for axis in range(spatial_rank)
            ):
                selected.append(input_index)
                count += 1
            elif count_include_pad and all(
                -pads[axis]
                <= input_index[axis]
                < input_shape[axis] + pads[axis + spatial_rank]
                for axis in range(spatial_rank)
            ):
                count += 1
        output_flat = np.ravel_multi_index(output_index, tuple(output_shape))
        for input_index in selected:
            input_flat = np.ravel_multi_index(input_index, tuple(input_shape))
            routing[output_flat, input_flat] += 1 / count
    return routing


def _global_average_pool_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    upstream = _upstream(gradients)
    expanded = _op(builder, "Expand", upstream, builder.shape_value(source.shape))
    return (
        _op(
            builder,
            "Div",
            expanded,
            builder.scalar(float(prod(source.shape[2:])), source),
        ),
    )


def _max_pool_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    upstream = _upstream(gradients)
    if len(node.outputs) > 1:
        indices = node.outputs[1]
    else:
        _, indices = builder.add_node(
            "MaxPool",
            source,
            attributes=node.attributes,
            output_count=2,
        )
    depth = builder.add_initializer(np.asarray(prod(source.shape), dtype=np.int64))
    values = builder.add_initializer(
        np.asarray([0, 1], dtype=np.dtype(source.dtype.value))
    )
    routing = _op(
        builder,
        "OneHot",
        indices,
        depth,
        values,
        attributes={"axis": -1},
    )
    valid = _op(
        builder,
        "Greater",
        indices,
        builder.scalar(-1, indices),
    )
    valid_float = _op(
        builder,
        "Cast",
        valid,
        attributes={"to": _ONNX_DTYPES[source.dtype]},
    )
    expanded_valid = _op(
        builder,
        "Unsqueeze",
        valid_float,
        builder.add_initializer(np.asarray([-1], dtype=np.int64)),
    )
    expanded_upstream = _op(
        builder,
        "Unsqueeze",
        upstream,
        builder.add_initializer(np.asarray([-1], dtype=np.int64)),
    )
    emitted_order = _reduce_sum(
        builder,
        _op(
            builder,
            "Mul",
            _op(builder, "Mul", routing, expanded_valid),
            expanded_upstream,
        ),
        tuple(range(len(upstream.shape))),
    )
    mapping = _max_pool_storage_mapping(source.shape, node)
    reordered = _op(
        builder,
        "Gather",
        emitted_order,
        builder.add_initializer(mapping),
        attributes={"axis": 0},
    )
    return (
        _op(
            builder,
            "Reshape",
            reordered,
            builder.shape_value(source.shape),
        ),
    )


def _max_pool_storage_mapping(source_shape: Sequence[int], node: Node) -> Array:
    if _int_attribute(node, "storage_order", 0) == 0:
        return np.arange(prod(source_shape), dtype=np.int64)
    spatial_shape = tuple(source_shape[2:])
    mapping = np.empty(prod(source_shape), dtype=np.int64)
    for flat_index, index in enumerate(np.ndindex(tuple(source_shape))):
        batch, channel, *spatial_index = index
        base = (batch * source_shape[1] + channel) * prod(spatial_shape)
        mapping[flat_index] = base + np.ravel_multi_index(
            tuple(spatial_index),
            spatial_shape,
            order="F",
        )
    return mapping


def _max_unpool_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    indices = _input(node, 1)
    upstream = _upstream(gradients)
    inferred_shape = _max_unpool_inferred_shape(source.shape, node)
    target_indices, valid = _max_unpool_target_mapping(
        inferred_shape,
        upstream.shape,
    )
    mapped = _op(
        builder,
        "Gather",
        builder.add_initializer(target_indices),
        indices,
        attributes={"axis": 0},
    )
    selected = _op(
        builder,
        "Gather",
        _op(
            builder,
            "Reshape",
            upstream,
            builder.shape_value((prod(upstream.shape),)),
        ),
        mapped,
        attributes={"axis": 0},
    )
    selected_valid = _op(
        builder,
        "Gather",
        builder.add_initializer(valid),
        indices,
        attributes={"axis": 0},
    )
    mask = _op(
        builder,
        "Cast",
        selected_valid,
        attributes={"to": _ONNX_DTYPES[source.dtype]},
    )
    return (
        _op(
            builder,
            "Reshape",
            _op(builder, "Mul", selected, mask),
            builder.shape_value(source.shape),
        ),
        None,
        None,
    )[: len(node.inputs)]


def _max_unpool_inferred_shape(
    source_shape: Sequence[int],
    node: Node,
) -> tuple[int, ...]:
    spatial_rank = len(source_shape) - 2
    kernel = _tuple_attribute(node, "kernel_shape", ())
    strides = _tuple_attribute(node, "strides", (1,) * spatial_rank)
    pads = _tuple_attribute(node, "pads", (0,) * (2 * spatial_rank))
    return (
        *source_shape[:2],
        *(
            strides[axis] * (source_shape[axis + 2] - 1)
            + kernel[axis]
            - pads[axis]
            - pads[axis + spatial_rank]
            for axis in range(spatial_rank)
        ),
    )


def _max_unpool_target_mapping(
    inferred_shape: Sequence[int],
    output_shape: Sequence[int],
) -> tuple[Array, Array]:
    target_indices = np.zeros(prod(inferred_shape), dtype=np.int64)
    valid = np.zeros(prod(inferred_shape), dtype=np.bool_)
    overlap = tuple(
        min(inferred, output)
        for inferred, output in zip(inferred_shape, output_shape, strict=True)
    )
    for index in np.ndindex(tuple(overlap)):
        inferred_flat = np.ravel_multi_index(index, tuple(inferred_shape))
        target_indices[inferred_flat] = np.ravel_multi_index(
            index,
            tuple(output_shape),
        )
        valid[inferred_flat] = True
    return target_indices, valid


def _batch_normalization_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    scale = _input(node, 1)
    bias = _input(node, 2)
    input_mean = _input(node, 3)
    input_variance = _input(node, 4)
    axes = _batch_normalization_axes(source)
    count = prod(source.shape[axis] for axis in axes)
    training = bool(_int_attribute(node, "training_mode", 0))
    epsilon = _float_attribute(node, "epsilon", 1e-5)

    if training:
        mean = _channel_reduce_mean(builder, source, source)
        centered = _op(
            builder,
            "Sub",
            source,
            _channel_broadcast(builder, mean, source),
        )
        variance = _channel_reduce_mean(
            builder,
            _op(builder, "Mul", centered, centered),
            source,
        )
    else:
        mean = builder.cast_like(input_mean, source)
        variance = builder.cast_like(input_variance, source)
        centered = _op(
            builder,
            "Sub",
            source,
            _channel_broadcast(builder, mean, source),
        )

    inverse_standard_deviation = _op(
        builder,
        "Reciprocal",
        _op(
            builder,
            "Sqrt",
            _op(
                builder,
                "Add",
                variance,
                builder.scalar(epsilon, variance),
            ),
        ),
    )
    normalized = _op(
        builder,
        "Mul",
        centered,
        _channel_broadcast(builder, inverse_standard_deviation, source),
    )

    source_gradient: Value | None = None
    scale_gradient: Value | None = None
    bias_gradient: Value | None = None
    mean_gradient: Value | None = None
    variance_gradient: Value | None = None
    output_gradient = gradients[0]
    if output_gradient is not None:
        (
            source_gradient,
            scale_gradient,
            bias_gradient,
            mean_gradient,
            variance_gradient,
        ) = _batch_output_gradients(
            builder,
            source,
            scale,
            bias,
            input_mean,
            input_variance,
            output_gradient,
            centered,
            normalized,
            inverse_standard_deviation,
            count,
            training=training,
        )

    if training:
        source_gradient, mean_gradient, variance_gradient = (
            _batch_running_output_gradients(
                builder,
                node,
                gradients,
                source,
                input_mean,
                input_variance,
                centered,
                count,
                source_gradient,
                mean_gradient,
                variance_gradient,
            )
        )
    return (
        source_gradient,
        scale_gradient,
        bias_gradient,
        mean_gradient,
        variance_gradient,
    )


def _batch_output_gradients(
    builder: BackwardGraphBuilder,
    source: Value,
    scale: Value,
    bias: Value,
    input_mean: Value,
    input_variance: Value,
    upstream: Value,
    centered: Value,
    normalized: Value,
    inverse_standard_deviation: Value,
    count: int,
    *,
    training: bool,
) -> tuple[Value, Value, Value, Value | None, Value | None]:
    scale_source = builder.cast_like(scale, source)
    scale_broadcast = _channel_broadcast(builder, scale_source, source)
    scale_gradient = builder.cast_like(
        _channel_reduce_sum(
            builder,
            _op(builder, "Mul", upstream, normalized),
            source,
        ),
        scale,
    )
    bias_gradient = builder.cast_like(
        _channel_reduce_sum(builder, upstream, source),
        bias,
    )
    if training:
        scaled_upstream = _op(builder, "Mul", upstream, scale_broadcast)
        summed = _channel_broadcast(
            builder,
            _channel_reduce_sum(builder, scaled_upstream, source),
            source,
        )
        projected = _channel_broadcast(
            builder,
            _channel_reduce_sum(
                builder,
                _op(builder, "Mul", scaled_upstream, normalized),
                source,
            ),
            source,
        )
        numerator = _op(
            builder,
            "Sub",
            _op(
                builder,
                "Sub",
                _op(
                    builder,
                    "Mul",
                    scaled_upstream,
                    builder.scalar(float(count), source),
                ),
                summed,
            ),
            _op(builder, "Mul", normalized, projected),
        )
        source_gradient = _op(
            builder,
            "Mul",
            numerator,
            _channel_broadcast(
                builder,
                _op(
                    builder,
                    "Div",
                    inverse_standard_deviation,
                    builder.scalar(float(count), source),
                ),
                source,
            ),
        )
        return source_gradient, scale_gradient, bias_gradient, None, None

    source_gradient = _op(
        builder,
        "Mul",
        upstream,
        _op(
            builder,
            "Mul",
            scale_broadcast,
            _channel_broadcast(
                builder,
                inverse_standard_deviation,
                source,
            ),
        ),
    )
    mean_gradient = builder.cast_like(
        _channel_reduce_sum(
            builder,
            _op(builder, "Neg", source_gradient),
            source,
        ),
        input_mean,
    )
    variance_gradient_source = _channel_reduce_sum(
        builder,
        _op(
            builder,
            "Mul",
            _op(builder, "Mul", upstream, scale_broadcast),
            centered,
        ),
        source,
    )
    inverse_cubed = _op(
        builder,
        "Pow",
        inverse_standard_deviation,
        builder.scalar(3.0, inverse_standard_deviation),
    )
    variance_gradient = builder.cast_like(
        _op(
            builder,
            "Mul",
            variance_gradient_source,
            _op(
                builder,
                "Mul",
                builder.scalar(-0.5, inverse_cubed),
                inverse_cubed,
            ),
        ),
        input_variance,
    )
    return (
        source_gradient,
        scale_gradient,
        bias_gradient,
        mean_gradient,
        variance_gradient,
    )


def _batch_running_output_gradients(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
    source: Value,
    input_mean: Value,
    input_variance: Value,
    centered: Value,
    count: int,
    source_gradient: Value | None,
    mean_gradient: Value | None,
    variance_gradient: Value | None,
) -> tuple[Value | None, Value | None, Value | None]:
    momentum = _float_attribute(node, "momentum", 0.9)
    running_mean_gradient = gradients[1] if len(gradients) > 1 else None
    if running_mean_gradient is not None:
        mean_gradient = _add_optional(
            builder,
            mean_gradient,
            _op(
                builder,
                "Mul",
                running_mean_gradient,
                builder.scalar(momentum, input_mean),
            ),
        )
        mean_source = builder.cast_like(running_mean_gradient, source)
        mean_source = _channel_broadcast(builder, mean_source, source)
        source_gradient = _add_optional(
            builder,
            source_gradient,
            _op(
                builder,
                "Mul",
                mean_source,
                builder.scalar((1 - momentum) / count, source),
            ),
        )

    running_variance_gradient = gradients[2] if len(gradients) > 2 else None
    if running_variance_gradient is not None:
        variance_gradient = _add_optional(
            builder,
            variance_gradient,
            _op(
                builder,
                "Mul",
                running_variance_gradient,
                builder.scalar(momentum, input_variance),
            ),
        )
        variance_source = builder.cast_like(running_variance_gradient, source)
        variance_source = _channel_broadcast(builder, variance_source, source)
        source_gradient = _add_optional(
            builder,
            source_gradient,
            _op(
                builder,
                "Mul",
                _op(builder, "Mul", centered, variance_source),
                builder.scalar(2 * (1 - momentum) / count, source),
            ),
        )
    return source_gradient, mean_gradient, variance_gradient


def _batch_normalization_axes(source: Value) -> tuple[int, ...]:
    return (0,) if len(source.shape) == 1 else (0, *range(2, len(source.shape)))


def _channel_reduce_sum(
    builder: BackwardGraphBuilder,
    value: Value,
    source: Value,
) -> Value:
    axes = _batch_normalization_axes(source)
    return _reduce_sum(
        builder,
        value,
        axes,
        keepdims=len(source.shape) == 1,
    )


def _channel_reduce_mean(
    builder: BackwardGraphBuilder,
    value: Value,
    source: Value,
) -> Value:
    axes = _batch_normalization_axes(source)
    return _reduce_mean(
        builder,
        value,
        axes,
        keepdims=len(source.shape) == 1,
    )


def _channel_broadcast(
    builder: BackwardGraphBuilder,
    value: Value,
    source: Value,
) -> Value:
    shape = (
        (1,)
        if len(source.shape) == 1
        else (1, source.shape[1], *((1,) * (len(source.shape) - 2)))
    )
    reshaped = (
        value
        if value.shape == shape
        else _op(builder, "Reshape", value, builder.shape_value(shape))
    )
    return (
        reshaped
        if reshaped.shape == source.shape
        else _op(builder, "Expand", reshaped, builder.shape_value(source.shape))
    )


def _dropout_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    upstream = _upstream(gradients)
    training = node.inputs[2] if len(node.inputs) > 2 else None
    if training is None:
        return (upstream, *(None for _ in node.inputs[1:]))

    mask = builder.expose_output(node, 1)
    float_mask = _op(
        builder,
        "Cast",
        mask,
        attributes={"to": _ONNX_DTYPES[upstream.dtype]},
    )
    one = builder.scalar(1.0, upstream)
    ratio = node.inputs[1] if len(node.inputs) > 1 else None
    training_scale = (
        builder.scalar(2.0, upstream)
        if ratio is None
        else builder.cast_like(
            _op(
                builder,
                "Div",
                builder.scalar(1.0, ratio),
                _op(
                    builder,
                    "Sub",
                    builder.scalar(1.0, ratio),
                    ratio,
                ),
            ),
            upstream,
        )
    )
    scale = _op(
        builder,
        "Where",
        training,
        training_scale,
        one,
    )
    source_gradient = _op(
        builder,
        "Mul",
        _op(builder, "Mul", upstream, float_mask),
        scale,
    )
    return (source_gradient, *(None for _ in node.inputs[1:]))


def _layer_normalization_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    scale = _input(node, 1)
    axis = _int_attribute(node, "axis", -1) % len(source.shape)
    axes = tuple(range(axis, len(source.shape)))
    count = prod(source.shape[index] for index in axes)
    if len(node.outputs) == 3:
        mean, inverse_standard_deviation = node.outputs[1:]
    else:
        _, mean, inverse_standard_deviation = builder.add_node(
            "LayerNormalization",
            *node.inputs,
            attributes=node.attributes,
            output_count=3,
        )
    mean_source = builder.cast_like(mean, source)
    inverse_source = builder.cast_like(inverse_standard_deviation, source)
    centered = _op(builder, "Sub", source, mean_source)
    normalized = _op(builder, "Mul", centered, inverse_source)

    source_gradient: Value | None = None
    scale_gradient: Value | None = None
    bias_gradient: Value | None = None
    output_gradient = gradients[0]
    if output_gradient is not None:
        scaled = _op(builder, "Mul", output_gradient, scale)
        summed = _reduce_sum(builder, scaled, axes, keepdims=True)
        projected = _reduce_sum(
            builder,
            _op(builder, "Mul", scaled, normalized),
            axes,
            keepdims=True,
        )
        numerator = _op(
            builder,
            "Sub",
            _op(
                builder,
                "Sub",
                _op(
                    builder,
                    "Mul",
                    scaled,
                    builder.scalar(float(count), source),
                ),
                summed,
            ),
            _op(builder, "Mul", normalized, projected),
        )
        source_gradient = _op(
            builder,
            "Mul",
            numerator,
            _op(
                builder,
                "Div",
                inverse_source,
                builder.scalar(float(count), source),
            ),
        )
        scale_gradient = builder.unbroadcast(
            _op(builder, "Mul", output_gradient, normalized),
            scale,
        )
        if len(node.inputs) > 2 and node.inputs[2] is not None:
            bias = _input(node, 2)
            bias_gradient = builder.unbroadcast(output_gradient, bias)

    mean_output_gradient = gradients[1] if len(gradients) > 1 else None
    if mean_output_gradient is not None:
        source_gradient = _add_optional(
            builder,
            source_gradient,
            _op(
                builder,
                "Div",
                _op(
                    builder,
                    "Expand",
                    builder.cast_like(mean_output_gradient, source),
                    builder.shape_value(source.shape),
                ),
                builder.scalar(float(count), source),
            ),
        )
    inverse_output_gradient = gradients[2] if len(gradients) > 2 else None
    if inverse_output_gradient is not None:
        inverse_cubed = _op(
            builder,
            "Pow",
            inverse_source,
            builder.scalar(3.0, source),
        )
        contribution = _op(
            builder,
            "Mul",
            centered,
            _op(
                builder,
                "Mul",
                _op(
                    builder,
                    "Neg",
                    builder.cast_like(inverse_output_gradient, source),
                ),
                _op(
                    builder,
                    "Div",
                    inverse_cubed,
                    builder.scalar(float(count), source),
                ),
            ),
        )
        source_gradient = _add_optional(builder, source_gradient, contribution)
    return (
        source_gradient,
        scale_gradient,
        bias_gradient,
    )[: len(node.inputs)]


def _reduce_sum_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return (
        builder.expand_reduction_gradient(_upstream(gradients), node),
        None,
    )[: len(node.inputs)]


def _reduce_mean_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    if 0 in source.shape:
        return (builder.zeros_like(source), None)[: len(node.inputs)]
    count = prod(source.shape) // prod(node.outputs[0].shape)
    scaled = _op(builder, "Div", _upstream(gradients), builder.scalar(count, source))
    expanded = builder.expand_reduction_gradient(scaled, node)
    return (expanded, None)[: len(node.inputs)]


def _reduce_log_sum_exp_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    expanded_gradient = builder.expand_reduction_gradient(
        _upstream(gradients),
        node,
    )
    expanded_output = builder.expand_reduction_gradient(node.outputs[0], node)
    derivative = _op(
        builder,
        "Exp",
        _op(builder, "Sub", source, expanded_output),
    )
    return (
        _op(builder, "Mul", expanded_gradient, derivative),
        None,
    )[: len(node.inputs)]


def _reduce_max_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    axes = builder.reduction_axes(node)
    if not axes and _int_attribute(node, "noop_with_empty_axes", 0) == 1:
        return (_upstream(gradients), None)[: len(node.inputs)]
    expanded_output = builder.expand_reduction_gradient(node.outputs[0], node)
    mask = _op(builder, "Equal", source, expanded_output)
    float_mask = _op(
        builder,
        "Cast",
        mask,
        attributes={"to": _ONNX_DTYPES[source.dtype]},
    )
    axes_value = builder.add_initializer(np.asarray(axes, dtype=np.int64))
    count = _op(
        builder,
        "ReduceSum",
        float_mask,
        axes_value,
        attributes={"keepdims": 1, "noop_with_empty_axes": 0},
    )
    expanded_gradient = builder.expand_reduction_gradient(
        _upstream(gradients),
        node,
    )
    source_gradient = _op(
        builder,
        "Div",
        _op(builder, "Mul", expanded_gradient, float_mask),
        count,
    )
    return (source_gradient, None)[: len(node.inputs)]


def _softmax_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    upstream = _upstream(gradients)
    output = node.outputs[0]
    axis = cast(int, node.attributes.get("axis", -1))
    product = _op(builder, "Mul", upstream, output)
    summed = _op(
        builder,
        "ReduceSum",
        product,
        builder.add_initializer(np.asarray([axis], dtype=np.int64)),
        attributes={"keepdims": 1, "noop_with_empty_axes": 0},
    )
    return (_op(builder, "Mul", output, _op(builder, "Sub", upstream, summed)),)


def _log_softmax_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    axis = cast(int, node.attributes.get("axis", -1))
    return (
        _log_softmax_input_gradient(
            builder,
            _upstream(gradients),
            node.outputs[0],
            axis,
        ),
    )


def _log_softmax_input_gradient(
    builder: BackwardGraphBuilder,
    upstream: Value,
    output: Value,
    axis: int,
) -> Value:
    summed = _op(
        builder,
        "ReduceSum",
        upstream,
        builder.add_initializer(np.asarray([axis], dtype=np.int64)),
        attributes={"keepdims": 1, "noop_with_empty_axes": 0},
    )
    return _op(
        builder,
        "Sub",
        upstream,
        _op(builder, "Mul", _op(builder, "Exp", output), summed),
    )


def _softmax_cross_entropy_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    score_gradient: Value | None = None
    weight_gradient: Value | None = None
    loss_gradient = gradients[0]
    if loss_gradient is not None:
        score_gradient, weight_gradient = _cross_entropy_gradients(
            builder,
            node,
            loss_gradient,
        )

    log_probability_gradient = gradients[1] if len(gradients) > 1 else None
    if log_probability_gradient is not None:
        contribution = _log_softmax_input_gradient(
            builder,
            log_probability_gradient,
            node.outputs[1],
            1,
        )
        score_gradient = (
            contribution
            if score_gradient is None
            else _op(builder, "Add", score_gradient, contribution)
        )

    if score_gradient is None:
        raise RuntimeError(
            f"{node.label}: no differentiable output gradient is present."
        )
    return (score_gradient, None, weight_gradient)[: len(node.inputs)]


def _cross_entropy_gradients(
    builder: BackwardGraphBuilder,
    node: Node,
    upstream: Value,
) -> tuple[Value, Value | None]:
    scores = _input(node, 0)
    labels = _input(node, 1)
    safe_labels = labels
    ignored: Value | None = None
    ignore_index = node.attributes.get("ignore_index")
    if type(ignore_index) is int:
        ignored = _op(
            builder,
            "Equal",
            labels,
            builder.scalar(ignore_index, labels),
        )
        safe_labels = _op(
            builder,
            "Where",
            ignored,
            builder.scalar(0, labels),
            labels,
        )

    depth = builder.add_initializer(
        np.asarray(scores.shape[1], dtype=np.int64),
    )
    values = builder.add_initializer(
        np.asarray([0, 1], dtype=np.dtype(scores.dtype.value)),
    )
    targets = _op(
        builder,
        "OneHot",
        safe_labels,
        depth,
        values,
        attributes={"axis": 1},
    )
    if ignored is not None:
        expanded_ignored = _op(
            builder,
            "Unsqueeze",
            ignored,
            builder.add_initializer(np.asarray([1], dtype=np.int64)),
        )
        targets = _op(
            builder,
            "Where",
            expanded_ignored,
            builder.zeros_like(targets),
            targets,
        )

    score_gradient = _op(
        builder,
        "Sub",
        _op(builder, "Softmax", scores, attributes={"axis": 1}),
        targets,
    )
    weights = node.inputs[2] if len(node.inputs) > 2 else None
    position_weight: Value | None = None
    if weights is not None:
        position_weight = _op(
            builder,
            "Gather",
            weights,
            safe_labels,
            attributes={"axis": 0},
        )
        if ignored is not None:
            position_weight = _op(
                builder,
                "Where",
                ignored,
                builder.zeros_like(position_weight),
                position_weight,
            )
    elif ignored is not None:
        position_weight = _op(
            builder,
            "Cast",
            _op(builder, "Not", ignored),
            attributes={"to": _ONNX_DTYPES[scores.dtype]},
        )

    if position_weight is not None:
        expanded_weight = _op(
            builder,
            "Unsqueeze",
            position_weight,
            builder.add_initializer(np.asarray([1], dtype=np.int64)),
        )
        score_gradient = _op(
            builder,
            "Mul",
            score_gradient,
            expanded_weight,
        )

    reduction = cast(str, node.attributes.get("reduction", "mean"))
    denominator: Value | None = None
    if reduction == "mean":
        if position_weight is None:
            denominator = builder.scalar(float(prod(labels.shape)), scores)
        else:
            denominator = _op(
                builder,
                "ReduceSum",
                position_weight,
                attributes={"keepdims": 0, "noop_with_empty_axes": 0},
            )
        score_gradient = _op(
            builder,
            "Div",
            score_gradient,
            denominator,
        )

    weight_gradient = (
        None
        if weights is None
        else _cross_entropy_weight_gradient(
            builder,
            node,
            targets,
            upstream,
            reduction,
            denominator,
        )
    )
    if reduction == "none":
        upstream = _op(
            builder,
            "Unsqueeze",
            upstream,
            builder.add_initializer(np.asarray([1], dtype=np.int64)),
        )
    score_gradient = _op(builder, "Mul", score_gradient, upstream)
    return score_gradient, weight_gradient


def _cross_entropy_weight_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    targets: Value,
    upstream: Value,
    reduction: str,
    denominator: Value | None,
) -> Value:
    scores = _input(node, 0)
    class_axis = 1
    position_losses = _op(
        builder,
        "ReduceSum",
        _op(
            builder,
            "Mul",
            _op(
                builder,
                "Neg",
                _op(
                    builder,
                    "LogSoftmax",
                    scores,
                    attributes={"axis": class_axis},
                ),
            ),
            targets,
        ),
        builder.add_initializer(np.asarray([class_axis], dtype=np.int64)),
        attributes={"keepdims": 0, "noop_with_empty_axes": 0},
    )
    if reduction == "none":
        position_losses = _op(builder, "Mul", position_losses, upstream)

    expanded_losses = _op(
        builder,
        "Unsqueeze",
        position_losses,
        builder.add_initializer(np.asarray([class_axis], dtype=np.int64)),
    )
    reduction_axes = builder.add_initializer(
        np.asarray(
            (0, *range(2, len(scores.shape))),
            dtype=np.int64,
        )
    )
    class_gradient = _op(
        builder,
        "ReduceSum",
        _op(builder, "Mul", expanded_losses, targets),
        reduction_axes,
        attributes={"keepdims": 0, "noop_with_empty_axes": 0},
    )

    if reduction == "mean":
        if denominator is None:
            raise RuntimeError(f"{node.label}: mean reduction has no denominator.")
        class_counts = _op(
            builder,
            "ReduceSum",
            targets,
            reduction_axes,
            attributes={"keepdims": 0, "noop_with_empty_axes": 0},
        )
        class_gradient = _op(
            builder,
            "Div",
            _op(
                builder,
                "Sub",
                class_gradient,
                _op(builder, "Mul", class_counts, node.outputs[0]),
            ),
            denominator,
        )

    if reduction != "none":
        class_gradient = _op(builder, "Mul", class_gradient, upstream)
    return class_gradient


def _concat_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    axis = cast(int, node.attributes["axis"]) % len(node.outputs[0].shape)
    sections = np.asarray(
        [_input(node, index).shape[axis] for index in range(len(node.inputs))],
        dtype=np.int64,
    )
    return cast(
        InputGradients,
        builder.add_node(
            "Split",
            _upstream(gradients),
            builder.add_initializer(sections),
            attributes={"axis": axis},
            output_count=len(node.inputs),
        ),
    )


def _gather_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    data = _input(node, 0)
    indices = _input(node, 1)
    upstream = _upstream(gradients)
    axis = _int_attribute(node, "axis", 0) % len(data.shape)
    if indices.dtype is not DType.INT64:
        indices = _op(
            builder, "Cast", indices, attributes={"to": _ONNX_DTYPES[DType.INT64]}
        )

    # ScatterND addresses leading dimensions. Move the gathered axis to the
    # front so each index updates a whole slice, including repeated indices.
    rank = len(indices.shape)
    if axis and rank:
        permutation = (
            *range(axis, axis + rank),
            *range(axis),
            *range(axis + rank, len(upstream.shape)),
        )
        upstream = _op(builder, "Transpose", upstream, attributes={"perm": permutation})
    shape = (data.shape[axis], *data.shape[:axis], *data.shape[axis + 1 :])
    gradient = _op(
        builder,
        "ScatterND",
        builder.zeros_like(data, shape=shape),
        _op(builder, "Unsqueeze", indices, builder.shape_value((-1,))),
        upstream,
        attributes={"reduction": "add"},
    )
    if axis:
        restore = (*range(1, axis + 1), 0, *range(axis + 1, len(data.shape)))
        gradient = _op(builder, "Transpose", gradient, attributes={"perm": restore})
    return gradient, None


def _gather_elements_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    data = _input(node, 0)
    return (
        _op(
            builder,
            "ScatterElements",
            builder.zeros_like(data),
            _input(node, 1),
            _upstream(gradients),
            attributes={
                "axis": _int_attribute(node, "axis", 0),
                "reduction": "add",
            },
        ),
        None,
    )


def _gather_nd_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    data = _input(node, 0)
    indices = _input(node, 1)
    batch_dims = _int_attribute(node, "batch_dims", 0)
    if batch_dims:
        batch_shape = indices.shape[:batch_dims]
        query_rank = len(indices.shape) - batch_dims - 1
        coordinates = np.moveaxis(np.indices(batch_shape, dtype=np.int64), 0, -1)
        batch_indices = np.broadcast_to(
            coordinates.reshape((*batch_shape, *((1,) * query_rank), batch_dims)),
            (*indices.shape[:-1], batch_dims),
        )
        indices = _op(
            builder,
            "Concat",
            builder.add_initializer(batch_indices),
            indices,
            attributes={"axis": -1},
        )
    return (
        _op(
            builder,
            "ScatterND",
            builder.zeros_like(data),
            indices,
            _upstream(gradients),
            attributes={"reduction": "add"},
        ),
        None,
    )


def _scatter_elements_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return _scatter_gradient(
        builder,
        node,
        _upstream(gradients),
        gather_op="GatherElements",
        scatter_op="ScatterElements",
    )


def _scatter_nd_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return _scatter_gradient(
        builder,
        node,
        _upstream(gradients),
        gather_op="GatherND",
        scatter_op="ScatterND",
    )


def _scatter_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    upstream: Value,
    *,
    gather_op: str,
    scatter_op: str,
) -> InputGradients:
    data = _input(node, 0)
    indices = _input(node, 1)
    updates = _input(node, 2)
    reduction = _string_attribute(node, "reduction", "none")
    gather_attributes: dict[str, AttributeValue] = {}
    scatter_attributes: dict[str, AttributeValue] = {"reduction": reduction}
    if gather_op == "GatherElements":
        axis = _int_attribute(node, "axis", 0)
        gather_attributes["axis"] = axis
        scatter_attributes["axis"] = axis

    if reduction == "add":
        return (
            upstream,
            None,
            _op(
                builder,
                gather_op,
                upstream,
                indices,
                attributes=gather_attributes,
            ),
        )
    if reduction == "none":
        mask = _scatter_update_mask(
            builder,
            data,
            indices,
            updates,
            scatter_op,
            scatter_attributes,
        )
        data_gradient = _op(
            builder,
            "Where",
            mask,
            builder.zeros_like(upstream),
            upstream,
        )
        updates_gradient = _op(
            builder,
            gather_op,
            upstream,
            indices,
            attributes=gather_attributes,
        )
        return data_gradient, None, updates_gradient
    if reduction == "mul":
        factor = _op(
            builder,
            scatter_op,
            builder.ones_like(data),
            indices,
            updates,
            attributes=scatter_attributes,
        )
        data_gradient = _op(builder, "Mul", upstream, factor)
        zero_updates = _op(
            builder,
            "Equal",
            updates,
            builder.scalar(0.0, updates),
        )
        safe_updates = _op(
            builder,
            "Where",
            zero_updates,
            builder.ones_like(updates),
            updates,
        )
        nonzero_factor = _op(
            builder,
            scatter_op,
            builder.ones_like(data),
            indices,
            safe_updates,
            attributes=scatter_attributes,
        )
        count_attributes = dict(scatter_attributes)
        count_attributes["reduction"] = "add"
        zero_count = _op(
            builder,
            scatter_op,
            builder.zeros_like(data),
            indices,
            _op(
                builder,
                "Cast",
                zero_updates,
                attributes={"to": _ONNX_DTYPES[data.dtype]},
            ),
            attributes=count_attributes,
        )
        selected_zero_count = _op(
            builder,
            gather_op,
            zero_count,
            indices,
            attributes=gather_attributes,
        )
        base = _op(
            builder,
            gather_op,
            _op(
                builder,
                "Mul",
                _op(builder, "Mul", upstream, data),
                nonzero_factor,
            ),
            indices,
            attributes=gather_attributes,
        )
        zero = builder.zeros_like(base)
        one_zero_gradient = _op(
            builder,
            "Where",
            _op(
                builder,
                "Equal",
                selected_zero_count,
                builder.scalar(1.0, selected_zero_count),
            ),
            base,
            zero,
        )
        no_zero_gradient = _op(
            builder,
            "Where",
            _op(
                builder,
                "Equal",
                selected_zero_count,
                builder.scalar(0.0, selected_zero_count),
            ),
            _op(builder, "Div", base, safe_updates),
            zero,
        )
        updates_gradient = _op(
            builder,
            "Where",
            zero_updates,
            one_zero_gradient,
            no_zero_gradient,
        )
        return data_gradient, None, updates_gradient

    data_selected = _op(builder, "Equal", data, node.outputs[0])
    selected_output = _op(
        builder,
        gather_op,
        node.outputs[0],
        indices,
        attributes=gather_attributes,
    )
    updates_selected = _op(builder, "Equal", updates, selected_output)
    # Split the upstream gradient equally among repeated extrema.
    winners = _op(
        builder,
        scatter_op,
        builder.cast_like(data_selected, data),
        indices,
        builder.cast_like(updates_selected, updates),
        attributes={**scatter_attributes, "reduction": "add"},
    )
    shared = _op(builder, "Div", upstream, winners)
    data_gradient = _op(
        builder, "Where", data_selected, shared, builder.zeros_like(upstream)
    )
    selected_upstream = _op(
        builder,
        gather_op,
        shared,
        indices,
        attributes=gather_attributes,
    )
    updates_gradient = _op(
        builder,
        "Where",
        updates_selected,
        selected_upstream,
        builder.zeros_like(selected_upstream),
    )
    return data_gradient, None, updates_gradient


def _scatter_update_mask(
    builder: BackwardGraphBuilder,
    data: Value,
    indices: Value,
    updates: Value,
    scatter_op: str,
    attributes: Mapping[str, AttributeValue],
) -> Value:
    data_mask = _one(
        builder.add_node(
            "ConstantOfShape",
            builder.shape_value(data.shape),
            attributes={"value": np.asarray([False], dtype=np.bool_)},
        )
    )
    updates_mask = _one(
        builder.add_node(
            "ConstantOfShape",
            builder.shape_value(updates.shape),
            attributes={"value": np.asarray([True], dtype=np.bool_)},
        )
    )
    return _op(
        builder,
        scatter_op,
        data_mask,
        indices,
        updates_mask,
        attributes=attributes,
    )


def _one_hot_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    values = _input(node, 2)
    upstream = _upstream(gradients)
    axis = _int_attribute(node, "axis", -1) % len(upstream.shape)
    permutation = (*range(axis), *range(axis + 1, len(upstream.shape)), axis)
    arranged = (
        upstream
        if permutation == tuple(range(len(upstream.shape)))
        else _op(
            builder,
            "Transpose",
            upstream,
            attributes={"perm": permutation},
        )
    )
    routing = _op(
        builder,
        "OneHot",
        _input(node, 0),
        _input(node, 1),
        builder.add_initializer(np.asarray([0, 1], dtype=np.dtype(values.dtype.value))),
        attributes={"axis": -1},
    )
    flat_upstream = _op(
        builder,
        "Reshape",
        arranged,
        builder.shape_value((prod(arranged.shape[:-1]), arranged.shape[-1])),
    )
    flat_routing = _op(
        builder,
        "Reshape",
        routing,
        builder.shape_value((prod(routing.shape[:-1]), routing.shape[-1])),
    )
    hot_gradient = _reduce_sum(
        builder,
        _op(builder, "Mul", flat_upstream, flat_routing),
        (0, 1),
    )
    cold_gradient = _reduce_sum(
        builder,
        _op(
            builder,
            "Mul",
            flat_upstream,
            _op(
                builder,
                "Sub",
                builder.ones_like(flat_routing),
                flat_routing,
            ),
        ),
        (0, 1),
    )
    values_gradient = _op(
        builder,
        "Concat",
        _op(
            builder,
            "Unsqueeze",
            cold_gradient,
            builder.add_initializer(np.asarray([0], dtype=np.int64)),
        ),
        _op(
            builder,
            "Unsqueeze",
            hot_gradient,
            builder.add_initializer(np.asarray([0], dtype=np.int64)),
        ),
        attributes={"axis": 0},
    )
    return None, None, values_gradient


def _top_k_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    values_gradient = gradients[0]
    if values_gradient is None:
        return None, None
    return (
        _op(
            builder,
            "ScatterElements",
            builder.zeros_like(source),
            node.outputs[1],
            values_gradient,
            attributes={
                "axis": _int_attribute(node, "axis", -1),
                "reduction": "add",
            },
        ),
        None,
    )


def _cumsum_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return (
        _op(
            builder,
            "CumSum",
            _upstream(gradients),
            _input(node, 1),
            attributes={
                "exclusive": _int_attribute(node, "exclusive", 0),
                "reverse": 1 - _int_attribute(node, "reverse", 0),
            },
        ),
        None,
    )


def _quantize_linear_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    scale = _quantization_parameter(
        builder,
        _input(node, 1),
        source,
        _int_attribute(node, "axis", 1),
    )
    zero_point_input = node.inputs[2] if len(node.inputs) > 2 else None
    zero_point = (
        builder.scalar(0.0, source)
        if zero_point_input is None
        else _quantization_parameter(
            builder,
            builder.cast_like(zero_point_input, source),
            source,
            _int_attribute(node, "axis", 1),
        )
    )
    minimum, maximum = {
        DType.INT8: (-128, 127),
        DType.UINT8: (0, 255),
    }[node.outputs[0].dtype]
    lower = _op(
        builder,
        "Mul",
        _op(builder, "Sub", builder.scalar(minimum, source), zero_point),
        scale,
    )
    upper = _op(
        builder,
        "Mul",
        _op(builder, "Sub", builder.scalar(maximum, source), zero_point),
        scale,
    )
    inside = _op(
        builder,
        "And",
        _op(builder, "Not", _op(builder, "Less", source, lower)),
        _op(builder, "Not", _op(builder, "Greater", source, upper)),
    )
    source_gradient = _op(
        builder,
        "Where",
        inside,
        _upstream(gradients),
        builder.zeros_like(_upstream(gradients)),
    )
    return (source_gradient, None, None)[: len(node.inputs)]


def _dequantize_linear_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    del builder
    return (_upstream(gradients), None, None)[: len(node.inputs)]


def _quantization_parameter(
    builder: BackwardGraphBuilder,
    parameter: Value,
    source: Value,
    axis: int,
) -> Value:
    if parameter.shape == ():
        return parameter
    normalized_axis = axis % len(source.shape)
    shape = [1] * len(source.shape)
    shape[normalized_axis] = parameter.shape[0]
    return _op(
        builder,
        "Reshape",
        parameter,
        builder.shape_value(shape),
    )


def _expand_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return builder.unbroadcast(_upstream(gradients), _input(node, 0)), None


def _reshape_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return builder.reshape_like(_upstream(gradients), _input(node, 0)), *(
        None for _ in node.inputs[1:]
    )


def _pad_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return builder.pad_gradients(_upstream(gradients), node)


def _slice_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    return builder.slice_gradient(_upstream(gradients), node), *(
        None for _ in node.inputs[1:]
    )


def _split_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    pieces = tuple(
        gradient if gradient is not None else builder.zeros_like(output)
        for output, gradient in zip(node.outputs, gradients, strict=True)
    )
    joined = _op(
        builder,
        "Concat",
        *pieces,
        attributes={"axis": cast(int, node.attributes.get("axis", 0))},
    )
    return (joined, None)[: len(node.inputs)]


def _transpose_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
) -> InputGradients:
    source = _input(node, 0)
    permutation = cast(
        tuple[int, ...],
        node.attributes.get("perm", tuple(reversed(range(len(source.shape))))),
    )
    inverse = tuple(permutation.index(axis) for axis in range(len(permutation)))
    return (
        _op(
            builder,
            "Transpose",
            _upstream(gradients),
            attributes={"perm": inverse},
        ),
    )


_GRADIENT_RULES: Mapping[str, GradientRule] = {
    "Floor": _sign_gradient,
    "Round": _sign_gradient,
    "GridSample": grid_sample_gradient,
    "Resize": resize_gradient,
    "Abs": _abs_gradient,
    "Add": _add_gradient,
    "Cast": _cast_gradient,
    "Clip": _clip_gradient,
    "Cos": _cos_gradient,
    "Div": _div_gradient,
    "Erf": _erf_gradient,
    "Exp": _exp_gradient,
    "Identity": _identity_gradient,
    "LeakyRelu": _leaky_relu_gradient,
    "Log": _log_gradient,
    "Mul": _mul_gradient,
    "Neg": _neg_gradient,
    "Pow": _pow_gradient,
    "Reciprocal": _reciprocal_gradient,
    "Relu": _relu_gradient,
    "Sigmoid": _sigmoid_gradient,
    "Sign": _sign_gradient,
    "Sin": _sin_gradient,
    "Sqrt": _sqrt_gradient,
    "Sub": _sub_gradient,
    "Tanh": _tanh_gradient,
    "Where": _where_gradient,
    "Einsum": _einsum_gradient,
    "MatMul": _matmul_gradient,
    "Gemm": _gemm_gradient,
    "Conv": _conv_gradient,
    "ConvTranspose": _conv_transpose_gradient,
    "AveragePool": _average_pool_gradient,
    "GlobalAveragePool": _global_average_pool_gradient,
    "MaxPool": _max_pool_gradient,
    "MaxUnpool": _max_unpool_gradient,
    "BatchNormalization": _batch_normalization_gradient,
    "Dropout": _dropout_gradient,
    "LayerNormalization": _layer_normalization_gradient,
    "LogSoftmax": _log_softmax_gradient,
    "Softmax": _softmax_gradient,
    "SoftmaxCrossEntropyLoss": _softmax_cross_entropy_gradient,
    "ReduceLogSumExp": _reduce_log_sum_exp_gradient,
    "ReduceMax": _reduce_max_gradient,
    "ReduceMean": _reduce_mean_gradient,
    "ReduceSum": _reduce_sum_gradient,
    "Concat": _concat_gradient,
    "Expand": _expand_gradient,
    "Flatten": _reshape_gradient,
    "Gather": _gather_gradient,
    "GatherElements": _gather_elements_gradient,
    "GatherND": _gather_nd_gradient,
    "Pad": _pad_gradient,
    "Reshape": _reshape_gradient,
    "ScatterElements": _scatter_elements_gradient,
    "ScatterND": _scatter_nd_gradient,
    "Slice": _slice_gradient,
    "Split": _split_gradient,
    "Squeeze": _reshape_gradient,
    "Transpose": _transpose_gradient,
    "Unsqueeze": _reshape_gradient,
    "OneHot": _one_hot_gradient,
    "TopK": _top_k_gradient,
    "CumSum": _cumsum_gradient,
    "QuantizeLinear": _quantize_linear_gradient,
    "DequantizeLinear": _dequantize_linear_gradient,
}

_NON_DIFFERENTIABLE_OPERATORS = frozenset(
    (
        "And",
        "ConstantOfShape",
        "DynamicQuantizeLinear",
        "Equal",
        "Greater",
        "Less",
        "MatMulInteger",
        "Not",
        "QLinearConv",
        "QLinearMatMul",
        "Shape",
        "Size",
    )
)
