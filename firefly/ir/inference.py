from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, floor, prod
from typing import TYPE_CHECKING, NoReturn, Protocol

import numpy as np

from firefly.dtypes import (
    DType,
    bool as bool_dtype,
    float32,
    int32,
    int64,
    uint8,
)
from firefly.ir.model import Array, AttributeValue, Initializer, Shape, Value
from firefly.ir.spatial import infer_grid_sample, infer_resize

if TYPE_CHECKING:
    from firefly.ir.registry import Operator, ValueSchema

type InferenceInput = Value | Initializer | None

_ONNX_DTYPES = {
    1: DType.FLOAT32,
    2: DType.UINT8,
    3: DType.INT8,
    6: DType.INT32,
    7: DType.INT64,
    9: DType.BOOL,
    10: DType.FLOAT16,
    11: DType.FLOAT64,
}


class ShapeInferenceError(ValueError):
    pass


class MissingInferenceDataError(ShapeInferenceError):
    pass


@dataclass(frozen=True, slots=True)
class ValueSpec:
    dtype: DType
    shape: Shape

    def __post_init__(self) -> None:
        if any(type(dimension) is not int or dimension < 0 for dimension in self.shape):
            raise ValueError("Inferred dimensions must be non-negative integers.")


@dataclass(frozen=True, slots=True)
class InferenceContext:
    operator: Operator
    inputs: tuple[Value | None, ...]
    constants: tuple[Array | None, ...]
    attributes: Mapping[str, AttributeValue]
    output_count: int | None

    def input(self, index: int) -> Value:
        value = self.inputs[index]
        if value is None:
            self.fail(f"input {_input_name(self.operator, index)!r} is omitted")
        return value

    def constant(self, index: int) -> Array:
        value = self.constants[index]
        if value is None:
            raise MissingInferenceDataError(
                f"{self.operator.name}: "
                f"requires constant input {_input_name(self.operator, index)!r} "
                "for concrete shape inference."
            )
        return value

    def constant_ints(self, index: int) -> tuple[int, ...]:
        value = self.constant(index)
        if value.ndim != 1:
            self.fail(f"input {_input_name(self.operator, index)!r} must have rank 1")
        return tuple(int(item) for item in value.tolist())

    def constant_int(self, index: int) -> int:
        value = self.constant(index)
        if value.size != 1:
            self.fail(f"input {_input_name(self.operator, index)!r} must be a scalar")
        return int(value.item())

    def count(self, default: int) -> int:
        return default if self.output_count is None else self.output_count

    def fail(self, message: str) -> NoReturn:
        raise ShapeInferenceError(f"{self.operator.name}: {message}.")


class InferenceRule(Protocol):
    def __call__(self, context: InferenceContext) -> tuple[ValueSpec, ...]: ...


def onnx_dtype(code: int) -> DType:
    return _ONNX_DTYPES[code]


def infer_outputs(
    op_type: str,
    inputs: Sequence[InferenceInput],
    attributes: Mapping[str, AttributeValue] | None = None,
    *,
    output_count: int | None = None,
) -> tuple[ValueSpec, ...]:
    from firefly.ir.registry import OPERATOR_REGISTRY

    try:
        operator = OPERATOR_REGISTRY[op_type]
    except KeyError as error:
        raise ShapeInferenceError(
            f"Operator {op_type!r} is not in the firefly profile."
        ) from error

    values, constants = _normalize_inputs(inputs)
    resolved_attributes = _resolve_attributes(operator, attributes or {})
    _validate_output_count(operator, output_count)
    if operator.inference_rule in _METADATA_RULES and operator.validator is None:
        return _infer_metadata(
            op_type,
            tuple(None if v is None else (v.dtype, v.shape) for v in values),
            tuple(resolved_attributes.items()),
            output_count,
        )
    return _infer(
        InferenceContext(operator, values, constants, resolved_attributes, output_count)
    )


@lru_cache(maxsize=512)
def _infer_metadata(
    op_type: str,
    specs: tuple[tuple[DType, Shape] | None, ...],
    attributes: tuple[tuple[str, AttributeValue], ...],
    output_count: int | None,
) -> tuple[ValueSpec, ...]:
    from firefly.ir.registry import OPERATOR_REGISTRY

    values = tuple(
        None if spec is None else Value(f"input_{i}", *spec)
        for i, spec in enumerate(specs)
    )
    return _infer(
        InferenceContext(
            OPERATOR_REGISTRY[op_type],
            values,
            (None,) * len(values),
            dict(attributes),
            output_count,
        )
    )


def _infer(context: InferenceContext) -> tuple[ValueSpec, ...]:
    operator = context.operator
    _validate_input_arity(operator, context.inputs)
    bindings = _input_dtype_bindings(operator, context.inputs)
    outputs = operator.inference_rule(context)
    _validate_inferred_outputs(operator, outputs, bindings, context.output_count)
    _run_operator_validator(context, outputs)
    return outputs


def infer_node_outputs(
    node: object,
    initializers: Mapping[str, Initializer] | None = None,
) -> tuple[ValueSpec, ...]:
    from firefly.ir.model import Node

    if not isinstance(node, Node):
        raise TypeError("node must be a Node")

    inputs: Sequence[InferenceInput] = node.inputs
    if initializers:
        inputs = tuple(
            None if value is None else initializers.get(value.name, value)
            for value in node.inputs
        )
    return infer_outputs(
        node.op_type,
        inputs,
        node.attributes,
        output_count=len(node.outputs),
    )


def infer_preserve(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    return (ValueSpec(value.dtype, value.shape),)


def infer_broadcast(context: InferenceContext) -> tuple[ValueSpec, ...]:
    values = tuple(value for value in context.inputs if value is not None)
    shape = _broadcast_shape(context, *(value.shape for value in values))
    return (ValueSpec(context.input(0).dtype, shape),)


def infer_clip(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    for index in range(1, len(context.inputs)):
        bound = context.inputs[index]
        if bound is not None and bound.shape != ():
            context.fail(
                f"input {_input_name(context.operator, index)!r} must be scalar"
            )
    return (ValueSpec(value.dtype, value.shape),)


def infer_where(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _broadcast_shape(
        context,
        context.input(0).shape,
        context.input(1).shape,
        context.input(2).shape,
    )
    return (ValueSpec(context.input(1).dtype, shape),)


def infer_comparison(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _broadcast_shape(
        context,
        context.input(0).shape,
        context.input(1).shape,
    )
    return (ValueSpec(bool_dtype, shape),)


def infer_cast(context: InferenceContext) -> tuple[ValueSpec, ...]:
    to = context.attributes["to"]
    if type(to) is not int:
        context.fail("attribute 'to' must be an integer")
    return (ValueSpec(onnx_dtype(to), context.input(0).shape),)


def infer_einsum(context: InferenceContext) -> tuple[ValueSpec, ...]:
    from firefly.ir.einsum import parse_equation

    shapes = tuple(value.shape for value in context.inputs if value is not None)
    try:
        equation = parse_equation(str(context.attributes["equation"]), shapes)
    except ValueError as error:
        context.fail(str(error))
    return (ValueSpec(context.input(0).dtype, equation.shape),)


def infer_matmul(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _matmul_shape(
        context,
        context.input(0).shape,
        context.input(1).shape,
    )
    return (ValueSpec(context.input(0).dtype, shape),)


def infer_gemm(context: InferenceContext) -> tuple[ValueSpec, ...]:
    left = context.input(0)
    right = context.input(1)
    if len(left.shape) != 2 or len(right.shape) != 2:
        context.fail("inputs 'A' and 'B' must both have rank 2")

    left_shape = left.shape[::-1] if context.attributes["transA"] else left.shape
    right_shape = right.shape[::-1] if context.attributes["transB"] else right.shape
    if left_shape[1] != right_shape[0]:
        context.fail(
            f"matrix dimensions {left_shape[1]} and {right_shape[0]} do not match"
        )
    output_shape = (left_shape[0], right_shape[1])
    if len(context.inputs) > 2 and context.inputs[2] is not None:
        bias_shape = context.input(2).shape
        if _broadcast_shape(context, bias_shape, output_shape) != output_shape:
            context.fail(
                f"input 'C' shape {bias_shape} is not broadcastable to {output_shape}"
            )
    return (ValueSpec(left.dtype, output_shape),)


def infer_conv(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _conv_shape(context, transposed=False)
    return (ValueSpec(context.input(0).dtype, shape),)


def infer_conv_transpose(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _conv_shape(context, transposed=True)
    return (ValueSpec(context.input(0).dtype, shape),)


def infer_pool(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _pool_shape(context)
    return (ValueSpec(context.input(0).dtype, shape),)


def infer_global_average_pool(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    if len(value.shape) < 2:
        context.fail("input must have rank at least 2")
    shape = (*value.shape[:2], *((1,) * (len(value.shape) - 2)))
    return (ValueSpec(value.dtype, shape),)


def infer_max_pool(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    shape = _pool_shape(context)
    outputs = [ValueSpec(value.dtype, shape)]
    if context.count(1) == 2:
        outputs.append(ValueSpec(int64, shape))
    return tuple(outputs)


def infer_max_unpool(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    indices = context.input(1)
    if value.shape != indices.shape:
        context.fail(
            f"inputs 'X' and 'indices' must have equal shapes, got "
            f"{value.shape} and {indices.shape}"
        )
    if len(value.shape) < 3:
        context.fail("input 'X' must have rank at least 3")
    if len(context.inputs) > 2 and context.inputs[2] is not None:
        output_shape = context.constant_ints(2)
        if len(output_shape) != len(value.shape):
            context.fail("input 'output_shape' length must equal the input rank")
        if any(dimension < 0 for dimension in output_shape):
            context.fail("input 'output_shape' must contain non-negative dimensions")
        return (ValueSpec(value.dtype, output_shape),)

    spatial_rank = len(value.shape) - 2
    kernel = _spatial_attribute(context, "kernel_shape", spatial_rank)
    strides = _spatial_attribute(
        context,
        "strides",
        spatial_rank,
        (1,) * spatial_rank,
    )
    pads = _pads(context, spatial_rank)
    spatial = tuple(
        strides[index] * (size - 1)
        + kernel[index]
        - pads[index]
        - pads[index + spatial_rank]
        for index, size in enumerate(value.shape[2:])
    )
    if any(dimension < 0 for dimension in spatial):
        context.fail("attributes produce a negative output dimension")
    return (ValueSpec(value.dtype, (*value.shape[:2], *spatial)),)


def infer_batch_normalization(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    if not value.shape:
        context.fail("input 'X' must have rank at least 1")
    channel_shape = (1 if len(value.shape) == 1 else value.shape[1],)
    for index in range(1, 5):
        if context.input(index).shape != channel_shape:
            context.fail(
                f"input {_input_name(context.operator, index)!r} must have shape "
                f"{channel_shape}"
            )
    training = bool(_int_attribute(context, "training_mode"))
    count = (
        (3 if training else 1) if context.output_count is None else context.output_count
    )
    if count != (3 if training else 1):
        context.fail(
            "training mode requires three outputs and inference mode requires one"
        )
    outputs = [ValueSpec(value.dtype, value.shape)]
    if count > 1:
        outputs.extend(
            ValueSpec(context.input(3).dtype, channel_shape) for _ in range(count - 1)
        )
    return tuple(outputs)


def infer_dropout(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    for index in range(1, len(context.inputs)):
        optional = context.inputs[index]
        if optional is not None and optional.shape != ():
            context.fail(
                f"input {_input_name(context.operator, index)!r} must be scalar"
            )
    outputs = [ValueSpec(value.dtype, value.shape)]
    if context.count(1) == 2:
        outputs.append(ValueSpec(bool_dtype, value.shape))
    return tuple(outputs)


def infer_layer_normalization(
    context: InferenceContext,
) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    rank = len(value.shape)
    axis = _normalize_axis(context, _int_attribute(context, "axis"), rank)
    for index in range(1, len(context.inputs)):
        scale_or_bias = context.inputs[index]
        if scale_or_bias is None:
            continue
        if _broadcast_shape(context, scale_or_bias.shape, value.shape) != value.shape:
            context.fail(
                f"input {_input_name(context.operator, index)!r} shape "
                f"{scale_or_bias.shape} is not broadcastable to {value.shape}"
            )
    reduced_shape = (*value.shape[:axis], *((1,) * (rank - axis)))
    outputs = [ValueSpec(value.dtype, value.shape)]
    outputs.extend(
        ValueSpec(float32, reduced_shape) for _ in range(context.count(1) - 1)
    )
    return tuple(outputs)


def infer_softmax(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    _normalize_axis(context, _int_attribute(context, "axis"), len(value.shape))
    return (ValueSpec(value.dtype, value.shape),)


def infer_softmax_cross_entropy(
    context: InferenceContext,
) -> tuple[ValueSpec, ...]:
    scores = context.input(0)
    labels = context.input(1)
    if len(scores.shape) < 2:
        context.fail("input 'scores' must have rank at least 2")
    expected_labels = (scores.shape[0], *scores.shape[2:])
    if labels.shape != expected_labels:
        context.fail(
            f"input 'labels' must have shape {expected_labels}, got {labels.shape}"
        )
    if len(context.inputs) > 2 and context.inputs[2] is not None:
        expected_weights = (scores.shape[1],)
        if context.input(2).shape != expected_weights:
            context.fail(f"input 'weights' must have shape {expected_weights}")
    loss_shape = labels.shape if context.attributes["reduction"] == "none" else ()
    outputs = [ValueSpec(scores.dtype, loss_shape)]
    if context.count(1) == 2:
        outputs.append(ValueSpec(scores.dtype, scores.shape))
    return tuple(outputs)


def infer_reduction(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    axes = (
        context.constant_ints(1)
        if len(context.inputs) > 1 and context.inputs[1] is not None
        else ()
    )
    if not axes and _int_attribute(context, "noop_with_empty_axes"):
        return (ValueSpec(value.dtype, value.shape),)
    if not axes:
        normalized_axes = tuple(range(len(value.shape)))
    else:
        normalized_axes = _normalize_axes(context, axes, len(value.shape))
    if _int_attribute(context, "keepdims"):
        shape = tuple(
            1 if index in normalized_axes else dimension
            for index, dimension in enumerate(value.shape)
        )
    else:
        shape = tuple(
            dimension
            for index, dimension in enumerate(value.shape)
            if index not in normalized_axes
        )
    return (ValueSpec(value.dtype, shape),)


def infer_concat(context: InferenceContext) -> tuple[ValueSpec, ...]:
    values = tuple(value for value in context.inputs if value is not None)
    rank = len(values[0].shape)
    axis = _normalize_axis(context, _int_attribute(context, "axis"), rank)
    output = list(values[0].shape)
    output[axis] = 0
    for value in values:
        if len(value.shape) != rank:
            context.fail("all inputs must have the same rank")
        for index, dimension in enumerate(value.shape):
            if index != axis and dimension != values[0].shape[index]:
                context.fail("all non-concatenated dimensions must match")
        output[axis] += value.shape[axis]
    return (ValueSpec(values[0].dtype, tuple(output)),)


def infer_expand(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    requested = context.constant_ints(1)
    if any(dimension < 0 for dimension in requested):
        context.fail("input 'shape' must contain non-negative dimensions")
    shape = _broadcast_shape(context, value.shape, requested)
    return (ValueSpec(value.dtype, shape),)


def infer_flatten(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    rank = len(value.shape)
    axis = _normalize_flatten_axis(context, _int_attribute(context, "axis"), rank)
    return (
        ValueSpec(
            value.dtype,
            (prod(value.shape[:axis]), prod(value.shape[axis:])),
        ),
    )


def infer_gather(context: InferenceContext) -> tuple[ValueSpec, ...]:
    data = context.input(0)
    indices = context.input(1)
    axis = _normalize_axis(context, _int_attribute(context, "axis"), len(data.shape))
    shape = (*data.shape[:axis], *indices.shape, *data.shape[axis + 1 :])
    return (ValueSpec(data.dtype, shape),)


def infer_gather_elements(context: InferenceContext) -> tuple[ValueSpec, ...]:
    data = context.input(0)
    indices = context.input(1)
    if len(data.shape) != len(indices.shape):
        context.fail("inputs 'data' and 'indices' must have the same rank")
    axis = _normalize_axis(context, _int_attribute(context, "axis"), len(data.shape))
    for index, dimension in enumerate(indices.shape):
        if index != axis and dimension > data.shape[index]:
            context.fail(
                "indices dimensions outside the gather axis cannot exceed data"
            )
    return (ValueSpec(data.dtype, indices.shape),)


def infer_gather_nd(context: InferenceContext) -> tuple[ValueSpec, ...]:
    data = context.input(0)
    indices = context.input(1)
    data_rank = len(data.shape)
    indices_rank = len(indices.shape)
    batch_dims = _int_attribute(context, "batch_dims")
    if data_rank < 1 or indices_rank < 1:
        context.fail("inputs 'data' and 'indices' must have rank at least 1")
    if batch_dims >= min(data_rank, indices_rank):
        context.fail("'batch_dims' must be smaller than both input ranks")
    if data.shape[:batch_dims] != indices.shape[:batch_dims]:
        context.fail("batch dimensions of 'data' and 'indices' must match")
    index_depth = indices.shape[-1]
    if not 1 <= index_depth <= data_rank - batch_dims:
        context.fail("the last indices dimension is outside the valid range")
    shape = (*indices.shape[:-1], *data.shape[batch_dims + index_depth :])
    return (ValueSpec(data.dtype, shape),)


def infer_pad(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    rank = len(value.shape)
    pads = context.constant_ints(1)
    if len(context.inputs) > 3 and context.inputs[3] is not None:
        axes = _normalize_axes(context, context.constant_ints(3), rank)
    else:
        axes = tuple(range(rank))
    if len(pads) != 2 * len(axes):
        context.fail("input 'pads' must contain two values for each padded axis")
    if (
        len(context.inputs) > 2
        and context.inputs[2] is not None
        and context.input(2).shape != ()
    ):
        context.fail("input 'constant_value' must be scalar")
    output = list(value.shape)
    for index, axis in enumerate(axes):
        output[axis] += pads[index] + pads[index + len(axes)]
        if output[axis] < 0:
            context.fail("padding produces a negative output dimension")
    return (ValueSpec(value.dtype, tuple(output)),)


def infer_reshape(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    requested = list(context.constant_ints(1))
    allowzero = _int_attribute(context, "allowzero")
    unknown_index = _resolve_reshape_dimensions(
        context,
        value.shape,
        requested,
        allowzero=bool(allowzero),
    )

    input_size = prod(value.shape)
    known_size = prod(dimension for dimension in requested if dimension != -1)
    if unknown_index is not None:
        if known_size == 0 or input_size % known_size:
            context.fail("input size is not divisible by the known output dimensions")
        requested[unknown_index] = input_size // known_size
    elif known_size != input_size:
        context.fail(
            f"input has {input_size} elements but requested shape has {known_size}"
        )
    return (ValueSpec(value.dtype, tuple(requested)),)


def _resolve_reshape_dimensions(
    context: InferenceContext,
    input_shape: Shape,
    requested: list[int],
    *,
    allowzero: bool,
) -> int | None:
    unknown_index: int | None = None
    for index, dimension in enumerate(requested):
        if dimension < -1:
            context.fail("input 'shape' dimensions must be at least -1")
        if dimension == -1:
            if unknown_index is not None:
                context.fail("input 'shape' can contain at most one -1")
            unknown_index = index
        elif dimension == 0 and not allowzero:
            if index >= len(input_shape):
                context.fail("a copied zero dimension has no matching input dimension")
            requested[index] = input_shape[index]
    if allowzero and unknown_index is not None and 0 in requested:
        context.fail("input 'shape' cannot combine 0 and -1 when 'allowzero' is set")
    return unknown_index


def infer_scatter_elements(context: InferenceContext) -> tuple[ValueSpec, ...]:
    data = context.input(0)
    indices = context.input(1)
    updates = context.input(2)
    if len(data.shape) != len(indices.shape):
        context.fail("inputs 'data' and 'indices' must have the same rank")
    axis = _normalize_axis(context, _int_attribute(context, "axis"), len(data.shape))
    if indices.shape != updates.shape:
        context.fail("inputs 'indices' and 'updates' must have equal shapes")
    for index, dimension in enumerate(indices.shape):
        if index != axis and dimension > data.shape[index]:
            context.fail(
                "indices dimensions outside the scatter axis cannot exceed data"
            )
    return (ValueSpec(data.dtype, data.shape),)


def infer_scatter_nd(context: InferenceContext) -> tuple[ValueSpec, ...]:
    data = context.input(0)
    indices = context.input(1)
    updates = context.input(2)
    if len(data.shape) < 1 or len(indices.shape) < 1:
        context.fail("inputs 'data' and 'indices' must have rank at least 1")
    index_depth = indices.shape[-1]
    if not 1 <= index_depth <= len(data.shape):
        context.fail("the last indices dimension is outside the valid range")
    expected_updates = (*indices.shape[:-1], *data.shape[index_depth:])
    if updates.shape != expected_updates:
        context.fail(f"input 'updates' must have shape {expected_updates}")
    return (ValueSpec(data.dtype, data.shape),)


def infer_shape(context: InferenceContext) -> tuple[ValueSpec, ...]:
    rank = len(context.input(0).shape)
    start = _int_attribute(context, "start")
    end_value = context.attributes.get("end", rank)
    if type(end_value) is not int:
        context.fail("attribute 'end' must be an integer")
    selected = tuple(range(rank))[slice(start, end_value)]
    return (ValueSpec(int64, (len(selected),)),)


def infer_size(context: InferenceContext) -> tuple[ValueSpec, ...]:
    return (ValueSpec(int64, ()),)


def infer_slice(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    starts = context.constant_ints(1)
    ends = context.constant_ints(2)
    if len(context.inputs) > 3 and context.inputs[3] is not None:
        axes = _normalize_axes(context, context.constant_ints(3), len(value.shape))
    else:
        axes = tuple(range(len(starts)))
    if len(context.inputs) > 4 and context.inputs[4] is not None:
        steps = context.constant_ints(4)
    else:
        steps = (1,) * len(starts)
    if not (len(starts) == len(ends) == len(axes) == len(steps)):
        context.fail("'starts', 'ends', 'axes', and 'steps' lengths must match")
    if any(step == 0 for step in steps):
        context.fail("input 'steps' cannot contain zero")

    output = list(value.shape)
    for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
        normalized_start, normalized_end, normalized_step = slice(
            start,
            end,
            step,
        ).indices(value.shape[axis])
        output[axis] = len(range(normalized_start, normalized_end, normalized_step))
    return (ValueSpec(value.dtype, tuple(output)),)


def infer_split(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    axis = _normalize_axis(context, _int_attribute(context, "axis"), len(value.shape))
    if len(context.inputs) > 1 and context.inputs[1] is not None:
        if "num_outputs" in context.attributes:
            context.fail("input 'split' and attribute 'num_outputs' are exclusive")
        split = context.constant_ints(1)
        if sum(split) != value.shape[axis] or any(size < 0 for size in split):
            context.fail("input 'split' must sum to the split dimension")
        if context.output_count is not None and len(split) != context.output_count:
            context.fail("input 'split' length must equal the output count")
    else:
        count_value = context.attributes.get("num_outputs", context.output_count)
        if type(count_value) is not int or count_value < 1:
            context.fail(
                "requires input 'split', attribute 'num_outputs', or an output count"
            )
        chunk = ceil(value.shape[axis] / count_value)
        split = (chunk,) * (count_value - 1) + (
            value.shape[axis] - chunk * (count_value - 1),
        )
        if split[-1] < 0:
            context.fail("output count cannot exceed a non-empty split dimension")
    outputs = []
    for size in split:
        shape = list(value.shape)
        shape[axis] = size
        outputs.append(ValueSpec(value.dtype, tuple(shape)))
    return tuple(outputs)


def infer_squeeze(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    if len(context.inputs) > 1 and context.inputs[1] is not None:
        axes = _normalize_axes(context, context.constant_ints(1), len(value.shape))
    else:
        axes = tuple(
            index for index, dimension in enumerate(value.shape) if dimension == 1
        )
    if any(value.shape[axis] != 1 for axis in axes):
        context.fail("only dimensions of size 1 can be squeezed")
    shape = tuple(
        dimension for index, dimension in enumerate(value.shape) if index not in axes
    )
    return (ValueSpec(value.dtype, shape),)


def infer_transpose(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    rank = len(value.shape)
    perm_value = context.attributes.get("perm", tuple(reversed(range(rank))))
    if not isinstance(perm_value, tuple) or any(
        type(index) is not int for index in perm_value
    ):
        context.fail("attribute 'perm' must contain integers")
    perm = tuple(int(index) for index in perm_value)
    if sorted(perm) != list(range(rank)):
        context.fail("attribute 'perm' must be a permutation of every input axis")
    return (ValueSpec(value.dtype, tuple(value.shape[index] for index in perm)),)


def infer_unsqueeze(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    raw_axes = context.constant_ints(1)
    output_rank = len(value.shape) + len(raw_axes)
    axes = _normalize_axes(context, raw_axes, output_rank)
    output: list[int] = []
    input_index = 0
    for index in range(output_rank):
        if index in axes:
            output.append(1)
        else:
            output.append(value.shape[input_index])
            input_index += 1
    return (ValueSpec(value.dtype, tuple(output)),)


def infer_constant_of_shape(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = context.constant_ints(0)
    if any(dimension < 0 for dimension in shape):
        context.fail("input 'shape' must contain non-negative dimensions")
    value = context.attributes.get("value")
    if value is not None and not isinstance(value, np.ndarray):
        context.fail("attribute 'value' must be a tensor")
    if value is not None and value.size != 1:
        context.fail("attribute 'value' must contain exactly one element")
    dtype = float32 if value is None else DType(str(value.dtype))
    return (ValueSpec(dtype, shape),)


def infer_one_hot(context: InferenceContext) -> tuple[ValueSpec, ...]:
    indices = context.input(0)
    if context.input(1).shape not in ((), (1,)):
        context.fail("input 'depth' must be scalar or have shape (1,)")
    depth = context.constant_int(1)
    values = context.input(2)
    if depth < 0:
        context.fail("input 'depth' must be non-negative")
    if values.shape != (2,):
        context.fail("input 'values' must have shape (2,)")
    output_rank = len(indices.shape) + 1
    axis = _normalize_axis(
        context,
        _int_attribute(context, "axis"),
        output_rank,
    )
    shape = (*indices.shape[:axis], depth, *indices.shape[axis:])
    return (ValueSpec(values.dtype, shape),)


def infer_top_k(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    axis = _normalize_axis(context, _int_attribute(context, "axis"), len(value.shape))
    if context.input(1).shape != (1,):
        context.fail("input 'K' must have shape (1,)")
    count = context.constant_int(1)
    if not 1 <= count <= value.shape[axis]:
        context.fail("input 'K' must be positive and not exceed the selected dimension")
    shape = list(value.shape)
    shape[axis] = count
    output_shape = tuple(shape)
    return (
        ValueSpec(value.dtype, output_shape),
        ValueSpec(int64, output_shape),
    )


def infer_quantize_linear(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    output_dtype = context.attributes["output_dtype"]
    if type(output_dtype) is not int:
        context.fail("attribute 'output_dtype' must be an integer")
    if output_dtype:
        dtype = onnx_dtype(output_dtype)
    elif len(context.inputs) > 2 and context.inputs[2] is not None:
        dtype = context.input(2).dtype
    else:
        dtype = uint8
    if (
        len(context.inputs) > 2
        and context.inputs[2] is not None
        and context.input(2).dtype is not dtype
    ):
        context.fail("attribute 'output_dtype' must match input 'y_zero_point' dtype")
    _validate_quantization_scale(context, value.shape, 1, 2)
    return (ValueSpec(dtype, value.shape),)


def infer_dequantize_linear(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    _validate_quantization_scale(context, value.shape, 1, 2)
    return (ValueSpec(context.input(1).dtype, value.shape),)


def infer_dynamic_quantize_linear(
    context: InferenceContext,
) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    return (
        ValueSpec(uint8, value.shape),
        ValueSpec(float32, ()),
        ValueSpec(uint8, ()),
    )


def infer_cumsum(context: InferenceContext) -> tuple[ValueSpec, ...]:
    value = context.input(0)
    if context.input(1).shape != ():
        context.fail("input 'axis' must be scalar")
    if context.constants[1] is not None:
        _normalize_axis(context, context.constant_int(1), len(value.shape))
    return (ValueSpec(value.dtype, value.shape),)


def infer_matmul_integer(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _matmul_shape(
        context,
        context.input(0).shape,
        context.input(1).shape,
    )
    _validate_matmul_parameter(context, 0, 2, left_operand=True)
    _validate_matmul_parameter(context, 1, 3, left_operand=False)
    return (ValueSpec(int32, shape),)


def infer_qlinear_matmul(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _matmul_shape(
        context,
        context.input(0).shape,
        context.input(3).shape,
    )
    _validate_parameter_pair(context, 1, 2)
    _validate_matmul_parameter(context, 0, 1, left_operand=True)
    _validate_parameter_pair(context, 4, 5)
    _validate_matmul_parameter(context, 3, 4, left_operand=False)
    _validate_parameter_pair(context, 6, 7)
    _validate_scalar_parameter(context, 6)
    return (ValueSpec(context.input(7).dtype, shape),)


def infer_qlinear_conv(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = _conv_shape(
        context,
        transposed=False,
        input_index=0,
        weight_index=3,
        bias_index=8,
    )
    _validate_parameter_pair(context, 1, 2)
    _validate_scalar_parameter(context, 1)
    _validate_parameter_pair(context, 4, 5)
    weight_scale = context.input(4)
    expected_weight_shape = (context.input(3).shape[0],)
    if weight_scale.shape not in ((), (1,), expected_weight_shape):
        context.fail(
            "inputs 'w_scale' and 'w_zero_point' must be scalar or have shape "
            f"{expected_weight_shape}"
        )
    _validate_parameter_pair(context, 6, 7)
    _validate_scalar_parameter(context, 6)
    return (ValueSpec(context.input(7).dtype, shape),)


# Only these rules use immutable attributes and input shapes/dtypes alone.
_METADATA_RULES = frozenset(
    (
        infer_broadcast,
        infer_preserve,
        infer_comparison,
        infer_matmul,
        infer_where,
        infer_transpose,
        infer_cast,
        infer_conv,
        infer_conv_transpose,
        infer_pool,
        infer_max_pool,
        infer_gemm,
        infer_concat,
    )
)


_INFERENCE_RULES: dict[str, InferenceRule] = {
    **dict.fromkeys(
        (
            "Abs",
            "Cos",
            "Erf",
            "Exp",
            "Floor",
            "Round",
            "Identity",
            "LeakyRelu",
            "Log",
            "Neg",
            "Not",
            "Reciprocal",
            "Relu",
            "Sigmoid",
            "Sign",
            "Sin",
            "Sqrt",
            "Tanh",
        ),
        infer_preserve,
    ),
    **dict.fromkeys(
        ("Add", "And", "Div", "Mul", "Pow", "Sub"),
        infer_broadcast,
    ),
    **dict.fromkeys(("Equal", "Greater", "Less"), infer_comparison),
    **dict.fromkeys(("LogSoftmax", "Softmax"), infer_softmax),
    **dict.fromkeys(
        ("ReduceLogSumExp", "ReduceMax", "ReduceMean", "ReduceSum"),
        infer_reduction,
    ),
    **dict.fromkeys(("ScatterElements",), infer_scatter_elements),
    "GridSample": infer_grid_sample,
    "Resize": infer_resize,
    "AveragePool": infer_pool,
    "BatchNormalization": infer_batch_normalization,
    "Cast": infer_cast,
    "Clip": infer_clip,
    "Concat": infer_concat,
    "ConstantOfShape": infer_constant_of_shape,
    "Conv": infer_conv,
    "ConvTranspose": infer_conv_transpose,
    "CumSum": infer_cumsum,
    "DequantizeLinear": infer_dequantize_linear,
    "Dropout": infer_dropout,
    "DynamicQuantizeLinear": infer_dynamic_quantize_linear,
    "Expand": infer_expand,
    "Flatten": infer_flatten,
    "Gather": infer_gather,
    "GatherElements": infer_gather_elements,
    "GatherND": infer_gather_nd,
    "Gemm": infer_gemm,
    "GlobalAveragePool": infer_global_average_pool,
    "LayerNormalization": infer_layer_normalization,
    "Einsum": infer_einsum,
    "MatMul": infer_matmul,
    "MatMulInteger": infer_matmul_integer,
    "MaxPool": infer_max_pool,
    "MaxUnpool": infer_max_unpool,
    "OneHot": infer_one_hot,
    "Pad": infer_pad,
    "QLinearConv": infer_qlinear_conv,
    "QLinearMatMul": infer_qlinear_matmul,
    "QuantizeLinear": infer_quantize_linear,
    "Reshape": infer_reshape,
    "ScatterND": infer_scatter_nd,
    "Shape": infer_shape,
    "Size": infer_size,
    "Slice": infer_slice,
    "SoftmaxCrossEntropyLoss": infer_softmax_cross_entropy,
    "Split": infer_split,
    "Squeeze": infer_squeeze,
    "TopK": infer_top_k,
    "Transpose": infer_transpose,
    "Unsqueeze": infer_unsqueeze,
    "Where": infer_where,
}


def _control_flow(context: InferenceContext) -> tuple[ValueSpec, ...]:
    from firefly.ir.control import control_inference

    return control_inference(context)


def inference_rule(op_type: str) -> InferenceRule:
    if op_type in {"If", "Scan", "Loop"}:
        return _control_flow
    try:
        return _INFERENCE_RULES[op_type]
    except KeyError as error:
        raise ValueError(f"Operator {op_type!r} has no inference rule.") from error


def _normalize_inputs(
    inputs: Sequence[InferenceInput],
) -> tuple[tuple[Value | None, ...], tuple[Array | None, ...]]:
    values: list[Value | None] = []
    constants: list[Array | None] = []
    for index, item in enumerate(inputs):
        if isinstance(item, Initializer):
            values.append(item.value)
            constants.append(item.data)
        elif isinstance(item, Value):
            values.append(item)
            constants.append(None)
        elif item is None:
            values.append(None)
            constants.append(None)
        else:
            raise TypeError(
                f"Inference input at index {index} must be a Value, Initializer, "
                "or None."
            )
    return tuple(values), tuple(constants)


def _resolve_attributes(
    operator: Operator,
    attributes: Mapping[str, AttributeValue],
) -> Mapping[str, AttributeValue]:
    if not attributes and not operator.attributes:
        return attributes
    unknown = sorted(set(attributes) - set(operator.attributes))
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise ShapeInferenceError(f"{operator.name}: unknown attribute {names}.")

    resolved: dict[str, AttributeValue] = {}
    for name, schema in operator.attributes.items():
        if name in attributes:
            value = attributes[name]
            error = schema.error_for(value)
            if error is not None:
                raise ShapeInferenceError(
                    f"{operator.name}: attribute {name!r} {error}."
                )
            resolved[name] = value
        elif schema.required:
            raise ShapeInferenceError(
                f"{operator.name}: missing required attribute {name!r}."
            )
        elif schema.has_default:
            default = schema.default
            if default is not None:
                resolved[name] = default
    return resolved


def _validate_input_arity(
    operator: Operator,
    inputs: Sequence[Value | None],
) -> None:
    count = len(inputs)
    if count < operator.min_inputs or (
        operator.max_inputs is not None and count > operator.max_inputs
    ):
        raise ShapeInferenceError(
            f"{operator.name}: received invalid input count {count}."
        )
    for index, value in enumerate(inputs):
        formal = _formal_at(operator.inputs, index)
        if value is None and formal.option.value != "optional":
            raise ShapeInferenceError(
                f"{operator.name}: required input {formal.name!r} is omitted."
            )


def _input_dtype_bindings(
    operator: Operator,
    inputs: Sequence[Value | None],
) -> dict[str, DType]:
    bindings: dict[str, DType] = {}
    for index, value in enumerate(inputs):
        if value is None:
            continue
        formal = _formal_at(operator.inputs, index)
        constraint = operator.dtype_constraints[formal.type_parameter]
        if value.dtype not in constraint.allowed:
            allowed = ", ".join(sorted(dtype.value for dtype in constraint.allowed))
            raise ShapeInferenceError(
                f"{operator.name}: input {formal.name!r} has dtype "
                f"{value.dtype.value}; allowed dtypes are {allowed}."
            )
        if not formal.homogeneous:
            continue
        previous = bindings.setdefault(formal.type_parameter, value.dtype)
        if previous is not value.dtype:
            raise ShapeInferenceError(
                f"{operator.name}: inputs sharing type parameter "
                f"{formal.type_parameter!r} have different dtypes."
            )
    return bindings


def _validate_output_count(operator: Operator, output_count: int | None) -> None:
    if output_count is None:
        return
    if type(output_count) is not int:
        raise TypeError("output_count must be an integer or None")
    if output_count < operator.min_outputs or (
        operator.max_outputs is not None and output_count > operator.max_outputs
    ):
        raise ShapeInferenceError(
            f"{operator.name}: received invalid output count {output_count}."
        )


def _validate_inferred_outputs(
    operator: Operator,
    outputs: tuple[ValueSpec, ...],
    bindings: dict[str, DType],
    requested_count: int | None,
) -> None:
    count = len(outputs)
    if count < operator.min_outputs or (
        operator.max_outputs is not None and count > operator.max_outputs
    ):
        raise RuntimeError(
            f"Inference rule for {operator.name} returned invalid output count {count}."
        )
    if requested_count is not None and count != requested_count:
        raise RuntimeError(
            f"Inference rule for {operator.name} returned {count} outputs, "
            f"expected {requested_count}."
        )
    for index, output in enumerate(outputs):
        formal = _formal_at(operator.outputs, index)
        constraint = operator.dtype_constraints[formal.type_parameter]
        if output.dtype not in constraint.allowed:
            raise RuntimeError(
                f"Inference rule for {operator.name} returned unsupported dtype "
                f"{output.dtype.value}."
            )
        if not formal.homogeneous:
            continue
        previous = bindings.setdefault(formal.type_parameter, output.dtype)
        if previous is not output.dtype:
            raise RuntimeError(
                f"Inference rule for {operator.name} returned a dtype inconsistent "
                f"with type parameter {formal.type_parameter!r}."
            )


def _run_operator_validator(
    context: InferenceContext,
    outputs: tuple[ValueSpec, ...],
) -> None:
    validator = context.operator.validator
    if validator is None:
        return
    inferred_values = tuple(
        Value(f"output_{index}", output.dtype, output.shape)
        for index, output in enumerate(outputs)
    )
    error = validator(context.inputs, inferred_values, context.attributes)
    if error is not None:
        context.fail(error)


def _formal_at(
    formals: Sequence[ValueSchema],
    index: int,
) -> ValueSchema:
    if index < len(formals):
        return formals[index]
    return formals[-1]


def _input_name(operator: Operator, index: int) -> str:
    return _formal_at(operator.inputs, index).name


def _int_attribute(context: InferenceContext, name: str) -> int:
    value = context.attributes[name]
    if type(value) is not int:
        context.fail(f"attribute {name!r} must be an integer")
    return value


def _spatial_attribute(
    context: InferenceContext,
    name: str,
    rank: int,
    default: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    value = context.attributes.get(name, default)
    if not isinstance(value, tuple) or any(type(item) is not int for item in value):
        context.fail(f"attribute {name!r} must contain integers")
    if len(value) != rank:
        context.fail(f"attribute {name!r} must contain {rank} values")
    return tuple(int(item) for item in value)


def _pads(context: InferenceContext, spatial_rank: int) -> tuple[int, ...]:
    return _spatial_attribute(
        context,
        "pads",
        spatial_rank * 2,
        (0,) * (spatial_rank * 2),
    )


def _normalize_axis(
    context: InferenceContext,
    axis: int,
    rank: int,
) -> int:
    if not -rank <= axis < rank:
        context.fail(f"axis {axis} is outside the valid range for rank {rank}")
    return axis % rank


def _normalize_flatten_axis(
    context: InferenceContext,
    axis: int,
    rank: int,
) -> int:
    if not -rank <= axis <= rank:
        context.fail(f"axis {axis} is outside the valid range for rank {rank}")
    return axis + rank if axis < 0 else axis


def _normalize_axes(
    context: InferenceContext,
    axes: Sequence[int],
    rank: int,
) -> tuple[int, ...]:
    normalized = tuple(_normalize_axis(context, axis, rank) for axis in axes)
    if len(set(normalized)) != len(normalized):
        context.fail("axes cannot contain duplicates")
    return normalized


def _broadcast_shape(
    context: InferenceContext,
    *shapes: Shape,
) -> Shape:
    rank = max((len(shape) for shape in shapes), default=0)
    result: list[int] = []
    for offset in range(1, rank + 1):
        dimensions = {shape[-offset] for shape in shapes if offset <= len(shape)}
        non_singleton = dimensions - {1}
        if len(non_singleton) > 1:
            context.fail(f"shapes {shapes} are not broadcastable")
        result.append(next(iter(non_singleton), 1))
    return tuple(reversed(result))


def _matmul_shape(
    context: InferenceContext,
    left: Shape,
    right: Shape,
) -> Shape:
    if not left or not right:
        context.fail("MatMul inputs must each have rank at least 1")
    left_was_vector = len(left) == 1
    right_was_vector = len(right) == 1
    promoted_left = (1, *left) if left_was_vector else left
    promoted_right = (*right, 1) if right_was_vector else right
    if promoted_left[-1] != promoted_right[-2]:
        context.fail(
            f"matrix dimensions {promoted_left[-1]} and "
            f"{promoted_right[-2]} do not match"
        )
    batch = _broadcast_shape(
        context,
        promoted_left[:-2],
        promoted_right[:-2],
    )
    shape = (*batch, promoted_left[-2], promoted_right[-1])
    if left_was_vector:
        shape = shape[:-2] + shape[-1:]
    if right_was_vector:
        shape = shape[:-1]
    return shape


def _conv_shape(
    context: InferenceContext,
    *,
    transposed: bool,
    input_index: int = 0,
    weight_index: int = 1,
    bias_index: int = 2,
) -> Shape:
    value = context.input(input_index)
    weight = context.input(weight_index)
    if len(value.shape) < 3 or len(weight.shape) != len(value.shape):
        context.fail("convolution input and weight must have equal rank of at least 3")
    spatial_rank = len(value.shape) - 2
    kernel = _spatial_attribute(
        context,
        "kernel_shape",
        spatial_rank,
        weight.shape[2:],
    )
    if kernel != weight.shape[2:]:
        context.fail("attribute 'kernel_shape' must match the weight shape")
    dilations = _spatial_attribute(
        context,
        "dilations",
        spatial_rank,
        (1,) * spatial_rank,
    )
    strides = _spatial_attribute(
        context,
        "strides",
        spatial_rank,
        (1,) * spatial_rank,
    )
    if context.attributes["auto_pad"] != "NOTSET" and "pads" in context.attributes:
        context.fail("attributes 'auto_pad' and 'pads' cannot both be specified")
    channels = _conv_output_channels(context, value, weight, transposed)
    if (
        len(context.inputs) > bias_index
        and context.inputs[bias_index] is not None
        and context.input(bias_index).shape != (channels,)
    ):
        context.fail(f"bias input must have shape ({channels},)")

    if transposed:
        spatial = _conv_transpose_spatial_shape(
            context,
            value.shape[2:],
            kernel,
            dilations,
            strides,
        )
    else:
        spatial = _conv_spatial_shape(
            context,
            value.shape[2:],
            kernel,
            dilations,
            strides,
        )
    if any(type(dimension) is not int or dimension < 0 for dimension in spatial):
        context.fail("attributes produce a negative output dimension")
    return (value.shape[0], channels, *spatial)


def _conv_output_channels(
    context: InferenceContext,
    value: Value,
    weight: Value,
    transposed: bool,
) -> int:
    group = _int_attribute(context, "group")
    if transposed:
        if value.shape[1] != weight.shape[0]:
            context.fail("input channels must match the first weight dimension")
        return weight.shape[1] * group
    if value.shape[1] != weight.shape[1] * group:
        context.fail("input channels must equal weight channels times group")
    if weight.shape[0] % group:
        context.fail("output channels must be divisible by group")
    return weight.shape[0]


def _conv_spatial_shape(
    context: InferenceContext,
    input_shape: Shape,
    kernel: tuple[int, ...],
    dilations: tuple[int, ...],
    strides: tuple[int, ...],
) -> Shape:
    spatial_rank = len(input_shape)
    auto_pad = context.attributes["auto_pad"]
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        return tuple(
            ceil(size / strides[index]) for index, size in enumerate(input_shape)
        )
    pads = (
        (0,) * (spatial_rank * 2)
        if auto_pad == "VALID"
        else _pads(context, spatial_rank)
    )
    return tuple(
        floor(
            (
                size
                + pads[index]
                + pads[index + spatial_rank]
                - dilations[index] * (kernel[index] - 1)
                - 1
            )
            / strides[index]
            + 1
        )
        for index, size in enumerate(input_shape)
    )


def _conv_transpose_spatial_shape(
    context: InferenceContext,
    input_shape: Shape,
    kernel: tuple[int, ...],
    dilations: tuple[int, ...],
    strides: tuple[int, ...],
) -> Shape:
    spatial_rank = len(input_shape)
    output_padding = _spatial_attribute(
        context,
        "output_padding",
        spatial_rank,
        (0,) * spatial_rank,
    )
    for index, padding in enumerate(output_padding):
        if padding >= max(strides[index], dilations[index]):
            context.fail(
                "attribute 'output_padding' must be smaller than stride or dilation"
            )
    if "output_shape" in context.attributes:
        output_shape = _spatial_attribute(context, "output_shape", spatial_rank)
        total_padding = tuple(
            strides[index] * (input_shape[index] - 1)
            + output_padding[index]
            + dilations[index] * (kernel[index] - 1)
            + 1
            - output_shape[index]
            for index in range(spatial_rank)
        )
        if any(padding < 0 for padding in total_padding):
            context.fail("attribute 'output_shape' would require negative padding")
        return output_shape
    auto_pad = context.attributes["auto_pad"]
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        return tuple(size * strides[index] for index, size in enumerate(input_shape))
    pads = (
        (0,) * (spatial_rank * 2)
        if auto_pad == "VALID"
        else _pads(context, spatial_rank)
    )
    return tuple(
        strides[index] * (size - 1)
        + output_padding[index]
        + dilations[index] * (kernel[index] - 1)
        + 1
        - pads[index]
        - pads[index + spatial_rank]
        for index, size in enumerate(input_shape)
    )


def _pool_shape(context: InferenceContext) -> Shape:
    value = context.input(0)
    if len(value.shape) < 3:
        context.fail("pool input must have rank at least 3")
    spatial_rank = len(value.shape) - 2
    kernel = _spatial_attribute(context, "kernel_shape", spatial_rank)
    dilations = _spatial_attribute(
        context,
        "dilations",
        spatial_rank,
        (1,) * spatial_rank,
    )
    strides = _spatial_attribute(
        context,
        "strides",
        spatial_rank,
        (1,) * spatial_rank,
    )
    pads = _pads(context, spatial_rank)
    auto_pad = context.attributes["auto_pad"]
    if auto_pad != "NOTSET" and "pads" in context.attributes:
        context.fail("attributes 'auto_pad' and 'pads' cannot both be specified")
    use_ceil = bool(_int_attribute(context, "ceil_mode"))
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        spatial = tuple(
            ceil(size / strides[index]) for index, size in enumerate(value.shape[2:])
        )
    elif auto_pad == "VALID":
        spatial = tuple(
            ceil((size - dilations[index] * (kernel[index] - 1)) / strides[index])
            for index, size in enumerate(value.shape[2:])
        )
    else:
        output: list[int] = []
        for index, size in enumerate(value.shape[2:]):
            numerator = (
                size
                + pads[index]
                + pads[index + spatial_rank]
                - dilations[index] * (kernel[index] - 1)
                - 1
            )
            dimension = (
                ceil(numerator / strides[index] + 1)
                if use_ceil
                else floor(numerator / strides[index] + 1)
            )
            if use_ceil and (dimension - 1) * strides[index] >= size + pads[index]:
                dimension -= 1
            output.append(dimension)
        spatial = tuple(output)
    if any(dimension < 0 for dimension in spatial):
        context.fail("attributes produce a negative output dimension")
    return (*value.shape[:2], *spatial)


def _validate_quantization_scale(
    context: InferenceContext,
    input_shape: Shape,
    scale_index: int,
    zero_point_index: int,
) -> None:
    scale = context.input(scale_index)
    expected: Shape
    if scale.shape == ():
        expected = ()
    else:
        axis = _normalize_axis(
            context,
            _int_attribute(context, "axis"),
            len(input_shape),
        )
        expected = (input_shape[axis],)
        if scale.shape != expected:
            context.fail(
                f"scale input must be scalar or have shape {expected}, got "
                f"{scale.shape}"
            )
    if (
        len(context.inputs) > zero_point_index
        and context.inputs[zero_point_index] is not None
        and context.input(zero_point_index).shape != expected
    ):
        context.fail("scale and zero-point inputs must have equal shapes")


def _validate_matmul_parameter(
    context: InferenceContext,
    operand_index: int,
    parameter_index: int,
    *,
    left_operand: bool,
) -> None:
    if (
        len(context.inputs) <= parameter_index
        or context.inputs[parameter_index] is None
    ):
        return
    operand = context.input(operand_index)
    parameter = context.input(parameter_index)
    if parameter.shape in ((), (1,)):
        return
    if len(operand.shape) < 2:
        context.fail(
            f"input {_input_name(context.operator, parameter_index)!r} must be scalar "
            "when its matrix input has rank 1"
        )
    expected: Shape
    if len(operand.shape) == 2:
        axis = -2 if left_operand else -1
        expected = (operand.shape[axis],)
    elif left_operand:
        expected = (*operand.shape[:-2], operand.shape[-2], 1)
    else:
        expected = (*operand.shape[:-2], 1, operand.shape[-1])
    if parameter.shape != expected:
        context.fail(
            f"input {_input_name(context.operator, parameter_index)!r} must be scalar "
            f"or have shape {expected}"
        )


def _validate_parameter_pair(
    context: InferenceContext,
    scale_index: int,
    zero_point_index: int,
) -> None:
    if context.input(scale_index).shape != context.input(zero_point_index).shape:
        zero_point_name = _input_name(context.operator, zero_point_index)
        context.fail(
            f"inputs {_input_name(context.operator, scale_index)!r} and "
            f"{zero_point_name!r} must have equal shapes"
        )


def _validate_scalar_parameter(
    context: InferenceContext,
    index: int,
) -> None:
    if context.input(index).shape not in ((), (1,)):
        context.fail(f"input {_input_name(context.operator, index)!r} must be scalar")
