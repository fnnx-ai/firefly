from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from itertools import product
from math import erf, prod
from typing import Literal, Protocol, cast

import numpy as np

from firefly.ir.model import Array, AttributeValue, Value
from firefly.ir.spatial import grid_sample_kernel, resize_kernel


class _Body(Protocol):
    def run(self, inputs: Mapping[str, Array]) -> tuple[Array, ...]: ...


@dataclass(frozen=True, slots=True)
class NumpyKernelContext:
    op_type: str
    inputs: tuple[Array | None, ...]
    attributes: Mapping[str, AttributeValue]
    outputs: tuple[Value, ...]
    random_state: np.random.RandomState | None = None
    scope: Mapping[str, Array] = field(default_factory=dict)
    bodies: Mapping[str, _Body] = field(default_factory=dict)

    def input(self, index: int) -> Array:
        value = self.inputs[index]
        if value is None:
            raise ValueError(f"Required input at index {index} is omitted.")
        return value

    def int_attribute(self, name: str) -> int:
        value = self.attributes[name]
        if type(value) is not int:
            raise TypeError(f"Attribute {name!r} must be an integer.")
        return value

    def float_attribute(self, name: str) -> float:
        value = self.attributes[name]
        if type(value) is not float:
            raise TypeError(f"Attribute {name!r} must be a float.")
        return value

    def ints_attribute(self, name: str) -> tuple[int, ...]:
        value = self.attributes[name]
        if not isinstance(value, tuple) or any(type(item) is not int for item in value):
            raise TypeError(f"Attribute {name!r} must contain integers.")
        return cast(tuple[int, ...], value)

    def string_attribute(self, name: str) -> str:
        value = self.attributes[name]
        if type(value) is not str:
            raise TypeError(f"Attribute {name!r} must be a string.")
        return value


class NumpyKernel(Protocol):
    def __call__(self, context: NumpyKernelContext) -> tuple[Array, ...]: ...


def _elementwise(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    op_type = context.op_type
    unary = _UNARY_FUNCTIONS.get(op_type)
    if unary is not None:
        return (np.asarray(unary(value)),)
    binary = _BINARY_FUNCTIONS.get(op_type)
    if binary is not None:
        return (np.asarray(binary(value, context.input(1))),)
    return _special_elementwise(context)


def _special_elementwise(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    op_type = context.op_type
    if op_type == "Cast":
        result = value.astype(context.outputs[0].dtype.value)
    elif op_type == "Clip":
        minimum = _optional_scalar(context, 1)
        maximum = _optional_scalar(context, 2)
        result = (
            value
            if minimum is None and maximum is None
            else np.clip(value, minimum, maximum)
        )
    elif op_type == "Div":
        result = _divide(value, context.input(1))
    elif op_type == "Erf":
        result = np.fromiter(
            (erf(float(item)) for item in value.flat),
            dtype=np.float64,
            count=value.size,
        ).reshape(value.shape)
    elif op_type == "LeakyRelu":
        alpha = context.float_attribute("alpha")
        result = np.where(value >= 0, value, alpha * value)
    elif op_type == "Relu":
        result = np.maximum(value, 0)
    elif op_type == "Sigmoid":
        result = np.reciprocal(1 + np.exp(-value))
    elif op_type == "Where":
        result = np.where(value, context.input(1), context.input(2))
    else:
        raise RuntimeError(f"Missing special elementwise implementation for {op_type}.")
    return (np.asarray(result),)


def _divide(left: Array, right: Array) -> Array:
    if not np.issubdtype(left.dtype, np.integer):
        return np.asarray(np.divide(left, right))
    quotient = np.floor_divide(left, right)
    remainder = np.remainder(left, right)
    needs_adjustment = (remainder != 0) & ((left < 0) ^ (right < 0))
    return np.asarray(quotient + needs_adjustment.astype(quotient.dtype))


def _optional_scalar(
    context: NumpyKernelContext,
    index: int,
) -> bool | int | float | None:
    if index >= len(context.inputs) or context.inputs[index] is None:
        return None
    value: object = context.input(index).item()
    if isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"Input at index {index} must be a numeric scalar.")


def _einsum(context: NumpyKernelContext) -> tuple[Array, ...]:
    from firefly.ir.einsum import parse_equation

    operands = tuple(value for value in context.inputs if value is not None)
    equation = parse_equation(
        context.string_attribute("equation"), tuple(value.shape for value in operands)
    )
    return (np.asarray(np.einsum(equation.explicit, *operands)),)


def _matmul(context: NumpyKernelContext) -> tuple[Array, ...]:
    return (np.asarray(np.matmul(context.input(0), context.input(1))),)


def _gemm(context: NumpyKernelContext) -> tuple[Array, ...]:
    left = context.input(0)
    right = context.input(1)
    if context.attributes["transA"]:
        left = left.T
    if context.attributes["transB"]:
        right = right.T
    result = context.float_attribute("alpha") * np.matmul(left, right)
    beta = context.float_attribute("beta")
    if len(context.inputs) > 2 and context.inputs[2] is not None and beta != 0:
        result = result + beta * context.input(2)
    return (np.asarray(result),)


def _conv(context: NumpyKernelContext) -> tuple[Array, ...]:
    bias = (
        context.input(2)
        if len(context.inputs) > 2 and context.inputs[2] is not None
        else None
    )
    result = _convolve(
        context.input(0),
        context.input(1),
        bias,
        context,
        accumulator_dtype=context.input(0).dtype,
    )
    return (result.astype(context.input(0).dtype, copy=False),)


def _convolve(
    value: Array,
    weight: Array,
    bias: Array | None,
    context: NumpyKernelContext,
    *,
    accumulator_dtype: np.dtype[np.generic],
) -> Array:
    spatial_rank = value.ndim - 2
    kernel = _spatial_attribute(
        context,
        "kernel_shape",
        spatial_rank,
        tuple(weight.shape[2:]),
    )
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
    output_shape = context.outputs[0].shape
    pads = _forward_pads(
        context,
        value.shape[2:],
        kernel,
        dilations,
        strides,
        output_shape[2:],
    )
    group = context.int_attribute("group")
    result = np.empty(output_shape, dtype=accumulator_dtype)
    if not result.size:
        return result

    windows = _spatial_windows(value, kernel, dilations, strides, pads)
    # Pack one image at a time as [group, channel * kernel, output position].
    axes = tuple(range(2, value.ndim))
    patches = windows.transpose(0, 1, *(axis + spatial_rank for axis in axes), *axes)
    features = prod(weight.shape[1:])
    filters = weight.reshape(group, weight.shape[0] // group, features)
    positions = prod(output_shape[2:])
    for batch, image in enumerate(patches):
        columns = image.reshape(group, features, positions)
        result[batch] = (filters @ columns).reshape(output_shape[1:])
    if bias is not None:
        result += bias.reshape(1, bias.size, *((1,) * spatial_rank))
    return result


def _spatial_windows(
    value: Array,
    kernel: tuple[int, ...],
    dilations: tuple[int, ...],
    strides: tuple[int, ...],
    pads: tuple[int, ...],
) -> Array:
    rank = len(kernel)
    if any(pads):
        widths = tuple(zip(pads[:rank], pads[rank:], strict=True))
        value = np.pad(value, ((0, 0), (0, 0), *widths))
    extent = tuple((k - 1) * d + 1 for k, d in zip(kernel, dilations, strict=True))
    windows = np.lib.stride_tricks.sliding_window_view(
        value, extent, axis=tuple(range(2, value.ndim))
    )
    slices = tuple(slice(None, None, step) for step in (*strides, *dilations))
    return windows[(slice(None), slice(None), *slices)]


def _conv_transpose(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    weight = context.input(1)
    spatial_rank = value.ndim - 2
    kernel = _spatial_attribute(
        context,
        "kernel_shape",
        spatial_rank,
        tuple(weight.shape[2:]),
    )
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
    output_padding = _spatial_attribute(
        context,
        "output_padding",
        spatial_rank,
        (0,) * spatial_rank,
    )
    pads = _transposed_pads(
        context,
        value.shape[2:],
        kernel,
        dilations,
        strides,
        output_padding,
        context.outputs[0].shape[2:],
    )
    group = context.int_attribute("group")
    batch, channels, *spatial = value.shape
    result = np.zeros(context.outputs[0].shape, dtype=value.dtype)
    grouped = value.reshape(batch, group, channels // group, prod(spatial))
    filters = weight.reshape(group, channels // group, weight.shape[1], *kernel)
    for position in np.ndindex(kernel):
        # One matrix product covers every input position at this kernel offset.
        source: list[slice] = [slice(None), slice(None)]
        target: list[slice] = [slice(None), slice(None)]
        for axis, index in enumerate(position):
            offset = index * dilations[axis] - pads[axis]
            step = strides[axis]
            first = max(0, -(offset // step))
            end = (result.shape[axis + 2] - 1 - offset) // step + 1
            last = max(first, min(spatial[axis], end))
            source.append(slice(first, last))
            target.append(slice(first * step + offset, last * step + offset, step))
        matrix = filters[(..., *position)].swapaxes(1, 2)
        block = (matrix @ grouped).reshape(batch, result.shape[1], *spatial)
        result[tuple(target)] += block[tuple(source)]

    if len(context.inputs) > 2 and context.inputs[2] is not None:
        bias = context.input(2).reshape(
            (1, context.input(2).size, *((1,) * spatial_rank))
        )
        result += bias
    return (result,)


def _pool(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    spatial_rank = value.ndim - 2
    kernel = context.ints_attribute("kernel_shape")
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
    pads = _forward_pads(
        context,
        value.shape[2:],
        kernel,
        dilations,
        strides,
        context.outputs[0].shape[2:],
    )
    if context.op_type == "AveragePool":
        return (
            _average_pool(
                value,
                context.outputs[0].shape,
                kernel,
                dilations,
                strides,
                pads,
                bool(context.int_attribute("count_include_pad")),
            ),
        )
    return _max_pool(value, context, kernel, dilations, strides, pads)


def _average_pool(
    value: Array,
    output_shape: tuple[int, ...],
    kernel: tuple[int, ...],
    dilations: tuple[int, ...],
    strides: tuple[int, ...],
    pads: tuple[int, ...],
    count_include_pad: bool,
) -> Array:
    if not prod(output_shape):
        return np.empty(output_shape, dtype=value.dtype)
    rank = len(kernel)
    axes = tuple(range(-rank, 0))
    # Ceil-mode windows can extend past the explicit pads. Those extra
    # positions never contribute to the divisor, even with count_include_pad.
    ends = tuple(
        max(
            pads[i + rank],
            (output_shape[i + 2] - 1) * strides[i]
            + (kernel[i] - 1) * dilations[i]
            + 1
            - value.shape[i + 2]
            - pads[i],
        )
        for i in range(rank)
    )
    padded = (*pads[:rank], *ends)
    region = (slice(None), slice(None), *(slice(size) for size in output_shape[2:]))
    windows = _spatial_windows(value, kernel, dilations, strides, padded)[region]
    if not any(padded) or (count_include_pad and ends == pads[rank:]):
        return np.asarray(windows.mean(axis=axes))

    valid_shape = value.shape[2:]
    if count_include_pad:
        valid_shape = tuple(
            size + pads[i] + pads[i + rank] for i, size in enumerate(valid_shape)
        )
        padded = (0,) * rank + tuple(ends[i] - pads[i + rank] for i in range(rank))
    valid = np.ones((1, 1, *valid_shape), dtype=bool)
    mask = _spatial_windows(valid, kernel, dilations, strides, padded)[region]
    total = windows.sum(axis=axes)
    np.divide(total, mask.sum(axis=axes), out=total)
    return np.asarray(total)


def _max_pool(
    value: Array,
    context: NumpyKernelContext,
    kernel: tuple[int, ...],
    dilations: tuple[int, ...],
    strides: tuple[int, ...],
    pads: tuple[int, ...],
) -> tuple[Array, ...]:
    output_shape = context.outputs[0].shape
    result = np.full(output_shape, _lowest(value.dtype), dtype=value.dtype)
    indices = np.full(output_shape, -1, dtype=np.int64)
    spatial_rank = len(kernel)
    spatial_shape = value.shape[2:]
    storage_order = context.int_attribute("storage_order")

    for batch, channel in product(range(value.shape[0]), range(value.shape[1])):
        for output_index in np.ndindex(output_shape[2:]):
            selected_index: tuple[int, ...] | None = None
            for kernel_index in np.ndindex(kernel):
                input_index = tuple(
                    output_index[axis] * strides[axis]
                    - pads[axis]
                    + kernel_index[axis] * dilations[axis]
                    for axis in range(spatial_rank)
                )
                if not _inside(input_index, spatial_shape):
                    continue
                item = value[(batch, channel, *input_index)]
                target = (batch, channel, *output_index)
                if selected_index is None or item > result[target]:
                    result[target] = item
                    selected_index = input_index
            if selected_index is not None:
                base = (batch * value.shape[1] + channel) * int(np.prod(spatial_shape))
                order: Literal["C", "F"] = "C" if storage_order == 0 else "F"
                indices[(batch, channel, *output_index)] = base + int(
                    np.ravel_multi_index(selected_index, spatial_shape, order=order)
                )
    return (result,) if len(context.outputs) == 1 else (result, indices)


def _global_average_pool(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    axes = tuple(range(2, value.ndim))
    return (np.asarray(np.mean(value, axis=axes, keepdims=True, dtype=value.dtype)),)


def _max_unpool(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    indices = context.input(1)
    spatial_rank = value.ndim - 2
    kernel = context.ints_attribute("kernel_shape")
    strides = _spatial_attribute(
        context,
        "strides",
        spatial_rank,
        (1,) * spatial_rank,
    )
    pads = _spatial_attribute(
        context,
        "pads",
        2 * spatial_rank,
        (0,) * (2 * spatial_rank),
    )
    inferred_shape = (
        *value.shape[:2],
        *(
            strides[axis] * (value.shape[axis + 2] - 1)
            + kernel[axis]
            - pads[axis]
            - pads[axis + spatial_rank]
            for axis in range(spatial_rank)
        ),
    )
    inferred = np.zeros(inferred_shape, dtype=value.dtype)
    inferred.flat[indices.flat] = value.flat
    if inferred_shape == context.outputs[0].shape:
        return (inferred,)
    result = np.zeros(context.outputs[0].shape, dtype=value.dtype)
    slices = tuple(
        slice(0, min(inferred_size, output_size))
        for inferred_size, output_size in zip(
            inferred_shape,
            context.outputs[0].shape,
            strict=True,
        )
    )
    result[slices] = inferred[slices]
    return (result,)


def _spatial_attribute(
    context: NumpyKernelContext,
    name: str,
    length: int,
    default: tuple[int, ...],
) -> tuple[int, ...]:
    if name not in context.attributes:
        return default
    values = context.ints_attribute(name)
    if len(values) != length:
        raise ValueError(f"Attribute {name!r} must contain {length} values.")
    return values


def _forward_pads(
    context: NumpyKernelContext,
    input_shape: tuple[int, ...],
    kernel: tuple[int, ...],
    dilations: tuple[int, ...],
    strides: tuple[int, ...],
    output_shape: tuple[int, ...],
) -> tuple[int, ...]:
    spatial_rank = len(input_shape)
    auto_pad = context.string_attribute("auto_pad")
    if auto_pad == "NOTSET":
        return _spatial_attribute(
            context,
            "pads",
            2 * spatial_rank,
            (0,) * (2 * spatial_rank),
        )
    if auto_pad == "VALID":
        return (0,) * (2 * spatial_rank)

    totals = tuple(
        max(
            (output_shape[axis] - 1) * strides[axis]
            + (kernel[axis] - 1) * dilations[axis]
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


def _transposed_pads(
    context: NumpyKernelContext,
    input_shape: tuple[int, ...],
    kernel: tuple[int, ...],
    dilations: tuple[int, ...],
    strides: tuple[int, ...],
    output_padding: tuple[int, ...],
    output_shape: tuple[int, ...],
) -> tuple[int, ...]:
    spatial_rank = len(input_shape)
    auto_pad = context.string_attribute("auto_pad")
    if "output_shape" not in context.attributes and auto_pad not in (
        "SAME_UPPER",
        "SAME_LOWER",
    ):
        return _spatial_attribute(
            context,
            "pads",
            2 * spatial_rank,
            (0,) * (2 * spatial_rank),
        )
    totals = tuple(
        strides[axis] * (input_shape[axis] - 1)
        + output_padding[axis]
        + (kernel[axis] - 1) * dilations[axis]
        + 1
        - output_shape[axis]
        for axis in range(spatial_rank)
    )
    if auto_pad == "SAME_UPPER":
        heads = tuple(total // 2 for total in totals)
    else:
        heads = tuple(total - total // 2 for total in totals)
    return (*heads, *(total - head for total, head in zip(totals, heads, strict=True)))


def _inside(index: tuple[int, ...], shape: tuple[int, ...]) -> bool:
    return all(0 <= item < shape[axis] for axis, item in enumerate(index))


def _lowest(dtype: np.dtype[np.generic]) -> int | float:
    if dtype == np.dtype(np.int8):
        return -128
    if dtype == np.dtype(np.uint8):
        return 0
    return -np.inf


def _normalization(context: NumpyKernelContext) -> tuple[Array, ...]:
    if context.op_type == "BatchNormalization":
        return _batch_normalization(context)
    if context.op_type == "Dropout":
        return _dropout(context)
    if context.op_type == "LayerNormalization":
        return _layer_normalization(context)
    if context.op_type in ("LogSoftmax", "Softmax"):
        return _softmax(context)
    if context.op_type == "SoftmaxCrossEntropyLoss":
        return _softmax_cross_entropy(context)
    raise RuntimeError(f"Missing normalization implementation for {context.op_type}.")


def _batch_normalization(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    scale = context.input(1)
    bias = context.input(2)
    input_mean = context.input(3)
    input_variance = context.input(4)
    epsilon = context.float_attribute("epsilon")
    spatial_shape = (
        (1,) if value.ndim == 1 else (1, value.shape[1], *((1,) * (value.ndim - 2)))
    )

    if context.int_attribute("training_mode"):
        axes = (0,) if value.ndim == 1 else (0, *range(2, value.ndim))
        mean = np.mean(value, axis=axes, dtype=value.dtype)
        variance = np.var(value, axis=axes, dtype=value.dtype)
        momentum = context.float_attribute("momentum")
        running_mean = input_mean * momentum + mean * (1 - momentum)
        running_variance = input_variance * momentum + variance * (1 - momentum)
    else:
        mean = input_mean
        variance = input_variance

    result = (
        scale.reshape(spatial_shape)
        * (value - mean.reshape(spatial_shape))
        / np.sqrt(variance.reshape(spatial_shape) + epsilon)
        + bias.reshape(spatial_shape)
    ).astype(value.dtype)
    if not context.int_attribute("training_mode"):
        return (result,)
    return (
        result,
        running_mean.astype(input_mean.dtype),
        running_variance.astype(input_variance.dtype),
    )


def _dropout(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    ratio_value = (
        context.input(1)
        if len(context.inputs) > 1 and context.inputs[1] is not None
        else np.asarray(0.5, dtype=value.dtype)
    )
    ratio = float(ratio_value.item())
    training = (
        bool(context.input(2).item())
        if len(context.inputs) > 2 and context.inputs[2] is not None
        else False
    )
    if not training:
        mask = np.ones(value.shape, dtype=np.bool_)
        return (value,) if len(context.outputs) == 1 else (value, mask)
    if not 0 <= ratio < 1:
        raise ValueError(f"Dropout ratio must be in [0, 1), got {ratio}.")
    if ratio == 0:
        mask = np.ones(value.shape, dtype=np.bool_)
        return (value,) if len(context.outputs) == 1 else (value, mask)

    random_state = context.random_state
    if random_state is None:
        seed_value = context.attributes.get("seed")
        seed = seed_value if type(seed_value) is int else None
        random_state = np.random.RandomState(seed)
    random_mask = np.asarray(
        random_state.uniform(0, 1, value.shape) >= ratio,
        dtype=np.bool_,
    )
    scale = np.asarray(1, dtype=ratio_value.dtype) / (
        np.asarray(1, dtype=ratio_value.dtype) - ratio_value
    )
    result = (random_mask * value * scale).astype(value.dtype)
    return (result,) if len(context.outputs) == 1 else (result, random_mask)


def _layer_normalization(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    axis = context.int_attribute("axis") % value.ndim
    axes = tuple(range(axis, value.ndim))
    stashed = value.astype(np.float32)
    mean = np.mean(stashed, axis=axes, keepdims=True, dtype=np.float32)
    variance = np.mean(
        np.square(stashed - mean),
        axis=axes,
        keepdims=True,
        dtype=np.float32,
    )
    inverse_standard_deviation = np.reciprocal(
        np.sqrt(variance + context.float_attribute("epsilon"))
    )
    result = (stashed - mean) * inverse_standard_deviation * context.input(1)
    if len(context.inputs) > 2 and context.inputs[2] is not None:
        result = result + context.input(2)
    outputs: list[Array] = [result.astype(value.dtype)]
    if len(context.outputs) > 1:
        outputs.append(mean.astype(np.float32))
    if len(context.outputs) > 2:
        outputs.append(inverse_standard_deviation.astype(np.float32))
    return tuple(outputs)


def _softmax(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    if value.size == 0:
        return (value,)
    axis = context.int_attribute("axis")
    shifted = value - np.max(value, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    if context.op_type == "LogSoftmax":
        result = shifted - np.log(
            np.sum(exponentials, axis=axis, keepdims=True, dtype=value.dtype)
        )
    else:
        result = exponentials / np.sum(
            exponentials,
            axis=axis,
            keepdims=True,
            dtype=value.dtype,
        )
    return (np.asarray(result, dtype=value.dtype),)


def _softmax_cross_entropy(context: NumpyKernelContext) -> tuple[Array, ...]:
    scores = context.input(0)
    labels = context.input(1)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    log_probabilities = shifted - np.log(
        np.sum(np.exp(shifted), axis=1, keepdims=True, dtype=scores.dtype)
    )
    ignore_value = context.attributes.get("ignore_index")
    ignore_index = ignore_value if type(ignore_value) is int else None
    valid = np.ones(labels.shape, dtype=np.bool_)
    if ignore_index is not None:
        valid = labels != ignore_index
    invalid = valid & ((labels < 0) | (labels >= scores.shape[1]))
    if np.any(invalid):
        raise ValueError("labels must name a class or equal ignore_index")
    safe_labels = np.where(valid, labels, 0)
    selected = np.take_along_axis(
        log_probabilities,
        np.expand_dims(safe_labels, axis=1),
        axis=1,
    ).squeeze(axis=1)
    losses = np.where(valid, -selected, 0).astype(scores.dtype)

    denominator: int | float | np.generic = int(np.count_nonzero(valid))
    if len(context.inputs) > 2 and context.inputs[2] is not None:
        weights = context.input(2)
        selected_weights = np.where(valid, weights[safe_labels], 0)
        losses *= selected_weights
        denominator = np.sum(selected_weights, dtype=scores.dtype)

    reduction = context.string_attribute("reduction")
    if reduction == "sum":
        loss = np.asarray(np.sum(losses, dtype=scores.dtype), dtype=scores.dtype)
    elif reduction == "mean":
        loss = np.asarray(
            np.sum(losses, dtype=scores.dtype) / denominator,
            dtype=scores.dtype,
        )
    else:
        loss = losses
    if len(context.outputs) == 1:
        return (loss,)
    return (loss, log_probabilities.astype(scores.dtype))


def _reduction(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    axes = _reduction_axes(context)
    if axes == () and context.int_attribute("noop_with_empty_axes"):
        return (value,)
    keepdims = bool(context.int_attribute("keepdims"))
    op_type = context.op_type
    if op_type == "ReduceLogSumExp":
        result = _reduce_log_sum_exp(value, axes, keepdims, context.outputs[0].shape)
    elif op_type == "ReduceMax":
        result = _reduce_max(value, axes, keepdims, context.outputs[0].shape)
    elif op_type == "ReduceMean":
        if keepdims:
            result = np.mean(value, axis=axes, keepdims=True, dtype=value.dtype)
        else:
            result = np.mean(value, axis=axes, keepdims=False, dtype=value.dtype)
    elif op_type == "ReduceSum":
        if keepdims:
            result = np.sum(value, axis=axes, keepdims=True, dtype=value.dtype)
        else:
            result = np.sum(value, axis=axes, keepdims=False, dtype=value.dtype)
    else:
        raise RuntimeError(f"Missing reduction implementation for {op_type}.")
    return (np.asarray(result),)


def _reduction_axes(context: NumpyKernelContext) -> tuple[int, ...] | None:
    if len(context.inputs) < 2 or context.inputs[1] is None:
        return None
    axes = tuple(int(axis) for axis in context.input(1).flat)
    if not axes and not context.int_attribute("noop_with_empty_axes"):
        return None
    return axes


def _reduce_log_sum_exp(
    value: Array,
    axes: tuple[int, ...] | None,
    keepdims: bool,
    output_shape: tuple[int, ...],
) -> Array:
    if value.size == 0:
        return np.full(output_shape, -np.inf, dtype=value.dtype)
    finite_for_max = value.copy()
    finite_for_max[np.isinf(finite_for_max)] = -np.inf
    maximum = np.max(finite_for_max, axis=axes, keepdims=True)
    total = np.sum(
        np.exp(value - maximum),
        axis=axes,
        keepdims=True,
        dtype=value.dtype,
    )
    result = np.log(total) + maximum
    if not keepdims:
        result = np.squeeze(result, axis=axes)
    return np.asarray(result)


def _reduce_max(
    value: Array,
    axes: tuple[int, ...] | None,
    keepdims: bool,
    output_shape: tuple[int, ...],
) -> Array:
    if value.size:
        if keepdims:
            return np.asarray(np.max(value, axis=axes, keepdims=True))
        return np.asarray(np.max(value, axis=axes, keepdims=False))
    minimum: int | float
    if np.issubdtype(value.dtype, np.integer):
        minimum = int(np.iinfo(value.dtype).min)
    else:
        minimum = -np.inf
    return np.full(output_shape, minimum, dtype=value.dtype)


def _concat(context: NumpyKernelContext) -> tuple[Array, ...]:
    values = tuple(value for value in context.inputs if value is not None)
    return (
        np.asarray(
            np.concatenate(values, axis=context.int_attribute("axis")),
        ),
    )


def _expand(context: NumpyKernelContext) -> tuple[Array, ...]:
    requested = tuple(int(dimension) for dimension in context.input(1).flat)
    shape = np.broadcast_shapes(context.input(0).shape, requested)
    return (np.asarray(np.broadcast_to(context.input(0), shape)),)


def _flatten(context: NumpyKernelContext) -> tuple[Array, ...]:
    return (np.asarray(context.input(0).reshape(context.outputs[0].shape)),)


def _gather(context: NumpyKernelContext) -> tuple[Array, ...]:
    return (
        np.asarray(
            np.take(
                context.input(0),
                context.input(1),
                axis=context.int_attribute("axis"),
            )
        ),
    )


def _gather_elements(context: NumpyKernelContext) -> tuple[Array, ...]:
    data = context.input(0)
    indices = context.input(1)
    axis = context.int_attribute("axis") % data.ndim
    coordinates: list[Array] = [
        np.asarray(axis_indices) for axis_indices in np.indices(indices.shape)
    ]
    coordinates[axis] = indices
    return (np.asarray(data[tuple(coordinates)]),)


def _gather_nd(context: NumpyKernelContext) -> tuple[Array, ...]:
    data = context.input(0)
    indices = context.input(1)
    batch_dims = context.int_attribute("batch_dims")
    result = np.empty(context.outputs[0].shape, dtype=data.dtype)
    for index_prefix in np.ndindex(indices.shape[:-1]):
        data_index = (
            *index_prefix[:batch_dims],
            *(int(item) for item in indices[index_prefix]),
        )
        result[index_prefix] = data[data_index]
    return (result,)


def _pad(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    pads = tuple(int(pad) for pad in context.input(1).flat)
    if len(context.inputs) > 3 and context.inputs[3] is not None:
        axes = _normalize_axes(context.input(3), value.ndim)
    else:
        axes = tuple(range(value.ndim))
    count = len(axes)
    pad_width = [(0, 0)] * value.ndim
    slices = [slice(None)] * value.ndim
    for index, axis in enumerate(axes):
        before = pads[index]
        after = pads[index + count]
        start = max(-before, 0)
        stop = value.shape[axis] - max(-after, 0)
        slices[axis] = slice(start, stop)
        pad_width[axis] = (max(before, 0), max(after, 0))
    cropped = value[tuple(slices)]
    mode = _pad_mode(context)
    if mode == "constant":
        constant = _optional_scalar(context, 2)
        result = np.pad(
            cropped,
            pad_width,
            mode=mode,
            constant_values=0 if constant is None else constant,
        )
    else:
        result = np.pad(cropped, pad_width, mode=mode)
    return (np.asarray(result),)


def _reshape(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    requested = [int(dimension) for dimension in context.input(1).flat]
    if not context.int_attribute("allowzero"):
        requested = [
            value.shape[index] if dimension == 0 else dimension
            for index, dimension in enumerate(requested)
        ]
    return (np.asarray(value.reshape(requested)),)


def _scatter(context: NumpyKernelContext) -> tuple[Array, ...]:
    if context.op_type == "ScatterElements":
        return (_scatter_elements(context),)
    return (_scatter_nd(context),)


def _scatter_elements(context: NumpyKernelContext) -> Array:
    result = context.input(0).copy()
    indices = context.input(1)
    updates = context.input(2)
    axis = context.int_attribute("axis") % result.ndim
    reduction = context.string_attribute("reduction")
    for source_index in np.ndindex(indices.shape):
        target_index = list(source_index)
        target_index[axis] = int(indices[source_index])
        target = tuple(target_index)
        result[target] = _scatter_update(
            result[target], updates[source_index], reduction
        )
    return result


def _scatter_nd(context: NumpyKernelContext) -> Array:
    result = context.input(0).copy()
    indices = context.input(1)
    updates = context.input(2)
    reduction = context.string_attribute("reduction")
    for source_index in np.ndindex(indices.shape[:-1]):
        target = tuple(int(item) for item in indices[source_index])
        result[target] = _scatter_update(
            result[target], updates[source_index], reduction
        )
    return result


def _scatter_update(
    current: Array | np.generic,
    update: Array | np.generic,
    reduction: str,
) -> Array:
    current_array = np.asarray(current)
    update_array = np.asarray(update)
    if reduction == "add":
        return np.asarray(current_array + update_array)
    if reduction == "mul":
        return np.asarray(current_array * update_array)
    if reduction == "max":
        return np.asarray(np.maximum(current_array, update_array))
    if reduction == "min":
        return np.asarray(np.minimum(current_array, update_array))
    return update_array


def _shape(context: NumpyKernelContext) -> tuple[Array, ...]:
    start = context.int_attribute("start")
    end_value = context.attributes.get("end")
    if end_value is not None and type(end_value) is not int:
        raise TypeError("Attribute 'end' must be an integer.")
    end = end_value
    return (np.asarray(context.input(0).shape[slice(start, end)], dtype=np.int64),)


def _size(context: NumpyKernelContext) -> tuple[Array, ...]:
    return (np.asarray(context.input(0).size, dtype=np.int64),)


def _slice(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    starts = tuple(int(item) for item in context.input(1).flat)
    ends = tuple(int(item) for item in context.input(2).flat)
    if len(context.inputs) > 3 and context.inputs[3] is not None:
        axes = _normalize_axes(context.input(3), value.ndim)
    else:
        axes = tuple(range(len(starts)))
    if len(context.inputs) > 4 and context.inputs[4] is not None:
        steps = tuple(int(item) for item in context.input(4).flat)
    else:
        steps = (1,) * len(starts)
    slices = [slice(None)] * value.ndim
    for start, end, axis, step in zip(
        starts,
        ends,
        axes,
        steps,
        strict=True,
    ):
        slices[axis] = slice(start, end, step)
    return (np.asarray(value[tuple(slices)]),)


def _split(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    axis = context.int_attribute("axis")
    if len(context.inputs) > 1 and context.inputs[1] is not None:
        sizes = tuple(int(size) for size in context.input(1).flat)
    else:
        count = (
            context.int_attribute("num_outputs")
            if "num_outputs" in context.attributes
            else len(context.outputs)
        )
        chunk = (value.shape[axis] + count - 1) // count
        sizes = (chunk,) * (count - 1) + (value.shape[axis] - chunk * (count - 1),)
    boundaries = np.cumsum(np.asarray(sizes[:-1], dtype=np.int64))
    return tuple(np.asarray(part) for part in np.split(value, boundaries, axis=axis))


def _squeeze(context: NumpyKernelContext) -> tuple[Array, ...]:
    if len(context.inputs) > 1 and context.inputs[1] is not None:
        axes = _normalize_axes(context.input(1), context.input(0).ndim)
        return (np.asarray(np.squeeze(context.input(0), axis=axes)),)
    return (np.asarray(np.squeeze(context.input(0))),)


def _transpose(context: NumpyKernelContext) -> tuple[Array, ...]:
    permutation = context.attributes.get("perm")
    axes = None if permutation is None else context.ints_attribute("perm")
    return (np.asarray(np.transpose(context.input(0), axes=axes)),)


def _unsqueeze(context: NumpyKernelContext) -> tuple[Array, ...]:
    output_rank = context.input(0).ndim + context.input(1).size
    axes = _normalize_axes(context.input(1), output_rank)
    return (np.asarray(np.expand_dims(context.input(0), axis=axes)),)


def _normalize_axes(value: Array, rank: int) -> tuple[int, ...]:
    return tuple(int(axis) % rank for axis in value.flat)


def _pad_mode(
    context: NumpyKernelContext,
) -> Literal["constant", "reflect", "edge", "wrap"]:
    mode = context.string_attribute("mode")
    if mode not in ("constant", "reflect", "edge", "wrap"):
        raise ValueError(f"Unsupported padding mode {mode!r}.")
    return cast(Literal["constant", "reflect", "edge", "wrap"], mode)


def _boolean(context: NumpyKernelContext) -> tuple[Array, ...]:
    op_type = context.op_type
    if op_type == "And":
        result = np.logical_and(context.input(0), context.input(1))
    elif op_type == "ConstantOfShape":
        shape = tuple(int(dimension) for dimension in context.input(0).flat)
        attribute = context.attributes.get("value")
        if isinstance(attribute, np.ndarray):
            fill = attribute.item()
            dtype = attribute.dtype
        else:
            fill = 0
            dtype = np.dtype(np.float32)
        result = np.full(shape, fill, dtype=dtype)
    elif op_type == "Equal":
        result = np.equal(context.input(0), context.input(1))
    elif op_type == "Greater":
        result = np.greater(context.input(0), context.input(1))
    elif op_type == "Less":
        result = np.less(context.input(0), context.input(1))
    elif op_type == "Not":
        result = np.logical_not(context.input(0))
    elif op_type == "OneHot":
        result = _one_hot(context)
    else:
        raise RuntimeError(f"Missing boolean implementation for {op_type}.")
    return (np.asarray(result),)


def _one_hot(context: NumpyKernelContext) -> Array:
    indices = context.input(0)
    depth = int(context.input(1).item())
    values = context.input(2)
    axis = context.int_attribute("axis")
    if axis < 0:
        axis += indices.ndim + 1
    depth_range = np.arange(depth)
    left_shape = indices.shape[:axis]
    right_shape = indices.shape[axis:]
    targets_shape = (1,) * len(left_shape) + (depth,) + (1,) * len(right_shape)
    targets = depth_range.reshape(targets_shape)
    selected = np.mod(indices, depth).reshape((*left_shape, 1, *right_shape))
    hot = np.asarray(targets == selected, dtype=values.dtype)
    return np.asarray(hot * (values[1] - values[0]) + values[0])


def _top_k(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    count = int(context.input(1).item())
    axis = context.int_attribute("axis") % value.ndim
    largest = bool(context.int_attribute("largest"))
    axis_indices = np.indices(value.shape)[axis]
    tie_breakers = -axis_indices if largest else axis_indices
    sorted_indices = np.lexsort((tie_breakers, value), axis=axis)
    if largest:
        sorted_indices = np.flip(sorted_indices, axis=axis)
    selected = np.arange(count)
    top_indices = np.take(sorted_indices, selected, axis=axis)
    top_values = np.take_along_axis(value, top_indices, axis=axis)
    return (np.asarray(top_values), top_indices.astype(np.int64))


def _cumsum(context: NumpyKernelContext) -> tuple[Array, ...]:
    value = context.input(0)
    axis = int(context.input(1).item()) % value.ndim
    reverse = bool(context.int_attribute("reverse"))
    source = np.flip(value, axis=axis) if reverse else value
    result = np.cumsum(source, axis=axis, dtype=value.dtype)
    if context.int_attribute("exclusive"):
        shifted = np.zeros_like(result)
        source_slices = [slice(None)] * value.ndim
        target_slices = [slice(None)] * value.ndim
        source_slices[axis] = slice(0, -1)
        target_slices[axis] = slice(1, None)
        shifted[tuple(target_slices)] = result[tuple(source_slices)]
        result = shifted
    if reverse:
        result = np.flip(result, axis=axis)
    return (np.asarray(result),)


def _quantization(context: NumpyKernelContext) -> tuple[Array, ...]:
    if context.op_type == "QuantizeLinear":
        return (_quantize_linear(context),)
    if context.op_type == "DequantizeLinear":
        return (_dequantize_linear(context),)
    if context.op_type == "DynamicQuantizeLinear":
        return _dynamic_quantize_linear(context)
    if context.op_type == "MatMulInteger":
        return (_matmul_integer(context),)
    if context.op_type == "QLinearMatMul":
        return (_qlinear_matmul(context),)
    if context.op_type == "QLinearConv":
        return (_qlinear_conv(context),)
    raise RuntimeError(f"Missing quantization implementation for {context.op_type}.")


def _quantize_linear(context: NumpyKernelContext) -> Array:
    value = context.input(0)
    axis = context.int_attribute("axis") % value.ndim
    scale = _reshape_quant_parameter(context.input(1), value.ndim, axis)
    zero_point = (
        _reshape_quant_parameter(context.input(2), value.ndim, axis)
        if len(context.inputs) > 2 and context.inputs[2] is not None
        else 0
    )
    output_dtype = np.dtype(context.outputs[0].dtype.value)
    minimum, maximum = _quantized_limits(output_dtype)
    quantized = np.rint(value / scale).astype(np.int32) + zero_point
    return np.asarray(np.clip(quantized, minimum, maximum), dtype=output_dtype)


def _dequantize_linear(context: NumpyKernelContext) -> Array:
    value = context.input(0)
    axis = context.int_attribute("axis") % value.ndim
    scale = _reshape_quant_parameter(context.input(1), value.ndim, axis)
    zero_point = (
        _reshape_quant_parameter(context.input(2), value.ndim, axis)
        if len(context.inputs) > 2 and context.inputs[2] is not None
        else 0
    )
    return ((value.astype(np.float32) - zero_point) * scale).astype(
        context.input(1).dtype
    )


def _dynamic_quantize_linear(
    context: NumpyKernelContext,
) -> tuple[Array, ...]:
    value = context.input(0)
    maximum = np.float32(max(0, float(np.max(value))))
    minimum = np.float32(min(0, float(np.min(value))))
    scale = np.float32(1.0 if maximum == minimum else maximum - minimum) / np.float32(
        255
    )
    zero_point = np.uint8(np.rint(np.clip(-minimum / scale, 0, 255)))
    quantized = np.clip(np.rint(value / scale) + zero_point, 0, 255).astype(np.uint8)
    return (
        quantized,
        np.asarray(scale, dtype=np.float32),
        np.asarray(zero_point, dtype=np.uint8),
    )


def _matmul_integer(context: NumpyKernelContext) -> Array:
    left = context.input(0).astype(np.int32)
    right = context.input(1).astype(np.int32)
    if len(context.inputs) > 2 and context.inputs[2] is not None:
        left = left - _reshape_matmul_parameter(
            context.input(2),
            left,
            left_operand=True,
        )
    if len(context.inputs) > 3 and context.inputs[3] is not None:
        right = right - _reshape_matmul_parameter(
            context.input(3),
            right,
            left_operand=False,
        )
    return _integer_matmul(left, right)


def _reshape_matmul_parameter(
    parameter: Array,
    operand: Array,
    *,
    left_operand: bool,
) -> Array:
    if parameter.ndim != 1 or operand.ndim < 2:
        return parameter
    if left_operand:
        return parameter.reshape((*((1,) * (operand.ndim - 2)), -1, 1))
    return parameter.reshape((*((1,) * (operand.ndim - 2)), 1, -1))


def _integer_matmul(left: Array, right: Array) -> Array:
    accumulator = np.matmul(left.astype(np.float64), right.astype(np.float64))
    return _wrap_int32(accumulator)


def _wrap_int32(value: Array) -> Array:
    return np.asarray(value, dtype=np.int64).astype(np.int32)


def _qlinear_matmul(context: NumpyKernelContext) -> Array:
    left_input = context.input(0)
    right_input = context.input(3)
    left = left_input.astype(np.int32) - _reshape_matmul_parameter(
        context.input(2).astype(np.int32),
        left_input,
        left_operand=True,
    )
    right = right_input.astype(np.int32) - _reshape_matmul_parameter(
        context.input(5).astype(np.int32),
        right_input,
        left_operand=False,
    )
    accumulator = _integer_matmul(left, right)
    left_scale = _reshape_matmul_parameter(
        context.input(1),
        left_input,
        left_operand=True,
    )
    right_scale = _reshape_matmul_parameter(
        context.input(4),
        right_input,
        left_operand=False,
    )
    multiplier = left_scale * right_scale / context.input(6)
    return _requantize(
        accumulator,
        multiplier,
        context.input(7),
        np.dtype(context.outputs[0].dtype.value),
    )


def _qlinear_conv(context: NumpyKernelContext) -> Array:
    value = context.input(0).astype(np.int32) - context.input(2).astype(np.int32)
    weight = context.input(3).astype(np.int32)
    weight_zero_point = context.input(5).astype(np.int32)
    if weight_zero_point.ndim == 1:
        weight_zero_point = weight_zero_point.reshape(
            (weight_zero_point.size, *((1,) * (weight.ndim - 1)))
        )
    weight = weight - weight_zero_point
    bias = (
        context.input(8).astype(np.float64)
        if len(context.inputs) > 8 and context.inputs[8] is not None
        else None
    )
    accumulator = _convolve(
        value.astype(np.float64),
        weight.astype(np.float64),
        bias,
        context,
        accumulator_dtype=np.dtype(np.float64),
    )
    accumulator = _wrap_int32(accumulator)
    weight_scale = context.input(4)
    if weight_scale.ndim == 1:
        weight_scale = weight_scale.reshape(
            (1, weight_scale.size, *((1,) * (value.ndim - 2)))
        )
    multiplier = context.input(1) * weight_scale / context.input(6)
    return _requantize(
        accumulator,
        multiplier,
        context.input(7),
        np.dtype(context.outputs[0].dtype.value),
    )


def _requantize(
    value: Array,
    multiplier: Array,
    zero_point: Array,
    dtype: np.dtype[np.generic],
) -> Array:
    minimum, maximum = _quantized_limits(dtype)
    result = np.rint(value * multiplier) + zero_point
    return np.asarray(np.clip(result, minimum, maximum), dtype=dtype)


def _quantized_limits(dtype: np.dtype[np.generic]) -> tuple[int, int]:
    if dtype == np.dtype(np.int8):
        return -128, 127
    if dtype == np.dtype(np.uint8):
        return 0, 255
    raise TypeError(f"Unsupported quantized dtype {dtype}.")


def _reshape_quant_parameter(
    parameter: Array,
    rank: int,
    axis: int,
) -> Array:
    if parameter.ndim == 0:
        return parameter
    shape = [1] * rank
    shape[axis] = parameter.size
    return parameter.reshape(shape)


_ELEMENTWISE_OPERATORS = (
    "Abs",
    "Add",
    "Cast",
    "Clip",
    "Cos",
    "Div",
    "Erf",
    "Exp",
    "Identity",
    "LeakyRelu",
    "Log",
    "Mul",
    "Neg",
    "Pow",
    "Reciprocal",
    "Relu",
    "Sigmoid",
    "Sign",
    "Sin",
    "Sqrt",
    "Sub",
    "Tanh",
    "Where",
)
_REDUCTION_OPERATORS = (
    "ReduceLogSumExp",
    "ReduceMax",
    "ReduceMean",
    "ReduceSum",
)
_BOOLEAN_OPERATORS = (
    "And",
    "ConstantOfShape",
    "Equal",
    "Greater",
    "Less",
    "Not",
    "OneHot",
)
_NORMALIZATION_OPERATORS = (
    "BatchNormalization",
    "Dropout",
    "LayerNormalization",
    "LogSoftmax",
    "Softmax",
    "SoftmaxCrossEntropyLoss",
)
_QUANTIZATION_OPERATORS = (
    "QuantizeLinear",
    "DequantizeLinear",
    "DynamicQuantizeLinear",
    "MatMulInteger",
    "QLinearMatMul",
    "QLinearConv",
)

_UNARY_FUNCTIONS: dict[str, Callable[[Array], object]] = {
    "Floor": np.floor,
    "Round": np.rint,
    "Abs": np.abs,
    "Cos": np.cos,
    "Exp": np.exp,
    "Identity": np.asarray,
    "Log": np.log,
    "Neg": np.negative,
    "Reciprocal": np.reciprocal,
    "Sign": np.sign,
    "Sin": np.sin,
    "Sqrt": np.sqrt,
    "Tanh": np.tanh,
}
_BINARY_FUNCTIONS: dict[str, Callable[[Array, Array], object]] = {
    "Add": np.add,
    "Mul": np.multiply,
    "Pow": np.power,
    "Sub": np.subtract,
}

_NUMPY_KERNELS: dict[str, NumpyKernel] = dict.fromkeys(
    _ELEMENTWISE_OPERATORS,
    _elementwise,
)
_NUMPY_KERNELS.update(dict.fromkeys(_REDUCTION_OPERATORS, _reduction))
_NUMPY_KERNELS.update(dict.fromkeys(_BOOLEAN_OPERATORS, _boolean))
_NUMPY_KERNELS.update(dict.fromkeys(_NORMALIZATION_OPERATORS, _normalization))
_NUMPY_KERNELS.update(dict.fromkeys(_QUANTIZATION_OPERATORS, _quantization))
_NUMPY_KERNELS.update(
    {
        "Floor": _elementwise,
        "Round": _elementwise,
        "GridSample": grid_sample_kernel,
        "Resize": resize_kernel,
        "AveragePool": _pool,
        "Concat": _concat,
        "Conv": _conv,
        "ConvTranspose": _conv_transpose,
        "CumSum": _cumsum,
        "Expand": _expand,
        "Flatten": _flatten,
        "Gather": _gather,
        "GatherElements": _gather_elements,
        "GatherND": _gather_nd,
        "Gemm": _gemm,
        "GlobalAveragePool": _global_average_pool,
        "Einsum": _einsum,
        "MatMul": _matmul,
        "MaxPool": _pool,
        "MaxUnpool": _max_unpool,
        "Pad": _pad,
        "Reshape": _reshape,
        "ScatterElements": _scatter,
        "ScatterND": _scatter,
        "Shape": _shape,
        "Size": _size,
        "Slice": _slice,
        "Split": _split,
        "Squeeze": _squeeze,
        "TopK": _top_k,
        "Transpose": _transpose,
        "Unsqueeze": _unsqueeze,
    }
)


def _control_flow(context: NumpyKernelContext) -> tuple[Array, ...]:
    from firefly.ir.control import control_numpy_kernels

    return control_numpy_kernels(context)


def numpy_kernel(op_type: str) -> NumpyKernel | None:
    if op_type in {"If", "Scan", "Loop"}:
        return _control_flow
    return _NUMPY_KERNELS.get(op_type)
