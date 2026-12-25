from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import product
from typing import TYPE_CHECKING, cast

import numpy as np

from firefly.ir.model import Array, AttributeValue, Node, Shape, Value

if TYPE_CHECKING:
    from firefly.ir.gradients import (
        BackwardGraphBuilder,
        InputGradients,
        OutputGradients,
    )
    from firefly.ir.inference import InferenceContext, ValueSpec
    from firefly.ir.numpy_kernels import NumpyKernelContext


def _axes(attributes: Mapping[str, AttributeValue], rank: int) -> tuple[int, ...]:
    axes = cast(tuple[int, ...], attributes.get("axes", tuple(range(rank))))
    if any(not -rank <= axis < rank for axis in axes):
        return ()
    return tuple(axis % rank for axis in axes)


def infer_resize(context: InferenceContext) -> tuple[ValueSpec, ...]:
    from firefly.ir.inference import ValueSpec

    source = context.input(0)
    shape = list(source.shape)
    axes = _axes(context.attributes, len(shape))
    if not axes or len(axes) != len(set(axes)):
        context.fail("expected unique, in-range axes")
    if any(size < 1 for size in shape):
        context.fail("input dimensions must be positive")
    scales = len(context.inputs) > 2 and context.inputs[2] is not None
    sizes = len(context.inputs) > 3 and context.inputs[3] is not None
    if scales == sizes:
        context.fail("exactly one of scales and sizes is required")
    values = context.constant(2 if scales else 3)
    if values.shape != (len(axes),) or not np.isfinite(values).all():
        context.fail("expected a finite vector with one element per axis")
    for axis, value in zip(axes, values, strict=True):
        shape[axis] = int(shape[axis] * value if scales else value)
        if shape[axis] <= 0:
            context.fail("output dimensions must be positive")
    return (ValueSpec(source.dtype, tuple(shape)),)


def infer_grid_sample(context: InferenceContext) -> tuple[ValueSpec, ...]:
    from firefly.ir.inference import ValueSpec

    source, grid = context.input(0), context.input(1)
    rank = len(source.shape)
    if rank not in (4, 5) or len(grid.shape) != rank:
        context.fail("input and grid must both have rank 4 or both have rank 5")
    if source.shape[0] != grid.shape[0] or grid.shape[-1] != rank - 2:
        context.fail("incompatible batch size or coordinate dimension")
    if any(size < 1 for size in (*source.shape, *grid.shape)):
        context.fail("input and grid dimensions must be positive")
    if source.dtype is not grid.dtype:
        context.fail("input and grid must have matching floating-point dtypes")
    if rank == 5 and context.attributes["mode"] == "cubic":
        context.fail("cubic sampling requires rank 4")
    return (ValueSpec(source.dtype, (*source.shape[:2], *grid.shape[1:-1])),)


def _positions(
    size: int, output: int, scale: float | None, transformation: str
) -> Array:
    positions = np.arange(output, dtype=np.float64)
    if transformation == "align_corners":
        return positions * (size - 1) / max(output - 1, 1)
    if transformation == "pytorch_half_pixel" and output == 1:
        return positions
    shift = 0.0 if transformation == "asymmetric" else 0.5
    # Keep integer ratios exact at nearest-neighbor ties.
    if scale is None:
        return (positions + shift) * size / output - shift
    return (positions + shift) / scale - shift


def _taps(
    positions: Array, mode: str, rounding: str, cubic: float
) -> tuple[Array, Array]:
    if mode == "nearest":
        rounded = {
            "floor": np.floor(positions),
            "ceil": np.ceil(positions),
            "round_prefer_floor": np.ceil(positions - 0.5),
            "round_prefer_ceil": np.floor(positions + 0.5),
            "even": np.rint(positions),
        }[rounding]
        return rounded[..., None].astype(np.int64), np.ones_like(rounded[..., None])
    offsets = (0, 1) if mode == "linear" else (-1, 0, 1, 2)
    indices = np.floor(positions).astype(np.int64)[..., None] + offsets
    distance = np.abs(positions[..., None] - indices)
    if mode == "linear":
        return indices, 1 - distance
    weights = np.where(
        distance <= 1,
        ((cubic + 2) * distance - (cubic + 3)) * distance**2 + 1,
        cubic * (((distance - 5) * distance + 8) * distance - 4),
    )
    return indices, weights


def _resize_plan(
    source: Shape,
    target: Shape,
    scales: Array | None,
    attributes: Mapping[str, AttributeValue],
) -> Iterator[tuple[int, Array, Array]]:
    for index, axis in enumerate(_axes(attributes, len(source))):
        size, output = source[axis], target[axis]
        scale = None if scales is None else float(scales[index])
        if scale == 1 or (scale is None and size == output):
            continue
        coords = _positions(
            size,
            output,
            scale,
            str(attributes.get("coordinate_transformation_mode", "half_pixel")),
        )
        indices, weights = _taps(
            coords,
            str(attributes.get("mode", "nearest")),
            str(attributes.get("nearest_mode", "round_prefer_floor")),
            cast(float, attributes.get("cubic_coeff_a", -0.75)),
        )
        yield axis, np.clip(indices, 0, size - 1), weights


def resize_kernel(context: NumpyKernelContext) -> tuple[Array, ...]:
    source = context.input(0)
    result = source
    for axis, indices, weights in _resize_plan(
        source.shape, context.outputs[0].shape, context.inputs[2], context.attributes
    ):
        if indices.shape[-1] == 1:
            result = np.take(result, indices[:, 0], axis=axis)
            continue
        samples = np.take(result, indices, axis=axis)
        weights = weights.reshape((*weights.shape, *((1,) * (source.ndim - axis - 1))))
        result = np.sum(samples * weights, axis=axis + 1)
    return (result.astype(source.dtype, copy=False),)


def resize_gradient(
    builder: BackwardGraphBuilder, node: Node, gradients: OutputGradients
) -> InputGradients:
    from firefly.ir.gradients import _input, _op, _upstream

    source = _input(node, 0)
    scales = builder.initializer_data(node.inputs[2])
    if node.inputs[2] is not None and scales is None:
        raise NotImplementedError("Resize gradients require constant scales.")
    result = _upstream(gradients)
    plan = _resize_plan(source.shape, result.shape, scales, node.attributes)
    # Transpose each separable interpolation pass by accumulating its taps.
    for axis, indices, weights in reversed(tuple(plan)):
        perm = list(range(len(source.shape)))
        perm[axis], perm[0] = perm[0], axis
        front = _op(builder, "Transpose", result, attributes={"perm": tuple(perm)})
        trailing = front.shape[1:]
        expanded = _op(builder, "Unsqueeze", front, builder.shape_value((1,)))
        coefficients = builder.add_initializer(
            weights.reshape((*weights.shape, *((1,) * len(trailing)))),
            dtype=source.dtype,
        )
        updates = _op(builder, "Mul", expanded, coefficients)
        summed = _op(
            builder,
            "ScatterND",
            builder.zeros_like(source, shape=(source.shape[axis], *trailing)),
            builder.add_initializer(indices[..., None]),
            updates,
            attributes={"reduction": "add"},
        )
        result = _op(builder, "Transpose", summed, attributes={"perm": tuple(perm)})
    return (result, *(None for _ in node.inputs[1:]))


def _sample_axis(
    position: Array, size: int, align: bool, mode: str, padding: str
) -> tuple[Array, Array]:
    extent = size - int(align)
    origin = 0.0 if align else -0.5
    coords = (position + 1) * extent * 0.5 + origin
    indices, weights = _taps(coords, mode, "even", -0.75)
    if padding == "zeros":
        weights *= (indices >= 0) & (indices < size)
    elif padding == "reflection" and extent:
        phase = (indices - origin) % (2 * extent)
        indices = (origin + extent - np.abs(phase - extent)).astype(np.int64)
    return np.clip(indices, 0, size - 1), weights


def grid_sample_kernel(context: NumpyKernelContext) -> tuple[Array, ...]:
    source, grid = context.input(0), context.input(1)
    mode = context.string_attribute("mode")
    padding = context.string_attribute("padding_mode")
    align = bool(context.int_attribute("align_corners"))
    axes = [
        _sample_axis(grid[..., -1 - i], size, align, mode, padding)
        for i, size in enumerate(source.shape[2:])
    ]
    batch = np.arange(source.shape[0]).reshape((-1, *((1,) * len(axes))))
    images = np.moveaxis(source, 1, -1)
    result = np.zeros((*grid.shape[:-1], source.shape[1]), dtype=source.dtype)
    for corner in product(range(axes[0][0].shape[-1]), repeat=len(axes)):
        indices = tuple(
            axis[0][..., index] for axis, index in zip(axes, corner, strict=True)
        )
        values = images[(batch, *indices)]
        for axis, index in zip(axes, corner, strict=True):
            values *= axis[1][..., index, None]
        result += values
    return (np.moveaxis(result, -1, 1),)


def _reflect(
    builder: BackwardGraphBuilder, indices: Value, sizes: Shape, align: bool
) -> Value:
    from firefly.ir.gradients import _op

    # A triangle wave implements repeated reflection across either pixel
    # centers (align_corners) or the edges half a pixel beyond them.
    width = np.maximum(1, np.asarray(sizes) - int(align))
    origin = builder.scalar(0.0 if align else -0.5, indices)
    center = builder.add_initializer(width, dtype=indices.dtype)
    period = builder.add_initializer(2 * width, dtype=indices.dtype)
    offset = _op(builder, "Sub", indices, origin)
    turns = _op(builder, "Floor", _op(builder, "Div", offset, period))
    phase = _op(builder, "Sub", offset, _op(builder, "Mul", turns, period))
    distance = _op(builder, "Abs", _op(builder, "Sub", phase, center))
    return _op(builder, "Sub", _op(builder, "Add", center, origin), distance)


def _polynomial(builder: BackwardGraphBuilder, x: Value, *coefficients: float) -> Value:
    from firefly.ir.gradients import _op

    result = builder.scalar(coefficients[0], x)
    for coefficient in coefficients[1:]:
        result = _op(builder, "Mul", result, x)
        if coefficient:
            result = _op(builder, "Add", result, builder.scalar(coefficient, x))
    return result


def _grid_weights(
    builder: BackwardGraphBuilder, coords: Value, indices: Value, mode: str
) -> tuple[Value, Value]:
    from firefly.ir.gradients import _op

    if mode == "nearest":
        return builder.ones_like(indices), builder.zeros_like(indices)
    delta = _op(builder, "Sub", coords, indices)
    distance = _op(builder, "Abs", delta)
    if mode == "linear":
        # At an integer knot use the right derivative, including the zero-weight tap.
        return (
            _op(builder, "Sub", builder.scalar(1, delta), distance),
            _op(
                builder,
                "Where",
                _op(builder, "Less", delta, builder.scalar(0, delta)),
                builder.scalar(1, delta),
                builder.scalar(-1, delta),
            ),
        )
    inside = _op(builder, "Less", distance, builder.scalar(1, delta))
    weights = _op(
        builder,
        "Where",
        inside,
        _polynomial(builder, distance, 1.25, -2.25, 0, 1),
        _polynomial(builder, distance, -0.75, 3.75, -6, 3),
    )
    derivative = _op(
        builder,
        "Where",
        inside,
        _polynomial(builder, distance, 3.75, -4.5, 0),
        _polynomial(builder, distance, -2.25, 7.5, -6),
    )
    return weights, _op(builder, "Mul", derivative, _op(builder, "Sign", delta))


def _grid_taps(
    builder: BackwardGraphBuilder, node: Node, grid: Value, sizes: Shape
) -> tuple[Value, Value, Value]:
    from firefly.ir.gradients import _op

    align = bool(node.attributes.get("align_corners", 0))
    mode = str(node.attributes.get("mode", "linear"))
    padding = node.attributes.get("padding_mode", "zeros")
    scale = builder.add_initializer(
        (np.asarray(sizes) - int(align)) / 2, dtype=grid.dtype
    )
    coords = _op(
        builder, "Mul", _op(builder, "Add", grid, builder.scalar(1, grid)), scale
    )
    if not align:
        coords = _op(builder, "Sub", coords, builder.scalar(0.5, grid))
    coords = _op(builder, "Unsqueeze", coords, builder.shape_value((-2,)))
    if mode == "nearest":
        indices = _op(builder, "Round", coords)
    else:
        taps = (0, 1) if mode == "linear" else (-1, 0, 1, 2)
        offsets = builder.add_initializer(
            tuple(product(taps, repeat=len(sizes))), dtype=grid.dtype
        )
        indices = _op(builder, "Add", _op(builder, "Floor", coords), offsets)
    weights, derivatives = _grid_weights(builder, coords, indices, mode)
    if padding == "reflection":
        indices = _reflect(builder, indices, sizes, align)
    maximum = builder.add_initializer(np.asarray(sizes) - 1, dtype=grid.dtype)
    zero = builder.scalar(0, grid)
    low = _op(builder, "Where", _op(builder, "Less", indices, zero), zero, indices)
    fixed = _op(builder, "Where", _op(builder, "Greater", low, maximum), maximum, low)
    if padding == "zeros":
        valid = _op(builder, "Equal", fixed, indices)
        weights = _op(builder, "Where", valid, weights, zero)
        derivatives = _op(builder, "Where", valid, derivatives, zero)
    elif mode == "linear":
        center = (
            coords if padding == "border" else _reflect(builder, coords, sizes, align)
        )
        interior = _op(
            builder,
            "And",
            _op(builder, "Greater", center, zero),
            _op(builder, "Less", center, maximum),
        )
        derivatives = _op(builder, "Where", interior, derivatives, zero)
    return (
        _op(builder, "Cast", fixed, attributes={"to": 7}),
        weights,
        _op(builder, "Mul", derivatives, scale),
    )


def _components(builder: BackwardGraphBuilder, value: Value) -> tuple[Value, ...]:
    from firefly.ir.gradients import _op

    return tuple(
        _op(
            builder,
            "Gather",
            value,
            builder.shape_value((axis,)),
            attributes={"axis": -1},
        )
        for axis in range(value.shape[-1])
    )


def _product(builder: BackwardGraphBuilder, factors: tuple[Value, ...]) -> Value:
    from firefly.ir.gradients import _op

    result = factors[0]
    for factor in factors[1:]:
        result = _op(builder, "Mul", result, factor)
    return result


def grid_sample_gradient(
    builder: BackwardGraphBuilder, node: Node, gradients: OutputGradients
) -> InputGradients:
    from firefly.ir.gradients import _input, _op, _reduce_sum, _upstream

    source, grid = _input(node, 0), _input(node, 1)
    rank = len(source.shape)
    to_last = {"perm": (0, *range(2, rank), 1)}
    to_first = {"perm": (0, rank - 1, *range(1, rank - 1))}
    data = _op(builder, "Transpose", source, attributes=to_last)
    dy = _op(builder, "Transpose", _upstream(gradients), attributes=to_last)
    dy = _op(builder, "Unsqueeze", dy, builder.shape_value((-2,)))
    indices, weights, derivatives = _grid_taps(builder, node, grid, source.shape[:1:-1])
    batch = builder.add_initializer(
        np.arange(source.shape[0], dtype=np.int64).reshape((-1, *((1,) * rank)))
    )
    batch = _op(builder, "Expand", batch, builder.shape_value((*indices.shape[:-1], 1)))
    positions = _op(
        builder,
        "Concat",
        batch,
        *reversed(_components(builder, indices)),
        attributes={"axis": -1},
    )
    factors = _components(builder, weights)
    dx = _op(
        builder,
        "ScatterND",
        builder.zeros_like(data),
        positions,
        _op(builder, "Mul", dy, _product(builder, factors)),
        attributes={"reduction": "add"},
    )
    dx = _op(builder, "Transpose", dx, attributes=to_first)
    if node.attributes.get("mode") == "nearest":
        return dx, builder.zeros_like(grid)
    samples = _op(builder, "GatherND", data, positions)
    sensitivity = _reduce_sum(
        builder, _op(builder, "Mul", dy, samples), (-1,), keepdims=True
    )
    partials = tuple(
        _product(builder, (*factors[:i], derivative, *factors[i + 1 :]))
        for i, derivative in enumerate(_components(builder, derivatives))
    )
    jacobian = _op(builder, "Concat", *partials, attributes={"axis": -1})
    return dx, _reduce_sum(builder, _op(builder, "Mul", sensitivity, jacobian), (-2,))
