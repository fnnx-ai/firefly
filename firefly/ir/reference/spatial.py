from itertools import product

import numpy as np

from firefly.ir.model import Array
from firefly.ir.reference.context import ReferenceKernelContext
from firefly.ir.spatial import _resize_plan, _taps


def resize_kernel(context: ReferenceKernelContext) -> tuple[Array, ...]:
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


def grid_sample_kernel(context: ReferenceKernelContext) -> tuple[Array, ...]:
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
