from collections.abc import Sequence
from math import prod

import numpy as np

import firefly.functional as ops
from firefly.dtypes import DTypeLike, float32, int32, int64, normalize_dtype
from firefly.placement import Placement, get_default_device, parse_placement
from firefly.tensor import IndexComponent, Scalar, Tensor, TensorIndex, TensorLike


def _operands(inputs: Sequence[TensorLike]) -> tuple[Tensor, ...]:
    placement = ops._common_placement(
        tuple(value for value in inputs if isinstance(value, Tensor))
    )
    return tuple(ops._tensor_operand(value, placement) for value in inputs)


def arange(
    start: int | float,
    end: int | float | None = None,
    step: int | float = 1,
    *,
    dtype: DTypeLike | None = None,
    device: str | Placement | None = None,
) -> Tensor:
    """Create a half-open range. Integers default to int64, floats to float32."""
    if end is None:
        start, end = 0, start
    if step == 0:
        raise ValueError("arange step must be nonzero")
    if dtype is None:
        dtype = (
            float32 if any(isinstance(v, float) for v in (start, end, step)) else int64
        )
    placement = get_default_device() if device is None else parse_placement(device)
    values = np.arange(start, end, step, dtype=np.dtype(normalize_dtype(dtype).value))
    return Tensor._constant(values, placement)


def stack(inputs: Sequence[TensorLike], axis: int = 0) -> Tensor:
    """Join equal-shaped tensors along a new axis. See ff.concat for existing axes."""
    if not inputs:
        raise ValueError("stack requires at least one tensor")
    return ops.concat([ops.unsqueeze(x, axis) for x in _operands(inputs)], axis)


def chunk(source: TensorLike, chunks: int, axis: int = 0) -> tuple[Tensor, ...]:
    """Split into at most the requested number of chunks. The last may be smaller."""
    value = ops._tensor_operand(source)
    if type(chunks) is not int or chunks < 1:
        raise ValueError("chunks must be a positive integer")
    size = value.shape[axis]
    if size == 0:
        return ops.split(value, [0] * chunks, axis=axis)
    width = (size + chunks - 1) // chunks
    sizes = [min(width, size - start) for start in range(0, size, width)]
    return ops.split(value, sizes, axis=axis)


def broadcast_to(source: TensorLike, shape: Sequence[int]) -> Tensor:
    value = ops._tensor_operand(source)
    target = tuple(shape)
    if target == value.shape:
        return value
    if np.broadcast_shapes(value.shape, target) != target:
        raise ValueError(f"cannot broadcast {value.shape} to {target}")
    return ops.expand(value, np.asarray(target, dtype=np.int64))


def broadcast_tensors(*inputs: TensorLike) -> tuple[Tensor, ...]:
    tensors = _operands(inputs)
    shape = np.broadcast_shapes(*(value.shape for value in tensors))
    return tuple(broadcast_to(value, shape) for value in tensors)


def repeat_interleave(
    source: TensorLike, repeats: int | Sequence[int], axis: int | None = None
) -> Tensor:
    """Repeat individual elements along axis. Omitting axis flattens the input."""
    value = ops._tensor_operand(source)
    if axis is None:
        value = ops.reshape(value, [prod(value.shape)], allow_zero=True)
        axis = 0
    indices = np.repeat(np.arange(value.shape[axis], dtype=np.int64), repeats)
    return ops.gather(value, indices, axis)


def masked_fill(source: TensorLike, mask: TensorLike, value: Scalar | Tensor) -> Tensor:
    if isinstance(value, Tensor) and value.ndim:
        raise ValueError("masked_fill value must be scalar")
    return ops.where(mask, value, source)


def tril(source: TensorLike, diagonal: int = 0) -> Tensor:
    value = ops._tensor_operand(source)
    if value.ndim < 2:
        raise ValueError("tril requires at least two dimensions")
    mask = np.tri(value.shape[-2], value.shape[-1], k=diagonal, dtype=np.bool_)
    return ops.where(mask, value, 0)


def segment_reduce(
    source: TensorLike,
    segment_ids: TensorLike,
    num_segments: int,
    reduction: str = "sum",
    *,
    axis: int = 0,
) -> Tensor:
    """Reduce unsorted IDs. Empty means are zero, others use their identity."""
    data, ids = _operands((source, segment_ids))
    if type(num_segments) is not int or num_segments < 1:
        raise ValueError("num_segments must be a positive integer")
    if ids.shape != (data.shape[axis],) or ids.dtype not in (int32, int64):
        raise ValueError("expected one integer segment ID per source along axis")
    if ids.dtype == int32:
        ids = ops.cast(ids, int64)
    modes = {"sum": "add", "mean": "add", "prod": "mul", "max": "max", "min": "min"}
    if reduction not in modes:
        raise ValueError(f"unsupported segment reduction {reduction!r}")
    dtype = np.dtype(data.dtype.value)
    if dtype.kind == "b" or (reduction == "mean" and dtype.kind != "f"):
        raise TypeError(f"unsupported dtype {dtype} for segment {reduction}")
    axis %= data.ndim
    permutation = list(range(data.ndim))
    permutation[0], permutation[axis] = axis, 0
    if axis:
        data = ops.transpose(data, permutation)
    shape = (num_segments, *data.shape[1:])
    initial: int | float = int(reduction == "prod")
    if reduction == "max":
        initial = -np.inf if dtype.kind == "f" else np.iinfo(dtype).min
    elif reduction == "min":
        initial = np.inf if dtype.kind == "f" else np.iinfo(dtype).max
    base = ops.expand(Tensor._constant(initial, data.placement, dtype=dtype), shape)
    indices = ops.unsqueeze(ids, -1)
    result = ops.scatter_nd(base, indices, data, reduction=modes[reduction])
    if reduction == "mean":
        counts = ops.scatter_nd(
            np.zeros(num_segments, dtype=dtype),
            indices,
            np.ones(ids.shape, dtype=dtype),
            reduction="add",
        )
        denominator = ops.where(counts == 0, 1, counts)
        result = result / denominator.reshape((num_segments, *((1,) * (data.ndim - 1))))
    return ops.transpose(result, permutation) if axis else result


def _normalize_index(item: IndexComponent, source: Tensor) -> IndexComponent:
    if isinstance(item, (list, np.ndarray)):
        array = np.asarray(
            item, dtype=np.int64 if isinstance(item, list) and not item else None
        )
        if array.dtype.kind not in "iu":
            raise IndexError("advanced indices must be integers")
        return Tensor._constant(array, source.placement, dtype=int64)
    if isinstance(item, Tensor):
        if item.dtype not in (int32, int64):
            raise IndexError("advanced indices must have int32 or int64 dtype")
        return item if item.dtype == int64 else ops.cast(item, int64)
    if isinstance(item, np.integer):
        return int(item)
    if isinstance(item, bool):
        raise IndexError("boolean indexing requires dynamic shapes, use masked_fill")
    return item


def _index_items(key: TensorIndex, source: Tensor) -> list[IndexComponent]:
    items = list(key) if isinstance(key, tuple) else [key]
    ellipses = [pos for pos, item in enumerate(items) if item is ...]
    if len(ellipses) > 1:
        raise IndexError("at most one ellipsis is allowed")
    missing = source.ndim - sum(item is not None and item is not ... for item in items)
    if missing < 0:
        raise IndexError(f"too many indices for a rank-{source.ndim} tensor")
    if ellipses:
        pos = ellipses[0]
        items[pos : pos + 1] = [slice(None)] * missing
    return [_normalize_index(item, source) for item in items]


def _slice_axis(source: Tensor, axis: int, item: slice) -> Tensor:
    size = source.shape[axis]
    start, stop, step = item.indices(size)
    if (start, stop, step) == (0, size, 1):
        return source
    if not range(start, stop, step):
        start, stop, step = 0, 0, 1
    elif stop == -1:
        stop = -size - 1
    return ops.slice(source, [start], [stop], axes=[axis], steps=[step])


def getitem(source: Tensor, key: TensorIndex) -> Tensor:
    advanced: dict[int, Tensor] = {}
    axis = 0
    for item in _index_items(key, source):
        if item is None:
            source = ops.unsqueeze(source, axis)
        elif isinstance(item, slice):
            source = _slice_axis(source, axis, item)
        elif isinstance(item, Tensor) and item.ndim:
            advanced[axis] = item
        elif isinstance(item, (int, Tensor)):
            if (
                isinstance(item, int)
                and not -source.shape[axis] <= item < source.shape[axis]
            ):
                raise IndexError(f"index {item} out of bounds for axis {axis}")
            source = ops.gather(source, item, axis)
            continue
        else:
            raise IndexError(f"unsupported tensor index {item!r}")
        axis += 1
    if not advanced:
        return source
    return _gather_indices(source, advanced)


def _gather_indices(source: Tensor, advanced: dict[int, Tensor]) -> Tensor:
    first = next(iter(advanced))
    if len(advanced) == 1:
        return ops.gather(source, advanced[first], first)
    # GatherND indexes a prefix. Adjacent advanced axes retain their position,
    # while separated ones move the broadcasted index dimensions to the front.
    remaining = tuple(i for i in range(source.ndim) if i not in advanced)
    perm = (*advanced, *remaining)
    if perm != tuple(range(source.ndim)):
        source = ops.transpose(source, perm)
    indices = stack(broadcast_tensors(*advanced.values()), axis=-1)
    result = ops.gather_nd(source, indices)
    if first and max(advanced) == first + len(advanced) - 1:
        rank = indices.ndim - 1
        result = ops.transpose(
            result,
            (
                *range(rank, rank + first),
                *range(rank),
                *range(rank + first, result.ndim),
            ),
        )
    return result
