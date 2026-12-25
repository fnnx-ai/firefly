from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

import firefly.functional as ops
from firefly.dtypes import int32, int64
from firefly.placement import Placement
from firefly.tensor import Scalar, Tensor, TensorLike


def _position(value: Tensor | int, placement: Placement, name: str) -> Tensor:
    if type(value) is int:
        return Tensor._constant(value, placement, dtype=int64)
    if (
        not isinstance(value, Tensor)
        or value.shape
        or value.dtype not in (int32, int64)
    ):
        raise TypeError(f"{name} must be an integer or scalar integer Tensor")
    if value.placement != placement:
        raise ValueError(f"{name} must share the storage placement")
    return value if value.dtype == int64 else ops.cast(value, int64)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class BoundedTensor:
    """A logical prefix of fixed-shape storage, with one shared runtime length.

    Tensor lengths are clamped to [0, capacity]. Pass `cache.state` through a
    loop or scan and reconstruct with `BoundedTensor(*state, axis=...)`.
    """

    storage: Tensor
    length: Tensor
    axis: int
    __iter__: ClassVar[None] = None

    def __init__(self, storage: Tensor, length: Tensor | int, axis: int = 0) -> None:
        if not isinstance(storage, Tensor):
            raise TypeError("storage must be a Tensor")
        if type(axis) is not int or not -storage.ndim <= axis < storage.ndim:
            raise ValueError(f"invalid bounded axis {axis} for shape {storage.shape}")
        capacity = storage.shape[axis]
        if not capacity:
            raise ValueError("the bounded axis must have positive capacity")
        size = _position(length, storage.placement, "length")
        if isinstance(length, Tensor):
            size = ops.clip(size, 0, capacity)
        elif not 0 <= length <= capacity:
            raise ValueError(f"length must be between 0 and {capacity}")
        object.__setattr__(self, "storage", storage)
        object.__setattr__(self, "length", size)
        object.__setattr__(self, "axis", axis % storage.ndim)

    @property
    def capacity(self) -> int:
        return self.storage.shape[self.axis]

    @property
    def state(self) -> tuple[Tensor, Tensor]:
        return self.storage, self.length

    def _row_shape(self, count: int) -> tuple[int, ...]:
        shape = [1] * self.storage.ndim
        shape[self.axis] = count
        return tuple(shape)

    def mask(self) -> Tensor:
        """Return a boolean mask broadcastable to the backing storage."""
        offsets = np.arange(self.capacity, dtype=np.int64)
        return ops.less(offsets.reshape(self._row_shape(self.capacity)), self.length)

    def masked(self, fill: Scalar = 0) -> Tensor:
        return ops.where(self.mask(), self.storage, fill)

    def _index(self, index: int | Tensor) -> Tensor:
        position = _position(index, self.storage.placement, "index")
        if type(index) is int:
            position = position if index >= 0 else position + self.length
        else:
            position = ops.clip(position, -self.capacity - 1, self.capacity)
            position = ops.where(position < 0, position + self.length, position)
        return ops.where(
            (position >= 0) & (position < self.length), position, self.capacity
        )

    def at(self, index: int | Tensor, default: Scalar = 0) -> Tensor:
        """Read a logical position, counting negatives from the end."""
        position = self._index(index)
        valid = position < self.capacity
        row = ops.gather(self.storage, ops.where(valid, position, 0), self.axis)
        return ops.where(valid, row, default)

    def __getitem__(self, index: int | Tensor) -> Tensor:
        return self.at(index)

    def append(self, value: TensorLike) -> BoundedTensor:
        """Append one item or a block, dropping any excess at capacity."""
        return self._write(self.length, value, append=True)

    def update(self, index: int | Tensor, value: TensorLike) -> BoundedTensor:
        """Replace items from a logical position, ignoring out-of-prefix writes."""
        return self._write(self._index(index), value, append=False)

    def _block(self, value: TensorLike) -> Tensor:
        block = (
            value
            if isinstance(value, Tensor)
            else Tensor._constant(
                value, self.storage.placement, dtype=self.storage.dtype
            )
        )
        if (
            block.dtype != self.storage.dtype
            or block.placement != self.storage.placement
        ):
            raise ValueError("updates must match storage dtype and placement")
        shape = self.storage.shape
        if block.ndim == self.storage.ndim - 1:
            block = ops.unsqueeze(block, self.axis)
        if block.ndim != self.storage.ndim or any(
            dim != shape[i] for i, dim in enumerate(block.shape) if i != self.axis
        ):
            raise ValueError(f"update shape {block.shape} is incompatible with {shape}")
        if block.shape[self.axis] > self.capacity:
            block = ops.slice(block, [0], [self.capacity], axes=[self.axis])
        return block

    def _write(
        self, start: Tensor, value: TensorLike, *, append: bool
    ) -> BoundedTensor:
        block = self._block(value)
        count = block.shape[self.axis]
        if count == 0:
            return self
        offsets = start + np.arange(count, dtype=np.int64)
        fits = offsets < self.capacity
        # Wrap discarded rows to distinct destinations and write their original
        # contents back. Clipping instead would create duplicate scatter indices.
        indices = ops.where(fits, offsets, offsets - self.capacity)
        valid = fits if append else offsets < self.length
        previous = ops.gather(self.storage, indices, self.axis)
        shape = self._row_shape(count)
        updates = ops.where(valid.reshape(shape), block, previous)
        if self.axis == 0:
            storage = ops.scatter_nd(self.storage, ops.unsqueeze(indices, 1), updates)
        else:
            expanded = ops.expand(indices.reshape(shape), block.shape)
            storage = ops.scatter_elements(
                self.storage, expanded, updates, axis=self.axis
            )
        length = self.length + count if append else self.length
        return BoundedTensor(storage, length, self.axis)
