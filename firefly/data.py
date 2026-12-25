"""Minibatches from NumPy arrays, with optional shuffling."""

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

type Array = np.ndarray[Any, np.dtype[Any]]
type Dataset = Array | tuple[Array, ...] | Mapping[str, Array]
type Batch = Array | tuple[Array, ...] | dict[str, Array]


class DataLoader:
    """Batch a NumPy array, tuple or mapping of arrays along the first axis.

    Arrays must have equal lengths. Use drop_last=True for a fixed batch
    shape when the dataset size is not a multiple of batch_size.
    """

    batch_size: int
    shuffle: bool
    drop_last: bool
    seed: int
    _data: Array | tuple[Array, ...] | dict[str, Array]
    _length: int
    _random: np.random.Generator

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        *,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        self._data, self._length = _validate_dataset(dataset)
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if type(shuffle) is not bool:
            raise TypeError("shuffle must be a bool")
        if type(drop_last) is not bool:
            raise TypeError("drop_last must be a bool")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        if not 0 <= seed < 2**64:
            raise ValueError("seed must be between 0 and 2**64 - 1")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._random = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[Batch]:
        indices = np.arange(self._length)
        if self.shuffle:
            self._random.shuffle(indices)
        for start in range(0, self._length, self.batch_size):
            stop = min(start + self.batch_size, self._length)
            if self.drop_last and stop - start < self.batch_size:
                break
            batch_indices = indices[start:stop]
            if isinstance(self._data, np.ndarray):
                yield self._data[batch_indices]
            elif isinstance(self._data, tuple):
                yield tuple(value[batch_indices] for value in self._data)
            else:
                yield {name: value[batch_indices] for name, value in self._data.items()}

    def __len__(self) -> int:
        if self.drop_last:
            return self._length // self.batch_size
        return (self._length + self.batch_size - 1) // self.batch_size


def _validate_dataset(
    dataset: Dataset,
) -> tuple[Array | tuple[Array, ...] | dict[str, Array], int]:
    arrays: tuple[Array, ...]
    normalized: Array | tuple[Array, ...] | dict[str, Array]
    if isinstance(dataset, np.ndarray):
        arrays = (dataset,)
        normalized = dataset
    elif isinstance(dataset, tuple):
        if not dataset:
            raise ValueError("dataset must contain at least one array")
        arrays = dataset
        normalized = dataset
    elif isinstance(dataset, Mapping):
        if not dataset:
            raise ValueError("dataset must contain at least one array")
        if any(not isinstance(name, str) for name in dataset):
            raise TypeError("dataset mapping keys must be strings")
        normalized = dict(dataset)
        arrays = tuple(normalized.values())
    else:
        raise TypeError("dataset must be a NumPy array, tuple, or mapping of arrays")

    if any(not isinstance(value, np.ndarray) for value in arrays):
        raise TypeError("dataset entries must be NumPy arrays")
    if any(value.ndim == 0 for value in arrays):
        raise ValueError("dataset arrays must have rank at least 1")
    length = arrays[0].shape[0]
    if any(value.shape[0] != length for value in arrays[1:]):
        raise ValueError("dataset arrays must have the same first dimension")
    return normalized, length


__all__ = ["Batch", "DataLoader", "Dataset"]
