"""Weight initialization functions that return NumPy arrays for ff.Parameter."""

from collections.abc import Sequence
from math import sqrt
from numbers import Real

import numpy as np

from firefly.dtypes import DType, DTypeLike, float32, normalize_dtype
from firefly.ir import Array
from firefly.tensor import _random_normal, _random_uniform

type Size = int | Sequence[int]

_FLOAT_DTYPES = frozenset((DType.FLOAT16, DType.FLOAT32, DType.FLOAT64))


def zeros(shape: Size, *, dtype: DTypeLike | None = None) -> Array:
    """Return a zero-filled array without mutating an existing parameter."""
    return np.zeros(_shape(shape), dtype=np.dtype(_dtype(dtype).value))


def ones(shape: Size, *, dtype: DTypeLike | None = None) -> Array:
    """Return a one-filled array without mutating an existing parameter."""
    return np.ones(_shape(shape), dtype=np.dtype(_dtype(dtype).value))


def uniform(
    shape: Size,
    a: float = 0.0,
    b: float = 1.0,
    *,
    dtype: DTypeLike | None = None,
) -> Array:
    """Sample the framework RNG uniformly between the parameter bounds."""
    lower = _finite("a", a)
    upper = _finite("b", b)
    if lower > upper:
        raise ValueError("a must be less than or equal to b")
    values = _random_uniform(lower, upper, _shape(shape))
    return values.astype(np.dtype(_dtype(dtype).value))


def normal(
    shape: Size,
    mean: float = 0.0,
    std: float = 1.0,
    *,
    dtype: DTypeLike | None = None,
) -> Array:
    """Sample the framework RNG from a normal distribution."""
    resolved_mean = _finite("mean", mean)
    resolved_std = _finite("std", std)
    if resolved_std < 0:
        raise ValueError("std must be non-negative")
    values = _random_normal(resolved_mean, resolved_std, _shape(shape))
    return values.astype(np.dtype(_dtype(dtype).value))


def xavier_uniform(
    shape: Size,
    gain: float = 1.0,
    *,
    dtype: DTypeLike | None = None,
) -> Array:
    """Use PyTorch's Xavier-uniform fan formula for a new array."""
    dimensions = _shape(shape)
    fan_in, fan_out = _fans(dimensions)
    bound = _finite("gain", gain) * sqrt(6.0 / (fan_in + fan_out))
    return uniform(dimensions, -bound, bound, dtype=dtype)


def xavier_normal(
    shape: Size,
    gain: float = 1.0,
    *,
    dtype: DTypeLike | None = None,
) -> Array:
    """Use PyTorch's Xavier-normal fan formula for a new array."""
    dimensions = _shape(shape)
    fan_in, fan_out = _fans(dimensions)
    std = _finite("gain", gain) * sqrt(2.0 / (fan_in + fan_out))
    return normal(dimensions, std=std, dtype=dtype)


def kaiming_uniform(
    shape: Size,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    *,
    dtype: DTypeLike | None = None,
) -> Array:
    """Use PyTorch's Kaiming-uniform fan and gain formulas for a new array."""
    dimensions = _shape(shape)
    fan = _fan(dimensions, mode)
    std = _gain(nonlinearity, a) / sqrt(fan)
    bound = sqrt(3.0) * std
    return uniform(dimensions, -bound, bound, dtype=dtype)


def kaiming_normal(
    shape: Size,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    *,
    dtype: DTypeLike | None = None,
) -> Array:
    """Use PyTorch's Kaiming-normal fan and gain formulas for a new array."""
    dimensions = _shape(shape)
    fan = _fan(dimensions, mode)
    std = _gain(nonlinearity, a) / sqrt(fan)
    return normal(dimensions, std=std, dtype=dtype)


def _shape(shape: Size) -> tuple[int, ...]:
    dimensions = (shape,) if isinstance(shape, int) else tuple(shape)
    if any(type(dimension) is not int or dimension < 0 for dimension in dimensions):
        raise ValueError("shape must contain non-negative integers")
    return dimensions


def _dtype(dtype: DTypeLike | None) -> DType:
    resolved = float32 if dtype is None else normalize_dtype(dtype)
    if resolved not in _FLOAT_DTYPES:
        raise TypeError("initializers require a floating-point dtype")
    return resolved


def _fans(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) < 2:
        raise ValueError("fan-based initializers require an array with rank at least 2")
    receptive_field = int(np.prod(shape[2:], dtype=np.int64))
    fan_in = shape[1] * receptive_field
    fan_out = shape[0] * receptive_field
    if fan_in <= 0 or fan_out <= 0:
        raise ValueError("fan-based initializers require positive fan values")
    return fan_in, fan_out


def _fan(shape: tuple[int, ...], mode: str) -> int:
    fan_in, fan_out = _fans(shape)
    if mode == "fan_in":
        return fan_in
    if mode == "fan_out":
        return fan_out
    raise ValueError("mode must be 'fan_in' or 'fan_out'")


def _gain(nonlinearity: str, parameter: float) -> float:
    if nonlinearity in {
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "sigmoid",
    }:
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3.0
    if nonlinearity == "relu":
        return sqrt(2.0)
    if nonlinearity == "leaky_relu":
        slope = _finite("a", parameter)
        return sqrt(2.0 / (1.0 + slope**2))
    if nonlinearity == "selu":
        return 3.0 / 4.0
    raise ValueError(f"Unsupported nonlinearity {nonlinearity!r}.")


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved):
        raise ValueError(f"{name} must be finite")
    return resolved


__all__ = [
    "kaiming_normal",
    "kaiming_uniform",
    "normal",
    "ones",
    "uniform",
    "xavier_normal",
    "xavier_uniform",
    "zeros",
]
