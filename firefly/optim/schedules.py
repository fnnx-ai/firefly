"""Learning rate schedules map the zero-based optimizer step to a rate."""

from collections.abc import Callable
from math import cos, isfinite, pi
from numbers import Real

type Schedule = Callable[[int], float]


def constant(lr: float) -> Schedule:
    learning_rate = _rate("lr", lr)

    def schedule(step: int) -> float:
        _step(step)
        return learning_rate

    return schedule


def step_decay(
    initial_lr: float,
    step_size: int,
    gamma: float = 0.1,
) -> Schedule:
    learning_rate = _rate("initial_lr", initial_lr)
    interval = _positive_int("step_size", step_size)
    decay = _rate("gamma", gamma)

    def schedule(step: int) -> float:
        current = _step(step)
        return learning_rate * decay ** (current // interval)

    return schedule


def cosine(
    initial_lr: float,
    total_steps: int,
    min_lr: float = 0.0,
) -> Schedule:
    learning_rate, minimum = _range(initial_lr, min_lr)
    duration = _positive_int("total_steps", total_steps)

    def schedule(step: int) -> float:
        current = _step(step)
        if current >= duration:
            return minimum
        progress = current / duration
        return minimum + 0.5 * (learning_rate - minimum) * (1.0 + cos(pi * progress))

    return schedule


def linear_warmup_cosine(
    initial_lr: float,
    warmup_steps: int,
    total_steps: int,
    min_lr: float = 0.0,
) -> Schedule:
    learning_rate, minimum = _range(initial_lr, min_lr)
    duration = _positive_int("total_steps", total_steps)
    warmup = _non_negative_int("warmup_steps", warmup_steps)
    if warmup >= duration:
        raise ValueError("warmup_steps must be less than total_steps")
    decay_steps = duration - warmup

    def schedule(step: int) -> float:
        current = _step(step)
        if warmup and current < warmup:
            return learning_rate * current / warmup
        if current >= duration:
            return minimum
        progress = (current - warmup) / decay_steps
        return minimum + 0.5 * (learning_rate - minimum) * (1.0 + cos(pi * progress))

    return schedule


def _range(initial_lr: float, min_lr: float) -> tuple[float, float]:
    learning_rate = _rate("initial_lr", initial_lr)
    minimum = _rate("min_lr", min_lr)
    if minimum > learning_rate:
        raise ValueError("min_lr must be less than or equal to initial_lr")
    return learning_rate, minimum


def _rate(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not isfinite(resolved) or resolved < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return resolved


def _step(value: int) -> int:
    return _non_negative_int("step", value)


def _positive_int(name: str, value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _non_negative_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


__all__ = [
    "Schedule",
    "constant",
    "cosine",
    "linear_warmup_cosine",
    "step_decay",
]
