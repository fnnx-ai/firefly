from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

from firefly.functional import sqrt
from firefly.ir import Array
from firefly.placement import Placement
from firefly.tensor import (
    Parameter,
    Tensor,
    _materialize_storage,
    _new_name,
    _storage_to_numpy,
    _training_capture,
)

type _ActiveParameter = tuple[Parameter, Tensor]


@dataclass(frozen=True, slots=True)
class _Assignment:
    target: Tensor
    value: Tensor


class Optimizer:
    """Update parameters with accumulated gradients. Use SGD, Adam or AdamW."""

    _parameters: tuple[Parameter, ...]
    _lr: float
    _step_count: int
    _step_states: dict[int, Tensor]

    def __init__(
        self,
        parameters: Iterable[Parameter],
        *,
        lr: float,
    ) -> None:
        try:
            resolved = tuple(parameters)
        except TypeError as error:
            raise TypeError(
                "parameters must be an iterable of Parameter objects"
            ) from error
        if not resolved:
            raise ValueError("An optimizer requires at least one Parameter.")
        if any(not isinstance(parameter, Parameter) for parameter in resolved):
            raise TypeError("parameters must contain only Parameter objects")
        identities = {id(parameter) for parameter in resolved}
        if len(identities) != len(resolved):
            raise ValueError("An optimizer cannot contain duplicate Parameters.")

        self._parameters = resolved
        self.lr = lr
        self._step_count = 0
        self._step_states = {
            id(parameter): Tensor(
                np.asarray(0, dtype=np.int64),
                device=parameter.placement,
                name=_new_name("optimizer_step"),
            )
            for parameter in resolved
        }

    @property
    def lr(self) -> float:
        return self._lr

    @lr.setter
    def lr(self, value: float) -> None:
        self._lr = _non_negative_float("lr", value)

    @property
    def step_count(self) -> int:
        return self._step_count

    def step(self) -> None:
        """Apply one update. Call zero_grad() separately to clear gradients."""
        if (capture := _training_capture()) is not None:
            capture.step(self)
            return
        self._step_with_outputs(())

    def _step_assignments(
        self, placement: Placement, active: tuple[_ActiveParameter, ...]
    ) -> tuple[_Assignment, ...]:
        increment = Tensor(
            np.asarray(1, dtype=np.int64),
            device=placement,
            name=_new_name("optimizer_step_increment"),
        )
        step_assignments: list[_Assignment] = []
        next_steps: dict[int, Tensor] = {}
        for parameter, _ in active:
            step_state = self._step_states[id(parameter)]
            next_step = step_state + increment
            next_steps[id(parameter)] = next_step
            step_assignments.append(_Assignment(step_state, next_step))
        return (*self._parameter_updates(active, next_steps), *step_assignments)

    def _step_with_outputs(self, outputs: Sequence[Tensor]) -> tuple[Array, ...]:
        resolved_outputs = tuple(outputs)
        groups = self._active_parameter_groups()
        output_placement = _step_output_placement(resolved_outputs, set(groups))
        if not groups:
            return ()

        batches: list[
            tuple[Placement, tuple[_Assignment, ...], tuple[_ActiveParameter, ...]]
        ] = []
        for placement, active in groups.items():
            assignments = self._step_assignments(placement, tuple(active))
            batches.append((placement, assignments, tuple(active)))

        evaluated = [
            _materialize_storage(
                (
                    *(assignment.value for assignment in assignments),
                    *(gradient for _, gradient in active),
                    *(resolved_outputs if placement == output_placement else ()),
                )
            )
            for placement, assignments, active in batches
        ]
        output_storage: tuple[object, ...] = ()
        for (placement, assignments, active_parameters), values in zip(
            batches,
            evaluated,
            strict=True,
        ):
            assignment_values = values[: len(assignments)]
            gradient_end = len(assignments) + len(active_parameters)
            gradient_values = values[len(assignments) : gradient_end]
            for assignment, value in zip(
                assignments,
                assignment_values,
                strict=True,
            ):
                assignment.target._replace_leaf_backend_storage(
                    value,
                    assignment.target.placement,
                )
            for (parameter, gradient), value in zip(
                active_parameters,
                gradient_values,
                strict=True,
            ):
                leaf = parameter._expression.leaf
                if leaf is None:
                    raise RuntimeError(
                        f"Parameter {parameter.name!r} is not a leaf tensor."
                    )
                leaf.grad = Tensor._from_storage(
                    value,
                    parameter.placement,
                    gradient.value,
                )
            if placement == output_placement:
                output_storage = values[gradient_end:]
        self._step_count += 1
        if output_placement is None:
            return ()
        return tuple(
            _storage_to_numpy(value, output_placement) for value in output_storage
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear accumulated gradients. With set_to_none=False, zero existing ones."""
        if type(set_to_none) is not bool:
            raise TypeError("set_to_none must be a bool")
        if (capture := _training_capture()) is not None:
            capture.zero_grad(self, set_to_none)
            return
        for parameter in self._parameters:
            leaf = parameter._expression.leaf
            if leaf is None or leaf.grad is None:
                continue
            if set_to_none:
                leaf.grad = None
            else:
                leaf.grad = Tensor(
                    np.zeros(parameter.shape, dtype=np.dtype(parameter.dtype.value)),
                    device=parameter.placement,
                )

    def _checkpoint_state_tensors(
        self,
        parameter_names: Mapping[int, str],
    ) -> dict[str, Tensor]:
        state: dict[str, Tensor] = {}
        for group_name, tensors in self._state_groups():
            for parameter in self._parameters:
                try:
                    parameter_name = parameter_names[id(parameter)]
                except KeyError as error:
                    raise ValueError(
                        f"Optimizer parameter {parameter.name!r} is not registered "
                        "on the checkpoint model."
                    ) from error
                state[f"{group_name}/{parameter_name}"] = tensors[id(parameter)]
        return state

    def _state_groups(self) -> tuple[tuple[str, dict[int, Tensor]], ...]:
        return (("step", self._step_states),)

    def _restore_step_count(self, step_count: int) -> None:
        self._step_count = step_count

    def _hyperparameters(self) -> dict[str, object]:
        return {"lr": self.lr}

    def _active_parameter_groups(
        self,
    ) -> dict[Placement, list[_ActiveParameter]]:
        groups: dict[Placement, list[_ActiveParameter]] = {}
        for parameter in self._parameters:
            gradient = parameter.grad
            if gradient is None:
                continue
            if gradient.placement != parameter.placement:
                raise ValueError(
                    f"Gradient for parameter {parameter.name!r} is on "
                    f"{gradient.placement}, expected {parameter.placement}."
                )
            if gradient.dtype is not parameter.dtype:
                raise TypeError(
                    f"Gradient for parameter {parameter.name!r} has dtype "
                    f"{gradient.dtype.value}, expected {parameter.dtype.value}."
                )
            if gradient.shape != parameter.shape:
                raise ValueError(
                    f"Gradient for parameter {parameter.name!r} has shape "
                    f"{gradient.shape}, expected {parameter.shape}."
                )
            groups.setdefault(parameter.placement, []).append((parameter, gradient))
        return groups

    def _parameter_updates(
        self,
        active: tuple[_ActiveParameter, ...],
        next_steps: dict[int, Tensor],
    ) -> tuple[_Assignment, ...]:
        raise NotImplementedError

    def _learning_rate(self, parameter: Parameter) -> Tensor:
        rate = self._scalar(self.lr, parameter, "optimizer_lr")
        if (capture := _training_capture()) is not None:
            return capture.rates.setdefault(parameter.dtype, rate)
        return rate

    @staticmethod
    def _scalar(value: float, parameter: Parameter, name: str) -> Tensor:
        return Tensor(
            np.asarray(value, dtype=np.dtype(parameter.dtype.value)),
            device=parameter.placement,
            name=_new_name(name),
        )


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and L2 weight decay."""

    _momentum: float
    _weight_decay: float
    _momentum_buffers: dict[int, Tensor]

    def __init__(
        self,
        parameters: Iterable[Parameter],
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters, lr=lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._momentum_buffers = {
            id(parameter): Tensor(
                np.zeros(parameter.shape, dtype=np.dtype(parameter.dtype.value)),
                device=parameter.placement,
                name=_new_name("momentum_buffer"),
            )
            for parameter in self._parameters
        }

    @property
    def momentum(self) -> float:
        return self._momentum

    @momentum.setter
    def momentum(self, value: float) -> None:
        self._momentum = _non_negative_float("momentum", value)

    @property
    def weight_decay(self) -> float:
        return self._weight_decay

    @weight_decay.setter
    def weight_decay(self, value: float) -> None:
        self._weight_decay = _non_negative_float("weight_decay", value)

    def _parameter_updates(
        self,
        active: tuple[_ActiveParameter, ...],
        next_steps: dict[int, Tensor],
    ) -> tuple[_Assignment, ...]:
        del next_steps
        assignments: list[_Assignment] = []
        for parameter, gradient in active:
            learning_rate = self._learning_rate(parameter)
            update = gradient
            if self.weight_decay:
                weight_decay = self._scalar(
                    self.weight_decay, parameter, "optimizer_weight_decay"
                )
                update = update + weight_decay * parameter
            if self.momentum:
                momentum = self._scalar(self.momentum, parameter, "optimizer_momentum")
                buffer = self._momentum_buffers[id(parameter)]
                update = momentum * buffer + update
                assignments.append(_Assignment(buffer, update))
            assignments.append(
                _Assignment(parameter, parameter - learning_rate * update)
            )
        return tuple(assignments)

    def _state_groups(self) -> tuple[tuple[str, dict[int, Tensor]], ...]:
        return (
            *super()._state_groups(),
            ("momentum_buffer", self._momentum_buffers),
        )

    def _hyperparameters(self) -> dict[str, object]:
        return {
            **super()._hyperparameters(),
            "momentum": self.momentum,
            "weight_decay": self.weight_decay,
        }


class _AdamOptimizer(Optimizer):
    _decoupled_weight_decay: bool
    _betas: tuple[float, float]
    _eps: float
    _weight_decay: float
    _first_moments: dict[int, Tensor]
    _second_moments: dict[int, Tensor]

    def __init__(
        self,
        parameters: Iterable[Parameter],
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ) -> None:
        super().__init__(parameters, lr=lr)
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self._first_moments = {
            id(parameter): Tensor(
                np.zeros(parameter.shape, dtype=np.dtype(parameter.dtype.value)),
                device=parameter.placement,
                name=_new_name("first_moment"),
            )
            for parameter in self._parameters
        }
        self._second_moments = {
            id(parameter): Tensor(
                np.zeros(parameter.shape, dtype=np.dtype(parameter.dtype.value)),
                device=parameter.placement,
                name=_new_name("second_moment"),
            )
            for parameter in self._parameters
        }

    @property
    def betas(self) -> tuple[float, float]:
        return self._betas

    @betas.setter
    def betas(self, value: tuple[float, float]) -> None:
        if not isinstance(value, tuple) or len(value) != 2:
            raise TypeError("betas must be a tuple of two floats")
        beta1 = _probability("betas[0]", value[0])
        beta2 = _probability("betas[1]", value[1])
        self._betas = (beta1, beta2)

    @property
    def eps(self) -> float:
        return self._eps

    @eps.setter
    def eps(self, value: float) -> None:
        self._eps = _non_negative_float("eps", value)

    @property
    def weight_decay(self) -> float:
        return self._weight_decay

    @weight_decay.setter
    def weight_decay(self, value: float) -> None:
        self._weight_decay = _non_negative_float("weight_decay", value)

    def _parameter_updates(
        self,
        active: tuple[_ActiveParameter, ...],
        next_steps: dict[int, Tensor],
    ) -> tuple[_Assignment, ...]:
        assignments: list[_Assignment] = []
        for parameter, gradient in active:
            learning_rate = self._learning_rate(parameter)
            beta1 = self._scalar(self.betas[0], parameter, "optimizer_beta1")
            beta2 = self._scalar(self.betas[1], parameter, "optimizer_beta2")
            epsilon = self._scalar(self.eps, parameter, "optimizer_eps")
            weight_decay = self._scalar(
                self.weight_decay,
                parameter,
                "optimizer_weight_decay",
            )
            one = self._scalar(1.0, parameter, "optimizer_one")
            first_moment = self._first_moments[id(parameter)]
            second_moment = self._second_moments[id(parameter)]
            gradient_for_moments = gradient
            parameter_base: Tensor = parameter
            if self._decoupled_weight_decay:
                parameter_base = parameter * (one - learning_rate * weight_decay)
            else:
                gradient_for_moments = gradient + weight_decay * parameter

            next_first_moment = (
                beta1 * first_moment + (one - beta1) * gradient_for_moments
            )
            next_second_moment = beta2 * second_moment + (one - beta2) * (
                gradient_for_moments**2
            )
            next_step = next_steps[id(parameter)]
            first_bias_correction = one - beta1**next_step
            second_bias_correction = one - beta2**next_step
            denominator = (
                sqrt(next_second_moment) / sqrt(second_bias_correction) + epsilon
            )
            step_size = learning_rate / first_bias_correction
            next_parameter = (
                parameter_base - step_size * next_first_moment / denominator
            )
            assignments.extend(
                (
                    _Assignment(parameter, next_parameter),
                    _Assignment(first_moment, next_first_moment),
                    _Assignment(second_moment, next_second_moment),
                )
            )
        return tuple(assignments)

    def _state_groups(self) -> tuple[tuple[str, dict[int, Tensor]], ...]:
        return (
            *super()._state_groups(),
            ("first_moment", self._first_moments),
            ("second_moment", self._second_moments),
        )

    def _hyperparameters(self) -> dict[str, object]:
        return {
            **super()._hyperparameters(),
            "betas": self.betas,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
        }


class Adam(_AdamOptimizer):
    """Adam with L2 weight decay included in the gradient."""

    _decoupled_weight_decay = False

    def __init__(
        self,
        parameters: Iterable[Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(
            parameters,
            lr,
            betas,
            eps,
            weight_decay,
        )


class AdamW(_AdamOptimizer):
    """Adam with weight decay applied separately from the gradient update."""

    _decoupled_weight_decay = True

    def __init__(
        self,
        parameters: Iterable[Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        super().__init__(
            parameters,
            lr,
            betas,
            eps,
            weight_decay,
        )


def _step_output_placement(
    outputs: tuple[Tensor, ...],
    active_placements: set[Placement],
) -> Placement | None:
    if not outputs:
        return None
    placement = outputs[0].placement
    if any(output.placement != placement for output in outputs[1:]):
        raise ValueError("Optimizer step outputs must use one placement.")
    if not active_placements:
        raise RuntimeError(
            "Cannot materialize Trainer metrics without parameter gradients."
        )
    if placement not in active_placements:
        raise ValueError(
            "Optimizer step outputs must share a placement with active parameters."
        )
    return placement


def _non_negative_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return resolved


def _probability(name: str, value: object) -> float:
    resolved = _non_negative_float(name, value)
    if resolved >= 1.0:
        raise ValueError(f"{name} must be less than 1")
    return resolved
