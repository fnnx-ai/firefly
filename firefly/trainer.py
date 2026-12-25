from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from math import prod
from os import PathLike
from pathlib import Path

import numpy as np

from firefly._graph import graph as trace_graph
from firefly.checkpoint import save as save_checkpoint
from firefly.ir import Array
from firefly.loggers import Logger, LoggerSetting, _resolve_logger
from firefly.nn.module import Module, _capture_logs, _LogValue
from firefly.optim.optimizer import Optimizer
from firefly.optim.schedules import Schedule
from firefly.placement import default_device
from firefly.tensor import Tensor, evaluate

type _StepOutput = Tensor | Mapping[str, Tensor]
type _Metrics = list[tuple[str, _LogValue]]
type _TrainingGraph = Callable[[Module, Optimizer, object], _Metrics]


class Trainer:
    """Run minibatch training, validation, logging and optional checkpoints.

    Implement training_step(batch) and configure_optimizers() on the module.
    The trainer handles zero_grad, backward and step. Set graph=True to reuse
    the complete training step with ff.graph. Validation runs separately.
    """

    max_epochs: int
    max_steps: int | None
    validation_every_n_epochs: int
    checkpoint_every_n_steps: int | None
    checkpoint_dir: Path
    logger: Logger
    optimizer: Optimizer | None
    global_step: int
    current_epoch: int
    graph: bool

    def __init__(
        self,
        *,
        max_epochs: int = 1,
        max_steps: int | None = None,
        graph: bool = False,
        validation_every_n_epochs: int = 1,
        logger: LoggerSetting = "auto",
        checkpoint_every_n_steps: int | None = None,
        checkpoint_dir: str | PathLike[str] = "checkpoints",
    ) -> None:
        if type(graph) is not bool:
            raise TypeError("graph must be a bool")
        self.graph = graph
        self.max_epochs = _positive_int("max_epochs", max_epochs)
        self.max_steps = _optional_positive_int("max_steps", max_steps)
        self.validation_every_n_epochs = _positive_int(
            "validation_every_n_epochs",
            validation_every_n_epochs,
        )
        self.checkpoint_every_n_steps = _optional_positive_int(
            "checkpoint_every_n_steps",
            checkpoint_every_n_steps,
        )
        self.checkpoint_dir = Path(checkpoint_dir)
        self.logger = _resolve_logger(logger)
        self.optimizer = None
        self.global_step = 0
        self.current_epoch = 0

    def fit(
        self,
        model: Module,
        train_batches: Iterable[object],
        validation_batches: Iterable[object] | None = None,
    ) -> None:
        """Train in place, starting global_step at the optimizer's step count.

        For multiple epochs use a re-iterable source such as ff.data.DataLoader.
        max_steps counts updates across all epochs, including restored steps.
        """
        if not isinstance(model, Module):
            raise TypeError("model must be a firefly.nn.Module")
        if not isinstance(train_batches, Iterable):
            raise TypeError("train_batches must be iterable")
        if validation_batches is not None and not isinstance(
            validation_batches,
            Iterable,
        ):
            raise TypeError("validation_batches must be iterable")

        try:
            self.logger.start_run(model)
            optimizer, schedule = _optimizer_configuration(model.configure_optimizers())
            self.optimizer = optimizer
            self.global_step = optimizer.step_count
            self._log_static_values(model, optimizer)
            self._fit_epochs(
                model,
                optimizer,
                schedule,
                train_batches,
                validation_batches,
            )
            self.logger.log_model(model)
            self.logger.finish_run()
        except BaseException as error:
            self.logger.fail_run(error)
            raise

    def _fit_epochs(
        self,
        model: Module,
        optimizer: Optimizer,
        schedule: Schedule | None,
        train_batches: Iterable[object],
        validation_batches: Iterable[object] | None,
    ) -> None:
        run_graph = trace_graph(_training_graph) if self.graph else None
        for epoch in range(self.max_epochs):
            if self._maximum_steps_reached():
                break
            self.current_epoch = epoch
            model.train()
            for batch in train_batches:
                if self._maximum_steps_reached():
                    break
                self._training_step(model, optimizer, schedule, batch, run_graph)

            if (
                validation_batches is not None
                and (epoch + 1) % self.validation_every_n_epochs == 0
            ):
                self._validate(model, validation_batches)
            if self._maximum_steps_reached():
                break

    def _training_step(
        self,
        model: Module,
        optimizer: Optimizer,
        schedule: Schedule | None,
        batch: object,
        run_graph: _TrainingGraph | None,
    ) -> None:
        step = self.global_step
        if run_graph is None:
            entries = _backward(model, optimizer, batch)
            tensors = _metric_tensors(entries)
            if schedule is not None:
                optimizer.lr = schedule(step)
            arrays = optimizer._step_with_outputs(tensors)
        else:
            if schedule is not None:
                optimizer.lr = schedule(step)
            with default_device(optimizer._parameters[0].placement):
                entries = run_graph(model, optimizer, batch)
            tensors = _metric_tensors(entries)
            arrays = tuple(t.numpy() for t in tensors)
        metrics = _metric_values(entries, tensors, arrays)
        self.global_step += 1

        if (
            self.checkpoint_every_n_steps is not None
            and self.global_step % self.checkpoint_every_n_steps == 0
        ):
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            save_checkpoint(
                model,
                optimizer,
                self.checkpoint_dir / f"step-{self.global_step}.ffckpt",
            )
        for name, value in metrics:
            self.logger.log_dynamic(name, value, step)

    def _validate(
        self,
        model: Module,
        validation_batches: Iterable[object],
    ) -> None:
        was_training = model.training
        model.eval()
        try:
            for batch in validation_batches:
                with _capture_logs() as logged:
                    output = model.validation_step(batch)
                metrics = _materialize_metrics(
                    _validation_metrics(output),
                    logged,
                )
                for name, value in metrics:
                    self.logger.log_dynamic(name, value, self.global_step)
        finally:
            model.train(was_training)

    def _maximum_steps_reached(self) -> bool:
        return self.max_steps is not None and self.global_step >= self.max_steps

    def _log_static_values(self, model: Module, optimizer: Optimizer) -> None:
        parameter_count = sum(prod(parameter.shape) for parameter in model.parameters())
        self.logger.log_static("model", type(model).__name__)
        self.logger.log_static("parameter_count", parameter_count)
        self.logger.log_static("optimizer", type(optimizer).__name__)
        for name, value in optimizer._hyperparameters().items():
            self.logger.log_static(f"optimizer.{name}", value)


def _backward(model: Module, optimizer: Optimizer, batch: object) -> _Metrics:
    optimizer.zero_grad()
    with _capture_logs() as logged:
        output = model.training_step(batch)
    loss = _training_loss(output)
    entries = _metric_entries((("loss", loss),), logged)
    loss.backward()
    return entries


def _training_graph(model: Module, optimizer: Optimizer, batch: object) -> _Metrics:
    entries = _backward(model, optimizer, batch)
    optimizer.step()
    return entries


def _optimizer_configuration(
    configured: Optimizer | tuple[Optimizer, Schedule],
) -> tuple[Optimizer, Schedule | None]:
    if isinstance(configured, Optimizer):
        return configured, None
    if (
        isinstance(configured, tuple)
        and len(configured) == 2
        and isinstance(configured[0], Optimizer)
        and callable(configured[1])
    ):
        return configured
    raise TypeError(
        "configure_optimizers() must return an Optimizer or "
        "an (Optimizer, schedule) tuple"
    )


def _training_loss(output: _StepOutput) -> Tensor:
    if isinstance(output, Tensor):
        loss = output
    elif isinstance(output, Mapping):
        if "loss" not in output:
            raise ValueError("training_step() result must contain a 'loss' entry")
        loss = output["loss"]
    else:
        raise TypeError("training_step() must return a Tensor or a mapping")
    if not isinstance(loss, Tensor):
        raise TypeError("training_step() loss must be a Tensor")
    _validate_scalar_tensor("loss", loss)
    return loss


def _validation_metrics(
    output: Tensor | Mapping[str, Tensor] | None,
) -> tuple[tuple[str, Tensor], ...]:
    if output is None:
        return ()
    if isinstance(output, Tensor):
        _validate_scalar_tensor("validation loss", output)
        return (("val_loss", output),)
    if isinstance(output, Mapping):
        if "loss" not in output:
            return ()
        loss = output["loss"]
        if not isinstance(loss, Tensor):
            raise TypeError("validation_step() loss must be a Tensor")
        _validate_scalar_tensor("validation loss", loss)
        return (("val_loss", loss),)
    raise TypeError("validation_step() must return a Tensor, mapping, or None")


def _materialize_metrics(
    automatic: Sequence[tuple[str, Tensor]],
    logged: Sequence[tuple[str, _LogValue]],
) -> list[tuple[str, float]]:
    entries = _metric_entries(automatic, logged)
    tensors = _metric_tensors(entries)
    arrays: tuple[Array, ...] = ()
    if tensors:
        result = evaluate(*tensors)
        arrays = (result,) if isinstance(result, np.ndarray) else result
    return _metric_values(entries, tensors, arrays)


def _metric_entries(
    automatic: Sequence[tuple[str, Tensor]],
    logged: Sequence[tuple[str, _LogValue]],
) -> list[tuple[str, _LogValue]]:
    entries: list[tuple[str, _LogValue]] = [*automatic, *logged]
    for name, value in entries:
        if isinstance(value, Tensor):
            _validate_scalar_tensor(f"metric {name!r}", value)
    return entries


def _metric_tensors(
    entries: Sequence[tuple[str, _LogValue]],
) -> tuple[Tensor, ...]:
    tensors: dict[str, Tensor] = {}
    for _, value in entries:
        if isinstance(value, Tensor):
            tensors.setdefault(value.name, value)
    return tuple(tensors.values())


def _metric_values(
    entries: Sequence[tuple[str, _LogValue]],
    tensors: Sequence[Tensor],
    arrays: Sequence[Array],
) -> list[tuple[str, float]]:
    materialized = {
        tensor.name: float(array.item())
        for tensor, array in zip(tensors, arrays, strict=True)
    }
    return [
        (
            name,
            materialized[value.name] if isinstance(value, Tensor) else float(value),
        )
        for name, value in entries
    ]


def _validate_scalar_tensor(name: str, value: Tensor) -> None:
    if prod(value.shape) != 1:
        raise ValueError(f"{name} must contain exactly one value, got {value.shape}")


def _positive_int(name: str, value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _optional_positive_int(name: str, value: object) -> int | None:
    if value is None:
        return None
    return _positive_int(name, value)


__all__ = ["Trainer"]
