from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import firefly as ff
from firefly.backends import get_backend

type Array = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
type Batch = tuple[Array, Array]


class _RecordingLogger:
    events: list[str]
    statics: dict[str, object]
    dynamics: list[tuple[str, float, int]]
    failures: list[BaseException]

    def __init__(self) -> None:
        self.events = []
        self.statics = {}
        self.dynamics = []
        self.failures = []

    def start_run(self, model: ff.nn.Module) -> None:
        self.events.append(f"start:{type(model).__name__}")

    def log_static(self, key: str, value: object) -> None:
        self.statics[key] = value

    def log_dynamic(self, key: str, value: float, step: int) -> None:
        self.dynamics.append((key, value, step))

    def log_model(self, model: ff.nn.Module) -> None:
        self.events.append(f"model:{type(model).__name__}")

    def finish_run(self) -> None:
        self.events.append("finish")

    def fail_run(self, error: BaseException) -> None:
        self.failures.append(error)
        self.events.append("fail")


class _RegressionModule(ff.nn.Module):
    projection: ff.nn.Linear
    training_modes: list[bool]
    validation_modes: list[bool]

    def __init__(self) -> None:
        super().__init__()
        self.projection = ff.nn.Linear(2, 1, dtype=ff.float64)
        self.training_modes = []
        self.validation_modes = []

    def forward(self, features: ff.Tensor) -> ff.Tensor:
        return cast(ff.Tensor, self.projection(features))

    def training_step(self, batch: Batch) -> Mapping[str, ff.Tensor]:
        self.training_modes.append(self.training)
        features, targets = _tensors(batch, self.projection.weight.placement)
        predictions = self(features)
        loss = ff.mse_loss(predictions, targets)
        self.log("mean_prediction", ff.reduce_mean(predictions))
        return {"loss": loss}

    def validation_step(self, batch: Batch) -> Mapping[str, ff.Tensor]:
        self.validation_modes.append(self.training)
        features, targets = _tensors(batch, self.projection.weight.placement)
        loss = ff.mse_loss(self(features), targets)
        self.log("validation_metric", loss)
        return {"loss": loss}

    def configure_optimizers(
        self,
    ) -> tuple[ff.optim.Optimizer, ff.optim.schedules.Schedule]:
        optimizer = ff.optim.SGD(
            self.parameters(),
            lr=0.1,
            momentum=0.5,
        )
        return optimizer, ff.optim.schedules.step_decay(0.1, 1, gamma=0.5)


class _InvalidTrainingModule(ff.nn.Module):
    parameter: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.parameter = ff.Parameter(np.asarray([1.0], dtype=np.float64))

    def training_step(self, batch: object) -> Mapping[str, ff.Tensor]:
        del batch
        return {}

    def configure_optimizers(self) -> ff.optim.Optimizer:
        return ff.optim.SGD(self.parameters(), lr=0.1)


class _MaterializationModule(ff.nn.Module):
    values: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.values = ff.Parameter(
            np.linspace(-0.75, 0.75, 19, dtype=np.float64),
            device="numpy",
        )

    def training_step(self, batch: object) -> ff.Tensor:
        del batch
        loss = ff.reduce_mean(ff.sin(self.values) ** 2)
        self.log("tracked_loss", loss)
        return loss

    def configure_optimizers(self) -> ff.optim.Optimizer:
        return ff.optim.SGD(self.parameters(), lr=0.05)


def _tensors(
    batch: Batch,
    placement: ff.Placement,
) -> tuple[ff.Tensor, ff.Tensor]:
    features, targets = batch
    return (
        ff.tensor(features, device=placement),
        ff.tensor(targets, device=placement),
    )


def _data() -> tuple[Array, Array]:
    features = np.asarray(
        [[-1.0, 0.5], [0.0, 1.0], [1.0, -0.5], [2.0, 1.5]],
        dtype=np.float64,
    )
    targets = (0.75 * features[:, :1] - 0.25 * features[:, 1:2]) + 0.1
    return features, targets


@pytest.mark.parametrize("graph", [False, True])
def test_trainer_runs_hooks_schedule_validation_checkpoints_and_logging(
    tmp_path: Path,
    graph: bool,
) -> None:
    ff.manual_seed(1201)
    with ff.default_device("numpy"):
        model = _RegressionModule()
    logger = _RecordingLogger()
    batches = ff.data.DataLoader(_data(), batch_size=2)
    trainer = ff.Trainer(
        graph=graph,
        max_epochs=3,
        max_steps=4,
        validation_every_n_epochs=2,
        checkpoint_every_n_steps=2,
        checkpoint_dir=tmp_path,
        logger=logger,
    )

    trainer.fit(model, batches, batches)

    assert trainer.global_step == 4
    assert trainer.optimizer is not None
    assert trainer.optimizer.step_count == 4
    assert trainer.optimizer.lr == pytest.approx(0.0125)
    assert model.training_modes == [True] * (1 if graph else 4)
    assert model.validation_modes == [False, False]
    assert model.training
    assert logger.events == [
        "start:_RegressionModule",
        "model:_RegressionModule",
        "finish",
    ]
    assert not logger.failures
    assert logger.statics == {
        "model": "_RegressionModule",
        "parameter_count": 3,
        "optimizer": "SGD",
        "optimizer.lr": 0.1,
        "optimizer.momentum": 0.5,
        "optimizer.weight_decay": 0.0,
    }
    assert [step for name, _, step in logger.dynamics if name == "loss"] == [0, 1, 2, 3]
    assert (
        len([value for name, value, _ in logger.dynamics if name == "mean_prediction"])
        == 4
    )
    assert len([value for name, value, _ in logger.dynamics if name == "val_loss"]) == 2
    assert (
        len(
            [value for name, value, _ in logger.dynamics if name == "validation_metric"]
        )
        == 2
    )
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "step-2.ffckpt",
        "step-4.ffckpt",
    ]


@pytest.mark.parametrize("graph", [False, True])
def test_trainer_materializes_metrics_with_the_optimizer_update(graph: bool) -> None:
    ff.clear_cache()
    backend = get_backend("numpy")
    before = backend.compile_count
    logger = _RecordingLogger()
    trainer = ff.Trainer(max_steps=3, logger=logger, graph=graph)

    trainer.fit(_MaterializationModule(), (None, None, None))

    assert backend.compile_count == before + 1
    losses = [value for name, value, _ in logger.dynamics if name == "loss"]
    tracked = [value for name, value, _ in logger.dynamics if name == "tracked_loss"]
    assert losses == tracked


def test_auto_logger_falls_back_and_training_completes_when_luml_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_integration(name: str) -> object:
        assert name == "firefly.integrations.luml"
        error = ModuleNotFoundError("No module named 'luml'")
        error.name = "luml"
        raise error

    monkeypatch.setattr("firefly.loggers.import_module", missing_integration)
    trainer = ff.Trainer(max_steps=1, logger="auto")
    with ff.default_device("numpy"):
        model = _RegressionModule()

    assert isinstance(trainer.logger, ff.ConsoleLogger)
    trainer.fit(model, (_data(),))
    assert trainer.global_step == 1


def test_trainer_notifies_logger_when_a_step_fails() -> None:
    with ff.default_device("numpy"):
        model = _InvalidTrainingModule()
    logger = _RecordingLogger()
    trainer = ff.Trainer(max_steps=1, logger=logger)

    with pytest.raises(ValueError, match="'loss'"):
        trainer.fit(model, (None,))

    assert logger.events == ["start:_InvalidTrainingModule", "fail"]
    assert len(logger.failures) == 1


def test_module_log_requires_an_active_trainer_step() -> None:
    model = ff.nn.Module()

    with pytest.raises(RuntimeError, match="Trainer"):
        model.log("metric", 1.0)
    with pytest.raises(ValueError, match="non-empty"):
        model.log("", 1.0)
    with pytest.raises(TypeError, match="scalar numbers or Tensors"):
        model.log("metric", cast(Any, np.asarray([1.0])))


def test_trainer_rejects_non_positive_cadences() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ff.Trainer(max_epochs=0)
    with pytest.raises(ValueError, match="positive integer"):
        ff.Trainer(max_steps=0)
    with pytest.raises(ValueError, match="positive integer"):
        ff.Trainer(validation_every_n_epochs=0)
    with pytest.raises(ValueError, match="positive integer"):
        ff.Trainer(checkpoint_every_n_steps=0)
