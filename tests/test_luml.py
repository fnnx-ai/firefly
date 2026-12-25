from __future__ import annotations

import json
import tarfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import firefly as ff

pytest.importorskip("luml", reason="luml integration requires luml-sdk")

from luml.artifacts.model import ModelReference
from luml.experiments.tracker import (
    ExperimentTracker,
)

from firefly.integrations.luml import LumlLogger, save_model


class _BundleModel(ff.nn.Module):
    weight: ff.Parameter
    bias: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = ff.Parameter(
            np.asarray([[0.5], [-0.25]], dtype=np.float32),
        )
        self.bias = ff.Parameter(np.asarray([0.1], dtype=np.float32))

    def forward(self, features: ff.Tensor) -> ff.Tensor:
        return features @ self.weight + self.bias


class _TrainingModel(_BundleModel):
    def training_step(
        self,
        batch: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]],
    ) -> Mapping[str, ff.Tensor]:
        features, targets = batch
        loss = ff.mse_loss(self(features), targets)
        self.log("fit_loss", loss)
        return {"loss": loss}

    def configure_optimizers(self) -> ff.optim.Optimizer:
        return ff.optim.SGD(self.parameters(), lr=0.05)


def _read_json(archive: tarfile.TarFile, name: str) -> Any:  # noqa: ANN401
    member = archive.extractfile(name)
    assert member is not None
    return json.loads(member.read())


def _metadata(path: str | Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with tarfile.open(path, "r:") as archive:
        for member in archive.getmembers():
            if (
                member.isfile()
                and member.name.startswith("meta")
                and member.name.endswith(".json")
                and "/" not in member.name
            ):
                entries.extend(
                    cast(
                        list[dict[str, Any]],
                        _read_json(archive, member.name),
                    )
                )
    return entries


def _training_data() -> tuple[
    np.ndarray[Any, np.dtype[np.float32]],
    np.ndarray[Any, np.dtype[np.float32]],
]:
    features = np.asarray(
        [[-1.0, 0.5], [0.0, 1.0], [1.0, -0.5], [2.0, 1.5]],
        dtype=np.float32,
    )
    targets = (0.75 * features[:, :1] - 0.25 * features[:, 1:2] + 0.1).astype(
        np.float32
    )
    return features, targets


def test_save_model_writes_luml_pipeline_metadata_and_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module_directory = tmp_path / "modules"
    module_directory.mkdir()
    module_path = module_directory / "custom_module.py"
    module_path.write_text("VALUE = 1\n")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "model.luml"
    metrics = {"accuracy": 0.875, "loss": 0.125}

    reference = save_model(
        _BundleModel().eval(),
        _training_data()[0],
        path=path,
        dependencies=["fnnx[core]==0.0.12"],
        extra_dependencies=["custom-runtime==1.2.3"],
        extra_code_modules=["modules/custom_module.py"],
        manifest_model_name="regressor",
        manifest_model_version="2.0",
        manifest_model_description="A strict pipeline model.",
        manifest_extra_producer_tags=["team::candidate:v1"],
        metrics=metrics,
    )

    assert isinstance(reference, ModelReference)
    assert Path(reference.path) == path
    assert reference.validate()
    with tarfile.open(path, "r:") as archive:
        manifest = cast(dict[str, Any], _read_json(archive, "manifest.json"))
        variant = cast(dict[str, Any], _read_json(archive, "variant_config.json"))
        operations = cast(list[dict[str, Any]], _read_json(archive, "ops.json"))
        environment = cast(dict[str, Any], _read_json(archive, "env.json"))
        names = set(archive.getnames())

    assert manifest["variant"] == "pipeline"
    assert manifest["name"] == "regressor"
    assert manifest["version"] == "2.0"
    assert manifest["description"] == "A strict pipeline model."
    assert manifest["producer_name"] == "luml.ai"
    assert manifest["producer_tags"] == [
        "luml.ai::firefly:v1",
        "firefly-nn::model:v1",
        "team::candidate:v1",
    ]
    assert len(variant["nodes"]) == 1
    assert operations[0]["op"] == "ONNX_v1"
    assert environment["python3::conda_pip"]["dependencies"] == [
        {"package": "fnnx[core]==0.0.12"},
        {"package": "custom-runtime==1.2.3"},
    ]
    assert "variant_artifacts/extra_modules/custom_module.py" in names
    registry_metadata = next(
        entry
        for entry in _metadata(path)
        if "dataforce.studio::registry_metrics:v1" in entry["producer_tags"]
    )
    assert registry_metadata["payload"] == {"metrics": metrics}


def test_save_model_reference_is_accepted_by_experiment_tracker(
    tmp_path: Path,
) -> None:
    reference = save_model(
        _BundleModel().eval(),
        _training_data()[0],
        path=tmp_path / "accepted.luml",
    )
    tracker = ExperimentTracker(f"sqlite://{tmp_path / 'experiments'}")
    experiment_id = tracker.start_experiment(name="acceptance")

    stored = tracker.log_model(reference, experiment_id=experiment_id)
    tracker.end_experiment(experiment_id)

    assert isinstance(stored, ModelReference)
    assert Path(stored.path).exists()
    assert stored.validate()
    models = tracker.get_models(experiment_id)
    assert len(models) == 1
    assert models[0].experiment_id == experiment_id


@pytest.mark.parametrize(
    ("metrics", "error_type"),
    [
        ({"loss": float("nan")}, ValueError),
        ({"loss": "not-a-number"}, TypeError),
    ],
)
def test_save_model_rejects_invalid_registry_metrics(
    tmp_path: Path,
    metrics: object,
    error_type: type[Exception],
) -> None:
    path = tmp_path / "invalid-metrics.luml"

    with pytest.raises(error_type, match="metric values"):
        save_model(
            _BundleModel().eval(),
            _training_data()[0],
            path=path,
            metrics=cast(Any, metrics),
        )

    assert not path.exists()


def test_save_model_does_not_replace_destination_when_a_module_is_missing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "atomic.luml"
    path.write_bytes(b"existing")

    with pytest.raises(FileNotFoundError, match="does not exist"):
        save_model(
            _BundleModel().eval(),
            _training_data()[0],
            path=path,
            extra_code_modules=[str(tmp_path / "missing.py")],
        )

    assert path.read_bytes() == b"existing"


def test_luml_logger_tracks_run_packages_metrics_and_links_model(
    tmp_path: Path,
) -> None:
    features, targets = _training_data()
    model = _TrainingModel()
    logger = LumlLogger(
        inputs={"features": features},
        connection_string=f"sqlite://{tmp_path / 'experiments'}",
        experiment_name="firefly-training",
        manifest_model_name="trained-regressor",
    )
    trainer = ff.Trainer(max_epochs=2, logger=logger)

    trainer.fit(model, ((features, targets),))

    assert logger.experiment_id is not None
    assert logger.model_reference is not None
    assert logger.model_reference.validate()
    assert logger.tracker.current_experiment_id is None
    experiment = logger.tracker.get_experiment(logger.experiment_id)
    assert experiment is not None
    assert experiment.metadata.status == "completed"
    models = logger.tracker.get_models(logger.experiment_id)
    assert len(models) == 1
    assert Path(logger.model_reference.path).is_relative_to(tmp_path / "experiments")
    assert Path(logger.model_reference.path).as_posix().endswith(models[0].path)
    assert models[0].size == Path(logger.model_reference.path).stat().st_size
    assert experiment.static_params == {
        "model": "_TrainingModel",
        "parameter_count": 3,
        "optimizer": "SGD",
        "optimizer.lr": 0.05,
        "optimizer.momentum": 0.0,
        "optimizer.weight_decay": 0.0,
    }
    loss_history = logger.tracker.get_experiment_metric_history(
        logger.experiment_id,
        "loss",
    )
    fit_loss_history = logger.tracker.get_experiment_metric_history(
        logger.experiment_id,
        "fit_loss",
    )
    assert [entry["step"] for entry in loss_history] == [0, 1]
    assert [entry["step"] for entry in fit_loss_history] == [0, 1]
    assert [entry["value"] for entry in fit_loss_history] == pytest.approx(
        [entry["value"] for entry in loss_history]
    )
    entries = _metadata(logger.model_reference.path)
    registry_metadata = next(
        entry
        for entry in entries
        if "dataforce.studio::registry_metrics:v1" in entry["producer_tags"]
    )
    snapshot_metadata = next(
        entry
        for entry in entries
        if "dataforce.studio::experiment_snapshot:v1" in entry["producer_tags"]
    )
    with tarfile.open(logger.model_reference.path, "r:") as archive:
        names = set(archive.getnames())
    snapshot_prefix = f"meta_artifacts/{snapshot_metadata['id']}"
    assert {
        f"{snapshot_prefix}/exp.db.zip",
        f"{snapshot_prefix}/attachments.tar",
        f"{snapshot_prefix}/attachments.index.json",
    } <= names
    assert registry_metadata["payload"]["metrics"]["loss"] == pytest.approx(
        loss_history[-1]["value"]
    )
    assert registry_metadata["payload"]["metrics"]["fit_loss"] == pytest.approx(
        loss_history[-1]["value"]
    )
    assert snapshot_metadata["producer"] == "luml.ai"
    assert model.training


def test_luml_logger_marks_failed_runs(tmp_path: Path) -> None:
    logger = LumlLogger(
        connection_string=f"sqlite://{tmp_path / 'experiments'}",
        experiment_name="failed-training",
    )
    model = _BundleModel()
    logger.start_run(model)
    assert logger.experiment_id is not None

    logger.fail_run(RuntimeError("training failed"))

    experiment = logger.tracker.get_experiment(logger.experiment_id)
    assert experiment is not None
    assert experiment.metadata.status == "error"
    assert logger.tracker.current_experiment_id is None
