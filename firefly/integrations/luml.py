from __future__ import annotations

import json
import math
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from io import BytesIO
from numbers import Real
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, cast
from uuid import uuid4
from warnings import warn

from luml import __version__ as _luml_version
from luml._constants import (
    FNNX_PRODUCER_NAME,
)
from luml.artifacts.model import ModelReference
from luml.experiments.tracker import (
    ExperimentTracker,
)
from luml.utils.deps import (
    find_dependencies,
    has_dependency,
)
from luml.utils.time import get_epoch

from firefly.fnnx import (
    _default_bundle_options,
    _save_bundle,
)
from firefly.nn.module import Module
from firefly.onnx import ExampleInputs

type Dependencies = Literal["default", "all"] | list[str]
type ExtraCodeModules = list[str] | Literal["auto"] | None

_FIREFLY_PRODUCER_TAG = "fnnx.ai::firefly:v1"
_REGISTRY_METRICS_TAG = "dataforce.studio::registry_metrics:v1"


def save_model(
    model: Module,
    inputs: ExampleInputs,
    path: str | PathLike[str] | None = None,
    dependencies: Dependencies = "default",
    extra_dependencies: list[str] | None = None,
    extra_code_modules: ExtraCodeModules = None,
    manifest_model_name: str | None = None,
    manifest_model_version: str | None = None,
    manifest_model_description: str | None = None,
    manifest_extra_producer_tags: list[str] | None = None,
    metrics: Mapping[str, int | float] | None = None,
) -> ModelReference:
    _validate_manifest_metadata(
        manifest_model_name,
        manifest_model_version,
        manifest_model_description,
        manifest_extra_producer_tags,
    )
    default_options = _default_bundle_options(type(model).__name__)
    runtime_dependencies, modules = _resolve_environment(
        dependencies,
        extra_dependencies,
        extra_code_modules,
        default_options.runtime_dependencies,
    )
    metadata = default_options.metadata
    if metrics is not None:
        metadata = (*metadata, _registry_metrics(metrics))
    options = replace(
        default_options,
        model_name=manifest_model_name,
        model_version=manifest_model_version,
        model_description=manifest_model_description,
        producer_name=FNNX_PRODUCER_NAME,
        producer_version=_luml_version,
        producer_tags=(
            _FIREFLY_PRODUCER_TAG,
            *default_options.producer_tags,
            *(manifest_extra_producer_tags or ()),
        ),
        runtime_dependencies=runtime_dependencies,
        metadata=metadata,
        extra_code_modules=modules,
    )
    destination = Path(path or f"firefly_model_{get_epoch()}.luml")
    _save_bundle(model, destination, inputs, options=options)
    return _FnnxModelReference(str(destination))


class LumlLogger:
    tracker: ExperimentTracker
    experiment_id: str | None
    model_reference: ModelReference | None

    def __init__(
        self,
        inputs: ExampleInputs | None = None,
        *,
        connection_string: str = "sqlite://./experiments",
        experiment_name: str | None = None,
        experiment_group: str = "default",
        experiment_tags: Sequence[str] | None = None,
        dependencies: Dependencies = "default",
        extra_dependencies: list[str] | None = None,
        extra_code_modules: ExtraCodeModules = None,
        manifest_model_name: str | None = None,
        manifest_model_version: str | None = None,
        manifest_model_description: str | None = None,
        manifest_extra_producer_tags: list[str] | None = None,
    ) -> None:
        self.tracker = ExperimentTracker(connection_string)
        self.experiment_id = None
        self.model_reference = None
        self._inputs = inputs
        self._experiment_name = experiment_name
        self._experiment_group = experiment_group
        self._experiment_tags = (
            None if experiment_tags is None else list(experiment_tags)
        )
        self._dependencies = dependencies
        self._extra_dependencies = (
            None if extra_dependencies is None else list(extra_dependencies)
        )
        self._extra_code_modules = (
            list(extra_code_modules)
            if isinstance(extra_code_modules, list)
            else extra_code_modules
        )
        self._manifest_model_name = manifest_model_name
        self._manifest_model_version = manifest_model_version
        self._manifest_model_description = manifest_model_description
        self._manifest_extra_producer_tags = (
            None
            if manifest_extra_producer_tags is None
            else list(manifest_extra_producer_tags)
        )
        self._metrics: dict[str, float] = {}
        self._active = False

    def start_run(self, model: Module) -> None:
        if self._active:
            raise RuntimeError("A luml experiment is already active.")
        self._metrics.clear()
        self.model_reference = None
        self.experiment_id = self.tracker.start_experiment(
            name=self._experiment_name or type(model).__name__,
            group=self._experiment_group,
            tags=self._experiment_tags,
        )
        self._active = True

    def log_static(self, key: str, value: object) -> None:
        self.tracker.log_static(key, value, experiment_id=self._active_id())

    def log_dynamic(self, key: str, value: float, step: int) -> None:
        self.tracker.log_dynamic(
            key,
            value,
            step,
            experiment_id=self._active_id(),
        )
        self._metrics[key] = value

    def log_model(self, model: Module) -> None:
        if self._inputs is None:
            return
        experiment_id = self._active_id()
        with TemporaryDirectory(prefix="firefly-luml-") as directory:
            was_training = model.training
            model.eval()
            try:
                reference = save_model(
                    model,
                    self._inputs,
                    path=Path(directory) / "model.luml",
                    dependencies=self._dependencies,
                    extra_dependencies=self._extra_dependencies,
                    extra_code_modules=self._extra_code_modules,
                    manifest_model_name=self._manifest_model_name,
                    manifest_model_version=self._manifest_model_version,
                    manifest_model_description=self._manifest_model_description,
                    manifest_extra_producer_tags=(self._manifest_extra_producer_tags),
                    metrics=self._metrics,
                )
            finally:
                model.train(was_training)
            self.tracker.link_to_model(reference, experiment_id=experiment_id)
            stored = self.tracker.log_model(
                reference,
                name=self._manifest_model_name or type(model).__name__,
                experiment_id=experiment_id,
            )
            self.model_reference = stored

    def finish_run(self) -> None:
        experiment_id = self._active_id()
        self.tracker.end_experiment(experiment_id)
        self._active = False

    def fail_run(self, error: BaseException) -> None:
        del error
        if not self._active or self.experiment_id is None:
            return
        self.tracker.fail_experiment(self.experiment_id)
        self._active = False

    def _active_id(self) -> str:
        if not self._active or self.experiment_id is None:
            raise RuntimeError("No active luml experiment.")
        return self.experiment_id


class _FnnxModelReference(ModelReference):  # type: ignore[misc]
    path: str

    def _append_metadata(
        self,
        idx: str | None,
        tags: list[str],
        payload: dict[str, Any],
        data: list[Any],
        prefix: str | None = None,
    ) -> None:
        entry_id = idx or uuid4().hex
        if prefix is not None:
            encoded_prefix = prefix.replace(":", "~c~").replace("/", "~s~")
            entry_id = f"{encoded_prefix}~~et~~{entry_id}"
        metadata = [
            {
                "id": entry_id,
                "producer": FNNX_PRODUCER_NAME,
                "producer_version": _luml_version,
                "producer_tags": tags,
                "payload": payload,
            }
        ]
        with tarfile.open(self.path, "a") as archive:
            _add_bytes(
                archive,
                f"meta-{uuid4().hex}.json",
                json.dumps(metadata).encode(),
            )
            for item in data:
                _add_bytes(
                    archive,
                    f"meta_artifacts/{entry_id}/{item.remote_path}",
                    cast(bytes, item.file.get_content()),
                )


def _resolve_environment(
    dependencies: Dependencies,
    extra_dependencies: list[str] | None,
    extra_code_modules: ExtraCodeModules,
    default_dependencies: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if extra_dependencies is not None and not isinstance(extra_dependencies, list):
        raise TypeError("extra_dependencies must be a list or None")
    auto_dependencies: list[str] = []
    auto_modules: list[str] = []
    if dependencies == "all" or extra_code_modules == "auto":
        auto_dependencies, auto_modules = cast(
            tuple[list[str], list[str]],
            find_dependencies(),
        )

    if dependencies == "default":
        resolved_dependencies = list(default_dependencies)
    elif dependencies == "all":
        resolved_dependencies = auto_dependencies
    elif isinstance(dependencies, list):
        resolved_dependencies = list(dependencies)
        if not has_dependency(resolved_dependencies, "fnnx"):
            warn(
                "The provided list of dependencies does not contain `fnnx`.",
                stacklevel=2,
            )
    else:
        raise TypeError("dependencies must be 'default', 'all', or a list")
    resolved_dependencies.extend(extra_dependencies or ())
    _validate_strings("dependencies", resolved_dependencies)

    if extra_code_modules == "auto":
        resolved_modules = auto_modules
    elif isinstance(extra_code_modules, list):
        resolved_modules = list(extra_code_modules)
    elif extra_code_modules is None:
        resolved_modules = []
    else:
        raise TypeError("extra_code_modules must be 'auto', a list, or None")
    _validate_strings("extra_code_modules", resolved_modules)
    return tuple(resolved_dependencies), tuple(resolved_modules)


def _validate_strings(name: str, values: Sequence[str]) -> None:
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must contain only non-empty strings")


def _registry_metrics(
    metrics: Mapping[str, int | float],
) -> Mapping[str, Any]:
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping")
    normalized: dict[str, float] = {}
    for name, value in metrics.items():
        if not isinstance(name, str) or not name:
            raise ValueError("metric names must be non-empty strings")
        raw_value: object = value
        if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
            raise TypeError("metric values must be real numbers")
        normalized_value = float(raw_value)
        if not math.isfinite(normalized_value):
            raise ValueError("metric values must be finite")
        normalized[name] = normalized_value
    return {
        "id": "registry_metrics",
        "producer": FNNX_PRODUCER_NAME,
        "producer_version": _luml_version,
        "producer_tags": [_REGISTRY_METRICS_TAG],
        "payload": {"metrics": normalized},
    }


def _validate_manifest_metadata(
    name: str | None,
    version: str | None,
    description: str | None,
    extra_tags: list[str] | None,
) -> None:
    for field_name, value in (
        ("manifest_model_name", name),
        ("manifest_model_version", version),
        ("manifest_model_description", description),
    ):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{field_name} must be a string or None")
    if extra_tags is not None and not isinstance(extra_tags, list):
        raise TypeError("manifest_extra_producer_tags must be a list or None")
    _validate_strings("manifest_extra_producer_tags", extra_tags or ())


def _add_bytes(archive: tarfile.TarFile, name: str, value: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(value)
    info.mode = 0o644
    archive.addfile(info, BytesIO(value))


__all__ = ["LumlLogger", "save_model"]
