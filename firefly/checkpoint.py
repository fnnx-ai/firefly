"""Resume training with model weights, optimizer state and random streams."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, cast

import numpy as np

from firefly._version import __version__
from firefly.ir import Array
from firefly.nn.module import Module
from firefly.optim.optimizer import Optimizer
from firefly.tensor import (
    Tensor,
    _FrameworkRngState,
    _Leaf,
    _restore_rng_state,
    _snapshot_rng_state,
    _store_array,
)

_FORMAT = "firefly-checkpoint"
_FORMAT_VERSION = 1
_METADATA_KEY = "metadata"
_INITIALIZER_RNG_KEY = "rng/initializer"


@dataclass(frozen=True, slots=True)
class _RandomStateMetadata:
    algorithm: str
    position: int
    has_gauss: int
    cached_gaussian: float


@dataclass(frozen=True, slots=True)
class _CheckpointMetadata:
    optimizer: str
    step: int
    global_seed: int
    next_random_op: int
    initializer: _RandomStateMetadata
    dropout: Mapping[str, _RandomStateMetadata]


def save(
    model: Module,
    optimizer: Optimizer,
    path: str | PathLike[str],
) -> None:
    """Save model, optimizer and Firefly random state for resuming training.

    The checkpoint excludes the data loader's position and shuffle state.
    """
    _validate_objects(model, optimizer)
    parameter_names = _parameter_names(model)
    state = _state_tensors(model, optimizer, parameter_names)
    rng = _snapshot_rng_state()
    arrays = {name: tensor.numpy() for name, tensor in state.items()}
    arrays[_INITIALIZER_RNG_KEY] = np.array(rng.initializer[1], copy=True)
    for stream, random_state in rng.dropout.items():
        arrays[_dropout_rng_key(stream)] = np.array(random_state[1], copy=True)
    metadata = _checkpoint_metadata(optimizer, rng)
    arrays[_METADATA_KEY] = np.asarray(
        json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    _write_archive(Path(path), arrays)


def load(
    model: Module,
    optimizer: Optimizer,
    path: str | PathLike[str],
) -> None:
    """Restore a checkpoint into an existing model and its matching optimizer."""
    _validate_objects(model, optimizer)
    parameter_names = _parameter_names(model)
    targets = _state_tensors(model, optimizer, parameter_names)
    arrays, raw_metadata = _read_archive(Path(path))
    metadata = _parse_metadata(raw_metadata)
    expected_rng = {
        _INITIALIZER_RNG_KEY,
        *(_dropout_rng_key(stream) for stream in metadata.dropout),
    }
    expected = set(targets) | expected_rng
    actual = set(arrays)
    errors = _state_errors(expected, actual, targets, expected_rng, arrays)
    expected_optimizer = type(optimizer).__name__
    if metadata.optimizer != expected_optimizer:
        errors.append(
            f"optimizer mismatch: expected {expected_optimizer!r}, "
            f"checkpoint contains {metadata.optimizer!r}"
        )
    if errors:
        raise ValueError("Error loading checkpoint: " + "; ".join(errors) + ".")

    rng = _decode_rng_state(metadata, arrays)
    # Complete all device allocations before publishing any checkpoint values.
    staged: list[tuple[_Leaf, object, Array]] = []
    for name, target in targets.items():
        leaf = target._expression.leaf
        if leaf is None:
            raise ValueError(f"Checkpoint target {name!r} is not a leaf tensor.")
        storage = _store_array(arrays[name], leaf.storage_placement)
        staged.append((leaf, storage, arrays[name]))
    for leaf, storage, array in staged:
        leaf.storage = storage
        leaf.grad = None
        if leaf.initializer:
            leaf.initializer_data = array
    optimizer._restore_step_count(metadata.step)
    _restore_rng_state(rng)


def _validate_objects(model: Module, optimizer: Optimizer) -> None:
    if not isinstance(model, Module):
        raise TypeError("model must be a firefly.nn.Module")
    if not isinstance(optimizer, Optimizer):
        raise TypeError("optimizer must be a firefly.optim.Optimizer")


def _parameter_names(model: Module) -> dict[int, str]:
    return {id(parameter): name for name, parameter in model.named_parameters()}


def _state_tensors(
    model: Module,
    optimizer: Optimizer,
    parameter_names: Mapping[int, str],
) -> dict[str, Tensor]:
    state: dict[str, Tensor] = {
        f"parameters/{name}": parameter for name, parameter in model.named_parameters()
    }
    state.update({f"buffers/{name}": buffer for name, buffer in model.named_buffers()})
    state.update(
        {
            f"optimizer/{name}": tensor
            for name, tensor in optimizer._checkpoint_state_tensors(
                parameter_names
            ).items()
        }
    )
    return state


def _checkpoint_metadata(
    optimizer: Optimizer,
    rng: _FrameworkRngState,
) -> dict[str, object]:
    return {
        "format": _FORMAT,
        "format_version": _FORMAT_VERSION,
        "firefly_version": __version__,
        "optimizer": type(optimizer).__name__,
        "step": optimizer.step_count,
        "rng": {
            "global_seed": rng.global_seed,
            "next_random_op": rng.next_random_op,
            "initializer": _random_state_metadata(rng.initializer),
            "dropout": {
                stream: _random_state_metadata(state)
                for stream, state in sorted(rng.dropout.items())
            },
        },
    }


def _random_state_metadata(
    state: tuple[str, Array, int, int, float],
) -> dict[str, object]:
    return {
        "algorithm": state[0],
        "position": state[2],
        "has_gauss": state[3],
        "cached_gaussian": state[4],
    }


def _dropout_rng_key(stream: str) -> str:
    return f"rng/dropout/{stream}"


def _write_archive(path: Path, arrays: Mapping[str, Array]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            ordered = cast(dict[str, Any], dict(sorted(arrays.items())))
            np.savez(output, **ordered)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _read_archive(path: Path) -> tuple[dict[str, Array], dict[str, object]]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("duplicate archive keys")
            if _METADATA_KEY not in archive.files:
                raise ValueError("missing metadata")
            metadata_array = archive[_METADATA_KEY]
            if metadata_array.shape != () or metadata_array.dtype.kind != "U":
                raise ValueError("metadata must be a scalar JSON string")
            decoded = json.loads(str(metadata_array.item()))
            if not isinstance(decoded, dict):
                raise ValueError("metadata must contain a JSON object")
            arrays = {
                name: np.array(archive[name], copy=True)
                for name in archive.files
                if name != _METADATA_KEY
            }
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load checkpoint {path}: {error}.") from error
    return arrays, cast(dict[str, object], decoded)


def _parse_metadata(metadata: Mapping[str, object]) -> _CheckpointMetadata:
    if metadata.get("format") != _FORMAT:
        raise ValueError("Checkpoint format is not supported.")
    if _integer(metadata.get("format_version"), "format_version") != _FORMAT_VERSION:
        raise ValueError("Checkpoint format version is not supported.")
    version = metadata.get("firefly_version")
    if not isinstance(version, str) or not version:
        raise ValueError("Checkpoint firefly_version must be a non-empty string.")
    optimizer = metadata.get("optimizer")
    if not isinstance(optimizer, str) or not optimizer:
        raise ValueError("Checkpoint optimizer must be a non-empty string.")
    step = _integer(metadata.get("step"), "step", minimum=0)
    rng = _mapping(metadata.get("rng"), "rng")
    global_seed = _integer(
        rng.get("global_seed"),
        "rng.global_seed",
        minimum=0,
        maximum=2**32 - 1,
    )
    next_random_op = _integer(
        rng.get("next_random_op"),
        "rng.next_random_op",
        minimum=0,
    )
    initializer = _parse_random_state_metadata(
        rng.get("initializer"),
        "rng.initializer",
    )
    raw_dropout = _mapping(rng.get("dropout"), "rng.dropout")
    dropout: dict[str, _RandomStateMetadata] = {}
    for stream, value in raw_dropout.items():
        if not isinstance(stream, str) or not stream:
            raise ValueError("Checkpoint RNG stream names must be non-empty strings.")
        dropout[stream] = _parse_random_state_metadata(
            value,
            f"rng.dropout.{stream}",
        )
    return _CheckpointMetadata(
        optimizer,
        step,
        global_seed,
        next_random_op,
        initializer,
        dropout,
    )


def _parse_random_state_metadata(
    value: object,
    name: str,
) -> _RandomStateMetadata:
    metadata = _mapping(value, name)
    algorithm = metadata.get("algorithm")
    if algorithm != "MT19937":
        raise ValueError(f"Checkpoint {name}.algorithm must be 'MT19937'.")
    position = _integer(
        metadata.get("position"),
        f"{name}.position",
        minimum=0,
        maximum=624,
    )
    has_gauss = _integer(
        metadata.get("has_gauss"),
        f"{name}.has_gauss",
        minimum=0,
        maximum=1,
    )
    cached_gaussian = metadata.get("cached_gaussian")
    if isinstance(cached_gaussian, bool) or not isinstance(
        cached_gaussian,
        int | float,
    ):
        raise ValueError(f"Checkpoint {name}.cached_gaussian must be a number.")
    resolved_cached = float(cached_gaussian)
    if not np.isfinite(resolved_cached):
        raise ValueError(f"Checkpoint {name}.cached_gaussian must be finite.")
    return _RandomStateMetadata(
        algorithm,
        position,
        has_gauss,
        resolved_cached,
    )


def _mapping(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"Checkpoint {name} must be a JSON object.")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"Checkpoint {name} keys must be strings.")
    return cast(dict[str, object], value)


def _integer(
    value: object,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if type(value) is not int:
        raise ValueError(f"Checkpoint {name} must be an integer.")
    resolved = value
    if minimum is not None and resolved < minimum:
        raise ValueError(f"Checkpoint {name} must be at least {minimum}.")
    if maximum is not None and resolved > maximum:
        raise ValueError(f"Checkpoint {name} must be at most {maximum}.")
    return resolved


def _state_errors(
    expected: set[str],
    actual: set[str],
    targets: Mapping[str, Tensor],
    rng_keys: set[str],
    arrays: Mapping[str, Array],
) -> list[str]:
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    shared = expected & actual
    expected_shapes = {
        **{name: tensor.shape for name, tensor in targets.items()},
        **dict.fromkeys(rng_keys, (624,)),
    }
    expected_dtypes = {
        **{name: np.dtype(tensor.dtype.value) for name, tensor in targets.items()},
        **dict.fromkeys(rng_keys, np.dtype(np.uint32)),
    }
    mismatched_shapes = [
        (name, expected_shapes[name], arrays[name].shape)
        for name in sorted(shared)
        if arrays[name].shape != expected_shapes[name]
    ]
    mismatched_dtypes = [
        (name, expected_dtypes[name], arrays[name].dtype)
        for name in sorted(shared)
        if arrays[name].dtype != expected_dtypes[name]
    ]
    errors: list[str] = []
    if missing:
        errors.append("missing keys: " + ", ".join(repr(name) for name in missing))
    if unexpected:
        errors.append(
            "unexpected keys: " + ", ".join(repr(name) for name in unexpected)
        )
    if mismatched_shapes:
        errors.append(
            "shape mismatches: "
            + ", ".join(
                f"{name!r} expected {expected_shape}, received {actual_shape}"
                for name, expected_shape, actual_shape in mismatched_shapes
            )
        )
    if mismatched_dtypes:
        errors.append(
            "dtype mismatches: "
            + ", ".join(
                f"{name!r} expected {expected_dtype}, received {actual_dtype}"
                for name, expected_dtype, actual_dtype in mismatched_dtypes
            )
        )
    return errors


def _decode_rng_state(
    metadata: _CheckpointMetadata,
    arrays: Mapping[str, Array],
) -> _FrameworkRngState:
    initializer = _random_state(
        metadata.initializer,
        arrays[_INITIALIZER_RNG_KEY],
    )
    dropout = {
        stream: _random_state(
            state_metadata,
            arrays[_dropout_rng_key(stream)],
        )
        for stream, state_metadata in metadata.dropout.items()
    }
    return _FrameworkRngState(
        metadata.global_seed,
        metadata.next_random_op,
        initializer,
        dropout,
    )


def _random_state(
    metadata: _RandomStateMetadata,
    keys: Array,
) -> tuple[str, Array, int, int, float]:
    state = (
        metadata.algorithm,
        np.array(keys, dtype=np.uint32, copy=True),
        metadata.position,
        metadata.has_gauss,
        metadata.cached_gaussian,
    )
    validator = np.random.RandomState()
    validator.set_state(state)
    return state


__all__ = ["load", "save"]
