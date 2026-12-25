"""Read and write FNNX bundles. Static bundles support native C inference."""

from __future__ import annotations

import json
import re
import sys
import tarfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version as package_version
from io import BytesIO
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, cast

import numpy as np
from fnnx.validators.model_schema import (  # type: ignore[import-untyped]
    validate_manifest,
    validate_op_instances,
    validate_variant,
)

from firefly._onnx_import import ImportedModel, ParameterPolicy
from firefly._version import __version__
from firefly.ir import OPERATOR_REGISTRY, Array
from firefly.nn.module import Module
from firefly.onnx import DynamicAxes, ExampleInputs, export
from onnx import (
    AttributeProto,
    GraphProto,
    ModelProto,
    NodeProto,
    ValueInfoProto,
    helper,
    load_model_from_string,
    numpy_helper,
    shape_inference,
)

__all__ = ["load", "save"]

type _ReadFile = Callable[[str], bytes]

_MODEL_ID = "model"
_PRODUCER_TAG = "firefly-nn::model:v1"
_OP_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_]+$")
_C_ARRAY_DTYPES = frozenset(
    (
        "Array[bool]",
        "Array[float32]",
        "Array[float64]",
        "Array[int8]",
        "Array[int32]",
        "Array[int64]",
        "Array[uint8]",
    )
)


@dataclass(frozen=True, slots=True)
class _BundleOptions:
    model_name: str | None
    model_version: str | None
    model_description: str | None
    producer_name: str
    producer_version: str
    producer_tags: tuple[str, ...]
    runtime_dependencies: tuple[str, ...]
    metadata: tuple[Mapping[str, Any], ...]
    extra_code_modules: tuple[str, ...] = ()


def save(
    model: Module,
    path: str | PathLike[str],
    inputs: ExampleInputs,
    *,
    dynamic_axes: DynamicAxes | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    static: bool = False,
) -> None:
    """Export a module and its weights as an FNNX bundle.

    Use model.eval() for inference and supply representative inputs. Set
    static=True to validate a fixed-shape bundle for later C compilation.
    Use ff.save_checkpoint to resume training with optimizer state.
    """
    _save_bundle(
        model,
        path,
        inputs,
        options=_default_bundle_options(type(model).__name__),
        dynamic_axes=dynamic_axes,
        input_names=input_names,
        output_names=output_names,
        static=static,
    )


def _save_bundle(
    model: Module,
    path: str | PathLike[str],
    inputs: ExampleInputs,
    *,
    options: _BundleOptions,
    dynamic_axes: DynamicAxes | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    static: bool = False,
) -> None:
    exported = export(
        model,
        inputs,
        dynamic_axes=dynamic_axes,
        input_names=input_names,
        output_names=output_names,
    )
    documents = _bundle_documents(exported, options)
    if static:
        _validate_static_export(exported, documents)
    destination = Path(path)
    with NamedTemporaryFile(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)

    try:
        with tarfile.open(
            temporary_path,
            mode="w",
            format=tarfile.PAX_FORMAT,
        ) as archive:
            _add_directory(archive, "ops_artifacts")
            _add_directory(archive, f"ops_artifacts/{_MODEL_ID}")
            _add_directory(archive, "variant_artifacts")
            _add_directory(archive, "meta_artifacts")
            for name, document in documents.items():
                _add_bytes(archive, name, _json_bytes(document))
            _add_bytes(
                archive,
                f"ops_artifacts/{_MODEL_ID}/model.onnx",
                exported.SerializeToString(),
            )
            _add_extra_code_modules(archive, options.extra_code_modules)
        temporary_path.replace(destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def load(
    path: str | PathLike[str],
    *,
    parameters: ParameterPolicy = "all",
) -> ImportedModel:
    """Load a Firefly FNNX bundle as a module. Use parameters='none' to freeze it."""
    with _open_bundle(Path(path)) as read:
        manifest = _json_object(read, "manifest.json")
        ops = _json_list(read, "ops.json")
        variant = _json_object(read, "variant_config.json")
        op_id = _validate_single_onnx_pipeline(manifest, ops, variant)
        model_bytes = read(f"ops_artifacts/{op_id}/model.onnx")

    try:
        model = load_model_from_string(model_bytes)
    except Exception as error:
        raise ValueError("FNNX ONNX artifact is not a valid ModelProto.") from error
    return ImportedModel(model, parameters)


def _default_bundle_options(model_name: str) -> _BundleOptions:
    return _BundleOptions(
        model_name=model_name,
        model_version=__version__,
        model_description=None,
        producer_name="firefly-nn",
        producer_version=__version__,
        producer_tags=(_PRODUCER_TAG,),
        runtime_dependencies=(
            f"fnnx[core]=={package_version('fnnx')}",
            "onnxruntime>=1.24",
        ),
        metadata=(
            {
                "id": "firefly_model",
                "producer": "firefly-nn",
                "producer_version": __version__,
                "producer_tags": [_PRODUCER_TAG],
                "payload": {},
            },
        ),
    )


def _bundle_documents(
    model: ModelProto,
    options: _BundleOptions,
) -> dict[str, Any]:
    input_specs = [_tensor_spec(value) for value in model.graph.input]
    output_specs = [_tensor_spec(value) for value in model.graph.output]
    input_names = [value.name for value in model.graph.input]
    output_names = [value.name for value in model.graph.output]
    manifest_inputs = [
        {
            "name": name,
            "content_type": "NDJSON",
            **specification,
        }
        for name, specification in zip(input_names, input_specs, strict=True)
    ]
    manifest_outputs = [
        {
            "name": name,
            "content_type": "NDJSON",
            **specification,
        }
        for name, specification in zip(output_names, output_specs, strict=True)
    ]
    manifest = {
        "variant": "pipeline",
        "name": options.model_name,
        "version": options.model_version,
        "description": options.model_description,
        "producer_name": options.producer_name,
        "producer_version": options.producer_version,
        "producer_tags": list(options.producer_tags),
        "inputs": manifest_inputs,
        "outputs": manifest_outputs,
        "dynamic_attributes": [],
        "env_vars": [],
    }
    ops = [
        {
            "id": _MODEL_ID,
            "op": "ONNX_v1",
            "inputs": input_specs,
            "outputs": output_specs,
            "attributes": _onnx_attributes(model),
            "dynamic_attributes": {},
        }
    ]
    variant = {
        "nodes": [
            {
                "op_instance_id": _MODEL_ID,
                "inputs": input_names,
                "outputs": output_names,
                "extra_dynattrs": {},
            }
        ]
    }
    environment = {
        "python3::conda_pip": {
            "python_version": (
                f"{sys.version_info.major}.{sys.version_info.minor}."
                f"{sys.version_info.micro}"
            ),
            "build_dependencies": [],
            "dependencies": [
                {"package": dependency} for dependency in options.runtime_dependencies
            ],
        }
    }
    return {
        "manifest.json": manifest,
        "ops.json": ops,
        "variant_config.json": variant,
        "dtypes.json": {},
        "env.json": environment,
        "meta.json": [dict(entry) for entry in options.metadata],
    }


def _validate_static_export(
    model: ModelProto,
    documents: Mapping[str, Any],
) -> None:
    violations = _static_bundle_violations(documents)
    violations.extend(_static_graph_violations(model))
    if violations:
        details = "\n".join(f"- {violation}" for violation in violations)
        raise ValueError(f"Static export validation failed:\n{details}")


def _static_bundle_violations(documents: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    manifest = cast(dict[str, Any], documents["manifest.json"])
    ops = cast(list[dict[str, Any]], documents["ops.json"])
    variant = cast(dict[str, Any], documents["variant_config.json"])
    violations.extend(_fnnx_schema_violations(manifest, ops, variant))
    _static_manifest_contract_violations(manifest, violations)
    instances = _static_op_contract_violations(ops, violations)
    _static_variant_contract_violations(variant, instances, violations)
    return violations


def _fnnx_schema_violations(
    manifest: dict[str, Any],
    ops: list[dict[str, Any]],
    variant: dict[str, Any],
) -> list[str]:
    violations: list[str] = []
    for filename, validator, value in (
        ("manifest.json", validate_manifest, manifest),
        ("ops.json", validate_op_instances, ops),
        (
            "variant_config.json",
            lambda config: validate_variant(manifest.get("variant"), config),
            variant,
        ),
    ):
        try:
            validator(value)
        except Exception as error:
            violations.append(f"{filename} violates the FNNX schema: {error}")
    return violations


def _static_manifest_contract_violations(
    manifest: Mapping[str, Any],
    violations: list[str],
) -> None:
    if manifest.get("variant") != "pipeline":
        violations.append("manifest variant must be 'pipeline'")
    dynamic_attributes = cast(list[dict[str, Any]], manifest["dynamic_attributes"])
    if dynamic_attributes:
        names = ", ".join(repr(entry["name"]) for entry in dynamic_attributes)
        violations.append(f"manifest declares dynamic attribute(s) {names}")
    for role in ("inputs", "outputs"):
        entries = cast(list[dict[str, Any]], manifest[role])
        for entry in entries:
            label = f"manifest {role[:-1]} {entry['name']!r}"
            if entry.get("content_type") != "NDJSON":
                violations.append(f"{label} must use NDJSON content")
            _c_tensor_violations(entry, label, violations)


def _static_op_contract_violations(
    ops: list[dict[str, Any]],
    violations: list[str],
) -> dict[str, dict[str, Any]]:
    instances = {entry["id"]: entry for entry in ops}
    for instance in ops:
        label = f"op instance {instance['id']!r}"
        if instance.get("op") != "ONNX_v1":
            violations.append(f"{label} must use ONNX_v1")
        _declared_dynamic_attribute_violations(
            label,
            instance["dynamic_attributes"],
            violations,
        )
        attributes = cast(dict[str, Any], instance["attributes"])
        if attributes.get("requires_ort_extensions") is not False:
            violations.append(f"{label} requires ONNX Runtime extensions")
        if attributes.get("has_external_data") is not False:
            violations.append(f"{label} uses ONNX external data")
        for role in ("inputs", "outputs"):
            entries = cast(list[dict[str, Any]], instance[role])
            for index, entry in enumerate(entries):
                _c_tensor_violations(entry, f"{label} {role[:-1]} {index}", violations)
    return instances


def _static_variant_contract_violations(
    variant: Mapping[str, Any],
    instances: Mapping[str, dict[str, Any]],
    violations: list[str],
) -> None:
    for node in cast(list[dict[str, Any]], variant["nodes"]):
        op_id = cast(str, node["op_instance_id"])
        label = f"pipeline node {op_id!r}"
        _declared_dynamic_attribute_violations(
            label,
            node["extra_dynattrs"],
            violations,
        )
        instance = instances.get(op_id)
        if instance is None:
            violations.append(f"{label} references an unknown op instance")
            continue
        for role in ("inputs", "outputs"):
            wired = cast(list[str], node[role])
            declared = cast(list[dict[str, Any]], instance[role])
            if len(wired) != len(declared):
                violations.append(
                    f"{label} wires {len(wired)} {role}, "
                    f"but its op declares {len(declared)}"
                )


def _c_tensor_violations(
    entry: Mapping[str, Any],
    label: str,
    violations: list[str],
) -> None:
    dtype = entry.get("dtype")
    if dtype not in _C_ARRAY_DTYPES:
        violations.append(
            f"{label} has dtype {dtype!r}; static C export supports "
            f"{', '.join(sorted(_C_ARRAY_DTYPES))}"
        )
    shape = entry.get("shape")
    if not isinstance(shape, list):
        violations.append(f"{label} shape must be a list")
        return
    for axis, dimension in enumerate(shape):
        if type(dimension) is int and dimension >= 0:
            continue
        if isinstance(dimension, str):
            violations.append(
                f"{label} axis {axis} has dynamic dimension {dimension!r}"
            )
        else:
            violations.append(
                f"{label} axis {axis} has invalid dimension {dimension!r}"
            )


def _declared_dynamic_attribute_violations(
    owner: str,
    value: Mapping[str, Any],
    violations: list[str],
) -> None:
    if not value:
        return
    listed = ", ".join(repr(name) for name in value)
    violations.append(f"{owner} declares dynamic attribute(s) {listed}")


def _static_graph_violations(model: ModelProto) -> list[str]:
    violations: list[str] = []
    try:
        inferred = shape_inference.infer_shapes(model, strict_mode=True)
    except Exception as error:
        violations.append(f"ONNX static shape inference failed: {error}")
        return violations
    _check_static_body(inferred.graph, {}, violations)
    return violations


def _check_static_body(
    graph: GraphProto,
    outer: Mapping[str, Array],
    violations: list[str],
) -> None:
    for value in (*graph.input, *graph.output, *graph.value_info):
        _onnx_tensor_type_violations(value, violations)
    initializers = dict(outer)
    for initializer in graph.initializer:
        _onnx_element_type_violations(
            initializer.name, initializer.data_type, violations
        )
        initializers[initializer.name] = numpy_helper.to_array(initializer)
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == AttributeProto.GRAPH:
                _check_static_body(attribute.g, initializers, violations)
        _check_static_node(node, initializers, violations)


def _check_static_node(
    node: NodeProto, initializers: Mapping[str, Array], violations: list[str]
) -> None:
    label = f"node {node.name!r}" if node.name else f"{node.op_type} node"
    if node.domain not in {"", "ai.onnx"} or node.op_type not in OPERATOR_REGISTRY:
        violations.append(f"{label} uses unsupported operator {node.op_type!r}")
        return
    if node.op_type == "BatchNormalization" and _integer_attribute(
        node,
        "training_mode",
        0,
    ):
        violations.append(f"{label} runs BatchNormalization in training mode")
    if node.op_type == "Dropout":
        training_mode = _dropout_training_mode(node, initializers)
        if training_mode is True:
            violations.append(f"{label} runs Dropout in training mode")
        elif training_mode is None:
            violations.append(f"{label} has a non-constant Dropout training-mode input")


def _integer_attribute(node: NodeProto, name: str, default: int) -> int:
    for attribute in node.attribute:
        if attribute.name == name:
            return int(helper.get_attribute_value(attribute))
    return default


def _dropout_training_mode(
    node: NodeProto,
    initializers: Mapping[str, np.ndarray[Any, np.dtype[Any]]],
) -> bool | None:
    if len(node.input) < 3 or not node.input[2]:
        return False
    value = initializers.get(node.input[2])
    if value is None or value.size != 1:
        return None
    return bool(value.item())


def _onnx_tensor_type_violations(
    value: ValueInfoProto,
    violations: list[str],
) -> None:
    if not value.type.HasField("tensor_type"):
        violations.append(f"ONNX value {value.name!r} is not a tensor")
        return
    tensor_type = value.type.tensor_type
    _onnx_element_type_violations(
        value.name,
        tensor_type.elem_type,
        violations,
    )
    if not tensor_type.HasField("shape"):
        violations.append(f"ONNX value {value.name!r} does not declare a static shape")
        return
    for axis, dimension in enumerate(tensor_type.shape.dim):
        if dimension.WhichOneof("value") == "dim_value":
            continue
        name = dimension.dim_param or "<unknown>"
        violations.append(
            f"ONNX value {value.name!r} axis {axis} has dynamic dimension {name!r}"
        )


def _onnx_element_type_violations(
    name: str,
    element_type: int,
    violations: list[str],
) -> None:
    try:
        dtype = np.dtype(helper.tensor_dtype_to_np_dtype(element_type)).name
    except (TypeError, ValueError):
        violations.append(f"ONNX value {name!r} has an unsupported dtype")
        return
    if f"Array[{dtype}]" not in _C_ARRAY_DTYPES:
        violations.append(f"ONNX value {name!r} has non-C-compilable dtype {dtype}")


def _tensor_spec(value: ValueInfoProto) -> dict[str, Any]:
    if not value.type.HasField("tensor_type"):
        raise ValueError(f"ONNX interface {value.name!r} must have tensor type.")
    tensor_type = value.type.tensor_type
    if not tensor_type.HasField("shape"):
        raise ValueError(f"ONNX interface {value.name!r} must declare a shape.")
    try:
        dtype = np.dtype(helper.tensor_dtype_to_np_dtype(tensor_type.elem_type)).name
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"ONNX interface {value.name!r} has an unsupported dtype."
        ) from error

    shape: list[int | str] = []
    for axis, dimension in enumerate(tensor_type.shape.dim):
        kind = dimension.WhichOneof("value")
        if kind == "dim_value":
            shape.append(int(dimension.dim_value))
        elif kind == "dim_param" and dimension.dim_param:
            shape.append(dimension.dim_param)
        else:
            raise ValueError(
                f"ONNX interface {value.name!r} axis {axis} must have a "
                "concrete or symbolic dimension."
            )
    return {"dtype": f"Array[{dtype}]", "shape": shape}


def _onnx_attributes(model: ModelProto) -> dict[str, Any]:
    used_operators: dict[str, set[str]] = {}
    for node in model.graph.node:
        domain = node.domain or "ai.onnx"
        used_operators.setdefault(domain, set()).add(node.op_type)
    return {
        "opsets": [
            {
                "domain": item.domain or "ai.onnx",
                "version": int(item.version),
            }
            for item in model.opset_import
        ],
        "requires_ort_extensions": False,
        "has_external_data": False,
        "onnx_ir_version": int(model.ir_version),
        "used_operators": {
            domain: sorted(operators)
            for domain, operators in sorted(used_operators.items())
        },
    }


def _json_bytes(value: Any) -> bytes:  # noqa: ANN401
    return (json.dumps(value, indent=2) + "\n").encode()


def _add_directory(archive: tarfile.TarFile, name: str) -> None:
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE
    info.mode = 0o755
    archive.addfile(info)


def _add_bytes(archive: tarfile.TarFile, name: str, value: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(value)
    info.mode = 0o644
    archive.addfile(info, BytesIO(value))


def _add_extra_code_modules(
    archive: tarfile.TarFile,
    modules: Sequence[str],
) -> None:
    names: set[str] = set()
    for module in modules:
        source = Path(module)
        if not source.exists():
            raise FileNotFoundError(f"Extra code module {module!r} does not exist.")
        if source.name in names:
            raise ValueError(
                f"Extra code modules must have unique names; got {source.name!r}."
            )
        names.add(source.name)
        archive.add(
            source,
            arcname=f"variant_artifacts/extra_modules/{source.name}",
            filter=_exclude_pycache,
        )


def _exclude_pycache(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    if "__pycache__" in Path(info.name).parts:
        return None
    return info


@contextmanager
def _open_bundle(path: Path) -> Iterator[_ReadFile]:
    if path.is_dir():
        yield lambda name: _read_directory_file(path, name)
        return

    try:
        with tarfile.open(path, mode="r:") as archive:
            yield lambda name: _read_tar_file(archive, name)
    except tarfile.ReadError as error:
        raise ValueError(
            "FNNX bundle must be a valid uncompressed tar archive."
        ) from error


def _read_directory_file(directory: Path, name: str) -> bytes:
    try:
        return (directory / name).read_bytes()
    except FileNotFoundError as error:
        raise ValueError(f"FNNX bundle is missing required file {name!r}.") from error


def _read_tar_file(archive: tarfile.TarFile, name: str) -> bytes:
    try:
        member = archive.getmember(name)
    except KeyError as error:
        raise ValueError(f"FNNX bundle is missing required file {name!r}.") from error
    if not member.isfile():
        raise ValueError(f"FNNX bundle member {name!r} must be a regular file.")
    extracted = archive.extractfile(member)
    if extracted is None:
        raise ValueError(f"FNNX bundle member {name!r} could not be read.")
    return extracted.read()


def _read_json(read: _ReadFile, name: str) -> Any:  # noqa: ANN401
    try:
        return json.loads(read(name))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"FNNX bundle file {name!r} is not valid JSON.") from error


def _json_object(read: _ReadFile, name: str) -> dict[str, Any]:
    value = _read_json(read, name)
    if not isinstance(value, dict):
        raise ValueError(f"FNNX bundle file {name!r} must contain an object.")
    return cast(dict[str, Any], value)


def _json_list(read: _ReadFile, name: str) -> list[Any]:
    value = _read_json(read, name)
    if not isinstance(value, list):
        raise ValueError(f"FNNX bundle file {name!r} must contain a list.")
    return value


def _validate_single_onnx_pipeline(
    manifest: Mapping[str, Any],
    ops: Sequence[Any],
    variant: Mapping[str, Any],
) -> str:
    if manifest.get("variant") != "pipeline":
        raise ValueError("ff.load supports only FNNX pipeline bundles.")
    nodes_value = variant.get("nodes")
    if not isinstance(nodes_value, list):
        raise ValueError("FNNX pipeline variant must contain a node list.")
    if len(ops) > 1 or len(nodes_value) > 1:
        raise ValueError("Multi-node FNNX bundles are not yet supported.")
    if len(ops) != 1 or len(nodes_value) != 1:
        raise ValueError("FNNX pipeline bundle must contain exactly one node.")

    op = _mapping(ops[0], "FNNX op")
    node = _mapping(nodes_value[0], "FNNX pipeline node")
    if op.get("op") != "ONNX_v1":
        raise ValueError("ff.load supports only a single ONNX_v1 op.")
    op_id = op.get("id")
    if not isinstance(op_id, str) or _OP_ID_PATTERN.fullmatch(op_id) is None:
        raise ValueError("FNNX ONNX_v1 op must have a valid id.")
    if node.get("op_instance_id") != op_id:
        raise ValueError("FNNX pipeline node does not reference its ONNX_v1 op.")
    attributes = _mapping(op.get("attributes"), "FNNX ONNX_v1 attributes")
    if attributes.get("has_external_data") is True:
        raise ValueError("FNNX ONNX models with external data are not supported.")
    return op_id


def _mapping(value: Any, context: str) -> Mapping[str, Any]:  # noqa: ANN401
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object.")
    return cast(dict[str, Any], value)
