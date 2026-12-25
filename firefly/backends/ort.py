from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, cached_property
from importlib import import_module
from types import ModuleType
from typing import ClassVar, Protocol, cast

import numpy as np
import numpy.typing as npt

from firefly.dtypes import DType, normalize_dtype
from firefly.ir import PROFILE_OPERATORS, Array, Graph, Value
from onnx import ModelProto, helper

from .base import (
    BackendCapabilities,
    BackendCapabilityError,
    BackendExecutionError,
    CompiledGraph,
)


class _OrtValue(Protocol):
    def numpy(self) -> Array: ...

    def shape(self) -> Sequence[int]: ...

    def element_type(self) -> int: ...

    def data_type(self) -> str: ...

    def device_name(self) -> str: ...

    def is_tensor(self) -> bool: ...


class _OrtValueFactory(Protocol):
    def ortvalue_from_numpy(
        self,
        array: Array,
        device_type: str,
        device_id: int,
    ) -> object: ...


class _OrtIoBinding(Protocol):
    def bind_ortvalue_input(self, name: str, storage: object) -> None: ...

    def bind_output(
        self,
        name: str,
        *,
        device_type: str,
        device_id: int,
    ) -> None: ...

    def synchronize_inputs(self) -> None: ...

    def synchronize_outputs(self) -> None: ...

    def get_outputs(self) -> Sequence[object]: ...


class _OrtSessionOptions(Protocol):
    intra_op_num_threads: int


class _OrtSession(Protocol):
    def get_session_options(self) -> _OrtSessionOptions: ...

    def io_binding(self) -> _OrtIoBinding: ...

    def run_with_iobinding(self, binding: _OrtIoBinding) -> None: ...


class _OrtSessionFactory(Protocol):
    def __call__(
        self,
        model: bytes,
        *,
        providers: Sequence[str | tuple[str, dict[str, int]]],
        sess_options: _OrtSessionOptions,
    ) -> _OrtSession: ...


@dataclass(frozen=True, slots=True)
class OrtExecutable:
    graph: Graph
    _session: _OrtSession = field(repr=False)
    _device_type: str
    _device_id: int
    _copied_input_names: frozenset[str]

    def run(self, inputs: Mapping[str, object]) -> tuple[object, ...]:
        checked = _validate_inputs(
            self.graph,
            inputs,
            self._device_type,
            self._device_id,
        )
        checked = _copy_inputs(
            checked,
            self._copied_input_names,
            self._device_type,
            self._device_id,
        )
        binding = self._session.io_binding()
        for name, storage in checked.items():
            binding.bind_ortvalue_input(name, storage)
        for output in self.graph.outputs:
            binding.bind_output(
                output.name,
                device_type=self._device_type,
                device_id=self._device_id,
            )
        try:
            binding.synchronize_inputs()
            self._session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            outputs = tuple(binding.get_outputs())
        except Exception as error:
            raise BackendExecutionError(
                f"ONNX Runtime execution failed on "
                f"{_device_label(self._device_type, self._device_id)}: {error}"
            ) from error
        # A passthrough output can borrow a NumPy buffer owned by the original
        # OrtValue. Returning the binding's wrapper would lose that owner.
        return tuple(
            _validate_output(
                inputs.get(expected.name, output),
                expected,
                self._device_type,
                self._device_id,
            )
            for output, expected in zip(outputs, self.graph.outputs, strict=True)
        )


class OrtBackend:
    """Each session uses one thread unless FIREFLY_ORT_INTRA_OP_THREADS is set."""

    name: ClassVar[str] = "ort"

    def __init__(self) -> None:
        self._runtime: ModuleType
        self._compile_count: int
        self._runtime = _load_onnxruntime()
        self._compile_count = 0

    @cached_property
    def capabilities(self) -> BackendCapabilities:
        devices = {"cpu"}
        if "CUDAExecutionProvider" in _available_providers(self._runtime):
            devices.add("cuda")
        return BackendCapabilities(
            operators=frozenset(PROFILE_OPERATORS),
            dtypes=frozenset(DType),
            devices=frozenset(devices),
        )

    @property
    def compile_count(self) -> int:
        return self._compile_count

    def store(
        self,
        value: npt.ArrayLike,
        *,
        device: str = "cpu",
    ) -> object:
        device_type, device_id = self._validate_device(device)
        array = np.asarray(value)
        try:
            dtype = normalize_dtype(array.dtype)
        except TypeError as error:
            raise BackendCapabilityError(
                f"The ort backend does not support dtype {array.dtype}."
            ) from error
        if dtype not in self.capabilities.dtypes:
            raise BackendCapabilityError(
                f"The ort backend does not support dtype {dtype.value}."
            )
        owned = np.array(array, copy=True, order="C")
        try:
            factory = cast(
                _OrtValueFactory,
                _module_member(self._runtime, "OrtValue"),
            )
            return factory.ortvalue_from_numpy(
                owned,
                device_type,
                device_id,
            )
        except Exception as error:
            raise BackendCapabilityError(
                f"Could not store a {dtype.value} tensor on "
                f"{_device_label(device_type, device_id)}: {error}"
            ) from error

    def compile(
        self,
        graph: Graph,
        *,
        device: str = "cpu",
    ) -> OrtExecutable:
        if not isinstance(graph, Graph):
            raise TypeError("graph must be a Graph")
        device_type, device_id = self._validate_device(device)
        unsupported = tuple(
            node
            for node in graph.walk_nodes()
            if node.op_type not in self.capabilities.operators
        )
        if unsupported:
            labels = "; ".join(node.label for node in unsupported)
            raise BackendCapabilityError(f"The ort backend does not support {labels}.")
        unsupported_dtypes = tuple(
            value
            for value in _graph_values(graph)
            if value.dtype not in self.capabilities.dtypes
        )
        if unsupported_dtypes:
            details = ", ".join(
                f"{value.name!r} ({value.dtype.value})" for value in unsupported_dtypes
            )
            raise BackendCapabilityError(
                f"The ort backend does not support graph values {details}."
            )

        from firefly.onnx import to_model_proto

        model = to_model_proto(graph)
        _annotate_attention_inputs(graph, model)
        providers: list[str | tuple[str, dict[str, int]]]
        if device_type == "cuda":
            providers = [
                ("CUDAExecutionProvider", {"device_id": device_id}),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]
        options = _session_options(self._runtime)
        try:
            factory = cast(
                _OrtSessionFactory,
                _module_member(self._runtime, "InferenceSession"),
            )
            session = factory(
                model.SerializeToString(),
                providers=providers,
                sess_options=options,
            )
        except Exception as error:
            context = _compilation_context(graph, model, str(error))
            raise BackendCapabilityError(
                f"ONNX Runtime could not compile {context} on "
                f"{_device_label(device_type, device_id)}. {error}\n"
                "For NumPy execution, wrap model and input creation in "
                '`with ff.default_device("numpy"):`.'
            ) from error
        self._compile_count += 1
        return OrtExecutable(
            graph,
            session,
            device_type,
            device_id,
            _mutable_batch_norm_inputs(graph),
        )

    def execute(
        self,
        executable: CompiledGraph[object],
        inputs: Mapping[str, object],
    ) -> tuple[object, ...]:
        return executable.run(inputs)

    def transfer(
        self,
        storage: object,
        *,
        device: str,
    ) -> object:
        self._validate_storage(storage)
        array = self.to_numpy(storage)
        return self.store(array, device=device)

    def to_numpy(self, storage: object) -> Array:
        ort_value = self._validate_storage(storage)
        try:
            return np.array(ort_value.numpy(), copy=True)
        except Exception as error:
            raise BackendExecutionError(
                f"Could not transfer OrtValue storage to CPU: {error}"
            ) from error

    def _validate_device(self, device: str) -> tuple[str, int]:
        device_type, device_id = _parse_device(device)
        if device_type not in self.capabilities.devices:
            available = ", ".join(sorted(self.capabilities.devices))
            raise BackendCapabilityError(
                f"The ort backend does not support device {device!r}; "
                f"available devices: {available}."
            )
        return device_type, device_id

    def _validate_storage(self, storage: object) -> _OrtValue:
        value_type = cast(
            type[object],
            _module_member(self._runtime, "OrtValue"),
        )
        if not isinstance(storage, value_type):
            raise TypeError("storage must be an onnxruntime.OrtValue")
        ort_value = cast(_OrtValue, storage)
        if not ort_value.is_tensor():
            raise TypeError("storage must contain an ONNX Runtime tensor")
        return ort_value


def _session_options(runtime: ModuleType) -> _OrtSessionOptions:
    threads = os.getenv("FIREFLY_ORT_INTRA_OP_THREADS", "1")
    if not threads.isdecimal() or int(threads) < 1:
        raise BackendCapabilityError(
            "FIREFLY_ORT_INTRA_OP_THREADS must be a positive integer."
        )
    factory = cast(
        Callable[[], _OrtSessionOptions], _module_member(runtime, "SessionOptions")
    )
    options = factory()
    options.intra_op_num_threads = int(threads)
    return options


def _annotate_attention_inputs(graph: Graph, model: ModelProto) -> None:
    # Runtime reshape arguments hide the head dimensions from ORT. Without
    # these shapes it can infer an incorrect size for Attention's score output.
    known = {value.name for value in (*graph.inputs, *graph.outputs)}
    known.update(item.name for item in graph.initializers)
    for node in graph.nodes:
        if node.op_type != "Attention":
            continue
        for value in node.inputs[:3]:
            if value is None or value.name in known:
                continue
            known.add(value.name)
            code = helper.np_dtype_to_tensor_dtype(np.dtype(value.dtype.value))
            model.graph.value_info.append(
                helper.make_tensor_value_info(value.name, code, value.shape)
            )


def _compilation_context(graph: Graph, model: ModelProto, reason: str) -> str:
    # ORT reports exported names, which can include module paths and suffixes.
    for index, node in enumerate(graph.nodes):
        name = model.graph.node[index].name
        if f"'{name}'" in reason or f"({name})" in reason or len(graph.nodes) == 1:
            types = {v.dtype.value for v in node.inputs if v is not None}
            types.update(v.dtype.value for v in node.outputs)
            return f"{node.op_type} node {name!r} ({', '.join(sorted(types))})"
    types = {v.dtype.value for v in _graph_values(graph)}
    return f"the {len(graph.nodes)}-node graph ({', '.join(sorted(types))})"


def _validate_inputs(
    graph: Graph,
    inputs: Mapping[str, object],
    device_type: str,
    device_id: int,
) -> dict[str, object]:
    expected = {value.name: value for value in graph.inputs}
    missing = sorted(set(expected) - set(inputs))
    unexpected = sorted(set(inputs) - set(expected))
    errors: list[str] = []
    if missing:
        errors.append(_name_error("missing", missing))
    if unexpected:
        errors.append(_name_error("unexpected", unexpected))
    if errors:
        raise BackendExecutionError("; ".join(errors) + ".")

    runtime = _load_onnxruntime()
    value_type = cast(type[object], _module_member(runtime, "OrtValue"))
    checked: dict[str, object] = {}
    for name, value in expected.items():
        storage = inputs[name]
        if not isinstance(storage, value_type):
            raise BackendExecutionError(
                f"Input {name!r} storage must be an onnxruntime.OrtValue tensor."
            )
        ort_value = cast(_OrtValue, storage)
        if not ort_value.is_tensor():
            raise BackendExecutionError(
                f"Input {name!r} storage must be an onnxruntime.OrtValue tensor."
            )
        _validate_storage_spec(ort_value, value, name, device_type, device_id)
        checked[name] = storage
    return checked


def _copy_inputs(
    inputs: Mapping[str, object],
    names: frozenset[str],
    device_type: str,
    device_id: int,
) -> dict[str, object]:
    copied = dict(inputs)
    if not names:
        return copied
    factory = cast(
        _OrtValueFactory,
        _module_member(_load_onnxruntime(), "OrtValue"),
    )
    for name in names:
        storage = cast(_OrtValue, inputs[name])
        try:
            array = np.array(storage.numpy(), copy=True, order="C")
            copied[name] = factory.ortvalue_from_numpy(
                array,
                device_type,
                device_id,
            )
        except Exception as error:
            raise BackendExecutionError(
                f"Could not copy mutable ONNX Runtime input {name!r}: {error}"
            ) from error
    return copied


def _mutable_batch_norm_inputs(graph: Graph) -> frozenset[str]:
    graph_inputs = {value.name for value in graph.inputs}
    # ORT aliases training BatchNormalization running-stat inputs in place.
    return frozenset(
        value.name
        for node in graph.nodes
        if node.op_type == "BatchNormalization"
        and node.attributes.get("training_mode", 0) == 1
        for value in node.inputs[3:5]
        if value is not None and value.name in graph_inputs
    )


def _validate_output(
    storage: object,
    expected: Value,
    device_type: str,
    device_id: int,
) -> object:
    runtime = _load_onnxruntime()
    value_type = cast(type[object], _module_member(runtime, "OrtValue"))
    if not isinstance(storage, value_type):
        raise BackendExecutionError(
            f"Output {expected.name!r} is not an onnxruntime.OrtValue tensor."
        )
    ort_value = cast(_OrtValue, storage)
    if not ort_value.is_tensor():
        raise BackendExecutionError(
            f"Output {expected.name!r} is not an onnxruntime.OrtValue tensor."
        )
    _validate_storage_spec(
        ort_value,
        expected,
        expected.name,
        device_type,
        device_id,
        output=True,
    )
    return storage


def _validate_storage_spec(
    storage: _OrtValue,
    expected: Value,
    name: str,
    device_type: str,
    device_id: int,
    *,
    output: bool = False,
) -> None:
    kind = "Output" if output else "Input"
    shape = tuple(storage.shape())
    if shape != expected.shape:
        raise BackendExecutionError(
            f"{kind} {name!r} has shape {shape}, expected {expected.shape}."
        )
    element_type = int(storage.element_type())
    expected_type = helper.np_dtype_to_tensor_dtype(np.dtype(expected.dtype.value))
    if element_type != expected_type:
        actual = storage.data_type()
        raise BackendExecutionError(
            f"{kind} {name!r} has dtype {actual}, expected {expected.dtype.value}."
        )
    actual_device = storage.device_name().lower()
    actual_device_id = _storage_device_id(storage)
    if actual_device != device_type or (
        actual_device_id is not None and actual_device_id != device_id
    ):
        expected_device = _device_label(device_type, device_id)
        actual_label = _device_label(actual_device, actual_device_id or 0)
        raise BackendExecutionError(
            f"{kind} {name!r} is on {actual_label}, expected {expected_device}."
        )


def _storage_device_id(storage: _OrtValue) -> int | None:
    dlpack_device = getattr(storage, "__dlpack_device__", None)
    if dlpack_device is None:
        return None
    device = cast(Callable[[], tuple[int, int]], dlpack_device)()
    return int(device[1])


def _parse_device(device: str) -> tuple[str, int]:
    if device == "cpu":
        return "cpu", 0
    if device == "cuda":
        return "cuda", 0
    if device.startswith("cuda:"):
        index = device.removeprefix("cuda:")
        if index.isdigit():
            return "cuda", int(index)
    raise BackendCapabilityError(
        f"The ort backend does not support device {device!r}; "
        "expected 'cpu', 'cuda', or 'cuda:<index>'."
    )


def _device_label(device_type: str, device_id: int) -> str:
    if device_type == "cpu":
        return "ort:cpu"
    return f"ort:{device_type}:{device_id}"


def _graph_values(graph: Graph) -> tuple[Value, ...]:
    values: dict[str, Value] = {}
    for value in (
        *graph.inputs,
        *graph.captures,
        *(initializer.value for initializer in graph.initializers),
        *(output for node in graph.nodes for output in node.outputs),
        *graph.outputs,
    ):
        values[value.name] = value
    nested = tuple(
        value
        for node in graph.nodes
        for body in node.attributes.values()
        if isinstance(body, Graph)
        for value in _graph_values(body)
    )
    return (*values.values(), *nested)


def _name_error(prefix: str, names: Sequence[str]) -> str:
    label = "inputs" if len(names) > 1 else "input"
    return f"{prefix} {label} " + ", ".join(repr(name) for name in names)


@cache
def _load_onnxruntime() -> ModuleType:
    try:
        return import_module("onnxruntime")
    except ImportError as error:
        raise BackendCapabilityError(
            "The ort backend requires the 'ort' extra; install firefly-nn[ort]."
        ) from error


def _available_providers(runtime: ModuleType) -> tuple[str, ...]:
    provider_function = cast(
        Callable[[], Sequence[str]],
        _module_member(runtime, "get_available_providers"),
    )
    return tuple(provider_function())


def _module_member(runtime: ModuleType, name: str) -> object:
    return runtime.__dict__[name]
