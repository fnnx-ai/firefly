from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from firefly.dtypes import DType, float32, normalize_dtype
from firefly.functional import apply
from firefly.ir import (
    OPERATOR_REGISTRY,
    OPSET_VERSION,
    Array,
    AttributeValue,
    Graph,
    Operator,
    ParameterOption,
    ValueSchema,
)
from firefly.nn.module import Module
from firefly.placement import Placement, get_default_device
from firefly.tensor import Parameter, Tensor, TensorLike, _Expression
from onnx import (
    AttributeProto,
    GraphProto,
    ModelProto,
    NodeProto,
    TensorProto,
    ValueInfoProto,
    helper,
    load_model,
    numpy_helper,
)

type ParameterPolicy = Literal["all", "none"] | Sequence[str]
type _InputShape = tuple[int | None, ...] | None

_DEFAULT_DOMAINS = frozenset(("", "ai.onnx"))
_TRAINABLE_DTYPES = frozenset((DType.FLOAT32, DType.FLOAT64))


@dataclass(frozen=True, slots=True)
class _InputSpec:
    dtype: DType
    shape: _InputShape


@dataclass(frozen=True, slots=True)
class _ImportedNode:
    op_type: str
    inputs: tuple[str | None, ...]
    outputs: tuple[str | None, ...]
    attributes: Mapping[str, AttributeValue]
    label: str
    subgraphs: Mapping[str, GraphProto]


class ImportedModel(Module):
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    _input_specs: Mapping[str, _InputSpec]
    _nodes: tuple[_ImportedNode, ...]
    _initializer_states: Mapping[str, str]

    def __init__(
        self,
        model: ModelProto,
        parameters: ParameterPolicy = "all",
    ) -> None:
        super().__init__()
        _validate_supported_nodes(model)
        _validate_model_profile(model)

        initializer_arrays = _initializer_arrays(model.graph)
        state_names = _initializer_state_names(model.graph.initializer)
        trainable = _trainable_initializer_names(
            parameters,
            state_names,
            initializer_arrays,
        )
        initializer_sources = {
            initializer.name
            for initializer in model.graph.initializer
            if initializer.name
        }
        input_values = tuple(
            value
            for value in model.graph.input
            if value.name not in initializer_sources
        )
        self.input_names = _interface_names(input_values, "input")
        self.output_names = _interface_names(model.graph.output, "output")
        self._input_specs = {
            value.name: _input_spec(value, f"graph input {value.name!r}")
            for value in input_values
        }
        for value in model.graph.output:
            _input_spec(value, f"graph output {value.name!r}")

        self._nodes = tuple(
            _import_node(node, index) for index, node in enumerate(model.graph.node)
        )
        _validate_topology(
            self.input_names,
            self.output_names,
            model.graph.initializer,
            self._nodes,
        )
        _validate_profile_dtypes(model.graph, self._nodes, initializer_arrays)

        initializer_states: dict[str, str] = {}
        for initializer, array, state_name in zip(
            model.graph.initializer,
            initializer_arrays,
            state_names,
            strict=True,
        ):
            if state_name in trainable:
                self._parameters[state_name] = Parameter(array, name=state_name)
            else:
                self._buffers[state_name] = Tensor._constant(
                    array,
                    get_default_device(),
                )
            if initializer.name:
                initializer_states.setdefault(initializer.name, state_name)
        self._initializer_states = initializer_states

    def forward(
        self,
        *inputs: TensorLike,
        **named_inputs: TensorLike,
    ) -> Tensor | tuple[Tensor, ...]:
        values = self._bind_inputs(inputs, named_inputs)
        for source_name, state_name in self._initializer_states.items():
            values[source_name] = self._state_tensor(state_name)

        _apply_nodes(self._nodes, values, self._model_placement())
        outputs = tuple(values[name] for name in self.output_names)
        return outputs[0] if len(outputs) == 1 else outputs

    def _bind_inputs(
        self,
        positional: Sequence[TensorLike],
        keywords: Mapping[str, TensorLike],
    ) -> dict[str, Tensor]:
        if len(positional) > len(self.input_names):
            raise TypeError(
                f"Expected at most {len(self.input_names)} positional inputs, "
                f"received {len(positional)}."
            )
        values = dict(zip(self.input_names, positional, strict=False))
        duplicates = sorted(set(values) & set(keywords))
        unknown = sorted(set(keywords) - set(self.input_names))
        if duplicates:
            names = ", ".join(repr(name) for name in duplicates)
            raise TypeError(f"Received multiple values for ONNX input {names}.")
        if unknown:
            names = ", ".join(repr(name) for name in unknown)
            raise TypeError(f"Received unknown ONNX input {names}.")
        values.update(keywords)
        missing = [name for name in self.input_names if name not in values]
        if missing:
            names = ", ".join(repr(name) for name in missing)
            raise TypeError(f"Missing required ONNX input {names}.")

        placement = self._model_placement()
        bound: dict[str, Tensor] = {}
        for name in self.input_names:
            value = values[name]
            tensor = (
                value
                if isinstance(value, Tensor)
                else Tensor(value, device=placement, name=name)
            )
            _validate_input(name, tensor, self._input_specs[name])
            bound[name] = tensor
        return bound

    def _state_tensor(self, name: str) -> Tensor:
        parameter = self._parameters.get(name)
        if parameter is not None:
            return parameter
        buffer = self._buffers.get(name)
        if buffer is None:
            raise RuntimeError(f"Imported initializer state {name!r} is missing.")
        return buffer

    def _model_placement(self) -> Placement:
        for value in (*self._parameters.values(), *self._buffers.values()):
            if value is not None:
                return value.placement
        return get_default_device()

    def _move_to(self, placement: Placement, moved: dict[int, Tensor]) -> None:
        for name, parameter in tuple(self._parameters.items()):
            if parameter is None:
                continue
            replacement = moved.get(id(parameter))
            if replacement is None:
                replacement = parameter.to(placement)
                moved[id(parameter)] = replacement
            self._parameters[name] = cast(Parameter, replacement)
        for name, buffer in tuple(self._buffers.items()):
            if buffer is None:
                continue
            replacement = moved.get(id(buffer))
            if replacement is None:
                replacement = buffer.to(placement)
                moved[id(buffer)] = replacement
            self._buffers[name] = replacement

    def register_buffer(self, name: str, tensor: Tensor | None) -> None:
        if name not in self._buffers:
            super().register_buffer(name, tensor)
            return
        if tensor is not None and not isinstance(tensor, Tensor):
            raise TypeError("buffer must be a Tensor or None")
        self._buffers[name] = tensor


def load(
    path: str | PathLike[str],
    *,
    parameters: ParameterPolicy = "all",
) -> ImportedModel:
    """Load a supported ONNX opset 24 graph as a Firefly module for fine-tuning.

    parameters selects trainable floating-point initializers. Use 'all',
    'none' or a sequence of initializer names.
    """
    model = load_model(path, load_external_data=True)
    return ImportedModel(model, parameters)


def _nested_nodes(graph: GraphProto) -> Iterator[NodeProto]:
    for node in graph.node:
        yield node
        for attribute in node.attribute:
            if attribute.type == AttributeProto.GRAPH:
                yield from _nested_nodes(attribute.g)


def _validate_supported_nodes(model: ModelProto) -> None:
    unsupported: dict[str, list[str]] = {}
    for index, node in enumerate(_nested_nodes(model.graph)):
        if node.domain in _DEFAULT_DOMAINS and node.op_type in OPERATOR_REGISTRY:
            continue
        identifier = (
            node.op_type
            if node.domain in _DEFAULT_DOMAINS
            else f"{node.domain}::{node.op_type}"
        )
        unsupported.setdefault(identifier, []).append(_node_name(node, index))
    if not unsupported:
        return
    details = "; ".join(
        f"{op_type} at {', '.join(repr(name) for name in names)}"
        for op_type, names in unsupported.items()
    )
    raise ValueError(f"Unsupported ONNX operators: {details}.")


def _validate_model_profile(model: ModelProto) -> None:
    if model.functions:
        names = ", ".join(
            repr(function.name or f"function_{index}")
            for index, function in enumerate(model.functions)
        )
        raise ValueError(f"ONNX functions are not supported: {names}.")
    if model.graph.sparse_initializer:
        raise ValueError("ONNX sparse initializers are not supported.")

    versions = [
        item.version for item in model.opset_import if item.domain in _DEFAULT_DOMAINS
    ]
    if versions != [OPSET_VERSION]:
        received = ", ".join(str(version) for version in versions) or "none"
        raise ValueError(
            f"Firefly imports ONNX default-domain opset {OPSET_VERSION}; "
            f"received {received}."
        )


def _initializer_arrays(graph: GraphProto) -> tuple[Array, ...]:
    arrays: list[Array] = []
    for index, initializer in enumerate(graph.initializer):
        try:
            array = np.asarray(numpy_helper.to_array(initializer))
            normalize_dtype(array.dtype)
        except (TypeError, ValueError) as error:
            name = initializer.name or f"initializer_{index}"
            raise ValueError(
                f"ONNX initializer {name!r} has an unsupported value: {error}"
            ) from error
        arrays.append(np.array(array, copy=True))
    return tuple(arrays)


def _initializer_state_names(
    initializers: Sequence[TensorProto],
) -> tuple[str, ...]:
    counts = Counter(item.name for item in initializers if item.name)
    protected = {name for name, count in counts.items() if count == 1}
    used: set[str] = set()
    names: list[str] = []
    for index, initializer in enumerate(initializers):
        if initializer.name and counts[initializer.name] == 1:
            resolved = initializer.name
        else:
            resolved = _unique_name(f"initializer_{index}", protected | used)
        names.append(resolved)
        used.add(resolved)
    return tuple(names)


def _unique_name(preferred: str, unavailable: set[str]) -> str:
    if preferred not in unavailable:
        return preferred
    suffix = 1
    while f"{preferred}_{suffix}" in unavailable:
        suffix += 1
    return f"{preferred}_{suffix}"


def _trainable_initializer_names(
    policy: ParameterPolicy,
    names: Sequence[str],
    arrays: Sequence[Array],
) -> set[str]:
    dtypes = {
        name: normalize_dtype(array.dtype)
        for name, array in zip(names, arrays, strict=True)
    }
    if policy == "all":
        return {name for name, dtype in dtypes.items() if dtype in _TRAINABLE_DTYPES}
    if policy == "none":
        return set()
    if isinstance(policy, str) or not isinstance(policy, Sequence):
        raise TypeError(
            "parameters must be 'all', 'none', or a sequence of initializer names"
        )
    requested = tuple(policy)
    if any(not isinstance(name, str) or not name for name in requested):
        raise TypeError("parameters must contain non-empty initializer names")
    if len(set(requested)) != len(requested):
        raise ValueError("parameters must not contain duplicate initializer names")
    unknown = sorted(set(requested) - set(names))
    if unknown:
        missing = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"parameters contains unknown initializer {missing}")
    invalid = [
        (name, dtypes[name])
        for name in requested
        if dtypes[name] not in _TRAINABLE_DTYPES
    ]
    if invalid:
        details = ", ".join(
            f"{name!r} has dtype {dtype.value}" for name, dtype in invalid
        )
        raise ValueError(
            f"Requested trainable initializer {details}; only float32 and "
            "float64 initializers are trainable."
        )
    return set(requested)


def _interface_names(
    values: Sequence[ValueInfoProto],
    kind: str,
) -> tuple[str, ...]:
    names = tuple(value.name for value in values)
    if not names:
        if kind == "output":
            raise ValueError("ONNX graphs must declare at least one output.")
        return ()
    if any(not name for name in names):
        raise ValueError(f"ONNX graph {kind} names must be non-empty.")
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        detail = ", ".join(repr(name) for name in duplicates)
        raise ValueError(f"ONNX graph has duplicate {kind} names: {detail}.")
    return names


def _input_spec(value: ValueInfoProto, context: str) -> _InputSpec:
    if not value.type.HasField("tensor_type"):
        raise ValueError(f"{context} must have tensor type.")
    tensor_type = value.type.tensor_type
    if tensor_type.elem_type == TensorProto.UNDEFINED:
        raise ValueError(f"{context} must declare an element dtype.")
    try:
        dtype = normalize_dtype(helper.tensor_dtype_to_np_dtype(tensor_type.elem_type))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} has an unsupported dtype: {error}") from error
    shape: _InputShape = None
    if tensor_type.HasField("shape"):
        shape = tuple(
            int(dimension.dim_value)
            if dimension.WhichOneof("value") == "dim_value"
            else None
            for dimension in tensor_type.shape.dim
        )
    return _InputSpec(dtype, shape)


def _import_node(node: NodeProto, index: int) -> _ImportedNode:
    operator = OPERATOR_REGISTRY[node.op_type]
    label = f"ONNX node {_node_name(node, index)!r} ({node.op_type})"
    _validate_node_arity(node, operator, label)
    attributes = _node_attributes(node, operator, label)
    return _ImportedNode(
        node.op_type,
        tuple(name or None for name in node.input),
        tuple(name or None for name in node.output),
        attributes,
        label,
        {a.name: a.g for a in node.attribute if a.type == AttributeProto.GRAPH},
    )


def _apply_nodes(
    nodes: Sequence[_ImportedNode], values: dict[str, Tensor], placement: Placement
) -> None:

    for node in nodes:
        attributes = dict(node.attributes)
        captures: dict[str, _Expression] = {}
        try:
            for name, body in node.subgraphs.items():
                attributes[name] = _trace_imported(body, values, placement, captures)
            result = apply(
                node.op_type,
                *(None if k is None else values[k] for k in node.inputs),
                attributes=attributes,
                output_count=len(node.outputs),
                _captures=captures,
            )
        except (TypeError, ValueError, KeyError) as error:
            raise ValueError(f"{node.label}: {error}") from error
        node_outputs = result if isinstance(result, tuple) else (result,)
        for key, output in zip(node.outputs, node_outputs, strict=True):
            if key is not None:
                values[key] = output


def _trace_imported(
    body: GraphProto,
    outer: Mapping[str, Tensor],
    placement: Placement,
    captures: dict[str, _Expression],
) -> Graph:
    from firefly.control import _placeholder, _trace_body

    values = dict(outer)
    args: list[Tensor] = []
    for arg in body.input:
        spec = _input_spec(arg, arg.name)
        if spec.shape is None or None in spec.shape:
            raise ValueError("Control-flow arguments require concrete shapes")
        tensor = _placeholder(spec.dtype, cast(tuple[int, ...], spec.shape), placement)
        values[arg.name] = tensor
        args.append(tensor)

    def trace() -> tuple[Tensor, ...]:
        for initializer, array in zip(
            body.initializer, _initializer_arrays(body), strict=True
        ):
            values[initializer.name] = Tensor._constant(array, placement)
        nodes = tuple(_import_node(node, i) for i, node in enumerate(body.node))
        _apply_nodes(nodes, values, placement)
        return tuple(values[arg.name] for arg in body.output)

    return _trace_body(tuple(args), trace, placement, captures)


def _node_name(node: NodeProto, index: int) -> str:
    return node.name or f"node_{index}"


def _validate_node_arity(
    node: NodeProto,
    operator: Operator,
    label: str,
) -> None:
    _validate_count(
        len(node.input),
        operator.min_inputs,
        operator.max_inputs,
        "inputs",
        label,
    )
    _validate_count(
        len(node.output),
        operator.min_outputs,
        operator.max_outputs,
        "outputs",
        label,
    )
    for index, name in enumerate(node.input):
        formal = _formal_at(operator.inputs, index)
        if not name and formal.option is not ParameterOption.OPTIONAL:
            raise ValueError(f"{label}: required input {formal.name!r} is omitted.")
    for index, name in enumerate(node.output):
        formal = _formal_at(operator.outputs, index)
        if not name and formal.option is not ParameterOption.OPTIONAL:
            raise ValueError(f"{label}: required output {formal.name!r} is omitted.")


def _validate_count(
    actual: int,
    minimum: int,
    maximum: int | None,
    kind: str,
    label: str,
) -> None:
    if actual >= minimum and (maximum is None or actual <= maximum):
        return
    if maximum is None:
        expected = f"at least {minimum}"
    elif minimum == maximum:
        expected = str(minimum)
    else:
        expected = f"between {minimum} and {maximum}"
    raise ValueError(f"{label}: expected {expected} {kind}, received {actual}.")


def _node_attributes(
    node: NodeProto,
    operator: Operator,
    label: str,
) -> dict[str, AttributeValue]:
    names = [attribute.name for attribute in node.attribute]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        detail = ", ".join(repr(name) for name in duplicates)
        raise ValueError(f"{label}: duplicate attributes {detail}.")
    unknown = sorted(set(names) - set(operator.attributes))
    if unknown:
        detail = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"{label}: unsupported attributes {detail}.")
    missing = sorted(
        name
        for name, schema in operator.attributes.items()
        if schema.required and name not in names
    )
    if missing:
        detail = ", ".join(repr(name) for name in missing)
        raise ValueError(f"{label}: missing required attributes {detail}.")

    converted: dict[str, AttributeValue] = {}
    for attribute in node.attribute:
        if (
            attribute.type == AttributeProto.GRAPH
            and operator.attributes[attribute.name].kind.value == "graph"
        ):
            continue
        value = _attribute_value(attribute, label)
        error = operator.attributes[attribute.name].error_for(value)
        if error is not None:
            raise ValueError(f"{label}: attribute {attribute.name!r} {error}.")
        converted[attribute.name] = value
    return converted


def _attribute_value(attribute: AttributeProto, label: str) -> AttributeValue:
    if attribute.type == AttributeProto.FLOAT:
        return float(attribute.f)
    if attribute.type == AttributeProto.INT:
        return int(attribute.i)
    if attribute.type == AttributeProto.STRING:
        return _decode_string(attribute.s, attribute.name, label)
    if attribute.type == AttributeProto.TENSOR:
        array = np.asarray(numpy_helper.to_array(attribute.t))
        try:
            normalize_dtype(array.dtype)
        except TypeError as error:
            raise ValueError(
                f"{label}: tensor attribute {attribute.name!r} has an "
                f"unsupported dtype: {error}"
            ) from error
        return np.array(array, copy=True)
    if attribute.type == AttributeProto.FLOATS:
        return tuple(float(value) for value in attribute.floats)
    if attribute.type == AttributeProto.INTS:
        return tuple(int(value) for value in attribute.ints)
    if attribute.type == AttributeProto.STRINGS:
        return tuple(
            _decode_string(value, attribute.name, label) for value in attribute.strings
        )
    raise ValueError(
        f"{label}: attribute {attribute.name!r} uses unsupported ONNX "
        f"attribute type {attribute.type}."
    )


def _decode_string(value: bytes, name: str, label: str) -> str:
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{label}: string attribute {name!r} is not valid UTF-8."
        ) from error


def _validate_topology(
    input_names: Sequence[str],
    output_names: Sequence[str],
    initializers: Sequence[TensorProto],
    nodes: Sequence[_ImportedNode],
) -> None:
    available = set(input_names)
    available.update(
        initializer.name for initializer in initializers if initializer.name
    )
    for node in nodes:
        missing = sorted(
            name for name in node.inputs if name is not None and name not in available
        )
        if missing:
            detail = ", ".join(repr(name) for name in missing)
            raise ValueError(
                f"{node.label}: inputs {detail} have no earlier producer; "
                "the graph is not topologically ordered."
            )
        for output in node.outputs:
            if output is None:
                continue
            if output in available:
                raise ValueError(
                    f"{node.label}: output {output!r} already has a producer."
                )
            available.add(output)
    missing_outputs = [name for name in output_names if name not in available]
    if missing_outputs:
        detail = ", ".join(repr(name) for name in missing_outputs)
        raise ValueError(f"ONNX graph outputs {detail} have no producer.")


def _validate_profile_dtypes(
    graph: GraphProto,
    nodes: Sequence[_ImportedNode],
    initializer_arrays: Sequence[Array],
) -> None:
    dtypes = _declared_dtypes(graph, initializer_arrays)
    for node in nodes:
        _validate_node_dtypes(node, dtypes)


def _declared_dtypes(
    graph: GraphProto,
    initializer_arrays: Sequence[Array],
) -> dict[str, DType]:
    dtypes: dict[str, DType] = {}
    for initializer, array in zip(
        graph.initializer,
        initializer_arrays,
        strict=True,
    ):
        if initializer.name:
            _declare_dtype(
                dtypes,
                initializer.name,
                normalize_dtype(array.dtype),
                f"initializer {initializer.name!r}",
            )
    for value in (*graph.input, *graph.value_info, *graph.output):
        if value.name:
            _declare_dtype(
                dtypes,
                value.name,
                _input_spec(value, f"value {value.name!r}").dtype,
                f"value {value.name!r}",
            )
    return dtypes


def _validate_node_dtypes(
    node: _ImportedNode,
    dtypes: dict[str, DType],
) -> None:
    operator = OPERATOR_REGISTRY[node.op_type]
    bindings: dict[str, tuple[DType, str]] = {}
    for index, name in enumerate(node.inputs):
        if name is None or name not in dtypes:
            continue
        _bind_dtype(
            node,
            _formal_at(operator.inputs, index),
            name,
            dtypes[name],
            bindings,
        )
    for index, name in enumerate(node.outputs):
        if name is None:
            continue
        formal = _formal_at(operator.outputs, index)
        declared = dtypes.get(name)
        if declared is not None:
            _bind_dtype(node, formal, name, declared, bindings)
            continue
        inferred = _inferred_output_dtype(node, formal, bindings)
        if inferred is not None:
            dtypes[name] = inferred


def _declare_dtype(
    dtypes: dict[str, DType],
    name: str,
    dtype: DType,
    context: str,
) -> None:
    previous = dtypes.get(name)
    if previous is not None and previous is not dtype:
        raise ValueError(
            f"{context} declares dtype {dtype.value}, but the same ONNX value "
            f"was already declared as {previous.value}."
        )
    dtypes[name] = dtype


def _bind_dtype(
    node: _ImportedNode,
    formal: ValueSchema,
    name: str,
    dtype: DType,
    bindings: dict[str, tuple[DType, str]],
) -> None:
    constraint = OPERATOR_REGISTRY[node.op_type].dtype_constraints[
        formal.type_parameter
    ]
    if dtype not in constraint.allowed:
        allowed = ", ".join(sorted(item.value for item in constraint.allowed))
        raise ValueError(
            f"{node.label}: value {name!r} has dtype {dtype.value}; "
            f"allowed dtypes are {allowed}."
        )
    if not formal.homogeneous:
        return
    previous = bindings.get(formal.type_parameter)
    if previous is None:
        bindings[formal.type_parameter] = (dtype, name)
        return
    previous_dtype, previous_name = previous
    if previous_dtype is not dtype:
        raise ValueError(
            f"{node.label}: values {previous_name!r} and {name!r} must share "
            f"a dtype, received {previous_dtype.value} and {dtype.value}."
        )


def _inferred_output_dtype(
    node: _ImportedNode,
    formal: ValueSchema,
    bindings: Mapping[str, tuple[DType, str]],
) -> DType | None:
    binding = bindings.get(formal.type_parameter)
    if binding is not None:
        return binding[0]
    constraint = OPERATOR_REGISTRY[node.op_type].dtype_constraints[
        formal.type_parameter
    ]
    if len(constraint.allowed) == 1:
        return next(iter(constraint.allowed))
    if node.op_type == "Cast":
        return _dtype_from_onnx_code(cast(int, node.attributes["to"]))
    if node.op_type == "ConstantOfShape":
        value = node.attributes.get("value")
        return (
            float32
            if value is None
            else normalize_dtype(cast(npt.NDArray[Any], value).dtype)
        )
    return None


def _dtype_from_onnx_code(code: int) -> DType:
    try:
        return normalize_dtype(helper.tensor_dtype_to_np_dtype(code))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Unsupported ONNX tensor dtype code {code}.") from error


def _formal_at(
    formals: Sequence[ValueSchema],
    index: int,
) -> ValueSchema:
    return formals[index] if index < len(formals) else formals[-1]


def _validate_input(name: str, tensor: Tensor, specification: _InputSpec) -> None:
    if tensor.dtype is not specification.dtype:
        raise TypeError(
            f"ONNX input {name!r} expects dtype {specification.dtype.value}, "
            f"received {tensor.dtype.value}."
        )
    if specification.shape is None:
        return
    if len(tensor.shape) != len(specification.shape):
        raise ValueError(
            f"ONNX input {name!r} expects rank {len(specification.shape)}, "
            f"received shape {tensor.shape}."
        )
    mismatches = [
        (axis, expected, actual)
        for axis, (expected, actual) in enumerate(
            zip(specification.shape, tensor.shape, strict=True)
        )
        if expected is not None and expected != actual
    ]
    if mismatches:
        detail = ", ".join(
            f"axis {axis} expects {expected}, received {actual}"
            for axis, expected, actual in mismatches
        )
        raise ValueError(f"ONNX input {name!r} has incompatible shape: {detail}.")


__all__ = ["ImportedModel", "ParameterPolicy", "load"]
