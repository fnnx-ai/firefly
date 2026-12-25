"""Import and export the supported subset of ONNX opset 24."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from inspect import (
    Parameter as SignatureParameter,
    signature,
)
from os import PathLike
from typing import Any, cast

import numpy as np

from firefly._onnx_import import ImportedModel, ParameterPolicy, load
from firefly.ir import (
    OPERATOR_REGISTRY,
    OPSET_VERSION,
    Array,
    AttributeKind,
    AttributeValue,
    Graph,
    Initializer,
    Node,
    Value,
)
from firefly.nn.module import Module, _buffer, _trace_module_paths
from firefly.placement import Placement, get_default_device
from firefly.quantization import FakeQuantize
from firefly.tensor import Tensor, TensorLike, _trace
from onnx import (
    AttributeProto,
    GraphProto,
    ModelProto,
    NodeProto,
    TensorProto,
    ValueInfoProto,
    checker,
    helper,
    numpy_helper,
    save_model,
)

type DynamicAxes = Mapping[str, Mapping[int, str]]
type ExampleInputs = TensorLike | tuple[TensorLike, ...] | Mapping[str, TensorLike]
type _GraphNodeStructure = tuple[str, tuple[str | None, ...], int]
type _GraphStructure = tuple[tuple[_GraphNodeStructure, ...], tuple[str, ...]]

_ATTRIBUTE_TYPES: Mapping[AttributeKind, int] = {
    AttributeKind.GRAPH: AttributeProto.GRAPH,
    AttributeKind.FLOAT: AttributeProto.FLOAT,
    AttributeKind.INT: AttributeProto.INT,
    AttributeKind.STRING: AttributeProto.STRING,
    AttributeKind.TENSOR: AttributeProto.TENSOR,
    AttributeKind.FLOATS: AttributeProto.FLOATS,
    AttributeKind.INTS: AttributeProto.INTS,
    AttributeKind.STRINGS: AttributeProto.STRINGS,
}


@dataclass(frozen=True, slots=True)
class _PreparedInputs:
    arrays: tuple[Array, ...]
    export_names: tuple[str, ...]
    keyword_names: tuple[str, ...] | None
    placement: Placement


@dataclass(frozen=True, slots=True)
class _ModelTrace:
    graph: Graph
    output_names: tuple[str, ...]


def save(
    model: Module,
    path: str | PathLike[str],
    inputs: ExampleInputs,
    *,
    dynamic_axes: DynamicAxes | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
) -> None:
    """Write an ONNX opset 24 model traced in its current training or eval mode.

    Call model.eval() for inference. Supply example inputs as a tensor, tuple
    or mapping of names to values. Use dynamic_axes to name variable dimensions.
    """
    exported = export(
        model,
        inputs,
        dynamic_axes=dynamic_axes,
        input_names=input_names,
        output_names=output_names,
    )
    save_model(exported, path)


def export(
    model: Module,
    inputs: ExampleInputs,
    *,
    dynamic_axes: DynamicAxes | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
) -> ModelProto:
    """Trace a module and return its ONNX ModelProto in memory. See ff.onnx.save."""
    if not isinstance(model, Module):
        raise TypeError("model must be a firefly.nn.Module")

    model = _export_snapshot(model)
    prepared = _prepare_inputs(model, inputs, input_names)
    traced = _trace_model(model, prepared, prepared.arrays)
    resolved_output_names = _resolve_names(
        output_names,
        traced.output_names,
        "output_names",
    )
    initializer_names = _initializer_names(model, traced.graph)
    resolved_dynamic_axes = _normalize_dynamic_axes(
        dynamic_axes,
        traced.graph,
        prepared.export_names,
        resolved_output_names,
    )
    _validate_dynamic_safety(
        model,
        prepared,
        traced.graph,
        resolved_output_names,
        resolved_dynamic_axes,
        initializer_names,
    )
    return to_model_proto(
        traced.graph,
        input_names=prepared.export_names,
        output_names=resolved_output_names,
        initializer_names=initializer_names,
        dynamic_axes=resolved_dynamic_axes,
        graph_name=type(model).__name__,
    )


def to_model_proto(
    graph: Graph,
    *,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    initializer_names: Mapping[str, str] | None = None,
    dynamic_axes: DynamicAxes | None = None,
    graph_name: str | None = None,
) -> ModelProto:
    graph.validate()
    resolved_input_names = _resolve_names(
        input_names,
        tuple(value.name for value in graph.inputs),
        "input_names",
    )
    resolved_output_names = _resolve_names(
        output_names,
        tuple(value.name for value in graph.outputs),
        "output_names",
    )
    _validate_interface_names(graph, resolved_input_names, resolved_output_names)
    resolved_dynamic_axes = _normalize_dynamic_axes(
        dynamic_axes,
        graph,
        resolved_input_names,
        resolved_output_names,
    )
    value_names, passthrough_outputs = _value_names(
        graph,
        resolved_input_names,
        resolved_output_names,
        initializer_names or {},
    )

    inputs = [
        _value_info(value, value_names[value.name], resolved_dynamic_axes)
        for value in graph.inputs
    ]
    outputs = [
        _value_info(value, output_name, resolved_dynamic_axes)
        for value, output_name in zip(
            graph.outputs,
            resolved_output_names,
            strict=True,
        )
    ]
    initializers = [
        numpy_helper.from_array(
            initializer.data,
            name=value_names[initializer.name],
        )
        for initializer in graph.initializers
    ]
    static = not resolved_dynamic_axes
    nodes = _nodes(graph.nodes, value_names, initializers, static=static)
    nodes.extend(
        helper.make_node(
            "Identity",
            [value_names[source_name]],
            [output_name],
            name=f"output/{output_name}",
        )
        for source_name, output_name in passthrough_outputs
    )

    model = helper.make_model(
        helper.make_graph(
            nodes,
            graph_name or graph.name or "firefly_graph",
            inputs,
            outputs,
            initializers,
            value_info=_control_value_info(graph, value_names) if static else [],
        ),
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
        producer_name="firefly-nn",
        ir_version=10,
    )
    checker.check_model(model)
    return model


def _export_snapshot(model: Module) -> Module:
    # Tracing can rebind buffers and update observers. Keep backend storage shared
    # while isolating the module registries, including tied children and buffers.
    modules = {id(module): copy(module) for module in model.modules()}
    buffers: dict[int, Tensor] = {}
    for value in model.buffers():
        leaf = value._expression.leaf
        buffers[id(value)] = (
            value
            if leaf is not None and leaf.initializer
            else _buffer(value.numpy(), dtype=value.dtype, device=value.placement)
        )
    for module in modules.values():
        module._parameters = module._parameters.copy()
        module._buffers = module._buffers.copy()
        module._modules = module._modules.copy()
        for name, child in module.named_children():
            module.add_module(name, modules[id(child)])
        for name, buffer in module.named_buffers(recurse=False, remove_duplicate=False):
            module.register_buffer(name, buffers[id(buffer)])
        if isinstance(module, FakeQuantize):
            module.observer = copy(module.observer)
    return modules[id(model)]


def _prepare_inputs(
    model: Module,
    inputs: ExampleInputs,
    input_names: Sequence[str] | None,
) -> _PreparedInputs:
    keyword_names: tuple[str, ...] | None = None
    if isinstance(inputs, Mapping):
        if not inputs:
            raise ValueError("inputs must contain at least one example")
        if any(not isinstance(name, str) or not name for name in inputs):
            raise ValueError("input mapping keys must be non-empty strings")
        keyword_names = tuple(inputs)
        examples = tuple(inputs.values())
        defaults = keyword_names
    elif isinstance(inputs, tuple):
        examples = inputs
        defaults = _forward_input_names(model, len(examples))
    else:
        examples = (inputs,)
        defaults = _forward_input_names(model, 1)

    export_names = _resolve_names(input_names, defaults, "input_names")
    placement = _model_placement(model, examples)
    arrays = tuple(_example_array(value, placement) for value in examples)
    return _PreparedInputs(arrays, export_names, keyword_names, placement)


def _forward_input_names(model: Module, count: int) -> tuple[str, ...]:
    if isinstance(model, ImportedModel):
        if count != len(model.input_names):
            raise ValueError(
                f"Imported ONNX model expects {len(model.input_names)} inputs, "
                f"received {count}"
            )
        return model.input_names
    parameters = tuple(signature(model.forward).parameters.values())
    positional = tuple(
        parameter
        for parameter in parameters
        if parameter.kind
        in (
            SignatureParameter.POSITIONAL_ONLY,
            SignatureParameter.POSITIONAL_OR_KEYWORD,
        )
    )
    names = [
        positional[index].name if index < len(positional) else f"input_{index}"
        for index in range(count)
    ]
    return tuple(names)


def _model_placement(
    model: Module,
    examples: Sequence[TensorLike],
) -> Placement:
    for parameter in model.parameters():
        return parameter.placement
    for buffer in model.buffers():
        return buffer.placement
    for example in examples:
        if isinstance(example, Tensor):
            return example.placement
    return get_default_device()


def _example_array(value: TensorLike, placement: Placement) -> Array:
    if isinstance(value, Tensor):
        return value.numpy()
    return Tensor(value, device=placement).numpy()


def _trace_model(
    model: Module,
    prepared: _PreparedInputs,
    arrays: Sequence[Array],
) -> _ModelTrace:
    tensors = tuple(
        Tensor(array, device=prepared.placement, name=name)
        for array, name in zip(arrays, prepared.export_names, strict=True)
    )
    with _trace_module_paths(model):
        if prepared.keyword_names is None:
            result = model(*tensors)
        else:
            result = model(
                **dict(zip(prepared.keyword_names, tensors, strict=True)),
            )
    outputs, output_names = _model_outputs(result)
    if isinstance(model, ImportedModel):
        output_names = model.output_names
    traced = _trace(outputs).graph
    explicit_names = {tensor.name for tensor in tensors}
    graph = Graph(
        inputs=(
            *(tensor.value for tensor in tensors),
            *(value for value in traced.inputs if value.name not in explicit_names),
        ),
        outputs=traced.outputs,
        nodes=traced.nodes,
        initializers=traced.initializers,
        name=traced.name,
    )
    return _ModelTrace(graph, output_names)


def _model_outputs(result: Any) -> tuple[tuple[Tensor, ...], tuple[str, ...]]:  # noqa: ANN401
    if isinstance(result, Tensor):
        return (result,), ("output",)
    if isinstance(result, Mapping):
        if not result:
            raise ValueError("model must return at least one Tensor")
        if any(not isinstance(name, str) or not name for name in result):
            raise TypeError("model output mapping keys must be non-empty strings")
        values = tuple(result.values())
        if any(not isinstance(value, Tensor) for value in values):
            raise TypeError("model output mappings must contain only Tensors")
        return cast(tuple[Tensor, ...], values), tuple(result)
    if isinstance(result, (tuple, list)):
        if not result or any(not isinstance(value, Tensor) for value in result):
            raise TypeError("model output sequences must contain only Tensors")
        tensors = cast(tuple[Tensor, ...], tuple(result))
        return tensors, tuple(f"output_{index}" for index in range(len(tensors)))
    raise TypeError("model must return a Tensor, a sequence, or a mapping of Tensors")


def _resolve_names(
    requested: Sequence[str] | None,
    defaults: tuple[str, ...],
    argument_name: str,
) -> tuple[str, ...]:
    if requested is None:
        names = defaults
    else:
        if isinstance(requested, str):
            raise TypeError(f"{argument_name} must be a sequence of names")
        names = tuple(requested)
        if len(names) != len(defaults):
            raise ValueError(
                f"{argument_name} must contain {len(defaults)} names, "
                f"received {len(names)}"
            )
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{argument_name} must contain non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"{argument_name} must not contain duplicate names")
    return names


def _validate_interface_names(
    graph: Graph,
    input_names: Sequence[str],
    output_names: Sequence[str],
) -> None:
    input_values = dict(zip(input_names, graph.inputs, strict=True))
    output_values = dict(zip(output_names, graph.outputs, strict=True))
    duplicates = sorted(
        name
        for name in set(input_names) & set(output_names)
        if input_values[name].name != output_values[name].name
    )
    if duplicates:
        names = ", ".join(repr(name) for name in duplicates)
        raise ValueError(f"graph input and output names must be distinct: {names}")


def _initializer_names(model: Module, graph: Graph) -> dict[str, str]:
    state_names: dict[str, str] = {}
    for name, parameter in model.named_parameters():
        state_names.setdefault(parameter.name, name)
    for name, buffer in model.named_buffers():
        state_names.setdefault(buffer.name, name)
    return {
        initializer.name: state_names.get(initializer.name, initializer.name)
        for initializer in graph.initializers
    }


def _normalize_dynamic_axes(
    dynamic_axes: DynamicAxes | None,
    graph: Graph,
    input_names: Sequence[str],
    output_names: Sequence[str],
) -> dict[str, dict[int, str]]:
    if dynamic_axes is None:
        return {}
    if not isinstance(dynamic_axes, Mapping):
        raise TypeError("dynamic_axes must be a mapping")

    interfaces = dict(
        (
            *zip(input_names, graph.inputs, strict=True),
            *zip(output_names, graph.outputs, strict=True),
        )
    )
    unknown = sorted(set(dynamic_axes) - set(interfaces))
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"dynamic_axes contains unknown graph input or output {names}")

    normalized: dict[str, dict[int, str]] = {}
    symbol_dimensions: dict[str, tuple[int, str, int]] = {}
    for name, axes in dynamic_axes.items():
        normalized[name] = _normalize_interface_axes(
            name,
            axes,
            interfaces[name],
            symbol_dimensions,
        )
    return normalized


def _normalize_interface_axes(
    name: str,
    axes: Mapping[int, str],
    value: Value,
    symbol_dimensions: dict[str, tuple[int, str, int]],
) -> dict[int, str]:
    if not isinstance(axes, Mapping):
        raise TypeError(f"dynamic axes for {name!r} must be a mapping")
    resolved: dict[int, str] = {}
    for axis, symbol in axes.items():
        if type(axis) is not int:
            raise TypeError(f"dynamic axis for {name!r} must be an integer")
        if not 0 <= axis < len(value.shape):
            raise ValueError(
                f"dynamic axis {axis} for {name!r} is out of range for "
                f"rank {len(value.shape)}"
            )
        if not isinstance(symbol, str) or not symbol:
            raise ValueError(
                f"dynamic axis {axis} for {name!r} must have a non-empty symbol"
            )
        previous = symbol_dimensions.get(symbol)
        dimension = value.shape[axis]
        if previous is not None and previous[0] != dimension:
            previous_dimension, previous_name, previous_axis = previous
            raise ValueError(
                f"dynamic symbol {symbol!r} has inconsistent traced dimensions: "
                f"{previous_name!r} axis {previous_axis} is {previous_dimension}, "
                f"but {name!r} axis {axis} is {dimension}"
            )
        symbol_dimensions[symbol] = (dimension, name, axis)
        resolved[axis] = symbol
    return resolved


def _validate_dynamic_safety(
    model: Module,
    prepared: _PreparedInputs,
    graph: Graph,
    output_names: Sequence[str],
    dynamic_axes: Mapping[str, Mapping[int, str]],
    initializer_names: Mapping[str, str],
) -> None:
    input_indices = {name: index for index, name in enumerate(prepared.export_names)}
    symbol_axes: dict[str, list[tuple[int, int]]] = {}
    for name, axes in dynamic_axes.items():
        input_index = input_indices.get(name)
        if input_index is None:
            continue
        for axis, symbol in axes.items():
            symbol_axes.setdefault(symbol, []).append((input_index, axis))

    state_initializer_names = {parameter.name for parameter in model.parameters()} | {
        buffer.name for buffer in model.buffers()
    }
    for symbol, locations in symbol_axes.items():
        probe_arrays = list(prepared.arrays)
        for input_index, axis in locations:
            shape = list(probe_arrays[input_index].shape)
            shape[axis] += 1
            probe_arrays[input_index] = np.zeros(
                shape,
                dtype=probe_arrays[input_index].dtype,
            )
        try:
            probe_graph = _trace_model(model, prepared, probe_arrays).graph
        except Exception as error:
            candidates = _likely_baked_initializers(
                graph,
                prepared,
                locations,
                state_initializer_names,
            )
            detail = _initializer_detail(candidates, initializer_names)
            raise ValueError(
                f"dynamic symbol {symbol!r} cannot vary because {detail} "
                "is fixed at trace time"
            ) from error

        mismatches = _dynamic_axis_mismatches(
            prepared,
            probe_graph,
            output_names,
            dynamic_axes,
            symbol,
            locations,
        )
        if mismatches:
            candidates = _likely_baked_initializers(
                graph,
                prepared,
                locations,
                state_initializer_names,
            )
            detail = _initializer_detail(candidates, initializer_names)
            mismatch_detail = ", ".join(
                f"{name!r} axis {axis} remains {dimension}"
                for name, axis, dimension in mismatches
            )
            raise ValueError(
                f"dynamic symbol {symbol!r} does not vary consistently "
                f"({mismatch_detail}) because {detail} is fixed at trace time"
            )

        changed = _changed_initializers(graph.initializers, probe_graph.initializers)
        if changed:
            detail = _initializer_detail(changed, initializer_names)
            raise ValueError(
                f"dynamic symbol {symbol!r} is baked into {detail}; "
                "export this dimension as fixed"
            )
        changed_nodes = _changed_node_attributes(graph.nodes, probe_graph.nodes)
        if changed_nodes:
            labels = ", ".join(node.label for node in changed_nodes)
            raise ValueError(
                f"dynamic symbol {symbol!r} is baked into attributes of {labels}; "
                "export this dimension as fixed"
            )
        _validate_probe_structure(
            graph,
            probe_graph,
            symbol,
            state_initializer_names,
        )


def _dynamic_axis_mismatches(
    prepared: _PreparedInputs,
    probe_graph: Graph,
    output_names: Sequence[str],
    dynamic_axes: Mapping[str, Mapping[int, str]],
    symbol: str,
    locations: Sequence[tuple[int, int]],
) -> list[tuple[str, int, int]]:
    probe_interfaces = dict(
        (
            *zip(prepared.export_names, probe_graph.inputs, strict=True),
            *zip(output_names, probe_graph.outputs, strict=True),
        )
    )
    expected_dimension = prepared.arrays[locations[0][0]].shape[locations[0][1]] + 1
    return [
        (name, axis, probe_interfaces[name].shape[axis])
        for name, axes in dynamic_axes.items()
        for axis, axis_symbol in axes.items()
        if axis_symbol == symbol
        and probe_interfaces[name].shape[axis] != expected_dimension
    ]


def _validate_probe_structure(
    graph: Graph,
    probe_graph: Graph,
    symbol: str,
    state_initializer_names: set[str],
) -> None:
    if _graph_structure(graph, state_initializer_names) != _graph_structure(
        probe_graph,
        state_initializer_names,
    ):
        raise ValueError(
            f"dynamic symbol {symbol!r} changes the traced graph structure; "
            "export this dimension as fixed"
        )


def _graph_structure(
    graph: Graph,
    state_initializer_names: set[str],
) -> _GraphStructure:
    sources = {value.name: f"input:{index}" for index, value in enumerate(graph.inputs)}
    for index, initializer in enumerate(graph.initializers):
        sources[initializer.name] = (
            f"state:{initializer.name}"
            if initializer.name in state_initializer_names
            else f"initializer:{index}"
        )

    nodes: list[_GraphNodeStructure] = []
    for node_index, node in enumerate(graph.nodes):
        nodes.append(
            (
                node.op_type,
                tuple(
                    None if value is None else sources[value.name]
                    for value in node.inputs
                ),
                len(node.outputs),
            )
        )
        for output_index, output in enumerate(node.outputs):
            sources[output.name] = f"node:{node_index}:{output_index}"
    return tuple(nodes), tuple(sources[output.name] for output in graph.outputs)


def _likely_baked_initializers(
    graph: Graph,
    prepared: _PreparedInputs,
    locations: Sequence[tuple[int, int]],
    state_initializer_names: set[str],
) -> tuple[Initializer, ...]:
    dimensions = {
        prepared.arrays[input_index].shape[axis] for input_index, axis in locations
    }
    candidates: list[Initializer] = []
    for initializer in graph.initializers:
        if initializer.name in state_initializer_names:
            continue
        contains_dimension = any(
            dimension in initializer.data.shape for dimension in dimensions
        )
        contains_value = initializer.data.dtype.kind in "iu" and any(
            bool(np.any(initializer.data == dimension)) for dimension in dimensions
        )
        if contains_dimension or contains_value:
            candidates.append(initializer)
    return tuple(candidates)


def _changed_initializers(
    original: Sequence[Initializer],
    probe: Sequence[Initializer],
) -> tuple[Initializer, ...]:
    if len(original) != len(probe):
        return tuple(original)
    return tuple(
        before
        for before, after in zip(original, probe, strict=True)
        if before.data.dtype != after.data.dtype
        or before.data.shape != after.data.shape
        or not np.array_equal(before.data, after.data, equal_nan=True)
    )


def _changed_node_attributes(
    original: Sequence[Node],
    probe: Sequence[Node],
) -> tuple[Node, ...]:
    if len(original) != len(probe):
        return ()
    changed: list[Node] = []
    for before, after in zip(original, probe, strict=True):
        before_attributes = {
            name: value
            for name, value in before.attributes.items()
            if not (before.op_type == "Dropout" and name == "seed")
        }
        after_attributes = {
            name: value
            for name, value in after.attributes.items()
            if not (after.op_type == "Dropout" and name == "seed")
        }
        if before_attributes.keys() != after_attributes.keys() or any(
            not _attribute_equal(value, after_attributes[name])
            for name, value in before_attributes.items()
        ):
            changed.append(before)
    return tuple(changed)


def _attribute_equal(left: AttributeValue, right: AttributeValue) -> bool:
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        return bool(np.array_equal(left, right, equal_nan=True))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return False
    return left == right


def _initializer_detail(
    initializers: Sequence[Initializer],
    initializer_names: Mapping[str, str],
) -> str:
    if not initializers:
        return "an initializer dependency"
    names = ", ".join(
        repr(initializer_names.get(item.name, item.name)) for item in initializers
    )
    noun = "initializer" if len(initializers) == 1 else "initializers"
    return f"{noun} {names}"


def _value_names(
    graph: Graph,
    input_names: Sequence[str],
    output_names: Sequence[str],
    initializer_names: Mapping[str, str],
) -> tuple[dict[str, str], tuple[tuple[str, str], ...]]:
    unknown_initializers = sorted(
        set(initializer_names) - {item.name for item in graph.initializers}
    )
    if unknown_initializers:
        unknown = ", ".join(repr(name) for name in unknown_initializers)
        raise ValueError(f"initializer_names contains unknown initializers {unknown}")

    output_by_value = {
        value.name: name
        for value, name in zip(graph.outputs, output_names, strict=True)
    }
    reserved = set(input_names) | set(output_names)
    used: set[str] = set()
    value_names: dict[str, str] = {}
    for value, name in zip(graph.inputs, input_names, strict=True):
        value_names[value.name] = name
        used.add(name)
    for initializer in graph.initializers:
        preferred = initializer_names.get(initializer.name, initializer.name)
        resolved = _unique_value_name(preferred, used | reserved)
        value_names[initializer.name] = resolved
        used.add(resolved)
    for node in graph.nodes:
        for output in node.outputs:
            output_preferred = output_by_value.get(output.name)
            if output_preferred is None:
                resolved = _unique_value_name(output.name, used | reserved)
            else:
                resolved = output_preferred
            value_names[output.name] = resolved
            used.add(resolved)

    passthrough = tuple(
        (value.name, output_name)
        for value, output_name in zip(graph.outputs, output_names, strict=True)
        if value_names[value.name] != output_name
    )
    return value_names, passthrough


def _unique_value_name(preferred: str, unavailable: set[str]) -> str:
    if not isinstance(preferred, str) or not preferred:
        raise ValueError("exported value names must be non-empty strings")
    if preferred not in unavailable:
        return preferred
    index = 1
    while f"{preferred}_{index}" in unavailable:
        index += 1
    return f"{preferred}_{index}"


def _value_info(
    value: Value,
    name: str,
    dynamic_axes: Mapping[str, Mapping[int, str]],
) -> ValueInfoProto:
    axes = dynamic_axes.get(name, {})
    shape = tuple(
        axes.get(axis, dimension) for axis, dimension in enumerate(value.shape)
    )
    element_type = helper.np_dtype_to_tensor_dtype(np.dtype(value.dtype.value))
    return helper.make_tensor_value_info(name, element_type, shape)


def _control_value_info(graph: Graph, names: Mapping[str, str]) -> list[ValueInfoProto]:
    # ONNX inference can drop loop-carried shapes even when Firefly has
    # verified that the state shape is invariant across all iterations.
    outputs = {value.name for value in graph.outputs}
    return [
        _value_info(value, names[value.name], {})
        for node in graph.nodes
        if node.op_type in {"Loop", "Scan", "If"}
        for value in node.outputs
        if value.name not in outputs
    ]


def _empty_scan(
    node: Node, names: Mapping[str, str], initializers: list[TensorProto]
) -> list[NodeProto] | None:
    # ORT cannot execute Scan on an empty sequence.
    states = len(node.inputs) - cast(int, node.attributes["num_scan_inputs"])
    first = node.inputs[states]
    assert first is not None
    axes = cast(tuple[int, ...], node.attributes.get("scan_input_axes", (0,)))
    if first.shape[axes[0]]:
        return None
    nodes = []
    for index, value in enumerate(node.outputs):
        name = names[value.name]
        if index < states:
            source = node.inputs[index]
            assert source is not None
            nodes.append(helper.make_node("Identity", [names[source.name]], [name]))
        else:
            empty = np.empty(value.shape, dtype=value.dtype.value)
            initializers.append(numpy_helper.from_array(empty, name))
    return nodes


def _nodes(
    nodes: Sequence[Node],
    value_names: Mapping[str, str],
    initializers: list[TensorProto],
    *,
    static: bool,
) -> list[NodeProto]:
    exported: list[NodeProto] = []
    name_counts: dict[str, int] = {}
    for node in nodes:
        node_name = _node_name(node, name_counts)
        if static and node.op_type == "Scan":
            replacement = _empty_scan(node, value_names, initializers)
            if replacement is not None:
                exported.extend(replacement)
                continue
        inputs = [
            "" if value is None else value_names[value.name] for value in node.inputs
        ]
        # ORT can crash on empty reductions with a trailing omitted axes input.
        while inputs and not inputs[-1]:
            inputs.pop()
        exported_node = helper.make_node(
            node.op_type,
            inputs,
            [value_names[value.name] for value in node.outputs],
            name=node_name,
            domain=OPERATOR_REGISTRY[node.op_type].domain,
        )
        operator = OPERATOR_REGISTRY[node.op_type]
        exported_node.attribute.extend(
            _make_attribute(
                name,
                value,
                operator.attributes[name].kind,
                value_names,
                static=static,
            )
            for name, value in node.attributes.items()
        )
        exported.append(exported_node)
    return exported


def _node_name(node: Node, counts: dict[str, int]) -> str:
    if node.module_path is not None:
        base = (
            f"{node.module_path}/{node.op_type}" if node.module_path else node.op_type
        )
    else:
        base = node.name or node.op_type
    count = counts.get(base, 0)
    counts[base] = count + 1
    return base if count == 0 else f"{base}_{count}"


def _nested_graph(
    body: Graph, name: str, outer: Mapping[str, str], *, static: bool
) -> GraphProto:
    names = {v.name: outer[v.name] for v in body.captures}
    used = set(outer.values())
    for value in (
        *body.inputs,
        *(i.value for i in body.initializers),
        *(v for node in body.nodes for v in node.outputs),
    ):
        names[value.name] = _unique_value_name(value.name, used)
        used.add(names[value.name])
    initializers = [
        numpy_helper.from_array(i.data, names[i.name]) for i in body.initializers
    ]
    return helper.make_graph(
        _nodes(body.nodes, names, initializers, static=static),
        name,
        [_value_info(v, names[v.name], {}) for v in body.inputs],
        [_value_info(v, names[v.name], {}) for v in body.outputs],
        initializers,
        value_info=_control_value_info(body, names) if static else [],
    )


def _make_attribute(
    name: str,
    value: AttributeValue,
    kind: AttributeKind,
    value_names: Mapping[str, str],
    *,
    static: bool,
) -> AttributeProto:
    converted: Any = value
    if isinstance(value, Graph):
        converted = _nested_graph(value, name, value_names, static=static)
    if kind is AttributeKind.TENSOR:
        converted = numpy_helper.from_array(cast(np.ndarray[Any, Any], value))
    return helper.make_attribute(
        name,
        converted,
        attr_type=_ATTRIBUTE_TYPES[kind],
    )


__all__ = [
    "DynamicAxes",
    "ExampleInputs",
    "ParameterPolicy",
    "export",
    "load",
    "save",
    "to_model_proto",
]
