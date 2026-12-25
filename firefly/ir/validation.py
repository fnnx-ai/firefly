from collections.abc import Mapping, Sequence

from firefly.dtypes import DType
from firefly.ir.inference import (
    _METADATA_RULES,
    MissingInferenceDataError,
    ShapeInferenceError,
    infer_node_outputs,
)
from firefly.ir.model import Graph, Initializer, Node, Value
from firefly.ir.registry import (
    OPERATOR_REGISTRY,
    Operator,
    ParameterOption,
    ValueSchema,
)


class GraphValidationError(ValueError):
    pass


def validate_node(
    node: Node,
    initializers: Mapping[str, Initializer] | None = None,
) -> None:
    try:
        operator = OPERATOR_REGISTRY[node.op_type]
    except KeyError as error:
        raise GraphValidationError(
            f"{node.label}: operator {node.op_type!r} is not in the firefly profile."
        ) from error

    _validate_node_values(node)
    if operator.inference_rule in _METADATA_RULES and operator.validator is None:
        # Metadata inference already checks the schema. Preserve detailed node
        # diagnostics on failures, including invalid attribute types.
        try:
            _validate_inferred_outputs(node, None)
        except (GraphValidationError, TypeError):
            _validate_schema(node, operator)
            raise
        return

    _validate_schema(node, operator)
    if operator.validator is not None:
        validation_error = operator.validator(
            node.inputs,
            node.outputs,
            node.attributes,
        )
        if validation_error is not None:
            raise GraphValidationError(f"{node.label}: {validation_error}.")
    _validate_inferred_outputs(node, initializers)


def _validate_schema(node: Node, operator: Operator) -> None:
    _validate_arity(node, operator)
    _validate_attributes(node, operator)
    _validate_dtypes(node, operator)


def validate_graph(graph: Graph) -> None:
    producers: dict[str, tuple[Value, str]] = {}
    initializers: dict[str, Initializer] = {}

    for value in (*graph.inputs, *graph.captures):
        _require_value(value, "Graph input")
        _register_producer(producers, value, f"graph input {value.name!r}")

    for initializer_index, initializer in enumerate(graph.initializers):
        if not isinstance(initializer, Initializer):
            raise GraphValidationError(
                f"Graph initializer at index {initializer_index} is not an Initializer."
            )
        _register_producer(
            producers,
            initializer.value,
            f"initializer {initializer.name!r}",
        )
        initializers[initializer.name] = initializer

    _validate_nodes(graph.nodes, producers, initializers)
    _validate_outputs(graph.outputs, producers)


def _validate_nodes(
    nodes: Sequence[object],
    producers: dict[str, tuple[Value, str]],
    initializers: Mapping[str, Initializer],
) -> None:
    for node_index, node in enumerate(nodes):
        if not isinstance(node, Node):
            raise GraphValidationError(
                f"Graph node at index {node_index} is not a Node."
            )
        validate_node(node, initializers)

        for value in node.dependencies:
            if value is None:
                continue
            _require_value(value, f"{node.label} input")
            producer = producers.get(value.name)
            if producer is None:
                later_node = _next_producer(
                    _future_producers(nodes).get(value.name, ()),
                    node_index,
                )
                if later_node is not None:
                    raise GraphValidationError(
                        f"{node.label}: input {value.name!r} is produced by "
                        f"{later_node.label} at the same or a later graph position; "
                        "the graph is not topologically ordered."
                    )
                raise GraphValidationError(
                    f"{node.label}: input {value.name!r} has no producer."
                )
            _validate_reference(value, producer, node.label)

        for output in node.outputs:
            _require_value(output, f"{node.label} output")
            _register_producer(producers, output, node.label)


def _validate_outputs(
    outputs: Sequence[Value],
    producers: dict[str, tuple[Value, str]],
) -> None:
    declared_outputs: set[str] = set()
    for output in outputs:
        _require_value(output, "Graph output")
        if output.name in declared_outputs:
            raise GraphValidationError(
                f"Graph output {output.name!r} is declared more than once."
            )
        declared_outputs.add(output.name)

        producer = producers.get(output.name)
        if producer is None:
            raise GraphValidationError(f"Graph output {output.name!r} has no producer.")
        _validate_reference(output, producer, "Graph output")


def _validate_arity(node: Node, operator: Operator) -> None:
    _validate_value_count(
        node,
        "input",
        len(node.inputs),
        operator.min_inputs,
        operator.max_inputs,
    )
    _validate_value_count(
        node,
        "output",
        len(node.outputs),
        operator.min_outputs,
        operator.max_outputs,
    )

    for index, value in enumerate(node.inputs):
        formal = _formal_at(operator.inputs, index)
        if value is None and formal.option is not ParameterOption.OPTIONAL:
            raise GraphValidationError(
                f"{node.label}: required input {formal.name!r} is omitted."
            )


def _validate_node_values(node: Node) -> None:
    for index, value in enumerate(node.inputs):
        if value is not None and not isinstance(value, Value):
            raise GraphValidationError(
                f"{node.label}: input at index {index} is not a Value."
            )
    for index, value in enumerate(node.outputs):
        if not isinstance(value, Value):
            raise GraphValidationError(
                f"{node.label}: output at index {index} is not a Value."
            )


def _validate_value_count(
    node: Node,
    kind: str,
    actual: int,
    minimum: int,
    maximum: int | None,
) -> None:
    if actual >= minimum and (maximum is None or actual <= maximum):
        return
    if maximum is None:
        expected = f"at least {minimum}"
    elif minimum == maximum:
        expected = str(minimum)
    else:
        expected = f"between {minimum} and {maximum}"
    raise GraphValidationError(
        f"{node.label}: expected {expected} {kind}s, received {actual}."
    )


def _validate_attributes(node: Node, operator: Operator) -> None:
    if any(not isinstance(name, str) for name in node.attributes):
        raise GraphValidationError(f"{node.label}: attribute names must be strings.")
    unknown = sorted(set(node.attributes) - set(operator.attributes))
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise GraphValidationError(
            f"{node.label}: unknown attribute{'s' if len(unknown) > 1 else ''} {names}."
        )

    missing = sorted(
        name
        for name, schema in operator.attributes.items()
        if schema.required and name not in node.attributes
    )
    if missing:
        names = ", ".join(repr(name) for name in missing)
        raise GraphValidationError(
            f"{node.label}: missing required "
            f"attribute{'s' if len(missing) > 1 else ''} {names}."
        )

    for name, value in node.attributes.items():
        validation_error = operator.attributes[name].error_for(value)
        if validation_error is not None:
            raise GraphValidationError(
                f"{node.label}: attribute {name!r} {validation_error}."
            )


def _validate_dtypes(node: Node, operator: Operator) -> None:
    bindings: dict[str, tuple[DType, str]] = {}
    for index, value in enumerate(node.inputs):
        if value is None:
            continue
        _bind_dtype(
            node,
            value,
            _formal_at(operator.inputs, index),
            bindings,
        )
    for index, value in enumerate(node.outputs):
        _bind_dtype(
            node,
            value,
            _formal_at(operator.outputs, index),
            bindings,
        )


def _bind_dtype(
    node: Node,
    value: Value,
    formal: ValueSchema,
    bindings: dict[str, tuple[DType, str]],
) -> None:
    constraint = OPERATOR_REGISTRY[node.op_type].dtype_constraints[
        formal.type_parameter
    ]
    if value.dtype not in constraint.allowed:
        allowed = ", ".join(sorted(dtype.value for dtype in constraint.allowed))
        raise GraphValidationError(
            f"{node.label}: value {value.name!r} for {formal.name!r} has dtype "
            f"{value.dtype.value}; allowed dtypes are {allowed}."
        )

    if not formal.homogeneous:
        return
    previous = bindings.get(formal.type_parameter)
    if previous is None:
        bindings[formal.type_parameter] = (value.dtype, value.name)
        return
    previous_dtype, previous_name = previous
    if value.dtype is not previous_dtype:
        raise GraphValidationError(
            f"{node.label}: values {previous_name!r} and {value.name!r} share "
            f"type parameter {formal.type_parameter!r} but have dtypes "
            f"{previous_dtype.value} and {value.dtype.value}."
        )


def _formal_at(formals: Sequence[ValueSchema], index: int) -> ValueSchema:
    if index < len(formals):
        return formals[index]
    return formals[-1]


def _validate_inferred_outputs(
    node: Node,
    initializers: Mapping[str, Initializer] | None,
) -> None:
    try:
        inferred = infer_node_outputs(node, initializers)
    except MissingInferenceDataError:
        return
    except ShapeInferenceError as error:
        raise GraphValidationError(f"{node.label}: {error}") from error

    for output, expected in zip(node.outputs, inferred, strict=True):
        if output.dtype is expected.dtype and output.shape == expected.shape:
            continue
        raise GraphValidationError(
            f"{node.label}: output {output.name!r} declares dtype "
            f"{output.dtype.value} and shape {output.shape}, but inference "
            f"produced dtype {expected.dtype.value} and shape {expected.shape}."
        )


def _register_producer(
    producers: dict[str, tuple[Value, str]],
    value: Value,
    producer_label: str,
) -> None:
    previous = producers.get(value.name)
    if previous is not None:
        _, previous_label = previous
        raise GraphValidationError(
            f"{producer_label}: value {value.name!r} already has producer "
            f"{previous_label}; every value must have exactly one producer."
        )
    producers[value.name] = (value, producer_label)


def _validate_reference(
    reference: Value,
    producer: tuple[Value, str],
    consumer_label: str,
) -> None:
    produced_value, producer_label = producer
    if (
        reference.dtype is produced_value.dtype
        and reference.shape == produced_value.shape
    ):
        return
    raise GraphValidationError(
        f"{consumer_label}: value {reference.name!r} declares dtype "
        f"{reference.dtype.value} and shape {reference.shape}, but "
        f"{producer_label} declares dtype {produced_value.dtype.value} and "
        f"shape {produced_value.shape}."
    )


def _future_producers(
    nodes: Sequence[object],
) -> dict[str, tuple[tuple[int, Node], ...]]:
    mutable: dict[str, list[tuple[int, Node]]] = {}
    for index, node in enumerate(nodes):
        if not isinstance(node, Node):
            continue
        for output in node.outputs:
            if isinstance(output, Value):
                mutable.setdefault(output.name, []).append((index, node))
    return {name: tuple(entries) for name, entries in mutable.items()}


def _next_producer(
    producers: Sequence[tuple[int, Node]],
    consumer_index: int,
) -> Node | None:
    for producer_index, node in producers:
        if producer_index >= consumer_index:
            return node
    return None


def _require_value(value: object, context: str) -> None:
    if not isinstance(value, Value):
        raise GraphValidationError(f"{context} is not a Value.")
