from collections.abc import Callable

import numpy as np
import pytest

from firefly import (
    bool as bool_dtype,
    float32,
    float64,
    int32,
    int64,
    uint8,
)
from firefly.ir import (
    Graph,
    GraphValidationError,
    Initializer,
    Node,
    Value,
    validate_node,
)


def test_graph_accepts_topologically_ordered_nodes_and_initializers() -> None:
    input_value = Value("input", float32, (2, 3))
    weight = Initializer.from_array(
        "weight",
        np.arange(12, dtype=np.float32).reshape(3, 4),
    )
    hidden = Value("hidden", float32, (2, 4))
    output = Value("output", float32, (2, 4))
    graph = Graph(
        inputs=(input_value,),
        initializers=(weight,),
        nodes=(
            Node(
                "MatMul",
                (input_value, weight.value),
                (hidden,),
                name="projection",
                module_path="encoder.projection",
                source_location="model.py:12",
            ),
            Node("Relu", (hidden,), (output,), name="activation"),
        ),
        outputs=(output,),
        name="encoder",
    )

    assert graph.inputs == (input_value,)
    assert graph.initializers == (weight,)
    assert graph.nodes[0].label == "node 'projection' (MatMul)"


def test_initializer_from_array_derives_value_metadata() -> None:
    initializer = Initializer.from_array(
        "indices",
        np.array([1, 2, 3], dtype=np.int64),
    )

    assert initializer.value == Value("indices", int64, (3,))


def test_initializer_rejects_data_that_disagrees_with_its_value() -> None:
    with pytest.raises(ValueError, match="declares dtype float32"):
        Initializer(
            Value("weight", float32, (2,)),
            np.ones((2,), dtype=np.float64),
        )


@pytest.mark.parametrize("shape", [(-1,), (True,), (1.5,)])
def test_value_requires_a_concrete_non_negative_shape(
    shape: tuple[object, ...],
) -> None:
    with pytest.raises(ValueError, match="dimensions must be non-negative"):
        Value("invalid", float32, shape)  # type: ignore[arg-type]


def test_optional_input_placeholders_are_valid() -> None:
    input_value = Value("input", float32, (2,))
    maximum = Value("maximum", float32, ())
    output = Value("output", float32, (2,))

    Graph(
        inputs=(input_value, maximum),
        nodes=(
            Node(
                "Clip",
                (input_value, None, maximum),
                (output,),
                name="upper_clip",
            ),
        ),
        outputs=(output,),
    )


def test_variadic_inputs_share_one_dtype_constraint() -> None:
    left = Value("left", float32, (1,))
    right = Value("right", float32, (1,))
    output = Value("output", float32, (2,))

    Graph(
        inputs=(left, right),
        nodes=(
            Node(
                "Concat",
                (left, right),
                (output,),
                {"axis": 0},
                name="join",
            ),
        ),
        outputs=(output,),
    )


@pytest.mark.parametrize(
    ("node_factory", "message"),
    [
        (
            lambda: Node(
                "Unknown",
                (Value("x", float32, (1,)),),
                (Value("y", float32, (1,)),),
                name="unsupported",
            ),
            "unsupported.*not in the firefly profile",
        ),
        (
            lambda: Node(
                "Concat",
                (Value("x", float32, (1,)),),
                (Value("y", float32, (1,)),),
                name="missing_axis",
            ),
            "missing_axis.*missing required attribute 'axis'",
        ),
        (
            lambda: Node(
                "Relu",
                (Value("x", float32, (1,)),),
                (Value("y", float32, (1,)),),
                {"axis": 0},
                name="extra_attribute",
            ),
            "extra_attribute.*unknown attribute 'axis'",
        ),
        (
            lambda: Node(
                "LeakyRelu",
                (Value("x", float32, (1,)),),
                (Value("y", float32, (1,)),),
                {"alpha": 1},
                name="wrong_attribute_type",
            ),
            "wrong_attribute_type.*alpha.*type float",
        ),
        (
            lambda: Node(
                "Pad",
                (
                    Value("x", float32, (1,)),
                    Value("pads", int64, (2,)),
                ),
                (Value("y", float32, (1,)),),
                {"mode": "unknown"},
                name="bad_enum",
            ),
            "bad_enum.*mode.*must be one of",
        ),
        (
            lambda: Node(
                "Add",
                (Value("x", float32, (1,)),),
                (Value("y", float32, (1,)),),
                name="bad_arity",
            ),
            "bad_arity.*expected 2 inputs",
        ),
    ],
)
def test_node_schema_errors_name_the_node(
    node_factory: Callable[[], Node],
    message: str,
) -> None:
    with pytest.raises(GraphValidationError, match=message):
        validate_node(node_factory())


def test_dtype_constraint_rejects_unsupported_input_and_names_node() -> None:
    node = Node(
        "Sin",
        (Value("input", int64, (2,)),),
        (Value("output", int64, (2,)),),
        name="integer_sine",
    )

    with pytest.raises(
        GraphValidationError,
        match="integer_sine.*input.*int64.*allowed dtypes",
    ):
        validate_node(node)


def test_shared_type_parameter_requires_matching_dtypes() -> None:
    node = Node(
        "Add",
        (
            Value("left", float32, (2,)),
            Value("right", float64, (2,)),
        ),
        (Value("output", float32, (2,)),),
        name="mixed_add",
    )

    with pytest.raises(
        GraphValidationError,
        match="mixed_add.*left.*right.*float32 and float64",
    ):
        validate_node(node)


def test_fixed_output_dtype_is_validated() -> None:
    node = Node(
        "Greater",
        (
            Value("left", float32, (2,)),
            Value("right", float32, (2,)),
        ),
        (Value("output", int32, (2,)),),
        name="comparison",
    )

    with pytest.raises(
        GraphValidationError,
        match="comparison.*output.*int32.*allowed dtypes.*bool",
    ):
        validate_node(node)


def test_cast_attribute_must_match_output_dtype() -> None:
    node = Node(
        "Cast",
        (Value("input", float32, (2,)),),
        (Value("output", int64, (2,)),),
        {"to": 1},
        name="cast",
    )

    with pytest.raises(
        GraphValidationError,
        match="cast.*declares float32.*output.*int64",
    ):
        validate_node(node)


def test_quantization_subprofile_rejects_blocks_and_non_quantized_outputs() -> None:
    input_value = Value("input", float32, (2,))
    scale = Value("scale", float32, ())

    with pytest.raises(GraphValidationError, match="quantize.*block_size.*one of 0"):
        validate_node(
            Node(
                "QuantizeLinear",
                (input_value, scale),
                (Value("output", uint8, (2,)),),
                {"block_size": 4},
                name="quantize",
            )
        )

    with pytest.raises(GraphValidationError, match="quantize.*output.*int32"):
        validate_node(
            Node(
                "QuantizeLinear",
                (input_value, scale),
                (Value("output", int32, (2,)),),
                name="quantize",
            )
        )


def test_quantize_linear_without_zero_point_defaults_to_uint8() -> None:
    validate_node(
        Node(
            "QuantizeLinear",
            (
                Value("input", float32, (2,)),
                Value("scale", float32, ()),
            ),
            (Value("output", uint8, (2,)),),
            name="quantize",
        )
    )


def test_graph_rejects_nodes_out_of_topological_order_with_both_names() -> None:
    input_value = Value("input", float32, (2,))
    hidden = Value("hidden", float32, (2,))
    output = Value("output", float32, (2,))

    with pytest.raises(
        GraphValidationError,
        match="consumer.*hidden.*producer.*not topologically ordered",
    ):
        Graph(
            inputs=(input_value,),
            nodes=(
                Node("Relu", (hidden,), (output,), name="consumer"),
                Node("Relu", (input_value,), (hidden,), name="producer"),
            ),
            outputs=(output,),
        )


def test_graph_rejects_cycles() -> None:
    first = Value("first", float32, (2,))
    second = Value("second", float32, (2,))

    with pytest.raises(GraphValidationError, match="cycle_a.*cycle_b.*topologically"):
        Graph(
            inputs=(),
            nodes=(
                Node("Relu", (second,), (first,), name="cycle_a"),
                Node("Relu", (first,), (second,), name="cycle_b"),
            ),
            outputs=(second,),
        )


def test_graph_rejects_duplicate_producers_and_names_the_node() -> None:
    input_value = Value("value", float32, (2,))

    with pytest.raises(
        GraphValidationError,
        match="overwrite.*value.*already has producer.*graph input",
    ):
        Graph(
            inputs=(input_value,),
            nodes=(Node("Identity", (input_value,), (input_value,), name="overwrite"),),
            outputs=(input_value,),
        )


def test_graph_rejects_unknown_inputs_and_names_the_node() -> None:
    unknown = Value("unknown", float32, (2,))
    output = Value("output", float32, (2,))

    with pytest.raises(
        GraphValidationError,
        match="consumer.*unknown.*has no producer",
    ):
        Graph(
            inputs=(),
            nodes=(Node("Relu", (unknown,), (output,), name="consumer"),),
            outputs=(output,),
        )


def test_graph_rejects_inconsistent_references() -> None:
    produced = Value("input", float32, (2,))
    inconsistent = Value("input", float32, (3,))
    output = Value("output", float32, (3,))

    with pytest.raises(
        GraphValidationError,
        match=r"consumer.*input.*shape \(3,\).*graph input.*shape \(2,\)",
    ):
        Graph(
            inputs=(produced,),
            nodes=(Node("Identity", (inconsistent,), (output,), name="consumer"),),
            outputs=(output,),
        )


def test_graph_rejects_unproduced_outputs() -> None:
    with pytest.raises(GraphValidationError, match="result.*has no producer"):
        Graph(
            inputs=(),
            nodes=(),
            outputs=(Value("result", bool_dtype, ()),),
        )
