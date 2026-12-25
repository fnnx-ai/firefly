from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pytest
from onnx.reference import ReferenceEvaluator

from firefly import float32, int64, normalize_dtype
from firefly.ir import (
    OPERATOR_REGISTRY,
    OPSET_VERSION,
    PROFILE_OPERATORS,
    Array,
    AttributeValue,
    Graph,
    GraphValidationError,
    Initializer,
    MissingInferenceDataError,
    Node,
    ShapeInferenceError,
    Value,
    infer_outputs,
)
from firefly.onnx import to_model_proto
from onnx import helper, numpy_helper
from tests.control_cases import control_cases


@dataclass(frozen=True, slots=True)
class OperatorCase:
    inputs: tuple[Array | None, ...]
    attributes: Mapping[str, AttributeValue] = field(default_factory=dict)
    output_count: int = 1


def _array(
    values: object,
    dtype: type[np.generic],
) -> Array:
    return np.asarray(values, dtype=dtype)


def _values(shape: tuple[int, ...]) -> Array:
    size = int(np.prod(shape))
    return np.linspace(-0.75, 0.75, size, dtype=np.float32).reshape(shape)


def _operator_cases() -> dict[str, OperatorCase]:
    unary = _array([-0.75, 0.25, 1.25], np.float32)
    positive = _array([0.25, 1.0, 2.0], np.float32)
    return {
        **{name: OperatorCase(*case) for name, case in control_cases().items()},
        "Floor": OperatorCase((unary,)),
        "Round": OperatorCase((unary,)),
        "GridSample": OperatorCase((_values((1, 2, 4, 5)), _values((1, 2, 3, 2)))),
        "Resize": OperatorCase(
            (_values((1, 2, 4, 5)), None, None, _array([1, 2, 3, 6], np.int64)),
            {"mode": "linear"},
        ),
        "Gelu": OperatorCase((unary,)),
        "Swish": OperatorCase((unary,)),
        "RMSNormalization": OperatorCase((_values((2, 3, 4)), _values((4,)))),
        "GroupNormalization": OperatorCase(
            (_values((2, 4, 3)), _values((4,)), _values((4,))),
            {"num_groups": 2},
        ),
        "RotaryEmbedding": OperatorCase(
            (_values((1, 2, 3, 4)), _values((1, 3, 2)), _values((1, 3, 2))),
        ),
        "Attention": OperatorCase(
            (_values((1, 2, 3, 4)), _values((1, 2, 3, 4)), _values((1, 2, 3, 4))),
        ),
        "Abs": OperatorCase((unary,)),
        "Add": OperatorCase(
            (
                _values((2, 1)),
                _values((1, 3)),
            )
        ),
        "Cast": OperatorCase((unary,), {"to": 7}),
        "Clip": OperatorCase(
            (
                unary,
                _array(-0.5, np.float32),
                _array(0.5, np.float32),
            )
        ),
        "Cos": OperatorCase((unary,)),
        "Div": OperatorCase((unary, positive)),
        "Erf": OperatorCase((unary,)),
        "Exp": OperatorCase((unary,)),
        "Identity": OperatorCase((unary,)),
        "LeakyRelu": OperatorCase((unary,), {"alpha": 0.2}),
        "Log": OperatorCase((positive,)),
        "Mul": OperatorCase((unary, positive)),
        "Neg": OperatorCase((unary,)),
        "Pow": OperatorCase((positive, _array([1.0, 2.0, 3.0], np.float32))),
        "Reciprocal": OperatorCase((positive,)),
        "Relu": OperatorCase((unary,)),
        "Sigmoid": OperatorCase((unary,)),
        "Sign": OperatorCase((unary,)),
        "Sin": OperatorCase((unary,)),
        "Sqrt": OperatorCase((positive,)),
        "Sub": OperatorCase((unary, positive)),
        "Tanh": OperatorCase((unary,)),
        "Where": OperatorCase(
            (
                _array([[True], [False]], np.bool_),
                _values((1, 3)),
                _array(0.0, np.float32),
            )
        ),
        "Einsum": OperatorCase(
            (_values((2, 3)), _values((3, 4))), {"equation": "ab,bc->ac"}
        ),
        "MatMul": OperatorCase((_values((2, 3)), _values((3, 4)))),
        "Gemm": OperatorCase(
            (
                _values((2, 3)),
                _values((4, 3)),
                _values((4,)),
            ),
            {"transB": 1},
        ),
        "Conv": OperatorCase(
            (
                _values((1, 2, 5, 6)),
                _values((4, 1, 3, 2)),
                _values((4,)),
            ),
            {
                "group": 2,
                "pads": (1, 0, 1, 0),
                "strides": (2, 1),
            },
        ),
        "ConvTranspose": OperatorCase(
            (
                _values((1, 2, 3, 4)),
                _values((2, 3, 2, 3)),
                _values((3,)),
            ),
            {
                "output_padding": (1, 0),
                "pads": (0, 1, 0, 1),
                "strides": (2, 1),
            },
        ),
        "AveragePool": OperatorCase(
            (_values((1, 1, 5, 6)),),
            {
                "ceil_mode": 1,
                "kernel_shape": (2, 3),
                "pads": (0, 1, 1, 0),
                "strides": (2, 2),
            },
        ),
        "GlobalAveragePool": OperatorCase((_values((1, 2, 3, 4)),)),
        "MaxPool": OperatorCase(
            (_values((1, 1, 5, 6)),),
            {
                "dilations": (1, 2),
                "kernel_shape": (2, 2),
                "pads": (1, 0, 0, 1),
                "strides": (2, 1),
            },
            2,
        ),
        "MaxUnpool": OperatorCase(
            (
                _array([[[[5.0]]]], np.float32),
                _array([[[[0]]]], np.int64),
            ),
            {"kernel_shape": (2, 2), "strides": (2, 2)},
        ),
        "BatchNormalization": OperatorCase(
            (
                _values((2, 3, 2, 2)),
                _array([1.0, 0.5, 1.5], np.float32),
                _array([0.0, 0.1, -0.1], np.float32),
                _array([0.0, 0.25, -0.25], np.float32),
                _array([1.0, 1.5, 0.75], np.float32),
            ),
            {"training_mode": 1},
            3,
        ),
        "Dropout": OperatorCase(
            (
                _values((2, 3)),
                _array(0.25, np.float32),
                _array(False, np.bool_),
            ),
            output_count=2,
        ),
        "LayerNormalization": OperatorCase(
            (
                _values((2, 3, 4)),
                _array([1.0, 0.5, 1.5, 2.0], np.float32),
                _array([0.0, 0.1, -0.1, 0.2], np.float32),
            ),
            output_count=3,
        ),
        "LogSoftmax": OperatorCase((_values((2, 3, 4)),), {"axis": 1}),
        "Softmax": OperatorCase((_values((2, 3, 4)),), {"axis": 1}),
        "SoftmaxCrossEntropyLoss": OperatorCase(
            (
                _values((2, 3, 2)),
                _array([[0, 2], [1, 0]], np.int64),
            ),
            {"reduction": "none"},
            2,
        ),
        "ReduceLogSumExp": OperatorCase(
            (_values((2, 3, 4)), _array([1], np.int64)),
            {"keepdims": 0},
        ),
        "ReduceMax": OperatorCase(
            (_values((2, 3, 4)), _array([0, 2], np.int64)),
        ),
        "ReduceMean": OperatorCase(
            (_values((2, 3, 4)), _array([1], np.int64)),
            {"keepdims": 0},
        ),
        "ReduceSum": OperatorCase(
            (_values((2, 3, 4)), _array([], np.int64)),
            {"noop_with_empty_axes": 1},
        ),
        "Concat": OperatorCase(
            (_values((2, 1)), _values((2, 2))),
            {"axis": 1},
        ),
        "Expand": OperatorCase((_values((3, 1)), _array([2, 3, 4], np.int64))),
        "Flatten": OperatorCase((_values((2, 3, 4)),), {"axis": -1}),
        "Gather": OperatorCase(
            (
                _values((2, 3, 4)),
                _array([[0, 2], [1, 0]], np.int64),
            ),
            {"axis": 1},
        ),
        "GatherElements": OperatorCase(
            (
                _values((2, 3)),
                _array([[0, 2], [1, 0]], np.int64),
            ),
            {"axis": 1},
        ),
        "GatherND": OperatorCase(
            (
                _values((2, 2, 3)),
                _array([[1], [0]], np.int64),
            ),
            {"batch_dims": 1},
        ),
        "Pad": OperatorCase(
            (
                _values((2, 3)),
                _array([1, 0, 0, 2], np.int64),
            )
        ),
        "Reshape": OperatorCase(
            (
                _values((2, 3, 4)),
                _array([0, -1], np.int64),
            )
        ),
        "ScatterElements": OperatorCase(
            (
                _values((2, 3)),
                _array([[0, 2], [1, 0]], np.int64),
                _values((2, 2)),
            ),
            {"axis": 1, "reduction": "add"},
        ),
        "ScatterND": OperatorCase(
            (
                _values((4, 3)),
                _array([[0], [2]], np.int64),
                _values((2, 3)),
            ),
            {"reduction": "add"},
        ),
        "Shape": OperatorCase((_values((2, 3, 4)),), {"start": -2, "end": 3}),
        "Size": OperatorCase((_values((2, 3, 4)),)),
        "Slice": OperatorCase(
            (
                _values((3, 4, 5)),
                _array([0, 0], np.int64),
                _array([3, 4], np.int64),
                _array([0, 1], np.int64),
                _array([2, 2], np.int64),
            )
        ),
        "Split": OperatorCase(
            (_values((2, 7)),),
            {"axis": 1, "num_outputs": 3},
            3,
        ),
        "Squeeze": OperatorCase(
            (
                _values((1, 2, 1, 3)),
                _array([0, 2], np.int64),
            )
        ),
        "Transpose": OperatorCase(
            (_values((2, 3, 4)),),
            {"perm": (2, 0, 1)},
        ),
        "Unsqueeze": OperatorCase(
            (
                _values((2, 3)),
                _array([0, -1], np.int64),
            )
        ),
        "And": OperatorCase(
            (
                _array([[True], [False]], np.bool_),
                _array([[True, False, True]], np.bool_),
            )
        ),
        "ConstantOfShape": OperatorCase(
            (_array([2, 3], np.int64),),
            {"value": _array([7], np.int32)},
        ),
        "Equal": OperatorCase(
            (
                _values((2, 1)),
                _values((1, 3)),
            )
        ),
        "Greater": OperatorCase(
            (
                _values((2, 1)),
                _values((1, 3)),
            )
        ),
        "Less": OperatorCase(
            (
                _values((2, 1)),
                _values((1, 3)),
            )
        ),
        "Not": OperatorCase((_array([True, False], np.bool_),)),
        "OneHot": OperatorCase(
            (
                _array([[0, 1], [2, 1]], np.int64),
                _array(3, np.int64),
                _array([0.0, 1.0], np.float32),
            ),
            {"axis": 1},
        ),
        "TopK": OperatorCase(
            (
                _values((2, 4)),
                _array([2], np.int64),
            ),
            {"axis": 1},
            2,
        ),
        "CumSum": OperatorCase(
            (
                _values((2, 3)),
                _array(1, np.int64),
            ),
            {"exclusive": 1},
        ),
        "QuantizeLinear": OperatorCase(
            (
                _values((2, 3)),
                _array([0.1, 0.2, 0.3], np.float32),
                _array([0, 1, -1], np.int8),
            ),
            {"axis": 1},
        ),
        "DequantizeLinear": OperatorCase(
            (
                _array([[1, 2, 3], [4, 5, 6]], np.int8),
                _array([0.1, 0.2, 0.3], np.float32),
                _array([0, 1, -1], np.int8),
            ),
            {"axis": 1},
        ),
        "DynamicQuantizeLinear": OperatorCase((_values((2, 3)),), output_count=3),
        "MatMulInteger": OperatorCase(
            (
                _array([[1, 2, 3], [4, 5, 6]], np.uint8),
                _array([[1, -1], [2, 0], [3, 1]], np.int8),
                _array(1, np.uint8),
                _array(0, np.int8),
            )
        ),
        "QLinearMatMul": OperatorCase(
            (
                _array([[1, 2, 3], [4, 5, 6]], np.uint8),
                _array(0.1, np.float32),
                _array(1, np.uint8),
                _array([[1, -1], [2, 0], [3, 1]], np.int8),
                _array(0.2, np.float32),
                _array(0, np.int8),
                _array(0.3, np.float32),
                _array(2, np.uint8),
            )
        ),
        "QLinearConv": OperatorCase(
            (
                _array(np.arange(32).reshape(1, 2, 4, 4), np.uint8),
                _array(0.1, np.float32),
                _array(1, np.uint8),
                _array(np.arange(24).reshape(3, 2, 2, 2) - 12, np.int8),
                _array(0.2, np.float32),
                _array(0, np.int8),
                _array(0.3, np.float32),
                _array(2, np.uint8),
                _array([0, 1, -1], np.int32),
            ),
            {"strides": (2, 1)},
        ),
    }


_CASES = _operator_cases()


def test_oracle_cases_cover_every_profile_operator() -> None:
    assert set(_CASES) == set(PROFILE_OPERATORS)
    assert all(
        operator.inference_rule is not None for operator in OPERATOR_REGISTRY.values()
    )


@pytest.mark.parametrize("op_type", PROFILE_OPERATORS)
def test_inferred_metadata_matches_reference_outputs(op_type: str) -> None:
    case = _CASES[op_type]
    inference_inputs = tuple(
        None if value is None else Initializer.from_array(f"input_{index}", value)
        for index, value in enumerate(case.inputs)
    )

    inferred = infer_outputs(
        op_type,
        inference_inputs,
        case.attributes,
        output_count=case.output_count,
    )
    observed = _reference_outputs(op_type, case)

    assert len(inferred) == len(observed)
    for spec, output in zip(inferred, observed, strict=True):
        assert spec.shape == output.shape
        assert spec.dtype is normalize_dtype(output.dtype)


def test_inference_rejects_incompatible_broadcast_shapes() -> None:
    with pytest.raises(ShapeInferenceError, match="Add.*not broadcastable"):
        infer_outputs(
            "Add",
            (
                Value("left", float32, (2, 3)),
                Value("right", float32, (4,)),
            ),
        )


def test_valid_auto_pad_pooling_matches_reference_output_metadata() -> None:
    input_value = _values((1, 1, 5))
    case = OperatorCase(
        (input_value,),
        {
            "auto_pad": "VALID",
            "ceil_mode": 1,
            "kernel_shape": (2,),
            "strides": (2,),
        },
    )

    inferred = infer_outputs(
        "MaxPool",
        (Initializer.from_array("input", input_value),),
        case.attributes,
    )
    observed = _reference_outputs("MaxPool", case)

    assert inferred[0].shape == observed[0].shape
    assert inferred[0].dtype is normalize_dtype(observed[0].dtype)


def test_conv_transpose_validates_output_padding_with_explicit_shape() -> None:
    with pytest.raises(
        ShapeInferenceError,
        match="output_padding.*smaller than stride or dilation",
    ):
        infer_outputs(
            "ConvTranspose",
            (
                Value("input", float32, (1, 1, 2)),
                Value("weight", float32, (1, 1, 3)),
            ),
            {
                "output_padding": (2,),
                "output_shape": (4,),
                "strides": (2,),
            },
        )


def test_conv_transpose_rejects_output_shape_requiring_negative_padding() -> None:
    with pytest.raises(
        ShapeInferenceError,
        match="output_shape.*negative padding",
    ):
        infer_outputs(
            "ConvTranspose",
            (
                Value("input", float32, (1, 1, 2)),
                Value("weight", float32, (1, 1, 3)),
            ),
            {
                "output_shape": (6,),
                "strides": (2,),
            },
        )


@pytest.mark.parametrize(
    ("op_type", "case", "message"),
    [
        pytest.param(
            "MatMulInteger",
            OperatorCase(
                (
                    _array([[1, 2, 3], [4, 5, 6]], np.uint8),
                    _array([[1, -1], [2, 0], [3, 1]], np.int8),
                    _array([1, 2, 3], np.uint8),
                )
            ),
            "a_zero_point.*scalar or have shape",
            id="matmul-integer-row-zero-points",
        ),
        pytest.param(
            "QLinearMatMul",
            OperatorCase(
                (
                    _array([[1, 2, 3], [4, 5, 6]], np.uint8),
                    _array([0.1, 0.2], np.float32),
                    _array(1, np.uint8),
                    _array([[1, -1], [2, 0], [3, 1]], np.int8),
                    _array(0.2, np.float32),
                    _array(0, np.int8),
                    _array(0.3, np.float32),
                    _array(2, np.uint8),
                )
            ),
            "a_scale.*a_zero_point.*equal shapes",
            id="qlinear-matmul-scale-zero-point-pair",
        ),
        pytest.param(
            "QLinearConv",
            OperatorCase(
                (
                    _array(np.arange(16).reshape(1, 1, 4, 4), np.uint8),
                    _array(0.1, np.float32),
                    _array(1, np.uint8),
                    _array(np.arange(27).reshape(3, 1, 3, 3), np.int8),
                    _array([0.2, 0.3], np.float32),
                    _array([0, 1], np.int8),
                    _array(0.3, np.float32),
                    _array(2, np.uint8),
                )
            ),
            "w_scale.*w_zero_point.*scalar or have shape",
            id="qlinear-conv-channel-parameters",
        ),
    ],
)
def test_quantized_inference_rejects_invalid_parameter_shapes(
    op_type: str,
    case: OperatorCase,
    message: str,
) -> None:
    inputs = tuple(
        None if value is None else Initializer.from_array(f"input_{index}", value)
        for index, value in enumerate(case.inputs)
    )

    with pytest.raises(ShapeInferenceError, match=message):
        infer_outputs(op_type, inputs, case.attributes)


def test_concrete_shape_input_must_be_known() -> None:
    with pytest.raises(
        MissingInferenceDataError,
        match="Reshape.*constant input 'shape'",
    ):
        infer_outputs(
            "Reshape",
            (
                Value("data", float32, (2, 3)),
                Value("shape", int64, (2,)),
            ),
        )


def test_graph_validation_rejects_output_metadata_that_inference_disproves() -> None:
    left = Value("left", float32, (2, 1))
    right = Value("right", float32, (1, 3))
    wrong = Value("wrong", float32, (2, 1))

    with pytest.raises(
        GraphValidationError,
        match=r"broadcast.*wrong.*shape \(2, 1\).*shape \(2, 3\)",
    ):
        Graph(
            inputs=(left, right),
            outputs=(wrong,),
            nodes=(Node("Add", (left, right), (wrong,), name="broadcast"),),
        )


def test_graph_validation_uses_initializer_values_for_shape_inference() -> None:
    data = Value("data", float32, (2, 3))
    shape = Initializer.from_array("shape", _array([3, 2], np.int64))
    wrong = Value("wrong", float32, (6,))

    with pytest.raises(
        GraphValidationError,
        match=r"reshape.*wrong.*shape \(6,\).*shape \(3, 2\)",
    ):
        Graph(
            inputs=(data,),
            initializers=(shape,),
            outputs=(wrong,),
            nodes=(Node("Reshape", (data, shape.value), (wrong,), name="reshape"),),
        )


def _reference_outputs(op_type: str, case: OperatorCase) -> tuple[Array, ...]:
    input_names = tuple(
        "" if value is None else f"input_{index}"
        for index, value in enumerate(case.inputs)
    )
    output_names = tuple(f"output_{index}" for index in range(case.output_count))
    attributes = {
        name: to_model_proto(value).graph
        if isinstance(value, Graph)
        else numpy_helper.from_array(value)
        if isinstance(value, np.ndarray)
        else value
        for name, value in case.attributes.items()
    }
    node = helper.make_node(
        op_type,
        input_names,
        output_names,
        **cast(dict[str, Any], attributes),
    )
    graph_inputs = [
        helper.make_tensor_value_info(
            name,
            helper.np_dtype_to_tensor_dtype(value.dtype),
            value.shape,
        )
        for name, value in zip(input_names, case.inputs, strict=True)
        if name and value is not None
    ]
    graph_outputs = [helper.make_empty_tensor_value_info(name) for name in output_names]
    graph = helper.make_graph(
        (node,),
        f"{op_type}_inference_oracle",
        graph_inputs,
        graph_outputs,
    )
    model = helper.make_model(
        graph,
        opset_imports=(helper.make_opsetid("", OPSET_VERSION),),
        ir_version=10,
    )
    feeds = {
        name: value
        for name, value in zip(input_names, case.inputs, strict=True)
        if name and value is not None
    }
    return tuple(
        np.asarray(output) for output in ReferenceEvaluator(model).run(None, feeds)
    )


def test_inference_cache_distinguishes_attributes_dtypes_and_output_count() -> None:
    data = Value("image", float32, (2, 4, 8, 10))
    attrs = {"kernel_shape": (2, 2), "strides": (2, 2)}
    pooled = infer_outputs("MaxPool", (data,), attrs)
    assert pooled[0].shape == (2, 4, 4, 5)
    assert len(pooled) == 1
    expanded = infer_outputs("MaxPool", (data,), attrs, output_count=2)
    assert expanded[0] == pooled[0]
    assert expanded[1].dtype == int64
    attrs["strides"] = (1, 2)
    assert infer_outputs("MaxPool", (data,), attrs)[0].shape == (2, 4, 7, 5)

    for dtype in (float32, int64):
        x = Value("x", dtype, (2, 3))
        assert infer_outputs("Transpose", (x,), {"perm": (1, 0)})[0].dtype is dtype
        with pytest.raises(ShapeInferenceError, match="perm"):
            infer_outputs("Transpose", (x,), {"perm": (1.0, 0.0)})
    with pytest.raises(ShapeInferenceError, match="perm"):
        infer_outputs("Transpose", (data,), {"perm": (1, 0)})


def test_inference_rereads_shape_constants_after_mutation() -> None:
    x = Value("x", float32, (2, 3))
    shape = Initializer.from_array("new_shape", np.asarray([3, 2], dtype=np.int64))
    assert infer_outputs("Reshape", (x, shape))[0].shape == (3, 2)
    shape.data[:] = [1, 6]
    assert infer_outputs("Reshape", (x, shape))[0].shape == (1, 6)
    shape.data[:] = [2, 2]
    with pytest.raises(ShapeInferenceError):
        infer_outputs("Reshape", (x, shape))
