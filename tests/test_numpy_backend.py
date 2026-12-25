from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pytest
from onnx.reference import ReferenceEvaluator

from firefly import DType, float32, normalize_dtype
from firefly.backends import (
    Backend,
    BackendCapabilityError,
    BackendExecutionError,
    NumpyBackend,
)
from firefly.ir import (
    OPERATOR_REGISTRY,
    OPSET_VERSION,
    PROFILE_OPERATORS,
    Array,
    AttributeValue,
    Graph,
    Initializer,
    Node,
    Value,
)
from firefly.onnx import to_model_proto
from onnx import helper, numpy_helper
from tests.control_cases import control_cases


@dataclass(frozen=True, slots=True)
class KernelCase:
    inputs: tuple[Array | None, ...]
    attributes: Mapping[str, AttributeValue] = field(default_factory=dict)
    output_count: int = 1


def _array(values: object, dtype: type[np.generic]) -> Array:
    return np.asarray(values, dtype=dtype)


def _values(shape: tuple[int, ...]) -> Array:
    size = int(np.prod(shape))
    return np.linspace(-0.75, 0.75, size, dtype=np.float32).reshape(shape)


def _kernel_cases() -> dict[str, KernelCase]:
    unary = _array([-0.75, -0.0, 1.25], np.float32)
    positive = _array([0.25, 1.0, 2.0], np.float32)
    return {
        **{name: KernelCase(*case) for name, case in control_cases().items()},
        "Floor": KernelCase((unary,)),
        "Round": KernelCase((unary,)),
        "GridSample": KernelCase((_values((1, 2, 4, 5)), _values((1, 2, 3, 2)))),
        "Resize": KernelCase(
            (_values((1, 2, 4, 5)), None, None, _array([1, 2, 3, 6], np.int64)),
            {"mode": "linear"},
        ),
        "Gelu": KernelCase((unary,)),
        "Swish": KernelCase((unary,)),
        "RMSNormalization": KernelCase((_values((2, 3, 4)), _values((4,)))),
        "GroupNormalization": KernelCase(
            (_values((3, 4, 2)).T, _values((4,)), _values((4,))),
            {"num_groups": 2},
        ),
        "RotaryEmbedding": KernelCase(
            (_values((1, 2, 3, 4)), _values((1, 3, 2)), _values((1, 3, 2))),
        ),
        "Attention": KernelCase(
            (_values((1, 2, 3, 4)), _values((1, 2, 3, 4)), _values((1, 2, 3, 4))),
        ),
        "Abs": KernelCase((unary,)),
        "Add": KernelCase((_values((2, 1)), _values((1, 3)))),
        "Cast": KernelCase((unary,), {"to": 7}),
        "Clip": KernelCase(
            (unary, None, _array(0.5, np.float32)),
        ),
        "Cos": KernelCase((unary,)),
        "Div": KernelCase(
            (
                _array([-7, -7, 7, 7], np.int64),
                _array([3, -3, 3, -3], np.int64),
            )
        ),
        "Erf": KernelCase((unary,)),
        "Exp": KernelCase((unary,)),
        "Identity": KernelCase((unary,)),
        "LeakyRelu": KernelCase((unary,), {"alpha": 0.2}),
        "Log": KernelCase((positive,)),
        "Mul": KernelCase((unary, positive)),
        "Neg": KernelCase((unary,)),
        "Pow": KernelCase((positive, _array([1, 2, 3], np.int64))),
        "Reciprocal": KernelCase((positive,)),
        "Relu": KernelCase((unary,)),
        "Sigmoid": KernelCase((unary,)),
        "Sign": KernelCase((unary,)),
        "Sin": KernelCase((unary,)),
        "Sqrt": KernelCase((positive,)),
        "Sub": KernelCase((unary, positive)),
        "Tanh": KernelCase((unary,)),
        "Where": KernelCase(
            (
                _array([[True], [False]], np.bool_),
                _values((1, 3)),
                _array(0.0, np.float32),
            )
        ),
        "Einsum": KernelCase(
            (_values((2, 3)), _values((3, 4))), {"equation": "ab,bc->ac"}
        ),
        "MatMul": KernelCase((_values((2, 3)), _values((3, 4)))),
        "Gemm": KernelCase(
            (
                _values((2, 3)),
                _values((4, 3)),
                _values((4,)),
            ),
            {"alpha": 0.5, "beta": 0.25, "transB": 1},
        ),
        "Conv": KernelCase(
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
        "ConvTranspose": KernelCase(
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
        "AveragePool": KernelCase(
            (_values((1, 1, 5, 6)),),
            {
                "ceil_mode": 1,
                "kernel_shape": (2, 3),
                "pads": (0, 1, 1, 0),
                "strides": (2, 2),
            },
        ),
        "GlobalAveragePool": KernelCase((_values((1, 2, 3, 4)),)),
        "MaxPool": KernelCase(
            (_values((1, 1, 5, 6)),),
            {
                "dilations": (1, 2),
                "kernel_shape": (2, 2),
                "pads": (1, 0, 0, 1),
                "strides": (2, 1),
            },
            2,
        ),
        "MaxUnpool": KernelCase(
            (
                _array([[[[5.0]]]], np.float32),
                _array([[[[0]]]], np.int64),
            ),
            {"kernel_shape": (2, 2), "strides": (2, 2)},
        ),
        "BatchNormalization": KernelCase(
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
        "Dropout": KernelCase(
            (
                _values((2, 3)),
                _array(0.25, np.float32),
                _array(False, np.bool_),
            ),
            output_count=2,
        ),
        "LayerNormalization": KernelCase(
            (
                _values((2, 3, 4)),
                _array([1.0, 0.5, 1.5, 2.0], np.float32),
                _array([0.0, 0.1, -0.1, 0.2], np.float32),
            ),
            output_count=3,
        ),
        "LogSoftmax": KernelCase((_values((2, 3, 4)),), {"axis": 1}),
        "Softmax": KernelCase((_values((2, 3, 4)),), {"axis": 1}),
        "SoftmaxCrossEntropyLoss": KernelCase(
            (
                _values((2, 3, 2)),
                _array([[0, 2], [1, 0]], np.int64),
            ),
            {"reduction": "none"},
            2,
        ),
        "ReduceLogSumExp": KernelCase(
            (_values((2, 3, 4)), _array([1], np.int64)),
            {"keepdims": 0},
        ),
        "ReduceMax": KernelCase((_values((2, 3, 4)),)),
        "ReduceMean": KernelCase(
            (_values((2, 3, 4)), _array([-1], np.int64)),
        ),
        "ReduceSum": KernelCase(
            (_values((2, 3, 4)), _array([], np.int64)),
            {"noop_with_empty_axes": 1},
        ),
        "Concat": KernelCase(
            (_values((2, 1)), _values((2, 2))),
            {"axis": -1},
        ),
        "Expand": KernelCase(
            (_values((3, 1)), _array([2, 1, 4], np.int64)),
        ),
        "Flatten": KernelCase((_values((2, 3, 4)),), {"axis": -1}),
        "Gather": KernelCase(
            (
                _values((2, 3, 4)),
                _array([[0, 2], [1, 0]], np.int64),
            ),
            {"axis": 1},
        ),
        "GatherElements": KernelCase(
            (
                _values((2, 3)),
                _array([[0, 2], [1, 0]], np.int64),
            ),
            {"axis": 1},
        ),
        "GatherND": KernelCase(
            (
                _values((2, 2, 3)),
                _array([[1], [0]], np.int64),
            ),
            {"batch_dims": 1},
        ),
        "Pad": KernelCase(
            (
                _values((2, 3)),
                _array([1, 2], np.int64),
                None,
                _array([0], np.int64),
            ),
            {"mode": "edge"},
        ),
        "Reshape": KernelCase(
            (_values((2, 3, 4)), _array([0, -1], np.int64)),
        ),
        "ScatterElements": KernelCase(
            (
                _values((2, 3)),
                _array([[0, 2], [1, 0]], np.int64),
                _values((2, 2)),
            ),
            {"axis": 1, "reduction": "add"},
        ),
        "ScatterND": KernelCase(
            (
                _values((4, 3)),
                _array([[0], [2]], np.int64),
                _values((2, 3)),
            ),
            {"reduction": "add"},
        ),
        "Shape": KernelCase((_values((2, 3, 4)),), {"start": -2, "end": 3}),
        "Size": KernelCase((_values((2, 3, 4)),)),
        "Slice": KernelCase(
            (
                _values((3, 4, 2)),
                _array([2, 3], np.int64),
                _array([-4, -5], np.int64),
                _array([0, 1], np.int64),
                _array([-1, -1], np.int64),
            )
        ),
        "Split": KernelCase(
            (_values((2, 7)),),
            {"axis": 1, "num_outputs": 3},
            3,
        ),
        "Squeeze": KernelCase(
            (
                _values((1, 2, 1, 3)),
                _array([0, -2], np.int64),
            )
        ),
        "Transpose": KernelCase((_values((2, 3, 4)),)),
        "Unsqueeze": KernelCase(
            (
                _values((2, 3)),
                _array([0, -1], np.int64),
            )
        ),
        "And": KernelCase(
            (
                _array([[True], [False]], np.bool_),
                _array([[True, False, True]], np.bool_),
            )
        ),
        "ConstantOfShape": KernelCase((_array([2, 3], np.int64),)),
        "Equal": KernelCase((_values((2, 1)), _values((1, 3)))),
        "Greater": KernelCase((_values((2, 1)), _values((1, 3)))),
        "Less": KernelCase((_values((2, 1)), _values((1, 3)))),
        "Not": KernelCase((_array([True, False], np.bool_),)),
        "OneHot": KernelCase(
            (
                _array([[-1, 0], [2, 1]], np.int64),
                _array(3, np.int64),
                _array([-0.5, 1.5], np.float32),
            ),
            {"axis": 1},
        ),
        "TopK": KernelCase(
            (
                _values((2, 4)),
                _array([2], np.int64),
            ),
            {"axis": 1},
            2,
        ),
        "CumSum": KernelCase(
            (
                _values((2, 3)),
                _array(1, np.int64),
            ),
            {"exclusive": 1},
        ),
        "QuantizeLinear": KernelCase(
            (
                _values((2, 3)),
                _array([0.1, 0.2, 0.3], np.float32),
                _array([0, 1, -1], np.int8),
            ),
            {"axis": 1},
        ),
        "DequantizeLinear": KernelCase(
            (
                _array([[1, 2, 3], [4, 5, 6]], np.int8),
                _array([0.1, 0.2, 0.3], np.float32),
                _array([0, 1, -1], np.int8),
            ),
            {"axis": 1},
        ),
        "DynamicQuantizeLinear": KernelCase((_values((2, 3)),), output_count=3),
        "MatMulInteger": KernelCase(
            (
                _array([[1, 2, 3], [4, 5, 6]], np.uint8),
                _array([[1, -1], [2, 0], [3, 1]], np.int8),
                _array(1, np.uint8),
                _array(0, np.int8),
            )
        ),
        "QLinearMatMul": KernelCase(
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
        "QLinearConv": KernelCase(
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


_CASES = _kernel_cases()
_QUANTIZED_OPERATORS = frozenset(
    (
        "QuantizeLinear",
        "DequantizeLinear",
        "DynamicQuantizeLinear",
        "MatMulInteger",
        "QLinearMatMul",
        "QLinearConv",
    )
)


def test_kernel_cases_cover_the_full_backend_profile() -> None:
    backend = NumpyBackend()
    backend_protocol: Backend[Array] = backend

    assert set(_CASES) == set(PROFILE_OPERATORS)
    assert backend_protocol.capabilities.operators == frozenset(PROFILE_OPERATORS)
    assert backend.capabilities.dtypes == frozenset(DType)
    assert backend.capabilities.devices == frozenset(("cpu",))
    for name, operator in OPERATOR_REGISTRY.items():
        assert operator.reference_kernel is not None, name


@pytest.mark.parametrize("op_type", tuple(_CASES))
def test_numpy_kernel_matches_onnx_reference(op_type: str) -> None:
    _assert_numpy_matches_reference(op_type, _CASES[op_type])


@pytest.mark.parametrize(
    ("op_type", "case"),
    [
        pytest.param(
            "Clip",
            KernelCase((_array([-1.0, 0.0, 1.0], np.float32),)),
            id="clip-without-bounds",
        ),
        pytest.param(
            "Gemm",
            KernelCase(
                (
                    _values((2, 3)),
                    _values((3, 4)),
                    np.full((4,), np.nan, dtype=np.float32),
                ),
                {"beta": 0.0},
            ),
            id="gemm-zero-beta",
        ),
        pytest.param(
            "AveragePool",
            KernelCase(
                (_values((1, 1, 3)),),
                {
                    "ceil_mode": 1,
                    "count_include_pad": 1,
                    "kernel_shape": (2,),
                    "pads": (1, 0),
                    "strides": (2,),
                },
            ),
            id="average-pool-padding-and-ceil",
        ),
        pytest.param(
            "BatchNormalization",
            KernelCase(
                (
                    _values((4,)),
                    _array([1.5], np.float32),
                    _array([0.25], np.float32),
                    _array([0.5], np.float32),
                    _array([1.25], np.float32),
                ),
            ),
            id="batch-normalization-rank-one",
        ),
        pytest.param(
            "SoftmaxCrossEntropyLoss",
            KernelCase(
                (
                    _values((2, 3, 2)),
                    _array([[0, -1], [2, 1]], np.int64),
                    _array([0.5, 1.0, 2.0], np.float32),
                ),
                {"ignore_index": -1, "reduction": "mean"},
                2,
            ),
            id="cross-entropy-weighted-ignore-index",
        ),
        pytest.param(
            "TopK",
            KernelCase(
                (
                    _array([[2.0, 2.0, 1.0, 2.0]], np.float32),
                    _array([3], np.int64),
                ),
                output_count=2,
            ),
            id="top-k-stable-ties",
        ),
        pytest.param(
            "DynamicQuantizeLinear",
            KernelCase((_array([0.0, 0.0], np.float32),), output_count=3),
            id="dynamic-quantize-constant",
        ),
        pytest.param(
            "MatMulInteger",
            KernelCase(
                (
                    np.full((1, 33026), 255, dtype=np.uint8),
                    np.full((33026, 1), 255, dtype=np.uint8),
                ),
            ),
            id="matmul-integer-int32-overflow",
        ),
        pytest.param(
            "QLinearConv",
            KernelCase(
                (
                    np.full((1, 1, 33026), 255, dtype=np.uint8),
                    _array(1.0, np.float32),
                    _array(0, np.uint8),
                    np.full((1, 1, 33026), 255, dtype=np.uint8),
                    _array(1.0, np.float32),
                    _array(0, np.uint8),
                    _array(1.0, np.float32),
                    _array(0, np.uint8),
                ),
            ),
            id="qlinear-conv-int32-overflow",
        ),
    ],
)
def test_numpy_kernel_edge_case_matches_onnx_reference(
    op_type: str,
    case: KernelCase,
) -> None:
    _assert_numpy_matches_reference(op_type, case)


def _assert_numpy_matches_reference(op_type: str, case: KernelCase) -> None:
    expected = _reference_outputs(op_type, case)
    graph, feeds = _graph_for(op_type, case, expected)
    backend = NumpyBackend()

    executable = backend.compile(graph)
    actual = backend.execute(executable, feeds)

    assert len(actual) == len(expected)
    for observed, reference in zip(actual, expected, strict=True):
        if op_type in _QUANTIZED_OPERATORS:
            np.testing.assert_array_equal(observed, reference)
        elif reference.dtype.kind in "fc":
            np.testing.assert_allclose(
                observed,
                reference,
                rtol=1e-5,
                atol=1e-6,
                equal_nan=True,
            )
        else:
            np.testing.assert_array_equal(observed, reference)


def test_seeded_dropout_stream_advances_and_is_reproducible() -> None:
    case = KernelCase(
        (
            _values((16, 16)),
            _array(0.25, np.float32),
            _array(True, np.bool_),
        ),
        {"seed": 42},
        2,
    )
    expected = _reference_outputs("Dropout", case)
    graph, feeds = _graph_for("Dropout", case, expected)
    first_backend = NumpyBackend()
    first_executable = first_backend.compile(graph)
    second_backend = NumpyBackend()
    second_executable = second_backend.compile(graph)

    first_run = first_backend.execute(first_executable, feeds)
    second_run = first_backend.execute(first_executable, feeds)
    repeated_first = second_backend.execute(second_executable, feeds)
    repeated_second = second_backend.execute(second_executable, feeds)

    np.testing.assert_array_equal(first_run[0], expected[0])
    np.testing.assert_array_equal(first_run[1], expected[1])
    np.testing.assert_array_equal(first_run[0], repeated_first[0])
    np.testing.assert_array_equal(second_run[0], repeated_second[0])
    assert not np.array_equal(first_run[1], second_run[1])


@pytest.mark.parametrize(
    ("op_type", "case", "outputs", "message"),
    [
        pytest.param(
            "Dropout",
            KernelCase(
                (
                    _values((2, 3)),
                    _array(1.0, np.float32),
                    _array(True, np.bool_),
                ),
            ),
            (np.empty((2, 3), dtype=np.float32),),
            r"ratio must be in \[0, 1\)",
            id="dropout-ratio",
        ),
        pytest.param(
            "SoftmaxCrossEntropyLoss",
            KernelCase(
                (
                    _values((2, 3)),
                    _array([0, -1], np.int64),
                ),
            ),
            (np.empty((), dtype=np.float32),),
            "labels must name a class",
            id="cross-entropy-label",
        ),
    ],
)
def test_numpy_kernels_reject_invalid_runtime_values(
    op_type: str,
    case: KernelCase,
    outputs: tuple[Array, ...],
    message: str,
) -> None:
    graph, feeds = _graph_for(op_type, case, outputs)
    backend = NumpyBackend()
    executable = backend.compile(graph)

    with pytest.raises(BackendExecutionError, match=message):
        backend.execute(executable, feeds)


def test_conv_transpose_output_shape_uses_auto_generated_padding() -> None:
    value = _array([[[1.0, 2.0]]], np.float32)
    weight = _array([[[1.0, 2.0, 3.0]]], np.float32)
    expected = _reference_outputs(
        "ConvTranspose",
        KernelCase(
            (value, weight),
            {"pads": (1, 0), "strides": (2,)},
        ),
    )
    case = KernelCase(
        (value, weight),
        {
            "output_shape": (4,),
            "pads": (0, 0),
            "strides": (2,),
        },
    )
    graph, feeds = _graph_for("ConvTranspose", case, expected)
    backend = NumpyBackend()

    actual = backend.execute(backend.compile(graph), feeds)

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-6)


def test_matmul_integer_supports_batched_per_axis_zero_points() -> None:
    left = _array(
        [
            [[1, 2, 3], [4, 5, 6]],
            [[7, 8, 9], [10, 11, 12]],
        ],
        np.uint8,
    )
    right = _array(
        [
            [[1, -1], [2, 0], [3, 1]],
            [[-2, 1], [0, 2], [2, 3]],
        ],
        np.int8,
    )
    left_zero_point = _array(
        [
            [[1], [2]],
            [[3], [4]],
        ],
        np.uint8,
    )
    right_zero_point = _array(
        [
            [[0, 1]],
            [[-1, 2]],
        ],
        np.int8,
    )
    expected = np.empty((2, 2, 2), dtype=np.int32)
    for batch in range(2):
        for row in range(2):
            for column in range(2):
                output = _reference_outputs(
                    "MatMulInteger",
                    KernelCase(
                        (
                            left[batch, row : row + 1],
                            right[batch, :, column : column + 1],
                            left_zero_point[batch, row, 0],
                            right_zero_point[batch, 0, column],
                        )
                    ),
                )
                expected[batch, row, column] = output[0].item()
    case = KernelCase(
        (left, right, left_zero_point, right_zero_point),
    )
    graph, feeds = _graph_for("MatMulInteger", case, (expected,))
    backend = NumpyBackend()

    actual = backend.execute(backend.compile(graph), feeds)

    np.testing.assert_array_equal(actual[0], expected)


def test_qlinear_matmul_supports_per_row_and_per_column_quantization() -> None:
    left = _array([[1, 2, 3], [4, 5, 6]], np.uint8)
    left_scale = _array([0.1, 0.2], np.float32)
    left_zero_point = _array([1, 2], np.uint8)
    right = _array([[1, -1], [2, 0], [3, 1]], np.int8)
    right_scale = _array([0.3, 0.4], np.float32)
    right_zero_point = _array([0, 1], np.int8)
    output_scale = _array(0.25, np.float32)
    output_zero_point = _array(2, np.uint8)
    expected = np.empty((2, 2), dtype=np.uint8)
    for row in range(2):
        for column in range(2):
            output = _reference_outputs(
                "QLinearMatMul",
                KernelCase(
                    (
                        left[row : row + 1],
                        left_scale[row],
                        left_zero_point[row],
                        right[:, column : column + 1],
                        right_scale[column],
                        right_zero_point[column],
                        output_scale,
                        output_zero_point,
                    )
                ),
            )
            expected[row, column] = output[0].item()
    case = KernelCase(
        (
            left,
            left_scale,
            left_zero_point,
            right,
            right_scale,
            right_zero_point,
            output_scale,
            output_zero_point,
        ),
    )
    graph, feeds = _graph_for("QLinearMatMul", case, (expected,))
    backend = NumpyBackend()

    actual = backend.execute(backend.compile(graph), feeds)

    np.testing.assert_array_equal(actual[0], expected)


def test_compiled_graph_executes_initializers_and_multiple_nodes() -> None:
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
            ),
            Node("Relu", (hidden,), (output,), name="activation"),
        ),
        outputs=(output,),
    )
    data = _values((2, 3))
    expected = _reference_graph_outputs(graph, {"input": data})
    backend = NumpyBackend()

    actual = backend.execute(backend.compile(graph), {"input": data})

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-6)
    assert backend.compile_count == 1


def test_storage_and_cpu_transfer_own_their_arrays() -> None:
    backend = NumpyBackend()
    source = _values((2, 3))

    stored = backend.store(source)
    transferred = backend.transfer(stored, device="cpu")
    source[0, 0] = 99
    stored[0, 1] = 88

    assert stored[0, 0] != 99
    assert transferred[0, 1] != 88
    with pytest.raises(BackendCapabilityError, match="numpy.*cuda"):
        backend.transfer(stored, device="cuda")


@pytest.mark.parametrize(
    ("feeds", "message"),
    [
        ({}, "missing input 'input'"),
        (
            {
                "input": np.ones((2,), dtype=np.float32),
                "extra": np.ones((2,), dtype=np.float32),
            },
            "unexpected input 'extra'",
        ),
        ({"input": np.ones((3,), dtype=np.float32)}, r"shape \(3,\).*\(2,\)"),
        ({"input": np.ones((2,), dtype=np.float64)}, "float64.*float32"),
    ],
)
def test_execute_validates_runtime_inputs(
    feeds: Mapping[str, Array],
    message: str,
) -> None:
    value = Value("input", float32, (2,))
    graph = Graph(inputs=(value,), outputs=(value,), nodes=())
    backend = NumpyBackend()
    executable = backend.compile(graph)

    with pytest.raises(BackendExecutionError, match=message):
        backend.execute(executable, feeds)


def _graph_for(
    op_type: str,
    case: KernelCase,
    outputs: tuple[Array, ...],
) -> tuple[Graph, dict[str, Array]]:
    input_names = tuple(
        "" if value is None else f"input_{index}"
        for index, value in enumerate(case.inputs)
    )
    input_values = tuple(
        None
        if value is None
        else Value(name, normalize_dtype(value.dtype), value.shape)
        for name, value in zip(input_names, case.inputs, strict=True)
    )
    output_values = tuple(
        Value(f"output_{index}", normalize_dtype(value.dtype), value.shape)
        for index, value in enumerate(outputs)
    )
    node = Node(
        op_type,
        input_values,
        output_values,
        case.attributes,
        name=f"{op_type.lower()}_oracle",
    )
    graph = Graph(
        inputs=tuple(value for value in input_values if value is not None),
        outputs=output_values,
        nodes=(node,),
    )
    feeds = {
        name: value
        for name, value in zip(input_names, case.inputs, strict=True)
        if name and value is not None
    }
    return graph, feeds


def _reference_outputs(op_type: str, case: KernelCase) -> tuple[Array, ...]:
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
        f"{op_type}_kernel_oracle",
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
        np.asarray(output)
        for output in ReferenceEvaluator(model).run(None, dict(feeds))
    )


def _reference_graph_outputs(
    graph: Graph,
    feeds: Mapping[str, Array],
) -> tuple[Array, ...]:
    nodes = [
        helper.make_node(
            node.op_type,
            ["" if value is None else value.name for value in node.inputs],
            [value.name for value in node.outputs],
            name=node.name,
            **cast(
                dict[str, Any],
                {
                    name: numpy_helper.from_array(value)
                    if isinstance(value, np.ndarray)
                    else value
                    for name, value in node.attributes.items()
                },
            ),
        )
        for node in graph.nodes
    ]
    graph_proto = helper.make_graph(
        nodes,
        "numpy_backend_graph_oracle",
        [
            helper.make_tensor_value_info(
                value.name,
                helper.np_dtype_to_tensor_dtype(np.dtype(value.dtype.value)),
                value.shape,
            )
            for value in graph.inputs
        ],
        [
            helper.make_tensor_value_info(
                value.name,
                helper.np_dtype_to_tensor_dtype(np.dtype(value.dtype.value)),
                value.shape,
            )
            for value in graph.outputs
        ],
        [
            numpy_helper.from_array(initializer.data, initializer.name)
            for initializer in graph.initializers
        ],
    )
    model = helper.make_model(
        graph_proto,
        opset_imports=(helper.make_opsetid("", OPSET_VERSION),),
        ir_version=10,
    )
    return tuple(
        np.asarray(output)
        for output in ReferenceEvaluator(model).run(None, dict(feeds))
    )
