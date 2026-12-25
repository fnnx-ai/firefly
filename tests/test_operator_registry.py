from collections.abc import Mapping, Sequence

import pytest

import onnx
from firefly import DType
from firefly.ir import (
    OPERATOR_REGISTRY,
    OPSET_VERSION,
    PROFILE_OPERATORS,
    AttributeKind,
    ParameterOption,
)
from firefly.ir.registry import Operator, ValueSchema
from onnx import defs, helper

_ONNX_ATTRIBUTE_KINDS: Mapping[defs.OpSchema.AttrType, AttributeKind] = {
    defs.OpSchema.AttrType.GRAPH: AttributeKind.GRAPH,
    defs.OpSchema.AttrType.FLOAT: AttributeKind.FLOAT,
    defs.OpSchema.AttrType.INT: AttributeKind.INT,
    defs.OpSchema.AttrType.STRING: AttributeKind.STRING,
    defs.OpSchema.AttrType.TENSOR: AttributeKind.TENSOR,
    defs.OpSchema.AttrType.FLOATS: AttributeKind.FLOATS,
    defs.OpSchema.AttrType.INTS: AttributeKind.INTS,
    defs.OpSchema.AttrType.STRINGS: AttributeKind.STRINGS,
}
_ONNX_PARAMETER_OPTIONS = {
    defs.OpSchema.FormalParameterOption.Single: ParameterOption.SINGLE,
    defs.OpSchema.FormalParameterOption.Optional: ParameterOption.OPTIONAL,
    defs.OpSchema.FormalParameterOption.Variadic: ParameterOption.VARIADIC,
}
_ONNX_DTYPES = {
    "tensor(float16)": DType.FLOAT16,
    "tensor(float)": DType.FLOAT32,
    "tensor(double)": DType.FLOAT64,
    "tensor(int8)": DType.INT8,
    "tensor(uint8)": DType.UINT8,
    "tensor(int32)": DType.INT32,
    "tensor(int64)": DType.INT64,
    "tensor(bool)": DType.BOOL,
}
_EXPECTED_PROFILE = (
    "Abs",
    "Add",
    "Cast",
    "Clip",
    "Cos",
    "Floor",
    "Round",
    "GridSample",
    "Resize",
    "Div",
    "Erf",
    "Exp",
    "Identity",
    "LeakyRelu",
    "Log",
    "Mul",
    "Neg",
    "Pow",
    "Reciprocal",
    "Relu",
    "Sigmoid",
    "Sign",
    "Sin",
    "Sqrt",
    "Sub",
    "Tanh",
    "Where",
    "Einsum",
    "MatMul",
    "Gemm",
    "Conv",
    "ConvTranspose",
    "AveragePool",
    "GlobalAveragePool",
    "MaxPool",
    "MaxUnpool",
    "BatchNormalization",
    "Dropout",
    "LayerNormalization",
    "Gelu",
    "Swish",
    "RMSNormalization",
    "GroupNormalization",
    "RotaryEmbedding",
    "Attention",
    "LogSoftmax",
    "Softmax",
    "SoftmaxCrossEntropyLoss",
    "ReduceLogSumExp",
    "ReduceMax",
    "ReduceMean",
    "ReduceSum",
    "Concat",
    "Expand",
    "Flatten",
    "Gather",
    "GatherElements",
    "GatherND",
    "Pad",
    "Reshape",
    "ScatterElements",
    "ScatterND",
    "Shape",
    "Size",
    "Slice",
    "Split",
    "Squeeze",
    "Transpose",
    "Unsqueeze",
    "And",
    "ConstantOfShape",
    "Equal",
    "Greater",
    "Less",
    "Not",
    "OneHot",
    "TopK",
    "CumSum",
    "QuantizeLinear",
    "DequantizeLinear",
    "DynamicQuantizeLinear",
    "MatMulInteger",
    "QLinearMatMul",
    "QLinearConv",
    "If",
    "Scan",
    "Loop",
)


def test_registry_contains_exactly_the_operator_profile() -> None:
    assert PROFILE_OPERATORS == _EXPECTED_PROFILE
    assert tuple(OPERATOR_REGISTRY) == _EXPECTED_PROFILE
    assert len(set(PROFILE_OPERATORS)) == len(PROFILE_OPERATORS)


def test_every_operator_is_pinned_to_default_domain_opset_24() -> None:
    for name, operator in OPERATOR_REGISTRY.items():
        schema = defs.get_schema(name, max_inclusive_version=OPSET_VERSION, domain="")

        assert operator.onnx_name == schema.name
        assert operator.opset == 24
        assert operator.domain == ""


def test_registered_attribute_schemas_match_active_onnx_schemas() -> None:
    for name, operator in OPERATOR_REGISTRY.items():
        onnx_attributes = defs.get_schema(
            name,
            max_inclusive_version=OPSET_VERSION,
            domain="",
        ).attributes

        assert set(operator.attributes) == set(onnx_attributes), name
        for attribute_name, registered in operator.attributes.items():
            expected = onnx_attributes[attribute_name]
            assert registered.kind is _ONNX_ATTRIBUTE_KINDS[expected.type], (
                name,
                attribute_name,
            )
            assert registered.required is expected.required, (name, attribute_name)
            assert registered.has_default is bool(expected.default_value.name), (
                name,
                attribute_name,
            )
            if registered.has_default:
                actual_default = registered.default
                expected_default = helper.get_attribute_value(expected.default_value)
                if isinstance(expected_default, bytes):
                    expected_default = expected_default.decode()
                if isinstance(actual_default, float):
                    assert actual_default == pytest.approx(expected_default)
                else:
                    assert actual_default == expected_default


def test_registered_arities_match_active_onnx_schemas() -> None:
    for name, operator in OPERATOR_REGISTRY.items():
        schema = defs.get_schema(name, max_inclusive_version=OPSET_VERSION, domain="")

        assert operator.min_inputs == schema.min_input, name
        assert _onnx_max_arity(operator.max_inputs) == schema.max_input, name
        assert operator.min_outputs == schema.min_output, name
        assert _onnx_max_arity(operator.max_outputs) == schema.max_output, name
        _assert_options_match(operator.inputs, schema.inputs, name)
        _assert_options_match(operator.outputs, schema.outputs, name)


def test_registered_dtype_constraints_match_the_supported_opset_24_profile() -> None:
    for name, operator in OPERATOR_REGISTRY.items():
        schema = defs.get_schema(name, max_inclusive_version=OPSET_VERSION, domain="")
        onnx_constraints = {
            constraint.type_param_str: _supported_onnx_dtypes(
                constraint.allowed_type_strs
            )
            for constraint in schema.type_constraints
        }

        _assert_formal_dtypes(
            operator, operator.inputs, schema.inputs, onnx_constraints
        )
        _assert_formal_dtypes(
            operator,
            operator.outputs,
            schema.outputs,
            onnx_constraints,
        )


def test_registry_mappings_are_read_only() -> None:
    operator = OPERATOR_REGISTRY["Conv"]

    with pytest.raises(TypeError):
        operator.attributes["unknown"] = operator.attributes["group"]  # type: ignore[index]
    with pytest.raises(TypeError):
        OPERATOR_REGISTRY["Unknown"] = operator  # type: ignore[index]


def _onnx_max_arity(maximum: int | None) -> int:
    return 2_147_483_647 if maximum is None else maximum


def _assert_options_match(
    registered: tuple[ValueSchema, ...],
    expected: Sequence[defs.OpSchema.FormalParameter],
    operator_name: str,
) -> None:
    assert len(registered) == len(expected), operator_name
    for actual, formal in zip(registered, expected, strict=True):
        assert actual.homogeneous == formal.is_homogeneous, operator_name
        assert actual.option is _ONNX_PARAMETER_OPTIONS[formal.option], (
            operator_name,
            formal.name,
        )


def _supported_onnx_dtypes(type_strings: Sequence[str]) -> frozenset[DType]:
    return frozenset(
        _ONNX_DTYPES[type_string]
        for type_string in type_strings
        if type_string in _ONNX_DTYPES
    )


def _assert_formal_dtypes(
    operator: Operator,
    registered: tuple[ValueSchema, ...],
    expected: Sequence[defs.OpSchema.FormalParameter],
    onnx_constraints: Mapping[str, frozenset[DType]],
) -> None:
    for actual, formal in zip(registered, expected, strict=True):
        allowed = operator.dtype_constraints[actual.type_parameter].allowed
        expected_allowed = onnx_constraints.get(
            formal.type_str,
            _supported_onnx_dtypes([formal.type_str]),
        )
        if operator.name in {"QuantizeLinear", "DequantizeLinear"}:
            expected_allowed -= {DType.INT32}
        assert allowed == expected_allowed, (operator.name, formal.name)


def test_onnx_dependency_exposes_the_pinned_opset() -> None:
    assert onnx.defs.onnx_opset_version() >= OPSET_VERSION
