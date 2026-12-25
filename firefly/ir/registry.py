from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Protocol

import numpy as np

from firefly.dtypes import (
    DType,
    bool as bool_dtype,
    float16,
    float32,
    float64,
    int8,
    int32,
    int64,
    normalize_dtype,
    uint8,
)
from firefly.ir.gradients import GradientRule, gradient_rule
from firefly.ir.inference import InferenceRule, inference_rule
from firefly.ir.model import AttributeValue, Graph, Value
from firefly.ir.reference import ReferenceKernel, reference_kernel

OPSET_VERSION = 24


class AttributeKind(StrEnum):
    GRAPH = "graph"
    FLOAT = "float"
    INT = "int"
    STRING = "string"
    TENSOR = "tensor"
    FLOATS = "floats"
    INTS = "ints"
    STRINGS = "strings"


class ParameterOption(StrEnum):
    SINGLE = "single"
    OPTIONAL = "optional"
    VARIADIC = "variadic"


type AttributeChoice = int | str


@dataclass(frozen=True, slots=True)
class AttributeSchema:
    name: str
    kind: AttributeKind
    required: bool = False
    default: AttributeValue | None = None
    choices: frozenset[AttributeChoice] | None = None
    minimum: int | float | None = None
    maximum: int | float | None = None
    item_minimum: int | float | None = None

    @property
    def has_default(self) -> bool:
        return self.default is not None

    def error_for(self, value: AttributeValue) -> str | None:
        if not _matches_attribute_kind(value, self.kind):
            return f"must have type {self.kind.value}"
        if self.choices is not None and value not in self.choices:
            choices = ", ".join(repr(choice) for choice in sorted(self.choices))
            return f"must be one of {choices}"
        if self.minimum is not None and _is_below(value, self.minimum):
            return f"must be at least {self.minimum}"
        if self.maximum is not None and _is_above(value, self.maximum):
            return f"must be at most {self.maximum}"
        if (
            self.item_minimum is not None
            and isinstance(value, tuple)
            and any(_is_below(item, self.item_minimum) for item in value)
        ):
            return f"must contain only values at least {self.item_minimum}"
        return None


@dataclass(frozen=True, slots=True)
class ValueSchema:
    name: str
    type_parameter: str
    option: ParameterOption = ParameterOption.SINGLE
    homogeneous: bool = True


@dataclass(frozen=True, slots=True)
class DTypeConstraint:
    type_parameter: str
    allowed: frozenset[DType]


class OperatorValidator(Protocol):
    def __call__(
        self,
        inputs: Sequence[Value | None],
        outputs: Sequence[Value],
        attributes: Mapping[str, AttributeValue],
    ) -> str | None: ...


@dataclass(frozen=True, slots=True)
class Operator:
    onnx_name: str
    inputs: tuple[ValueSchema, ...]
    outputs: tuple[ValueSchema, ...]
    dtype_constraints: Mapping[str, DTypeConstraint]
    inference_rule: InferenceRule = field(
        repr=False,
        compare=False,
    )
    gradient_rule: GradientRule | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    differentiable: bool = False
    attributes: Mapping[str, AttributeSchema] = field(default_factory=dict)
    opset: int = OPSET_VERSION
    domain: str = ""
    validator: OperatorValidator | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    reference_kernel: ReferenceKernel | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    min_inputs: int = field(init=False, repr=False)
    max_inputs: int | None = field(init=False, repr=False)
    min_outputs: int = field(init=False, repr=False)
    max_outputs: int | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        minimum = 2 if self.name == "Loop" else _minimum_arity(self.inputs)
        object.__setattr__(self, "min_inputs", minimum)
        object.__setattr__(self, "max_inputs", _maximum_arity(self.inputs))
        object.__setattr__(self, "min_outputs", _minimum_arity(self.outputs))
        object.__setattr__(self, "max_outputs", _maximum_arity(self.outputs))
        object.__setattr__(
            self,
            "dtype_constraints",
            MappingProxyType(dict(self.dtype_constraints)),
        )
        object.__setattr__(
            self,
            "attributes",
            MappingProxyType(dict(self.attributes)),
        )

    @property
    def name(self) -> str:
        return self.onnx_name


class OperatorRegistry(Mapping[str, Operator]):
    def __init__(self, operators: Sequence[Operator]) -> None:
        entries: dict[str, Operator] = {}
        for operator in operators:
            if operator.onnx_name in entries:
                raise ValueError(
                    f"Operator {operator.onnx_name!r} is registered more than once."
                )
            entries[operator.onnx_name] = operator
        self._entries = MappingProxyType(entries)

    def __getitem__(self, name: str) -> Operator:
        return self._entries[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


_ALL = frozenset(DType)
_FLOAT = frozenset((float16, float32, float64))
_FLOAT16_32 = frozenset((float16, float32))
_ARITHMETIC = frozenset((float16, float32, float64, int8, uint8, int32, int64))
_SIGNED_ARITHMETIC = frozenset((float16, float32, float64, int8, int32, int64))
_WIDE_ARITHMETIC = frozenset((float16, float32, float64, int32, int64))
_INDEX = frozenset((int32, int64))
_QUANTIZED = frozenset((int8, uint8))
_INT64 = frozenset((int64,))
_INT32 = frozenset((int32,))
_BOOL = frozenset((bool_dtype,))
_FLOAT32 = frozenset((float32,))
_UINT8 = frozenset((uint8,))

_AUTO_PAD = frozenset(("NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"))
_SCATTER_REDUCTIONS = frozenset(("none", "add", "mul", "max", "min"))
_CAST_DTYPES: Mapping[int, DType] = MappingProxyType(
    {
        1: float32,
        2: uint8,
        3: int8,
        6: int32,
        7: int64,
        9: bool_dtype,
        10: float16,
        11: float64,
    }
)


def _matches_attribute_kind(value: AttributeValue, kind: AttributeKind) -> bool:
    if kind is AttributeKind.GRAPH:
        return isinstance(value, Graph)
    if kind is AttributeKind.FLOAT:
        return type(value) is float
    if kind is AttributeKind.INT:
        return type(value) is int
    if kind is AttributeKind.STRING:
        return type(value) is str
    if kind is AttributeKind.TENSOR:
        return isinstance(value, np.ndarray)
    if kind is AttributeKind.FLOATS:
        return isinstance(value, tuple) and all(type(item) is float for item in value)
    if kind is AttributeKind.INTS:
        return isinstance(value, tuple) and all(type(item) is int for item in value)
    return isinstance(value, tuple) and all(type(item) is str for item in value)


def _is_below(value: object, bound: int | float) -> bool:
    if type(value) is int:
        return value < bound
    if type(value) is float:
        return value < bound
    return False


def _is_above(value: object, bound: int | float) -> bool:
    if type(value) is int:
        return value > bound
    if type(value) is float:
        return value > bound
    return False


def _minimum_arity(values: Sequence[ValueSchema]) -> int:
    return sum(
        value.option in (ParameterOption.SINGLE, ParameterOption.VARIADIC)
        for value in values
    )


def _maximum_arity(values: Sequence[ValueSchema]) -> int | None:
    if values and values[-1].option is ParameterOption.VARIADIC:
        return None
    return len(values)


def _single(name: str, type_parameter: str) -> ValueSchema:
    return ValueSchema(name, type_parameter)


def _optional(name: str, type_parameter: str) -> ValueSchema:
    return ValueSchema(name, type_parameter, ParameterOption.OPTIONAL)


def _variadic(
    name: str, type_parameter: str, *, homogeneous: bool = True
) -> ValueSchema:
    return ValueSchema(name, type_parameter, ParameterOption.VARIADIC, homogeneous)


def _attribute(
    name: str,
    kind: AttributeKind,
    *,
    required: bool = False,
    default: AttributeValue | None = None,
    choices: frozenset[AttributeChoice] | None = None,
    minimum: int | float | None = None,
    maximum: int | float | None = None,
    item_minimum: int | float | None = None,
) -> AttributeSchema:
    return AttributeSchema(
        name,
        kind,
        required,
        default,
        choices,
        minimum,
        maximum,
        item_minimum,
    )


def _constraints(
    **allowed: frozenset[DType],
) -> Mapping[str, DTypeConstraint]:
    return {name: DTypeConstraint(name, dtypes) for name, dtypes in allowed.items()}


def _operator(
    name: str,
    inputs: Sequence[ValueSchema],
    outputs: Sequence[ValueSchema],
    constraints: Mapping[str, DTypeConstraint],
    attributes: Sequence[AttributeSchema] = (),
    validator: OperatorValidator | None = None,
) -> Operator:
    registered_gradient = gradient_rule(name)
    return Operator(
        onnx_name=name,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        dtype_constraints=constraints,
        inference_rule=inference_rule(name),
        gradient_rule=registered_gradient,
        differentiable=registered_gradient is not None,
        attributes={attribute.name: attribute for attribute in attributes},
        validator=validator,
        reference_kernel=reference_kernel(name),
    )


def _unary(name: str, allowed: frozenset[DType]) -> Operator:
    return _operator(
        name,
        (_single("input", "T"),),
        (_single("output", "T"),),
        _constraints(T=allowed),
    )


def _binary(name: str, allowed: frozenset[DType]) -> Operator:
    return _operator(
        name,
        (_single("left", "T"), _single("right", "T")),
        (_single("output", "T"),),
        _constraints(T=allowed),
    )


def _cast_validator(
    inputs: Sequence[Value | None],
    outputs: Sequence[Value],
    attributes: Mapping[str, AttributeValue],
) -> str | None:
    del inputs
    to = attributes.get("to")
    if type(to) is not int or not outputs:
        return None
    if outputs[0].dtype is not _CAST_DTYPES[to]:
        return (
            f"attribute 'to' declares {_CAST_DTYPES[to].value}, but output "
            f"{outputs[0].name!r} has dtype {outputs[0].dtype.value}"
        )
    return None


def _constant_of_shape_validator(
    inputs: Sequence[Value | None],
    outputs: Sequence[Value],
    attributes: Mapping[str, AttributeValue],
) -> str | None:
    del inputs
    if not outputs:
        return None
    value = attributes.get("value")
    if value is None:
        expected_dtype = float32
    elif isinstance(value, np.ndarray):
        if value.size != 1:
            return "attribute 'value' must contain exactly one element"
        try:
            expected_dtype = normalize_dtype(value.dtype)
        except TypeError:
            return f"attribute 'value' has unsupported dtype {value.dtype}"
    else:
        return None
    if outputs[0].dtype is not expected_dtype:
        return (
            f"attribute 'value' declares {expected_dtype.value}, but output "
            f"{outputs[0].name!r} has dtype {outputs[0].dtype.value}"
        )
    return None


def _quantize_linear_validator(
    inputs: Sequence[Value | None],
    outputs: Sequence[Value],
    attributes: Mapping[str, AttributeValue],
) -> str | None:
    if not outputs:
        return None
    output_dtype = attributes.get("output_dtype", 0)
    if type(output_dtype) is not int:
        return None
    if output_dtype == 0:
        zero_point = inputs[2] if len(inputs) > 2 else None
        expected_dtype = zero_point.dtype if zero_point is not None else uint8
    else:
        expected_dtype = _CAST_DTYPES[output_dtype]
    if outputs[0].dtype is not expected_dtype:
        return (
            f"quantized output must have dtype {expected_dtype.value}, but "
            f"{outputs[0].name!r} has dtype {outputs[0].dtype.value}"
        )
    return None


def _conv_attributes(*, transpose: bool = False) -> tuple[AttributeSchema, ...]:
    attributes = [
        _attribute(
            "auto_pad",
            AttributeKind.STRING,
            default="NOTSET",
            choices=_AUTO_PAD,
        ),
        _attribute("dilations", AttributeKind.INTS, item_minimum=1),
        _attribute("group", AttributeKind.INT, default=1, minimum=1),
        _attribute("kernel_shape", AttributeKind.INTS, item_minimum=1),
    ]
    if transpose:
        attributes.extend(
            (
                _attribute(
                    "output_padding",
                    AttributeKind.INTS,
                    item_minimum=0,
                ),
                _attribute("output_shape", AttributeKind.INTS, item_minimum=0),
            )
        )
    attributes.extend(
        (
            _attribute("pads", AttributeKind.INTS, item_minimum=0),
            _attribute("strides", AttributeKind.INTS, item_minimum=1),
        )
    )
    return tuple(attributes)


def _pool_attributes(
    *,
    average: bool = False,
    unpool: bool = False,
) -> tuple[AttributeSchema, ...]:
    attributes: list[AttributeSchema] = []
    if not unpool:
        attributes.extend(
            (
                _attribute(
                    "auto_pad",
                    AttributeKind.STRING,
                    default="NOTSET",
                    choices=_AUTO_PAD,
                ),
                _attribute(
                    "ceil_mode",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
            )
        )
        if average:
            attributes.append(
                _attribute(
                    "count_include_pad",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                )
            )
        attributes.append(_attribute("dilations", AttributeKind.INTS, item_minimum=1))
    attributes.append(
        _attribute(
            "kernel_shape",
            AttributeKind.INTS,
            required=True,
            item_minimum=1,
        )
    )
    attributes.extend(
        (
            _attribute("pads", AttributeKind.INTS, item_minimum=0),
            _attribute("strides", AttributeKind.INTS, item_minimum=1),
        )
    )
    if not average and not unpool:
        attributes.append(
            _attribute(
                "storage_order",
                AttributeKind.INT,
                default=0,
                choices=frozenset((0, 1)),
            )
        )
    return tuple(attributes)


def _reduction_attributes() -> tuple[AttributeSchema, ...]:
    return (
        _attribute(
            "keepdims",
            AttributeKind.INT,
            default=1,
            choices=frozenset((0, 1)),
        ),
        _attribute(
            "noop_with_empty_axes",
            AttributeKind.INT,
            default=0,
            choices=frozenset((0, 1)),
        ),
    )


def _neural_operators() -> tuple[Operator, ...]:
    from firefly.ir import neural, neural_gradients
    from firefly.ir.reference import neural as neural_kernels

    normalization = {
        "epsilon": _attribute("epsilon", AttributeKind.FLOAT, default=1e-5, minimum=0),
        "stash_type": _attribute(
            "stash_type",
            AttributeKind.INT,
            default=1,
            choices=frozenset((1, 11)),
        ),
    }
    return (
        Operator(
            "Gelu",
            (_single("X", "T"),),
            (_single("Y", "T"),),
            _constraints(T=_FLOAT),
            inference_rule=inference_rule("Relu"),
            gradient_rule=neural_gradients.gelu_gradient,
            reference_kernel=neural_kernels.gelu,
            differentiable=True,
            attributes={
                "approximate": _attribute(
                    "approximate",
                    AttributeKind.STRING,
                    default="none",
                    choices=frozenset(("none", "tanh")),
                ),
            },
        ),
        Operator(
            "Swish",
            (_single("X", "T"),),
            (_single("Y", "T"),),
            _constraints(T=_FLOAT),
            inference_rule=inference_rule("Relu"),
            gradient_rule=neural_gradients.swish_gradient,
            reference_kernel=neural_kernels.swish,
            differentiable=True,
            attributes={"alpha": _attribute("alpha", AttributeKind.FLOAT, default=1.0)},
        ),
        Operator(
            "RMSNormalization",
            (_single("X", "T"), _single("scale", "V")),
            (_single("Y", "V"),),
            _constraints(T=_FLOAT, V=_FLOAT),
            inference_rule=neural.infer_rms_norm,
            gradient_rule=neural_gradients.normalization_gradient,
            reference_kernel=neural_kernels.normalization,
            differentiable=True,
            attributes={
                **normalization,
                "axis": _attribute("axis", AttributeKind.INT, default=-1),
            },
        ),
        Operator(
            "GroupNormalization",
            (_single("X", "T"), _single("scale", "T"), _single("bias", "T")),
            (_single("Y", "T"),),
            _constraints(T=_FLOAT),
            inference_rule=neural.infer_group_norm,
            gradient_rule=neural_gradients.normalization_gradient,
            reference_kernel=neural_kernels.normalization,
            differentiable=True,
            attributes={
                **normalization,
                "num_groups": _attribute(
                    "num_groups", AttributeKind.INT, required=True, minimum=1
                ),
            },
        ),
        Operator(
            "RotaryEmbedding",
            (
                _single("X", "T"),
                _single("cos_cache", "T"),
                _single("sin_cache", "T"),
                _optional("position_ids", "M"),
            ),
            (_single("Y", "T"),),
            _constraints(T=_FLOAT16_32, M=_INT64),
            inference_rule=neural.infer_rotary,
            gradient_rule=neural_gradients.rotary_gradient,
            reference_kernel=neural_kernels.rotary,
            differentiable=True,
            attributes={
                "num_heads": _attribute("num_heads", AttributeKind.INT, minimum=1),
                "rotary_embedding_dim": _attribute(
                    "rotary_embedding_dim", AttributeKind.INT, default=0, minimum=0
                ),
                "interleaved": _attribute(
                    "interleaved",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
            },
        ),
        Operator(
            "Attention",
            (
                _single("Q", "T1"),
                _single("K", "T1"),
                _single("V", "T2"),
                _optional("attn_mask", "U"),
                _optional("past_key", "T1"),
                _optional("past_value", "T2"),
                _optional("nonpad_kv_seqlen", "I"),
            ),
            (
                _single("Y", "T1"),
                _optional("present_key", "T1"),
                _optional("present_value", "T2"),
                _optional("qk_matmul_output", "T1"),
            ),
            _constraints(T1=_FLOAT, T2=_FLOAT, U=_ALL, I=_INT64),
            inference_rule=neural.infer_attention,
            gradient_rule=neural_gradients.attention_gradient,
            reference_kernel=neural_kernels.attention,
            differentiable=True,
            attributes={
                "qk_matmul_output_mode": _attribute(
                    "qk_matmul_output_mode",
                    AttributeKind.INT,
                    default=0,
                    minimum=0,
                    maximum=3,
                ),
                "softcap": _attribute(
                    "softcap", AttributeKind.FLOAT, default=0.0, minimum=0
                ),
                "softmax_precision": _attribute(
                    "softmax_precision",
                    AttributeKind.INT,
                    choices=frozenset((1, 10, 11)),
                ),
                "kv_num_heads": _attribute(
                    "kv_num_heads", AttributeKind.INT, minimum=1
                ),
                "q_num_heads": _attribute("q_num_heads", AttributeKind.INT, minimum=1),
                "scale": _attribute("scale", AttributeKind.FLOAT, minimum=0),
                "is_causal": _attribute(
                    "is_causal", AttributeKind.INT, default=0, choices=frozenset((0, 1))
                ),
            },
        ),
    )


def _build_operators() -> tuple[Operator, ...]:
    operators = [
        _unary("Abs", _ARITHMETIC),
        _binary("Add", _ARITHMETIC),
        _operator(
            "Cast",
            (_single("input", "T1"),),
            (_single("output", "T2"),),
            _constraints(T1=_ALL, T2=_ALL),
            (
                _attribute(
                    "round_mode",
                    AttributeKind.STRING,
                    default="up",
                    choices=frozenset(("up",)),
                ),
                _attribute(
                    "saturate",
                    AttributeKind.INT,
                    default=1,
                    choices=frozenset((0, 1)),
                ),
                _attribute(
                    "to",
                    AttributeKind.INT,
                    required=True,
                    choices=frozenset(_CAST_DTYPES),
                ),
            ),
            _cast_validator,
        ),
        _operator(
            "Clip",
            (
                _single("input", "T"),
                _optional("min", "T"),
                _optional("max", "T"),
            ),
            (_single("output", "T"),),
            _constraints(T=_ARITHMETIC),
        ),
        _unary("Cos", _FLOAT),
        _unary("Floor", _FLOAT),
        _unary("Round", _FLOAT),
        _operator(
            "GridSample",
            (_single("X", "T1"), _single("grid", "T2")),
            (_single("Y", "T1"),),
            _constraints(T1=_ALL, T2=_FLOAT),
            (
                _attribute(
                    "align_corners",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
                _attribute(
                    "mode",
                    AttributeKind.STRING,
                    default="linear",
                    choices=frozenset(("nearest", "linear", "cubic")),
                ),
                _attribute(
                    "padding_mode",
                    AttributeKind.STRING,
                    default="zeros",
                    choices=frozenset(("zeros", "border", "reflection")),
                ),
            ),
        ),
        _operator(
            "Resize",
            (
                _single("X", "T1"),
                _optional("roi", "T2"),
                _optional("scales", "S"),
                _optional("sizes", "I"),
            ),
            (_single("Y", "T1"),),
            _constraints(T1=_ALL, T2=_FLOAT, S=_FLOAT32, I=_INT64),
            (
                _attribute(
                    "antialias",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0,)),
                ),
                _attribute("axes", AttributeKind.INTS),
                _attribute(
                    "coordinate_transformation_mode",
                    AttributeKind.STRING,
                    default="half_pixel",
                    choices=frozenset(
                        (
                            "half_pixel",
                            "pytorch_half_pixel",
                            "align_corners",
                            "asymmetric",
                        )
                    ),
                ),
                _attribute("cubic_coeff_a", AttributeKind.FLOAT, default=-0.75),
                _attribute(
                    "exclude_outside",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0,)),
                ),
                _attribute("extrapolation_value", AttributeKind.FLOAT, default=0.0),
                _attribute(
                    "keep_aspect_ratio_policy",
                    AttributeKind.STRING,
                    default="stretch",
                    choices=frozenset(("stretch",)),
                ),
                _attribute(
                    "mode",
                    AttributeKind.STRING,
                    default="nearest",
                    choices=frozenset(("nearest", "linear", "cubic")),
                ),
                _attribute(
                    "nearest_mode",
                    AttributeKind.STRING,
                    default="round_prefer_floor",
                    choices=frozenset(
                        ("floor", "ceil", "round_prefer_floor", "round_prefer_ceil")
                    ),
                ),
            ),
        ),
        _binary("Div", _ARITHMETIC),
        _unary("Erf", _FLOAT),
        _unary("Exp", _FLOAT),
        _unary("Identity", _ALL),
        _operator(
            "LeakyRelu",
            (_single("input", "T"),),
            (_single("output", "T"),),
            _constraints(T=_FLOAT),
            (_attribute("alpha", AttributeKind.FLOAT, default=0.01),),
        ),
        _unary("Log", _FLOAT),
        _binary("Mul", _ARITHMETIC),
        _unary("Neg", _SIGNED_ARITHMETIC),
        _operator(
            "Pow",
            (_single("base", "T"), _single("exponent", "T1")),
            (_single("output", "T"),),
            _constraints(T=_WIDE_ARITHMETIC, T1=_ARITHMETIC),
        ),
        _unary("Reciprocal", _FLOAT),
        _unary("Relu", _SIGNED_ARITHMETIC),
        _unary("Sigmoid", _FLOAT),
        _unary("Sign", _ARITHMETIC),
        _unary("Sin", _FLOAT),
        _unary("Sqrt", _FLOAT),
        _binary("Sub", _ARITHMETIC),
        _unary("Tanh", _FLOAT),
        _operator(
            "Where",
            (
                _single("condition", "B"),
                _single("left", "T"),
                _single("right", "T"),
            ),
            (_single("output", "T"),),
            _constraints(B=_BOOL, T=_ALL),
        ),
        _operator(
            "Einsum",
            (_variadic("Inputs", "T"),),
            (_single("Output", "T"),),
            _constraints(T=_ARITHMETIC),
            (_attribute("equation", AttributeKind.STRING, required=True),),
        ),
        _binary("MatMul", _WIDE_ARITHMETIC),
        _operator(
            "Gemm",
            (
                _single("A", "T"),
                _single("B", "T"),
                _optional("C", "T"),
            ),
            (_single("Y", "T"),),
            _constraints(T=_WIDE_ARITHMETIC),
            (
                _attribute("alpha", AttributeKind.FLOAT, default=1.0),
                _attribute("beta", AttributeKind.FLOAT, default=1.0),
                _attribute(
                    "transA",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
                _attribute(
                    "transB",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
            ),
        ),
        _operator(
            "Conv",
            (
                _single("X", "T"),
                _single("W", "T"),
                _optional("B", "T"),
            ),
            (_single("Y", "T"),),
            _constraints(T=_FLOAT),
            _conv_attributes(),
        ),
        _operator(
            "ConvTranspose",
            (
                _single("X", "T"),
                _single("W", "T"),
                _optional("B", "T"),
            ),
            (_single("Y", "T"),),
            _constraints(T=_FLOAT),
            _conv_attributes(transpose=True),
        ),
        _operator(
            "AveragePool",
            (_single("X", "T"),),
            (_single("Y", "T"),),
            _constraints(T=_FLOAT),
            _pool_attributes(average=True),
        ),
        _unary("GlobalAveragePool", _FLOAT),
        _operator(
            "MaxPool",
            (_single("X", "T"),),
            (_single("Y", "T"), _optional("Indices", "I")),
            _constraints(T=frozenset((*_FLOAT, int8, uint8)), I=_INT64),
            _pool_attributes(),
        ),
        _operator(
            "MaxUnpool",
            (
                _single("X", "T"),
                _single("indices", "I"),
                _optional("output_shape", "I"),
            ),
            (_single("output", "T"),),
            _constraints(T=_FLOAT, I=_INT64),
            _pool_attributes(unpool=True),
        ),
        _operator(
            "BatchNormalization",
            (
                _single("X", "T"),
                _single("scale", "T1"),
                _single("B", "T1"),
                _single("input_mean", "T2"),
                _single("input_var", "T2"),
            ),
            (
                _single("Y", "T"),
                _optional("running_mean", "T2"),
                _optional("running_var", "T2"),
            ),
            _constraints(T=_FLOAT, T1=_FLOAT, T2=_FLOAT),
            (
                _attribute("epsilon", AttributeKind.FLOAT, default=1e-5, minimum=0),
                _attribute(
                    "momentum",
                    AttributeKind.FLOAT,
                    default=0.9,
                    minimum=0,
                    maximum=1,
                ),
                _attribute(
                    "training_mode",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
            ),
        ),
        _operator(
            "Dropout",
            (
                _single("data", "T"),
                _optional("ratio", "T1"),
                _optional("training_mode", "T2"),
            ),
            (_single("output", "T"), _optional("mask", "T2")),
            _constraints(T=_FLOAT, T1=_FLOAT, T2=_BOOL),
            (_attribute("seed", AttributeKind.INT),),
        ),
        _operator(
            "LayerNormalization",
            (
                _single("X", "T"),
                _single("Scale", "T"),
                _optional("B", "T"),
            ),
            (
                _single("Y", "T"),
                _optional("Mean", "U"),
                _optional("InvStdDev", "U"),
            ),
            _constraints(T=_FLOAT, U=_FLOAT32),
            (
                _attribute("axis", AttributeKind.INT, default=-1),
                _attribute("epsilon", AttributeKind.FLOAT, default=1e-5, minimum=0),
                _attribute(
                    "stash_type",
                    AttributeKind.INT,
                    default=1,
                    choices=frozenset((1,)),
                ),
            ),
        ),
        *_neural_operators(),
        _operator(
            "LogSoftmax",
            (_single("input", "T"),),
            (_single("output", "T"),),
            _constraints(T=_FLOAT),
            (_attribute("axis", AttributeKind.INT, default=-1),),
        ),
        _operator(
            "Softmax",
            (_single("input", "T"),),
            (_single("output", "T"),),
            _constraints(T=_FLOAT),
            (_attribute("axis", AttributeKind.INT, default=-1),),
        ),
        _operator(
            "SoftmaxCrossEntropyLoss",
            (
                _single("scores", "T"),
                _single("labels", "Tind"),
                _optional("weights", "T"),
            ),
            (_single("output", "T"), _optional("log_prob", "T")),
            _constraints(T=_FLOAT, Tind=_INDEX),
            (
                _attribute("ignore_index", AttributeKind.INT),
                _attribute(
                    "reduction",
                    AttributeKind.STRING,
                    default="mean",
                    choices=frozenset(("none", "mean", "sum")),
                ),
            ),
        ),
        *(
            _operator(
                name,
                (
                    _single("data", "T"),
                    _optional("axes", "I"),
                ),
                (_single("reduced", "T"),),
                _constraints(
                    T=_ALL if name == "ReduceMax" else _WIDE_ARITHMETIC,
                    I=_INT64,
                ),
                _reduction_attributes(),
            )
            for name in (
                "ReduceLogSumExp",
                "ReduceMax",
                "ReduceMean",
                "ReduceSum",
            )
        ),
        _operator(
            "Concat",
            (_variadic("inputs", "T"),),
            (_single("output", "T"),),
            _constraints(T=_ALL),
            (_attribute("axis", AttributeKind.INT, required=True),),
        ),
        _operator(
            "Expand",
            (_single("input", "T"), _single("shape", "I")),
            (_single("output", "T"),),
            _constraints(T=_ALL, I=_INT64),
        ),
        _operator(
            "Flatten",
            (_single("input", "T"),),
            (_single("output", "T"),),
            _constraints(T=_ALL),
            (_attribute("axis", AttributeKind.INT, default=1),),
        ),
        _operator(
            "Gather",
            (_single("data", "T"), _single("indices", "Tind")),
            (_single("output", "T"),),
            _constraints(T=_ALL, Tind=_INDEX),
            (_attribute("axis", AttributeKind.INT, default=0),),
        ),
        _operator(
            "GatherElements",
            (_single("data", "T"), _single("indices", "Tind")),
            (_single("output", "T"),),
            _constraints(T=_ALL, Tind=_INDEX),
            (_attribute("axis", AttributeKind.INT, default=0),),
        ),
        _operator(
            "GatherND",
            (_single("data", "T"), _single("indices", "I")),
            (_single("output", "T"),),
            _constraints(T=_ALL, I=_INT64),
            (_attribute("batch_dims", AttributeKind.INT, default=0, minimum=0),),
        ),
        _operator(
            "Pad",
            (
                _single("data", "T"),
                _single("pads", "I"),
                _optional("constant_value", "T"),
                _optional("axes", "Tind"),
            ),
            (_single("output", "T"),),
            _constraints(T=_ALL, I=_INT64, Tind=_INDEX),
            (
                _attribute(
                    "mode",
                    AttributeKind.STRING,
                    default="constant",
                    choices=frozenset(("constant", "reflect", "edge", "wrap")),
                ),
            ),
        ),
        _operator(
            "Reshape",
            (_single("data", "T"), _single("shape", "I")),
            (_single("output", "T"),),
            _constraints(T=_ALL, I=_INT64),
            (
                _attribute(
                    "allowzero",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
            ),
        ),
        _operator(
            "ScatterElements",
            (
                _single("data", "T"),
                _single("indices", "Tind"),
                _single("updates", "T"),
            ),
            (_single("output", "T"),),
            _constraints(T=_ALL, Tind=_INDEX),
            (
                _attribute("axis", AttributeKind.INT, default=0),
                _attribute(
                    "reduction",
                    AttributeKind.STRING,
                    default="none",
                    choices=_SCATTER_REDUCTIONS,
                ),
            ),
        ),
        _operator(
            "ScatterND",
            (
                _single("data", "T"),
                _single("indices", "I"),
                _single("updates", "T"),
            ),
            (_single("output", "T"),),
            _constraints(T=_ALL, I=_INT64),
            (
                _attribute(
                    "reduction",
                    AttributeKind.STRING,
                    default="none",
                    choices=_SCATTER_REDUCTIONS,
                ),
            ),
        ),
        _operator(
            "Shape",
            (_single("data", "T"),),
            (_single("shape", "I"),),
            _constraints(T=_ALL, I=_INT64),
            (
                _attribute("end", AttributeKind.INT),
                _attribute("start", AttributeKind.INT, default=0),
            ),
        ),
        _operator(
            "Size",
            (_single("data", "T"),),
            (_single("size", "I"),),
            _constraints(T=_ALL, I=_INT64),
        ),
        _operator(
            "Slice",
            (
                _single("data", "T"),
                _single("starts", "Tind"),
                _single("ends", "Tind"),
                _optional("axes", "Tind"),
                _optional("steps", "Tind"),
            ),
            (_single("output", "T"),),
            _constraints(T=_ALL, Tind=_INDEX),
        ),
        _operator(
            "Split",
            (
                _single("input", "T"),
                _optional("split", "I"),
            ),
            (_variadic("outputs", "T"),),
            _constraints(T=_ALL, I=_INT64),
            (
                _attribute("axis", AttributeKind.INT, default=0),
                _attribute("num_outputs", AttributeKind.INT, minimum=1),
            ),
        ),
        _operator(
            "Squeeze",
            (
                _single("data", "T"),
                _optional("axes", "I"),
            ),
            (_single("output", "T"),),
            _constraints(T=_ALL, I=_INT64),
        ),
        _operator(
            "Transpose",
            (_single("data", "T"),),
            (_single("output", "T"),),
            _constraints(T=_ALL),
            (_attribute("perm", AttributeKind.INTS, item_minimum=0),),
        ),
        _operator(
            "Unsqueeze",
            (_single("data", "T"), _single("axes", "I")),
            (_single("output", "T"),),
            _constraints(T=_ALL, I=_INT64),
        ),
        _operator(
            "And",
            (_single("left", "T"), _single("right", "T")),
            (_single("output", "T1"),),
            _constraints(T=_BOOL, T1=_BOOL),
        ),
        _operator(
            "ConstantOfShape",
            (_single("shape", "T1"),),
            (_single("output", "T2"),),
            _constraints(T1=_INT64, T2=_ALL),
            (_attribute("value", AttributeKind.TENSOR),),
            _constant_of_shape_validator,
        ),
        _operator(
            "Equal",
            (_single("left", "T"), _single("right", "T")),
            (_single("output", "B"),),
            _constraints(T=_ALL, B=_BOOL),
        ),
        *(
            _operator(
                name,
                (_single("left", "T"), _single("right", "T")),
                (_single("output", "B"),),
                _constraints(T=_ARITHMETIC, B=_BOOL),
            )
            for name in ("Greater", "Less")
        ),
        _unary("Not", _BOOL),
        _operator(
            "OneHot",
            (
                _single("indices", "T1"),
                _single("depth", "T2"),
                _single("values", "T3"),
            ),
            (_single("output", "T3"),),
            _constraints(T1=_ARITHMETIC, T2=_ARITHMETIC, T3=_ALL),
            (_attribute("axis", AttributeKind.INT, default=-1),),
        ),
        _operator(
            "TopK",
            (_single("X", "T"), _single("K", "I")),
            (_single("Values", "T"), _single("Indices", "I")),
            _constraints(T=_ARITHMETIC, I=_INT64),
            (
                _attribute("axis", AttributeKind.INT, default=-1),
                _attribute(
                    "largest",
                    AttributeKind.INT,
                    default=1,
                    choices=frozenset((0, 1)),
                ),
                _attribute(
                    "sorted",
                    AttributeKind.INT,
                    default=1,
                    choices=frozenset((0, 1)),
                ),
            ),
        ),
        _operator(
            "CumSum",
            (_single("input", "T"), _single("axis", "T2")),
            (_single("output", "T"),),
            _constraints(T=_WIDE_ARITHMETIC, T2=_INDEX),
            (
                _attribute(
                    "exclusive",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
                _attribute(
                    "reverse",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 1)),
                ),
            ),
        ),
        _operator(
            "QuantizeLinear",
            (
                _single("x", "T1"),
                _single("y_scale", "T1"),
                _optional("y_zero_point", "T2"),
            ),
            (_single("y", "T2"),),
            _constraints(T1=_FLOAT16_32, T2=_QUANTIZED),
            (
                _attribute(
                    "precision", AttributeKind.INT, default=0, choices=frozenset((0,))
                ),
                _attribute("axis", AttributeKind.INT, default=1),
                _attribute(
                    "block_size",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0,)),
                ),
                _attribute(
                    "output_dtype",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0, 2, 3)),
                ),
                _attribute(
                    "saturate",
                    AttributeKind.INT,
                    default=1,
                    choices=frozenset((0, 1)),
                ),
            ),
            _quantize_linear_validator,
        ),
        _operator(
            "DequantizeLinear",
            (
                _single("x", "T1"),
                _single("x_scale", "T2"),
                _optional("x_zero_point", "T1"),
            ),
            (_single("y", "T2"),),
            _constraints(T1=_QUANTIZED, T2=_FLOAT16_32),
            (
                _attribute(
                    "output_dtype",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0,)),
                ),
                _attribute("axis", AttributeKind.INT, default=1),
                _attribute(
                    "block_size",
                    AttributeKind.INT,
                    default=0,
                    choices=frozenset((0,)),
                ),
            ),
        ),
        _operator(
            "DynamicQuantizeLinear",
            (_single("x", "T1"),),
            (
                _single("y", "T2"),
                _single("y_scale", "TS"),
                _single("y_zero_point", "T2"),
            ),
            _constraints(T1=_FLOAT32, T2=_UINT8, TS=_FLOAT32),
        ),
        _operator(
            "MatMulInteger",
            (
                _single("A", "T1"),
                _single("B", "T2"),
                _optional("a_zero_point", "T1"),
                _optional("b_zero_point", "T2"),
            ),
            (_single("Y", "T3"),),
            _constraints(T1=_QUANTIZED, T2=_QUANTIZED, T3=_INT32),
        ),
        _operator(
            "QLinearMatMul",
            (
                _single("a", "T1"),
                _single("a_scale", "TS"),
                _single("a_zero_point", "T1"),
                _single("b", "T2"),
                _single("b_scale", "TS"),
                _single("b_zero_point", "T2"),
                _single("y_scale", "TS"),
                _single("y_zero_point", "T3"),
            ),
            (_single("y", "T3"),),
            _constraints(
                T1=_QUANTIZED,
                T2=_QUANTIZED,
                T3=_QUANTIZED,
                TS=_FLOAT16_32,
            ),
        ),
        _operator(
            "QLinearConv",
            (
                _single("x", "T1"),
                _single("x_scale", "TS"),
                _single("x_zero_point", "T1"),
                _single("w", "T2"),
                _single("w_scale", "TS"),
                _single("w_zero_point", "T2"),
                _single("y_scale", "TS"),
                _single("y_zero_point", "T3"),
                _optional("B", "T4"),
            ),
            (_single("y", "T3"),),
            _constraints(
                T1=_QUANTIZED,
                T2=_QUANTIZED,
                T3=_QUANTIZED,
                T4=_INT32,
                TS=_FLOAT32,
            ),
            _conv_attributes(),
        ),
    ]
    body = _attribute("body", AttributeKind.GRAPH, required=True)
    operators.extend(
        (
            _operator(
                "If",
                (_single("cond", "B"),),
                (_variadic("outputs", "V", homogeneous=False),),
                _constraints(B=_BOOL, V=_ALL),
                tuple(
                    _attribute(name, AttributeKind.GRAPH, required=True)
                    for name in ("then_branch", "else_branch")
                ),
            ),
            _operator(
                "Scan",
                (_variadic("inputs", "V", homogeneous=False),),
                (_variadic("outputs", "V", homogeneous=False),),
                _constraints(V=_ALL),
                (
                    body,
                    _attribute(
                        "num_scan_inputs", AttributeKind.INT, required=True, minimum=1
                    ),
                    *(
                        _attribute(f"scan_{kind}_{field}", AttributeKind.INTS)
                        for kind in ("input", "output")
                        for field in ("axes", "directions")
                    ),
                ),
            ),
            _operator(
                "Loop",
                (
                    _optional("M", "I"),
                    _optional("cond", "B"),
                    _variadic("states", "V", homogeneous=False),
                ),
                (_variadic("outputs", "V", homogeneous=False),),
                _constraints(I=_INT64, B=_BOOL, V=_ALL),
                (body,),
            ),
        )
    )
    return tuple(operators)


OPERATOR_REGISTRY = OperatorRegistry(_build_operators())
PROFILE_OPERATORS = tuple(OPERATOR_REGISTRY)
