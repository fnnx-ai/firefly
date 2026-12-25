from collections.abc import Mapping, Sequence
from typing import (
    Literal,
    cast as type_cast,
    overload,
)

import numpy as np
import numpy.typing as npt

from firefly.dtypes import DType, DTypeLike, normalize_dtype
from firefly.ir import (
    OPERATOR_REGISTRY,
    AttributeValue,
    Initializer,
    ValueSchema,
    infer_outputs,
)
from firefly.ir.model import Node, Value
from firefly.placement import Placement, get_default_device
from firefly.tensor import (
    _GRAPH_CAPTURE,
    _TRACE_SCOPE,
    Tensor,
    TensorLike,
    _current_module_path,
    _Expression,
    _inference_initializer,
    _new_name,
    _next_seed,
    _Operation,
)

type FunctionalInput = TensorLike | None

_ONNX_DTYPES: Mapping[DType, int] = {
    DType.FLOAT32: 1,
    DType.UINT8: 2,
    DType.INT8: 3,
    DType.INT32: 6,
    DType.INT64: 7,
    DType.BOOL: 9,
    DType.FLOAT16: 10,
    DType.FLOAT64: 11,
}


def apply(
    op_type: str,
    *inputs: FunctionalInput,
    attributes: Mapping[str, AttributeValue] | None = None,
    output_count: int | None = None,
    _captures: Mapping[str, _Expression] | None = None,
) -> Tensor | tuple[Tensor, ...]:
    """Add an ONNX operator from firefly.ir.OPERATOR_REGISTRY to the graph.

    Pass inputs in schema order and use None for omitted optional inputs.
    Request multiple outputs with output_count to receive a tuple.
    """
    capture = _GRAPH_CAPTURE.get()
    if capture is not None and capture.optimizer is not None:
        raise RuntimeError("optimizer.step() must be the last operation in @ff.graph")
    try:
        operator = OPERATOR_REGISTRY[op_type]
    except KeyError as error:
        raise ValueError(
            f"Operator {op_type!r} is not in the firefly profile."
        ) from error

    tensor_inputs = tuple(_normalize_inputs(operator.name, inputs))
    placement = _common_placement(tensor_inputs)
    resolved_attributes = dict(attributes or {})
    scope = _TRACE_SCOPE.get()
    traced_dropout = (
        scope is not None
        and scope is not capture
        and op_type == "Dropout"
        and len(tensor_inputs) > 2
    )
    framework_seeded = op_type == "Dropout" and "seed" not in resolved_attributes
    if framework_seeded and not traced_dropout:
        resolved_attributes["seed"] = _next_seed()

    inference_inputs = tuple(_inference_input(value) for value in tensor_inputs)
    inferred = infer_outputs(
        op_type,
        inference_inputs,
        resolved_attributes,
        output_count=output_count,
    )
    outputs = tuple(
        Value(
            _new_name(_snake_case(op_type)),
            specification.dtype,
            specification.shape,
        )
        for specification in inferred
    )
    node = Node(
        op_type,
        tuple(None if value is None else value.value for value in tensor_inputs),
        outputs,
        resolved_attributes,
        name=_new_name(_snake_case(op_type)),
        module_path=_current_module_path(),
    )
    if traced_dropout and scope is not None:
        initializers = {
            item.name: item
            for item in inference_inputs
            if isinstance(item, Initializer)
        }
        source, ratio, mode = tensor_inputs
        assert source is not None
        if mode is not None and mode.name not in initializers:
            raise ValueError("Control-flow Dropout requires a constant training mode")
        if mode is not None and initializers[mode.name].data.item():
            if ratio is not None and ratio.name not in initializers:
                raise ValueError("Control-flow Dropout requires a constant ratio")
            probability = (
                0.5 if ratio is None else float(initializers[ratio.name].data.item())
            )
            if not 0 <= probability < 1:
                raise ValueError("Dropout ratio must be in [0, 1)")
            multiplier = scope.multiplier(
                source,
                probability,
                type_cast(int | None, resolved_attributes.get("seed")),
                source.shape,
            )
            result = source * multiplier
            return result if len(outputs) == 1 else (result, multiplier > 0)
        framework_seeded = False
    captures = tuple(
        (_captures or {})[v.name]
        for v in node.dependencies[len(node.inputs) :]
        if v is not None
    )
    operation = _Operation(
        node,
        (
            *(None if value is None else value._expression for value in tensor_inputs),
            *captures,
        ),
        framework_seeded=framework_seeded,
    )
    requires_gradient = (
        any(_expression_requires_grad(c, set()) for c in captures)
        or any(value is not None and value.requires_grad for value in tensor_inputs)
        or (
            op_type == "DequantizeLinear"
            and _quantized_expression_requires_grad(tensor_inputs[0])
        )
    )
    tensors = tuple(
        Tensor._from_expression(
            _Expression(output, operation=operation),
            placement,
            requires_grad=(
                output.dtype in {DType.FLOAT32, DType.FLOAT64} and requires_gradient
            ),
        )
        for output in outputs
    )
    if len(tensors) == 1:
        return tensors[0]
    return tensors


def _quantized_expression_requires_grad(value: Tensor | None) -> bool:
    if value is None:
        return False
    operation = value._expression.operation
    if operation is None or operation.node.op_type != "QuantizeLinear":
        return False
    source = operation.dependencies[0]
    return source is not None and _expression_requires_grad(source, set())


def _expression_requires_grad(
    expression: _Expression,
    visited: set[int],
) -> bool:
    identity = id(expression)
    if identity in visited:
        return False
    visited.add(identity)
    leaf = expression.leaf
    if leaf is not None:
        return leaf.requires_grad
    operation = expression.operation
    return operation is not None and any(
        dependency is not None and _expression_requires_grad(dependency, visited)
        for dependency in operation.dependencies
    )


def abs(input: TensorLike) -> Tensor:
    return _single(apply("Abs", input))


def add(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("Add", left, right))


def cast(input: TensorLike, dtype: DTypeLike) -> Tensor:
    normalized = normalize_dtype(dtype)
    return _single(apply("Cast", input, attributes={"to": _ONNX_DTYPES[normalized]}))


def clip(
    input: TensorLike,
    minimum: TensorLike | None = None,
    maximum: TensorLike | None = None,
) -> Tensor:
    return _single(apply("Clip", input, minimum, maximum))


def cos(input: TensorLike) -> Tensor:
    return _single(apply("Cos", input))


def div(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("Div", left, right))


def erf(input: TensorLike) -> Tensor:
    return _single(apply("Erf", input))


def exp(input: TensorLike) -> Tensor:
    return _single(apply("Exp", input))


def identity(input: TensorLike) -> Tensor:
    return _single(apply("Identity", input))


def leaky_relu(input: TensorLike, negative_slope: float = 0.01) -> Tensor:
    return _single(
        apply(
            "LeakyRelu",
            input,
            attributes={"alpha": float(negative_slope)},
        )
    )


def gelu(input: TensorLike, approximate: str = "none") -> Tensor:
    if approximate not in {"none", "tanh"}:
        raise ValueError("approximate must be 'none' or 'tanh'")
    return _single(apply("Gelu", input, attributes={"approximate": approximate}))


def log(input: TensorLike) -> Tensor:
    return _single(apply("Log", input))


def mul(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("Mul", left, right))


def neg(input: TensorLike) -> Tensor:
    return _single(apply("Neg", input))


def pow(base: TensorLike, exponent: TensorLike) -> Tensor:
    return _single(apply("Pow", base, exponent))


def reciprocal(input: TensorLike) -> Tensor:
    return _single(apply("Reciprocal", input))


def relu(input: TensorLike) -> Tensor:
    return _single(apply("Relu", input))


def sigmoid(input: TensorLike) -> Tensor:
    return _single(apply("Sigmoid", input))


def swish(input: TensorLike, alpha: float = 1.0) -> Tensor:
    return _single(apply("Swish", input, attributes={"alpha": float(alpha)}))


def silu(input: TensorLike) -> Tensor:
    return swish(input)


def sign(input: TensorLike) -> Tensor:
    return _single(apply("Sign", input))


def sin(input: TensorLike) -> Tensor:
    return _single(apply("Sin", input))


def sqrt(input: TensorLike) -> Tensor:
    return _single(apply("Sqrt", input))


def sub(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("Sub", left, right))


def tanh(input: TensorLike) -> Tensor:
    return _single(apply("Tanh", input))


def where(
    condition: TensorLike,
    left: TensorLike,
    right: TensorLike,
) -> Tensor:
    """Select elements from two broadcastable tensors. Use ff.cond to skip a branch."""
    return _single(apply("Where", condition, left, right))


def einsum(equation: str, *operands: TensorLike) -> Tensor:
    """Contract tensors with an Einstein summation equation, including ellipses."""
    if not operands:
        raise ValueError("einsum requires at least one operand")
    # ORT requires an output ellipsis whenever an input contains one.
    inputs, arrow, output = equation.partition("->")
    if arrow and "..." in inputs and "..." not in output:
        from firefly.ir import ShapeInferenceError
        from firefly.ir.einsum import parse_equation

        shapes = tuple(
            x.shape if isinstance(x, Tensor) else np.shape(x) for x in operands
        )
        try:
            equation = parse_equation(equation, shapes).explicit
        except ValueError as error:
            raise ShapeInferenceError(f"Einsum: {error}.") from error
    return _single(apply("Einsum", *operands, attributes={"equation": equation}))


def matmul(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("MatMul", left, right))


def linear(
    input: TensorLike,
    weight: TensorLike,
    bias: TensorLike | None = None,
) -> Tensor:
    """Transform the last input axis with weight shaped (out_features, in_features)."""
    input_placement = input.placement if isinstance(input, Tensor) else None
    weight_tensor = _tensor_operand(weight, input_placement)
    if weight_tensor.ndim != 2:
        raise ValueError(
            f"linear weight must have rank 2, received shape {weight_tensor.shape}."
        )
    output = matmul(input, transpose(weight_tensor, (1, 0)))
    return output if bias is None else add(output, bias)


def gemm(
    input: TensorLike,
    weight: TensorLike,
    bias: TensorLike | None = None,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    transpose_input: bool = False,
    transpose_weight: bool = False,
) -> Tensor:
    return _single(
        apply(
            "Gemm",
            input,
            weight,
            bias,
            attributes={
                "alpha": float(alpha),
                "beta": float(beta),
                "transA": int(transpose_input),
                "transB": int(transpose_weight),
            },
        )
    )


def conv(
    input: TensorLike,
    weight: TensorLike,
    bias: TensorLike | None = None,
    *,
    auto_pad: str = "NOTSET",
    dilations: Sequence[int] | None = None,
    group: int = 1,
    kernel_shape: Sequence[int] | None = None,
    pads: Sequence[int] | None = None,
    strides: Sequence[int] | None = None,
) -> Tensor:
    attributes = _spatial_attributes(
        auto_pad=auto_pad,
        dilations=dilations,
        group=group,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
    )
    return _single(apply("Conv", input, weight, bias, attributes=attributes))


def conv_transpose(
    input: TensorLike,
    weight: TensorLike,
    bias: TensorLike | None = None,
    *,
    auto_pad: str = "NOTSET",
    dilations: Sequence[int] | None = None,
    group: int = 1,
    kernel_shape: Sequence[int] | None = None,
    output_padding: Sequence[int] | None = None,
    output_shape: Sequence[int] | None = None,
    pads: Sequence[int] | None = None,
    strides: Sequence[int] | None = None,
) -> Tensor:
    attributes = _spatial_attributes(
        auto_pad=auto_pad,
        dilations=dilations,
        group=group,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
    )
    if output_padding is not None:
        attributes["output_padding"] = tuple(output_padding)
    if output_shape is not None:
        attributes["output_shape"] = tuple(output_shape)
    return _single(apply("ConvTranspose", input, weight, bias, attributes=attributes))


def average_pool(
    input: TensorLike,
    kernel_shape: Sequence[int],
    *,
    auto_pad: str = "NOTSET",
    ceil_mode: bool = False,
    count_include_pad: bool = False,
    dilations: Sequence[int] | None = None,
    pads: Sequence[int] | None = None,
    strides: Sequence[int] | None = None,
) -> Tensor:
    attributes = _pool_attributes(
        kernel_shape,
        auto_pad=auto_pad,
        ceil_mode=ceil_mode,
        dilations=dilations,
        pads=pads,
        strides=strides,
    )
    attributes["count_include_pad"] = int(count_include_pad)
    return _single(apply("AveragePool", input, attributes=attributes))


def global_average_pool(input: TensorLike) -> Tensor:
    return _single(apply("GlobalAveragePool", input))


def max_pool(
    input: TensorLike,
    kernel_shape: Sequence[int],
    *,
    auto_pad: str = "NOTSET",
    ceil_mode: bool = False,
    dilations: Sequence[int] | None = None,
    pads: Sequence[int] | None = None,
    strides: Sequence[int] | None = None,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    outputs = apply(
        "MaxPool",
        input,
        attributes=_pool_attributes(
            kernel_shape,
            auto_pad=auto_pad,
            ceil_mode=ceil_mode,
            dilations=dilations,
            pads=pads,
            strides=strides,
        ),
        output_count=2 if return_indices else 1,
    )
    if return_indices:
        return type_cast(tuple[Tensor, Tensor], outputs)
    return _single(outputs)


def max_unpool(
    input: TensorLike,
    indices: TensorLike,
    kernel_shape: Sequence[int],
    *,
    output_shape: TensorLike | None = None,
    pads: Sequence[int] | None = None,
    strides: Sequence[int] | None = None,
) -> Tensor:
    attributes: dict[str, AttributeValue] = {
        "kernel_shape": tuple(kernel_shape),
    }
    if pads is not None:
        attributes["pads"] = tuple(pads)
    if strides is not None:
        attributes["strides"] = tuple(strides)
    return _single(
        apply(
            "MaxUnpool",
            input,
            indices,
            output_shape,
            attributes=attributes,
        )
    )


def batch_normalization(
    input: TensorLike,
    scale: TensorLike,
    bias: TensorLike,
    running_mean: TensorLike,
    running_variance: TensorLike,
    *,
    epsilon: float = 1e-5,
    momentum: float = 0.9,
    training: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    outputs = apply(
        "BatchNormalization",
        input,
        scale,
        bias,
        running_mean,
        running_variance,
        attributes={
            "epsilon": float(epsilon),
            "momentum": float(momentum),
            "training_mode": int(training),
        },
        output_count=3 if training else 1,
    )
    if training:
        return type_cast(tuple[Tensor, Tensor, Tensor], outputs)
    return _single(outputs)


@overload
def dropout(
    input: TensorLike,
    probability: float = 0.5,
    *,
    training: bool = True,
    return_mask: Literal[False] = False,
    seed: int | None = None,
) -> Tensor: ...


@overload
def dropout(
    input: TensorLike,
    probability: float = 0.5,
    *,
    training: bool = True,
    return_mask: Literal[True],
    seed: int | None = None,
) -> tuple[Tensor, Tensor]: ...


def dropout(
    input: TensorLike,
    probability: float = 0.5,
    *,
    training: bool = True,
    return_mask: bool = False,
    seed: int | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Apply dropout and optionally return the output and boolean mask.

    Pass training=False for inference. A fixed seed repeats the same mask.
    """
    attributes: dict[str, AttributeValue] = {}
    if seed is not None:
        attributes["seed"] = seed
    outputs = apply(
        "Dropout",
        input,
        probability,
        training,
        attributes=attributes,
        output_count=2 if return_mask else 1,
    )
    if return_mask:
        return type_cast(tuple[Tensor, Tensor], outputs)
    return _single(outputs)


def layer_normalization(
    input: TensorLike,
    scale: TensorLike,
    bias: TensorLike | None = None,
    *,
    axis: int = -1,
    epsilon: float = 1e-5,
) -> Tensor:
    return _single(
        apply(
            "LayerNormalization",
            input,
            scale,
            bias,
            attributes={"axis": axis, "epsilon": float(epsilon)},
        )
    )


def rms_norm(
    input: TensorLike,
    normalized_shape: int | Sequence[int],
    weight: TensorLike | None = None,
    *,
    epsilon: float | None = None,
) -> Tensor:
    value = _tensor_operand(
        input, weight.placement if isinstance(weight, Tensor) else None
    )
    dimensions = (
        (normalized_shape,)
        if isinstance(normalized_shape, int)
        else tuple(normalized_shape)
    )
    if not dimensions or any(
        type(dimension) is not int or dimension <= 0 for dimension in dimensions
    ):
        raise ValueError("normalized_shape must contain positive integers")
    if len(dimensions) > value.ndim or value.shape[-len(dimensions) :] != dimensions:
        raise ValueError(
            f"Expected trailing dimensions {dimensions}, received shape {value.shape}."
        )
    resolved_epsilon = (
        float(np.finfo(np.dtype(value.dtype.value)).eps)
        if epsilon is None
        else float(epsilon)
    )
    if not np.isfinite(resolved_epsilon) or resolved_epsilon < 0:
        raise ValueError("epsilon must be a finite non-negative number")
    if weight is None:
        weight = np.ones(dimensions, dtype=value.dtype.value)
    return _single(
        apply(
            "RMSNormalization",
            value,
            weight,
            attributes={
                "axis": -len(dimensions),
                "epsilon": resolved_epsilon,
                "stash_type": 11 if value.dtype == DType.FLOAT64 else 1,
            },
        )
    )


def group_norm(
    input: TensorLike,
    num_groups: int,
    weight: TensorLike | None = None,
    bias: TensorLike | None = None,
    eps: float = 1e-5,
) -> Tensor:
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be a finite non-negative number")
    value = _tensor_operand(
        input,
        _common_placement(
            tuple(t for t in (input, weight, bias) if isinstance(t, Tensor))
        ),
    )
    if value.ndim < 2:
        raise ValueError("GroupNorm requires a batch and channel dimension")
    channels = value.shape[1]
    return _single(
        apply(
            "GroupNormalization",
            value,
            np.ones(channels, dtype=value.dtype.value) if weight is None else weight,
            np.zeros(channels, dtype=value.dtype.value) if bias is None else bias,
            attributes={
                "num_groups": num_groups,
                "epsilon": float(eps),
                "stash_type": 11 if value.dtype == DType.FLOAT64 else 1,
            },
        )
    )


def rotary_embedding(
    input: TensorLike,
    cos_cache: TensorLike,
    sin_cache: TensorLike,
    position_ids: TensorLike | None = None,
    *,
    interleaved: bool = False,
    rotary_embedding_dim: int = 0,
    num_heads: int | None = None,
) -> Tensor:
    attributes = {
        "interleaved": int(interleaved),
        "rotary_embedding_dim": rotary_embedding_dim,
    }
    if num_heads is not None:
        attributes["num_heads"] = num_heads
    args = () if position_ids is None else (position_ids,)
    return _single(
        apply(
            "RotaryEmbedding", input, cos_cache, sin_cache, *args, attributes=attributes
        )
    )


@overload
def attention(
    query: TensorLike,
    key: TensorLike,
    value: TensorLike,
    attn_mask: TensorLike | None = None,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    q_num_heads: int | None = None,
    kv_num_heads: int | None = None,
    past_key: TensorLike | None = None,
    past_value: TensorLike | None = None,
    return_cache: Literal[False] = False,
) -> Tensor: ...


@overload
def attention(
    query: TensorLike,
    key: TensorLike,
    value: TensorLike,
    attn_mask: TensorLike | None = None,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    q_num_heads: int | None = None,
    kv_num_heads: int | None = None,
    past_key: TensorLike | None = None,
    past_value: TensorLike | None = None,
    return_cache: Literal[True],
) -> tuple[Tensor, Tensor, Tensor]: ...


def attention(
    query: TensorLike,
    key: TensorLike,
    value: TensorLike,
    attn_mask: TensorLike | None = None,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    q_num_heads: int | None = None,
    kv_num_heads: int | None = None,
    past_key: TensorLike | None = None,
    past_value: TensorLike | None = None,
    return_cache: bool = False,
) -> Tensor | tuple[Tensor, Tensor, Tensor]:
    """ONNX Attention. Optionally return the concatenated key and value caches."""
    attributes: dict[str, AttributeValue] = {
        "is_causal": int(is_causal),
        "qk_matmul_output_mode": 3,
    }
    if scale is not None:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        attributes["scale"] = float(scale)
    if q_num_heads is not None:
        attributes["q_num_heads"] = q_num_heads
    if kv_num_heads is not None:
        attributes["kv_num_heads"] = kv_num_heads
    optional = [attn_mask, past_key, past_value]
    while optional and optional[-1] is None:
        optional.pop()
    result = apply(
        "Attention",
        query,
        key,
        value,
        *optional,
        attributes=attributes,
        output_count=3 if return_cache else 1,
    )
    if isinstance(result, Tensor):
        return result
    return result[0], result[1], result[2]


def log_softmax(input: TensorLike, axis: int = -1) -> Tensor:
    return _single(apply("LogSoftmax", input, attributes={"axis": axis}))


def softmax(input: TensorLike, axis: int = -1) -> Tensor:
    return _single(apply("Softmax", input, attributes={"axis": axis}))


def softmax_cross_entropy_loss(
    scores: TensorLike,
    labels: TensorLike,
    weight: TensorLike | None = None,
    *,
    ignore_index: int | None = None,
    reduction: str = "mean",
    return_log_prob: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    attributes: dict[str, AttributeValue] = {"reduction": reduction}
    if ignore_index is not None:
        attributes["ignore_index"] = ignore_index
    outputs = apply(
        "SoftmaxCrossEntropyLoss",
        scores,
        labels,
        weight,
        attributes=attributes,
        output_count=2 if return_log_prob else 1,
    )
    if return_log_prob:
        return type_cast(tuple[Tensor, Tensor], outputs)
    return _single(outputs)


def cross_entropy(
    input: TensorLike,
    target: TensorLike,
    weight: TensorLike | None = None,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> Tensor:
    """Compute classification loss from logits and integer class indices.

    For logits shaped (N, C, ...), supply targets shaped (N, ...). Use
    reduction='none', 'sum' or 'mean'. Label smoothing must be zero.
    """
    if label_smoothing != 0:
        raise ValueError("label_smoothing is not supported in firefly v1")
    return _single(
        softmax_cross_entropy_loss(
            input,
            target,
            weight,
            ignore_index=ignore_index,
            reduction=_validate_reduction(reduction),
        )
    )


def mse_loss(
    input: TensorLike,
    target: TensorLike,
    *,
    reduction: str = "mean",
) -> Tensor:
    losses = pow(sub(input, target), 2.0)
    return _reduce_loss(losses, reduction)


def l1_loss(
    input: TensorLike,
    target: TensorLike,
    *,
    reduction: str = "mean",
) -> Tensor:
    losses = abs(sub(input, target))
    return _reduce_loss(losses, reduction)


def reduce_log_sum_exp(
    input: TensorLike,
    axis: int | Sequence[int] | Tensor | None = None,
    *,
    keepdims: bool = True,
) -> Tensor:
    return _reduce("ReduceLogSumExp", input, axis, keepdims)


def reduce_max(
    input: TensorLike,
    axis: int | Sequence[int] | Tensor | None = None,
    *,
    keepdims: bool = True,
) -> Tensor:
    return _reduce("ReduceMax", input, axis, keepdims)


def reduce_mean(
    input: TensorLike,
    axis: int | Sequence[int] | Tensor | None = None,
    *,
    keepdims: bool = True,
) -> Tensor:
    return _reduce("ReduceMean", input, axis, keepdims)


def reduce_sum(
    input: TensorLike,
    axis: int | Sequence[int] | Tensor | None = None,
    *,
    keepdims: bool = False,
) -> Tensor:
    return _reduce("ReduceSum", input, axis, keepdims)


def concat(inputs: Sequence[TensorLike], axis: int = 0) -> Tensor:
    """Join tensors along an existing axis. Use ff.stack to insert a new one."""
    if not inputs:
        raise ValueError("concat requires at least one input.")
    return _single(apply("Concat", *inputs, attributes={"axis": axis}))


def expand(input: TensorLike, shape: TensorLike) -> Tensor:
    return _single(apply("Expand", input, shape))


def flatten(input: TensorLike, start_axis: int = 1) -> Tensor:
    """Return a matrix by combining dimensions before and after the axis split."""
    return _single(apply("Flatten", input, attributes={"axis": start_axis}))


def gather(input: TensorLike, indices: TensorLike, axis: int = 0) -> Tensor:
    return _single(apply("Gather", input, indices, attributes={"axis": axis}))


def embedding(input: TensorLike, weight: TensorLike) -> Tensor:
    return gather(weight, input, axis=0)


def gather_elements(
    input: TensorLike,
    indices: TensorLike,
    axis: int = 0,
) -> Tensor:
    return _single(apply("GatherElements", input, indices, attributes={"axis": axis}))


def gather_nd(
    input: TensorLike,
    indices: TensorLike,
    *,
    batch_dims: int = 0,
) -> Tensor:
    return _single(
        apply(
            "GatherND",
            input,
            indices,
            attributes={"batch_dims": batch_dims},
        )
    )


def resize(
    input: TensorLike,
    *,
    sizes: Sequence[int] | None = None,
    scales: Sequence[float] | None = None,
    axes: Sequence[int] | None = None,
    mode: str = "nearest",
    coordinate_transformation_mode: str = "half_pixel",
    nearest_mode: str = "round_prefer_floor",
) -> Tensor:
    """Resize the selected axes, defaulting to all dimensions."""
    if (sizes is None) == (scales is None):
        raise ValueError("Provide exactly one of sizes or scales.")
    if sizes is not None and any(type(dim) is not int for dim in sizes):
        raise TypeError("sizes must contain integers.")
    attributes: dict[str, AttributeValue] = {
        "mode": mode,
        "coordinate_transformation_mode": coordinate_transformation_mode,
        "nearest_mode": nearest_mode,
    }
    if axes is not None:
        attributes["axes"] = tuple(axes)
    return _single(
        apply(
            "Resize",
            input,
            None,
            None if scales is None else np.asarray(scales, dtype=np.float32),
            None if sizes is None else np.asarray(sizes, dtype=np.int64),
            attributes=attributes,
        )
    )


def grid_sample(
    input: TensorLike,
    grid: TensorLike,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> Tensor:
    """Sample images or volumes at normalized (x, y[, z]) coordinates.

    ONNX nearest sampling rounds coordinates to even before reflection.
    """
    if type(align_corners) is not bool:
        raise TypeError("align_corners must be a bool.")
    mode = {"bilinear": "linear", "bicubic": "cubic"}.get(mode, mode)
    return _single(
        apply(
            "GridSample",
            input,
            grid,
            attributes={
                "mode": mode,
                "padding_mode": padding_mode,
                "align_corners": int(align_corners),
            },
        )
    )


def pad(
    input: TensorLike,
    pads: TensorLike,
    *,
    value: TensorLike | None = None,
    axes: TensorLike | None = None,
    mode: str = "constant",
) -> Tensor:
    return _single(
        apply(
            "Pad",
            input,
            pads,
            value,
            axes,
            attributes={"mode": mode},
        )
    )


def reshape(
    input: TensorLike,
    shape: TensorLike,
    *,
    allow_zero: bool = False,
) -> Tensor:
    """Infer one dimension with -1. By default 0 copies the matching input size."""
    return _single(
        apply(
            "Reshape",
            input,
            shape,
            attributes={"allowzero": int(allow_zero)},
        )
    )


def scatter_elements(
    input: TensorLike,
    indices: TensorLike,
    updates: TensorLike,
    *,
    axis: int = 0,
    reduction: str = "none",
) -> Tensor:
    return _single(
        apply(
            "ScatterElements",
            input,
            indices,
            updates,
            attributes={"axis": axis, "reduction": reduction},
        )
    )


def scatter_nd(
    input: TensorLike,
    indices: TensorLike,
    updates: TensorLike,
    *,
    reduction: str = "none",
) -> Tensor:
    return _single(
        apply(
            "ScatterND",
            input,
            indices,
            updates,
            attributes={"reduction": reduction},
        )
    )


def shape(
    input: TensorLike,
    *,
    start: int = 0,
    end: int | None = None,
) -> Tensor:
    attributes: dict[str, AttributeValue] = {"start": start}
    if end is not None:
        attributes["end"] = end
    return _single(apply("Shape", input, attributes=attributes))


def size(input: TensorLike) -> Tensor:
    return _single(apply("Size", input))


def slice(
    input: TensorLike,
    starts: TensorLike,
    ends: TensorLike,
    *,
    axes: TensorLike | None = None,
    steps: TensorLike | None = None,
) -> Tensor:
    return _single(apply("Slice", input, starts, ends, axes, steps))


def split(
    input: TensorLike,
    split_size_or_sections: TensorLike | None = None,
    *,
    axis: int = 0,
    sections: int | None = None,
) -> tuple[Tensor, ...]:
    """Split an axis by explicit sizes or pass sections for a number of outputs."""
    if sections is None:
        if isinstance(split_size_or_sections, Tensor):
            if split_size_or_sections.ndim != 1:
                raise ValueError("split sections Tensor must have rank 1.")
            sections = split_size_or_sections.shape[0]
        elif split_size_or_sections is not None:
            sections = len(np.asarray(split_size_or_sections))
        else:
            raise ValueError("split requires sections or explicit split sizes.")
    attributes: dict[str, AttributeValue] = {"axis": axis}
    if split_size_or_sections is None:
        attributes["num_outputs"] = sections
        return _multiple(
            apply("Split", input, attributes=attributes, output_count=sections)
        )
    return _multiple(
        apply(
            "Split",
            input,
            split_size_or_sections,
            attributes=attributes,
            output_count=sections,
        )
    )


def squeeze(
    input: TensorLike,
    axes: int | Sequence[int] | Tensor | None = None,
) -> Tensor:
    return _single(apply("Squeeze", input, _axes_input(axes)))


def transpose(
    input: TensorLike,
    axes: Sequence[int] | None = None,
) -> Tensor:
    """Permute axes using a full permutation. Omitting axes reverses their order."""
    attributes: dict[str, AttributeValue] = {}
    if axes is not None:
        attributes["perm"] = tuple(axes)
    return _single(apply("Transpose", input, attributes=attributes))


def unsqueeze(
    input: TensorLike,
    axes: int | Sequence[int] | Tensor,
) -> Tensor:
    return _single(apply("Unsqueeze", input, _axes_input(axes)))


def and_(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("And", left, right))


def constant_of_shape(
    shape: TensorLike,
    *,
    value: npt.ArrayLike | None = None,
) -> Tensor:
    attributes: dict[str, AttributeValue] = {}
    if value is not None:
        attributes["value"] = np.asarray(value)
    return _single(apply("ConstantOfShape", shape, attributes=attributes))


def equal(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("Equal", left, right))


def greater(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("Greater", left, right))


def less(left: TensorLike, right: TensorLike) -> Tensor:
    return _single(apply("Less", left, right))


def not_(input: TensorLike) -> Tensor:
    return _single(apply("Not", input))


def one_hot(
    indices: TensorLike,
    depth: TensorLike,
    values: TensorLike,
    *,
    axis: int = -1,
) -> Tensor:
    return _single(
        apply(
            "OneHot",
            indices,
            depth,
            values,
            attributes={"axis": axis},
        )
    )


def topk(
    input: TensorLike,
    k: int | Tensor,
    *,
    axis: int = -1,
    largest: bool = True,
    sorted: bool = True,
) -> tuple[Tensor, Tensor]:
    """Return (values, int64 indices) along axis, largest first by default."""
    k_input: TensorLike = np.asarray([k], dtype=np.int64) if type(k) is int else k
    return type_cast(
        tuple[Tensor, Tensor],
        apply(
            "TopK",
            input,
            k_input,
            attributes={
                "axis": axis,
                "largest": int(largest),
                "sorted": int(sorted),
            },
            output_count=2,
        ),
    )


def cumsum(
    input: TensorLike,
    axis: TensorLike,
    *,
    exclusive: bool = False,
    reverse: bool = False,
) -> Tensor:
    return _single(
        apply(
            "CumSum",
            input,
            axis,
            attributes={
                "exclusive": int(exclusive),
                "reverse": int(reverse),
            },
        )
    )


def quantize_linear(
    input: TensorLike,
    scale: TensorLike,
    zero_point: TensorLike | None = None,
    *,
    axis: int = 1,
    output_dtype: int = 0,
) -> Tensor:
    return _single(
        apply(
            "QuantizeLinear",
            input,
            scale,
            zero_point,
            attributes={"axis": axis, "output_dtype": output_dtype},
        )
    )


def dequantize_linear(
    input: TensorLike,
    scale: TensorLike,
    zero_point: TensorLike | None = None,
    *,
    axis: int = 1,
) -> Tensor:
    return _single(
        apply(
            "DequantizeLinear",
            input,
            scale,
            zero_point,
            attributes={"axis": axis},
        )
    )


def dynamic_quantize_linear(
    input: TensorLike,
) -> tuple[Tensor, Tensor, Tensor]:
    return type_cast(
        tuple[Tensor, Tensor, Tensor],
        apply("DynamicQuantizeLinear", input, output_count=3),
    )


def matmul_integer(
    left: TensorLike,
    right: TensorLike,
    left_zero_point: TensorLike | None = None,
    right_zero_point: TensorLike | None = None,
) -> Tensor:
    return _single(
        apply(
            "MatMulInteger",
            left,
            right,
            left_zero_point,
            right_zero_point,
        )
    )


def qlinear_matmul(
    left: TensorLike,
    left_scale: TensorLike,
    left_zero_point: TensorLike,
    right: TensorLike,
    right_scale: TensorLike,
    right_zero_point: TensorLike,
    output_scale: TensorLike,
    output_zero_point: TensorLike,
) -> Tensor:
    return _single(
        apply(
            "QLinearMatMul",
            left,
            left_scale,
            left_zero_point,
            right,
            right_scale,
            right_zero_point,
            output_scale,
            output_zero_point,
        )
    )


def qlinear_conv(
    input: TensorLike,
    input_scale: TensorLike,
    input_zero_point: TensorLike,
    weight: TensorLike,
    weight_scale: TensorLike,
    weight_zero_point: TensorLike,
    output_scale: TensorLike,
    output_zero_point: TensorLike,
    bias: TensorLike | None = None,
    *,
    auto_pad: str = "NOTSET",
    dilations: Sequence[int] | None = None,
    group: int = 1,
    kernel_shape: Sequence[int] | None = None,
    pads: Sequence[int] | None = None,
    strides: Sequence[int] | None = None,
) -> Tensor:
    return _single(
        apply(
            "QLinearConv",
            input,
            input_scale,
            input_zero_point,
            weight,
            weight_scale,
            weight_zero_point,
            output_scale,
            output_zero_point,
            bias,
            attributes=_spatial_attributes(
                auto_pad=auto_pad,
                dilations=dilations,
                group=group,
                kernel_shape=kernel_shape,
                pads=pads,
                strides=strides,
            ),
        )
    )


def _normalize_inputs(
    op_type: str,
    inputs: Sequence[FunctionalInput],
) -> list[Tensor | None]:
    operator = OPERATOR_REGISTRY[op_type]
    placement = _common_placement(
        tuple(value for value in inputs if isinstance(value, Tensor))
    )
    dtype_bindings: dict[str, DType] = {}
    for index, value in enumerate(inputs):
        if isinstance(value, Tensor):
            formal = _formal_at(operator.inputs, index)
            dtype_bindings.setdefault(formal.type_parameter, value.dtype)
        elif value is not None:
            explicit_dtype = _explicit_input_dtype(value)
            if explicit_dtype is not None:
                formal = _formal_at(operator.inputs, index)
                dtype_bindings.setdefault(formal.type_parameter, explicit_dtype)

    normalized: list[Tensor | None] = []
    for index, value in enumerate(inputs):
        if value is None:
            normalized.append(None)
        elif isinstance(value, Tensor):
            normalized.append(value)
        else:
            formal = _formal_at(operator.inputs, index)
            dtype = _explicit_input_dtype(value)
            if dtype is None:
                dtype = dtype_bindings.get(formal.type_parameter)
            tensor = Tensor._constant(value, placement, dtype=dtype)
            normalized.append(tensor)
    return normalized


def _explicit_input_dtype(value: npt.ArrayLike) -> DType | None:
    if isinstance(value, (np.ndarray, np.generic)):
        return normalize_dtype(np.asarray(value).dtype)
    return None


def _formal_at(
    formals: Sequence[ValueSchema],
    index: int,
) -> ValueSchema:
    return formals[index] if index < len(formals) else formals[-1]


def _common_placement(inputs: Sequence[Tensor | None]) -> Placement:
    placements = {value.placement for value in inputs if isinstance(value, Tensor)}
    if not placements:
        return get_default_device()
    if len(placements) > 1:
        names = sorted(str(placement) for placement in placements)
        raise ValueError(
            "Cannot combine tensors on mixed placements "
            + " and ".join(repr(name) for name in names)
            + ". Use .to(...) for an explicit transfer."
        )
    return next(iter(placements))


def _inference_input(value: Tensor | None) -> Value | Initializer | None:
    if value is None:
        return None
    leaf = value._expression.leaf
    if leaf is not None and leaf.initializer:
        return _inference_initializer(leaf)
    return value.value


def _single(value: Tensor | tuple[Tensor, ...]) -> Tensor:
    if isinstance(value, Tensor):
        return value
    if len(value) != 1:
        raise RuntimeError(f"Expected one operator output, received {len(value)}.")
    return value[0]


def _tensor_operand(
    value: TensorLike,
    placement: Placement | None = None,
) -> Tensor:
    if isinstance(value, Tensor):
        return value
    return Tensor._constant(value, placement or get_default_device())


def _validate_reduction(reduction: str) -> str:
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    return reduction


def _reduce_loss(losses: Tensor, reduction: str) -> Tensor:
    resolved = _validate_reduction(reduction)
    if resolved == "none":
        return losses
    if resolved == "sum":
        return reduce_sum(losses)
    return reduce_mean(losses, keepdims=False)


def _multiple(value: Tensor | tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    if isinstance(value, Tensor):
        return (value,)
    return value


def _axes_input(
    axes: int | Sequence[int] | Tensor | None,
) -> Tensor | npt.ArrayLike | None:
    if axes is None or isinstance(axes, Tensor):
        return axes
    if isinstance(axes, int):
        return np.asarray([axes], dtype=np.int64)
    return np.asarray(tuple(axes), dtype=np.int64)


def _reduce(
    op_type: str,
    input: TensorLike,
    axis: int | Sequence[int] | Tensor | None,
    keepdims: bool,
) -> Tensor:
    return _single(
        apply(
            op_type,
            input,
            _axes_input(axis),
            attributes={"keepdims": int(keepdims)},
        )
    )


def _spatial_attributes(
    *,
    auto_pad: str,
    dilations: Sequence[int] | None,
    group: int,
    kernel_shape: Sequence[int] | None,
    pads: Sequence[int] | None,
    strides: Sequence[int] | None,
) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {
        "auto_pad": auto_pad,
        "group": group,
    }
    optional = {
        "dilations": dilations,
        "kernel_shape": kernel_shape,
        "pads": pads,
        "strides": strides,
    }
    attributes.update(
        (name, tuple(value)) for name, value in optional.items() if value is not None
    )
    return attributes


def _pool_attributes(
    kernel_shape: Sequence[int],
    *,
    auto_pad: str,
    ceil_mode: bool,
    dilations: Sequence[int] | None,
    pads: Sequence[int] | None,
    strides: Sequence[int] | None,
) -> dict[str, AttributeValue]:
    attributes = _spatial_attributes(
        auto_pad=auto_pad,
        dilations=dilations,
        group=1,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
    )
    del attributes["group"]
    attributes["ceil_mode"] = int(ceil_mode)
    return attributes


def _snake_case(value: str) -> str:
    characters: list[str] = []
    for index, character in enumerate(value):
        if character.isupper() and index:
            characters.append("_")
        characters.append(character.lower())
    return "".join(characters)
