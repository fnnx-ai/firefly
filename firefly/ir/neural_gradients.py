from math import pi, sqrt

import numpy as np

from firefly.dtypes import DType
from firefly.ir.gradients import (
    BackwardGraphBuilder,
    InputGradients,
    OutputGradients,
    _float_attribute,
    _input,
    _int_attribute,
    _op,
    _reduce_mean,
    _reduce_sum,
    _string_attribute,
    _upstream,
)
from firefly.ir.model import Node, Shape, Value


def swish_gradient(
    builder: BackwardGraphBuilder, node: Node, gradients: OutputGradients
) -> InputGradients:
    x = _input(node, 0)
    alpha = builder.scalar(_float_attribute(node, "alpha", 1.0), x)
    sigmoid = _op(builder, "Sigmoid", _op(builder, "Mul", x, alpha))
    complement = _op(builder, "Sub", builder.scalar(1, x), sigmoid)
    slope = _op(builder, "Mul", _op(builder, "Mul", node.outputs[0], alpha), complement)
    derivative = _op(builder, "Add", sigmoid, slope)
    return (_op(builder, "Mul", _upstream(gradients), derivative),)


def gelu_gradient(
    builder: BackwardGraphBuilder, node: Node, gradients: OutputGradients
) -> InputGradients:
    x = _input(node, 0)
    square = _op(builder, "Mul", x, x)
    one = builder.scalar(1, x)
    scale = builder.scalar(sqrt(2 / pi), x)
    if _string_attribute(node, "approximate", "none") == "tanh":
        quadratic = _op(builder, "Mul", builder.scalar(0.044715, x), square)
        inner = _op(builder, "Mul", x, _op(builder, "Add", one, quadratic))
        activation = _op(builder, "Tanh", _op(builder, "Mul", scale, inner))
        slope = _op(builder, "Sub", one, _op(builder, "Mul", activation, activation))
        correction = _op(builder, "Mul", builder.scalar(3, x), quadratic)
        slope = _op(builder, "Mul", slope, _op(builder, "Add", one, correction))
    else:
        activation = _op(
            builder, "Erf", _op(builder, "Div", x, builder.scalar(sqrt(2), x))
        )
        slope = _op(
            builder, "Exp", _op(builder, "Mul", square, builder.scalar(-0.5, x))
        )
    second = _op(builder, "Mul", _op(builder, "Mul", x, scale), slope)
    total = _op(builder, "Add", _op(builder, "Add", one, activation), second)
    return (
        _op(
            builder,
            "Mul",
            _upstream(gradients),
            _op(builder, "Mul", total, builder.scalar(0.5, x)),
        ),
    )


def _reshape(builder: BackwardGraphBuilder, value: Value, shape: Shape) -> Value:
    if value.shape == shape:
        return value
    return _op(
        builder,
        "Reshape",
        value,
        builder.shape_value(shape),
        attributes={"allowzero": 1},
    )


def _normalize(
    builder: BackwardGraphBuilder,
    node: Node,
    source: Value,
    axes: Shape,
    upstream: Value,
) -> tuple[Value, Value]:
    centered = source
    if node.op_type == "GroupNormalization":
        mean = _reduce_mean(builder, source, axes, keepdims=True)
        centered = _op(builder, "Sub", source, mean)
    epsilon = builder.scalar(_float_attribute(node, "epsilon", 1e-5), source)
    square = _op(builder, "Mul", centered, centered)
    moment = _reduce_mean(builder, square, axes, keepdims=True)
    denominator = _op(builder, "Sqrt", _op(builder, "Add", moment, epsilon))
    normalized = _op(builder, "Div", centered, denominator)
    projection = _reduce_mean(
        builder, _op(builder, "Mul", upstream, normalized), axes, keepdims=True
    )
    if node.op_type == "GroupNormalization":
        mean = _reduce_mean(builder, upstream, axes, keepdims=True)
        upstream = _op(builder, "Sub", upstream, mean)
    numerator = _op(
        builder, "Sub", upstream, _op(builder, "Mul", normalized, projection)
    )
    return _op(builder, "Div", numerator, denominator), normalized


def normalization_gradient(
    builder: BackwardGraphBuilder, node: Node, gradients: OutputGradients
) -> InputGradients:
    x, scale = _input(node, 0), _input(node, 1)
    dy = _upstream(gradients)
    grouped = node.op_type == "GroupNormalization"
    if grouped:
        groups = _int_attribute(node, "num_groups", 1)
        shape = (x.shape[0], groups, x.shape[1] // groups, *x.shape[2:])
        scale = _reshape(builder, scale, (1, x.shape[1], *(1 for _ in x.shape[2:])))
        axis = 2
    else:
        shape = x.shape
        axis = _int_attribute(node, "axis", -1) % len(shape)
    stash = _int_attribute(node, "stash_type", 1)
    source = _op(builder, "Cast", _reshape(builder, x, shape), attributes={"to": stash})
    upstream = _reshape(builder, _op(builder, "Mul", dy, scale), shape)
    dx, normalized = _normalize(
        builder,
        node,
        source,
        tuple(range(axis, len(shape))),
        builder.cast_like(upstream, source),
    )
    dx = builder.cast_like(_reshape(builder, dx, x.shape), x)
    output = builder.cast_like(_reshape(builder, normalized, x.shape), dy)
    ds = builder.unbroadcast(_op(builder, "Mul", dy, output), scale)
    if grouped:
        return (
            dx,
            builder.reshape_like(ds, _input(node, 1)),
            _reduce_sum(builder, dy, (0, *range(2, len(x.shape)))),
        )
    return dx, ds


def _heads(
    builder: BackwardGraphBuilder, node: Node, value: Value, attribute: str
) -> Value:
    if len(value.shape) == 4:
        return value
    batch, length, hidden = value.shape
    heads = _int_attribute(node, attribute, 1)
    shaped = _reshape(builder, value, (batch, length, heads, hidden // heads))
    return _op(builder, "Transpose", shaped, attributes={"perm": (0, 2, 1, 3)})


def _restore_heads(
    builder: BackwardGraphBuilder, gradient: Value, like: Value
) -> Value:
    if len(like.shape) == 4:
        return gradient
    flat = _op(builder, "Transpose", gradient, attributes={"perm": (0, 2, 1, 3)})
    return builder.reshape_like(flat, like)


def _pairs(
    builder: BackwardGraphBuilder, node: Node, value: Value, half: int
) -> tuple[Value, Value]:
    heads = _heads(builder, node, value, "num_heads")
    result: list[Value] = []
    interleaved = _int_attribute(node, "interleaved", 0)
    for i in range(2):
        indices = np.arange(half, dtype=np.int64)
        indices = indices * 2 + i if interleaved else indices + half * i
        result.append(
            _op(
                builder,
                "Gather",
                heads,
                builder.add_initializer(indices),
                attributes={"axis": 3},
            )
        )
    return result[0], result[1]


def rotary_gradient(
    builder: BackwardGraphBuilder, node: Node, gradients: OutputGradients
) -> InputGradients:
    x, cos, sin = (_input(node, i) for i in range(3))
    dy = _upstream(gradients)
    dx = _op(
        builder,
        "RotaryEmbedding",
        dy,
        cos,
        _op(builder, "Neg", sin),
        *node.inputs[3:],
        attributes=node.attributes,
    )
    left, right = _pairs(builder, node, x, cos.shape[-1])
    dl, dr = _pairs(builder, node, dy, cos.shape[-1])
    dc = _op(
        builder, "Add", _op(builder, "Mul", dl, left), _op(builder, "Mul", dr, right)
    )
    ds = _op(
        builder, "Sub", _op(builder, "Mul", dr, left), _op(builder, "Mul", dl, right)
    )
    dc, ds = _reduce_sum(builder, dc, (1,)), _reduce_sum(builder, ds, (1,))
    if len(node.inputs) == 4 and (ids := node.inputs[3]) is not None:
        indices = _reshape(builder, ids, (*ids.shape, 1))
        dc, ds = (
            _op(
                builder,
                "ScatterND",
                builder.zeros_like(cos),
                indices,
                v,
                attributes={"reduction": "add"},
            )
            for v in (dc, ds)
        )
    return (dx, dc, ds, None)[: len(node.inputs)]


def _expand_heads(builder: BackwardGraphBuilder, x: Value, groups: int) -> Value:
    if groups == 1:
        return x
    indices = np.repeat(np.arange(x.shape[1], dtype=np.int64), groups)
    return _op(
        builder, "Gather", x, builder.add_initializer(indices), attributes={"axis": 1}
    )


def _kv_gradients(
    builder: BackwardGraphBuilder,
    derivative: Value,
    current: Value,
    cached: Value | None,
    dcache: Value | None,
    groups: int,
) -> tuple[Value, Value | None]:
    if groups > 1:
        batch, heads, length, depth = derivative.shape
        grouped = _reshape(
            builder, derivative, (batch, heads // groups, groups, length, depth)
        )
        derivative = _reduce_sum(builder, grouped, (2,))
    if dcache is not None:
        derivative = _op(builder, "Add", derivative, dcache)
    if cached is None:
        return _restore_heads(builder, derivative, current), None
    lengths = (cached.shape[2], derivative.shape[2] - cached.shape[2])
    previous, new = builder.add_node(
        "Split",
        derivative,
        builder.shape_value(lengths),
        attributes={"axis": 2},
        output_count=2,
    )
    return _restore_heads(builder, new, current), previous


def _attention_values(
    builder: BackwardGraphBuilder, node: Node
) -> tuple[Value, Value, Value]:
    if _int_attribute(node, "qk_matmul_output_mode", 0) == 3:
        weights = builder.expose_output(node, 3)
        return builder.expose_output(node, 1), builder.expose_output(node, 2), weights
    _, key, value, weights = builder.add_node(
        "Attention",
        *node.inputs,
        attributes={**node.attributes, "qk_matmul_output_mode": 3},
        output_count=4,
    )
    return key, value, weights


def _score_gradient(
    builder: BackwardGraphBuilder,
    node: Node,
    gradients: OutputGradients,
    weights: Value,
    dy: Value,
    value: Value,
) -> tuple[Value, Value | None]:
    dweights = _op(builder, "MatMul", dy, builder.transpose_last_two(value))
    mode = _int_attribute(node, "qk_matmul_output_mode", 0)
    extra = gradients[3] if len(gradients) > 3 else None
    if extra is not None and mode == 3:
        dweights = _op(builder, "Add", dweights, extra)
    inner = _reduce_sum(
        builder, _op(builder, "Mul", weights, dweights), (-1,), keepdims=True
    )
    scores = _op(builder, "Mul", weights, _op(builder, "Sub", dweights, inner))
    if extra is not None and mode == 2:
        scores = _op(builder, "Add", scores, extra)
    dmask = None
    if (
        len(node.inputs) > 3
        and (mask := node.inputs[3]) is not None
        and mask.dtype != DType.BOOL
    ):
        valid = scores
        if mask.shape[-1] != scores.shape[-1]:
            indices = builder.add_initializer(np.arange(mask.shape[-1], dtype=np.int64))
            valid = _op(builder, "Gather", scores, indices, attributes={"axis": 3})
        dmask = builder.unbroadcast(valid, mask)
    if extra is not None and mode == 1:
        scores = _op(builder, "Add", scores, extra)
    cap = _float_attribute(node, "softcap", 0.0)
    if cap:
        _, _, _, raw = builder.add_node(
            "Attention",
            *node.inputs,
            attributes={**node.attributes, "qk_matmul_output_mode": 0},
            output_count=4,
        )
        factor = _op(
            builder, "Tanh", _op(builder, "Div", raw, builder.scalar(cap, raw))
        )
        derivative = _op(
            builder, "Sub", builder.scalar(1, raw), _op(builder, "Mul", factor, factor)
        )
        scores = _op(builder, "Mul", scores, derivative)
    if extra is not None and mode == 0:
        scores = _op(builder, "Add", scores, extra)
    return scores, dmask


def attention_gradient(
    builder: BackwardGraphBuilder, node: Node, gradients: OutputGradients
) -> InputGradients:
    q = _heads(builder, node, _input(node, 0), "q_num_heads")
    key, value, weights = _attention_values(builder, node)
    groups = q.shape[1] // key.shape[1]
    dy = _heads(
        builder,
        node,
        gradients[0] or builder.zeros_like(node.outputs[0]),
        "q_num_heads",
    )
    k = _expand_heads(builder, key, groups)
    v = _expand_heads(builder, builder.cast_like(value, q), groups)
    scores, dmask = _score_gradient(builder, node, gradients, weights, dy, v)
    scale = _float_attribute(node, "scale", 1 / sqrt(q.shape[-1]))
    scores = _op(builder, "Mul", scores, builder.scalar(scale, q))
    dq = _op(builder, "MatMul", scores, k)
    dk = _op(builder, "MatMul", builder.transpose_last_two(scores), q)
    dv = _op(builder, "MatMul", builder.transpose_last_two(weights), dy)
    keys = _kv_gradients(
        builder,
        dk,
        _input(node, 1),
        node.inputs[4] if len(node.inputs) > 4 else None,
        gradients[1] if len(gradients) > 1 else None,
        groups,
    )
    values = _kv_gradients(
        builder,
        builder.cast_like(dv, value),
        _input(node, 2),
        node.inputs[5] if len(node.inputs) > 5 else None,
        gradients[2] if len(gradients) > 2 else None,
        groups,
    )
    return (
        _restore_heads(builder, dq, _input(node, 0)),
        keys[0],
        values[0],
        dmask,
        keys[1],
        values[1],
        None,
    )[: len(node.inputs)]
