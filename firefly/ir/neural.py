from math import erf, pi, sqrt
from typing import cast

import numpy as np

from firefly.dtypes import DType
from firefly.ir.inference import InferenceContext, ValueSpec, infer_preserve, onnx_dtype
from firefly.ir.model import Array, Shape, Value
from firefly.ir.numpy_kernels import NumpyKernelContext


def infer_rms_norm(context: InferenceContext) -> tuple[ValueSpec, ...]:
    source, scale = context.input(0), context.input(1)
    axis = cast(int, context.attributes["axis"])
    if not -len(source.shape) <= axis < len(source.shape):
        context.fail("axis exceeds input rank")
    _check_shape(context, scale.shape, source.shape[axis:])
    return (ValueSpec(scale.dtype, source.shape),)


def infer_group_norm(context: InferenceContext) -> tuple[ValueSpec, ...]:
    shape = context.input(0).shape
    groups = cast(int, context.attributes["num_groups"])
    if len(shape) < 2 or not shape[1] or shape[1] % groups:
        context.fail("channels must be positive and divisible by num_groups")
    if any(context.input(i).shape != (shape[1],) for i in (1, 2)):
        context.fail("scale and bias must have one element per channel")
    return infer_preserve(context)


def _check_shape(context: InferenceContext, shape: Shape, expected: Shape) -> None:
    if len(shape) > len(expected) or any(
        size not in (1, target)
        for size, target in zip(reversed(shape), reversed(expected), strict=False)
    ):
        context.fail(f"shape {shape} cannot broadcast to {expected}")


def _heads(context: InferenceContext, x: Value, attribute: str) -> Shape:
    heads = context.attributes.get(attribute)
    if len(x.shape) == 4:
        if heads is not None and heads != x.shape[1]:
            context.fail(f"{attribute} does not match the head dimension")
        if not x.shape[1] or not x.shape[3]:
            context.fail("head count and size must be positive")
        return x.shape
    if len(x.shape) != 3 or type(heads) is not int:
        context.fail(f"expected a rank 4 tensor or rank 3 with {attribute}")
    batch, length, hidden = x.shape
    if not hidden or hidden % heads:
        context.fail(f"hidden size must be divisible by {attribute}")
    return batch, heads, length, hidden // heads


def infer_rotary(context: InferenceContext) -> tuple[ValueSpec, ...]:
    batch, _, length, depth = _heads(context, context.input(0), "num_heads")
    dim = cast(int, context.attributes["rotary_embedding_dim"]) or depth
    if depth % 2 or dim % 2 or dim > depth:
        context.fail("rotary and head dimensions must be even and rotary <= head")
    cache = context.input(1).shape
    if cache != context.input(2).shape:
        context.fail("cosine and sine caches must have identical shapes")
    if len(context.inputs) > 3 and context.inputs[3] is not None:
        if context.input(3).shape != (batch, length):
            context.fail("position_ids shape must equal (batch, sequence)")
        if len(cache) != 2 or cache[1] != dim // 2:
            context.fail("expected rank 2 cache with half the rotary dimension")
    elif cache != (batch, length, dim // 2):
        context.fail("without position_ids the cache must be (batch, sequence, dim/2)")
    return infer_preserve(context)


def _cache_length(context: InferenceContext, key: Shape, value: Shape) -> int:
    past = context.inputs[4:6]
    if not any(past):
        return 0
    if len(past) != 2 or not all(past):
        context.fail("past_key and past_value must be provided together")
    k, v = context.input(4).shape, context.input(5).shape
    if len(k) != 4 or k[:2] != key[:2] or k[3] != key[3] or v != (*k[:3], value[3]):
        context.fail("incompatible past key/value shapes")
    return k[2]


def _validate_mask(context: InferenceContext, scores: Shape) -> None:
    if len(context.inputs) > 3 and (mask := context.inputs[3]) is not None:
        if mask.dtype not in (DType.BOOL, context.input(0).dtype):
            context.fail("attention mask must be boolean or match the query dtype")
        if not mask.shape or mask.shape[-1] > scores[-1]:
            context.fail("attention mask requires a valid key length")
        _check_shape(context, mask.shape[:-1], scores[:-1])
    if (
        len(context.inputs) == 7
        and (lengths := context.inputs[6]) is not None
        and (
            lengths.shape != (scores[0],)
            or context.count(1) > 1
            or any(context.inputs[4:6])
        )
    ):
        context.fail("nonpad_kv_seqlen must be (batch,) and excludes KV caches")


def infer_attention(context: InferenceContext) -> tuple[ValueSpec, ...]:
    query, key, value = (context.input(i) for i in range(3))
    if not len(query.shape) == len(key.shape) == len(value.shape):
        context.fail("Q, K and V must have the same rank")
    batch, heads, length, depth = _heads(context, query, "q_num_heads")
    k = _heads(context, key, "kv_num_heads")
    v = _heads(context, value, "kv_num_heads")
    if k[:3] != v[:3] or batch != k[0] or depth != k[3] or heads % k[1]:
        context.fail("incompatible Q/K/V shapes or non-divisible query and KV heads")
    total = _cache_length(context, k, v) + k[2]
    scores = (batch, heads, length, total)
    _validate_mask(context, scores)
    shape = (
        (batch, heads, length, v[3])
        if len(query.shape) == 4
        else (batch, length, heads * v[3])
    )
    return (
        ValueSpec(query.dtype, shape),
        ValueSpec(key.dtype, (batch, k[1], total, depth)),
        ValueSpec(value.dtype, (batch, v[1], total, v[3])),
        ValueSpec(query.dtype, scores),
    )[: context.count(1)]


def gelu(context: NumpyKernelContext) -> tuple[Array, ...]:
    x = context.input(0)
    if context.string_attribute("approximate") == "tanh":
        activation = np.tanh(sqrt(2 / pi) * (x + 0.044715 * x**3))
    else:
        activation = np.fromiter(
            (erf(value / sqrt(2)) for value in x.flat), dtype=x.dtype, count=x.size
        ).reshape(x.shape)
    return (np.asarray(0.5 * x * (1 + activation)),)


def swish(context: NumpyKernelContext) -> tuple[Array, ...]:
    x = context.input(0)
    return (np.asarray(x / (1 + np.exp(-context.float_attribute("alpha") * x))),)


def normalization(context: NumpyKernelContext) -> tuple[Array, ...]:
    x = context.input(0)
    scale = context.input(1)
    eps = context.float_attribute("epsilon")
    stash = x.astype(onnx_dtype(context.int_attribute("stash_type")).value)
    if context.op_type == "RMSNormalization":
        axis = context.int_attribute("axis") % x.ndim
        ms = np.mean(stash * stash, axis=tuple(range(axis, x.ndim)), keepdims=True)
        return (np.asarray((stash / np.sqrt(ms + eps)).astype(scale.dtype) * scale),)
    grouped = stash.reshape(x.shape[0], context.int_attribute("num_groups"), -1)
    centered = grouped - grouped.mean(axis=-1, keepdims=True)
    var = np.mean(centered * centered, axis=-1, keepdims=True)
    normalized = (centered / np.sqrt(var + eps)).reshape(x.shape).astype(x.dtype)
    shape = (1, -1) + (1,) * (x.ndim - 2)
    return (normalized * scale.reshape(shape) + context.input(2).reshape(shape),)


def _as_heads(x: Array, context: NumpyKernelContext, attribute: str) -> Array:
    if x.ndim == 4:
        return x
    heads = context.int_attribute(attribute)
    return x.reshape(*x.shape[:2], heads, -1).swapaxes(1, 2)


def _restore_layout(context: NumpyKernelContext, x: Array) -> Array:
    if context.input(0).ndim == 3:
        return x.swapaxes(1, 2).reshape(context.outputs[0].shape)
    return x


def rotary(context: NumpyKernelContext) -> tuple[Array, ...]:
    x = _as_heads(context.input(0), context, "num_heads")
    cos, sin = context.input(1), context.input(2)
    if len(context.inputs) == 4 and (ids := context.inputs[3]) is not None:
        cos, sin = cos[ids], sin[ids]
    cos, sin = cos[:, None], sin[:, None]
    half = cos.shape[-1]
    result = x.copy()
    if context.int_attribute("interleaved"):
        left = slice(0, 2 * half, 2)
        right = slice(1, 2 * half, 2)
    else:
        left, right = slice(None, half), slice(half, 2 * half)
    result[..., left] = x[..., left] * cos - x[..., right] * sin
    result[..., right] = x[..., right] * cos + x[..., left] * sin
    return (_restore_layout(context, result),)


def _masked_scores(context: NumpyKernelContext, scores: Array, past: int) -> Array:
    length = scores.shape[-1]
    if len(context.inputs) > 3 and (mask := context.inputs[3]) is not None:
        if mask.dtype == np.bool_:
            mask = np.where(mask, 0, -np.inf).astype(scores.dtype)
        if mask.shape[-1] != length:
            mask = np.pad(
                mask,
                [(0, 0)] * (mask.ndim - 1) + [(0, length - mask.shape[-1])],
                constant_values=-np.inf,
            )
        scores = scores + mask
    if len(context.inputs) == 7 and (valid := context.inputs[6]) is not None:
        scores = np.where(
            np.arange(length) < valid[:, None, None, None], scores, -np.inf
        )
        offset = valid[:, None, None, None] - scores.shape[-2]
    else:
        offset = np.asarray(past)
    if context.int_attribute("is_causal"):
        query = np.arange(scores.shape[-2])[:, None] + offset
        scores = np.where(np.arange(length) <= query, scores, -np.inf)
    return scores


def attention(context: NumpyKernelContext) -> tuple[Array, ...]:
    q = _as_heads(context.input(0), context, "q_num_heads")
    k = _as_heads(context.input(1), context, "kv_num_heads")
    v = _as_heads(context.input(2), context, "kv_num_heads")
    past = 0
    if len(context.inputs) > 4 and (pk := context.inputs[4]) is not None:
        past = pk.shape[-2]
        k = np.concatenate((pk, k), axis=2)
        v = np.concatenate((context.input(5), v), axis=2)
    groups = q.shape[1] // k.shape[1]
    keys = np.repeat(k, groups, axis=1) if groups > 1 else k
    values = np.repeat(v, groups, axis=1) if groups > 1 else v
    scale = cast(float, context.attributes.get("scale", 1 / sqrt(q.shape[-1])))
    raw = (q * sqrt(scale)) @ (keys.swapaxes(-1, -2) * sqrt(scale))
    cap = context.float_attribute("softcap")
    capped = cap * np.tanh(raw / cap) if cap else raw
    masked = _masked_scores(context, capped, past)
    if "softmax_precision" in context.attributes:
        dtype = onnx_dtype(context.int_attribute("softmax_precision"))
        masked = masked.astype(dtype.value)
    maximum = masked.max(axis=-1, keepdims=True, initial=-np.inf)
    # Fully masked rows have zero probabilities in Attention-24.
    weights = np.exp(masked - np.where(np.isneginf(maximum), 0, maximum))
    totals = weights.sum(axis=-1, keepdims=True)
    weights = (weights / np.where(totals == 0, 1, totals)).astype(q.dtype)
    output = _restore_layout(context, (weights @ values).astype(q.dtype))
    mode = context.int_attribute("qk_matmul_output_mode")
    intermediate = (raw, capped, masked, weights)[mode]
    return (output, k, v, intermediate.astype(q.dtype))[: len(context.outputs)]
