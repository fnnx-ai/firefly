from math import erf, pi, sqrt
from typing import cast

import numpy as np

from firefly.ir.inference import onnx_dtype
from firefly.ir.model import Array
from firefly.ir.reference.context import ReferenceKernelContext


def gelu(context: ReferenceKernelContext) -> tuple[Array, ...]:
    x = context.input(0)
    if context.string_attribute("approximate") == "tanh":
        activation = np.tanh(sqrt(2 / pi) * (x + 0.044715 * x**3))
    else:
        activation = np.fromiter(
            (erf(value / sqrt(2)) for value in x.flat), dtype=x.dtype, count=x.size
        ).reshape(x.shape)
    return (np.asarray(0.5 * x * (1 + activation)),)


def swish(context: ReferenceKernelContext) -> tuple[Array, ...]:
    x = context.input(0)
    return (np.asarray(x / (1 + np.exp(-context.float_attribute("alpha") * x))),)


def normalization(context: ReferenceKernelContext) -> tuple[Array, ...]:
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


def _as_heads(x: Array, context: ReferenceKernelContext, attribute: str) -> Array:
    if x.ndim == 4:
        return x
    heads = context.int_attribute(attribute)
    return x.reshape(*x.shape[:2], heads, -1).swapaxes(1, 2)


def _restore_layout(context: ReferenceKernelContext, x: Array) -> Array:
    if context.input(0).ndim == 3:
        return x.swapaxes(1, 2).reshape(context.outputs[0].shape)
    return x


def rotary(context: ReferenceKernelContext) -> tuple[Array, ...]:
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


def _masked_scores(context: ReferenceKernelContext, scores: Array, past: int) -> Array:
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


def attention(context: ReferenceKernelContext) -> tuple[Array, ...]:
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
