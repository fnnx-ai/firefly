from typing import cast

from firefly.dtypes import DType
from firefly.ir.inference import InferenceContext, ValueSpec, infer_preserve
from firefly.ir.model import Shape, Value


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
