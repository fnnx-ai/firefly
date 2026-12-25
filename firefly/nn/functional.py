"""Layer operations with explicit weights. Modules in ff.nn own their weights."""

from collections.abc import Callable, Sequence
from math import floor, isfinite, prod

import numpy as np

import firefly.functional as _functional
from firefly.dtypes import DType, float32, int64, normalize_dtype
from firefly.tensor import Tensor, TensorLike
from firefly.tensor_ops import stack

type Size = int | Sequence[int]
type Padding = str | int | Sequence[int]

cross_entropy = _functional.cross_entropy
embedding = _functional.embedding
gelu = _functional.gelu
group_norm = _functional.group_norm
rotary_embedding = _functional.rotary_embedding
grid_sample = _functional.grid_sample
l1_loss = _functional.l1_loss
linear = _functional.linear
mse_loss = _functional.mse_loss
sigmoid = _functional.sigmoid
tanh = _functional.tanh


def sparse_moe(
    input: TensorLike,
    router_logits: TensorLike,
    experts: Callable[[Tensor], Tensor],
    *,
    capacity: int,
    top_k: int = 1,
) -> Tensor:
    """Run batched experts on [experts, capacity, width] token slots.

    Slots fill in token order. Excess assignments are dropped without
    renormalizing the selected softmax probabilities.
    """
    tokens = _functional._tensor_operand(
        input, router_logits.placement if isinstance(router_logits, Tensor) else None
    )
    logits = _functional._tensor_operand(router_logits, tokens.placement)
    if logits.ndim != 2 or tokens.ndim != 2 or tokens.shape[0] != logits.shape[0]:
        raise ValueError("expected [tokens, width] inputs and [tokens, experts] logits")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    count, expert_count = logits.shape
    if type(top_k) is not int or not 1 <= top_k <= expert_count:
        raise ValueError("top_k must be between one and the number of experts")
    if tokens.dtype != logits.dtype:
        raise ValueError("router logits and tokens must have the same dtype")
    gates, routes = _functional.topk(_functional.softmax(logits), top_k)
    assignments = _functional.scatter_elements(
        np.zeros(logits.shape, dtype=np.int64),
        routes,
        np.ones(routes.shape, dtype=np.int64),
        axis=1,
    )
    offsets = _functional.cumsum(assignments, 0, exclusive=True)
    slots = _functional.gather_elements(offsets, routes, axis=1)
    valid = slots < capacity
    indices = stack([routes, _functional.where(valid, slots, 0)], axis=-1)

    # Reserve row zero for padding. Overflow writes zero to an existing slot.
    token_ids = np.arange(1, count + 1, dtype=np.int64)[:, None]
    packed_ids = _functional.scatter_nd(
        np.zeros((expert_count, capacity), dtype=np.int64),
        indices,
        _functional.where(valid, token_ids, 0),
        reduction="add",
    )
    padding = np.zeros((1, tokens.shape[1]), dtype=tokens.dtype.value)
    padded = _functional.concat([padding, tokens])
    outputs = experts(_functional.gather(padded, packed_ids))
    if outputs.ndim != 3 or outputs.shape[:2] != packed_ids.shape:
        raise ValueError("experts must return [experts, capacity, output_width]")
    selected = _functional.gather_nd(outputs, indices)
    weighted = selected * _functional.unsqueeze(gates, -1)
    return _functional.where(_functional.unsqueeze(valid, -1), weighted, 0).sum(axis=1)


def interpolate(
    input: TensorLike,
    size: int | Sequence[int] | None = None,
    scale_factor: float | Sequence[float] | None = None,
    mode: str = "nearest",
    align_corners: bool | None = None,
    recompute_scale_factor: bool | None = None,
) -> Tensor:
    """Resize the spatial axes of a channel-first tensor."""
    shape = _shape(input)
    rank = len(shape) - 2
    if not 1 <= rank <= 3:
        raise ValueError("interpolate requires a rank 3, 4 or 5 tensor.")
    if (size is None) == (scale_factor is None):
        raise ValueError("Provide exactly one of size or scale_factor.")
    kernel, transformation, rounding = _interpolation_mode(rank, mode, align_corners)
    sizes: tuple[int, ...] | None = None
    scales: tuple[float, ...] | None = None
    if size is not None:
        if recompute_scale_factor:
            raise ValueError("recompute_scale_factor requires scale_factor.")
        sizes = (size,) * rank if isinstance(size, int) else tuple(size)
    elif scale_factor is not None:
        factors = (
            (scale_factor,) * rank
            if isinstance(scale_factor, int | float)
            else tuple(scale_factor)
        )
        if len(factors) != rank or any(
            not isfinite(factor) or factor <= 0 for factor in factors
        ):
            raise ValueError("Expected one positive finite scale per spatial axis.")
        if recompute_scale_factor:
            sizes = tuple(
                floor(dim * factor)
                for dim, factor in zip(shape[2:], factors, strict=True)
            )
        else:
            scales = factors
    return _functional.resize(
        input,
        sizes=sizes,
        scales=scales,
        axes=range(2, len(shape)),
        mode=kernel,
        coordinate_transformation_mode=transformation,
        nearest_mode=rounding,
    )


def _interpolation_mode(
    rank: int,
    mode: str,
    align_corners: bool | None,
) -> tuple[str, str, str]:
    if align_corners is not None and type(align_corners) is not bool:
        raise TypeError("align_corners must be a bool or None.")
    if mode in {"nearest", "nearest-exact"}:
        if align_corners is not None:
            raise ValueError("align_corners is only valid for linear or cubic modes.")
        if mode == "nearest":
            return "nearest", "asymmetric", "floor"
        return "nearest", "half_pixel", "round_prefer_ceil"
    if mode == ("linear", "bilinear", "trilinear")[rank - 1]:
        kernel = "linear"
    elif mode == "bicubic" and rank == 2:
        kernel = "cubic"
    else:
        raise ValueError(f"Unsupported mode {mode!r} for {rank} spatial axes.")
    return kernel, "align_corners" if align_corners else "half_pixel", "floor"


def conv1d(
    input: TensorLike,
    weight: TensorLike,
    bias: TensorLike | None = None,
    stride: Size = 1,
    padding: Padding = 0,
    dilation: Size = 1,
    groups: int = 1,
) -> Tensor:
    return _convolution(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        rank=1,
    )


def conv2d(
    input: TensorLike,
    weight: TensorLike,
    bias: TensorLike | None = None,
    stride: Size = 1,
    padding: Padding = 0,
    dilation: Size = 1,
    groups: int = 1,
) -> Tensor:
    return _convolution(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        rank=2,
    )


def conv_transpose2d(
    input: TensorLike,
    weight: TensorLike,
    bias: TensorLike | None = None,
    stride: Size = 1,
    padding: Size = 0,
    output_padding: Size = 0,
    groups: int = 1,
    dilation: Size = 1,
) -> Tensor:
    kernel_shape = _shape(weight)[2:]
    if len(kernel_shape) != 2:
        raise ValueError("conv_transpose2d weight must have rank 4")
    value, unbatched = _spatial_input(input, 4, "conv_transpose2d")
    output = _functional.conv_transpose(
        value,
        weight,
        bias,
        dilations=_size(dilation, 2, "dilation", positive=True),
        group=groups,
        kernel_shape=kernel_shape,
        output_padding=_size(output_padding, 2, "output_padding"),
        pads=_pads(_size(padding, 2, "padding")),
        strides=_size(stride, 2, "stride", positive=True),
    )
    return _functional.squeeze(output, 0) if unbatched else output


def max_pool2d(
    input: TensorLike,
    kernel_size: Size,
    stride: Size | None = None,
    padding: Size = 0,
    dilation: Size = 1,
    ceil_mode: bool = False,
    return_indices: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    kernel = _size(kernel_size, 2, "kernel_size", positive=True)
    resolved_padding = _size(padding, 2, "padding")
    _validate_pool_padding(resolved_padding, kernel)
    value, unbatched = _spatial_input(input, 4, "max_pool2d")
    output = _functional.max_pool(
        value,
        kernel,
        ceil_mode=ceil_mode,
        dilations=_size(dilation, 2, "dilation", positive=True),
        pads=_pads(resolved_padding),
        strides=kernel if stride is None else _size(stride, 2, "stride", positive=True),
        return_indices=return_indices,
    )
    if isinstance(output, tuple):
        if not unbatched:
            return output
        return _functional.squeeze(output[0], 0), _functional.squeeze(output[1], 0)
    return _functional.squeeze(output, 0) if unbatched else output


def avg_pool2d(
    input: TensorLike,
    kernel_size: Size,
    stride: Size | None = None,
    padding: Size = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: int | None = None,
) -> Tensor:
    if divisor_override is not None:
        raise ValueError("divisor_override is not supported in firefly v1")
    kernel = _size(kernel_size, 2, "kernel_size", positive=True)
    resolved_padding = _size(padding, 2, "padding")
    _validate_pool_padding(resolved_padding, kernel)
    value, unbatched = _spatial_input(input, 4, "avg_pool2d")
    output = _functional.average_pool(
        value,
        kernel,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        pads=_pads(resolved_padding),
        strides=kernel if stride is None else _size(stride, 2, "stride", positive=True),
    )
    return _functional.squeeze(output, 0) if unbatched else output


def global_avg_pool2d(input: TensorLike) -> Tensor:
    value, unbatched = _spatial_input(input, 4, "global_avg_pool2d")
    output = _functional.global_average_pool(value)
    return _functional.squeeze(output, 0) if unbatched else output


def batch_norm(
    input: TensorLike,
    running_mean: TensorLike | None,
    running_var: TensorLike | None,
    weight: TensorLike | None = None,
    bias: TensorLike | None = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    """Normalize channels. Use a BatchNorm layer to update running statistics."""
    shape = _shape(input)
    if len(shape) < 2:
        raise ValueError("batch_norm input must have rank at least 2")
    if training and prod((shape[0], *shape[2:])) == 1:
        raise ValueError("batch_norm training requires more than one value per channel")
    if not np.isfinite(momentum) or not 0 <= momentum <= 1:
        raise ValueError("momentum must be between 0 and 1")
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be a finite non-negative number")
    dtype = np.dtype(_dtype_of(input).value)
    scale = np.ones(shape[1], dtype=dtype) if weight is None else weight
    offset = np.zeros(shape[1], dtype=dtype) if bias is None else bias
    if running_mean is None:
        if not training:
            raise ValueError("running_mean is required in evaluation mode")
        running_mean = np.zeros(shape[1], dtype=dtype)
    if running_var is None:
        if not training:
            raise ValueError("running_var is required in evaluation mode")
        running_var = np.ones(shape[1], dtype=dtype)
    outputs = _functional.batch_normalization(
        input,
        scale,
        offset,
        running_mean,
        running_var,
        epsilon=eps,
        momentum=1.0 - momentum,
        training=training,
    )
    return outputs[0] if isinstance(outputs, tuple) else outputs


def layer_norm(
    input: TensorLike,
    normalized_shape: Size,
    weight: TensorLike | None = None,
    bias: TensorLike | None = None,
    eps: float = 1e-5,
) -> Tensor:
    dimensions = _normalized_shape(normalized_shape)
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be a finite non-negative number")
    dtype = np.dtype(_dtype_of(input).value)
    scale = np.ones(dimensions, dtype=dtype) if weight is None else weight
    return _functional.layer_normalization(
        input,
        scale,
        bias,
        axis=-len(dimensions),
        epsilon=eps,
    )


def rms_norm(
    input: TensorLike,
    normalized_shape: Size,
    weight: TensorLike | None = None,
    eps: float | None = None,
) -> Tensor:
    return _functional.rms_norm(
        input,
        normalized_shape,
        weight,
        epsilon=eps,
    )


def dropout(
    input: TensorLike,
    p: float = 0.5,
    training: bool = True,
    inplace: bool = False,
) -> Tensor:
    if inplace:
        raise ValueError("in-place operations are not supported")
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    if training and p == 1:
        return _functional.mul(input, 0.0)
    return _functional.dropout(input, probability=p, training=training)


def relu(input: TensorLike, inplace: bool = False) -> Tensor:
    if inplace:
        raise ValueError("in-place operations are not supported")
    return _functional.relu(input)


def leaky_relu(
    input: TensorLike,
    negative_slope: float = 0.01,
    inplace: bool = False,
) -> Tensor:
    if inplace:
        raise ValueError("in-place operations are not supported")
    return _functional.leaky_relu(input, negative_slope)


def silu(input: TensorLike, inplace: bool = False) -> Tensor:
    if inplace:
        raise ValueError("in-place operations are not supported")
    return _functional.silu(input)


def softmax(input: TensorLike, dim: int = -1) -> Tensor:
    return _functional.softmax(input, axis=dim)


def _sdpa_mask(mask: TensorLike, key_length: int) -> TensorLike:
    # SDPA broadcasts singleton dimensions. Attention-24 pads short masks.
    shape = _shape(mask)
    if not shape or shape[-1] == 1:
        return _functional.expand(mask, (*shape[:-1], key_length))
    if shape[-1] != key_length:
        raise ValueError("attn_mask must broadcast to the key length")
    return mask


def scaled_dot_product_attention(
    query: TensorLike,
    key: TensorLike,
    value: TensorLike,
    attn_mask: TensorLike | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> Tensor:
    """Attend over (batch, heads, length, depth), with optional batch axis.

    True in a boolean mask allows attention to that position. Use attn_mask
    or is_causal, one at a time. Set dropout_p=0 for inference.
    For grouped query attention with fewer key/value heads, set enable_gqa=True.
    """
    shape = _shape(query)
    if len(shape) not in (3, 4) or any(
        len(_shape(v)) != len(shape) for v in (key, value)
    ):
        raise ValueError("attention expects Q, K and V with rank 3 or 4")
    if not enable_gqa and _shape(key)[-3] != shape[-3]:
        raise ValueError("different Q and KV head counts require enable_gqa=True")
    if not np.isfinite(dropout_p) or not 0 <= dropout_p <= 1:
        raise ValueError("dropout_p must be between 0 and 1")
    if is_causal and attn_mask is not None:
        raise ValueError("attn_mask and is_causal cannot be combined")
    if attn_mask is not None:
        attn_mask = _sdpa_mask(attn_mask, _shape(key)[-2])
    if scale is not None and scale <= 0:
        query = _functional.mul(query, float(scale))
        scale = 1.0
    if len(shape) == 3:
        query, key, value = (
            _functional.reshape(x, (1, *_shape(x))) for x in (query, key, value)
        )
    if dropout_p:
        result = _attention_with_dropout(
            query, key, value, attn_mask, dropout_p, is_causal, scale
        )
    else:
        result = _functional.attention(
            query, key, value, attn_mask, is_causal=is_causal, scale=scale
        )
    return _functional.squeeze(result, 0) if len(shape) == 3 else result


def _attention_with_dropout(
    query: TensorLike,
    key: TensorLike,
    value: TensorLike,
    mask: TensorLike | None,
    probability: float,
    causal: bool,
    scale: float | None,
) -> Tensor:
    # ONNX Attention has no dropout attribute. Its fourth output exposes
    # the probabilities so dropout is applied before the value projection.
    attributes: dict[str, float | int] = {
        "is_causal": int(causal),
        "qk_matmul_output_mode": 3,
    }
    if scale is not None:
        attributes["scale"] = float(scale)
    _, _, values, probabilities = _functional._multiple(
        _functional.apply(
            "Attention",
            query,
            key,
            value,
            mask,
            attributes=attributes,
            output_count=4,
        )
    )
    if values.shape[1] != probabilities.shape[1]:
        groups = probabilities.shape[1] // values.shape[1]
        indices = np.repeat(np.arange(values.shape[1], dtype=np.int64), groups)
        values = _functional.gather(values, indices, axis=1)
    return _functional.matmul(dropout(probabilities, probability), values)


def _convolution(
    input: TensorLike,
    weight: TensorLike,
    bias: TensorLike | None,
    stride: Size,
    padding: Padding,
    dilation: Size,
    groups: int,
    *,
    rank: int,
) -> Tensor:
    kernel_shape = _shape(weight)[2:]
    if len(kernel_shape) != rank:
        raise ValueError(f"convolution weight must have rank {rank + 2}")
    strides = _size(stride, rank, "stride", positive=True)
    auto_pad, pads = _convolution_padding(padding, rank, strides)
    value, unbatched = _spatial_input(input, rank + 2, "convolution")
    output = _functional.conv(
        value,
        weight,
        bias,
        auto_pad=auto_pad,
        dilations=_size(dilation, rank, "dilation", positive=True),
        group=groups,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
    )
    return _functional.squeeze(output, 0) if unbatched else output


def _convolution_padding(
    padding: Padding,
    rank: int,
    stride: Sequence[int],
) -> tuple[str, tuple[int, ...] | None]:
    if isinstance(padding, str):
        resolved = padding.lower()
        if resolved == "same":
            if any(value != 1 for value in stride):
                raise ValueError(
                    "padding='same' is not supported for strided convolutions"
                )
            return "SAME_UPPER", None
        if resolved == "valid":
            return "VALID", None
        raise ValueError("padding must be 'same', 'valid', or non-negative")
    return "NOTSET", _pads(_size(padding, rank, "padding"))


def _size(
    value: Size,
    rank: int,
    name: str,
    *,
    positive: bool = False,
) -> tuple[int, ...]:
    values = (value,) * rank if isinstance(value, int) else tuple(value)
    minimum = 1 if positive else 0
    if len(values) != rank or any(
        type(item) is not int or item < minimum for item in values
    ):
        raise ValueError(f"{name} has invalid dimensions")
    return values


def _pads(padding: Sequence[int]) -> tuple[int, ...]:
    return (*padding, *padding)


def _validate_pool_padding(
    padding: Sequence[int],
    kernel_size: Sequence[int],
) -> None:
    if any(pad > kernel // 2 for pad, kernel in zip(padding, kernel_size, strict=True)):
        raise ValueError("padding must be at most half of kernel_size")


def _shape(value: TensorLike) -> tuple[int, ...]:
    return value.shape if isinstance(value, Tensor) else np.asarray(value).shape


def _dtype_of(value: TensorLike) -> DType:
    if isinstance(value, Tensor):
        return value.dtype
    array = np.asarray(value)
    if not isinstance(value, np.ndarray):
        if array.dtype.kind == "f":
            return float32
        if array.dtype.kind in "iu":
            return int64
    return normalize_dtype(array.dtype)


def _spatial_input(
    value: TensorLike,
    rank: int,
    operation: str,
) -> tuple[TensorLike, bool]:
    input_rank = len(_shape(value))
    if input_rank == rank - 1:
        return _functional.unsqueeze(value, 0), True
    if input_rank != rank:
        raise ValueError(f"{operation} expects input rank {rank - 1} or {rank}")
    return value, False


def _normalized_shape(shape: Size) -> tuple[int, ...]:
    values = (shape,) if isinstance(shape, int) else tuple(shape)
    if not values or any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("normalized_shape must contain positive integers")
    return values


__all__ = [
    "avg_pool2d",
    "batch_norm",
    "conv1d",
    "conv2d",
    "conv_transpose2d",
    "cross_entropy",
    "dropout",
    "embedding",
    "gelu",
    "global_avg_pool2d",
    "grid_sample",
    "group_norm",
    "interpolate",
    "l1_loss",
    "layer_norm",
    "leaky_relu",
    "linear",
    "max_pool2d",
    "mse_loss",
    "relu",
    "rms_norm",
    "rotary_embedding",
    "scaled_dot_product_attention",
    "sigmoid",
    "silu",
    "softmax",
    "sparse_moe",
    "tanh",
]
