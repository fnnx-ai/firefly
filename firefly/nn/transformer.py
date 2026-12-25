from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from numbers import Real
from typing import cast

import numpy as np

import firefly.functional as functional
from firefly.dtypes import (
    DType,
    DTypeLike,
    bool as bool_dtype,
)
from firefly.placement import Placement
from firefly.tensor import Parameter, Tensor, TensorLike

from . import (
    functional as nn_functional,
    init,
)
from .layers import (
    Dropout,
    LayerNorm,
    Linear,
    _dtype_of,
    _floating_dtype,
    _positive_int,
    _shape,
)
from .module import Module

type Activation = Callable[[TensorLike], Tensor]


@dataclass(frozen=True, slots=True)
class _AttentionLayout:
    batch_size: int
    target_length: int
    source_length: int
    unbatched: bool


class MultiheadAttention(Module):
    """Multi-head attention returning (output, weights).

    The default layout is (length, batch, features). Set batch_first=True for
    (batch, length, features). With need_weights=False the second output is None.
    In a boolean mask, True blocks attention to that position.
    """

    embed_dim: int
    num_heads: int
    dropout: float
    batch_first: bool
    head_dim: int
    kdim: int
    vdim: int
    add_zero_attn: bool
    in_proj_weight: Parameter | None
    q_proj_weight: Parameter | None
    k_proj_weight: Parameter | None
    v_proj_weight: Parameter | None
    in_proj_bias: Parameter | None
    bias_k: Parameter | None
    bias_v: Parameter | None
    out_proj: Linear
    _qkv_same_embed_dim: bool

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
        kdim: int | None = None,
        vdim: int | None = None,
        batch_first: bool = False,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = _positive_int(embed_dim, "embed_dim")
        self.num_heads = _positive_int(num_heads, "num_heads")
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.head_dim = self.embed_dim // self.num_heads
        self.kdim = self.embed_dim if kdim is None else _positive_int(kdim, "kdim")
        self.vdim = self.embed_dim if vdim is None else _positive_int(vdim, "vdim")
        self.dropout = _probability(dropout)
        if type(bias) is not bool:
            raise TypeError("bias must be a bool")
        if add_bias_kv:
            raise ValueError("add_bias_kv is not supported in firefly v1")
        if add_zero_attn:
            raise ValueError("add_zero_attn is not supported in firefly v1")
        if type(batch_first) is not bool:
            raise TypeError("batch_first must be a bool")
        self.add_zero_attn = False
        self.batch_first = batch_first
        self._qkv_same_embed_dim = (
            self.kdim == self.embed_dim and self.vdim == self.embed_dim
        )
        resolved_dtype = _floating_dtype(dtype)

        if self._qkv_same_embed_dim:
            self.in_proj_weight = Parameter(
                init.xavier_uniform(
                    (3 * self.embed_dim, self.embed_dim),
                    dtype=resolved_dtype,
                ),
                device=device,
            )
            self.register_parameter("q_proj_weight", None)
            self.register_parameter("k_proj_weight", None)
            self.register_parameter("v_proj_weight", None)
        else:
            self.register_parameter("in_proj_weight", None)
            self.q_proj_weight = Parameter(
                init.xavier_uniform(
                    (self.embed_dim, self.embed_dim),
                    dtype=resolved_dtype,
                ),
                device=device,
            )
            self.k_proj_weight = Parameter(
                init.xavier_uniform(
                    (self.embed_dim, self.kdim),
                    dtype=resolved_dtype,
                ),
                device=device,
            )
            self.v_proj_weight = Parameter(
                init.xavier_uniform(
                    (self.embed_dim, self.vdim),
                    dtype=resolved_dtype,
                ),
                device=device,
            )

        if bias:
            self.in_proj_bias = Parameter(
                init.zeros(3 * self.embed_dim, dtype=resolved_dtype),
                device=device,
            )
        else:
            self.register_parameter("in_proj_bias", None)
        self.register_parameter("bias_k", None)
        self.register_parameter("bias_v", None)
        self.out_proj = Linear(
            self.embed_dim,
            self.embed_dim,
            bias=bias,
            device=device,
            dtype=resolved_dtype,
        )
        if self.out_proj.bias is not None:
            self.out_proj.bias = Parameter(
                init.zeros(self.embed_dim, dtype=resolved_dtype),
                device=device,
            )

    def forward(
        self,
        query: TensorLike,
        key: TensorLike,
        value: TensorLike,
        key_padding_mask: TensorLike | None = None,
        need_weights: bool = True,
        attn_mask: TensorLike | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        _validate_boolean_arguments(
            need_weights=need_weights,
            average_attn_weights=average_attn_weights,
            is_causal=is_causal,
        )
        layout = self._attention_layout(query, key, value)
        query_heads, key_heads, value_heads = self._project_heads(
            query,
            key,
            value,
            layout,
        )
        if not need_weights and attn_mask is None and key_padding_mask is None:
            attended = nn_functional.scaled_dot_product_attention(
                query_heads,
                key_heads,
                value_heads,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=is_causal,
            )
            return self._attention_output(attended, layout), None
        attention_weights = self._attention_weights(
            query_heads,
            key_heads,
            layout,
            key_padding_mask,
            attn_mask,
            is_causal,
        )
        attended = functional.matmul(attention_weights, value_heads)
        output = self._attention_output(attended, layout)
        returned_weights = _returned_attention_weights(
            attention_weights,
            layout.unbatched,
            need_weights,
            average_attn_weights,
        )
        return output, returned_weights

    def _attention_layout(
        self,
        query: TensorLike,
        key: TensorLike,
        value: TensorLike,
    ) -> _AttentionLayout:
        query_shape = _shape(query)
        key_shape = _shape(key)
        value_shape = _shape(value)
        if len(query_shape) not in {2, 3}:
            raise ValueError("query must have rank 2 or 3")
        unbatched = len(query_shape) == 2
        expected_rank = len(query_shape)
        if len(key_shape) != expected_rank or len(value_shape) != expected_rank:
            raise ValueError("query, key, and value must all have the same rank")
        expected_widths = (self.embed_dim, self.kdim, self.vdim)
        actual_widths = (query_shape[-1], key_shape[-1], value_shape[-1])
        if actual_widths != expected_widths:
            raise ValueError(
                "query, key, and value embedding dimensions must be "
                f"{expected_widths}, received {actual_widths}"
            )
        _validate_input_dtypes(query, key, value, self._parameter_dtype())

        batch_size, target_length = _batch_and_length(
            query_shape,
            self.batch_first,
        )
        key_batch, source_length = _batch_and_length(key_shape, self.batch_first)
        value_batch, value_length = _batch_and_length(
            value_shape,
            self.batch_first,
        )
        if key_batch != batch_size or value_batch != batch_size:
            raise ValueError("query, key, and value batch dimensions must match")
        if source_length != value_length:
            raise ValueError("key and value sequence lengths must match")
        return _AttentionLayout(
            batch_size,
            target_length,
            source_length,
            unbatched,
        )

    def _project_heads(
        self,
        query: TensorLike,
        key: TensorLike,
        value: TensorLike,
        layout: _AttentionLayout,
    ) -> tuple[Tensor, Tensor, Tensor]:
        q_weight, k_weight, v_weight = self._projection_weights()
        q_bias, k_bias, v_bias = self._projection_biases()
        projected = (
            functional.linear(
                _batch_first(query, layout.unbatched, self.batch_first),
                q_weight,
                q_bias,
            ),
            functional.linear(
                _batch_first(key, layout.unbatched, self.batch_first),
                k_weight,
                k_bias,
            ),
            functional.linear(
                _batch_first(value, layout.unbatched, self.batch_first),
                v_weight,
                v_bias,
            ),
        )
        lengths = (
            layout.target_length,
            layout.source_length,
            layout.source_length,
        )
        heads = tuple(
            functional.transpose(
                functional.reshape(
                    tensor,
                    (
                        layout.batch_size,
                        length,
                        self.num_heads,
                        self.head_dim,
                    ),
                ),
                (0, 2, 1, 3),
            )
            for tensor, length in zip(projected, lengths, strict=True)
        )
        return heads[0], heads[1], heads[2]

    def _attention_weights(
        self,
        query_heads: Tensor,
        key_heads: Tensor,
        layout: _AttentionLayout,
        key_padding_mask: TensorLike | None,
        attn_mask: TensorLike | None,
        is_causal: bool,
    ) -> Tensor:
        scaled_query = functional.div(query_heads, sqrt(self.head_dim))
        scores = functional.matmul(
            scaled_query,
            functional.transpose(key_heads, (0, 1, 3, 2)),
        )
        if attn_mask is not None:
            scores = _apply_attention_mask(
                scores,
                attn_mask,
                layout.batch_size,
                self.num_heads,
                layout.target_length,
                layout.source_length,
            )
        if key_padding_mask is not None:
            scores = _apply_padding_mask(
                scores,
                key_padding_mask,
                layout.unbatched,
                layout.batch_size,
                layout.source_length,
            )
        if is_causal:
            causal = np.triu(
                np.ones(
                    (layout.target_length, layout.source_length),
                    dtype=np.bool_,
                ),
                k=1,
            )
            scores = _masked_scores(scores, causal)
        weights = functional.softmax(scores, axis=-1)
        return nn_functional.dropout(
            weights,
            p=self.dropout,
            training=self.training,
        )

    def _attention_output(
        self,
        attended: Tensor,
        layout: _AttentionLayout,
    ) -> Tensor:
        merged = functional.reshape(
            functional.transpose(attended, (0, 2, 1, 3)),
            (layout.batch_size, layout.target_length, self.embed_dim),
        )
        output = cast(Tensor, self.out_proj(merged))
        if layout.unbatched:
            return functional.squeeze(output, 0)
        if not self.batch_first:
            return functional.transpose(output, (1, 0, 2))
        return output

    def _parameter_dtype(self) -> DType:
        parameter = (
            self.in_proj_weight
            if self.in_proj_weight is not None
            else self.q_proj_weight
        )
        if parameter is None:
            raise RuntimeError("MultiheadAttention projection weights are missing")
        return parameter.dtype

    def _projection_weights(self) -> tuple[Tensor, Tensor, Tensor]:
        if self.in_proj_weight is None:
            if (
                self.q_proj_weight is None
                or self.k_proj_weight is None
                or self.v_proj_weight is None
            ):
                raise RuntimeError("MultiheadAttention projection weights are missing")
            return self.q_proj_weight, self.k_proj_weight, self.v_proj_weight
        return (
            functional.slice(
                self.in_proj_weight,
                [0],
                [self.embed_dim],
                axes=[0],
            ),
            functional.slice(
                self.in_proj_weight,
                [self.embed_dim],
                [2 * self.embed_dim],
                axes=[0],
            ),
            functional.slice(
                self.in_proj_weight,
                [2 * self.embed_dim],
                [3 * self.embed_dim],
                axes=[0],
            ),
        )

    def _projection_biases(
        self,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        if self.in_proj_bias is None:
            return None, None, None
        return (
            functional.slice(
                self.in_proj_bias,
                [0],
                [self.embed_dim],
                axes=[0],
            ),
            functional.slice(
                self.in_proj_bias,
                [self.embed_dim],
                [2 * self.embed_dim],
                axes=[0],
            ),
            functional.slice(
                self.in_proj_bias,
                [2 * self.embed_dim],
                [3 * self.embed_dim],
                axes=[0],
            ),
        )


class TransformerEncoderLayer(Module):
    """Self-attention and feedforward block preserving the input shape.

    Use (length, batch, d_model) or set batch_first=True for batch-major input.
    """

    self_attn: MultiheadAttention
    linear1: Linear
    dropout: Dropout
    linear2: Linear
    norm_first: bool
    norm1: LayerNorm
    norm2: LayerNorm
    dropout1: Dropout
    dropout2: Dropout
    activation: Activation

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str | Activation = "relu",
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        model_width = _positive_int(d_model, "d_model")
        feedforward_width = _positive_int(dim_feedforward, "dim_feedforward")
        if type(norm_first) is not bool:
            raise TypeError("norm_first must be a bool")
        self.self_attn = MultiheadAttention(
            model_width,
            nhead,
            dropout=dropout,
            bias=bias,
            batch_first=batch_first,
            device=device,
            dtype=dtype,
        )
        self.linear1 = Linear(
            model_width,
            feedforward_width,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(
            feedforward_width,
            model_width,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.norm_first = norm_first
        self.norm1 = LayerNorm(
            model_width,
            eps=layer_norm_eps,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.norm2 = LayerNorm(
            model_width,
            eps=layer_norm_eps,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.activation = _activation(activation)

    def forward(
        self,
        src: TensorLike,
        src_mask: TensorLike | None = None,
        src_key_padding_mask: TensorLike | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        if self.norm_first:
            normalized = cast(Tensor, self.norm1(src))
            attended = self._self_attention(
                normalized,
                src_mask,
                src_key_padding_mask,
                is_causal,
            )
            output = functional.add(src, attended)
            second_normalized = cast(Tensor, self.norm2(output))
            return functional.add(
                output,
                self._feed_forward(second_normalized),
            )

        attended = self._self_attention(
            src,
            src_mask,
            src_key_padding_mask,
            is_causal,
        )
        output = cast(Tensor, self.norm1(functional.add(src, attended)))
        return cast(
            Tensor,
            self.norm2(functional.add(output, self._feed_forward(output))),
        )

    def _self_attention(
        self,
        value: TensorLike,
        attention_mask: TensorLike | None,
        padding_mask: TensorLike | None,
        is_causal: bool,
    ) -> Tensor:
        attended, _ = cast(
            tuple[Tensor, Tensor | None],
            self.self_attn(
                value,
                value,
                value,
                key_padding_mask=padding_mask,
                need_weights=False,
                attn_mask=attention_mask,
                is_causal=is_causal,
            ),
        )
        return cast(Tensor, self.dropout1(attended))

    def _feed_forward(self, value: TensorLike) -> Tensor:
        hidden = cast(Tensor, self.linear1(value))
        activated = self.activation(hidden)
        if not isinstance(activated, Tensor):
            raise TypeError("activation must return a Tensor")
        dropped = cast(Tensor, self.dropout(activated))
        projected = cast(Tensor, self.linear2(dropped))
        return cast(Tensor, self.dropout2(projected))


def _validate_boolean_arguments(**arguments: bool) -> None:
    for name, value in arguments.items():
        if type(value) is not bool:
            raise TypeError(f"{name} must be a bool")


def _returned_attention_weights(
    weights: Tensor,
    unbatched: bool,
    need_weights: bool,
    average_attn_weights: bool,
) -> Tensor | None:
    if not need_weights:
        return None
    output = weights
    if average_attn_weights:
        output = functional.reduce_mean(output, 1, keepdims=False)
    if unbatched:
        output = functional.squeeze(output, 0)
    return output


def _batch_and_length(
    shape: tuple[int, ...],
    batch_first: bool,
) -> tuple[int, int]:
    if len(shape) == 2:
        return 1, shape[0]
    return (shape[0], shape[1]) if batch_first else (shape[1], shape[0])


def _batch_first(
    value: TensorLike,
    unbatched: bool,
    batch_first: bool,
) -> TensorLike:
    if unbatched:
        return functional.unsqueeze(value, 0)
    if batch_first:
        return value
    return functional.transpose(value, (1, 0, 2))


def _validate_input_dtypes(
    query: TensorLike,
    key: TensorLike,
    value: TensorLike,
    parameter_dtype: DType,
) -> None:
    dtypes = (_dtype_of(query), _dtype_of(key), _dtype_of(value))
    if any(dtype is not parameter_dtype for dtype in dtypes):
        names = ", ".join(dtype.value for dtype in dtypes)
        raise TypeError(
            f"query, key, and value dtypes ({names}) must match parameter dtype "
            f"{parameter_dtype.value}"
        )


def _apply_attention_mask(
    scores: Tensor,
    mask: TensorLike,
    batch_size: int,
    num_heads: int,
    target_length: int,
    source_length: int,
) -> Tensor:
    mask_shape = _shape(mask)
    if mask_shape == (target_length, source_length):
        return _masked_scores(scores, mask)
    expected = (batch_size * num_heads, target_length, source_length)
    if mask_shape == expected:
        expanded = functional.reshape(
            _mask_tensor(mask, scores),
            (batch_size, num_heads, target_length, source_length),
        )
        return _masked_scores(scores, expanded)
    raise ValueError(
        f"attn_mask must have shape {(target_length, source_length)} or "
        f"{expected}, received {mask_shape}"
    )


def _apply_padding_mask(
    scores: Tensor,
    mask: TensorLike,
    unbatched: bool,
    batch_size: int,
    source_length: int,
) -> Tensor:
    expected = (source_length,) if unbatched else (batch_size, source_length)
    mask_shape = _shape(mask)
    if mask_shape != expected:
        raise ValueError(
            f"key_padding_mask must have shape {expected}, received {mask_shape}"
        )
    expanded = functional.reshape(
        _mask_tensor(mask, scores),
        (batch_size, 1, 1, source_length),
    )
    return _masked_scores(scores, expanded)


def _masked_scores(scores: Tensor, mask: TensorLike) -> Tensor:
    prepared = _mask_tensor(mask, scores)
    if prepared.dtype is bool_dtype:
        negative_infinity = np.asarray(
            -np.inf,
            dtype=np.dtype(scores.dtype.value),
        )
        return functional.where(prepared, negative_infinity, scores)
    return functional.add(scores, prepared)


def _mask_tensor(mask: TensorLike, scores: Tensor) -> Tensor:
    if isinstance(mask, Tensor):
        if mask.dtype not in {bool_dtype, scores.dtype}:
            raise TypeError("floating masks must match the query dtype")
        return mask
    array = np.asarray(mask)
    if array.dtype.kind == "b":
        return Tensor._constant(array, scores.placement, dtype=bool_dtype)
    if array.dtype.kind != "f":
        raise TypeError("attention masks must have boolean or floating-point dtype")
    return Tensor._constant(array, scores.placement, dtype=scores.dtype)


def _activation(value: str | Activation) -> Activation:
    if value == "relu":
        return nn_functional.relu
    if value == "gelu":
        return nn_functional.gelu
    if not isinstance(value, str) and callable(value):
        return value
    raise ValueError("activation must be 'relu', 'gelu', or a callable")


def _probability(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("dropout must be a real number")
    resolved = float(value)
    if not np.isfinite(resolved) or not 0 <= resolved <= 1:
        raise ValueError("dropout must be between 0 and 1")
    return resolved


__all__ = ["MultiheadAttention", "TransformerEncoderLayer"]
