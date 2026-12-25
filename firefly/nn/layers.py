from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from math import prod, sqrt
from typing import Self, overload

import numpy as np

import firefly.functional as functional
from firefly.dtypes import DType, DTypeLike, float32, int64, normalize_dtype
from firefly.ir import Array
from firefly.placement import Placement
from firefly.tensor import (
    _GRAPH_CAPTURE,
    _TRACE_SCOPE,
    Parameter,
    Tensor,
    TensorLike,
    _random_normal,
    _random_uniform,
    evaluate,
)

from .module import _TRACED_MODULE_PATHS, Module, _buffer

type Size = int | Sequence[int]
type Padding = str | int | Sequence[int]

_FLOAT_DTYPES = frozenset((DType.FLOAT16, DType.FLOAT32, DType.FLOAT64))


class Linear(Module):
    """Map (..., in_features) to (..., out_features) with an optional bias.

    The weight has shape (out_features, in_features). Weight and bias use
    PyTorch's uniform initialization.
    """

    in_features: int
    out_features: int
    weight: Parameter
    bias: Parameter | None

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.in_features = _positive_int(in_features, "in_features")
        self.out_features = _positive_int(out_features, "out_features")
        resolved_dtype = _floating_dtype(dtype)
        bound = 1.0 / sqrt(self.in_features)
        self.weight = Parameter(
            _uniform(
                (self.out_features, self.in_features),
                -bound,
                bound,
                dtype=resolved_dtype,
            ),
            device=device,
        )
        if bias:
            self.bias = Parameter(
                _uniform(
                    self.out_features,
                    -bound,
                    bound,
                    dtype=resolved_dtype,
                ),
                device=device,
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, input: TensorLike) -> Tensor:
        input_shape = _shape(input)
        if not input_shape or input_shape[-1] != self.in_features:
            raise ValueError(
                f"Linear expected the last input dimension to be {self.in_features}, "
                f"received shape {input_shape}."
            )
        return functional.linear(input, self.weight, self.bias)


class Conv1d(Module):
    """1D convolution on channel-first sequences with optional batch axis."""

    in_channels: int
    out_channels: int
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    padding: str | tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int
    padding_mode: str
    weight: Parameter
    bias: Parameter | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Size,
        stride: Size = 1,
        padding: Padding = 0,
        dilation: Size = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.in_channels, self.out_channels, self.groups = _channels(
            in_channels,
            out_channels,
            groups,
        )
        self.kernel_size = _spatial_tuple(kernel_size, 1, "kernel_size", positive=True)
        self.stride = _spatial_tuple(stride, 1, "stride", positive=True)
        self.padding = _padding_value(padding, 1, self.stride)
        self.dilation = _spatial_tuple(dilation, 1, "dilation", positive=True)
        self.padding_mode = _padding_mode(padding_mode)
        self.weight, parameter_bias = _conv_parameters(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.groups,
            transposed=False,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        if parameter_bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = parameter_bias

    def forward(self, input: TensorLike) -> Tensor:
        value, unbatched = _spatial_input(
            input,
            3,
            type(self).__name__,
            channels=self.in_channels,
        )
        auto_pad, pads = _onnx_padding(self.padding)
        output = functional.conv(
            value,
            self.weight,
            self.bias,
            auto_pad=auto_pad,
            dilations=self.dilation,
            group=self.groups,
            kernel_shape=self.kernel_size,
            pads=pads,
            strides=self.stride,
        )
        return functional.squeeze(output, 0) if unbatched else output


class Conv2d(Module):
    """2D convolution on (batch, channels, height, width) or unbatched images."""

    in_channels: int
    out_channels: int
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    padding: str | tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int
    padding_mode: str
    weight: Parameter
    bias: Parameter | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Size,
        stride: Size = 1,
        padding: Padding = 0,
        dilation: Size = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.in_channels, self.out_channels, self.groups = _channels(
            in_channels,
            out_channels,
            groups,
        )
        self.kernel_size = _pair(kernel_size, "kernel_size", positive=True)
        self.stride = _pair(stride, "stride", positive=True)
        self.padding = _padding_value(padding, 2, self.stride)
        self.dilation = _pair(dilation, "dilation", positive=True)
        self.padding_mode = _padding_mode(padding_mode)
        self.weight, parameter_bias = _conv_parameters(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.groups,
            transposed=False,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        if parameter_bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = parameter_bias

    def forward(self, input: TensorLike) -> Tensor:
        value, unbatched = _spatial_input(
            input,
            4,
            type(self).__name__,
            channels=self.in_channels,
        )
        auto_pad, pads = _onnx_padding(self.padding)
        output = functional.conv(
            value,
            self.weight,
            self.bias,
            auto_pad=auto_pad,
            dilations=self.dilation,
            group=self.groups,
            kernel_shape=self.kernel_size,
            pads=pads,
            strides=self.stride,
        )
        return functional.squeeze(output, 0) if unbatched else output


class ConvTranspose2d(Module):
    """Transposed convolution for spatial upsampling of channel-first images."""

    in_channels: int
    out_channels: int
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    output_padding: tuple[int, int]
    groups: int
    dilation: tuple[int, int]
    padding_mode: str
    weight: Parameter
    bias: Parameter | None

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Size,
        stride: Size = 1,
        padding: Size = 0,
        output_padding: Size = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: Size = 1,
        padding_mode: str = "zeros",
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.in_channels, self.out_channels, self.groups = _channels(
            in_channels,
            out_channels,
            groups,
        )
        self.kernel_size = _pair(kernel_size, "kernel_size", positive=True)
        self.stride = _pair(stride, "stride", positive=True)
        self.padding = _pair(padding, "padding")
        self.output_padding = _pair(output_padding, "output_padding")
        self.dilation = _pair(dilation, "dilation", positive=True)
        for index, output_pad in enumerate(self.output_padding):
            if output_pad >= max(self.stride[index], self.dilation[index]):
                raise ValueError(
                    "output_padding must be smaller than either stride or dilation"
                )
        self.padding_mode = _padding_mode(padding_mode)
        self.weight, parameter_bias = _conv_parameters(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.groups,
            transposed=True,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        if parameter_bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = parameter_bias

    def forward(self, input: TensorLike) -> Tensor:
        value, unbatched = _spatial_input(
            input,
            4,
            type(self).__name__,
            channels=self.in_channels,
        )
        output = functional.conv_transpose(
            value,
            self.weight,
            self.bias,
            dilations=self.dilation,
            group=self.groups,
            kernel_shape=self.kernel_size,
            output_padding=self.output_padding,
            pads=_symmetric_pads(self.padding),
            strides=self.stride,
        )
        return functional.squeeze(output, 0) if unbatched else output


class MaxPool2d(Module):
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
    return_indices: bool
    ceil_mode: bool

    def __init__(
        self,
        kernel_size: Size,
        stride: Size | None = None,
        padding: Size = 0,
        dilation: Size = 1,
        return_indices: bool = False,
        ceil_mode: bool = False,
    ) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel_size", positive=True)
        self.stride = (
            self.kernel_size
            if stride is None
            else _pair(stride, "stride", positive=True)
        )
        self.padding = _pair(padding, "padding")
        _validate_pool_padding(self.padding, self.kernel_size)
        self.dilation = _pair(dilation, "dilation", positive=True)
        self.return_indices = bool(return_indices)
        self.ceil_mode = bool(ceil_mode)

    def forward(self, input: TensorLike) -> Tensor | tuple[Tensor, Tensor]:
        value, unbatched = _spatial_input(input, 4, type(self).__name__)
        output = functional.max_pool(
            value,
            self.kernel_size,
            ceil_mode=self.ceil_mode,
            dilations=self.dilation,
            pads=_symmetric_pads(self.padding),
            strides=self.stride,
            return_indices=self.return_indices,
        )
        if isinstance(output, tuple):
            if not unbatched:
                return output
            return (
                functional.squeeze(output[0], 0),
                functional.squeeze(output[1], 0),
            )
        return functional.squeeze(output, 0) if unbatched else output


class AvgPool2d(Module):
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    ceil_mode: bool
    count_include_pad: bool

    def __init__(
        self,
        kernel_size: Size,
        stride: Size | None = None,
        padding: Size = 0,
        ceil_mode: bool = False,
        count_include_pad: bool = True,
        divisor_override: int | None = None,
    ) -> None:
        super().__init__()
        if divisor_override is not None:
            raise ValueError("divisor_override is not supported in firefly v1")
        self.kernel_size = _pair(kernel_size, "kernel_size", positive=True)
        self.stride = (
            self.kernel_size
            if stride is None
            else _pair(stride, "stride", positive=True)
        )
        self.padding = _pair(padding, "padding")
        _validate_pool_padding(self.padding, self.kernel_size)
        self.ceil_mode = bool(ceil_mode)
        self.count_include_pad = bool(count_include_pad)

    def forward(self, input: TensorLike) -> Tensor:
        value, unbatched = _spatial_input(input, 4, type(self).__name__)
        output = functional.average_pool(
            value,
            self.kernel_size,
            ceil_mode=self.ceil_mode,
            count_include_pad=self.count_include_pad,
            pads=_symmetric_pads(self.padding),
            strides=self.stride,
        )
        return functional.squeeze(output, 0) if unbatched else output


class GlobalAvgPool2d(Module):
    def forward(self, input: TensorLike) -> Tensor:
        value, unbatched = _spatial_input(input, 4, type(self).__name__)
        output = functional.global_average_pool(value)
        return functional.squeeze(output, 0) if unbatched else output


class _BatchNorm(Module):
    num_features: int
    eps: float
    momentum: float | None
    affine: bool
    track_running_stats: bool
    weight: Parameter | None
    bias: Parameter | None
    running_mean: Tensor | None
    running_var: Tensor | None
    num_batches_tracked: Tensor | None
    _input_ranks: frozenset[int]
    _dtype: DType

    def __init__(
        self,
        num_features: int,
        eps: float,
        momentum: float | None,
        affine: bool,
        track_running_stats: bool,
        device: str | Placement | None,
        dtype: DTypeLike | None,
        *,
        bias: bool,
    ) -> None:
        super().__init__()
        self.num_features = _positive_int(num_features, "num_features")
        if not np.isfinite(eps) or eps < 0:
            raise ValueError("eps must be a finite non-negative number")
        if momentum is not None and (
            not np.isfinite(momentum) or not 0 <= momentum <= 1
        ):
            raise ValueError("momentum must be None or between 0 and 1")
        self.eps = float(eps)
        self.momentum = None if momentum is None else float(momentum)
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)
        self._dtype = _floating_dtype(dtype)

        if self.affine:
            self.weight = Parameter(
                _ones(self.num_features, dtype=self._dtype),
                device=device,
            )
            if bias:
                self.bias = Parameter(
                    _zeros(self.num_features, dtype=self._dtype),
                    device=device,
                )
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        if self.track_running_stats:
            self.register_buffer(
                "running_mean",
                _buffer(
                    _zeros(self.num_features, dtype=self._dtype),
                    device=device,
                ),
            )
            self.register_buffer(
                "running_var",
                _buffer(
                    _ones(self.num_features, dtype=self._dtype),
                    device=device,
                ),
            )
            self.register_buffer(
                "num_batches_tracked",
                _buffer(np.asarray(0, dtype=np.int64), dtype=int64, device=device),
            )
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)
            self.register_buffer("num_batches_tracked", None)

    def forward(self, input: TensorLike) -> Tensor:
        input_shape = _shape(input)
        if len(input_shape) not in self._input_ranks:
            expected = ", ".join(str(rank) for rank in sorted(self._input_ranks))
            raise ValueError(
                f"{type(self).__name__} expects input rank {expected}, "
                f"received shape {input_shape}."
            )
        if input_shape[1] != self.num_features:
            raise ValueError(
                f"{type(self).__name__} expected {self.num_features} channels, "
                f"received {input_shape[1]}."
            )

        scale: TensorLike = (
            self.weight
            if self.weight is not None
            else _ones(self.num_features, dtype=self._dtype)
        )
        offset: TensorLike = (
            self.bias
            if self.bias is not None
            else _zeros(self.num_features, dtype=self._dtype)
        )
        running_mean: TensorLike = (
            self.running_mean
            if self.running_mean is not None
            else _zeros(self.num_features, dtype=self._dtype)
        )
        running_var: TensorLike = (
            self.running_var
            if self.running_var is not None
            else _ones(self.num_features, dtype=self._dtype)
        )
        use_batch_statistics = self.training or not self.track_running_stats
        sample_count = prod((input_shape[0], *input_shape[2:]))
        if use_batch_statistics and sample_count == 1:
            raise ValueError(
                f"{type(self).__name__} training requires more than one "
                "value per channel"
            )
        if _TRACE_SCOPE.get() is not None and use_batch_statistics:
            # ORT may overwrite the training kernel's running statistics.
            running_mean = _zeros(self.num_features, dtype=self._dtype)
            running_var = _ones(self.num_features, dtype=self._dtype)
        outputs = functional.batch_normalization(
            input,
            scale,
            offset,
            running_mean,
            running_var,
            epsilon=self.eps,
            # Zero momentum exposes the batch statistics independently of old buffers.
            momentum=0.0,
            training=use_batch_statistics and sample_count > 0,
        )
        if (
            self.training
            and self.track_running_stats
            and _TRACED_MODULE_PATHS.get() is None
        ):
            self._update_statistics(outputs, sample_count)
        return outputs[0] if isinstance(outputs, tuple) else outputs

    def _update_statistics(
        self,
        outputs: Tensor | tuple[Tensor, Tensor, Tensor],
        sample_count: int,
    ) -> None:
        if (
            self.running_mean is None
            or self.running_var is None
            or self.num_batches_tracked is None
        ):
            raise RuntimeError("BatchNorm running statistics are not initialized.")
        if _TRACE_SCOPE.get() is not None:
            self.num_batches_tracked = self.num_batches_tracked + 1
            if isinstance(outputs, tuple) and self.momentum != 0:
                _, batch_mean, batch_var = outputs
                weight = (
                    self.momentum
                    if self.momentum is not None
                    else 1.0 / functional.cast(self.num_batches_tracked, self._dtype)
                )
                corrected = batch_var * (sample_count / (sample_count - 1))
                self.running_mean = (
                    1 - weight
                ) * self.running_mean + weight * batch_mean
                self.running_var = (1 - weight) * self.running_var + weight * corrected
            return
        count = int(self.num_batches_tracked.item()) + 1
        factor = self.momentum if self.momentum is not None else 1.0 / count
        device = self.running_mean.placement
        if isinstance(outputs, tuple) and factor:
            # Snapshot both statistics before an optimizer changes upstream weights.
            _, batch_mean, batch_var = outputs
            mean, variance = evaluate(batch_mean, batch_var)
            mean = (1 - factor) * self.running_mean.numpy() + factor * mean
            unbiased = variance * (sample_count / (sample_count - 1))
            variance = (1 - factor) * self.running_var.numpy() + factor * unbiased
            self.running_mean = _buffer(mean, device=device)
            self.running_var = _buffer(variance, device=device)
        self.num_batches_tracked = _buffer(
            np.asarray(count, dtype=np.int64), device=device
        )


class BatchNorm1d(_BatchNorm):
    """Batch normalization with unit scale and zero bias defaults."""

    _input_ranks = frozenset((2, 3))

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__(
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype,
            bias=bias,
        )


class BatchNorm2d(_BatchNorm):
    """Spatial batch normalization with unit scale and zero bias defaults."""

    _input_ranks = frozenset((4,))

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__(
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            device,
            dtype,
            bias=bias,
        )


class LayerNorm(Module):
    """Layer normalization with unit weight and zero bias defaults."""

    normalized_shape: tuple[int, ...]
    eps: float
    elementwise_affine: bool
    weight: Parameter | None
    bias: Parameter | None

    def __init__(
        self,
        normalized_shape: Size,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.normalized_shape = _normalized_shape(normalized_shape)
        if not np.isfinite(eps) or eps < 0:
            raise ValueError("eps must be a finite non-negative number")
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        resolved_dtype = _floating_dtype(dtype)
        if self.elementwise_affine:
            self.weight = Parameter(
                _ones(self.normalized_shape, dtype=resolved_dtype),
                device=device,
            )
            if bias:
                self.bias = Parameter(
                    _zeros(self.normalized_shape, dtype=resolved_dtype),
                    device=device,
                )
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, input: TensorLike) -> Tensor:
        shape = _shape(input)
        _check_normalized_shape(shape, self.normalized_shape)
        scale: TensorLike = (
            self.weight
            if self.weight is not None
            else np.ones(self.normalized_shape, dtype=np.dtype(_dtype_of(input).value))
        )
        return functional.layer_normalization(
            input,
            scale,
            self.bias,
            axis=-len(self.normalized_shape),
            epsilon=self.eps,
        )


class GroupNorm(Module):
    num_groups: int
    num_channels: int
    eps: float
    affine: bool
    weight: Parameter | None
    bias: Parameter | None

    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.num_groups = _positive_int(num_groups, "num_groups")
        self.num_channels = _positive_int(num_channels, "num_channels")
        if num_channels % num_groups:
            raise ValueError("num_channels must be divisible by num_groups")
        if not np.isfinite(eps) or eps < 0:
            raise ValueError("eps must be a finite non-negative number")
        self.eps = float(eps)
        self.affine = bool(affine)
        if self.affine:
            resolved = _floating_dtype(dtype)
            self.weight = Parameter(_ones(num_channels, dtype=resolved), device=device)
            self.bias = Parameter(_zeros(num_channels, dtype=resolved), device=device)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, input: TensorLike) -> Tensor:
        shape = _shape(input)
        if len(shape) < 2 or shape[1] != self.num_channels:
            raise ValueError(f"expected {self.num_channels} channels, received {shape}")
        return functional.group_norm(
            input, self.num_groups, self.weight, self.bias, self.eps
        )


class RMSNorm(Module):
    """RMS normalization with PyTorch's unit-weight initialization."""

    normalized_shape: tuple[int, ...]
    eps: float | None
    elementwise_affine: bool
    weight: Parameter | None

    def __init__(
        self,
        normalized_shape: Size,
        eps: float | None = None,
        elementwise_affine: bool = True,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.normalized_shape = _normalized_shape(normalized_shape)
        if eps is not None and (not np.isfinite(eps) or eps < 0):
            raise ValueError("eps must be None or a finite non-negative number")
        self.eps = None if eps is None else float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = Parameter(
                _ones(self.normalized_shape, dtype=_floating_dtype(dtype)),
                device=device,
            )
        else:
            self.register_parameter("weight", None)

    def forward(self, input: TensorLike) -> Tensor:
        _check_normalized_shape(_shape(input), self.normalized_shape)
        return functional.rms_norm(
            input,
            self.normalized_shape,
            self.weight,
            epsilon=self.eps,
        )


class Embedding(Module):
    """Embedding table initialized from N(0, 1), with a zero padding row."""

    num_embeddings: int
    embedding_dim: int
    padding_idx: int | None
    weight: Parameter

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        max_norm: float | None = None,
        norm_type: float = 2.0,
        scale_grad_by_freq: bool = False,
        sparse: bool = False,
        *,
        device: str | Placement | None = None,
        dtype: DTypeLike | None = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = _positive_int(num_embeddings, "num_embeddings")
        self.embedding_dim = _positive_int(embedding_dim, "embedding_dim")
        if max_norm is not None:
            raise ValueError("max_norm is not supported in firefly v1")
        if norm_type != 2.0:
            raise ValueError("norm_type values other than 2.0 are not supported")
        if scale_grad_by_freq:
            raise ValueError("scale_grad_by_freq is not supported in firefly v1")
        if sparse:
            raise ValueError("sparse gradients are not supported in firefly v1")
        if padding_idx is not None:
            if not -self.num_embeddings <= padding_idx < self.num_embeddings:
                raise ValueError("padding_idx is outside the embedding table")
            padding_idx %= self.num_embeddings
        self.padding_idx = padding_idx
        values = _normal(
            (self.num_embeddings, self.embedding_dim),
            dtype=_floating_dtype(dtype),
        )
        if self.padding_idx is not None:
            values[self.padding_idx] = 0
        self.weight = Parameter(values, device=device)

    def forward(self, input: TensorLike) -> Tensor:
        if _dtype_of(input) not in {DType.INT32, DType.INT64}:
            raise TypeError("Embedding indices must have dtype int32 or int64")
        indices = (
            input
            if isinstance(input, Tensor)
            else Tensor._constant(input, self.weight.placement)
        )
        output = functional.embedding(indices, self.weight)
        if self.padding_idx is None:
            return output
        leaf = self.weight._expression.leaf
        if leaf is None:
            raise RuntimeError("Embedding weight must be a leaf parameter")
        if (capture := _GRAPH_CAPTURE.get()) is not None:
            padding_value = functional.gather(capture.detach(leaf), self.padding_idx)
        else:
            padding_value = Tensor._constant(
                self.weight.numpy()[self.padding_idx],
                self.weight.placement,
            )
        padding_mask = functional.unsqueeze(
            functional.equal(
                indices,
                np.asarray(
                    self.padding_idx,
                    dtype=np.dtype(_dtype_of(indices).value),
                ),
            ),
            -1,
        )
        return functional.where(
            padding_mask,
            padding_value,
            output,
        )


class Dropout(Module):
    """Randomly zero elements with probability p during training. eval() disables it."""

    p: float
    inplace: bool

    def __init__(self, p: float = 0.5, inplace: bool = False) -> None:
        super().__init__()
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("p must be between 0 and 1")
        if inplace:
            raise ValueError("in-place operations are not supported")
        self.p = float(p)
        self.inplace = False

    def forward(self, input: TensorLike) -> Tensor:
        if self.training and self.p == 1:
            return functional.mul(input, 0.0)
        return functional.dropout(
            input,
            probability=self.p,
            training=self.training,
        )


class ReLU(Module):
    inplace: bool

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        if inplace:
            raise ValueError("in-place operations are not supported")
        self.inplace = False

    def forward(self, input: TensorLike) -> Tensor:
        return functional.relu(input)


class LeakyReLU(Module):
    negative_slope: float
    inplace: bool

    def __init__(
        self,
        negative_slope: float = 0.01,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        if not np.isfinite(negative_slope):
            raise ValueError("negative_slope must be finite")
        if inplace:
            raise ValueError("in-place operations are not supported")
        self.negative_slope = float(negative_slope)
        self.inplace = False

    def forward(self, input: TensorLike) -> Tensor:
        return functional.leaky_relu(input, self.negative_slope)


class GELU(Module):
    """Use the exact activation by default or set approximate='tanh'."""

    approximate: str

    def __init__(self, approximate: str = "none") -> None:
        super().__init__()
        if approximate not in {"none", "tanh"}:
            raise ValueError("approximate must be 'none' or 'tanh'")
        self.approximate = approximate

    def forward(self, input: TensorLike) -> Tensor:
        return functional.gelu(input, self.approximate)


class SiLU(Module):
    inplace: bool

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        if inplace:
            raise ValueError("in-place operations are not supported")
        self.inplace = False

    def forward(self, input: TensorLike) -> Tensor:
        return functional.silu(input)


class Sigmoid(Module):
    def forward(self, input: TensorLike) -> Tensor:
        return functional.sigmoid(input)


class Tanh(Module):
    def forward(self, input: TensorLike) -> Tensor:
        return functional.tanh(input)


class Softmax(Module):
    dim: int

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, input: TensorLike) -> Tensor:
        return functional.softmax(input, self.dim)


class Flatten(Module):
    start_dim: int
    end_dim: int

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        if type(start_dim) is not int or type(end_dim) is not int:
            raise TypeError("start_dim and end_dim must be integers")
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, input: TensorLike) -> Tensor:
        shape = _shape(input)
        start, end = _flatten_dimensions(len(shape), self.start_dim, self.end_dim)
        flattened = int(prod(shape[start : end + 1]))
        output_shape = (*shape[:start], flattened, *shape[end + 1 :])
        return functional.reshape(input, output_shape)


class Identity(Module):
    def forward(self, input: TensorLike) -> Tensor:
        return functional.identity(input)


class Sequential(Module):
    """Chain modules that each accept and return one tensor, in insertion order."""

    def __init__(
        self,
        *modules: Module | Mapping[str, Module],
    ) -> None:
        super().__init__()
        if len(modules) == 1 and isinstance(modules[0], Mapping):
            for name, module in modules[0].items():
                self.add_module(name, module)
            return
        for index, entry in enumerate(modules):
            if not isinstance(entry, Module):
                raise TypeError("Sequential entries must be Module instances")
            self.add_module(str(index), entry)

    def forward(self, input: Tensor) -> Tensor:
        output = input
        for module in self.children():
            result = module(output)
            if not isinstance(result, Tensor):
                raise TypeError("Sequential modules must return one Tensor")
            output = result
        return output

    @overload
    def __getitem__(self, index: int) -> Module: ...

    @overload
    def __getitem__(self, index: slice) -> Sequential: ...

    def __getitem__(self, index: int | slice) -> Module | Sequential:
        modules = tuple(self.children())
        if isinstance(index, slice):
            return Sequential(*modules[index])
        return modules[index]

    def __iter__(self) -> Iterator[Module]:
        return self.children()

    def __len__(self) -> int:
        return len(self._modules)

    def append(self, module: Module) -> Self:
        self.add_module(str(len(self)), module)
        return self


class ModuleList(Module):
    """Register layers by index. The parent module controls when each layer runs."""

    def __init__(self, modules: Iterable[Module] | None = None) -> None:
        super().__init__()
        if modules is not None:
            self.extend(modules)

    @overload
    def __getitem__(self, index: int) -> Module: ...

    @overload
    def __getitem__(self, index: slice) -> ModuleList: ...

    def __getitem__(self, index: int | slice) -> Module | ModuleList:
        modules = tuple(self.children())
        if isinstance(index, slice):
            return ModuleList(modules[index])
        return modules[index]

    def __setitem__(self, index: int, module: Module) -> None:
        key = tuple(self._modules)[index]
        self.add_module(key, module)

    def __iter__(self) -> Iterator[Module]:
        return self.children()

    def __len__(self) -> int:
        return len(self._modules)

    def append(self, module: Module) -> Self:
        self.add_module(str(len(self)), module)
        return self

    def extend(self, modules: Iterable[Module]) -> Self:
        for module in modules:
            self.append(module)
        return self


class ModuleDict(Module):
    """Register layers by name. Select and call them from the parent's forward()."""

    def __init__(self, modules: Mapping[str, Module] | None = None) -> None:
        super().__init__()
        if modules is not None:
            self.update(modules)

    def __getitem__(self, key: str) -> Module:
        module = self._modules[key]
        if module is None:
            raise KeyError(key)
        return module

    def __setitem__(self, key: str, module: Module) -> None:
        self.add_module(key, module)

    def __contains__(self, key: object) -> bool:
        return key in self._modules

    def __iter__(self) -> Iterator[str]:
        return iter(self._modules)

    def __len__(self) -> int:
        return len(self._modules)

    def keys(self) -> Iterator[str]:
        return iter(self._modules)

    def values(self) -> Iterator[Module]:
        return self.children()

    def items(self) -> Iterator[tuple[str, Module]]:
        return self.named_children()

    def update(self, modules: Mapping[str, Module]) -> None:
        for key, module in modules.items():
            self.add_module(key, module)


class CrossEntropyLoss(Module):
    """Pass raw logits and integer target indices. See ff.cross_entropy."""

    weight: Tensor | None
    ignore_index: int
    reduction: str
    label_smoothing: float

    def __init__(
        self,
        weight: TensorLike | None = None,
        ignore_index: int = -100,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", _loss_weight(weight))
        self.ignore_index = ignore_index
        self.reduction = _reduction(reduction)
        if label_smoothing != 0:
            raise ValueError("label_smoothing is not supported in firefly v1")
        self.label_smoothing = 0.0

    def forward(self, input: TensorLike, target: TensorLike) -> Tensor:
        return functional.cross_entropy(
            input,
            target,
            self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )


class MSELoss(Module):
    reduction: str

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = _reduction(reduction)

    def forward(self, input: TensorLike, target: TensorLike) -> Tensor:
        return functional.mse_loss(input, target, reduction=self.reduction)


class L1Loss(Module):
    reduction: str

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = _reduction(reduction)

    def forward(self, input: TensorLike, target: TensorLike) -> Tensor:
        return functional.l1_loss(input, target, reduction=self.reduction)


def _conv_parameters(
    in_channels: int,
    out_channels: int,
    kernel_size: Sequence[int],
    groups: int,
    *,
    transposed: bool,
    bias: bool,
    device: str | Placement | None,
    dtype: DTypeLike | None,
) -> tuple[Parameter, Parameter | None]:
    resolved_dtype = _floating_dtype(dtype)
    if transposed:
        shape = (in_channels, out_channels // groups, *kernel_size)
        fan_in = (out_channels // groups) * prod(kernel_size)
    else:
        shape = (out_channels, in_channels // groups, *kernel_size)
        fan_in = (in_channels // groups) * prod(kernel_size)
    bound = 1.0 / sqrt(fan_in)
    weight = Parameter(
        _uniform(shape, -bound, bound, dtype=resolved_dtype),
        device=device,
    )
    parameter_bias = (
        Parameter(
            _uniform(out_channels, -bound, bound, dtype=resolved_dtype),
            device=device,
        )
        if bias
        else None
    )
    return weight, parameter_bias


def _channels(
    in_channels: int,
    out_channels: int,
    groups: int,
) -> tuple[int, int, int]:
    resolved_in = _positive_int(in_channels, "in_channels")
    resolved_out = _positive_int(out_channels, "out_channels")
    resolved_groups = _positive_int(groups, "groups")
    if resolved_in % resolved_groups or resolved_out % resolved_groups:
        raise ValueError("in_channels and out_channels must be divisible by groups")
    return resolved_in, resolved_out, resolved_groups


def _floating_dtype(dtype: DTypeLike | None) -> DType:
    resolved = float32 if dtype is None else normalize_dtype(dtype)
    if resolved not in _FLOAT_DTYPES:
        raise TypeError("neural-network layers require a floating-point dtype")
    return resolved


def _zeros(shape: Size, *, dtype: DType) -> Array:
    return np.zeros(_array_shape(shape), dtype=np.dtype(dtype.value))


def _ones(shape: Size, *, dtype: DType) -> Array:
    return np.ones(_array_shape(shape), dtype=np.dtype(dtype.value))


def _uniform(
    shape: Size,
    low: float,
    high: float,
    *,
    dtype: DType,
) -> Array:
    values = _random_uniform(low, high, _array_shape(shape))
    return values.astype(np.dtype(dtype.value))


def _normal(shape: Size, *, dtype: DType) -> Array:
    values = _random_normal(0.0, 1.0, _array_shape(shape))
    return values.astype(np.dtype(dtype.value))


def _array_shape(shape: Size) -> tuple[int, ...]:
    return (shape,) if isinstance(shape, int) else tuple(shape)


def _positive_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _spatial_tuple(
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
        qualifier = "positive " if positive else "non-negative "
        raise ValueError(f"{name} must contain {rank} {qualifier}integers")
    return values


def _pair(
    value: Size,
    name: str,
    *,
    positive: bool = False,
) -> tuple[int, int]:
    values = _spatial_tuple(value, 2, name, positive=positive)
    return values[0], values[1]


def _padding_value(
    padding: Padding,
    rank: int,
    stride: Sequence[int],
) -> str | tuple[int, ...]:
    if isinstance(padding, str):
        resolved = padding.lower()
        if resolved not in {"same", "valid"}:
            raise ValueError("padding must be 'same', 'valid', or non-negative")
        if resolved == "same" and any(value != 1 for value in stride):
            raise ValueError("padding='same' is not supported for strided convolutions")
        return resolved
    return _spatial_tuple(padding, rank, "padding")


def _padding_mode(mode: str) -> str:
    if mode != "zeros":
        raise ValueError("Only padding_mode='zeros' is supported in firefly v1")
    return mode


def _onnx_padding(
    padding: str | tuple[int, ...],
) -> tuple[str, tuple[int, ...] | None]:
    if padding == "same":
        return "SAME_UPPER", None
    if padding == "valid":
        return "VALID", None
    if not isinstance(padding, tuple):
        raise RuntimeError("Invalid convolution padding.")
    return "NOTSET", _symmetric_pads(padding)


def _symmetric_pads(padding: Sequence[int]) -> tuple[int, ...]:
    return (*padding, *padding)


def _validate_pool_padding(
    padding: Sequence[int],
    kernel_size: Sequence[int],
) -> None:
    if any(pad > kernel // 2 for pad, kernel in zip(padding, kernel_size, strict=True)):
        raise ValueError("padding must be at most half of kernel_size")


def _spatial_input(
    input: TensorLike,
    rank: int,
    layer: str,
    *,
    channels: int | None = None,
) -> tuple[TensorLike, bool]:
    shape = _shape(input)
    unbatched = len(shape) == rank - 1
    if not unbatched and len(shape) != rank:
        raise ValueError(
            f"{layer} expects rank {rank - 1} or {rank}, received shape {shape}."
        )
    channel_axis = 0 if unbatched else 1
    if channels is not None and shape[channel_axis] != channels:
        raise ValueError(
            f"{layer} expected {channels} input channels, "
            f"received {shape[channel_axis]}."
        )
    if unbatched:
        return functional.unsqueeze(input, 0), True
    return input, False


def _shape(input: TensorLike) -> tuple[int, ...]:
    return input.shape if isinstance(input, Tensor) else np.asarray(input).shape


def _dtype_of(input: TensorLike) -> DType:
    if isinstance(input, Tensor):
        return input.dtype
    array = np.asarray(input)
    if not isinstance(input, np.ndarray) and array.dtype.kind == "f":
        return float32
    return normalize_dtype(array.dtype)


def _normalized_shape(shape: Size) -> tuple[int, ...]:
    values = (shape,) if isinstance(shape, int) else tuple(shape)
    if not values or any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("normalized_shape must contain positive integers")
    return values


def _check_normalized_shape(
    input_shape: tuple[int, ...],
    normalized_shape: tuple[int, ...],
) -> None:
    if (
        len(normalized_shape) > len(input_shape)
        or input_shape[-len(normalized_shape) :] != normalized_shape
    ):
        raise ValueError(
            f"Expected trailing dimensions {normalized_shape}, "
            f"received shape {input_shape}."
        )


def _flatten_dimensions(rank: int, start_dim: int, end_dim: int) -> tuple[int, int]:
    dimension_count = max(rank, 1)
    start = start_dim + dimension_count if start_dim < 0 else start_dim
    end = end_dim + dimension_count if end_dim < 0 else end_dim
    if not 0 <= start < dimension_count:
        raise ValueError(f"start_dim {start_dim} is outside input rank {rank}")
    if not 0 <= end < dimension_count:
        raise ValueError(f"end_dim {end_dim} is outside input rank {rank}")
    if start > end:
        raise ValueError("start_dim must be less than or equal to end_dim")
    return start, end


def _loss_weight(weight: TensorLike | None) -> Tensor | None:
    if weight is None:
        return None
    if isinstance(weight, Tensor):
        return _buffer(
            weight.numpy(),
            dtype=weight.dtype,
            device=weight.placement,
        )
    dtype = _dtype_of(weight)
    return _buffer(np.asarray(weight), dtype=dtype)


def _reduction(reduction: str) -> str:
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    return reduction
