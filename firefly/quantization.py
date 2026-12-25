"""Quantization-aware training. Prepare the model before creating its optimizer."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt

import firefly.functional as functional
from firefly.dtypes import DType, DTypeLike, float32, int8, normalize_dtype, uint8
from firefly.ir import Array
from firefly.nn.layers import (
    Conv1d,
    Conv2d,
    Linear,
    _onnx_padding,
    _shape,
    _spatial_input,
)
from firefly.nn.module import Module, _buffer, _join_name
from firefly.placement import Placement, get_default_device
from firefly.tensor import Parameter, Tensor, TensorLike

type ExampleInputs = TensorLike | tuple[TensorLike, ...] | Mapping[str, TensorLike]
type ModuleFilter = Callable[[str, Module], bool]


@dataclass(frozen=True, slots=True)
class QConfig:
    """Configure int8 or uint8 quantization. An axis of None means per-tensor."""

    dtype: DTypeLike = int8
    weight_axis: int | None = 0
    activation_axis: int | None = None

    def __post_init__(self) -> None:
        resolved_dtype = normalize_dtype(self.dtype)
        if resolved_dtype not in {int8, uint8}:
            raise TypeError("QAT dtype must be int8 or uint8")
        _validate_axis(self.weight_axis, "weight_axis")
        _validate_axis(self.activation_axis, "activation_axis")
        object.__setattr__(self, "dtype", resolved_dtype)


class MinMaxObserver:
    """Track activation or weight ranges to estimate scales and zero points."""

    dtype: DType
    axis: int | None
    _minimum: Array | None
    _maximum: Array | None

    def __init__(
        self,
        dtype: DTypeLike = int8,
        axis: int | None = None,
    ) -> None:
        resolved_dtype = normalize_dtype(dtype)
        if resolved_dtype not in {int8, uint8}:
            raise TypeError("observer dtype must be int8 or uint8")
        _validate_axis(axis, "axis")
        self.dtype = resolved_dtype
        self.axis = axis
        self._minimum = None
        self._maximum = None

    def observe(self, value: TensorLike) -> None:
        array = value.numpy() if isinstance(value, Tensor) else np.asarray(value)
        if array.size == 0:
            raise ValueError("min-max observers cannot observe an empty tensor")
        if array.dtype.kind != "f":
            raise TypeError("min-max observers require floating-point tensors")
        if not np.all(np.isfinite(array)):
            raise ValueError("min-max observers require finite tensor values")

        values = np.asarray(array, dtype=np.float64)
        if self.axis is None:
            current_minimum = np.asarray(np.min(values), dtype=np.float64)
            current_maximum = np.asarray(np.max(values), dtype=np.float64)
        else:
            axis = _normalize_axis(self.axis, values.ndim)
            reduction_axes = tuple(
                index for index in range(values.ndim) if index != axis
            )
            current_minimum = np.min(values, axis=reduction_axes)
            current_maximum = np.max(values, axis=reduction_axes)
        if self._minimum is not None and self._minimum.shape != current_minimum.shape:
            raise ValueError(
                "observer axis size changed from "
                f"{self._minimum.shape} to {current_minimum.shape}"
            )
        self._minimum = (
            current_minimum
            if self._minimum is None
            else np.minimum(self._minimum, current_minimum)
        )
        self._maximum = (
            current_maximum
            if self._maximum is None
            else np.maximum(self._maximum, current_maximum)
        )

    def calculate_qparams(self) -> tuple[Array, Array]:
        if self._minimum is None or self._maximum is None:
            raise RuntimeError("min-max observer has not observed any values")
        quantized_info = np.iinfo(np.dtype(self.dtype.value))
        minimum = np.minimum(self._minimum, 0.0)
        maximum = np.maximum(self._maximum, 0.0)
        value_range = maximum - minimum
        levels = float(quantized_info.max - quantized_info.min)
        scale64 = np.divide(
            value_range,
            levels,
            out=np.ones_like(value_range),
            where=value_range > 0,
        )
        scale = np.asarray(scale64, dtype=np.float32)
        scale = np.where(scale > 0, scale, np.float32(1.0)).astype(np.float32)
        zero_point = np.rint(quantized_info.min - minimum / scale)
        zero_point = np.asarray(
            np.clip(zero_point, quantized_info.min, quantized_info.max),
            dtype=np.dtype(self.dtype.value),
        )
        return scale, zero_point


class FakeQuantize(Module):
    """Simulate quantization by quantizing and dequantizing floating-point values."""

    dtype: DType
    axis: int | None
    observer: MinMaxObserver
    observer_enabled: bool
    calibrated: bool
    scale: Tensor
    zero_point: Tensor

    def __init__(
        self,
        dtype: DTypeLike = int8,
        axis: int | None = None,
        *,
        device: str | Placement | None = None,
    ) -> None:
        super().__init__()
        resolved_dtype = normalize_dtype(dtype)
        if resolved_dtype not in {int8, uint8}:
            raise TypeError("fake-quant dtype must be int8 or uint8")
        _validate_axis(axis, "axis")
        self.dtype = resolved_dtype
        self.axis = axis
        self.observer = MinMaxObserver(resolved_dtype, axis)
        self.observer_enabled = True
        self.calibrated = False
        self.register_buffer(
            "scale",
            _buffer(np.asarray(1.0, dtype=np.float32), device=device),
        )
        self.register_buffer(
            "zero_point",
            _buffer(
                np.asarray(0, dtype=np.dtype(resolved_dtype.value)),
                device=device,
            ),
        )

    def forward(self, input: TensorLike) -> Tensor:
        if self.observer_enabled:
            self.observer.observe(input)
            placement = (
                input.placement if isinstance(input, Tensor) else self.scale.placement
            )
            self._set_qparams(*self.observer.calculate_qparams(), placement)
        return self.dequantize(self.quantize(input))

    def quantize(self, input: TensorLike) -> Tensor:
        self._require_calibrated()
        return functional.quantize_linear(
            input,
            self.scale,
            self.zero_point,
            axis=self.axis if self.axis is not None else 1,
        )

    def dequantize(self, input: TensorLike) -> Tensor:
        self._require_calibrated()
        return functional.dequantize_linear(
            input,
            self.scale,
            self.zero_point,
            axis=self.axis if self.axis is not None else 1,
        )

    def enable_observer(self) -> None:
        self.observer_enabled = True

    def disable_observer(self) -> None:
        self.observer_enabled = False

    def _set_qparams(
        self,
        scale: npt.ArrayLike,
        zero_point: npt.ArrayLike,
        placement: Placement,
    ) -> None:
        scale_array = np.asarray(scale, dtype=np.float32)
        zero_point_array = np.asarray(
            zero_point,
            dtype=np.dtype(self.dtype.value),
        )
        if scale_array.shape != zero_point_array.shape:
            raise ValueError("quantization scale and zero point must have equal shapes")
        if not np.all(np.isfinite(scale_array)) or np.any(scale_array <= 0):
            raise ValueError("quantization scales must be finite and positive")
        self.register_buffer("scale", _buffer(scale_array, device=placement))
        self.register_buffer(
            "zero_point",
            _buffer(zero_point_array, device=placement),
        )
        self.calibrated = True

    def _require_calibrated(self) -> None:
        if not self.calibrated:
            raise RuntimeError(
                "fake quantizer is not calibrated; run the prepared model with "
                "representative inputs before disabling observers or converting it"
            )


class _QATLinear(Module):
    in_features: int
    out_features: int
    weight: Parameter
    bias: Parameter | None
    input_fake_quant: FakeQuantize
    weight_fake_quant: FakeQuantize
    output_fake_quant: FakeQuantize

    def __init__(self, source: Linear, config: QConfig) -> None:
        super().__init__()
        _validate_qat_weight(source.weight)
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = source.weight
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = source.bias
        self.input_fake_quant = FakeQuantize(
            config.dtype,
            config.activation_axis,
            device=source.weight.placement,
        )
        self.weight_fake_quant = FakeQuantize(
            config.dtype,
            config.weight_axis,
            device=source.weight.placement,
        )
        self.output_fake_quant = FakeQuantize(
            config.dtype,
            config.activation_axis,
            device=source.weight.placement,
        )
        self.train(source.training)

    def forward(self, input: TensorLike) -> Tensor:
        input_shape = _shape(input)
        if not input_shape or input_shape[-1] != self.in_features:
            raise ValueError(
                f"Linear expected the last input dimension to be {self.in_features}, "
                f"received shape {input_shape}."
            )
        value = cast(Tensor, self.input_fake_quant(input))
        weight = cast(Tensor, self.weight_fake_quant(self.weight))
        return cast(
            Tensor,
            self.output_fake_quant(functional.linear(value, weight, self.bias)),
        )


class _QATConv(Module):
    rank: int
    layer_name: str
    in_channels: int
    out_channels: int
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    padding: str | tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int
    weight: Parameter
    bias: Parameter | None
    input_fake_quant: FakeQuantize
    weight_fake_quant: FakeQuantize
    output_fake_quant: FakeQuantize

    def __init__(self, source: Conv1d | Conv2d, config: QConfig) -> None:
        super().__init__()
        _validate_qat_weight(source.weight)
        self.rank = len(source.kernel_size)
        self.layer_name = type(source).__name__
        self.in_channels = source.in_channels
        self.out_channels = source.out_channels
        self.kernel_size = source.kernel_size
        self.stride = source.stride
        self.padding = source.padding
        self.dilation = source.dilation
        self.groups = source.groups
        self.weight = source.weight
        if source.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = source.bias
        self.input_fake_quant = FakeQuantize(
            config.dtype,
            config.activation_axis,
            device=source.weight.placement,
        )
        self.weight_fake_quant = FakeQuantize(
            config.dtype,
            config.weight_axis,
            device=source.weight.placement,
        )
        self.output_fake_quant = FakeQuantize(
            config.dtype,
            config.activation_axis,
            device=source.weight.placement,
        )
        self.train(source.training)

    def forward(self, input: TensorLike) -> Tensor:
        value, unbatched = _spatial_input(
            input,
            self.rank + 2,
            self.layer_name,
            channels=self.in_channels,
        )
        auto_pad, pads = _onnx_padding(self.padding)
        output = functional.conv(
            self.input_fake_quant(value),
            self.weight_fake_quant(self.weight),
            self.bias,
            auto_pad=auto_pad,
            dilations=self.dilation,
            group=self.groups,
            kernel_shape=self.kernel_size,
            pads=pads,
            strides=self.stride,
        )
        quantized = self.output_fake_quant(output)
        return functional.squeeze(quantized, 0) if unbatched else quantized


class _QuantizedLinear(Module):
    in_features: int
    out_features: int
    folded: bool
    weight: Tensor
    bias: Tensor | None
    input_quantizer: FakeQuantize
    weight_quantizer: FakeQuantize
    output_quantizer: FakeQuantize

    def __init__(self, source: _QATLinear) -> None:
        super().__init__()
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.input_quantizer = _frozen_quantizer(source.input_fake_quant)
        self.weight_quantizer = _frozen_quantizer(source.weight_fake_quant)
        self.output_quantizer = _frozen_quantizer(source.output_fake_quant)
        self.folded = (
            self.input_quantizer.axis is None
            and self.weight_quantizer.axis in (None, 0)
        )
        self.register_buffer(
            "weight",
            _buffer(
                source.weight_fake_quant.quantize(source.weight).numpy(),
                device=source.weight.placement,
            ),
        )
        self.register_buffer(
            "bias",
            None
            if source.bias is None
            else _buffer(source.bias.numpy(), device=source.bias.placement),
        )
        self.train(source.training)

    def forward(self, input: TensorLike) -> Tensor:
        input_shape = _shape(input)
        if not input_shape or input_shape[-1] != self.in_features:
            raise ValueError(
                f"Linear expected the last input dimension to be {self.in_features}, "
                f"received shape {input_shape}."
            )
        quantized_input = self.input_quantizer.quantize(input)
        if self.folded:
            accumulator = functional.matmul_integer(
                quantized_input,
                functional.transpose(self.weight, (1, 0)),
                self.input_quantizer.zero_point,
                self.weight_quantizer.zero_point,
            )
            output = functional.mul(
                functional.cast(accumulator, float32),
                functional.mul(
                    self.input_quantizer.scale,
                    self.weight_quantizer.scale,
                ),
            )
        else:
            output = functional.linear(
                self.input_quantizer.dequantize(quantized_input),
                self.weight_quantizer.dequantize(self.weight),
            )
        if self.bias is not None:
            output = functional.add(output, self.bias)
        return cast(Tensor, self.output_quantizer(output))


class _QuantizedConv(Module):
    rank: int
    layer_name: str
    in_channels: int
    out_channels: int
    kernel_size: tuple[int, ...]
    stride: tuple[int, ...]
    padding: str | tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int
    folded: bool
    weight: Tensor
    bias: Tensor | None
    quantized_bias: Tensor | None
    input_quantizer: FakeQuantize
    weight_quantizer: FakeQuantize
    output_quantizer: FakeQuantize

    def __init__(self, source: _QATConv) -> None:
        super().__init__()
        self.rank = source.rank
        self.layer_name = source.layer_name
        self.in_channels = source.in_channels
        self.out_channels = source.out_channels
        self.kernel_size = source.kernel_size
        self.stride = source.stride
        self.padding = source.padding
        self.dilation = source.dilation
        self.groups = source.groups
        self.input_quantizer = _frozen_quantizer(source.input_fake_quant)
        self.weight_quantizer = _frozen_quantizer(source.weight_fake_quant)
        self.output_quantizer = _frozen_quantizer(source.output_fake_quant)
        self.folded = (
            self.input_quantizer.axis is None
            and self.weight_quantizer.axis in (None, 0)
            and self.output_quantizer.axis is None
        )
        self.register_buffer(
            "weight",
            _buffer(
                source.weight_fake_quant.quantize(source.weight).numpy(),
                device=source.weight.placement,
            ),
        )
        self.register_buffer(
            "bias",
            None
            if source.bias is None
            else _buffer(source.bias.numpy(), device=source.bias.placement),
        )
        self.register_buffer("quantized_bias", self._quantized_bias())
        self.train(source.training)

    def forward(self, input: TensorLike) -> Tensor:
        value, unbatched = _spatial_input(
            input,
            self.rank + 2,
            self.layer_name,
            channels=self.in_channels,
        )
        auto_pad, pads = _onnx_padding(self.padding)
        quantized_input = self.input_quantizer.quantize(value)
        if self.folded:
            quantized_output = functional.qlinear_conv(
                quantized_input,
                self.input_quantizer.scale,
                self.input_quantizer.zero_point,
                self.weight,
                self.weight_quantizer.scale,
                self.weight_quantizer.zero_point,
                self.output_quantizer.scale,
                self.output_quantizer.zero_point,
                self.quantized_bias,
                auto_pad=auto_pad,
                dilations=self.dilation,
                group=self.groups,
                kernel_shape=self.kernel_size,
                pads=pads,
                strides=self.stride,
            )
            output = self.output_quantizer.dequantize(quantized_output)
        else:
            output = functional.conv(
                self.input_quantizer.dequantize(quantized_input),
                self.weight_quantizer.dequantize(self.weight),
                self.bias,
                auto_pad=auto_pad,
                dilations=self.dilation,
                group=self.groups,
                kernel_shape=self.kernel_size,
                pads=pads,
                strides=self.stride,
            )
            output = self.output_quantizer(output)
        return functional.squeeze(output, 0) if unbatched else output

    def _quantized_bias(self) -> Tensor | None:
        if not self.folded or self.bias is None:
            return None
        scale = self.input_quantizer.scale.numpy() * self.weight_quantizer.scale.numpy()
        values = np.rint(self.bias.numpy() / scale)
        limits = np.iinfo(np.int32)
        if np.any(values < limits.min) or np.any(values > limits.max):
            raise ValueError("quantized convolution bias exceeds the int32 range")
        return _buffer(
            values.astype(np.int32),
            device=self.bias.placement,
        )


def prepare_qat(
    model: Module,
    inputs: ExampleInputs | None = None,
    *,
    config: QConfig | None = None,
    module_filter: ModuleFilter | None = None,
) -> Module:
    """Replace selected layers in place and optionally calibrate them."""
    if not isinstance(model, Module):
        raise TypeError("model must be a firefly.nn.Module")
    if config is not None and not isinstance(config, QConfig):
        raise TypeError("config must be a QConfig")
    if module_filter is not None and not callable(module_filter):
        raise TypeError("module_filter must be callable")

    transformed, count = _prepare_module(
        model,
        "",
        config or QConfig(),
        module_filter,
        {},
    )
    if count == 0:
        raise ValueError("QAT found no selected Linear, Conv1d, or Conv2d modules")
    if inputs is not None:
        _calibrate(transformed, inputs)
    return transformed


def convert(model: Module) -> Module:
    """Replace prepared QAT layers in place with frozen inference layers."""
    if not isinstance(model, Module):
        raise TypeError("model must be a firefly.nn.Module")
    converted, count = _convert_module(model, {})
    if count == 0:
        raise ValueError("model does not contain prepared QAT modules")
    return converted


def enable_observers(model: Module) -> None:
    _set_observers(model, enabled=True)


def disable_observers(model: Module) -> None:
    _set_observers(model, enabled=False)


def _prepare_module(
    module: Module,
    path: str,
    config: QConfig,
    module_filter: ModuleFilter | None,
    transformed: dict[int, Module],
) -> tuple[Module, int]:
    existing = transformed.get(id(module))
    if existing is not None:
        return existing, 0
    selected = module_filter is None or module_filter(path, module)
    replacement: Module | None = None
    if selected and type(module) is Linear:
        replacement = _QATLinear(module, config)
    elif selected and type(module) in {Conv1d, Conv2d}:
        replacement = _QATConv(cast(Conv1d | Conv2d, module), config)
    if replacement is not None:
        transformed[id(module)] = replacement
        return replacement, 1

    transformed[id(module)] = module
    count = 0
    for name, child in tuple(module.named_children()):
        child_path = _join_name(path, name)
        prepared, additions = _prepare_module(
            child,
            child_path,
            config,
            module_filter,
            transformed,
        )
        if prepared is not child:
            module.add_module(name, prepared)
        count += additions
    return module, count


def _convert_module(
    module: Module,
    converted: dict[int, Module],
) -> tuple[Module, int]:
    existing = converted.get(id(module))
    if existing is not None:
        return existing, 0
    replacement: Module | None = None
    if isinstance(module, _QATLinear):
        replacement = _QuantizedLinear(module)
    elif isinstance(module, _QATConv):
        replacement = _QuantizedConv(module)
    if replacement is not None:
        converted[id(module)] = replacement
        return replacement, 1

    converted[id(module)] = module
    count = 0
    for name, child in tuple(module.named_children()):
        child_replacement, additions = _convert_module(child, converted)
        if child_replacement is not child:
            module.add_module(name, child_replacement)
        count += additions
    return module, count


def _frozen_quantizer(source: FakeQuantize) -> FakeQuantize:
    source._require_calibrated()
    result = FakeQuantize(
        source.dtype,
        source.axis,
        device=source.scale.placement,
    )
    result._set_qparams(
        source.scale.numpy(),
        source.zero_point.numpy(),
        source.scale.placement,
    )
    result.disable_observer()
    return result


def _set_observers(model: Module, *, enabled: bool) -> None:
    if not isinstance(model, Module):
        raise TypeError("model must be a firefly.nn.Module")
    for module in model.modules():
        if isinstance(module, FakeQuantize):
            if enabled:
                module.enable_observer()
            else:
                module.disable_observer()


def _calibrate(model: Module, inputs: ExampleInputs) -> None:
    placement = _model_placement(model)
    if isinstance(inputs, Mapping):
        if not inputs:
            raise ValueError("calibration inputs must not be empty")
        if any(not isinstance(name, str) or not name for name in inputs):
            raise ValueError("calibration input names must be non-empty strings")
        result = model(
            **{
                name: _calibration_tensor(value, placement)
                for name, value in inputs.items()
            }
        )
    elif isinstance(inputs, tuple):
        if not inputs:
            raise ValueError("calibration inputs must not be empty")
        result = model(
            *(_calibration_tensor(value, placement) for value in inputs),
        )
    else:
        result = model(_calibration_tensor(inputs, placement))
    _materialize_result(result)


def _materialize_result(result: object) -> None:
    if isinstance(result, Tensor):
        result.numpy()
        return
    if isinstance(result, Mapping):
        if not result:
            raise TypeError("calibrated model must return at least one Tensor")
        for value in result.values():
            _materialize_result(value)
        return
    if isinstance(result, (tuple, list)):
        if not result:
            raise TypeError("calibrated model must return at least one Tensor")
        for value in result:
            _materialize_result(value)
        return
    raise TypeError("calibrated model must return Tensors")


def _calibration_tensor(value: TensorLike, placement: Placement) -> Tensor:
    if isinstance(value, Tensor):
        if value.placement != placement:
            raise ValueError(
                f"calibration input is on {value.placement}, expected {placement}"
            )
        return value
    return Tensor(value, device=placement)


def _model_placement(model: Module) -> Placement:
    for parameter in model.parameters():
        return parameter.placement
    for value in model.buffers():
        return value.placement
    return get_default_device()


def _validate_qat_weight(weight: Parameter) -> None:
    if weight.dtype is not float32:
        raise TypeError(
            f"QAT training requires float32 weights, received {weight.dtype.value}"
        )


def _validate_axis(axis: int | None, name: str) -> None:
    if axis is not None and type(axis) is not int:
        raise TypeError(f"{name} must be an integer or None")


def _normalize_axis(axis: int, rank: int) -> int:
    if not -rank <= axis < rank:
        raise ValueError(f"observer axis {axis} is outside tensor rank {rank}")
    return axis % rank


__all__ = [
    "ExampleInputs",
    "FakeQuantize",
    "MinMaxObserver",
    "ModuleFilter",
    "QConfig",
    "convert",
    "disable_observers",
    "enable_observers",
    "prepare_qat",
]
