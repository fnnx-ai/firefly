from __future__ import annotations

from importlib.util import find_spec

import numpy as np
import pytest

import firefly as ff


def _mlp() -> ff.nn.Sequential:
    return ff.nn.Sequential(
        ff.nn.Linear(3, 5),
        ff.nn.ReLU(),
        ff.nn.Linear(5, 2),
    )


def test_min_max_observer_calculates_per_axis_int8_parameters() -> None:
    values = np.asarray(
        [[-3.0, -0.5, 1.0], [0.5, 2.0, 4.0]],
        dtype=np.float32,
    )
    observer = ff.quantization.MinMaxObserver(dtype=ff.int8, axis=0)

    observer.observe(values)
    scale, zero_point = observer.calculate_qparams()

    assert scale.shape == (2,)
    assert zero_point.shape == (2,)
    assert scale.dtype == np.float32
    assert zero_point.dtype == np.int8
    assert np.all(scale > 0)


def test_prepare_qat_supports_per_axis_uint8_activations_and_weights() -> None:
    ff.manual_seed(1801)
    model = ff.nn.Linear(3, 2, bias=False)
    inputs = np.asarray(
        [[-1.0, 0.25, 1.5], [0.5, -0.75, 0.1]],
        dtype=np.float32,
    )
    config = ff.quantization.QConfig(
        dtype=ff.uint8,
        weight_axis=0,
        activation_axis=-1,
    )

    qat_model = ff.quantization.prepare_qat(model, inputs, config=config)
    ff.quantization.disable_observers(qat_model)
    fake_quantizers = tuple(
        module
        for module in qat_model.modules()
        if isinstance(module, ff.quantization.FakeQuantize)
    )

    assert len(fake_quantizers) == 3
    assert {quantizer.scale.shape for quantizer in fake_quantizers} == {(2,), (3,)}
    assert all(quantizer.zero_point.dtype is ff.uint8 for quantizer in fake_quantizers)
    assert {"QuantizeLinear", "DequantizeLinear"} <= {
        node.op_type for node in qat_model(ff.tensor(inputs)).graph.nodes
    }

    expected = qat_model(inputs).numpy()
    converted = ff.quantization.convert(qat_model)
    actual = converted(ff.tensor(inputs))
    converted_ops = {node.op_type for node in actual.graph.nodes}
    assert "MatMul" in converted_ops
    assert "MatMulInteger" not in converted_ops
    assert {"QuantizeLinear", "DequantizeLinear"} <= converted_ops
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-6)


def test_qat_rejects_invalid_configuration_and_uncalibrated_conversion() -> None:
    with pytest.raises(TypeError, match="int8 or uint8"):
        ff.quantization.QConfig(dtype=ff.float32)
    with pytest.raises(ValueError, match="no selected"):
        ff.quantization.prepare_qat(
            ff.nn.Sequential(ff.nn.ReLU()),
            np.ones((2, 3), dtype=np.float32),
        )

    qat_model = ff.quantization.prepare_qat(ff.nn.Linear(3, 2))
    ff.quantization.disable_observers(qat_model)
    with pytest.raises(RuntimeError, match="not calibrated"):
        qat_model(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(RuntimeError, match="not calibrated"):
        ff.quantization.convert(qat_model)


def test_qat_ste_trains_and_linear_conversion_uses_integer_matmul() -> None:
    ff.manual_seed(1802)
    inputs = np.asarray(
        [
            [-1.0, -0.5, 0.25],
            [-0.5, 0.25, 1.0],
            [0.25, 1.0, -0.75],
            [1.0, -0.25, 0.5],
        ],
        dtype=np.float32,
    )
    targets = np.zeros((4, 2), dtype=np.float32)
    qat_model = ff.quantization.prepare_qat(
        _mlp(),
        inputs,
        config=ff.quantization.QConfig(weight_axis=None),
    )
    assert all(
        quantizer.axis is None and quantizer.dtype is ff.int8
        for quantizer in qat_model.modules()
        if isinstance(quantizer, ff.quantization.FakeQuantize)
    )
    optimizer = ff.optim.SGD(qat_model.parameters(), lr=0.08)
    initial_loss = ff.mse_loss(qat_model(inputs), targets).item()

    for _ in range(20):
        loss = ff.mse_loss(qat_model(inputs), targets)
        loss.backward()
        assert all(parameter.grad is not None for parameter in qat_model.parameters())
        optimizer.step()
        optimizer.zero_grad()

    final_loss = ff.mse_loss(qat_model(inputs), targets).item()
    assert final_loss < initial_loss

    ff.quantization.disable_observers(qat_model)
    expected = qat_model(inputs).numpy()
    converted = ff.quantization.convert(qat_model)
    actual = converted(inputs).numpy()
    converted_ops = tuple(
        node.op_type for node in converted(ff.tensor(inputs)).graph.nodes
    )

    assert converted_ops.count("MatMulInteger") == 2
    assert "QuantizeLinear" in converted_ops
    assert "DequantizeLinear" in converted_ops
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_conv_conversion_folds_qdq_into_qlinear_conv() -> None:
    ff.manual_seed(1803)
    inputs = np.linspace(-1.0, 1.0, 25, dtype=np.float32).reshape(1, 1, 5, 5)
    qat_model = ff.quantization.prepare_qat(
        ff.nn.Conv2d(1, 2, 3, padding=1),
        inputs,
    )
    ff.quantization.disable_observers(qat_model)
    expected = qat_model(inputs).numpy()

    converted = ff.quantization.convert(qat_model)
    actual_tensor = converted(ff.tensor(inputs))

    assert "QLinearConv" in {node.op_type for node in actual_tensor.graph.nodes}
    np.testing.assert_allclose(
        actual_tensor.numpy(),
        expected,
        rtol=0,
        atol=0.02,
    )


@pytest.mark.skipif(
    find_spec("onnxruntime") is None,
    reason="converted-model parity requires the 'ort' extra",
)
def test_ort_executes_converted_qat_model_with_fake_quant_parity() -> None:
    ff.manual_seed(1804)
    inputs = np.asarray(
        [[-1.0, 0.2, 0.75], [0.1, -0.5, 1.0]],
        dtype=np.float32,
    )
    qat_model = ff.quantization.prepare_qat(
        _mlp(),
        inputs,
        config=ff.quantization.QConfig(weight_axis=None),
    )
    ff.quantization.disable_observers(qat_model)
    expected = qat_model(inputs).numpy()

    converted = ff.quantization.convert(qat_model).to("ort:cpu")
    actual = converted(ff.tensor(inputs, device="ort:cpu")).numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
