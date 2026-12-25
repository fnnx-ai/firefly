from pathlib import Path

import numpy as np
import pytest

import firefly as ff


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_batch_norm_freezes_statistics_before_optimizer_step(device: str) -> None:
    if device == "ort:cpu":
        pytest.importorskip("onnxruntime")
    with ff.default_device(device):
        weight = ff.Parameter([1.0])
        layer = ff.nn.BatchNorm1d(1, momentum=0.25)
        optimizer = ff.optim.SGD([weight], lr=0.5)
        inputs = ff.tensor([[1.0], [3.0]])
        expected_mean = 0.0
        expected_var = 1.0
        for scale in (1.0, 0.5):
            optimizer.zero_grad()
            output = layer(inputs * weight)
            loss = output.sum() + weight.sum()
            loss.backward()
            optimizer.step()

            expected_mean = 0.75 * expected_mean + 0.25 * 2 * scale
            expected_var = 0.75 * expected_var + 0.25 * 2 * scale**2
            state = layer.state_dict()
            np.testing.assert_allclose(state["running_mean"], [expected_mean])
            np.testing.assert_allclose(state["running_var"], [expected_var])


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_batch_norm_training_graph_has_no_history(device: str) -> None:
    if device == "ort:cpu":
        pytest.importorskip("onnxruntime")
    with ff.default_device(device):
        layer = ff.nn.BatchNorm2d(2)
        inputs = ff.tensor(np.arange(16, dtype=np.float32).reshape(2, 2, 2, 2))
        for _ in range(32):
            output = layer(inputs)
            assert len(output.graph.nodes) == 1
            assert all(not value.graph.nodes for value in layer.buffers())


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_checkpoint_restores_into_already_trained_batch_norm(
    device: str, tmp_path: Path
) -> None:
    if device == "ort:cpu":
        pytest.importorskip("onnxruntime")
    with ff.default_device(device):
        layer = ff.nn.BatchNorm1d(2)
        optimizer = ff.optim.SGD(layer.parameters(), lr=0.1, momentum=0.9)
        inputs = ff.tensor([[1.0, 3.0], [3.0, 7.0]])
        path = tmp_path / "trained.ffckpt"

        def step() -> None:
            optimizer.zero_grad()
            layer(inputs).sum().backward()
            optimizer.step()

        step()
        ff.save_checkpoint(layer, optimizer, path)
        step()
        expected = layer.state_dict()
        ff.load_checkpoint(layer, optimizer, path)
        assert optimizer.step_count == 1
        assert all(parameter.grad is None for parameter in layer.parameters())
        step()
        for name, value in layer.state_dict().items():
            np.testing.assert_array_equal(value, expected[name])
