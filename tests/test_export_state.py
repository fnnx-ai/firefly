from pathlib import Path

import numpy as np
import pytest

import firefly as ff


class _SharedOffset(ff.nn.Module):
    offset: ff.Tensor
    shared: ff.Tensor

    def __init__(self, offset: ff.Tensor) -> None:
        super().__init__()
        self.register_buffer("offset", offset)
        self.register_buffer("shared", offset)

    def forward(self, value: ff.Tensor) -> ff.Tensor:
        return value + self.offset + self.shared


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
@pytest.mark.parametrize("computed", [False, True])
def test_export_preserves_shared_buffers(
    device: str, computed: bool, tmp_path: Path
) -> None:
    if device == "ort:cpu":
        pytest.importorskip("onnxruntime")
    with ff.default_device(device):
        offset = ff.tensor(np.array([1.0, -2.0], dtype=np.float32))
        if computed:
            offset = offset * 2.0
        model = _SharedOffset(offset).eval()
        inputs = np.ones((3, 2), dtype=np.float32)
        expected = model(ff.tensor(inputs)).numpy()

        ff.save(model, tmp_path / "model.fnnx", inputs)
        assert model.offset is model.shared is offset
        np.testing.assert_array_equal(model(ff.tensor(inputs)).numpy(), expected)
        exported = ff.load(tmp_path / "model.fnnx", parameters="none")
        assert exported.input_names == ("value",)
        assert len(list(exported.buffers())) == 1
        np.testing.assert_array_equal(exported(inputs).numpy(), expected)


def test_failed_static_export_preserves_nested_state(tmp_path: Path) -> None:
    observer = ff.quantization.FakeQuantize()
    model = ff.nn.Sequential(observer, ff.nn.BatchNorm1d(2))
    buffers = dict(model.named_buffers())
    initial = model.state_dict()
    inputs = np.arange(6, dtype=np.float32).reshape(3, 2)

    with pytest.raises(ValueError, match="training mode"):
        ff.save(model, tmp_path / "invalid.fnnx", inputs, static=True)

    assert model[0] is observer
    assert not observer.calibrated
    for name, buffer in model.named_buffers():
        assert buffer is buffers[name]
        np.testing.assert_array_equal(buffer.numpy(), initial[name])


def test_export_does_not_calibrate_live_observers() -> None:
    model = ff.quantization.FakeQuantize()
    inputs = np.array([[-2.0, 3.0]], dtype=np.float32)
    scale = model.scale

    ff.onnx.export(model, inputs)

    assert model.scale is scale
    assert not model.calibrated
    with pytest.raises(RuntimeError, match="has not observed"):
        model.observer.calculate_qparams()
