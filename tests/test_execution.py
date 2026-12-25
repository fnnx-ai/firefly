from pathlib import Path

import numpy as np
import pytest

import firefly as ff
from firefly.backends import get_backend


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
@pytest.mark.parametrize("seed", [None, 42])
def test_dropout_mask_belongs_to_one_forward(device: str, seed: int | None) -> None:
    if device == "ort:cpu":
        pytest.importorskip("onnxruntime")
    ff.manual_seed(101)
    values = ff.tensor(np.ones(128, np.float32), device=device, requires_grad=True)
    output, mask = ff.dropout(values, 0.25, seed=seed, return_mask=True)
    observed = output.numpy()
    assert np.any(observed == 0)
    assert np.any(observed > 0)

    np.testing.assert_array_equal(mask.numpy(), observed != 0)
    np.testing.assert_array_equal(output.numpy(), observed)
    output.sum().backward()
    assert values.grad is not None
    np.testing.assert_array_equal(values.grad.numpy(), observed)


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_dropout_next_step_survives_checkpoint(device: str, tmp_path: Path) -> None:
    if device == "ort:cpu":
        pytest.importorskip("onnxruntime")
    ff.manual_seed(32)
    with ff.default_device(device):
        model = ff.nn.Sequential(ff.nn.Linear(8, 8), ff.nn.Dropout(0.5))
        optimizer = ff.optim.SGD(model.parameters(), lr=0.01)
        data = np.ones((8, 8), dtype=np.float32)

        def step() -> None:
            optimizer.zero_grad()
            model(data).sum().backward()
            optimizer.step()

        step()
        path = tmp_path / "dropout.ffckpt"
        ff.save_checkpoint(model, optimizer, path)
        step()
        expected = model.state_dict()
        ff.load_checkpoint(model, optimizer, path)
        step()
        for name, value in model.state_dict().items():
            np.testing.assert_array_equal(value, expected[name])


def test_executables_evict_least_recently_used_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib

    module = importlib.import_module("firefly.tensor")
    monkeypatch.setattr(module, "_CACHE_LIMIT", 2)
    ff.manual_seed(11)
    backend = get_backend("numpy")
    before = backend.compile_count
    for size in (1, 2, 1, 3, 1, 2):
        ff.relu(ff.tensor(np.zeros(size, dtype=np.float32))).numpy()
    assert backend.compile_count == before + 4
    ff.clear_cache()
    ff.relu(ff.tensor(np.zeros(2, dtype=np.float32))).numpy()
    assert backend.compile_count == before + 5
