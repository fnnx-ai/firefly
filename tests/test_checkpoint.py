from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import firefly as ff
import onnx
from firefly.ir import OPSET_VERSION, Array


class _DropoutRegressor(ff.nn.Module):
    projection: ff.nn.Linear
    dropout: ff.nn.Dropout

    def __init__(self) -> None:
        super().__init__()
        self.projection = ff.nn.Linear(2, 1, dtype=ff.float64)
        self.dropout = ff.nn.Dropout(0.25)

    def forward(self, features: ff.Tensor) -> ff.Tensor:
        return cast(ff.Tensor, self.dropout(self.projection(features)))


class _BatchNormRegressor(ff.nn.Module):
    normalization: ff.nn.BatchNorm1d
    projection: ff.nn.Linear

    def __init__(self) -> None:
        super().__init__()
        self.normalization = ff.nn.BatchNorm1d(
            2,
            momentum=None,
            dtype=ff.float64,
        )
        self.projection = ff.nn.Linear(2, 1, dtype=ff.float64)

    def forward(self, features: ff.Tensor) -> ff.Tensor:
        return cast(ff.Tensor, self.projection(self.normalization(features)))


class _SourceArchitecture(ff.nn.Module):
    weight: ff.Parameter
    obsolete: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = ff.Parameter(np.ones((2, 2), dtype=np.float32))
        self.obsolete = ff.Parameter(np.ones((2,), dtype=np.float32))


class _TargetArchitecture(ff.nn.Module):
    weight: ff.Parameter
    required: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = ff.Parameter(np.zeros((3, 2), dtype=np.float32))
        self.required = ff.Parameter(np.zeros((1,), dtype=np.float32))


def _train_step(
    model: ff.nn.Module,
    optimizer: ff.optim.Optimizer,
    features: ff.Tensor,
    targets: ff.Tensor,
) -> None:
    prediction = cast(ff.Tensor, model(features))
    loss = ff.mse_loss(prediction, targets)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()


def _linear_onnx_model() -> onnx.ModelProto:
    features = onnx.helper.make_tensor_value_info(
        "features",
        onnx.TensorProto.DOUBLE,
        [4, 2],
    )
    prediction = onnx.helper.make_tensor_value_info(
        "prediction",
        onnx.TensorProto.DOUBLE,
        [4, 1],
    )
    weight = onnx.numpy_helper.from_array(
        np.asarray([[0.4], [-0.6]], dtype=np.float64),
        name="projection.weight",
    )
    bias = onnx.numpy_helper.from_array(
        np.asarray([0.2], dtype=np.float64),
        name="projection.bias",
    )
    return onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "MatMul",
                    ["features", "projection.weight"],
                    ["projected"],
                    name="projection",
                ),
                onnx.helper.make_node(
                    "Add",
                    ["projected", "projection.bias"],
                    ["prediction"],
                    name="bias",
                ),
            ],
            "external_linear",
            [features],
            [prediction],
            [weight, bias],
        ),
        opset_imports=[onnx.helper.make_opsetid("", OPSET_VERSION)],
        ir_version=10,
    )


def test_checkpoint_is_graph_free_namespaced_npz_with_metadata(
    tmp_path: Path,
) -> None:
    ff.manual_seed(1001)
    with ff.default_device("numpy"):
        model = _DropoutRegressor()
        optimizer = ff.optim.AdamW(model.parameters(), lr=0.02)
    path = tmp_path / "model.ffckpt"

    ff.save_checkpoint(model, optimizer, path)

    assert path.is_file()
    assert not (tmp_path / "model.ffckpt.npz").exists()
    with np.load(path, allow_pickle=False) as checkpoint:
        keys = set(checkpoint.files)
        metadata = cast(
            dict[str, Any],
            json.loads(str(checkpoint["metadata"].item())),
        )

    assert "parameters/projection.weight" in keys
    assert "parameters/projection.bias" in keys
    assert "optimizer/step/projection.weight" in keys
    assert "optimizer/first_moment/projection.weight" in keys
    assert "optimizer/second_moment/projection.weight" in keys
    assert "rng/initializer" in keys
    assert not any("graph" in key for key in keys)
    assert metadata["format"] == "firefly-checkpoint"
    assert metadata["firefly_version"] == ff.__version__
    assert metadata["optimizer"] == "AdamW"
    assert metadata["step"] == 0
    assert ff.save_checkpoint is ff.checkpoint.save
    assert ff.load_checkpoint is ff.checkpoint.load


def test_python_model_resume_restores_optimizer_and_dropout_rng(
    tmp_path: Path,
) -> None:
    ff.manual_seed(1002)
    features = ff.tensor(
        np.asarray(
            [[0.2, -0.4], [1.0, 0.3], [-0.5, 0.7], [0.8, -0.2]],
            dtype=np.float64,
        ),
        device="numpy",
    )
    targets = ff.tensor(
        np.asarray([[0.1], [0.7], [-0.6], [0.5]], dtype=np.float64),
        device="numpy",
    )
    with ff.default_device("numpy"):
        uninterrupted = _DropoutRegressor()
        uninterrupted_optimizer = ff.optim.AdamW(
            uninterrupted.parameters(),
            lr=0.025,
        )

    for _ in range(3):
        _train_step(uninterrupted, uninterrupted_optimizer, features, targets)
    path = tmp_path / "resume.ffckpt"
    ff.save_checkpoint(uninterrupted, uninterrupted_optimizer, path)
    with ff.default_device("numpy"):
        expected_initialization = ff.nn.Linear(
            3,
            2,
            dtype=ff.float64,
        ).state_dict()
    fresh_dropout_input = ff.tensor(
        np.ones((17,), dtype=np.float64),
        device="numpy",
    )
    expected_fresh_dropout = ff.dropout(
        fresh_dropout_input,
        probability=0.25,
        training=True,
    ).numpy()
    for _ in range(4):
        _train_step(uninterrupted, uninterrupted_optimizer, features, targets)
    expected = uninterrupted.state_dict()

    with ff.default_device("numpy"):
        resumed = _DropoutRegressor()
        resumed_optimizer = ff.optim.AdamW(resumed.parameters(), lr=0.025)
    ff.load_checkpoint(resumed, resumed_optimizer, path)
    with ff.default_device("numpy"):
        resumed_initialization = ff.nn.Linear(
            3,
            2,
            dtype=ff.float64,
        ).state_dict()

    assert resumed_optimizer.step_count == 3
    for name, value in resumed_initialization.items():
        np.testing.assert_array_equal(value, expected_initialization[name])
    resumed_fresh_dropout = ff.dropout(
        fresh_dropout_input,
        probability=0.25,
        training=True,
    ).numpy()
    np.testing.assert_array_equal(resumed_fresh_dropout, expected_fresh_dropout)
    for _ in range(4):
        _train_step(resumed, resumed_optimizer, features, targets)

    assert resumed_optimizer.step_count == 7
    for name, value in resumed.state_dict().items():
        np.testing.assert_array_equal(value, expected[name])


def test_ort_resume_without_training_dropout_restores_model_buffers(
    tmp_path: Path,
) -> None:
    pytest.importorskip(
        "onnxruntime",
        reason="ORT checkpoint resume requires onnxruntime",
    )
    ff.manual_seed(1003)
    features = ff.tensor(
        np.asarray(
            [[0.2, -0.4], [1.0, 0.3], [-0.5, 0.7], [0.8, -0.2]],
            dtype=np.float64,
        ),
        device="ort:cpu",
    )
    targets = ff.tensor(
        np.asarray([[0.1], [0.7], [-0.6], [0.5]], dtype=np.float64),
        device="ort:cpu",
    )
    with ff.default_device("ort:cpu"):
        uninterrupted = _BatchNormRegressor()
        uninterrupted_optimizer = ff.optim.Adam(
            uninterrupted.parameters(),
            lr=0.02,
        )

    for _ in range(3):
        _train_step(uninterrupted, uninterrupted_optimizer, features, targets)
    path = tmp_path / "ort-resume.ffckpt"
    ff.save_checkpoint(uninterrupted, uninterrupted_optimizer, path)
    for _ in range(4):
        _train_step(uninterrupted, uninterrupted_optimizer, features, targets)
    expected = uninterrupted.state_dict()

    with ff.default_device("ort:cpu"):
        resumed = _BatchNormRegressor()
        resumed_optimizer = ff.optim.Adam(resumed.parameters(), lr=0.02)
    ff.load_checkpoint(resumed, resumed_optimizer, path)
    for _ in range(4):
        _train_step(resumed, resumed_optimizer, features, targets)

    assert resumed_optimizer.step_count == 7
    for name, value in resumed.state_dict().items():
        np.testing.assert_array_equal(value, expected[name])


def test_imported_model_resume_uses_initializer_derived_names(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "external.onnx"
    onnx.save(_linear_onnx_model(), source_path)
    ff.manual_seed(1003)
    features = ff.tensor(
        np.asarray(
            [[0.2, -0.4], [1.0, 0.3], [-0.5, 0.7], [0.8, -0.2]],
            dtype=np.float64,
        ),
        device="numpy",
    )
    targets = ff.tensor(
        np.asarray([[0.1], [0.7], [-0.6], [0.5]], dtype=np.float64),
        device="numpy",
    )
    with ff.default_device("numpy"):
        uninterrupted = ff.onnx.load(source_path)
        uninterrupted_optimizer = ff.optim.SGD(
            uninterrupted.parameters(),
            lr=0.04,
            momentum=0.8,
        )

    for _ in range(2):
        _train_step(uninterrupted, uninterrupted_optimizer, features, targets)
    checkpoint_path = tmp_path / "imported.ffckpt"
    ff.save_checkpoint(uninterrupted, uninterrupted_optimizer, checkpoint_path)
    for _ in range(3):
        _train_step(uninterrupted, uninterrupted_optimizer, features, targets)
    expected = uninterrupted.state_dict()

    with ff.default_device("numpy"):
        resumed = ff.onnx.load(source_path)
        resumed_optimizer = ff.optim.SGD(
            resumed.parameters(),
            lr=0.04,
            momentum=0.8,
        )
    ff.load_checkpoint(resumed, resumed_optimizer, checkpoint_path)
    for _ in range(3):
        _train_step(resumed, resumed_optimizer, features, targets)

    assert list(dict(resumed.named_parameters())) == [
        "projection.weight",
        "projection.bias",
    ]
    assert resumed_optimizer.step_count == 5
    for name, value in resumed.state_dict().items():
        np.testing.assert_array_equal(value, expected[name])


def test_load_reports_all_state_mismatches_before_mutating(
    tmp_path: Path,
) -> None:
    source = _SourceArchitecture()
    source_optimizer = ff.optim.SGD(source.parameters(), lr=0.1, momentum=0.9)
    path = tmp_path / "architecture.ffckpt"
    ff.save_checkpoint(source, source_optimizer, path)

    target = _TargetArchitecture()
    target_optimizer = ff.optim.SGD(target.parameters(), lr=0.1, momentum=0.9)
    before = target.state_dict()

    with pytest.raises(ValueError, match="Error loading checkpoint") as error:
        ff.load_checkpoint(target, target_optimizer, path)

    message = str(error.value)
    assert "missing keys" in message
    assert "unexpected keys" in message
    assert "shape mismatches" in message
    for key in (
        "parameters/required",
        "optimizer/step/required",
        "optimizer/momentum_buffer/required",
        "parameters/obsolete",
        "optimizer/step/obsolete",
        "optimizer/momentum_buffer/obsolete",
        "parameters/weight",
        "optimizer/momentum_buffer/weight",
    ):
        assert key in message
    assert target_optimizer.step_count == 0
    for name, value in target.state_dict().items():
        np.testing.assert_array_equal(value, before[name])


def test_load_rejects_nonleaf_buffer_before_mutating_parameters(tmp_path: Path) -> None:
    ff.manual_seed(1005)
    model = ff.nn.Linear(2, 1)
    model.register_buffer("derived", model.weight + 1.0)
    optimizer = ff.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "computed.ffckpt"
    ff.save_checkpoint(model, optimizer, path)
    model.weight.sum().backward()
    optimizer.step()
    before = model.state_dict()

    with pytest.raises(ValueError, match="leaf"):
        ff.load_checkpoint(model, optimizer, path)

    assert optimizer.step_count == 1
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value, before[name])


def test_load_stages_device_allocations_before_committing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ff.manual_seed(1006)
    model = ff.nn.Linear(2, 1)
    optimizer = ff.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "linear.ffckpt"
    ff.save_checkpoint(model, optimizer, path)
    model.weight.sum().backward()
    optimizer.step()
    before = model.state_dict()

    backend = ff.backends.get_backend("numpy")
    store = backend.store

    def reject_scalar(value: Array, *, device: str) -> object:
        if value.shape == ():
            raise MemoryError("could not allocate step counter")
        return store(value, device=device)

    monkeypatch.setattr(backend, "store", reject_scalar)
    with pytest.raises(MemoryError, match="step counter"):
        ff.load_checkpoint(model, optimizer, path)

    assert optimizer.step_count == 1
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value, before[name])
