from __future__ import annotations

import json
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import firefly as ff
import onnx


class _BundleModel(ff.nn.Module):
    weight: ff.Parameter
    bias: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = ff.Parameter(
            np.asarray([[0.5, -0.25], [0.2, 0.4]], dtype=np.float32),
        )
        self.bias = ff.Parameter(np.asarray([0.1, -0.2], dtype=np.float32))

    def forward(self, features: ff.Tensor) -> dict[str, ff.Tensor]:
        return {"prediction": features @ self.weight + self.bias}


def _read_json(archive: tarfile.TarFile, name: str) -> Any:  # noqa: ANN401
    member = archive.extractfile(name)
    assert member is not None
    return json.loads(member.read())


def _train_model(
    features: np.ndarray[Any, np.dtype[np.float32]],
) -> _BundleModel:
    model = _BundleModel()
    target = ff.tensor(
        np.asarray(
            [[0.5, -0.5], [1.0, 0.25], [-0.25, 0.75]],
            dtype=np.float32,
        )
    )
    result = model(ff.tensor(features))
    loss = ff.mse_loss(result["prediction"], target)
    loss.backward()
    ff.optim.SGD(model.parameters(), lr=0.05).step()
    return model.eval()


def test_save_writes_uncompressed_single_onnx_pipeline_bundle(
    tmp_path: Path,
) -> None:
    features = np.asarray(
        [[1.0, -0.5], [0.25, 0.75], [-0.4, 1.2]],
        dtype=np.float32,
    )
    model = _train_model(features)
    path = tmp_path / "trained.fnnx"

    ff.save(
        model,
        path,
        inputs=features,
        dynamic_axes={
            "features": {0: "batch"},
            "prediction": {0: "batch"},
        },
    )

    with tarfile.open(path, "r:") as archive:
        names = set(archive.getnames())
        assert {
            "manifest.json",
            "ops.json",
            "variant_config.json",
            "dtypes.json",
            "env.json",
            "meta.json",
            "ops_artifacts/model/model.onnx",
        } <= names
        manifest = cast(dict[str, Any], _read_json(archive, "manifest.json"))
        ops = cast(list[dict[str, Any]], _read_json(archive, "ops.json"))
        variant = cast(dict[str, Any], _read_json(archive, "variant_config.json"))
        env = cast(dict[str, Any], _read_json(archive, "env.json"))
        metadata = cast(list[dict[str, Any]], _read_json(archive, "meta.json"))
        artifact = archive.extractfile("ops_artifacts/model/model.onnx")
        assert artifact is not None
        exported = onnx.load_model_from_string(artifact.read())

    assert manifest["variant"] == "pipeline"
    assert manifest["producer_name"] == "firefly-nn"
    assert manifest["producer_tags"] == ["firefly-nn::model:v1"]
    assert manifest["inputs"] == [
        {
            "name": "features",
            "content_type": "NDJSON",
            "dtype": "Array[float32]",
            "shape": ["batch", 2],
        }
    ]
    assert manifest["outputs"] == [
        {
            "name": "prediction",
            "content_type": "NDJSON",
            "dtype": "Array[float32]",
            "shape": ["batch", 2],
        }
    ]
    assert manifest["dynamic_attributes"] == []
    assert manifest["env_vars"] == []
    assert len(ops) == 1
    assert ops[0]["id"] == "model"
    assert ops[0]["op"] == "ONNX_v1"
    assert ops[0]["inputs"] == [{"dtype": "Array[float32]", "shape": ["batch", 2]}]
    assert ops[0]["outputs"] == [{"dtype": "Array[float32]", "shape": ["batch", 2]}]
    assert ops[0]["attributes"] == {
        "opsets": [{"domain": "ai.onnx", "version": 24}],
        "requires_ort_extensions": False,
        "has_external_data": False,
        "onnx_ir_version": 10,
        "used_operators": {"ai.onnx": ["Add", "MatMul"]},
    }
    assert ops[0]["dynamic_attributes"] == {}
    assert variant == {
        "nodes": [
            {
                "op_instance_id": "model",
                "inputs": ["features"],
                "outputs": ["prediction"],
                "extra_dynattrs": {},
            }
        ]
    }
    assert env["python3::conda_pip"]["python_version"]
    dependencies = env["python3::conda_pip"]["dependencies"]
    assert len(dependencies) == 2
    assert dependencies[1]["package"] == "onnxruntime>=1.24"
    assert dependencies[0]["package"].startswith("fnnx[core]==")
    assert metadata == [
        {
            "id": "firefly_model",
            "producer": "firefly-nn",
            "producer_version": ff.__version__,
            "producer_tags": ["firefly-nn::model:v1"],
            "payload": {},
        }
    ]
    onnx.checker.check_model(exported)


def test_save_round_trips_through_fnnx_runtime_and_firefly_load(
    tmp_path: Path,
) -> None:
    pytest.importorskip(
        "onnxruntime",
        reason="FNNX runtime execution requires onnxruntime",
    )
    runtime_module = pytest.importorskip(
        "fnnx.runtime",
        reason="FNNX runtime is unavailable",
    )
    features = np.asarray(
        [[1.0, -0.5], [0.25, 0.75], [-0.4, 1.2]],
        dtype=np.float32,
    )
    model = _train_model(features)
    path = tmp_path / "round-trip.fnnx"
    expected = model(ff.tensor(features))["prediction"].numpy()

    ff.save(model, path, inputs={"features": features})

    runtime_outputs = cast(
        dict[str, np.ndarray[Any, np.dtype[Any]]],
        runtime_module.Runtime(str(path)).compute({"features": features}, {}),
    )
    loaded = ff.load(path)
    loaded_output = loaded(features)
    assert isinstance(loaded_output, ff.Tensor)
    np.testing.assert_allclose(
        runtime_outputs["prediction"],
        expected,
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        loaded_output.numpy(),
        expected,
        rtol=1e-5,
        atol=1e-6,
    )
    assert list(dict(loaded.named_parameters())) == ["weight", "bias"]

    target = ff.tensor(np.zeros_like(expected))
    initial_loss = ff.mse_loss(loaded_output, target).item()
    ff.mse_loss(loaded(features), target).backward()
    ff.optim.SGD(loaded.parameters(), lr=0.05).step()

    assert ff.mse_loss(loaded(features), target).item() < initial_loss


def test_load_rejects_multi_node_bundles(tmp_path: Path) -> None:
    features = np.ones((2, 2), dtype=np.float32)
    path = tmp_path / "single.fnnx"
    directory = tmp_path / "multi"
    ff.save(_BundleModel().eval(), path, inputs=features)
    with tarfile.open(path, "r:") as archive:
        archive.extractall(directory, filter="data")

    ops_path = directory / "ops.json"
    variant_path = directory / "variant_config.json"
    ops = cast(list[dict[str, Any]], json.loads(ops_path.read_text()))
    variant = cast(dict[str, Any], json.loads(variant_path.read_text()))
    duplicate_op = dict(ops[0])
    duplicate_op["id"] = "model_2"
    ops.append(duplicate_op)
    nodes = cast(list[dict[str, Any]], variant["nodes"])
    duplicate_node = dict(nodes[0])
    duplicate_node["op_instance_id"] = "model_2"
    nodes.append(duplicate_node)
    ops_path.write_text(json.dumps(ops))
    variant_path.write_text(json.dumps(variant))

    with pytest.raises(ValueError, match="Multi-node.*not yet supported"):
        ff.load(directory)


def test_public_fnnx_aliases_are_exposed() -> None:
    aliases: Sequence[object] = (ff.save, ff.load, ff.fnnx.save, ff.fnnx.load)

    assert aliases[0] is aliases[2]
    assert aliases[1] is aliases[3]
