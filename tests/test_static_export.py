from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import pytest

import firefly as ff
import onnx
from firefly.ir import OPERATOR_REGISTRY
from tests.test_numpy_backend import _CASES, KernelCase, _reference_outputs


class _CompileResult(Protocol):
    header_path: Path


class _CompileBundle(Protocol):
    def __call__(
        self,
        bundle_path: Path,
        output_dir: Path,
        *,
        prefix: str,
    ) -> _CompileResult: ...


class _StaticModel(ff.nn.Module):
    weight: ff.Parameter
    bias: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = ff.Parameter(
            np.asarray([[0.5, -0.25], [0.2, 0.4]], dtype=np.float32),
        )
        self.bias = ff.Parameter(np.asarray([0.1, -0.2], dtype=np.float32))

    def forward(self, features: ff.Tensor) -> ff.Tensor:
        return features @ self.weight + self.bias


class _SingleOperatorModel(ff.nn.Module):
    op_type: str
    case: KernelCase

    def __init__(self, op_type: str, case: KernelCase) -> None:
        super().__init__()
        self.op_type = op_type
        self.case = case

    def forward(self, value: ff.Tensor) -> ff.Tensor | tuple[ff.Tensor, ...]:
        return ff.apply(
            self.op_type,
            value,
            *self.case.inputs[1:],
            attributes=self.case.attributes,
            output_count=self.case.output_count,
        )


def _read_json(archive: tarfile.TarFile, name: str) -> Any:  # noqa: ANN401
    member = archive.extractfile(name)
    assert member is not None
    return json.loads(member.read())


def _compiler_case(op_type: str) -> KernelCase:
    case = _CASES[op_type]
    if op_type == "BatchNormalization":
        return KernelCase(case.inputs, {"training_mode": 0}, 1)
    return case


def _compiler() -> _CompileBundle:
    module = pytest.importorskip(
        "fnnx.extras.compilers.c",
        reason="the FNNX C compiler extra is unavailable",
    )
    return cast(_CompileBundle, module.compile_bundle)


def test_static_save_writes_a_concrete_c_contract_bundle(tmp_path: Path) -> None:
    path = tmp_path / "static.fnnx"

    ff.save(
        _StaticModel().eval(),
        path,
        inputs=np.ones((3, 2), dtype=np.float32),
        static=True,
    )

    with tarfile.open(path, "r:") as archive:
        manifest = cast(dict[str, Any], _read_json(archive, "manifest.json"))
        ops = cast(list[dict[str, Any]], _read_json(archive, "ops.json"))

    assert manifest["variant"] == "pipeline"
    assert all(
        type(dimension) is int
        for entry in (*manifest["inputs"], *manifest["outputs"])
        for dimension in entry["shape"]
    )
    assert all(
        type(dimension) is int
        for entry in (*ops[0]["inputs"], *ops[0]["outputs"])
        for dimension in entry["shape"]
    )
    assert ops[0]["op"] == "ONNX_v1"
    assert ops[0]["attributes"]["requires_ort_extensions"] is False


def test_static_save_rejects_a_dynamic_dimension_and_names_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dynamic.fnnx"

    with pytest.raises(
        ValueError,
        match=r"features.*axis 0.*dynamic dimension 'batch'",
    ):
        ff.save(
            _StaticModel().eval(),
            path,
            inputs=np.ones((3, 2), dtype=np.float32),
            dynamic_axes={
                "features": {0: "batch"},
                "output": {0: "batch"},
            },
            static=True,
        )

    assert not path.exists()


def test_static_save_rejects_a_non_c_interface_dtype(tmp_path: Path) -> None:
    path = tmp_path / "float16.fnnx"

    with pytest.raises(ValueError, match=r"input.*Array\[float16\]"):
        ff.save(
            ff.nn.Identity().eval(),
            path,
            inputs=np.ones((2, 3), dtype=np.float16),
            static=True,
        )

    assert not path.exists()


def test_static_save_rejects_dynamic_attributes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original = ff.fnnx._bundle_documents

    def documents_with_dynamic_attribute(
        model: onnx.ModelProto,
        options: ff.fnnx._BundleOptions,
    ) -> dict[str, Any]:
        documents = original(model, options)
        manifest = cast(dict[str, Any], documents["manifest.json"])
        manifest["dynamic_attributes"] = [{"name": "threshold"}]
        return documents

    monkeypatch.setattr(
        ff.fnnx,
        "_bundle_documents",
        documents_with_dynamic_attribute,
    )
    path = tmp_path / "dynamic-attribute.fnnx"

    with pytest.raises(ValueError, match=r"manifest.*dynamic attribute.*threshold"):
        ff.save(
            _StaticModel().eval(),
            path,
            inputs=np.ones((3, 2), dtype=np.float32),
            static=True,
        )

    assert not path.exists()


def test_static_save_rejects_an_unknown_operator_and_names_its_node(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ff.fnnx, "OPERATOR_REGISTRY", {})
    path = tmp_path / "unsupported.fnnx"
    with pytest.raises(ValueError, match=r"node '.*MatMul.*'.*unsupported.*MatMul"):
        ff.save(_StaticModel().eval(), path, np.ones((2, 2), np.float32), static=True)
    assert not path.exists()


def test_static_save_rejects_training_dropout_but_accepts_inference_dropout(
    tmp_path: Path,
) -> None:
    model = ff.nn.Dropout(0.25)
    values = np.ones((2, 3), dtype=np.float32)

    with pytest.raises(ValueError, match=r"node '.*Dropout.*'.*training mode"):
        ff.save(
            model,
            tmp_path / "training-dropout.fnnx",
            inputs=values,
            static=True,
        )

    ff.save(
        model.eval(),
        tmp_path / "inference-dropout.fnnx",
        inputs=values,
        static=True,
    )


def test_static_save_rejects_training_batch_norm_but_accepts_inference_batch_norm(
    tmp_path: Path,
) -> None:
    model = ff.nn.BatchNorm1d(3)
    values = np.ones((2, 3), dtype=np.float32)

    with pytest.raises(
        ValueError,
        match=r"node '.*BatchNormalization.*'.*training mode",
    ):
        ff.save(
            model,
            tmp_path / "training-batch-norm.fnnx",
            inputs=values,
            static=True,
        )

    ff.save(
        ff.nn.BatchNorm1d(3).eval(),
        tmp_path / "inference-batch-norm.fnnx",
        inputs=values,
        static=True,
    )


def test_static_constant_of_shape_runs_in_native_c(tmp_path: Path) -> None:
    class Fill(ff.nn.Module):
        def forward(self, x: ff.Tensor) -> ff.Tensor:
            fill = ff.constant_of_shape(
                np.asarray(x.shape, dtype=np.int64),
                value=np.asarray([2.0], dtype=np.float32),
            )
            return x + fill

    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    bundle = tmp_path / "fill.fnnx"
    ff.save(Fill().eval(), bundle, x, static=True)
    result = _compiler()(bundle, tmp_path / "compiled", prefix="firefly_fill")
    if not shutil.which("cc"):
        pytest.skip("native inference requires a C compiler")
    compiler = pytest.importorskip("fnnx.extras.compilers.c")
    native = compiler.load_compiled(result.header_path)
    np.testing.assert_array_equal(native.run({"x": x})["output"], x + 2.0)


@pytest.mark.parametrize(
    "op_type",
    [name for name in OPERATOR_REGISTRY if name != "ConstantOfShape"],
)
def test_static_operator_matches_onnx_in_native_c(
    op_type: str,
    tmp_path: Path,
) -> None:
    compile_bundle = _compiler()
    case = _compiler_case(op_type)
    example = case.inputs[0]
    assert example is not None
    bundle_path = tmp_path / "model.fnnx"
    names = [f"out{i}" for i in range(case.output_count)]

    ff.save(
        _SingleOperatorModel(op_type, case).eval(),
        bundle_path,
        inputs=example,
        input_names=["x"],
        output_names=names,
        static=True,
    )
    result = compile_bundle(
        bundle_path,
        tmp_path / "compiled",
        prefix=f"firefly_{op_type.lower()}",
    )

    assert result.header_path.is_file()
    if not shutil.which("cc"):
        pytest.skip("native inference requires a C compiler")
    compiler = pytest.importorskip("fnnx.extras.compilers.c")
    actual = compiler.load_compiled(result.header_path).run({"x": example})
    for name, expected in zip(names, _reference_outputs(op_type, case), strict=True):
        np.testing.assert_allclose(actual[name], expected, rtol=1e-5, atol=1e-6)


def test_ordinary_spatial_export_retains_opset_24(tmp_path: Path) -> None:
    model = ff.nn.MaxPool2d(2).eval()
    x = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    path = tmp_path / "pool.fnnx"
    ff.save(model, path, inputs=x)
    with tarfile.open(path) as archive:
        op = _read_json(archive, "ops.json")[0]
        assert op["attributes"]["opsets"] == [{"domain": "ai.onnx", "version": 24}]
    np.testing.assert_array_equal(ff.load(path)(x).numpy(), model(x).numpy())


def test_static_cnn_round_trip_and_native_inference(tmp_path: Path) -> None:
    ff.manual_seed(211)
    model = ff.nn.Sequential(
        ff.nn.Conv2d(1, 2, 3), ff.nn.ReLU(), ff.nn.MaxPool2d(2)
    ).eval()
    x = np.arange(36, dtype=np.float32).reshape(1, 1, 6, 6) / 10
    expected = model(x).numpy()
    path = tmp_path / "cnn.fnnx"
    ff.save(model, path, inputs=x, input_names=["images"], static=True)

    with tarfile.open(path) as archive:
        op = _read_json(archive, "ops.json")[0]
        assert op["attributes"]["opsets"] == [{"domain": "ai.onnx", "version": 24}]
        env = _read_json(archive, "env.json")["python3::conda_pip"]
        assert {"package": "onnxruntime>=1.24"} in env["dependencies"]
    np.testing.assert_allclose(ff.load(path)(x).numpy(), expected)
    compiler = pytest.importorskip("fnnx.extras.compilers.c")
    result = compiler.compile_bundle(path, tmp_path / "compiled", prefix="cnn")
    if not shutil.which("cc"):
        pytest.skip("native inference requires a C compiler")
    native = compiler.load_compiled(result.header_path)
    np.testing.assert_allclose(
        native.run({"images": x})["output"],
        expected,
        rtol=1e-5,
        atol=1e-6,
    )
