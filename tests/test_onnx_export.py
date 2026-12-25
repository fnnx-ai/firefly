from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from onnx.reference import ReferenceEvaluator

import firefly as ff
import onnx
from firefly.ir import OPERATOR_REGISTRY


class _ExportModel(ff.nn.Module):
    features: ff.nn.Sequential
    shared: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.features = ff.nn.Sequential(
            ff.nn.Linear(2, 2),
            ff.nn.ReLU(),
        )
        self.shared = ff.Parameter(
            np.array([[0.4, -0.3], [0.2, 0.5]], dtype=np.float32)
        )

    def forward(self, value: ff.Tensor) -> ff.Tensor:
        features = self.features(value)
        if not isinstance(features, ff.Tensor):
            raise TypeError("features must return a Tensor")
        return features + value @ self.shared + value @ self.shared


class _BakedMaskModel(ff.nn.Module):
    def forward(self, value: ff.Tensor) -> ff.Tensor:
        sequence_length = value.shape[1]
        mask = np.triu(
            np.ones((sequence_length, sequence_length), dtype=np.bool_),
            k=1,
        )
        return ff.where(mask, value, 0.0)


class _FixedSliceModel(ff.nn.Module):
    def forward(self, value: ff.Tensor) -> ff.Tensor:
        return ff.slice(value, [0], [3], axes=[0])


class _ShapeBranchModel(ff.nn.Module):
    def forward(self, value: ff.Tensor, other: ff.Tensor) -> ff.Tensor:
        if value.shape[0] == 2:
            return value - other
        return other - value


class _ReverseInputModel(ff.nn.Module):
    def forward(self, left: ff.Tensor, right: ff.Tensor) -> ff.Tensor:
        return right - left


def _reference_output(
    model: onnx.ModelProto,
    values: np.ndarray[Any, np.dtype[np.float32]],
) -> np.ndarray[Any, np.dtype[Any]]:
    outputs = cast(
        Sequence[np.ndarray[Any, np.dtype[Any]]],
        ReferenceEvaluator(model).run(None, {"value": values}),
    )
    return np.asarray(outputs[0])


def test_export_preserves_forward_argument_order() -> None:
    left = np.asarray([[1.0, 2.0]], dtype=np.float32)
    right = np.asarray([[4.0, 8.0]], dtype=np.float32)
    model = _ReverseInputModel()

    exported = ff.onnx.export(model, (left, right))

    assert [value.name for value in exported.graph.input] == ["left", "right"]
    expected = model(ff.tensor(left), ff.tensor(right)).numpy()
    outputs = cast(
        Sequence[np.ndarray[Any, np.dtype[Any]]],
        ReferenceEvaluator(exported).run(
            None,
            {"left": left, "right": right},
        ),
    )
    actual = outputs[0]
    np.testing.assert_array_equal(actual, expected)


def test_export_traces_through_a_cached_forward_method() -> None:
    class Model(ff.nn.Module):
        @ff.graph
        def forward(self, value: ff.Tensor) -> ff.Tensor:
            return value * value + 1

    model = Model().eval()
    sample = np.asarray([1.0, 2.0], dtype=np.float32)
    np.testing.assert_array_equal(model(ff.tensor(sample)).numpy(), [2, 5])
    exported = ff.onnx.export(model, sample)
    fresh = np.asarray([3.0, 4.0], dtype=np.float32)
    np.testing.assert_array_equal(_reference_output(exported, fresh), [10, 17])


def test_save_exports_dynamic_checker_clean_model_with_hierarchy_and_sharing(
    tmp_path: Path,
) -> None:
    ff.manual_seed(41)
    model = _ExportModel().eval()
    path = tmp_path / "model.onnx"
    example = np.arange(6, dtype=np.float32).reshape(3, 2) / 10

    ff.onnx.save(
        model,
        path,
        inputs=example,
        dynamic_axes={
            "value": {0: "batch"},
            "output": {0: "batch"},
        },
    )

    exported = onnx.load(path)
    onnx.checker.check_model(exported)
    assert exported.ir_version == 10
    assert [(item.domain, item.version) for item in exported.opset_import] == [("", 24)]
    assert {node.op_type for node in exported.graph.node} <= set(OPERATOR_REGISTRY)
    assert any(node.name == "features.0/MatMul" for node in exported.graph.node)
    assert any(node.name == "features.1/Relu" for node in exported.graph.node)
    assert [item.name for item in exported.graph.initializer].count("shared") == 1
    assert (
        sum(value == "shared" for node in exported.graph.node for value in node.input)
        == 2
    )
    assert exported.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch"
    assert exported.graph.output[0].type.tensor_type.shape.dim[0].dim_param == "batch"

    for batch_size in (1, 7):
        values = np.asarray(
            np.arange(batch_size * 2, dtype=np.float32).reshape(batch_size, 2)
            / np.float32(7),
            dtype=np.float32,
        )
        expected = model(ff.tensor(values)).numpy()
        np.testing.assert_allclose(
            _reference_output(exported, values),
            expected,
            rtol=1e-5,
            atol=1e-6,
        )


def test_trained_dynamic_export_executes_in_onnxruntime(tmp_path: Path) -> None:
    onnxruntime = pytest.importorskip(
        "onnxruntime",
        reason="ONNX Runtime export scenario requires onnxruntime",
    )
    ff.manual_seed(42)
    model = _ExportModel()
    example = np.arange(6, dtype=np.float32).reshape(3, 2) / 10
    output = model(ff.tensor(example))
    ff.reduce_mean(output * output).backward()
    ff.optim.SGD(model.parameters(), lr=0.01).step()
    model.eval()
    path = tmp_path / "trained.onnx"

    ff.onnx.save(
        model,
        path,
        inputs=example,
        dynamic_axes={
            "value": {0: "batch"},
            "output": {0: "batch"},
        },
    )

    exported = onnx.load(path)
    onnx.checker.check_model(exported)
    assert [(item.domain, item.version) for item in exported.opset_import] == [("", 24)]
    assert {node.op_type for node in exported.graph.node} <= set(OPERATOR_REGISTRY)
    session = onnxruntime.InferenceSession(
        path,
        providers=["CPUExecutionProvider"],
    )
    for batch_size in (1, 7):
        values = np.arange(batch_size * 2, dtype=np.float32).reshape(batch_size, 2)
        expected = model(ff.tensor(values)).numpy()
        actual = session.run(None, {"value": values})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_save_rejects_unknown_names_and_invalid_dynamic_axes(tmp_path: Path) -> None:
    model = _ExportModel().eval()
    example = np.ones((2, 2), dtype=np.float32)

    with pytest.raises(ValueError, match="unknown graph input or output"):
        ff.onnx.save(
            model,
            tmp_path / "unknown.onnx",
            inputs=example,
            dynamic_axes={"missing": {0: "batch"}},
        )

    with pytest.raises(ValueError, match="out of range"):
        ff.onnx.save(
            model,
            tmp_path / "axis.onnx",
            inputs=example,
            dynamic_axes={"value": {2: "batch"}},
        )


def test_save_rejects_dynamic_output_that_does_not_follow_input_symbol(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError,
        match=r"batch.*initializer|initializer.*batch",
    ):
        ff.onnx.save(
            _FixedSliceModel(),
            tmp_path / "fixed-slice.onnx",
            inputs=np.ones((3, 2), dtype=np.float32),
            dynamic_axes={
                "value": {0: "batch"},
                "output": {0: "batch"},
            },
        )


def test_save_rejects_shape_dependent_dataflow_change(tmp_path: Path) -> None:
    values = (
        np.ones((2, 3), dtype=np.float32),
        np.zeros((2, 3), dtype=np.float32),
    )

    with pytest.raises(ValueError, match=r"batch.*graph structure"):
        ff.onnx.save(
            _ShapeBranchModel(),
            tmp_path / "shape-branch.onnx",
            inputs=values,
            dynamic_axes={
                "value": {0: "batch"},
                "other": {0: "batch"},
                "output": {0: "batch"},
            },
        )


def test_save_rejects_dynamic_dimension_baked_into_initializer(
    tmp_path: Path,
) -> None:
    model = _BakedMaskModel().eval()
    example = np.arange(32, dtype=np.float32).reshape(2, 4, 4)

    with pytest.raises(
        ValueError,
        match=r"sequence.*initializer|initializer.*sequence",
    ):
        ff.onnx.save(
            model,
            tmp_path / "causal.onnx",
            inputs=example,
            dynamic_axes={
                "value": {1: "sequence", 2: "sequence"},
                "output": {1: "sequence", 2: "sequence"},
            },
        )
