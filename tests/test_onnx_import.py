from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from onnx.reference import ReferenceEvaluator

import firefly as ff
import onnx
from firefly.ir import OPSET_VERSION


def _shared_weight_model() -> onnx.ModelProto:
    input_info = onnx.helper.make_tensor_value_info(
        "features",
        onnx.TensorProto.FLOAT,
        [4, 2],
    )
    output_info = onnx.helper.make_tensor_value_info(
        "prediction",
        onnx.TensorProto.FLOAT,
        [4, 1],
    )
    weight = onnx.numpy_helper.from_array(
        np.asarray([[0.5], [-0.25]], dtype=np.float32),
        name="layer.weight",
    )
    nodes = [
        onnx.helper.make_node(
            "MatMul",
            ["features", "layer.weight"],
            ["left"],
            name="left_projection",
        ),
        onnx.helper.make_node(
            "MatMul",
            ["features", "layer.weight"],
            ["right"],
            name="right_projection",
        ),
        onnx.helper.make_node(
            "Add",
            ["left", "right"],
            ["prediction"],
            name="combine",
        ),
    ]
    return onnx.helper.make_model(
        onnx.helper.make_graph(
            nodes,
            "external_shared_weight",
            [input_info],
            [output_info],
            [weight],
        ),
        opset_imports=[onnx.helper.make_opsetid("", OPSET_VERSION)],
        ir_version=10,
    )


def _reference_output(
    model: onnx.ModelProto,
    features: np.ndarray[Any, np.dtype[np.float32]],
) -> np.ndarray[Any, np.dtype[Any]]:
    outputs = cast(
        Sequence[np.ndarray[Any, np.dtype[Any]]],
        ReferenceEvaluator(model).run(None, {"features": features}),
    )
    return np.asarray(outputs[0])


def test_load_reports_every_unsupported_operator_atomically(tmp_path: Path) -> None:
    input_info = onnx.helper.make_tensor_value_info(
        "features",
        onnx.TensorProto.FLOAT,
        [1, 2],
    )
    output_info = onnx.helper.make_tensor_value_info(
        "features",
        onnx.TensorProto.FLOAT,
        [1, 2],
    )
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [
                onnx.helper.make_node(
                    "NonMaxSuppression",
                    ["features"],
                    ["selected"],
                    name="select_boxes",
                ),
                onnx.helper.make_node("Tile", [], [], name="repeat"),
            ],
            "unsupported",
            [input_info],
            [output_info],
        ),
        opset_imports=[onnx.helper.make_opsetid("", OPSET_VERSION)],
        ir_version=10,
    )
    path = tmp_path / "unsupported.onnx"
    onnx.save(model, path)

    with pytest.raises(ValueError, match="Unsupported ONNX operators") as error:
        ff.onnx.load(path)

    message = str(error.value)
    assert "NonMaxSuppression" in message
    assert "select_boxes" in message
    assert "Tile" in message
    assert "repeat" in message


def test_imported_model_fine_tunes_shared_weight_and_round_trips(
    tmp_path: Path,
) -> None:
    source = _shared_weight_model()
    path = tmp_path / "external.onnx"
    onnx.save(source, path)
    imported = ff.onnx.load(path)
    parameters = dict(imported.named_parameters())
    features = np.asarray(
        [[1.0, -0.5], [0.25, 0.75], [-0.4, 1.2], [0.8, 0.3]],
        dtype=np.float32,
    )

    assert list(parameters) == ["layer.weight"]
    assert (
        sum(
            value == "layer.weight"
            for node in source.graph.node
            for value in node.input
        )
        == 2
    )
    np.testing.assert_allclose(
        imported(ff.tensor(features)).numpy(),
        _reference_output(source, features),
        rtol=1e-5,
        atol=1e-6,
    )

    optimizer = ff.optim.SGD(imported.parameters(), lr=0.05)
    target = ff.tensor(np.zeros((4, 1), dtype=np.float32))
    loss = ff.mse_loss(imported(ff.tensor(features)), target)
    initial_loss = loss.item()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    trained_output = imported(ff.tensor(features))
    trained_loss = ff.mse_loss(trained_output, target).item()

    assert trained_loss < initial_loss
    exported = ff.onnx.export(imported, features)
    np.testing.assert_allclose(
        _reference_output(exported, features),
        trained_output.numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    assert [item.name for item in exported.graph.initializer] == ["layer.weight"]
    assert (
        sum(
            value == "layer.weight"
            for node in exported.graph.node
            for value in node.input
        )
        == 2
    )


def test_imported_passthrough_output_round_trips_with_its_input_name(
    tmp_path: Path,
) -> None:
    value_info = onnx.helper.make_tensor_value_info(
        "value",
        onnx.TensorProto.FLOAT,
        [2],
    )
    source = onnx.helper.make_model(
        onnx.helper.make_graph(
            [],
            "external_passthrough",
            [value_info],
            [value_info],
        ),
        opset_imports=[onnx.helper.make_opsetid("", OPSET_VERSION)],
        ir_version=10,
    )
    path = tmp_path / "passthrough.onnx"
    onnx.save(source, path)
    imported = ff.onnx.load(path)
    values = np.asarray([1.25, -0.5], dtype=np.float32)

    exported = ff.onnx.export(imported, values)

    onnx.checker.check_model(exported)
    assert [value.name for value in exported.graph.input] == ["value"]
    assert [value.name for value in exported.graph.output] == ["value"]
    outputs = cast(
        Sequence[np.ndarray[Any, np.dtype[Any]]],
        ReferenceEvaluator(exported).run(None, {"value": values}),
    )
    np.testing.assert_array_equal(
        outputs[0],
        imported(ff.tensor(values)).numpy(),
    )


def test_imported_constant_only_model_round_trips_without_examples(
    tmp_path: Path,
) -> None:
    output_info = onnx.helper.make_tensor_value_info(
        "constant",
        onnx.TensorProto.FLOAT,
        [2],
    )
    initializer = onnx.numpy_helper.from_array(
        np.asarray([1.25, -0.5], dtype=np.float32),
        name="constant",
    )
    source = onnx.helper.make_model(
        onnx.helper.make_graph(
            [],
            "external_constant",
            [],
            [output_info],
            [initializer],
        ),
        opset_imports=[onnx.helper.make_opsetid("", OPSET_VERSION)],
        ir_version=10,
    )
    path = tmp_path / "constant.onnx"
    onnx.save(source, path)
    imported = ff.onnx.load(path)

    exported = ff.onnx.export(imported, ())

    onnx.checker.check_model(exported)
    outputs = cast(
        Sequence[np.ndarray[Any, np.dtype[Any]]],
        ReferenceEvaluator(exported).run(None, {}),
    )
    np.testing.assert_array_equal(outputs[0], imported().numpy())


def test_load_parameter_policies_preserve_initializer_names(tmp_path: Path) -> None:
    model = _shared_weight_model()
    index = onnx.numpy_helper.from_array(
        np.asarray([0], dtype=np.int64),
        name="lookup.index",
    )
    model.graph.initializer.append(index)
    path = tmp_path / "policies.onnx"
    onnx.save(model, path)

    default = ff.onnx.load(path)
    frozen = ff.onnx.load(path, parameters="none")
    selected = ff.onnx.load(path, parameters=["layer.weight"])

    assert list(dict(default.named_parameters())) == ["layer.weight"]
    assert list(dict(default.named_buffers())) == ["lookup.index"]
    assert list(dict(frozen.named_parameters())) == []
    assert list(dict(frozen.named_buffers())) == ["layer.weight", "lookup.index"]
    assert list(dict(selected.named_parameters())) == ["layer.weight"]
    assert list(dict(selected.named_buffers())) == ["lookup.index"]

    with pytest.raises(ValueError, match="missing.weight"):
        ff.onnx.load(path, parameters=["missing.weight"])
    with pytest.raises(ValueError, match="lookup.index.*int64"):
        ff.onnx.load(path, parameters=["lookup.index"])


def test_load_generates_stable_names_for_missing_and_duplicate_initializers(
    tmp_path: Path,
) -> None:
    input_info = onnx.helper.make_tensor_value_info(
        "features",
        onnx.TensorProto.FLOAT,
        [1],
    )
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [],
            "initializer_names",
            [input_info],
            [input_info],
            [
                onnx.numpy_helper.from_array(
                    np.asarray([1.0], dtype=np.float32),
                    name="",
                ),
                onnx.numpy_helper.from_array(
                    np.asarray([2.0], dtype=np.float32),
                    name="duplicate",
                ),
                onnx.numpy_helper.from_array(
                    np.asarray([3.0], dtype=np.float32),
                    name="duplicate",
                ),
            ],
        ),
        opset_imports=[onnx.helper.make_opsetid("", OPSET_VERSION)],
        ir_version=10,
    )
    path = tmp_path / "initializer-names.onnx"
    onnx.save(model, path)

    first = ff.onnx.load(path)
    second = ff.onnx.load(path)

    expected = ["initializer_0", "initializer_1", "initializer_2"]
    assert list(dict(first.named_parameters())) == expected
    assert list(dict(second.named_parameters())) == expected


@pytest.mark.parametrize("version", [20, 21, 22, 23, 25])
def test_load_rejects_wrong_opset(tmp_path: Path, version: int) -> None:
    source = _shared_weight_model()
    source.opset_import[0].version = version
    wrong_opset_path = tmp_path / "wrong-opset.onnx"
    onnx.save(source, wrong_opset_path)

    with pytest.raises(ValueError, match=r"opset.*24"):
        ff.onnx.load(wrong_opset_path)


def test_load_rejects_invalid_profile_attributes(tmp_path: Path) -> None:
    source = _shared_weight_model()
    source.graph.node[0].attribute.append(
        onnx.helper.make_attribute("unsupported_attribute", 1)
    )
    invalid_attribute_path = tmp_path / "invalid-attribute.onnx"
    onnx.save(source, invalid_attribute_path)

    with pytest.raises(
        ValueError,
        match=r"left_projection.*unsupported_attribute",
    ):
        ff.onnx.load(invalid_attribute_path)
