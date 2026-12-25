from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import pytest
from onnx.reference import ReferenceEvaluator

import firefly as ff
from firefly.backends import get_backend
from firefly.ir import OPSET_VERSION, AttributeValue, Graph
from onnx import TensorProto, helper, numpy_helper

_ONNX_DTYPES: Mapping[ff.DType, int] = {
    ff.float16: TensorProto.FLOAT16,
    ff.float32: TensorProto.FLOAT,
    ff.float64: TensorProto.DOUBLE,
    ff.int8: TensorProto.INT8,
    ff.uint8: TensorProto.UINT8,
    ff.int32: TensorProto.INT32,
    ff.int64: TensorProto.INT64,
    ff.bool: TensorProto.BOOL,
}


def _onnx_attribute(value: AttributeValue) -> AttributeValue | TensorProto:
    if isinstance(value, np.ndarray):
        return numpy_helper.from_array(value)
    return value


def _reference_outputs(
    graph: Graph,
    feeds: Mapping[str, np.ndarray[Any, np.dtype[Any]]],
) -> tuple[np.ndarray[Any, np.dtype[Any]], ...]:
    inputs = [
        helper.make_tensor_value_info(
            value.name,
            _ONNX_DTYPES[value.dtype],
            value.shape,
        )
        for value in graph.inputs
    ]
    outputs = [
        helper.make_tensor_value_info(
            value.name,
            _ONNX_DTYPES[value.dtype],
            value.shape,
        )
        for value in graph.outputs
    ]
    nodes = [
        helper.make_node(
            node.op_type,
            ["" if value is None else value.name for value in node.inputs],
            [value.name for value in node.outputs],
            name=node.name,
            **cast(
                dict[str, Any],
                {
                    name: _onnx_attribute(value)
                    for name, value in node.attributes.items()
                },
            ),
        )
        for node in graph.nodes
    ]
    initializers = [
        numpy_helper.from_array(initializer.data, name=initializer.name)
        for initializer in graph.initializers
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "tensor_oracle", inputs, outputs, initializers),
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
        ir_version=10,
    )
    evaluator = ReferenceEvaluator(model)
    evaluated = cast(
        Sequence[np.ndarray[Any, np.dtype[Any]]],
        evaluator.run(None, dict(feeds)),
    )
    return tuple(np.asarray(output) for output in evaluated)


def test_lazy_expression_records_ir_and_matches_onnx_reference() -> None:
    backend = get_backend("numpy")
    compile_count = backend.compile_count
    data = np.arange(6, dtype=np.float32).reshape(2, 3) / 5
    weights = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    bias = np.linspace(-0.5, 0.5, 4, dtype=np.float32)
    inputs = ff.tensor(data, device="numpy", name="features")
    weight = ff.Parameter(weights, device="numpy", name="weight")
    output = ff.relu(inputs @ weight + bias)

    representation = repr(output)
    graph = output.graph

    assert backend.compile_count == compile_count
    assert "shape=(2, 4)" in representation
    assert "dtype=float32" in representation
    assert "device='numpy'" in representation
    assert [node.op_type for node in graph.nodes] == ["MatMul", "Add", "Relu"]
    bias_input = graph.nodes[1].inputs[1]
    assert bias_input is not None
    assert {initializer.name for initializer in graph.initializers} == {
        "weight",
        bias_input.name,
    }

    expected = _reference_outputs(graph, {inputs.name: data})
    actual = output.numpy()

    np.testing.assert_allclose(actual, expected[0], rtol=1e-5, atol=1e-6)
    assert backend.compile_count == compile_count + 1


def test_materialization_points_and_eval() -> None:
    vector = ff.tensor([1.0, 2.0, 3.0], device="numpy")
    total = ff.reduce_sum(vector)
    expected_total = _reference_outputs(
        total.graph,
        {vector.name: vector.numpy()},
    )

    assert total.item() == pytest.approx(expected_total[0].item())
    assert vector.tolist() == [1.0, 2.0, 3.0]
    first, second = ff.eval(vector + 1, vector * 2)

    assert isinstance(first, np.ndarray)
    assert isinstance(second, np.ndarray)


def test_truthiness_names_item_without_executing() -> None:
    backend = get_backend("numpy")
    tensor = ff.tensor([1.0], device="numpy") + 2
    compile_count = backend.compile_count

    with pytest.raises(TypeError, match=r"\.item\(\)"):
        bool(tensor)

    assert backend.compile_count == compile_count


def test_augmented_assignment_rebinds_without_mutating_the_source() -> None:
    source = ff.tensor([1.0], device="numpy")
    rebound = source

    rebound += 2

    assert rebound is not source
    assert source.graph.nodes == ()
    assert [node.op_type for node in rebound.graph.nodes] == ["Add"]


def test_structurally_equal_graphs_reuse_compilation_with_new_values() -> None:
    ff.manual_seed(101)
    backend = get_backend("numpy")
    compile_count = backend.compile_count
    first_input = ff.tensor(np.arange(15, dtype=np.float32).reshape(3, 5))
    first = ff.reshape(first_input + 1.25, (5, 3))
    first_expected = _reference_outputs(
        first.graph,
        {first_input.name: first_input.numpy()},
    )

    np.testing.assert_allclose(first.numpy(), first_expected[0])
    assert backend.compile_count == compile_count + 1

    second_input = ff.tensor(np.arange(15, dtype=np.float32).reshape(3, 5) / 3)
    second = ff.reshape(second_input + 2.5, (5, 3))
    second_expected = _reference_outputs(
        second.graph,
        {second_input.name: second_input.numpy()},
    )

    np.testing.assert_allclose(second.numpy(), second_expected[0])
    assert backend.compile_count == compile_count + 1


def test_compile_cache_distinguishes_shape_dtype_and_training_mode() -> None:
    ff.manual_seed(102)
    backend = get_backend("numpy")
    compile_count = backend.compile_count

    ff.relu(ff.tensor(np.ones(2, dtype=np.float32))).numpy()
    ff.relu(ff.tensor(np.zeros(2, dtype=np.float32))).numpy()
    ff.relu(ff.tensor(np.ones(3, dtype=np.float32))).numpy()
    ff.relu(ff.tensor(np.ones(2, dtype=np.float64))).numpy()
    assert backend.compile_count == compile_count + 3

    ff.dropout(ff.tensor(np.ones(4, dtype=np.float32)), training=False).numpy()
    ff.dropout(ff.tensor(np.ones(4, dtype=np.float32)), training=True).numpy()
    assert backend.compile_count == compile_count + 5


def test_manual_seed_reproduces_dropout_and_cached_stream_advances() -> None:
    data = np.ones((32, 32), dtype=np.float32)
    ff.manual_seed(73)
    backend = get_backend("numpy")
    compile_count = backend.compile_count

    first = ff.dropout(ff.tensor(data), probability=0.4, training=True).numpy()
    second = ff.dropout(ff.tensor(data), probability=0.4, training=True).numpy()

    assert not np.array_equal(first, second)
    assert backend.compile_count == compile_count + 1

    ff.manual_seed(73)
    repeated = ff.dropout(ff.tensor(data), probability=0.4, training=True)

    np.testing.assert_array_equal(repeated.numpy(), first)
    assert backend.compile_count == compile_count + 2


def test_explicit_dropout_seeds_are_part_of_the_compile_key() -> None:
    data = np.ones((32, 32), dtype=np.float32)
    ff.manual_seed(74)
    backend = get_backend("numpy")
    compile_count = backend.compile_count

    first = ff.dropout(ff.tensor(data), training=True, seed=10).numpy()
    second = ff.dropout(ff.tensor(data), training=True, seed=11).numpy()

    assert not np.array_equal(first, second)
    assert backend.compile_count == compile_count + 2


def test_default_device_scope_and_explicit_mixed_placement_transfer() -> None:
    pytest.importorskip("onnxruntime", reason="mixed-backend scenario requires ORT")
    outside = ff.tensor([1.0], device="numpy")
    with ff.default_device("ort:cpu"):
        parameter = ff.Parameter([2.0])
        assert str(parameter.placement) == "ort:cpu"

    assert str(outside.placement) == "numpy"
    with pytest.raises(ValueError, match="numpy.*ort:cpu"):
        outside + parameter

    transferred = parameter.to("numpy")
    assert isinstance(transferred, ff.Parameter)
    assert str(transferred.placement) == "numpy"
    result = outside + transferred
    expected = _reference_outputs(
        result.graph,
        {outside.name: outside.numpy()},
    )
    np.testing.assert_allclose(result.numpy(), expected[0])


def test_unavailable_backend_does_not_fallback_to_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from firefly.backends import runtime

    monkeypatch.delitem(runtime._BACKENDS, "ort", raising=False)

    with pytest.raises(ValueError, match="Backend 'ort' is not available"):
        ff.tensor([1.0], device="ort:cpu")


def test_tensor_conversion_preserves_placement_without_an_explicit_device() -> None:
    source = ff.tensor([1.0], device="numpy")

    with ff.default_device("ort:cpu"):
        converted = ff.tensor(source, dtype=ff.float64)
        parameter = ff.Parameter(source)

    assert converted.device == "numpy"
    assert parameter.device == "numpy"


def test_to_retargets_a_lazy_graph_without_materializing_it() -> None:
    ff.manual_seed(75)
    backend = get_backend("numpy")
    compile_count = backend.compile_count
    source = ff.tensor([1.0], device="numpy")
    lazy = source + 2

    moved = lazy.to("ort:cpu")

    assert moved.device == "ort:cpu"
    assert backend.compile_count == compile_count
    returned = moved.to("numpy")
    expected = _reference_outputs(
        returned.graph,
        {source.name: source.numpy()},
    )
    np.testing.assert_allclose(returned.numpy(), expected[0])
    assert backend.compile_count == compile_count + 1


def test_functionals_bind_raw_literal_dtypes_from_array_inputs() -> None:
    array = np.array([1.0, 2.0], dtype=np.float32)
    outputs = (ff.add(array, 2), ff.add(2, array))

    for output in outputs:
        expected = _reference_outputs(output.graph, {})
        assert output.dtype is ff.float32
        np.testing.assert_allclose(output.numpy(), expected[0])

    with pytest.raises(ValueError, match="different dtypes"):
        ff.add(
            np.array([1.0], dtype=np.float32),
            np.array([1.0], dtype=np.float64),
        )


def test_operator_overloads_and_multi_output_functionals_record_nodes() -> None:
    left = ff.tensor([[1.0], [3.0]], device="numpy")
    right = ff.tensor([[2.0, 0.0]], device="numpy")
    combined = ff.where(left > right, left, right)
    values, indices = ff.topk(ff.concat((combined, combined), axis=1), 2)

    assert values.shape == indices.shape == (2, 2)
    assert indices.dtype is ff.int64
    assert [node.op_type for node in values.graph.nodes] == [
        "Greater",
        "Where",
        "Concat",
        "TopK",
    ]
    materialized_values, materialized_indices = ff.eval(values, indices)
    expected = _reference_outputs(
        Graph(
            inputs=values.graph.inputs,
            outputs=(values.value, indices.value),
            nodes=values.graph.nodes,
            initializers=values.graph.initializers,
        ),
        {
            left.name: left.numpy(),
            right.name: right.numpy(),
        },
    )
    np.testing.assert_allclose(materialized_values, expected[0])
    np.testing.assert_array_equal(materialized_indices, expected[1])
