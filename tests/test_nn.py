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


class _NestedModel(ff.nn.Module):
    shared: ff.Parameter
    alias: ff.Parameter
    features: ff.nn.Sequential

    def __init__(self) -> None:
        super().__init__()
        self.shared = ff.Parameter(np.ones((2, 2), dtype=np.float32))
        self.alias = self.shared
        self.features = ff.nn.Sequential(
            ff.nn.Linear(2, 3),
            ff.nn.ReLU(),
            ff.nn.Linear(3, 2, bias=False),
        )

    def forward(self, value: ff.Tensor) -> ff.Tensor:
        features = self.features(value)
        if not isinstance(features, ff.Tensor):
            raise TypeError("features must return a Tensor")
        return features + value @ self.shared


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
        helper.make_graph(nodes, "nn_oracle", inputs, outputs, initializers),
        opset_imports=[helper.make_opsetid("", OPSET_VERSION)],
        ir_version=10,
    )
    evaluated = cast(
        Sequence[np.ndarray[Any, np.dtype[Any]]],
        ReferenceEvaluator(model).run(None, dict(feeds)),
    )
    return tuple(np.asarray(output) for output in evaluated)


def _assert_matches_reference(
    output: ff.Tensor,
    *inputs: ff.Tensor,
) -> None:
    feeds = {value.name: value.numpy() for value in inputs}
    expected = _reference_outputs(output.graph, feeds)
    np.testing.assert_allclose(output.numpy(), expected[0], rtol=1e-5, atol=1e-6)


def test_module_registers_shared_state_and_propagates_mode_and_placement() -> None:
    model = _NestedModel()

    assert [name for name, _ in model.named_parameters()] == [
        "shared",
        "features.0.weight",
        "features.0.bias",
        "features.2.weight",
    ]
    assert set(model.state_dict()) == {
        "shared",
        "alias",
        "features.0.weight",
        "features.0.bias",
        "features.2.weight",
    }

    state = {
        name: np.full_like(value, index + 1)
        for index, (name, value) in enumerate(model.state_dict().items())
    }
    state["alias"] = state["shared"]
    model.load_state_dict(state)
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value, state[name])

    assert model.eval() is model
    assert all(not module.training for module in model.modules())
    assert model.train() is model
    assert all(module.training for module in model.modules())

    pytest.importorskip("onnxruntime", reason="module transfer requires ORT")
    assert model.to("ort:cpu") is model
    assert {parameter.device for parameter in model.parameters()} == {"ort:cpu"}
    model.to("numpy")
    assert {parameter.device for parameter in model.parameters()} == {"numpy"}


def test_load_state_dict_reports_all_key_and_shape_errors_without_partial_load() -> (
    None
):
    model = _NestedModel()
    original = model.state_dict()
    invalid = {
        "shared": np.zeros((1,), dtype=np.float32),
        "unexpected": np.zeros(1, dtype=np.float32),
    }

    with pytest.raises(ValueError, match="Error loading state_dict") as error:
        model.load_state_dict(invalid)

    message = str(error.value)
    assert "missing keys" in message
    assert "unexpected keys" in message
    assert "shape mismatches" in message
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value, original[name])


def test_layer_initialization_follows_manual_seed_and_requested_dtype() -> None:
    ff.manual_seed(91)
    first = ff.nn.Linear(5, 4, dtype=ff.float64)
    ff.manual_seed(91)
    repeated = ff.nn.Linear(5, 4, dtype=ff.float64)

    assert first.weight.dtype is ff.float64
    assert first.bias is not None
    assert repeated.bias is not None
    np.testing.assert_array_equal(first.weight.numpy(), repeated.weight.numpy())
    np.testing.assert_array_equal(first.bias.numpy(), repeated.bias.numpy())


def test_two_layer_mlp_stays_lazy_and_matches_onnx_reference() -> None:
    ff.manual_seed(92)
    backend = get_backend("numpy")
    compile_count = backend.compile_count
    model = ff.nn.Sequential(
        ff.nn.Linear(7, 11),
        ff.nn.GELU(),
        ff.nn.Linear(11, 4),
    )
    features = ff.tensor(
        np.arange(35, dtype=np.float32).reshape(5, 7) / 19,
        name="features",
    )

    output = model(features)

    assert isinstance(output, ff.Tensor)
    assert backend.compile_count == compile_count
    _assert_matches_reference(output, features)
    assert backend.compile_count == compile_count + 1


def test_core_layer_inventory_builds_profile_graphs_and_matches_onnx() -> None:
    matrix = ff.tensor(
        np.arange(6, dtype=np.float32).reshape(2, 3) / 7,
        name="matrix",
    )
    image = ff.tensor(
        np.arange(50, dtype=np.float32).reshape(1, 2, 5, 5) / 17,
        name="image",
    )
    sequence = ff.tensor(
        np.arange(10, dtype=np.float32).reshape(1, 2, 5) / 11,
        name="sequence",
    )
    indices = ff.tensor(np.asarray([[1, 3]], dtype=np.int64), name="indices")
    layers_and_inputs: tuple[tuple[ff.nn.Module, ff.Tensor], ...] = (
        (ff.nn.Linear(3, 4), matrix),
        (ff.nn.Conv1d(2, 3, 3, padding=1), sequence),
        (ff.nn.Conv2d(2, 3, 3, padding=1), image),
        (ff.nn.ConvTranspose2d(2, 3, 3, padding=1), image),
        (ff.nn.MaxPool2d(2), image),
        (ff.nn.AvgPool2d(2), image),
        (ff.nn.BatchNorm1d(3).eval(), matrix),
        (ff.nn.BatchNorm2d(2).eval(), image),
        (ff.nn.LayerNorm(3), matrix),
        (ff.nn.Embedding(8, 4), indices),
        (ff.nn.Dropout(0.25).eval(), matrix),
        (ff.nn.ReLU(), matrix),
        (ff.nn.LeakyReLU(-0.25), matrix),
        (ff.nn.GELU(), matrix),
        (ff.nn.SiLU(), matrix),
        (ff.nn.Sigmoid(), matrix),
        (ff.nn.Tanh(), matrix),
        (ff.nn.Softmax(), matrix),
    )

    for layer, value in layers_and_inputs:
        output = layer(value)
        assert isinstance(output, ff.Tensor)
        _assert_matches_reference(output, value)


def test_spatial_layers_and_functionals_accept_unbatched_inputs() -> None:
    image = ff.tensor(
        np.arange(50, dtype=np.float32).reshape(2, 5, 5) / 13,
        name="unbatched_image",
    )
    convolution = ff.nn.Conv2d(2, 3, 3, padding=1)

    convolved = convolution(image)
    pooled = ff.max_pool2d(image, 2)
    functional_output = ff.conv2d(
        image,
        convolution.weight,
        convolution.bias,
        padding=1,
    )

    assert [node.op_type for node in convolved.graph.nodes] == [
        "Unsqueeze",
        "Conv",
        "Squeeze",
    ]
    assert isinstance(pooled, ff.Tensor)
    for output in (convolved, pooled, functional_output):
        _assert_matches_reference(output, image)

    probabilities = ff.nn.functional.softmax(
        ff.tensor(np.ones((2, 3), dtype=np.float32)),
        dim=0,
    )
    assert probabilities.graph.nodes[-1].attributes["axis"] == 0


def test_pooling_rejects_padding_larger_than_torch_semantics_allow() -> None:
    value = ff.tensor(np.ones((1, 1, 4, 4), dtype=np.float32))

    with pytest.raises(ValueError, match="at most half"):
        ff.nn.MaxPool2d(2, padding=2)
    with pytest.raises(ValueError, match="at most half"):
        ff.nn.AvgPool2d(2, padding=2)
    with pytest.raises(ValueError, match="at most half"):
        ff.nn.functional.max_pool2d(value, 2, padding=2)
    with pytest.raises(ValueError, match="at most half"):
        ff.nn.functional.avg_pool2d(value, 2, padding=2)


def test_functional_linear_places_raw_weight_with_tensor_input() -> None:
    pytest.importorskip("onnxruntime", reason="placement propagation requires ORT")
    value = ff.tensor(
        np.arange(6, dtype=np.float32).reshape(2, 3),
        device="ort:cpu",
        name="placed_linear_input",
    )
    weight = np.arange(12, dtype=np.float32).reshape(4, 3)

    output = ff.linear(value, weight)

    assert output.device == "ort:cpu"
    _assert_matches_reference(output.to("numpy"), value)


@pytest.mark.parametrize(
    ("name", "expected_ops"),
    [
        ("gelu", ("Gelu",)),
        ("gelu_tanh", ("Gelu",)),
        ("silu", ("Swish",)),
        ("rms_norm", ("RMSNormalization",)),
        ("mse_loss", ("Sub", "Pow", "ReduceMean")),
        ("l1_loss", ("Sub", "Abs", "ReduceMean")),
        ("cross_entropy", ("SoftmaxCrossEntropyLoss",)),
    ],
)
def test_functionals_use_expected_onnx_operators(
    name: str,
    expected_ops: tuple[str, ...],
) -> None:
    data = ff.tensor(
        np.asarray([[0.25, -0.5, 1.5], [1.0, -1.0, 0.5]], dtype=np.float32),
        name=f"{name}_data",
    )
    target = ff.tensor(
        np.asarray([[0.0, 0.5, 1.0], [0.5, -0.5, 0.0]], dtype=np.float32),
        name=f"{name}_target",
    )
    labels = ff.tensor(np.asarray([2, 0], dtype=np.int64), name=f"{name}_labels")
    inputs: tuple[ff.Tensor, ...]
    if name == "gelu":
        output = ff.gelu(data)
        inputs = (data,)
    elif name == "gelu_tanh":
        output = ff.gelu(data, approximate="tanh")
        inputs = (data,)
    elif name == "silu":
        output = ff.silu(data)
        inputs = (data,)
    elif name == "rms_norm":
        output = ff.rms_norm(data, 3, np.ones(3, dtype=np.float32))
        inputs = (data,)
    elif name == "mse_loss":
        output = ff.mse_loss(data, target)
        inputs = (data, target)
    elif name == "l1_loss":
        output = ff.l1_loss(data, target)
        inputs = (data, target)
    else:
        output = ff.cross_entropy(data, labels)
        inputs = (data, labels)

    assert tuple(node.op_type for node in output.graph.nodes) == expected_ops
    _assert_matches_reference(output, *inputs)


def test_loss_modules_cover_all_reductions() -> None:
    scores = ff.tensor(np.asarray([[0.2, 0.8], [0.7, 0.3]], dtype=np.float32))
    labels = ff.tensor(np.asarray([1, 0], dtype=np.int64))
    target = ff.tensor(np.zeros((2, 2), dtype=np.float32))

    losses = (
        ff.nn.CrossEntropyLoss(reduction="none")(scores, labels),
        ff.nn.MSELoss(reduction="sum")(scores, target),
        ff.nn.L1Loss(reduction="mean")(scores, target),
    )

    for loss in losses:
        assert isinstance(loss, ff.Tensor)
        _assert_matches_reference(loss, scores, labels if loss is losses[0] else target)


def test_python_list_defaults_remain_float32_in_nn_functionals() -> None:
    normalized = ff.nn.functional.layer_norm(
        [[1.0, 2.0], [3.0, 4.0]],
        2,
    )
    scores = ff.tensor(
        np.asarray([[0.2, 0.8], [0.7, 0.3]], dtype=np.float32),
        name="weighted_scores",
    )
    labels = ff.tensor(
        np.asarray([1, 0], dtype=np.int64),
        name="weighted_labels",
    )
    criterion = ff.nn.CrossEntropyLoss(weight=[1.0, 2.0])
    weighted = criterion(scores, labels)

    assert normalized.dtype is ff.float32
    assert criterion.weight is not None
    assert criterion.weight.dtype is ff.float32
    _assert_matches_reference(weighted, scores, labels)


def test_containers_register_modules_and_sequential_executes_in_order() -> None:
    modules = ff.nn.ModuleList([ff.nn.Linear(3, 3), ff.nn.ReLU()])
    modules.append(ff.nn.Sigmoid())
    mapping = ff.nn.ModuleDict({"projection": ff.nn.Linear(3, 2)})
    sequential = ff.nn.Sequential(*modules, mapping["projection"])
    value = ff.tensor(np.ones((2, 3), dtype=np.float32))

    assert len(modules) == 3
    assert list(mapping) == ["projection"]
    assert list(mapping.items())[0][0] == "projection"
    output = sequential(value)
    _assert_matches_reference(output, value)


def test_dropout_modes_are_lazy_and_seeded_runs_are_reproducible() -> None:
    data = np.ones((32, 32), dtype=np.float32)
    value = ff.tensor(data)
    dropout = ff.nn.Dropout(0.5)

    dropout.eval()
    first_eval = dropout(value)
    second_eval = dropout(value)
    assert [node.op_type for node in first_eval.graph.nodes] == ["Dropout"]
    np.testing.assert_array_equal(first_eval.numpy(), data)
    np.testing.assert_array_equal(second_eval.numpy(), data)

    dropout.train()
    ff.manual_seed(303)
    first_train = dropout(value).numpy()
    ff.manual_seed(303)
    second_train = dropout(value).numpy()

    np.testing.assert_array_equal(first_train, second_train)
    assert not np.array_equal(first_train, data)


def test_batch_norm_rebinds_running_statistics_as_module_buffers() -> None:
    batch_norm = ff.nn.BatchNorm1d(3, momentum=0.1)
    value = ff.tensor(np.asarray([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=np.float32))

    output = batch_norm(value)

    assert isinstance(output, ff.Tensor)
    assert batch_norm.running_mean is not None
    assert batch_norm.running_var is not None
    assert not batch_norm.running_mean.requires_grad
    assert not batch_norm.running_var.requires_grad
    assert set(batch_norm.state_dict()) == {
        "weight",
        "bias",
        "running_mean",
        "running_var",
        "num_batches_tracked",
    }
    _assert_matches_reference(output, value)


def test_batch_norm_state_dict_restores_cumulative_average_state() -> None:
    uninterrupted = ff.nn.BatchNorm1d(3, momentum=None)
    batches = (
        np.arange(12, dtype=np.float32).reshape(4, 3),
        np.arange(12, 24, dtype=np.float32).reshape(4, 3),
        np.arange(24, 36, dtype=np.float32).reshape(4, 3),
    )
    uninterrupted(batches[0])
    uninterrupted(batches[1])
    checkpoint = uninterrupted.state_dict()
    restored = ff.nn.BatchNorm1d(3, momentum=None)
    restored.load_state_dict(checkpoint)

    uninterrupted(batches[2])
    restored(batches[2])

    for name, expected in uninterrupted.state_dict().items():
        np.testing.assert_allclose(restored.state_dict()[name], expected)


def test_batch_norm_empty_batch_preserves_running_statistics() -> None:
    batch_norm = ff.nn.BatchNorm1d(3)
    original = batch_norm.state_dict()

    output = batch_norm(np.empty((0, 3), dtype=np.float32))

    assert output.shape == (0, 3)
    assert output.numpy().shape == (0, 3)
    state = batch_norm.state_dict()
    np.testing.assert_array_equal(state["running_mean"], original["running_mean"])
    np.testing.assert_array_equal(state["running_var"], original["running_var"])
    np.testing.assert_array_equal(state["num_batches_tracked"], np.asarray(1))


@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_without_running_stats_rejects_singleton_batches(
    training: bool,
) -> None:
    batch_norm = ff.nn.BatchNorm1d(3, track_running_stats=False)
    batch_norm.train(training)
    value = ff.tensor(np.ones((1, 3), dtype=np.float32))

    with pytest.raises(ValueError, match="more than one value per channel"):
        batch_norm(value)

    with pytest.raises(ValueError, match="more than one value per channel"):
        ff.nn.functional.batch_norm(
            value,
            running_mean=None,
            running_var=None,
            training=True,
        )
