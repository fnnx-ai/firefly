from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
import pytest

import firefly as ff
from firefly.backends import NumpyBackend
from firefly.ir import (
    OPERATOR_REGISTRY,
    Graph,
    Initializer,
    Node,
    Value,
    build_backward_graph,
)


def _finite_difference(
    variable: ff.Tensor,
    objective: Callable[[], ff.Tensor],
    *,
    epsilon: float,
) -> np.ndarray:
    original = variable.numpy()
    gradient = np.empty_like(original)
    try:
        for index in np.ndindex(original.shape):
            positive = original.copy()
            negative = original.copy()
            positive[index] += epsilon
            negative[index] -= epsilon
            variable._replace_leaf_storage(positive)
            upper = objective().item()
            variable._replace_leaf_storage(negative)
            lower = objective().item()
            gradient[index] = (upper - lower) / (2 * epsilon)
    finally:
        variable._replace_leaf_storage(original)
    return gradient


def _assert_gradients(
    objective: Callable[[], ff.Tensor],
    variables: Sequence[ff.Tensor],
    *,
    epsilon: float = 1e-5,
    rtol: float = 3e-4,
    atol: float = 3e-5,
) -> None:
    objective().backward()
    for variable in variables:
        assert variable.grad is not None
        expected = _finite_difference(
            variable,
            objective,
            epsilon=epsilon,
        )
        np.testing.assert_allclose(
            variable.grad.numpy(),
            expected,
            rtol=rtol,
            atol=atol,
        )


def _weighted_sum(value: ff.Tensor, start: float = 0.3) -> ff.Tensor:
    weights = np.linspace(
        start,
        start + 0.7,
        value.numpy().size,
        dtype=np.dtype(value.dtype.value),
    ).reshape(value.shape)
    return ff.reduce_sum(value * weights)


def test_clip_and_where_gradients_match_finite_differences() -> None:
    value = ff.tensor(
        np.asarray([[-1.2, -0.2, 0.4], [0.8, 1.4, 2.1]], dtype=np.float64),
        requires_grad=True,
    )
    minimum = ff.tensor(np.asarray(-0.5, dtype=np.float64), requires_grad=True)
    maximum = ff.tensor(np.asarray(1.6, dtype=np.float64), requires_grad=True)
    alternative = ff.tensor(
        np.asarray([[0.2, -0.7, 1.1]], dtype=np.float64),
        requires_grad=True,
    )
    condition = ff.tensor(np.asarray([[True, False, True], [False, True, False]]))

    def objective() -> ff.Tensor:
        return _weighted_sum(
            ff.where(
                condition,
                ff.clip(value, minimum, maximum),
                alternative,
            )
        )

    _assert_gradients(objective, (value, minimum, maximum, alternative))


def test_conv_gradient_matches_finite_differences() -> None:
    value = ff.tensor(
        np.arange(10, dtype=np.float64).reshape(1, 2, 5) / 10 - 0.4,
        requires_grad=True,
    )
    weight = ff.tensor(
        np.asarray(
            [
                [[0.2, -0.3], [0.5, 0.1]],
                [[-0.4, 0.6], [0.3, -0.2]],
            ],
            dtype=np.float64,
        ),
        requires_grad=True,
    )
    bias = ff.tensor(
        np.asarray([0.1, -0.2], dtype=np.float64),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        return _weighted_sum(
            ff.conv(
                value,
                weight,
                bias,
                dilations=(2,),
                pads=(1, 0),
                strides=(2,),
            )
        )

    _assert_gradients(objective, (value, weight, bias))


def test_grouped_conv_gradient_matches_finite_differences() -> None:
    value = ff.tensor(
        np.arange(16, dtype=np.float64).reshape(1, 4, 4) / 20 - 0.3,
        requires_grad=True,
    )
    weight = ff.tensor(
        np.arange(12, dtype=np.float64).reshape(4, 1, 3) / 15 - 0.2,
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        return _weighted_sum(
            ff.conv(
                value,
                weight,
                group=4,
                pads=(1, 1),
            )
        )

    _assert_gradients(objective, (value, weight))


def test_conv_transpose_gradient_matches_finite_differences() -> None:
    value = ff.tensor(
        np.arange(6, dtype=np.float64).reshape(1, 2, 3) / 10 - 0.2,
        requires_grad=True,
    )
    weight = ff.tensor(
        np.asarray(
            [
                [[0.2, -0.3], [0.5, 0.1]],
                [[-0.4, 0.6], [0.3, -0.2]],
            ],
            dtype=np.float64,
        ),
        requires_grad=True,
    )
    bias = ff.tensor(
        np.asarray([0.1, -0.2], dtype=np.float64),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        return _weighted_sum(
            ff.conv_transpose(
                value,
                weight,
                bias,
                pads=(1, 0),
                strides=(2,),
            )
        )

    _assert_gradients(objective, (value, weight, bias))


def test_average_and_global_pool_gradients_match_finite_differences() -> None:
    value = ff.tensor(
        np.asarray(
            [[[0.2, -0.7, 1.3, 0.8], [1.1, 0.4, -0.5, 0.6]]],
            dtype=np.float64,
        ),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        pooled = ff.average_pool(
            value,
            (3,),
            ceil_mode=True,
            count_include_pad=False,
            pads=(1, 1),
            strides=(2,),
        )
        return _weighted_sum(pooled) + _weighted_sum(
            ff.global_average_pool(value),
            0.7,
        )

    _assert_gradients(objective, (value,))


def test_max_pool_gradient_accumulates_overlapping_winners() -> None:
    value = ff.tensor(
        np.asarray([[[1.0, 4.0, 2.0, 3.0]]], dtype=np.float64),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        pooled = cast(
            ff.Tensor,
            ff.max_pool(value, (2,), strides=(1,)),
        )
        return _weighted_sum(pooled)

    _assert_gradients(objective, (value,), atol=1e-8, rtol=1e-8)


def test_max_unpool_gradient_matches_finite_differences() -> None:
    value = ff.tensor(
        np.asarray([[[0.4, -0.7]]], dtype=np.float64),
        requires_grad=True,
    )
    indices = ff.tensor(np.asarray([[[0, 2]]], dtype=np.int64))
    output_shape = np.asarray([1, 1, 3], dtype=np.int64)

    def objective() -> ff.Tensor:
        return _weighted_sum(
            ff.max_unpool(
                value,
                indices,
                (2,),
                output_shape=output_shape,
                strides=(2,),
            )
        )

    _assert_gradients(objective, (value,), atol=1e-8, rtol=1e-8)


def test_inference_batch_normalization_gradients_match_finite_differences() -> None:
    value = ff.tensor(
        np.arange(12, dtype=np.float64).reshape(2, 2, 3) / 10 - 0.4,
        requires_grad=True,
    )
    scale = ff.tensor(
        np.asarray([0.8, 1.2], dtype=np.float64),
        requires_grad=True,
    )
    bias = ff.tensor(
        np.asarray([-0.2, 0.3], dtype=np.float64),
        requires_grad=True,
    )
    mean = ff.tensor(
        np.asarray([0.1, -0.2], dtype=np.float64),
        requires_grad=True,
    )
    variance = ff.tensor(
        np.asarray([0.7, 1.4], dtype=np.float64),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        output = ff.batch_normalization(
            value,
            scale,
            bias,
            mean,
            variance,
        )
        assert isinstance(output, ff.Tensor)
        return _weighted_sum(output)

    _assert_gradients(objective, (value, scale, bias, mean, variance))


def test_training_batch_normalization_running_outputs_are_differentiable() -> None:
    value = ff.tensor(
        np.arange(12, dtype=np.float64).reshape(2, 2, 3) / 10 - 0.4,
        requires_grad=True,
    )
    scale = ff.tensor(
        np.asarray([0.8, 1.2], dtype=np.float64),
        requires_grad=True,
    )
    bias = ff.tensor(
        np.asarray([-0.2, 0.3], dtype=np.float64),
        requires_grad=True,
    )
    mean = ff.tensor(
        np.asarray([0.1, -0.2], dtype=np.float64),
        requires_grad=True,
    )
    variance = ff.tensor(
        np.asarray([0.7, 1.4], dtype=np.float64),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        outputs = ff.batch_normalization(
            value,
            scale,
            bias,
            mean,
            variance,
            momentum=0.6,
            training=True,
        )
        assert isinstance(outputs, tuple)
        output, running_mean, running_variance = outputs
        return (
            _weighted_sum(output)
            + _weighted_sum(running_mean, 0.5)
            + _weighted_sum(running_variance, 0.8)
        )

    _assert_gradients(objective, (value, scale, bias, mean, variance))


def test_dropout_gradient_uses_the_forward_mask() -> None:
    value = ff.tensor(
        np.arange(8, dtype=np.float64).reshape(2, 4) / 10 + 0.1,
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        ff.manual_seed(17)
        return _weighted_sum(ff.dropout(value, 0.25))

    _assert_gradients(objective, (value,), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("include_mask_output", [False, True])
def test_unseeded_dropout_gradient_reuses_forward_mask(
    include_mask_output: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draws = iter((0.0, 1.0))

    class ControlledRandomState:
        def __init__(self, seed: int | None = None) -> None:
            del seed
            self._fill = next(draws)

        def uniform(
            self,
            low: float,
            high: float,
            size: tuple[int, ...],
        ) -> np.ndarray:
            del low, high
            return np.full(size, self._fill, dtype=np.float64)

    monkeypatch.setattr(
        "firefly.backends.numpy.np.random.RandomState",
        ControlledRandomState,
    )
    source = Value("source", ff.float64, (32,))
    ratio = Initializer.from_array("ratio", np.asarray(0.25, dtype=np.float64))
    training = Initializer.from_array("training", np.asarray(True))
    output = Value("output", ff.float64, source.shape)
    mask = Value("mask", ff.bool, source.shape)
    node = Node(
        "Dropout",
        (source, ratio.value, training.value),
        (output, mask) if include_mask_output else (output,),
        name="dropout",
    )
    forward = Graph(
        inputs=(source,),
        outputs=(output,),
        nodes=(node,),
        initializers=(ratio, training),
    )

    backward = build_backward_graph(
        forward,
        (source,),
        output_gradients={
            output.name: np.ones(output.shape, dtype=np.float64),
        },
    )
    dropout = next(item for item in backward.nodes if item.name == "dropout")
    observed = Graph(
        inputs=backward.inputs,
        outputs=(backward.outputs[0], dropout.outputs[1]),
        nodes=backward.nodes,
        initializers=backward.initializers,
    )
    backend = NumpyBackend()
    values = np.linspace(0.1, 1.0, 32, dtype=np.float64)

    gradient, forward_mask = backend.execute(
        backend.compile(observed),
        {"source": values},
    )

    np.testing.assert_array_equal(
        gradient,
        forward_mask.astype(np.float64) / (1 - ratio.data),
    )


def test_layer_normalization_all_output_gradients_match_finite_differences() -> None:
    value = ff.tensor(
        np.asarray([[0.2, -0.7, 1.3], [1.1, 0.4, -0.5]], dtype=np.float32),
        requires_grad=True,
    )
    scale = ff.tensor(
        np.asarray([0.7, 1.1, 0.4], dtype=np.float32),
        requires_grad=True,
    )
    bias = ff.tensor(
        np.asarray([-0.2, 0.3, 0.1], dtype=np.float32),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        outputs = ff.apply(
            "LayerNormalization",
            value,
            scale,
            bias,
            attributes={"axis": -1, "epsilon": 1e-5},
            output_count=3,
        )
        assert isinstance(outputs, tuple)
        output, mean, inverse_standard_deviation = outputs
        return (
            _weighted_sum(output)
            + _weighted_sum(mean, 0.2)
            + _weighted_sum(inverse_standard_deviation, 0.1)
        )

    _assert_gradients(
        objective,
        (value, scale, bias),
        epsilon=1e-3,
        rtol=4e-3,
        atol=4e-3,
    )


@pytest.mark.parametrize(
    "function",
    [
        lambda value: ff.gather(
            value,
            np.asarray([[2, 0], [1, 2]], dtype=np.int64),
            axis=1,
        ),
        lambda value: ff.gather_elements(
            value,
            np.asarray(
                [
                    [[2, 0], [1, 2]],
                    [[0, 2], [2, 1]],
                ],
                dtype=np.int64,
            ),
            axis=1,
        ),
        lambda value: ff.gather_nd(
            value,
            np.asarray([[[1], [0]], [[0], [1]]], dtype=np.int64),
            batch_dims=1,
        ),
    ],
)
def test_gather_family_gradients_match_finite_differences(
    function: Callable[[ff.Tensor], ff.Tensor],
) -> None:
    value = ff.tensor(
        np.arange(18, dtype=np.float64).reshape(2, 3, 3) / 10 - 0.4,
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        return _weighted_sum(function(value))

    _assert_gradients(objective, (value,), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("reduction", ["none", "add", "mul", "max", "min"])
def test_scatter_elements_gradients_match_finite_differences(
    reduction: str,
) -> None:
    data = ff.tensor(
        np.asarray([[0.2, 0.7, -0.8], [1.1, -0.4, 0.5]], dtype=np.float64),
        requires_grad=True,
    )
    updates = ff.tensor(
        np.asarray([[1.3, -0.2], [0.6, 1.4]], dtype=np.float64),
        requires_grad=True,
    )
    indices = np.asarray([[2, 0], [1, 2]], dtype=np.int64)

    def objective() -> ff.Tensor:
        return _weighted_sum(
            ff.scatter_elements(
                data,
                indices,
                updates,
                axis=1,
                reduction=reduction,
            )
        )

    _assert_gradients(objective, (data, updates), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("reduction", ["none", "add", "mul", "max", "min"])
def test_scatter_nd_gradients_match_finite_differences(reduction: str) -> None:
    data = ff.tensor(
        np.asarray(
            [[0.2, 0.7], [-0.8, 1.1], [-0.4, 0.5]],
            dtype=np.float64,
        ),
        requires_grad=True,
    )
    updates = ff.tensor(
        np.asarray([[1.3, -0.2], [0.6, 1.4]], dtype=np.float64),
        requires_grad=True,
    )
    indices = np.asarray([[2], [0]], dtype=np.int64)

    def objective() -> ff.Tensor:
        return _weighted_sum(
            ff.scatter_nd(
                data,
                indices,
                updates,
                reduction=reduction,
            )
        )

    _assert_gradients(objective, (data, updates), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("scatter_op", ["elements", "nd"])
def test_scatter_mul_handles_duplicate_indices_and_zero_updates(
    scatter_op: str,
) -> None:
    data = ff.tensor(
        np.asarray([0.4, -0.7], dtype=np.float64),
        requires_grad=True,
    )
    updates = ff.tensor(
        np.asarray([0.0, 1.3, 0.0], dtype=np.float64),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        if scatter_op == "elements":
            output = ff.scatter_elements(
                data,
                np.asarray([0, 0, 1], dtype=np.int64),
                updates,
                reduction="mul",
            )
        else:
            output = ff.scatter_nd(
                data,
                np.asarray([[0], [0], [1]], dtype=np.int64),
                updates,
                reduction="mul",
            )
        return _weighted_sum(output)

    _assert_gradients(objective, (data, updates), atol=1e-8, rtol=1e-8)


def test_one_hot_values_gradient_matches_finite_differences() -> None:
    values = ff.tensor(
        np.asarray([-0.4, 1.2], dtype=np.float64),
        requires_grad=True,
    )
    indices = np.asarray([[0, 2], [1, -1]], dtype=np.int64)
    depth = np.asarray(3, dtype=np.int64)

    def objective() -> ff.Tensor:
        return _weighted_sum(ff.one_hot(indices, depth, values, axis=1))

    _assert_gradients(objective, (values,), atol=1e-8, rtol=1e-8)


def test_topk_gradient_matches_finite_differences() -> None:
    value = ff.tensor(
        np.asarray(
            [[0.2, -0.7, 1.3, 0.8], [1.1, 0.4, -0.5, 0.6]],
            dtype=np.float64,
        ),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        values, _ = ff.topk(value, 2, axis=1)
        return _weighted_sum(values)

    _assert_gradients(objective, (value,), atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize(
    ("exclusive", "reverse"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_cumsum_gradient_matches_finite_differences(
    exclusive: bool,
    reverse: bool,
) -> None:
    value = ff.tensor(
        np.asarray([[0.2, -0.7, 1.3], [1.1, 0.4, -0.5]], dtype=np.float64),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        return _weighted_sum(
            ff.cumsum(
                value,
                np.asarray(1, dtype=np.int64),
                exclusive=exclusive,
                reverse=reverse,
            )
        )

    _assert_gradients(objective, (value,), atol=1e-8, rtol=1e-8)


def test_reduce_max_empty_axes_noop_gradient_matches_finite_differences() -> None:
    value = ff.tensor(
        np.asarray([[0.2, -0.7, 1.3], [1.1, 0.4, -0.5]], dtype=np.float64),
        requires_grad=True,
    )
    axes = np.asarray([], dtype=np.int64)

    def objective() -> ff.Tensor:
        output = ff.apply(
            "ReduceMax",
            value,
            axes,
            attributes={"keepdims": 0, "noop_with_empty_axes": 1},
        )
        assert isinstance(output, ff.Tensor)
        return _weighted_sum(output)

    _assert_gradients(objective, (value,), atol=1e-8, rtol=1e-8)


def test_qdq_ste_passes_gradients_inside_the_quantized_range() -> None:
    value = ff.tensor(
        np.asarray([-20.0, -0.2, 0.3, 20.0], dtype=np.float32),
        requires_grad=True,
    )
    scale = np.asarray(0.1, dtype=np.float32)
    zero_point = np.asarray(0, dtype=np.int8)
    quantized = ff.quantize_linear(value, scale, zero_point)
    dequantized = ff.dequantize_linear(quantized, scale, zero_point)
    weights = np.asarray([0.4, 0.6, 0.8, 1.0], dtype=np.float32)

    ff.reduce_sum(dequantized * weights).backward()

    assert dequantized.requires_grad is True
    assert value.grad is not None
    np.testing.assert_array_equal(
        value.grad.numpy(),
        np.asarray([0.0, 0.6, 0.8, 0.0], dtype=np.float32),
    )


def test_integer_and_inference_only_ops_are_explicitly_non_differentiable() -> None:
    expected = {
        "And",
        "ConstantOfShape",
        "DynamicQuantizeLinear",
        "Equal",
        "Greater",
        "Less",
        "MatMulInteger",
        "Not",
        "QLinearConv",
        "QLinearMatMul",
        "Shape",
        "Size",
    }

    assert {
        name
        for name, operator in OPERATOR_REGISTRY.items()
        if not operator.differentiable
    } == expected
    assert all(
        operator.gradient_rule is not None
        for operator in OPERATOR_REGISTRY.values()
        if operator.differentiable
    )

    value = ff.tensor(
        np.asarray([-0.5, 0.2, 1.3], dtype=np.float32),
        requires_grad=True,
    )
    _, scale, _ = ff.dynamic_quantize_linear(value)
    scale.backward()

    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.numpy(), np.zeros(3, dtype=np.float32))


def test_bicubic_warp_and_resize_gradients_match_finite_differences() -> None:
    image = ff.tensor(
        np.asarray([[[[0.3, -0.5], [0.8, 1.2]]]], dtype=np.float64),
        requires_grad=True,
    )
    grid = ff.tensor(
        np.asarray([[[[0.3, -0.1], [1.7, -1.6]]]], dtype=np.float64),
        requires_grad=True,
    )

    def objective() -> ff.Tensor:
        warped = ff.grid_sample(image, grid, mode="bicubic", padding_mode="reflection")
        return _weighted_sum(ff.interpolate(warped, (2, 3), mode="bicubic"))

    _assert_gradients(objective, (image, grid), rtol=1e-6, atol=1e-8)
