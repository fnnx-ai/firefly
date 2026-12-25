import gc
import weakref
from collections.abc import Callable, Iterator

import numpy as np
import pytest

import firefly as ff
from firefly.ir import OPERATOR_REGISTRY, build_backward_graph


def _finite_difference(
    parameter: ff.Tensor,
    evaluate: Callable[[], float],
    *,
    epsilon: float = 1e-5,
) -> np.ndarray:
    original = parameter.numpy()
    gradient = np.empty_like(original)
    for index in np.ndindex(original.shape):
        positive = original.copy()
        negative = original.copy()
        positive[index] += epsilon
        negative[index] -= epsilon
        parameter._replace_leaf_storage(positive)
        upper = evaluate()
        parameter._replace_leaf_storage(negative)
        lower = evaluate()
        gradient[index] = (upper - lower) / (2 * epsilon)
    parameter._replace_leaf_storage(original)
    return gradient


def _parameters(model: ff.nn.Module) -> Iterator[ff.Parameter]:
    yield from model.parameters()


def _assert_unary_gradient(
    function: Callable[[ff.Tensor], ff.Tensor],
    values: np.ndarray,
    *,
    epsilon: float = 1e-5,
    rtol: float = 2e-4,
    atol: float = 2e-5,
) -> None:
    value = ff.tensor(values, requires_grad=True)
    output = function(value)
    weights = np.linspace(
        0.4,
        1.1,
        output.numpy().size,
        dtype=np.dtype(output.dtype.value),
    ).reshape(output.shape)

    ff.reduce_sum(output * weights).backward()

    assert value.grad is not None
    expected = _finite_difference(
        value,
        lambda: ff.reduce_sum(function(value) * weights).item(),
        epsilon=epsilon,
    )
    np.testing.assert_allclose(value.grad.numpy(), expected, rtol=rtol, atol=atol)


def test_mlp_cross_entropy_gradients_match_central_finite_differences() -> None:
    first = ff.nn.Linear(2, 3, dtype=ff.float64)
    second = ff.nn.Linear(3, 2, dtype=ff.float64)
    first.load_state_dict(
        {
            "weight": np.asarray(
                [[0.2, -0.4], [0.7, 0.1], [-0.3, 0.5]],
                dtype=np.float64,
            ),
            "bias": np.asarray([0.1, -0.2, 0.3], dtype=np.float64),
        }
    )
    second.load_state_dict(
        {
            "weight": np.asarray(
                [[0.6, -0.1, 0.4], [-0.2, 0.8, 0.3]],
                dtype=np.float64,
            ),
            "bias": np.asarray([-0.1, 0.2], dtype=np.float64),
        }
    )
    inputs = ff.tensor(np.asarray([[0.5, -1.0], [1.5, 0.25]], dtype=np.float64))
    labels = ff.tensor(np.asarray([1, 0], dtype=np.int64))

    def loss_value() -> float:
        return ff.cross_entropy(second(ff.gelu(first(inputs))), labels).item()

    loss = ff.cross_entropy(second(ff.gelu(first(inputs))), labels)
    loss.backward()

    for parameter in (*_parameters(first), *_parameters(second)):
        assert parameter.grad is not None
        expected = _finite_difference(parameter, loss_value)
        np.testing.assert_allclose(
            parameter.grad.numpy(),
            expected,
            rtol=2e-4,
            atol=2e-5,
        )


def test_optimizer_step_releases_batch_without_cyclic_collection() -> None:
    weight = ff.Parameter([[1.0], [2.0]])
    optimizer = ff.optim.SGD([weight], lr=0.25)
    batch = ff.tensor([[1.0, 3.0], [2.0, 1.0]])
    assert batch._expression.leaf is not None
    storage = weakref.ref(batch._expression.leaf.storage)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        (batch @ weight).sum().backward()
        del batch
        optimizer.step()
        assert storage() is None
        np.testing.assert_array_equal(weight.numpy(), [[0.25], [1.0]])
    finally:
        if was_enabled:
            gc.enable()


def test_shared_parameter_gradient_accumulates_all_paths() -> None:
    parameter = ff.Parameter(np.asarray([[0.2, -0.5], [0.7, 0.3]], dtype=np.float64))
    inputs = ff.tensor(np.asarray([[1.0, -2.0], [0.25, 0.5]], dtype=np.float64))

    def loss_value() -> float:
        return ff.reduce_sum(inputs @ parameter + inputs @ parameter).item()

    loss = ff.reduce_sum(inputs @ parameter + inputs @ parameter)
    loss.backward()

    assert parameter.grad is not None
    expected = _finite_difference(parameter, loss_value)
    np.testing.assert_allclose(parameter.grad.numpy(), expected, atol=1e-8)


def test_distinct_leaves_with_the_same_gradient_are_separate_graph_outputs() -> None:
    first = ff.Parameter(np.asarray([0.2], dtype=np.float64))
    second = ff.Parameter(np.asarray([-0.5], dtype=np.float64))

    ff.reduce_sum(first + second).backward()

    for parameter in (first, second):
        assert parameter.grad is not None
        expected = _finite_difference(
            parameter,
            lambda: ff.reduce_sum(first + second).item(),
        )
        np.testing.assert_allclose(parameter.grad.numpy(), expected, atol=1e-8)


def test_pow_backward_casts_an_integer_exponent_to_the_float64_base() -> None:
    value = ff.tensor(
        np.asarray([0.5, 1.25, 2.0], dtype=np.float64),
        requires_grad=True,
    )

    ff.reduce_sum(value**2).backward()

    assert value.grad is not None
    expected = _finite_difference(value, lambda: ff.reduce_sum(value**2).item())
    np.testing.assert_allclose(value.grad.numpy(), expected, rtol=2e-4, atol=2e-5)


def test_backward_accumulates_leaf_gradients_across_calls() -> None:
    value = ff.tensor(
        np.asarray([0.5, -0.25], dtype=np.float64),
        requires_grad=True,
    )
    loss = ff.reduce_sum(ff.exp(value))

    loss.backward()
    assert value.grad is not None
    first = value.grad.numpy()
    loss.backward()

    assert value.grad is not None
    np.testing.assert_allclose(value.grad.numpy(), 2 * first)


def test_symbolic_output_gradient_must_be_an_input() -> None:
    x = ff.tensor([1.0, 2.0])
    y = ff.tanh(x)
    with pytest.raises(ValueError, match="must be a graph input"):
        build_backward_graph(y.graph, (x.value,), output_gradients={y.name: y.value})


def test_non_scalar_backward_requires_an_explicit_gradient() -> None:
    value = ff.tensor(
        np.asarray([1.0, 2.0], dtype=np.float32),
        requires_grad=True,
    )
    output = value * value

    with pytest.raises(RuntimeError, match="scalar"):
        output.backward()

    weights = np.asarray([1.0, -0.5], dtype=np.float32)
    output.backward(weights)
    assert value.grad is not None
    expected = _finite_difference(
        value,
        lambda: ff.reduce_sum(value * value * weights).item(),
        epsilon=1e-3,
    )
    np.testing.assert_allclose(value.grad.numpy(), expected, rtol=1e-3, atol=1e-4)


def test_requires_grad_propagates_only_to_differentiable_output_dtypes() -> None:
    value = ff.tensor([1.0, -2.0], requires_grad=True)

    assert (value * 2).requires_grad is True
    assert (value > 0).requires_grad is False
    assert ff.shape(value).requires_grad is False
    assert ff.tensor([1.0]).requires_grad is False

    with pytest.raises(ValueError, match="floating-point"):
        ff.tensor([1, 2], requires_grad=True)


@pytest.mark.parametrize(
    ("function", "values"),
    [
        (ff.abs, np.asarray([-1.2, -0.4, 0.7], dtype=np.float64)),
        (ff.cos, np.asarray([-0.7, 0.2, 1.1], dtype=np.float64)),
        (ff.erf, np.asarray([-0.8, 0.3, 1.2], dtype=np.float64)),
        (ff.exp, np.asarray([-0.5, 0.1, 0.6], dtype=np.float64)),
        (ff.identity, np.asarray([-0.5, 0.1, 0.6], dtype=np.float64)),
        (
            lambda value: ff.leaky_relu(value, 0.2),
            np.asarray([-0.8, 0.3, 1.2], dtype=np.float64),
        ),
        (ff.log, np.asarray([0.4, 1.1, 2.0], dtype=np.float64)),
        (ff.neg, np.asarray([-0.5, 0.1, 0.6], dtype=np.float64)),
        (ff.reciprocal, np.asarray([0.4, 1.1, 2.0], dtype=np.float64)),
        (ff.relu, np.asarray([-0.8, 0.3, 1.2], dtype=np.float64)),
        (ff.sigmoid, np.asarray([-0.8, 0.3, 1.2], dtype=np.float64)),
        (ff.sign, np.asarray([-0.8, 0.3, 1.2], dtype=np.float64)),
        (ff.sin, np.asarray([-0.8, 0.3, 1.2], dtype=np.float64)),
        (ff.sqrt, np.asarray([0.4, 1.1, 2.0], dtype=np.float64)),
        (ff.tanh, np.asarray([-0.8, 0.3, 1.2], dtype=np.float64)),
    ],
)
def test_elementwise_unary_gradients_match_finite_differences(
    function: Callable[[ff.Tensor], ff.Tensor],
    values: np.ndarray,
) -> None:
    _assert_unary_gradient(function, values)


def test_float_cast_gradient_matches_finite_differences() -> None:
    _assert_unary_gradient(
        lambda value: ff.cast(value, ff.float32),
        np.asarray([-0.8, 0.3, 1.2], dtype=np.float64),
        epsilon=1e-3,
        rtol=2e-3,
        atol=2e-4,
    )


def test_broadcast_binary_gradients_match_finite_differences() -> None:
    left = ff.tensor(
        np.asarray([[0.7], [1.3]], dtype=np.float64),
        requires_grad=True,
    )
    right = ff.tensor(
        np.asarray([[0.6, 1.1, 1.8]], dtype=np.float64),
        requires_grad=True,
    )

    def output() -> ff.Tensor:
        return left + right + left * right + left / right - right + ff.pow(left, right)

    loss = ff.reduce_sum(output())
    loss.backward()

    for value in (left, right):
        assert value.grad is not None
        expected = _finite_difference(
            value,
            lambda: ff.reduce_sum(output()).item(),
        )
        np.testing.assert_allclose(value.grad.numpy(), expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize(
    ("left_values", "right_values"),
    [
        (
            np.asarray([0.3, -0.5, 0.8], dtype=np.float64),
            np.asarray([0.7, 0.2, -0.4], dtype=np.float64),
        ),
        (
            np.asarray([0.3, -0.5, 0.8], dtype=np.float64),
            np.arange(12, dtype=np.float64).reshape(3, 4) / 10,
        ),
        (
            np.arange(6, dtype=np.float64).reshape(2, 3) / 10,
            np.asarray([0.7, 0.2, -0.4], dtype=np.float64),
        ),
        (
            np.arange(6, dtype=np.float64).reshape(1, 2, 3) / 10,
            np.arange(24, dtype=np.float64).reshape(4, 3, 2) / 20,
        ),
    ],
)
def test_matmul_gradients_match_finite_differences(
    left_values: np.ndarray,
    right_values: np.ndarray,
) -> None:
    left = ff.tensor(left_values, requires_grad=True)
    right = ff.tensor(right_values, requires_grad=True)

    def loss_value() -> float:
        return ff.reduce_sum(left @ right).item()

    loss = ff.reduce_sum(left @ right)
    loss.backward()

    for value in (left, right):
        assert value.grad is not None
        expected = _finite_difference(value, loss_value)
        np.testing.assert_allclose(value.grad.numpy(), expected, atol=1e-8)


def test_gemm_gradients_include_transposes_scaling_and_broadcast_bias() -> None:
    left = ff.tensor(
        np.arange(6, dtype=np.float64).reshape(3, 2) / 10,
        requires_grad=True,
    )
    right = ff.tensor(
        np.arange(12, dtype=np.float64).reshape(4, 3) / 20,
        requires_grad=True,
    )
    bias = ff.tensor(
        np.asarray([0.1, -0.2, 0.3, -0.4], dtype=np.float64),
        requires_grad=True,
    )

    def output() -> ff.Tensor:
        return ff.gemm(
            left,
            right,
            bias,
            alpha=0.7,
            beta=0.3,
            transpose_input=True,
            transpose_weight=True,
        )

    ff.reduce_sum(output()).backward()

    for value in (left, right, bias):
        assert value.grad is not None
        expected = _finite_difference(
            value,
            lambda: ff.reduce_sum(output()).item(),
        )
        np.testing.assert_allclose(value.grad.numpy(), expected, atol=1e-8)


@pytest.mark.parametrize(
    "function",
    [
        lambda value: ff.reduce_sum(value, 1),
        lambda value: ff.reduce_mean(value, 1, keepdims=False),
        lambda value: ff.reduce_log_sum_exp(value, 1, keepdims=False),
        lambda value: ff.reduce_max(value, 1, keepdims=False),
    ],
)
def test_reduction_gradients_match_finite_differences(
    function: Callable[[ff.Tensor], ff.Tensor],
) -> None:
    _assert_unary_gradient(
        function,
        np.asarray([[0.2, -0.7, 1.3], [1.1, 0.4, -0.5]], dtype=np.float64),
    )


@pytest.mark.parametrize(
    "function",
    [
        lambda value: ff.softmax(value, axis=0),
        lambda value: ff.softmax(value, axis=-1),
        lambda value: ff.log_softmax(value, axis=0),
        lambda value: ff.log_softmax(value, axis=-1),
    ],
)
def test_probability_gradients_match_finite_differences(
    function: Callable[[ff.Tensor], ff.Tensor],
) -> None:
    _assert_unary_gradient(
        function,
        np.asarray([[0.2, -0.7, 1.3], [1.1, 0.4, -0.5]], dtype=np.float64),
    )


def test_shape_transform_gradients_match_finite_differences() -> None:
    value = ff.tensor(
        np.arange(12, dtype=np.float64).reshape(3, 4) / 10,
        requires_grad=True,
    )

    def transform(value: ff.Tensor) -> ff.Tensor:
        transposed = ff.transpose(value, (1, 0))
        flattened = ff.reshape(ff.flatten(transposed, 1), (12,))
        first, second = ff.split(flattened, [5, 7], axis=0)
        joined = ff.concat((second, first), axis=0)
        return ff.squeeze(ff.unsqueeze(ff.reshape(joined, (2, 6)), 0), 0)

    _assert_unary_gradient(transform, value.numpy())


@pytest.mark.parametrize(
    ("function", "values"),
    [
        (
            lambda value: ff.expand(value, (2, 3)),
            np.asarray([[0.2, -0.7, 1.3]], dtype=np.float64),
        ),
        (
            lambda value: ff.slice(value, [0, 1], [2, 4], axes=[0, 1]),
            np.asarray(
                [[0.2, -0.7, 1.3, 0.8], [1.1, 0.4, -0.5, 0.6]],
                dtype=np.float64,
            ),
        ),
        (
            lambda value: ff.pad(value, [1, 0, 0, 2], value=0.3),
            np.asarray(
                [[0.2, -0.7, 1.3], [1.1, 0.4, -0.5]],
                dtype=np.float64,
            ),
        ),
        (
            lambda value: ff.pad(value, [1, 1, 1, 1], mode="reflect"),
            np.asarray(
                [[0.2, -0.7, 1.3], [1.1, 0.4, -0.5]],
                dtype=np.float64,
            ),
        ),
    ],
)
def test_indexing_gradients_match_finite_differences(
    function: Callable[[ff.Tensor], ff.Tensor],
    values: np.ndarray,
) -> None:
    _assert_unary_gradient(function, values)


def test_weighted_cross_entropy_with_ignored_labels_matches_finite_differences() -> (
    None
):
    scores = ff.tensor(
        np.asarray(
            [
                [[0.2, -0.1], [0.7, 0.5], [-0.4, 0.3]],
                [[0.1, 0.8], [-0.3, 0.2], [0.6, -0.5]],
            ],
            dtype=np.float64,
        ),
        requires_grad=True,
    )
    labels = ff.tensor(np.asarray([[1, -100], [2, 0]], dtype=np.int64))
    weights = np.asarray([0.7, 1.3, 0.4], dtype=np.float64)

    def loss_value() -> float:
        return ff.cross_entropy(scores, labels, weights).item()

    loss = ff.cross_entropy(scores, labels, weights)
    loss.backward()

    assert scores.grad is not None
    expected = _finite_difference(scores, loss_value)
    np.testing.assert_allclose(scores.grad.numpy(), expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("include_loss", [False, True])
def test_cross_entropy_log_probability_gradient_matches_finite_differences(
    include_loss: bool,
) -> None:
    scores = ff.tensor(
        np.asarray([[0.2, -0.1, 0.7], [0.1, 0.8, -0.3]], dtype=np.float64),
        requires_grad=True,
    )
    labels = ff.tensor(np.asarray([2, 1], dtype=np.int64))
    coefficients = np.asarray(
        [[0.2, 0.5, 0.7], [0.1, -0.3, 0.9]],
        dtype=np.float64,
    )

    def objective() -> ff.Tensor:
        outputs = ff.softmax_cross_entropy_loss(
            scores,
            labels,
            return_log_prob=True,
        )
        assert isinstance(outputs, tuple)
        loss, log_probability = outputs
        result = ff.reduce_sum(log_probability * coefficients)
        return result + loss if include_loss else result

    objective().backward()

    assert scores.grad is not None
    expected = _finite_difference(scores, lambda: objective().item())
    np.testing.assert_allclose(scores.grad.numpy(), expected, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_cross_entropy_weight_gradient_matches_finite_differences(
    reduction: str,
) -> None:
    scores = ff.tensor(
        np.asarray(
            [
                [[0.2, -0.1], [0.7, 0.5], [-0.4, 0.3]],
                [[0.1, 0.8], [-0.3, 0.2], [0.6, -0.5]],
            ],
            dtype=np.float64,
        )
    )
    labels = ff.tensor(np.asarray([[1, -100], [2, 0]], dtype=np.int64))
    weights = ff.tensor(
        np.asarray([0.7, 1.3, 0.4], dtype=np.float64),
        requires_grad=True,
    )
    output_weights = {
        "none": np.asarray([[0.4, 0.2], [0.7, -0.3]], dtype=np.float64),
        "sum": np.asarray(0.6, dtype=np.float64),
        "mean": np.asarray(0.6, dtype=np.float64),
    }[reduction]

    def objective() -> ff.Tensor:
        losses = ff.cross_entropy(
            scores,
            labels,
            weights,
            reduction=reduction,
        )
        return ff.reduce_sum(losses * output_weights)

    objective().backward()

    assert weights.grad is not None
    expected = _finite_difference(weights, lambda: objective().item())
    np.testing.assert_allclose(weights.grad.numpy(), expected, rtol=2e-4, atol=2e-5)


def test_backward_graph_is_valid_profile_ir_with_registry_owned_rules() -> None:
    value = ff.tensor(
        np.asarray([0.2, -0.4], dtype=np.float64),
        requires_grad=True,
    )
    loss = ff.reduce_sum(ff.tanh(value * value))

    backward_graph = build_backward_graph(loss.graph, (value.value,))

    assert backward_graph.outputs[0].shape == value.shape
    assert all(node.op_type in OPERATOR_REGISTRY for node in backward_graph.nodes)
    for op_type in ("Mul", "Tanh", "ReduceSum"):
        assert OPERATOR_REGISTRY[op_type].gradient_rule is not None
