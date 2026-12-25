from collections.abc import Callable, Iterable
from importlib.util import find_spec
from typing import cast

import numpy as np
import pytest

import firefly as ff
from firefly.backends import CompiledGraph, get_backend
from firefly.ir import OPERATOR_REGISTRY, Array, Graph

type OptimizerFactory = Callable[[Iterable[ff.Parameter]], ff.optim.Optimizer]


def _gradient(parameter: ff.Parameter) -> ff.Tensor | None:
    return parameter.grad


def _sgd(parameters: Iterable[ff.Parameter]) -> ff.optim.Optimizer:
    return ff.optim.SGD(
        parameters,
        lr=0.1,
        momentum=0.8,
        weight_decay=0.03,
    )


def _adam(parameters: Iterable[ff.Parameter]) -> ff.optim.Optimizer:
    return ff.optim.Adam(
        parameters,
        lr=0.01,
        betas=(0.7, 0.85),
        eps=1e-7,
        weight_decay=0.02,
    )


def _adamw(parameters: Iterable[ff.Parameter]) -> ff.optim.Optimizer:
    return ff.optim.AdamW(
        parameters,
        lr=0.01,
        betas=(0.7, 0.85),
        eps=1e-7,
        weight_decay=0.02,
    )


@pytest.mark.parametrize(
    ("factory", "state_prefixes", "hyperparameter_prefixes"),
    [
        pytest.param(
            _sgd,
            ("optimizer_step_", "momentum_buffer_"),
            ("optimizer_lr_", "optimizer_momentum_", "optimizer_weight_decay_"),
            id="sgd-momentum",
        ),
        pytest.param(
            _adam,
            ("optimizer_step_", "first_moment_", "second_moment_"),
            (
                "optimizer_lr_",
                "optimizer_beta1_",
                "optimizer_beta2_",
                "optimizer_eps_",
                "optimizer_weight_decay_",
            ),
            id="adam",
        ),
        pytest.param(
            _adamw,
            ("optimizer_step_", "first_moment_", "second_moment_"),
            (
                "optimizer_lr_",
                "optimizer_beta1_",
                "optimizer_beta2_",
                "optimizer_eps_",
                "optimizer_weight_decay_",
            ),
            id="adamw",
        ),
    ],
)
def test_optimizer_updates_compile_as_profile_graphs_with_graph_inputs(
    monkeypatch: pytest.MonkeyPatch,
    factory: OptimizerFactory,
    state_prefixes: tuple[str, ...],
    hyperparameter_prefixes: tuple[str, ...],
) -> None:
    ff.manual_seed(401)
    parameter = ff.Parameter(
        np.asarray([0.5, -0.25], dtype=np.float32),
        name="weight",
    )
    optimizer = factory((parameter,))
    ff.reduce_sum(parameter * np.asarray([0.4, -0.7], dtype=np.float32)).backward()
    backend = get_backend("numpy")
    original_compile = backend.compile
    compiled_graphs: list[Graph] = []

    def record_compile(
        graph: Graph,
        *,
        device: str = "cpu",
    ) -> CompiledGraph[Array]:
        compiled_graphs.append(graph)
        return original_compile(graph, device=device)

    monkeypatch.setattr(backend, "compile", record_compile)
    before = parameter.numpy()

    optimizer.step()

    assert len(compiled_graphs) == 1
    graph = compiled_graphs[0]
    input_names = {value.name for value in graph.inputs}
    assert graph.initializers == ()
    assert {node.op_type for node in graph.nodes} <= set(OPERATOR_REGISTRY)
    for prefix in (*state_prefixes, *hyperparameter_prefixes):
        assert any(name.startswith(prefix) for name in input_names)
    assert optimizer.step_count == 1
    assert not np.array_equal(parameter.numpy(), before)


def test_step_and_zero_grad_operate_over_parameter_iterables() -> None:
    parameter = ff.Parameter(np.asarray([1.0, -2.0], dtype=np.float64))
    optimizer = ff.optim.SGD((parameter,), lr=0.05)
    ff.reduce_sum(parameter * parameter).backward()

    assert _gradient(parameter) is not None
    before = parameter.numpy()
    optimizer.step()
    assert not np.array_equal(parameter.numpy(), before)

    optimizer.zero_grad()
    assert _gradient(parameter) is None

    ff.reduce_sum(parameter * parameter).backward()
    optimizer.zero_grad(set_to_none=False)
    gradient = _gradient(parameter)
    assert gradient is not None
    np.testing.assert_array_equal(gradient.numpy(), np.zeros(parameter.shape))


def test_step_preserves_gradients_for_later_accumulation() -> None:
    torch = pytest.importorskip(
        "torch",
        reason="gradient accumulation uses torch oracle",
    )
    initial = np.asarray([1.0, -0.5], dtype=np.float64)
    parameter = ff.Parameter(initial)
    expected = torch.tensor(initial.copy(), requires_grad=True)
    optimizer = ff.optim.SGD((parameter,), lr=0.1)
    expected_optimizer = torch.optim.SGD((expected,), lr=0.1)

    ff.reduce_sum(parameter * parameter).backward()
    (expected * expected).sum().backward()
    optimizer.step()
    expected_optimizer.step()

    assert parameter.grad is not None
    assert expected.grad is not None
    np.testing.assert_allclose(
        parameter.grad.numpy(),
        expected.grad.detach().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )

    ff.reduce_sum(parameter * parameter).backward()
    (expected * expected).sum().backward()

    assert parameter.grad is not None
    np.testing.assert_allclose(
        parameter.grad.numpy(),
        expected.grad.detach().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_optimizer_validates_parameters_and_hyperparameters() -> None:
    parameter = ff.Parameter(np.asarray([1.0], dtype=np.float32))
    invalid_parameters = cast(
        Iterable[ff.Parameter],
        (ff.tensor([1.0]),),
    )

    with pytest.raises(ValueError, match="at least one"):
        ff.optim.SGD((), lr=0.1)
    with pytest.raises(TypeError, match="Parameter"):
        ff.optim.SGD(invalid_parameters, lr=0.1)
    with pytest.raises(ValueError, match="lr"):
        ff.optim.SGD((parameter,), lr=-0.1)
    with pytest.raises(ValueError, match="momentum"):
        ff.optim.SGD((parameter,), lr=0.1, momentum=-0.1)
    with pytest.raises(ValueError, match="betas"):
        ff.optim.Adam((parameter,), lr=0.1, betas=(0.9, 1.0))
    with pytest.raises(ValueError, match="eps"):
        ff.optim.AdamW((parameter,), lr=0.1, eps=-1e-8)

    optimizer = ff.optim.Adam((parameter,), lr=0.1)
    optimizer.step()
    assert optimizer.step_count == 0


def test_adam_tracks_step_state_per_parameter_when_gradients_are_missing() -> None:
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    import torch

    first = ff.Parameter(np.asarray([1.0], dtype=np.float64))
    late = ff.Parameter(np.asarray([1.0], dtype=np.float64))
    torch_first = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    torch_late = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    optimizer = ff.optim.Adam((first, late), lr=0.1)
    torch_optimizer = torch.optim.Adam((torch_first, torch_late), lr=0.1)

    ff.reduce_sum(first).backward()
    torch_first.grad = torch.ones_like(torch_first)
    optimizer.step()
    torch_optimizer.step()
    optimizer.zero_grad()
    torch_optimizer.zero_grad()

    ff.reduce_sum(first).backward()
    ff.reduce_sum(late).backward()
    torch_first.grad = torch.ones_like(torch_first)
    torch_late.grad = torch.ones_like(torch_late)
    optimizer.step()
    torch_optimizer.step()

    np.testing.assert_allclose(first.numpy(), torch_first.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(late.numpy(), torch_late.detach().numpy(), atol=1e-12)


def _run_regression() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    ff.manual_seed(402)
    random = np.random.default_rng(402)
    feature_values = random.normal(size=(24, 3)).astype(np.float64)
    features = ff.tensor(feature_values)
    targets = ff.tensor(
        (
            0.8 * feature_values[:, :1]
            - 1.3 * feature_values[:, 1:2]
            + 0.5 * feature_values[:, 2:3]
        ).astype(np.float64)
    )
    model = ff.nn.Sequential(
        ff.nn.Linear(3, 6, dtype=ff.float64),
        ff.nn.GELU(),
        ff.nn.Linear(6, 1, dtype=ff.float64),
    )
    optimizer = ff.optim.AdamW(
        model.parameters(),
        lr=0.03,
        weight_decay=0.01,
    )
    losses: list[float] = []

    for _ in range(50):
        prediction = model(features)
        assert isinstance(prediction, ff.Tensor)
        residual = prediction - targets
        loss = ff.reduce_mean(residual * residual)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return np.asarray(losses), model.state_dict()


def test_adamw_training_is_deterministic_and_converges() -> None:
    first_losses, first_state = _run_regression()
    second_losses, second_state = _run_regression()

    assert first_losses[-1] < first_losses[0]
    np.testing.assert_array_equal(second_losses, first_losses)
    assert second_state.keys() == first_state.keys()
    for name in first_state:
        np.testing.assert_array_equal(second_state[name], first_state[name])


def test_changing_learning_rate_reuses_the_compiled_update_graph() -> None:
    ff.manual_seed(403)
    backend = get_backend("numpy")
    parameter = ff.Parameter(np.asarray([1.0], dtype=np.float32))
    optimizer = ff.optim.SGD((parameter,), lr=0.1)

    ff.reduce_sum(parameter).backward()
    optimizer.step()
    optimizer.zero_grad()

    ff.reduce_sum(parameter).backward()
    count_after_backward = backend.compile_count
    optimizer.lr = 0.025
    optimizer.step()

    assert backend.compile_count == count_after_backward
    assert optimizer.lr == 0.025
