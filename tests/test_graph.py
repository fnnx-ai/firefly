import warnings
import weakref
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest

import firefly as ff
from firefly.backends import get_backend
from firefly.ir import Graph


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_reuses_signatures_and_binds_fresh_data(device: str) -> None:
    seen: list[tuple[int, ...]] = []

    @ff.graph
    def run(
        x: ff.Tensor, *, square: bool = True
    ) -> dict[str, tuple[ff.Tensor, ff.Tensor]]:
        seen.append(x.shape)
        y = x * x if square else -x
        return {"result": (y, y)}

    with ff.default_device(device):
        ff.clear_cache()
        backend = get_backend(device)
        count = backend.compile_count
        first = run(ff.tensor([1.0, 3.0]))["result"][0]
        np.testing.assert_array_equal(
            run(x=ff.tensor([4.0, 5.0]), square=True)["result"][1].numpy(), [16, 25]
        )
        assert backend.compile_count == count + 1
        assert seen == [(2,)]
        assert run(ff.tensor([2.0]))["result"][0].item() == 4
        np.testing.assert_array_equal(
            run(ff.tensor([1.0, 2.0]), square=False)["result"][0].numpy(), [-1, -2]
        )
        assert run(ff.tensor([4.0]))["result"][0].item() == 16
        assert (
            run(ff.tensor([1.0, 2.0], dtype=ff.float64))["result"][0].dtype
            == ff.float64
        )
        assert seen == [(2,), (1,), (2,), (2,)]
        np.testing.assert_array_equal(first.numpy(), [1, 9])
        ff.clear_cache()
        run(ff.tensor([1.0]))
        assert len(seen) == 5


def test_retrace_warning_resets_on_hits_and_skips_cold_start() -> None:
    @ff.graph
    def project(x: ff.Tensor) -> ff.Tensor:
        return x * 2

    def call(*sizes: int) -> None:
        for size in sizes:
            project(ff.tensor(np.zeros(size, dtype=np.float32)))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        call(1, 2, 3, 1, 4, 5)
    with pytest.warns(RuntimeWarning, match="project.*retraced.*shapes") as caught:
        call(6, 7, 8, 9, 10)
    assert len(caught) == 1
    call(1)
    with pytest.warns(RuntimeWarning, match="project"):
        call(11, 12, 13)


def test_graph_evicts_the_least_recently_used_signature() -> None:
    calls: list[int] = []

    @ff.graph
    def scale(x: ff.Tensor, factor: int) -> ff.Tensor:
        calls.append(factor)
        return x * factor

    x = ff.tensor([1.0], device="numpy")
    with pytest.warns(RuntimeWarning, match="retraced") as caught:
        values = [scale(x, i).item() for i in range(16)]
    assert values == list(range(16))
    assert len(caught) == 1
    for i in (0, 16, 0, 1):
        assert scale(x, i).item() == i
    assert calls == [*range(16), 16, 1]


def test_graph_handles_input_aliases_and_nested_calls() -> None:
    calls: list[int] = []

    @ff.graph
    def sub(a: ff.Tensor, b: ff.Tensor) -> ff.Tensor:
        calls.append(1)
        return a - b

    @ff.graph
    def difference(pair: tuple[ff.Tensor, ff.Tensor]) -> ff.Tensor:
        return sub(*pair) * 2

    x = ff.tensor([3.0])
    y = ff.tensor([1.0])
    assert difference((x, x)).item() == 0
    assert difference((x, y)).item() == 4
    assert difference((y, x)).item() == -4
    assert difference((y, y)).item() == 0
    assert len(calls) == 2


def test_graph_rechecks_closed_over_tensors_and_aliases() -> None:
    offset = ff.tensor([2.0])
    calls: list[int] = []

    @ff.graph
    def subtract(x: ff.Tensor) -> ff.Tensor:
        calls.append(1)
        return x - offset

    assert subtract(offset).item() == 0
    assert subtract(ff.tensor([8.0])).item() == 6
    assert subtract(ff.tensor([4.0])).item() == 2
    offset = ff.tensor([1.0])
    assert subtract(ff.tensor([5.0])).item() == 4
    assert len(calls) == 3


def test_graph_distinguishes_an_argument_from_a_registered_buffer() -> None:
    class Model(ff.nn.Module):
        offset: ff.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("offset", ff.tensor([1.0]))

        @ff.graph
        def forward(self, x: ff.Tensor) -> ff.Tensor:
            return x - self.offset

    model = Model()
    assert model(model.offset).item() == 0
    assert model(ff.tensor([9.0])).item() == 8
    assert model(model.offset).item() == 0


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_tracks_mode_and_live_model_state(device: str) -> None:
    class Projection(ff.nn.Module):
        weight: ff.Parameter
        offset: ff.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.weight = ff.Parameter([2.0])
            self.register_buffer("offset", ff.tensor([0.5]))

        def forward(self, x: ff.Tensor) -> ff.Tensor:
            y = x * self.weight + self.offset
            return -y if self.training else y

    with ff.default_device(device):
        model = Projection()
        predict = ff.graph(model)
        x = ff.tensor([2.0])
        assert predict(x).item() == -4.5
        model.eval()
        assert predict(x).item() == 4.5
        model.train()
        assert predict(x).item() == -4.5
        model.load_state_dict({"weight": [5.0], "offset": [3.0]})
        assert predict(x).item() == -13.0
        model.weight = ff.Parameter([0.0])
        assert predict(x).item() == -3.0


@pytest.mark.parametrize("indirect", [False, True])
def test_graph_rechecks_custom_layer_options(indirect: bool) -> None:
    traces: list[float | bool] = []

    class Scale(ff.nn.Module):
        scale: float | bool

        def __init__(self) -> None:
            super().__init__()
            self.scale = 2.0

        def forward(self, x: ff.Tensor) -> ff.Tensor:
            traces.append(self.scale)
            return -x if self.scale is True else x * self.scale

    layer = Scale()
    model = ff.nn.Sequential(layer)

    def hidden(x: ff.Tensor) -> ff.Tensor:
        return cast(ff.Tensor, model(x))

    def predict(x: ff.Tensor) -> ff.Tensor:
        return hidden(x)

    run = ff.graph(predict if indirect else model)
    x = ff.tensor([3.0])
    assert run(x).item() == 6.0
    layer.scale = 1.0
    assert run(x).item() == 3.0
    assert run(x * 2).item() == 6.0
    layer.scale = True
    assert run(x).item() == -3.0
    assert traces == [2.0, 1.0, True]


def test_graph_method_tracks_tuples_of_scalar_options() -> None:
    class Clip(ff.nn.Module):
        bounds: tuple[float, np.float32]

        @ff.graph
        def forward(self, x: ff.Tensor) -> ff.Tensor:
            low, high = self.bounds
            return ff.clip(x, low, float(high))

    layer = Clip()
    layer.bounds = (0.0, np.float32(0.5))
    x = ff.tensor([-1.0, 1.0])
    np.testing.assert_array_equal(layer(x).numpy(), [0.0, 0.5])
    layer.bounds = (-0.5, np.float32(0.75))
    np.testing.assert_array_equal(layer(x).numpy(), [-0.5, 0.75])


def test_graph_does_not_keep_first_batch_alive() -> None:
    layer = ff.nn.Linear(2, 1)
    opt = ff.optim.Adam(layer.parameters())

    @ff.graph
    def train(x: ff.Tensor) -> None:
        opt.zero_grad()
        layer(x).sum().backward()
        opt.step()

    x = ff.tensor([[1.0, 2.0]])
    assert x._expression.leaf is not None
    data = weakref.ref(x._expression.leaf.storage)
    train(x)
    del x
    assert data() is None


def test_graph_reuses_forward_values_for_metrics_and_backpropagation() -> None:
    ff.clear_cache()
    with ff.default_device("numpy"):
        layer = ff.nn.Linear(2, 1)
        opt = ff.optim.SGD(layer.parameters(), lr=0.1)

        @ff.graph
        def step(x: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
            opt.zero_grad()
            y = ff.tanh(layer(x))
            loss = (y * y).sum()
            loss.backward()
            opt.step()
            return loss, y

        backend = get_backend("numpy")
        with patch.object(backend, "compile", wraps=backend.compile) as compile_graph:
            step(ff.tensor([[1.0, 2.0]]))
        compile_graph.assert_called_once()
        compiled: Graph = compile_graph.call_args.args[0]
        assert sum(node.op_type == "Tanh" for node in compiled.nodes) == 1
        with patch("firefly._graph._trace", side_effect=AssertionError("retraced")):
            loss, y = step(ff.tensor([[2.0, 1.0]]))
        assert loss.item() == pytest.approx(y.item() ** 2)


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_dropout_draws_match_uncached_and_explicit_seeds(device: str) -> None:
    def drop(x: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor, ff.Tensor]:
        a = ff.dropout(x, 0.4)
        b = ff.dropout(x, 0.25, seed=19)
        return a, b, ff.dropout(a, 0.3)

    with ff.default_device(device):
        x = ff.tensor(np.ones((8, 10), dtype=np.float32))
        ff.manual_seed(127)
        expected = [tuple(v.numpy() for v in drop(x)) for _ in range(5)]
        cached = ff.graph(drop)
        for _ in range(2):
            ff.manual_seed(127)
            for reference in expected:
                actual = cached(x)
                for v, ref in zip(actual, reference, strict=True):
                    np.testing.assert_array_equal(v.numpy(), ref)


def test_graph_keeps_a_dropout_draw_created_outside_capture() -> None:
    ff.manual_seed(8)
    draw = ff.dropout(ff.tensor([1.0] * 16), 0.5)

    @ff.graph
    def add_draw(x: ff.Tensor) -> ff.Tensor:
        return x + draw

    expected = draw.numpy()
    for offset in (0.0, 3.0):
        np.testing.assert_array_equal(
            add_draw(ff.tensor(offset)).numpy(), offset + expected
        )


def test_graph_rejects_host_reads_and_does_not_commit_failed_trace() -> None:
    parameter = ff.Parameter([3.0])
    opt = ff.optim.SGD([parameter], lr=0.1)

    @ff.graph
    def invalid(x: ff.Tensor) -> float:
        opt.zero_grad()
        loss = (parameter * x).sum()
        loss.backward()
        opt.step()
        return loss.item()

    with pytest.raises(RuntimeError, match="inside @ff.graph"):
        invalid(ff.tensor([2.0]))
    assert parameter.item() == 3.0
    assert parameter.grad is None
    assert opt.step_count == 0
    assert (parameter + 1).item() == 4.0


def test_graph_rejects_ambiguous_side_effects_and_bad_arguments() -> None:
    parameter = ff.Parameter([3.0])
    opt = ff.optim.SGD([parameter], lr=0.1)

    @ff.graph
    def invalid(x: ff.Tensor) -> ff.Tensor:
        opt.zero_grad()
        (parameter * x).sum().backward()
        opt.step()
        return x * parameter

    with pytest.raises(RuntimeError, match="last operation"):
        invalid(ff.tensor([2.0]))
    assert parameter.item() == 3.0
    with pytest.raises(TypeError, match="Unsupported"):
        invalid(cast(ff.Tensor, object()))
    with pytest.raises(TypeError, match="graph must be a bool"):
        ff.Trainer(graph=cast(bool, 1))


def test_graph_retraces_when_an_indirect_layer_changes_mode() -> None:
    dropout = ff.nn.Dropout(0.5)

    @ff.graph
    def hidden(x: ff.Tensor) -> ff.Tensor:
        return cast(ff.Tensor, dropout(x))

    @ff.graph
    def predict(x: ff.Tensor) -> ff.Tensor:
        return hidden(x) + 1

    x = ff.tensor([1.0, 1.0])
    assert 2 not in predict(x).numpy()
    dropout.eval()
    np.testing.assert_array_equal(predict(x).numpy(), [2, 2])
    dropout.train()
    assert 2 not in predict(x).numpy()


def test_graph_method_tracks_optimizer_replacement_and_options() -> None:
    class Model(ff.nn.Module):
        weight: ff.Parameter
        optimizer: ff.optim.SGD

        def __init__(self) -> None:
            super().__init__()
            self.weight = ff.Parameter([2.0])
            self.optimizer = ff.optim.SGD(self.parameters(), lr=0.1)

        @ff.graph
        def update(self, x: ff.Tensor) -> None:
            self.optimizer.zero_grad()
            (x * self.weight).sum().backward()
            self.optimizer.step()

    model = Model()
    x = ff.tensor([1.0])
    model.update(x)
    original = model.optimizer
    model.optimizer = ff.optim.SGD(model.parameters(), lr=0.2)
    model.update(x)
    assert original.step_count == model.optimizer.step_count == 1
    assert model.weight.item() == pytest.approx(1.7)
    model.optimizer.weight_decay = 0.1
    model.update(x)
    assert model.weight.item() == pytest.approx(1.7 - 0.2 * (1 + 0.17))


def test_graph_restores_buffers_on_failed_trace() -> None:
    model = ff.nn.BatchNorm1d(2)
    initial = model.state_dict()

    @ff.graph
    def invalid(x: ff.Tensor) -> object:
        model(x)
        return object()

    with pytest.raises(TypeError, match="return value"):
        invalid(ff.tensor([[1.0, 2.0], [3.0, 4.0]]))
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value, initial[name])


def test_graph_does_not_apply_partial_updates_to_a_nonleaf_buffer() -> None:
    class Model(ff.nn.Module):
        counter: ff.Tensor

    model = Model()
    model.register_buffer("counter", ff.tensor([1.0]) + 1)
    weight = ff.Parameter([2.0])
    opt = ff.optim.SGD([weight], lr=0.1)

    @ff.graph
    def step() -> None:
        model.counter = model.counter + 1
        opt.zero_grad()
        weight.sum().backward()
        opt.step()

    with pytest.raises(ValueError, match="leaf"):
        step()
    assert weight.item() == 2.0
    assert weight.grad is None
    assert model.counter.item() == 2.0
    assert opt.step_count == 0


def test_graph_rejects_conditional_optimizer_effects() -> None:
    parameter = ff.Parameter([1.0])
    opt = ff.optim.SGD([parameter], lr=0.1)
    parameter.sum().backward()

    @ff.graph
    def run(x: ff.Tensor) -> ff.Tensor:
        def branch() -> ff.Tensor:
            opt.zero_grad()
            return x

        return ff.cond(x > 0, branch, lambda: -x)

    with pytest.raises(RuntimeError, match="outside"):
        run(ff.tensor(-1.0))
    assert parameter.grad is not None
    assert parameter.grad.item() == 1.0
