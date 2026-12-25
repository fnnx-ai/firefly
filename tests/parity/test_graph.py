from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
from firefly.backends import get_backend
from tests.parity.harness import (
    Tolerance,
    assert_close,
    assert_parameter_gradients,
    copy_module_state,
)
from tests.parity.test_optimizers import OPTIMIZER_CASES, OptimizerCase
from tests.test_trainer import _RecordingLogger, _RegressionModule

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

_TOLERANCE = Tolerance(atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("case", OPTIMIZER_CASES, ids=lambda c: c.name)
def test_graph_training_matches_torch_with_changing_batches_and_lr(
    device: str,
    case: OptimizerCase,
) -> None:
    torch.manual_seed(528)
    ff.manual_seed(528)
    rng = np.random.default_rng(5392)
    with ff.default_device(device):
        model = ff.nn.Sequential(ff.nn.Linear(5, 9), ff.nn.Tanh(), ff.nn.Linear(9, 3))
        reference = torch.nn.Sequential(
            torch.nn.Linear(5, 9), torch.nn.Tanh(), torch.nn.Linear(9, 3)
        )
        copy_module_state(model, reference)
        optimizer = case.firefly_factory(model.parameters())
        baseline = case.torch_factory(reference.parameters())
        calls: list[int] = []

        @ff.graph
        def step(x: ff.Tensor, y: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
            calls.append(x.shape[0])
            optimizer.zero_grad()
            logits = model(x)
            loss = ff.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            return loss, logits

        backend = get_backend(device)
        count = backend.compile_count
        history = []
        for i in range(60):
            batch = 2 if i % 6 == 5 else 8
            x = rng.standard_normal((batch, 5), dtype=np.float32)
            y = rng.integers(0, 3, size=(batch,), dtype=np.int64)
            optimizer.lr = 0.02 / (1 + 0.05 * i)
            baseline.param_groups[0]["lr"] = optimizer.lr
            loss, logits = step(ff.tensor(x), ff.tensor(y))

            baseline.zero_grad()
            pred = reference(torch.from_numpy(x))
            expected = torch.nn.functional.cross_entropy(pred, torch.from_numpy(y))
            torch.autograd.backward(expected)
            baseline.step()
            history.append((loss, expected.detach().numpy().copy()))
            assert_close(logits.numpy(), pred.detach().numpy(), tolerance=_TOLERANCE)
            assert_close(loss.numpy(), history[-1][1], tolerance=_TOLERANCE)
            assert_parameter_gradients(model, reference, tolerance=_TOLERANCE)
            for name, value in model.state_dict().items():
                assert_close(
                    value, reference.state_dict()[name].numpy(), tolerance=_TOLERANCE
                )
            assert optimizer.step_count == i + 1
        assert calls == [8, 2]
        assert backend.compile_count - count == 2
        for loss, expected_loss in history:
            assert_close(loss.numpy(), expected_loss, tolerance=_TOLERANCE)


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_replays_sgd_with_changing_layer_scale(device: str) -> None:
    class Scale(ff.nn.Module):
        weight: ff.Parameter
        scale: float

        def __init__(self) -> None:
            super().__init__()
            self.weight = ff.Parameter([1.0])
            self.scale = 2.0

        def forward(self, x: ff.Tensor) -> ff.Tensor:
            return x * self.scale * self.weight

    with ff.default_device(device):
        model = Scale()
        optimizer = ff.optim.SGD(model.parameters(), lr=0.01)
        reference = torch.nn.Parameter(torch.ones(1))
        baseline = torch.optim.SGD([reference], lr=0.01)
        traces: list[float] = []

        @ff.graph
        def step(x: ff.Tensor) -> ff.Tensor:
            traces.append(model.scale)
            optimizer.zero_grad()
            y: ff.Tensor = model(x)
            loss = (y * y).sum()
            loss.backward()
            optimizer.step()
            return loss

        for scale in (2.0, 2.0, 5.0, 5.0, 2.0):
            model.scale = scale
            actual = step(ff.tensor([1.0]))
            baseline.zero_grad()
            expected = (reference * scale).square().sum()
            torch.autograd.backward(expected)
            baseline.step()
            assert_close(actual.numpy(), expected.detach().numpy())
            assert_close(model.weight.numpy(), reference.detach().numpy())
            assert model.weight.grad is not None
            assert reference.grad is not None
            assert_close(model.weight.grad.numpy(), reference.grad.numpy())
        assert traces == [2.0, 5.0]


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_trainer_graph_logs_each_shuffled_batch_before_the_update(device: str) -> None:
    ff.manual_seed(508)
    torch.manual_seed(508)
    rng = np.random.default_rng(998)
    data = (rng.standard_normal((23, 2)), rng.standard_normal((23, 1)))
    batches = ff.data.DataLoader(data, batch_size=5, shuffle=True, seed=804)
    replay = ff.data.DataLoader(data, batch_size=5, shuffle=True, seed=804)
    logger = _RecordingLogger()
    trainer = ff.Trainer(max_epochs=6, graph=True, logger=logger)
    with ff.default_device(device):
        model = _RegressionModule()
    reference = torch.nn.Linear(2, 1, dtype=torch.float64)
    copy_module_state(model.projection, reference)
    baseline = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.5)

    trainer.fit(model, batches)

    losses: list[float] = []
    means: list[float] = []
    for _ in range(trainer.max_epochs):
        for batch in replay:
            assert isinstance(batch, tuple)
            features, targets = batch
            baseline.param_groups[0]["lr"] = 0.1 * 0.5 ** len(losses)
            baseline.zero_grad()
            y = reference(torch.from_numpy(features))
            loss = torch.nn.functional.mse_loss(y, torch.from_numpy(targets))
            means.append(y.mean().item())
            losses.append(loss.item())
            torch.autograd.backward(loss)
            baseline.step()
    assert trainer.global_step == len(losses) == 30
    assert model.training_modes == [True, True]
    for key, values in (("loss", losses), ("mean_prediction", means)):
        logged = [v for name, v, _ in logger.dynamics if name == key]
        assert_close(logged, values)
    assert_parameter_gradients(model.projection, reference)
    for name, value in model.projection.state_dict().items():
        assert_close(value, reference.state_dict()[name].numpy())


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_accumulates_input_gradients_and_rebinds_new_leaves(device: str) -> None:
    @ff.graph
    def backward(x: ff.Tensor) -> None:
        (x * x).sum().backward()

    with ff.default_device(device):
        for factor in (1, 3):
            values = np.asarray([1.0, -3.0, 2.5], dtype=np.float32) * factor
            x = ff.tensor(values, requires_grad=True)
            ref = torch.tensor(values, requires_grad=True)
            for _ in range(5):
                backward(x)
                torch.autograd.backward(ref.square().sum())
                assert x.grad is not None
                assert ref.grad is not None
                assert_close(x.grad.numpy(), ref.grad.numpy())


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("reset", [True, False, None])
def test_graph_preserves_unused_gradients_and_momentum(
    device: str, reset: bool | None
) -> None:
    with ff.default_device(device):
        a = ff.Parameter([1.0])
        b = ff.Parameter([-2.0])
        params = (a, b)
        reference = tuple(torch.nn.Parameter(torch.tensor([v])) for v in (1.0, -2.0))
        opt = ff.optim.SGD(params, lr=0.1, momentum=0.9)
        baseline = torch.optim.SGD(reference, lr=0.1, momentum=0.9)

        @ff.graph
        def step(x: ff.Tensor, index: int) -> None:
            if reset is not None:
                opt.zero_grad(set_to_none=reset)
            (x * params[index]).sum().backward()
            opt.step()

        for i in range(10):
            index = i % 2
            x = np.asarray([i * 0.1 + 1], dtype=np.float32)
            step(ff.tensor(x), index)
            if reset is not None:
                baseline.zero_grad(set_to_none=reset)
            torch.autograd.backward((torch.from_numpy(x) * reference[index]).sum())
            baseline.step()
            for param, ref in zip(params, reference, strict=True):
                assert_close(param.numpy(), ref.detach().numpy())
                if ref.grad is None:
                    assert param.grad is None
                else:
                    assert param.grad is not None
                    assert_close(param.grad.numpy(), ref.grad.numpy())


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_rebinds_upstream_gradients(device: str) -> None:
    traces: list[int] = []

    @ff.graph
    def backward(x: ff.Tensor, upstream: ff.Tensor) -> None:
        traces.append(1)
        ff.tanh(x).backward(upstream * 2)

    with ff.default_device(device):
        x = ff.tensor([0.3, -1.5], requires_grad=True)
        reference = torch.tensor(x.numpy(), requires_grad=True)
        for values in ([1.0, -2.0], [-4.3, 0.5], [0.0, 1.0]):
            backward(x, ff.tensor(values))
            torch.autograd.backward(reference.tanh(), torch.tensor(values) * 2)
            assert x.grad is not None
            assert reference.grad is not None
            assert_close(x.grad.numpy(), reference.grad.numpy())
        assert traces == [1]
        with pytest.raises(ValueError, match="shape"):
            backward(x, ff.tensor([1.0]))
        with pytest.raises(TypeError, match="dtype"):
            backward(x, ff.tensor([1.0, 2.0], dtype=ff.float64))


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_embedding_tracks_live_padding_row_without_gradients(device: str) -> None:
    torch.manual_seed(931)
    with ff.default_device(device):
        model = ff.nn.Embedding(5, 3, padding_idx=0)
        reference = torch.nn.Embedding(5, 3, padding_idx=0)
        with torch.no_grad():
            reference.weight[0].fill_(1.5)
        copy_module_state(model, reference)
        opt = ff.optim.SGD(model.parameters(), lr=0.1, weight_decay=0.2)
        baseline = torch.optim.SGD(reference.parameters(), lr=0.1, weight_decay=0.2)

        @ff.graph
        def step(tokens: ff.Tensor) -> ff.Tensor:
            opt.zero_grad()
            y: ff.Tensor = model(tokens)
            y.sum().backward()
            opt.step()
            return y

        for i in range(5):
            indices = np.asarray([0, i, 2, i], dtype=np.int64)
            output = step(ff.tensor(indices))
            baseline.zero_grad()
            expected = reference(torch.from_numpy(indices))
            torch.autograd.backward(expected.sum())
            baseline.step()
            assert_close(output.numpy(), expected.detach().numpy())
            assert_parameter_gradients(model, reference)
            assert_close(model.weight.numpy(), reference.weight.detach().numpy())


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_control_flow_and_batchnorm_state(device: str) -> None:
    torch.manual_seed(88)
    ff.manual_seed(88)
    rng = np.random.default_rng(1023)
    with ff.default_device(device):
        layer = ff.nn.BatchNorm1d(3, momentum=None)
        reference = torch.nn.BatchNorm1d(3, momentum=None)
        opt = ff.optim.SGD(layer.parameters(), lr=0.01, momentum=0.5)
        ref_opt = torch.optim.SGD(reference.parameters(), lr=0.01, momentum=0.5)
        traces: list[int] = []

        @ff.graph
        def train(x: ff.Tensor) -> ff.Tensor:
            traces.append(1)
            opt.zero_grad()

            def cell(state: ff.Tensor, item: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
                value = ff.cond(item[0, 0] > 0, lambda: layer(item), lambda: item)
                new = ff.tanh(0.25 * state + value)
                return new, new

            initial = ff.constant_of_shape([4, 3])
            last, outputs = ff.scan(cell, initial, x)
            loss = (outputs * outputs).mean() + last.mean()
            loss.backward()
            opt.step()
            return outputs

        for _ in range(16):
            data = rng.standard_normal((5, 4, 3), dtype=np.float32)
            data[-1, 0, 0] = 1.0
            x = ff.tensor(data, requires_grad=True)
            output = train(x)
            ref_opt.zero_grad()
            tx = torch.tensor(data, requires_grad=True)
            state = torch.zeros(4, 3)
            history = []
            for item in tx:
                v = reference(item) if item[0, 0] > 0 else item
                state = torch.tanh(0.25 * state + v)
                history.append(state)
            seq = torch.stack(history)
            torch.autograd.backward(seq.square().mean() + state.mean())
            ref_opt.step()
            assert_close(output.numpy(), seq.detach().numpy(), tolerance=_TOLERANCE)
            assert x.grad is not None
            assert tx.grad is not None
            assert_close(x.grad.numpy(), tx.grad.numpy(), tolerance=_TOLERANCE)
            assert_parameter_gradients(layer, reference, tolerance=_TOLERANCE)
            for name, value in layer.state_dict().items():
                assert_close(
                    value, reference.state_dict()[name].numpy(), tolerance=_TOLERANCE
                )
        assert traces == [1]


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_replays_dropout_loop_with_changing_trip_counts(device: str) -> None:
    ff.manual_seed(71)
    calls: list[int] = []

    @ff.graph
    def run(x: ff.Tensor, stop: ff.Tensor) -> ff.Tensor:
        calls.append(1)

        def body(i: ff.Tensor, state: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
            return i + 1 < stop, ff.dropout(ff.tanh(state * 0.8), 0.25)

        y = ff.loop(body, x, max_steps=5, condition=stop > 0)
        (y * y).sum().backward()
        return y

    with ff.default_device(device):
        data = np.linspace(-1, 1, 6, dtype=np.float32)
        for offset, steps in enumerate((0, 3, 1, 5, 0, 5)):
            x = ff.tensor(data, requires_grad=True)
            output = run(x, ff.tensor(np.int64(steps)))
            masks = np.random.default_rng(71 + offset).random((5, 6)) >= 0.25
            start = torch.tensor(data, requires_grad=True)
            state = start
            for mask in masks[:steps]:
                state = torch.tanh(state * 0.8) * torch.from_numpy(mask) / 0.75
            torch.autograd.backward(state.square().sum())
            assert_close(output.numpy(), state.detach().numpy())
            assert x.grad is not None
            assert start.grad is not None
            assert_close(x.grad.numpy(), start.grad.numpy())
        assert calls == [1]


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_dropout_loss_and_gradients_share_each_draw(device: str) -> None:
    ff.manual_seed(149)
    data = np.linspace(-1, 1, 32, dtype=np.float32)
    with ff.default_device(device):

        @ff.graph
        def step(x: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
            y, mask = ff.dropout(x, 0.3, return_mask=True)
            loss = (y * y).sum()
            loss.backward()
            return loss, mask

        for i in range(20):
            x = ff.tensor(data, requires_grad=True)
            loss, mask = step(x)
            expected_mask = np.random.default_rng(149 + i).random(data.shape) >= 0.3
            ref = torch.tensor(data, requires_grad=True)
            expected = (ref * torch.from_numpy(expected_mask) / 0.7).square().sum()
            torch.autograd.backward(expected)
            assert_close(mask.numpy(), expected_mask)
            assert_close(loss.numpy(), expected.detach().numpy())
            assert x.grad is not None
            assert ref.grad is not None
            assert_close(x.grad.numpy(), ref.grad.numpy())


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_graph_resumes_adam_and_dropout_from_checkpoint(
    device: str, tmp_path: Path
) -> None:
    ff.manual_seed(38)
    torch.manual_seed(38)
    rng = np.random.default_rng(814)
    batches = [rng.standard_normal((6, 4), dtype=np.float32) for _ in range(12)]
    path = tmp_path / "resume.ffckpt"
    with ff.default_device(device):
        model = ff.nn.Linear(4, 3)
        reference = torch.nn.Linear(4, 3)
        copy_module_state(model, reference)
        opt = ff.optim.Adam(model.parameters(), lr=0.005)
        baseline = torch.optim.Adam(reference.parameters(), lr=0.005)

        @ff.graph
        def step(x: ff.Tensor) -> ff.Tensor:
            opt.zero_grad()
            y = ff.dropout(model(x), 0.25)
            loss = (y * y).mean()
            loss.backward()
            opt.step()
            return loss

        history = []
        for i, batch in enumerate(batches):
            loss = step(ff.tensor(batch))
            baseline.zero_grad()
            logits = reference(torch.from_numpy(batch))
            mask = np.random.default_rng(38 + i).random(logits.shape) >= 0.25
            expected = (logits * torch.from_numpy(mask) / 0.75).square().mean()
            torch.autograd.backward(expected)
            baseline.step()
            assert_close(loss.numpy(), expected.detach().numpy(), tolerance=_TOLERANCE)
            assert_parameter_gradients(model, reference, tolerance=_TOLERANCE)
            state = model.state_dict()
            for name, value in state.items():
                assert_close(
                    value, reference.state_dict()[name].numpy(), tolerance=_TOLERANCE
                )
            history.append((loss.numpy(), state))
            if i == 4:
                ff.save_checkpoint(model, opt, path)

        ff.load_checkpoint(model, opt, path)
        assert opt.step_count == 5
        for batch, (expected_loss, state) in zip(batches[5:], history[5:], strict=True):
            np.testing.assert_array_equal(step(ff.tensor(batch)).numpy(), expected_loss)
            for name, value in model.state_dict().items():
                np.testing.assert_array_equal(value, state[name])
        assert opt.step_count == len(batches)
