from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
from tests.parity.harness import assert_close

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

type Pair = tuple[ff.Tensor, ff.Tensor]


def _check(actual: ff.Tensor, expected: torch.Tensor) -> None:
    assert_close(actual.numpy(), expected.detach().numpy())


def _check_grad(actual: ff.Tensor, expected: torch.Tensor) -> None:
    assert actual.grad is not None
    assert expected.grad is not None
    _check(actual.grad, expected.grad)


@pytest.mark.parametrize("backend", ["numpy", "ort"])
@pytest.mark.parametrize("reverse", [False, True])
def test_multistate_scan_gradients(backend: str, reverse: bool) -> None:
    rng = np.random.default_rng(108)
    data = [
        rng.normal(size=s) for s in [(2, 3), (2, 3), (2, 17, 3), (2, 17, 3), (3, 3)]
    ]
    with ff.default_device(backend):
        first, second, features, gates, weight = [
            ff.Tensor(v, requires_grad=True) for v in data
        ]

        def step(state: Pair, inputs: Pair) -> tuple[Pair, Pair]:
            h, c = state
            x, gate = inputs
            z = ff.sigmoid(gate)
            next_c = c * z + ff.tanh(x + h @ weight) * (1 - z)
            next_h = ff.tanh(next_c)
            return (next_h, next_c), (next_c, next_h + gate)

        (h, c), (cs, hs) = ff.scan(
            step,
            (first, second),
            (features, gates),
            axis=1,
            reverse=reverse,
            output_axis=0,
        )
        loss = h.mean() + c.sum() + (cs * hs).mean()
        loss.backward()
        refs = [torch.tensor(v, requires_grad=True) for v in data]
        th, tc, tx, tg, tw = refs
        history = []
        for i in reversed(range(17)) if reverse else range(17):
            z = torch.sigmoid(tg[:, i])
            tc = tc * z + torch.tanh(tx[:, i] + th @ tw) * (1 - z)
            th = torch.tanh(tc)
            history.append((tc, th + tg[:, i]))
        if reverse:
            history.reverse()
        tcs, ths = (torch.stack(seq) for seq in zip(*history, strict=True))
        expected = th.mean() + tc.sum() + (tcs * ths).mean()
        torch.autograd.backward(expected)
        for actual, ref in zip(
            (h, c, cs, hs, loss), (th, tc, tcs, ths, expected), strict=True
        ):
            _check(actual, ref)
        for actual, ref in zip(
            (first, second, features, gates, weight), refs, strict=True
        ):
            _check_grad(actual, ref)


@pytest.mark.parametrize("backend", ["numpy", "ort"])
@pytest.mark.parametrize(
    ("bound", "initial", "threshold"),
    [(0, True, 2), (4, False, 4), (12, True, 1), (3, True, 9)],
)
def test_bounded_loop_gradient(
    backend: str, bound: int, initial: bool, threshold: int
) -> None:
    with ff.default_device(backend):
        data = np.asarray([0.32, -0.57], dtype=np.float64)
        x = ff.Tensor(data, requires_grad=True)
        weight = ff.Parameter(data + 0.7)
        bias = x * 0.1

        def step(index: ff.Tensor, state: Pair) -> tuple[ff.Tensor, Pair]:
            h, c = state
            y = ff.tanh(weight * h + bias)
            return index < threshold, (y, c + y)

        a, b = ff.loop(step, (x, x), max_steps=bound, condition=ff.Tensor(initial))
        loss = (a * b).sum()
        loss.backward()
        tx = torch.tensor(data, requires_grad=True)
        tw = torch.tensor(data + 0.7, requires_grad=True)
        h = c = tx
        for _ in range(min(bound, threshold + 1) if initial else 0):
            h = torch.tanh(tw * h + tx * 0.1)
            c = c + h
        expected = (h * c).sum()
        torch.autograd.backward(expected)
        _check(loss, expected)
        _check_grad(x, tx)
        if tw.grad is None:
            assert weight.grad is not None
            np.testing.assert_array_equal(weight.grad.numpy(), 0)
        else:
            _check_grad(weight, tw)


@pytest.mark.parametrize("backend", ["numpy", "ort"])
def test_nested_control_training_thirty_steps(backend: str) -> None:
    rng = np.random.default_rng(87)
    start = rng.normal(size=(3, 3)) * 0.15
    with ff.default_device(backend):
        weight = ff.Parameter(start.copy())
        reference = torch.nn.Parameter(torch.tensor(start))
        actual_opt = ff.optim.SGD([weight], lr=0.02, momentum=0.4)
        torch_opt = torch.optim.SGD([reference], lr=0.02, momentum=0.4)

        def recurrent(state: ff.Tensor, item: ff.Tensor) -> Pair:
            hidden = state @ weight
            new = ff.cond(
                item.sum() > 0,
                lambda: ff.tanh(hidden + item),
                lambda: ff.tanh(hidden - item),
            )
            return new, new

        def refine(i: ff.Tensor, state: ff.Tensor) -> Pair:
            y = state @ weight
            return (i < 2) & (y.sum() > 0), y

        for _ in range(30):
            data = rng.normal(size=(24, 2, 3))
            state = np.zeros((2, 3), np.float64)
            last, outputs = ff.scan(recurrent, ff.Tensor(state), ff.Tensor(data))
            result = ff.loop(refine, last, max_steps=5)
            loss = (result * result).mean() + outputs.mean()
            loss.backward()
            history = []
            h = torch.tensor(state)
            for x in torch.tensor(data):
                h = torch.tanh(h @ reference + (x if x.sum() > 0 else -x))
                history.append(h)
            for j in range(5):
                h = h @ reference
                if j >= 2 or h.sum() <= 0:
                    break
            expected = (h * h).mean() + torch.stack(history).mean()
            torch.autograd.backward(expected)
            _check(loss, expected)
            _check_grad(weight, reference)
            actual_opt.step()
            torch_opt.step()
            _check(weight, reference)
            actual_opt.zero_grad()
            torch_opt.zero_grad()


@pytest.mark.parametrize("backend", ["numpy", "ort"])
def test_lstm_matches_torch_through_repeated_adam_updates(backend: str) -> None:
    rng = np.random.default_rng(1701)
    with torch.random.fork_rng():
        torch.manual_seed(234)
        reference = torch.nn.LSTM(3, 4, batch_first=True, dtype=torch.float64)
    with ff.default_device(backend):
        parameters = [
            ff.Parameter(p.detach().numpy().copy()) for p in reference.parameters()
        ]
        wi, wh, bi, bh = parameters
        actual_opt = ff.optim.Adam(parameters, lr=0.005)
        torch_opt = torch.optim.Adam(reference.parameters(), lr=0.005)

        def step(state: Pair, item: ff.Tensor) -> tuple[Pair, ff.Tensor]:
            hidden, cell = state
            gates = ff.linear(item, wi, bi) + ff.linear(hidden, wh, bh)
            i, f, g, o = gates.chunk(4, axis=-1)
            cell = ff.sigmoid(f) * cell + ff.sigmoid(i) * ff.tanh(g)
            hidden = ff.sigmoid(o) * ff.tanh(cell)
            return (hidden, cell), hidden

        start = rng.normal(size=(2, 2, 4))
        for _ in range(24):
            data = rng.normal(size=(2, 32, 3))
            x = ff.Tensor(data, requires_grad=True)
            tx = torch.tensor(data, requires_grad=True)
            h, c = ff.Tensor(start[0]), ff.Tensor(start[1])
            (last, cell), outputs = ff.scan(step, (h, c), x, axis=1)
            ty, (th, tc) = reference(
                tx, (torch.tensor(start[:1]), torch.tensor(start[1:]))
            )
            _check(outputs, ty)
            _check(last, th[0])
            _check(cell, tc[0])
            loss = (outputs * outputs).mean() + last.mean() + cell.mean()
            expected = ty.square().mean() + th.mean() + tc.mean()
            loss.backward()
            torch.autograd.backward(expected)
            _check_grad(x, tx)
            for p, other in zip(parameters, reference.parameters(), strict=True):
                _check_grad(p, other)
            actual_opt.step()
            torch_opt.step()
            for p, other in zip(parameters, reference.parameters(), strict=True):
                _check(p, other)
            actual_opt.zero_grad()
            torch_opt.zero_grad()
