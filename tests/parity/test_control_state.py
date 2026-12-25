from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

type Pair = tuple[ff.Tensor, ff.Tensor]


def _check(actual: ff.Tensor | None, expected: torch.Tensor | None) -> None:
    assert actual is not None
    assert expected is not None
    np.testing.assert_allclose(
        actual.numpy(), expected.detach().numpy(), atol=8e-6, rtol=2e-5
    )


@pytest.mark.parametrize("backend", ["numpy", "ort"])
@pytest.mark.parametrize("momentum", [0.2, None, 0.0])
def test_conditional_batch_norm_training(backend: str, momentum: float | None) -> None:
    rng = np.random.default_rng(1284)
    with ff.default_device(backend):
        layer = ff.nn.BatchNorm1d(3, momentum=momentum)
        ref = torch.nn.BatchNorm1d(3, momentum=momentum)
        opt = ff.optim.SGD(layer.parameters(), lr=0.01, momentum=0.3)
        reference_opt = torch.optim.SGD(ref.parameters(), lr=0.01, momentum=0.3)

        def step(state: ff.Tensor, x: ff.Tensor) -> Pair:
            normalized = ff.cond(x[0, 0] > 0, lambda: layer(x), lambda: x)
            updated = ff.tanh(0.25 * state + normalized)
            return updated, updated

        for _ in range(12):
            data = rng.standard_normal((13, 6, 3)).astype(np.float32)
            x = ff.Tensor(data, requires_grad=True)
            initial = ff.Tensor(np.zeros((6, 3), dtype=np.float32))
            last, outputs = ff.scan(step, initial, x)
            loss = (outputs * outputs).mean() + last.mean()
            loss.backward()

            tx = torch.tensor(data, requires_grad=True)
            hidden = torch.zeros(6, 3)
            history = []
            for item in tx:
                result = ref(item) if item[0, 0] > 0 else item
                hidden = torch.tanh(0.25 * hidden + result)
                history.append(hidden)
            expected = torch.stack(history)
            torch.autograd.backward(expected.square().mean() + hidden.mean())

            _check(outputs, expected)
            _check(last, hidden)
            _check(x.grad, tx.grad)
            assert layer.weight is not None
            assert layer.bias is not None
            _check(layer.weight.grad, ref.weight.grad)
            _check(layer.bias.grad, ref.bias.grad)
            opt.step()
            reference_opt.step()
            _check(layer.weight, ref.weight)
            _check(layer.running_mean, ref.running_mean)
            _check(layer.running_var, ref.running_var)
            _check(layer.num_batches_tracked, ref.num_batches_tracked)
            opt.zero_grad()
            reference_opt.zero_grad()

        layer.eval()
        ref.eval()
        _check(layer(x[0]), ref(tx[0]))


@pytest.mark.parametrize("backend", ["numpy", "ort"])
def test_scanned_loop_dropout_and_batch_norm(backend: str) -> None:
    data = np.random.default_rng(83).standard_normal((9, 8, 3)).astype(np.float32)
    with ff.default_device(backend):
        layer = ff.nn.BatchNorm1d(3)
        x = ff.Tensor(data, requires_grad=True)

        def refine(i: ff.Tensor, value: ff.Tensor) -> Pair:
            return i < 1, ff.dropout(layer(value), 0.25, seed=327)

        def step(state: ff.Tensor, item: ff.Tensor) -> Pair:
            updated = ff.loop(refine, item, max_steps=5)
            return state + updated, updated

        last, outputs = ff.scan(step, ff.Tensor(np.zeros_like(data[0])), x)
        loss = (last * last).mean()
        loss.backward()
        tx = torch.tensor(data, requires_grad=True)
        reference = torch.nn.BatchNorm1d(3)
        masks = np.random.default_rng(327).random((9, 5, 8, 3)) >= 0.25
        history = []
        for item, draws in zip(tx, masks, strict=True):
            for draw in draws[:2]:
                item = reference(item) * torch.tensor(draw) * (1.0 / 0.75)
            history.append(item)
        expected = torch.stack(history)
        torch.autograd.backward(expected.sum(dim=0).square().mean())
        _check(outputs, expected)
        _check(last, expected.sum(dim=0))
        _check(layer.running_mean, reference.running_mean)
        _check(layer.running_var, reference.running_var)
        _check(layer.num_batches_tracked, reference.num_batches_tracked)
        _check(x.grad, tx.grad)
        assert layer.weight is not None
        assert layer.bias is not None
        _check(layer.weight.grad, reference.weight.grad)
        _check(layer.bias.grad, reference.bias.grad)
