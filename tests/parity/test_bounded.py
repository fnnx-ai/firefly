from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
from tests.parity.harness import assert_close

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

type State = tuple[ff.Tensor, ff.Tensor]


def _compare(
    actual: ff.Tensor,
    expected: torch.Tensor,
    pairs: list[tuple[ff.Tensor, torch.Tensor]],
) -> None:
    assert_close(actual.numpy(), expected.detach().numpy())
    actual.backward()
    torch.autograd.backward(expected)
    for x, reference in pairs:
        assert x.grad is not None
        assert reference.grad is not None
        assert_close(x.grad.numpy(), reference.grad.numpy())


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_block_update_and_truncated_append_gradients(device: str, axis: int) -> None:
    rng = np.random.default_rng(5150)
    data = [np.moveaxis(rng.normal(size=(size, 2, 4)), 0, axis) for size in (6, 4, 5)]
    with ff.default_device(device):
        x, update, block = tensors = [ff.Tensor(a, requires_grad=True) for a in data]
        cache = ff.BoundedTensor(x, ff.Tensor(3), axis=axis)
        written = cache.update(ff.Tensor(-2), update).append(block)
        loss = (written.masked() ** 2).mean() + written[-1].sum() + written[0].mean()
        refs = [torch.tensor(a, requires_grad=True) for a in data]
        tx, tu, tb = [a.movedim(axis, 0) for a in refs]
        reference = torch.cat((tx[:1], tu[:2], tb[:3]), dim=0)
        expected = reference.square().mean() + reference[-1].sum() + reference[0].mean()
        _compare(loss, expected, list(zip(tensors, refs, strict=True)))


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("control", ["loop", "scan"])
def test_recurrent_cache_gradients(device: str, control: str) -> None:
    rng = np.random.default_rng(5151)
    data = [rng.normal(size=s) for s in [(2, 24, 3), (30, 2, 3), (3, 3)]]
    with ff.default_device(device):
        storage, inputs, kernel = tensors = [
            ff.Tensor(x, requires_grad=True) for x in data
        ]
        initial = ff.BoundedTensor(storage, 2, axis=1)

        def append(state: State, item: ff.Tensor) -> tuple[State, ff.Tensor]:
            cache = ff.BoundedTensor(*state, axis=1)
            value = ff.tanh(item + cache[-1] @ kernel)
            updated = cache.append(value)
            return updated.state, updated[-1]

        def step(index: ff.Tensor, state: State) -> tuple[ff.Tensor, State]:
            new_state, _ = append(state, inputs[index])
            return new_state[1] < 24, new_state

        if control == "scan":
            final, history = ff.scan(append, initial.state, inputs)
            loss = final[0].mean() + history.mean()
        else:
            final = ff.loop(step, initial.state, max_steps=30)
            loss = final[0].mean()
        assert final[1].item() == 24
        tx, items, tw = refs = [torch.tensor(x, requires_grad=True) for x in data]
        rows = [tx[:, 0], tx[:, 1]]
        observed = []
        for item in items:
            if len(rows) < 24:
                rows.append(torch.tanh(item + rows[-1] @ tw))
            observed.append(rows[-1])
        expected = torch.stack(rows, dim=1).mean()
        if control == "scan":
            expected = expected + torch.stack(observed).mean()
        _compare(loss, expected, list(zip(tensors, refs, strict=True)))
