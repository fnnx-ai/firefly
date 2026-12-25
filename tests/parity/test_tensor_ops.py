from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
from tests.parity.harness import assert_close

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")


@pytest.fixture(params=["numpy", "ort:cpu"], autouse=True)
def device(request: pytest.FixtureRequest) -> Iterator[None]:
    with ff.default_device(request.param):
        yield


def _check_gradients(
    actual: ff.Tensor,
    reference: torch.Tensor,
    tensors: list[ff.Tensor],
    torch_tensors: list[torch.Tensor],
) -> None:
    assert_close(actual.numpy(), reference.detach().numpy())
    upstream = np.random.default_rng(42).standard_normal(actual.shape)
    actual.backward(upstream)
    torch.autograd.backward(reference, torch.from_numpy(upstream))
    for ours, expected in zip(tensors, torch_tensors, strict=True):
        assert ours.grad is not None
        assert expected.grad is not None
        assert_close(ours.grad.numpy(), expected.grad.numpy())


@pytest.mark.parametrize(
    ("equation", "shapes"),
    [
        ("ij,jk->ik", ((2, 3), (3, 5))),
        ("i,i->", ((4,), (4,))),
        ("ij, jk, kl -> li", ((2, 3), (3, 4), (4, 5))),
        ("bhqd,bhkd->bhqk", ((2, 4, 3, 5), (2, 4, 6, 5))),
        ("...ij,...jk->...ik", ((1, 3, 4), (2, 4, 5))),
        ("...ij,...j", ((2, 3, 4), (2, 4))),
        ("...ij,...jk->ik", ((2, 3, 4), (2, 4, 5))),
        ("ij,j->j", ((3, 4), (1,))),
        ("bij,bkj->bki", ((3, 4, 1), (3, 2, 5))),
        ("iij,j->i", ((3, 3, 2), (2,))),
        ("ii->", ((3, 3),)),
        ("ij->", ((2, 4),)),
        ("ijk->ki", ((2, 4, 3),)),
        ("i,j", ((3,), (5,))),
    ],
)
def test_einsum_forward_and_backward(
    equation: str, shapes: tuple[tuple[int, ...], ...]
) -> None:
    rng = np.random.default_rng(111)
    data = [rng.normal(size=s) for s in shapes]
    tensors = [ff.tensor(x, requires_grad=True) for x in data]
    expected = [torch.tensor(x, requires_grad=True) for x in data]
    result = ff.einsum(equation, *tensors)
    assert [node.op_type for node in result.graph.nodes] == ["Einsum"]
    _check_gradients(result, torch.einsum(equation, *expected), tensors, expected)


def test_advanced_tensor_indices_broadcast_and_accumulate() -> None:
    data = np.random.default_rng(112).normal(size=(3, 4, 5, 6))
    x = ff.tensor(data, requires_grad=True)
    ref = torch.tensor(data, requires_grad=True)
    rows = np.array([[-1], [1]], dtype=np.int32)
    cols = np.array([2, 1, 2], dtype=np.int64)
    i, j = ff.tensor(rows), ff.tensor(cols)
    selected = x[:, i, j, None, ::2]
    reference = ref[:, torch.tensor(rows), torch.tensor(cols), None, ::2]
    _check_gradients(selected, reference, [x], [ref])
    assert_close(x[i, :, j].numpy(), ref[rows, :, cols].detach().numpy())
    assert_close(x[..., [3, 0]].numpy(), ref[..., [3, 0]].detach().numpy())


def test_composed_tensor_utilities() -> None:
    data = np.random.default_rng(113).normal(size=(4, 6))
    x = ff.tensor(data, requires_grad=True)
    ref = torch.tensor(data, requires_grad=True)
    actual = ff.stack(x.chunk(3, -1), -1).repeat_interleave([1, 0, 3], -1)
    expected = torch.stack(ref.chunk(3, -1), -1).repeat_interleave(
        torch.tensor([1, 0, 3]), -1
    )
    a, b = ff.broadcast_tensors(actual, ff.arange(4, dtype=ff.float64))
    y = a.tril(1).masked_fill(b == 2, -0.5)
    target = expected.tril(1).masked_fill(torch.arange(4) == 2, -0.5)
    _check_gradients(y, target, [x], [ref])


@pytest.mark.parametrize("reduction", ["sum", "mean", "max", "min", "prod"])
def test_segments_unsorted_repeats_empty_and_ties(reduction: str) -> None:
    data = np.asarray([[3.0, -2, 3, 0, 0], [1, -3, 1, -3, 4]], dtype=np.float64)
    ids = np.asarray([2, 0, 2, 0, 1], dtype=np.int32)
    x = ff.tensor(data, requires_grad=True)
    ref = torch.tensor(data, requires_grad=True)
    mode = {"max": "amax", "min": "amin"}.get(reduction, reduction)
    identity = {"max": -np.inf, "min": np.inf, "prod": 1.0}.get(reduction, 0.0)
    target = torch.full((2, 4), identity, dtype=ref.dtype).scatter_reduce(
        1, torch.tensor(ids).long().expand_as(ref), ref, mode, include_self=False
    )
    actual = ff.segment_reduce(x, ff.tensor(ids), 4, reduction, axis=-1)
    _check_gradients(actual, target, [x], [ref])


def test_recurrent_graph_message_passing() -> None:
    rng = np.random.default_rng(132)
    data = [rng.normal(size=s) * 0.2 for s in [(6, 4), (24, 6, 4), (4, 4)]]
    ids = rng.integers(0, 6, size=(2, 14))
    start, features, weight = tensors = [ff.tensor(x, requires_grad=True) for x in data]
    edges = ff.tensor(ids)

    def step(state: ff.Tensor, signal: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
        messages = ff.einsum("ni,ij->nj", state[edges[0]], weight)
        incoming = ff.segment_reduce(messages, edges[1], 6, "mean")
        updated = ff.tanh(incoming + signal)
        return updated, updated

    final, history = ff.scan(step, start, features)
    state, signals, kernel = refs = [torch.tensor(x, requires_grad=True) for x in data]
    source, dest = torch.from_numpy(ids)
    rows = []
    for signal in signals:
        messages = state[source] @ kernel
        incoming = torch.zeros_like(state).scatter_reduce(
            0, dest[:, None].expand_as(messages), messages, "mean", include_self=False
        )
        state = (incoming + signal).tanh()
        rows.append(state)
    _check_gradients(history + final, torch.stack(rows) + state, tensors, refs)


def _torch_moe(
    tokens: torch.Tensor,
    logits: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    gates, routes = logits.softmax(-1).topk(2)
    output = tokens.new_zeros((tokens.shape[0], down.shape[-1]))
    for expert in range(up.shape[0]):
        rows, choices = (routes == expert).nonzero()[:capacity].unbind(1)
        hidden = torch.tanh(tokens[rows] @ up[expert])
        weighted = (hidden @ down[expert]) * gates[rows, choices, None]
        output = output.index_add(0, rows, weighted)
    return output


def test_sparse_moe_thirty_training_steps() -> None:
    rng = np.random.default_rng(114)
    weights = [
        rng.normal(0, 0.4, size=shape) for shape in ((4, 5), (5, 4, 6), (5, 6, 2))
    ]
    router, up, down = parameters = [ff.Parameter(x) for x in weights]
    refs = [torch.nn.Parameter(torch.tensor(x)) for x in weights]
    optimizer = ff.optim.SGD(parameters, lr=0.1, momentum=0.7)
    reference_optimizer = torch.optim.SGD(refs, lr=0.1, momentum=0.7)

    def experts(x: ff.Tensor) -> ff.Tensor:
        assert x.shape == (5, 4, 4)
        return ff.tanh(ff.einsum("eti,eih->eth", x, up)) @ down

    for _ in range(30):
        inputs = rng.normal(size=(11, 4))
        target = inputs[:, :2]
        tokens = ff.tensor(inputs)
        reference = torch.tensor(inputs)
        actual = ff.sparse_moe(tokens, tokens @ router, experts, capacity=4, top_k=2)
        expected = _torch_moe(reference, reference @ refs[0], refs[1], refs[2], 4)
        assert_close(actual.numpy(), expected.detach().numpy())
        loss = ff.mse_loss(actual, target)
        ref_loss = torch.nn.functional.mse_loss(expected, torch.tensor(target))
        loss.backward()
        torch.autograd.backward(ref_loss)
        for weight, ref in zip(parameters, refs, strict=True):
            assert weight.grad is not None
            assert ref.grad is not None
            assert_close(weight.grad.numpy(), ref.grad.numpy())
        optimizer.step()
        reference_optimizer.step()
        optimizer.zero_grad()
        reference_optimizer.zero_grad()
        for weight, ref in zip(parameters, refs, strict=True):
            assert_close(weight.numpy(), ref.detach().numpy())


def test_slice_backward_pads_contiguous_regions() -> None:
    data = np.random.default_rng(116).standard_normal((2, 6, 8))
    x = ff.tensor(data, requires_grad=True)
    ref = torch.tensor(data, requires_grad=True)
    part = ff.slice(x, [-7, 1], [-2, 30], axes=[-1, 1])
    _check_gradients(part, ref[:, 1:30, -7:-2], [x], [ref])
    assert x.grad is not None
    assert [node.op_type for node in x.grad.graph.nodes] == ["Pad"]


@pytest.mark.parametrize("keepdims", [False, True])
def test_mean_gradients_with_changing_axes(keepdims: bool) -> None:
    data = np.random.default_rng(515).standard_normal((2, 3, 4))
    for axes in [(0, 1), (0, -1), (1,), (0, 1, 2)]:
        x = ff.tensor(data, requires_grad=True)
        ref = torch.tensor(data, requires_grad=True)
        _check_gradients(
            x.mean(axes, keepdims=keepdims),
            ref.mean(dim=axes, keepdim=keepdims),
            [x],
            [ref],
        )


def test_mean_backward_empty_batch() -> None:
    data = np.empty((0, 3), dtype=np.float32)
    x = ff.tensor(data, requires_grad=True)
    ref = torch.tensor(data, requires_grad=True)
    _check_gradients(x.mean(1), ref.mean(1), [x], [ref])
