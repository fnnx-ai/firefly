from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
import onnx
from firefly.backends import NumpyBackend
from firefly.ir import Graph, build_backward_graph
from tests.parity.harness import assert_close

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

type Pair = tuple[ff.Tensor, ff.Tensor]


@pytest.mark.parametrize("backend", ["numpy", "ort"])
@pytest.mark.parametrize("limit", [0, 1, 3, 5])
def test_reverse_loop_bound_is_forward_iteration_count(
    backend: str, limit: int
) -> None:
    values = np.asarray([0.5, 0.9, 0.2, 0.8, 0.7], dtype=np.float64)
    with ff.default_device(backend):
        x = ff.Tensor(values, requires_grad=True)
        stop = ff.Tensor(np.int64(limit))
        initial = ff.Tensor(0.7, dtype=ff.float64, requires_grad=True)

        def step(index: ff.Tensor, state: ff.Tensor) -> Pair:
            return index + 1 < stop, ff.tanh(state * x[index])

        final = ff.loop(step, initial, max_steps=4096, condition=stop > 0)
        loss = final * final
        loss.backward()
        tx = torch.tensor(values, requires_grad=True)
        start = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
        result = start
        for i in range(limit):
            result = torch.tanh(result * tx[i])
        torch.autograd.backward(result.square())
        assert initial.grad is not None
        assert x.grad is not None
        assert start.grad is not None
        assert_close(initial.grad.numpy(), start.grad.numpy())
        expected = np.zeros_like(values) if tx.grad is None else tx.grad.numpy()
        assert_close(x.grad.numpy(), expected)

        graph = build_backward_graph(loss.graph, (x.value,))
        forward, reverse = [node for node in graph.nodes if node.op_type == "Loop"]
        count = forward.outputs[1]
        assert reverse.inputs[0] == count
        assert not any(node.op_type == "Scan" for node in graph.walk_nodes())
        assert all(item.data.size < 4096 for item in graph.initializers)
        assert len(tuple(graph.walk_nodes())) < 64
        onnx.checker.check_model(ff.onnx.to_model_proto(graph), full_check=True)
        recorded = NumpyBackend().compile(replace(graph, outputs=(count,)))
        feeds = {x.name: values, stop.name: stop.numpy(), initial.name: initial.numpy()}
        assert recorded.run(feeds)[0].item() == limit


@pytest.mark.parametrize("backend", ["numpy", "ort"])
def test_nested_loop_gradients_use_original_iteration_indices(backend: str) -> None:
    rng = np.random.default_rng(998)
    data = rng.standard_normal((3, 4))
    weights = rng.standard_normal(4)
    with ff.default_device(backend):
        x = ff.Tensor(data, requires_grad=True)
        weight = ff.Parameter(weights)

        def outer(i: ff.Tensor, state: Pair) -> tuple[ff.Tensor, Pair]:
            hidden, counter = state

            def inner(j: ff.Tensor, current: ff.Tensor) -> Pair:
                updated = ff.cond(
                    j == 0,
                    lambda: current * weight + x[i],
                    lambda: current + weight,
                )
                return j < i, ff.tanh(updated)

            refined = ff.loop(inner, hidden, max_steps=8)
            return counter < 2, (refined + 0.5 * weight, counter + 1)

        initial: Pair = (weight, ff.Tensor(0))
        last, total = ff.loop(outer, initial, max_steps=20)
        assert total.item() == 3
        last.sum().backward()
        tx = torch.tensor(data, requires_grad=True)
        tw = torch.tensor(weights, requires_grad=True)
        reference = tw
        for i in range(3):
            reference = torch.tanh(reference * tw + tx[i])
            for _ in range(i):
                reference = torch.tanh(reference + tw)
            reference = reference + 0.5 * tw
        torch.autograd.backward(reference.sum())
        assert x.grad is not None
        assert weight.grad is not None
        assert tx.grad is not None
        assert tw.grad is not None
        assert_close(last.numpy(), reference.detach().numpy())
        assert_close(x.grad.numpy(), tx.grad.numpy())
        assert_close(weight.grad.numpy(), tw.grad.numpy())


@pytest.mark.parametrize("backend", ["numpy", "ort"])
def test_shared_weight_captured_and_forwarded_as_state(backend: str) -> None:
    weights = np.array([0.5, -0.3, 0.7], dtype=np.float64)
    with ff.default_device(backend):
        w = ff.Parameter(weights)

        def step(i: ff.Tensor, state: Pair) -> tuple[ff.Tensor, Pair]:
            current, shared = state
            return i < 4, (current * shared + w, shared)

        initial: Pair = (w, w)
        last, shared = ff.loop(step, initial, max_steps=256)
        (last + shared).sum().backward()
        tw = torch.tensor(weights, requires_grad=True)
        ref = tw
        for _ in range(5):
            ref = ref * tw + tw
        torch.autograd.backward((ref + tw).sum())
        assert w.grad is not None
        assert tw.grad is not None
        assert_close(w.grad.numpy(), tw.grad.numpy())
        forward = next(node for node in w.grad.graph.nodes if node.op_type == "Loop")
        body = forward.attributes["body"]
        assert isinstance(body, Graph)
        assert sum(op.op_type == "ScatterND" for op in body.nodes) == 1
