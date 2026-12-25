import numpy as np
import pytest

import firefly as ff
from firefly.backends import get_backend
from firefly.ir import Graph, GraphValidationError, Node, Value

type Pair = tuple[ff.Tensor, ff.Tensor]


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_cond_only_executes_selected_branch_and_uses_zero_for_unused_weights(
    device: str,
) -> None:
    with ff.default_device(device):
        data = ff.Tensor(np.array([1.0, 2.0], np.float32), requires_grad=True)
        weight = ff.Parameter([2.0, 3.0])
        unused = ff.Parameter([4.0, 5.0])
        invalid = ff.Tensor(np.asarray([12, 13], dtype=np.int64))
        a, b = ff.cond(
            data.sum() > 0,
            lambda: (data * weight, data),
            lambda: (unused[invalid], unused),
        )
        np.testing.assert_array_equal(a.numpy(), [2, 6])
        (a + b).sum().backward()
        assert data.grad is not None
        assert weight.grad is not None
        assert unused.grad is not None
        np.testing.assert_array_equal(data.grad.numpy(), [3, 4])
        np.testing.assert_array_equal(weight.grad.numpy(), [1, 2])
        np.testing.assert_array_equal(unused.grad.numpy(), [0, 0])


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_branch_cache_includes_captures_and_body_constants(device: str) -> None:
    with ff.default_device(device):
        ff.clear_cache()
        before = get_backend(device).compile_count

        def choose(value: float, add: float) -> float:
            x = ff.Tensor(value)
            y = ff.Tensor(9.0)
            return float(ff.cond(x > 0, lambda: x + add, lambda: y - x).item())

        assert choose(2.0, 3.0) == 5.0
        assert choose(-1.0, 3.0) == 10.0
        assert get_backend(device).compile_count == before + 1
        assert choose(2.0, 4.0) == 6.0
        assert get_backend(device).compile_count == before + 2


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_nested_scan_compact_and_differentiable(device: str) -> None:
    calls = 0

    def inner(h: ff.Tensor, x: ff.Tensor) -> Pair:
        nonlocal calls
        calls += 1
        return h + x, h

    def outer(h: ff.Tensor, row: ff.Tensor) -> Pair:
        last, outputs = ff.scan(inner, h, row)
        return last, outputs

    with ff.default_device(device):
        data = np.arange(128, dtype=np.float32).reshape(8, 16)
        x = ff.Tensor(data, requires_grad=True)
        state = ff.Tensor(0.0, requires_grad=True)
        last, history = ff.scan(outer, state, x)
        assert [node.op_type for node in last.graph.walk_nodes()].count("Scan") == 2
        assert last.item() == data.sum()
        np.testing.assert_array_equal(
            history.numpy().ravel(), data.cumsum() - data.ravel()
        )
        (last + history.sum()).backward()
        assert x.grad is not None
        assert state.grad is not None
        np.testing.assert_array_equal(x.grad.numpy().ravel(), np.arange(128, 0, -1))
        assert state.grad.item() == 129
        assert calls == 1


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_mixed_state_preserves_integer_counter(device: str) -> None:
    def step(state: Pair, item: ff.Tensor) -> tuple[Pair, ff.Tensor]:
        total, count = state
        return (total + item, count + 1), total

    with ff.default_device(device):
        x = ff.Tensor([2.0, 3.0, 5.0], requires_grad=True)
        (total, count), outputs = ff.scan(step, (ff.Tensor(0.0), ff.Tensor(0)), x)
        assert count.item() == 3
        assert count.dtype == ff.int64
        assert not count.requires_grad
        assert total.item() == 10
        np.testing.assert_array_equal(outputs.numpy(), [0.0, 2.0, 5.0])
        outputs.sum().backward()
        assert x.grad is not None
        np.testing.assert_array_equal(x.grad.numpy(), [2.0, 1.0, 0.0])


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_loop_does_not_evaluate_past_exit_in_backward(device: str) -> None:
    with ff.default_device(device):
        x = ff.Tensor([3.0, 4.0], requires_grad=True)

        def step(i: ff.Tensor, h: ff.Tensor) -> Pair:
            return i < 1, h + x[i]

        total = ff.loop(step, ff.Tensor(0.0), max_steps=8)
        assert total.item() == 7
        total.backward()
        assert x.grad is not None
        np.testing.assert_array_equal(x.grad.numpy(), [1.0, 1.0])


def test_control_rejects_invalid_predicates_and_mismatched_results() -> None:
    x = ff.Tensor([1.0, 2.0])
    with pytest.raises(ValueError, match="scalar bool"):
        ff.cond(x > 0, lambda: x, lambda: x)
    with pytest.raises(ValueError, match="matching output"):
        ff.cond(x.sum() > 0, lambda: x, lambda: x.sum())
    with pytest.raises(ValueError, match="matching output"):
        ff.cond(x.sum() > 0, lambda: x, lambda: ff.cast(x, ff.float64))
    with pytest.raises(ValueError, match="max_steps"):
        ff.loop(lambda i, h: (i < 0, h), x, max_steps=-1)
    with pytest.raises(ValueError, match="scalar bool"):
        ff.loop(lambda i, h: (i, h), x, max_steps=2)
    with pytest.raises(ValueError, match="state shapes"):
        ff.loop(lambda i, h: (i < 1, h.sum()), x, max_steps=1)
    assert (x + 1).sum().item() == 5


def test_scan_rejects_invalid_lengths_axes_and_state() -> None:
    x = ff.Tensor([1.0, 2.0])
    h = ff.Tensor(1.0)
    with pytest.raises(ValueError, match="equal lengths"):
        ff.scan(lambda s, p: (s, p[0] + p[1]), h, (x, x[:1]))
    with pytest.raises(ValueError, match="state shapes"):
        ff.scan(lambda s, t: (s + t, t), h, ff.stack((x, x)))
    with pytest.raises(ValueError, match="axis"):
        ff.scan(lambda s, t: (s, t), h, x, axis=1)
    with pytest.raises(ValueError, match="axis"):
        ff.scan(lambda s, t: (s, t), h, x, output_axis=1)


def test_unknown_outer_value_fails_graph_validation() -> None:
    pred = Value("pred", ff.bool, ())
    missing = Value("missing", ff.float32, ())
    result = Value("result", ff.float32, ())
    branch = Graph(
        (), (result,), (Node("Identity", (missing,), (result,)),), captures=(missing,)
    )
    node = Node(
        "If", (pred,), (result,), {"then_branch": branch, "else_branch": branch}
    )
    with pytest.raises(GraphValidationError, match="missing.*no producer"):
        Graph((pred,), (result,), (node,))


class _Accumulator(ff.nn.Module):
    total: ff.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("total", ff.Tensor(0.0))

    def forward(self, x: ff.Tensor) -> ff.Tensor:
        self.total = self.total + x
        return self.total


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_updates_across_nested_branches_and_zero_trips(device: str) -> None:
    with ff.default_device(device):
        left = _Accumulator()
        right = _Accumulator()

        def step(state: ff.Tensor, x: ff.Tensor) -> Pair:
            value = ff.cond(x > 0, lambda: left(x), lambda: right(x))
            return state + value, value

        seq = ff.Tensor([1.0, -4.0, 3.0, -2.0], requires_grad=True)
        last, values = ff.scan(step, ff.Tensor(0.0), seq)
        assert left.total.item() == 4.0
        assert right.total.item() == -6.0
        assert not left.total.requires_grad
        assert not right.total.requires_grad
        np.testing.assert_array_equal(values.numpy(), [1.0, -4.0, 4.0, -6.0])
        last.backward()
        assert seq.grad is not None
        np.testing.assert_array_equal(seq.grad.numpy(), [2.0, 2.0, 1.0, 1.0])
        ff.scan(step, last, seq[:0])
        ff.loop(lambda i, x: (i < 2, left(x)), last, max_steps=0)
        ff.loop(lambda i, x: (i < 2, right(x)), last, condition=ff.Tensor(False))
        assert left.total.item() == 4.0
        assert right.total.item() == -6.0


def test_buffer_rollback_after_invalid_branch_or_shape() -> None:
    layer = _Accumulator()
    original = layer.total

    def fail() -> ff.Tensor:
        layer(ff.Tensor(3.0))
        raise RuntimeError("trace failed")

    with pytest.raises(RuntimeError, match="trace failed"):
        ff.cond(ff.Tensor(True), lambda: layer(ff.Tensor(1.0)), fail)
    with pytest.raises(ValueError, match="preserve buffer"):
        ff.cond(ff.Tensor(True), lambda: layer(ff.Tensor([1.0])), lambda: original)
    with pytest.raises(ValueError, match="matching output"):
        ff.cond(
            ff.Tensor(True), lambda: layer(ff.Tensor(2.0)), lambda: ff.Tensor([1.0])
        )
    assert layer.total is original
    assert list(layer.buffers()) == [original]


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("reverse", [True, False])
def test_scan_dropout_masks_survive_replay(device: str, reverse: bool) -> None:
    with ff.default_device(device):
        x = ff.Tensor(np.ones((4, 17), dtype=np.float32), requires_grad=True)

        def step(state: ff.Tensor, item: ff.Tensor) -> tuple[ff.Tensor, Pair]:
            y, mask = ff.dropout(item, return_mask=True, seed=13)
            return state + y, (y, mask)

        state = ff.Tensor(np.zeros(4, dtype=np.float32))
        last, (out, mask) = ff.scan(step, state, x, axis=1, reverse=reverse)
        expected = np.random.default_rng(13).random((17, 4)) >= 0.5
        if reverse:
            expected = expected[::-1]
        np.testing.assert_array_equal(mask.numpy(), expected.T)
        np.testing.assert_array_equal(out.numpy(), expected.T * 2)
        last.sum().backward()
        assert x.grad is not None
        np.testing.assert_array_equal(x.grad.numpy(), out.numpy())
        np.testing.assert_array_equal(out.numpy(), expected.T * 2)


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_cond_dropout_seed_and_inference_mode(device: str) -> None:
    with ff.default_device(device):
        x = ff.Tensor(np.ones(32, dtype=np.float32), requires_grad=True)

        def sample() -> ff.Tensor:
            return ff.cond(x.sum() > 0, lambda: ff.dropout(x), lambda: x)

        ff.manual_seed(297)
        first = sample()
        second = sample()
        ff.manual_seed(297)
        np.testing.assert_array_equal(first.numpy(), sample().numpy())
        assert not np.array_equal(first.numpy(), second.numpy())
        first.sum().backward()
        assert x.grad is not None
        np.testing.assert_array_equal(first.numpy(), x.grad.numpy())
        out = ff.loop(lambda i, h: (i < 2, ff.dropout(h, training=False)), x)
        np.testing.assert_array_equal(out.numpy(), x.numpy())
        with pytest.raises(ValueError, match="max_steps"):
            ff.loop(lambda i, h: (i < 2, ff.dropout(h)), x)
