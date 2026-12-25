import numpy as np
import pytest

import firefly as ff
import onnx

type Pair = tuple[ff.Tensor, ff.Tensor]


@pytest.mark.parametrize("backend", ["numpy", "ort"])
@pytest.mark.parametrize("initial", [-1.0, 0.0, 3.0, 6.0])
def test_condition_only_loop_with_nested_branch(backend: str, initial: float) -> None:
    with ff.default_device(backend):
        x = ff.Tensor(initial, requires_grad=True)

        def step(i: ff.Tensor, state: ff.Tensor) -> Pair:
            updated = ff.cond(i == 0, lambda: state + 2.0, lambda: state + 1.0)
            return updated < 7.0, updated

        output = ff.loop(step, x, max_steps=None, condition=x >= 0.0)
        assert output.item() == (initial if initial < 0 else max(7.0, initial + 2))
        loop = output.graph.nodes[-1]
        assert loop.op_type == "Loop"
        assert loop.inputs[0] is None
        model = ff.onnx.to_model_proto(output.graph)
        onnx.checker.check_model(model, full_check=True)
        assert model.graph.node[-1].input[0] == ""
        with pytest.raises(ValueError, match="constant max_steps"):
            output.backward()


@pytest.mark.parametrize("backend", ["numpy", "ort"])
def test_condition_only_loop_inside_scan(backend: str) -> None:
    with ff.default_device(backend):
        values = ff.Tensor([1, 3, 5])

        def scan_step(state: ff.Tensor, item: ff.Tensor) -> Pair:
            def loop_step(index: ff.Tensor, count: ff.Tensor) -> Pair:
                return index + 1 < item, count + 1

            updated = ff.loop(loop_step, state, max_steps=None)
            return updated, updated

        last, history = ff.scan(scan_step, ff.Tensor(0), values)
        assert last.item() == 9
        np.testing.assert_array_equal(history.numpy(), [1, 4, 9])


@pytest.mark.parametrize("backend", ["numpy", "ort"])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("axis", [0, -2])
def test_empty_scan_preserves_state_and_gradients(
    backend: str, reverse: bool, axis: int
) -> None:
    shape = (0, 2, 3) if axis == 0 else (2, 0, 3)
    with ff.default_device(backend):
        initial = ff.Tensor(
            np.arange(6, dtype=np.float64).reshape(2, 3), requires_grad=True
        )
        seq = ff.Tensor(np.empty(shape, dtype=np.float64), requires_grad=True)
        weight = ff.Parameter(np.ones((2, 3), dtype=np.float64))

        def step(state: ff.Tensor, item: ff.Tensor) -> Pair:
            updated = weight * state + item
            return updated, updated.sum(axis=1)

        last, history = ff.scan(
            step, initial, seq, axis=axis, output_axis=1, reverse=reverse
        )
        np.testing.assert_array_equal(last.numpy(), initial.numpy())
        assert history.numpy().shape == (2, 0)
        assert history.dtype == ff.float64
        ((last * last).sum() + history.sum()).backward()
        assert initial.grad is not None
        assert seq.grad is not None
        assert weight.grad is not None
        np.testing.assert_array_equal(initial.grad.numpy(), 2 * initial.numpy())
        np.testing.assert_array_equal(
            weight.grad.numpy(), np.zeros_like(weight.numpy())
        )
        assert seq.grad.numpy().shape == shape


@pytest.mark.parametrize("backend", ["numpy", "ort"])
def test_empty_scan_with_only_stacked_output_contributing(backend: str) -> None:
    with ff.default_device(backend):
        x = ff.Tensor(np.empty((0,), dtype=np.float32), requires_grad=True)
        initial = ff.Tensor(2.0, requires_grad=True)
        _, history = ff.scan(lambda state, item: (state, state * item), initial, x)
        loss = history.sum()
        assert loss.item() == 0.0
        loss.backward()
        assert initial.grad is not None
        assert x.grad is not None
        assert initial.grad.item() == 0.0
        assert x.grad.numpy().shape == (0,)
