from math import prod

import numpy as np
import numpy.typing as npt
import pytest

import firefly as ff


@pytest.fixture(params=["numpy", "ort:cpu"])
def device(request: pytest.FixtureRequest) -> str:
    if request.param == "ort:cpu":
        pytest.importorskip("onnxruntime")
    return str(request.param)


@pytest.mark.parametrize(
    ("shape", "axis", "indices"),
    [
        ((3,), 0, np.asarray(-1, dtype=np.int64)),
        ((2, 3), 1, np.asarray(1, dtype=np.int64)),
        ((4, 2), 0, np.asarray([[1, 1], [-1, 3]], dtype=np.int32)),
        ((2, 3, 4), -2, np.asarray([[0, -1], [1, 2]], dtype=np.int64)),
        ((2, 3, 4), -1, np.asarray([2, -2, 3], dtype=np.int32)),
        ((3, 4), 1, np.asarray([], dtype=np.int64)),
    ],
)
def test_gather_accumulates_gradient_at_each_selected_position(
    device: str,
    shape: tuple[int, ...],
    axis: int,
    indices: npt.NDArray[np.int32 | np.int64],
) -> None:
    data = np.arange(prod(shape), dtype=np.float32).reshape(shape)
    value = ff.tensor(data, device=device, requires_grad=True)
    gathered = ff.gather(value, indices, axis=axis)
    positions = np.take(np.arange(data.size).reshape(shape), indices, axis=axis)
    updates = np.arange(1, positions.size + 1, dtype=np.float32).reshape(
        positions.shape
    )

    gathered.backward(updates)

    expected = np.zeros_like(data)
    np.add.at(expected.ravel(), positions, updates)
    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.numpy(), expected)
    assert "OneHot" not in {node.op_type for node in value.grad.graph.nodes}


@pytest.mark.parametrize("batch_dims", [0, 1, 2])
def test_gather_nd_accumulates_repeated_slices_per_batch(
    device: str, batch_dims: int
) -> None:
    shape = (2, 3, 4, 2)
    data = np.arange(prod(shape), dtype=np.float64).reshape(shape)
    value = ff.tensor(data, device=device, requires_grad=True)
    indices = np.broadcast_to(
        np.asarray([[0], [-1], [0]], dtype=np.int64), (*shape[:batch_dims], 3, 1)
    )
    gathered = ff.gather_nd(value, indices, batch_dims=batch_dims)
    updates = np.arange(prod(gathered.shape), dtype=np.float64).reshape(gathered.shape)

    gathered.backward(updates)

    expected = np.zeros_like(data)
    for batch in np.ndindex(shape[:batch_dims]):
        expected[batch][0] = updates[batch][0] + updates[batch][2]
        expected[batch][-1] = updates[batch][1]
    assert value.grad is not None
    np.testing.assert_array_equal(value.grad.numpy(), expected)
    assert "OneHot" not in {node.op_type for node in value.grad.graph.nodes}
