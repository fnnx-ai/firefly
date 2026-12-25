import numpy as np
import pytest

import firefly as ff
from firefly.ir import ShapeInferenceError


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_reverse_slicing_and_partial_gradients(device: str) -> None:
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    x = ff.tensor(data, device=device, requires_grad=True)
    selected = x[None, -1, ..., ::-2]
    np.testing.assert_array_equal(selected.numpy(), data[None, -1, ..., ::-2])
    selected.sum().backward()
    expected = np.zeros_like(data)
    expected[-1, :, ::-2] = 1
    assert x.grad is not None
    np.testing.assert_array_equal(x.grad.numpy(), expected)
    assert x[-30::-1].shape == (0, 4, 5)
    assert x[...].shape == x.shape


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_empty_slice_zero_gradient_on_nonleading_axis(device: str) -> None:
    data = np.arange(20, dtype=np.float32).reshape(4, 5)
    x = ff.tensor(data, device=device, requires_grad=True)
    empty = x[:, 3:1]
    assert empty.numpy().shape == (4, 0)
    empty.sum().backward()
    assert x.grad is not None
    np.testing.assert_array_equal(x.grad.numpy(), np.zeros_like(data))


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_split_without_sections_does_not_emit_empty_optional_input(device: str) -> None:
    data = np.arange(10, dtype=np.float32).reshape(2, 5)
    x = ff.tensor(data, device=device)
    pieces = ff.split(x, sections=3, axis=1)
    assert len(pieces[0].graph.nodes[-1].inputs) == 1
    for actual, expected in zip(pieces, np.array_split(data, 3, axis=1), strict=True):
        np.testing.assert_array_equal(actual.numpy(), expected)


def test_arange_and_chunk_edge_cases() -> None:
    assert ff.arange(5).dtype == ff.int64
    x = ff.arange(3, -1, -0.5)
    assert x.dtype == ff.float32
    np.testing.assert_array_equal(x.numpy(), np.arange(3, -1, -0.5))
    assert [v.shape for v in x.chunk(6)] == [(2,)] * 4
    assert [v.shape for v in ff.arange(0).chunk(3)] == [(0,)] * 3
    np.testing.assert_array_equal(
        ff.arange(2).repeat_interleave(3).numpy(), [0, 0, 0, 1, 1, 1]
    )


def test_invalid_indices_and_utilities() -> None:
    x = ff.tensor(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(IndexError, match="ellipsis"):
        x[..., ...]
    with pytest.raises(IndexError, match="too many"):
        x[:, :, 0]
    with pytest.raises(IndexError, match="out of bounds"):
        x[-3]
    with pytest.raises(IndexError, match="indices"):
        x[ff.tensor([0.0])]
    with pytest.raises(ValueError, match="step"):
        x[::0]
    with pytest.raises(ValueError, match="positive"):
        x.chunk(0)
    with pytest.raises(ValueError, match="broadcast"):
        x.broadcast_to((1, 3))
    with pytest.raises(ValueError, match="at least one"):
        ff.stack([])
    with pytest.raises(ValueError, match="step"):
        ff.arange(0, 5, 0)
    with pytest.raises(ValueError, match="scalar"):
        x.masked_fill(x > 0, x)
    with pytest.raises(ValueError, match="two dimensions"):
        ff.tril(x[0])


@pytest.mark.parametrize(
    "equation",
    ["i", "ii", "ab->aab", "ab->c", "ab->...", "ab,c", "a..", "A#", "...ab,...b->...a"],
)
def test_invalid_einsum_equations(equation: str) -> None:
    data = np.ones((2, 3), dtype=np.float32)
    values = (data, data) if "..." in equation and "," in equation else (data,)
    with pytest.raises(ShapeInferenceError, match="Einsum"):
        ff.einsum(equation, *values)


def test_segment_validation() -> None:
    data = ff.arange(3)
    with pytest.raises(ValueError, match="positive"):
        ff.segment_reduce(data, [0, 0, 0], -1)
    with pytest.raises(ValueError, match="integer"):
        ff.segment_reduce(data, [0, 1], 2)
    with pytest.raises(ValueError, match="reduction"):
        ff.segment_reduce(data, [0, 0, 1], 2, "median")
    with pytest.raises(TypeError, match="dtype"):
        ff.segment_reduce(data, [0, 0, 1], 2, "mean")


def test_sparse_routing_capacity_and_shape_validation() -> None:
    tokens = ff.tensor([[1.0], [3.0], [5.0]])
    logits = ff.tensor([[4.0, 1.0], [4.0, 1.0], [1.0, 4.0]])
    packed: list[ff.Tensor] = []

    def experts(x: ff.Tensor) -> ff.Tensor:
        packed.append(x)
        return x

    result = ff.sparse_moe(tokens, logits, experts, capacity=1)
    np.testing.assert_array_equal(packed[0].numpy(), [[[1.0]], [[5.0]]])
    np.testing.assert_allclose(
        result.numpy(), np.asarray([[1], [0], [5]]) / (1 + np.exp(-3)), rtol=1e-6
    )
    with pytest.raises(ValueError, match="capacity"):
        ff.sparse_moe(tokens, logits, experts, capacity=0)
    with pytest.raises(ValueError, match="top_k"):
        ff.sparse_moe(tokens, logits, experts, capacity=1, top_k=3)
    with pytest.raises(ValueError, match="must return"):
        ff.sparse_moe(tokens, logits, lambda x: x.sum(), capacity=1)
