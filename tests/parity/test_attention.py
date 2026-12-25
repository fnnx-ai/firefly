from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
from firefly.ir import Array
from tests.parity.harness import Tolerance, assert_close, copy_module_state

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

_TOLERANCE = Tolerance(rtol=3e-5, atol=4e-6)


@pytest.fixture(autouse=True, params=["numpy", "ort"])
def backend(request: pytest.FixtureRequest) -> Iterator[None]:
    if request.param == "ort":
        pytest.importorskip("onnxruntime")
    with ff.default_device(request.param):
        yield


def _inputs(*shapes: tuple[int, ...]) -> tuple[list[ff.Tensor], list[torch.Tensor]]:
    rng = np.random.default_rng(942)
    arrays = [rng.normal(size=shape).astype(np.float32) for shape in shapes]
    return (
        [ff.tensor(value, requires_grad=True) for value in arrays],
        [torch.from_numpy(value).requires_grad_() for value in arrays],
    )


def _assert_forward_backward(
    actual: ff.Tensor,
    expected: torch.Tensor,
    inputs: Sequence[ff.Tensor],
    reference: Sequence[torch.Tensor],
) -> None:
    assert_close(actual.numpy(), expected.detach().numpy(), tolerance=_TOLERANCE)
    weights = (
        np.random.default_rng(943).standard_normal(expected.shape).astype(np.float32)
    )
    actual.backward(weights)
    torch.autograd.backward(expected, torch.from_numpy(weights))
    for value, baseline in zip(inputs, reference, strict=True):
        assert value.grad is not None
        assert baseline.grad is not None
        assert_close(value.grad.numpy(), baseline.grad.numpy(), tolerance=_TOLERANCE)


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("kind", ["boolean", "additive", "causal"])
def test_sdpa_with_grouped_queries(heads: int, kind: str) -> None:
    actual, reference = _inputs((2, 4, 3, 8), (2, heads, 5, 8), (2, heads, 5, 4))
    mask: ff.Tensor | Array | None = None
    torch_mask: torch.Tensor | None = None
    if kind == "boolean":
        allowed = np.tri(3, 5, dtype=bool)
        allowed[-1] = False
        mask = allowed
        torch_mask = torch.from_numpy(allowed)
    if kind == "additive":
        masks, torch_masks = _inputs((2, 1, 3, 5))
        mask, torch_mask = masks[0], torch_masks[0]
        actual += masks
        reference += torch_masks
    result = ff.nn.functional.scaled_dot_product_attention(
        actual[0],
        actual[1],
        actual[2],
        attn_mask=mask,
        enable_gqa=heads != 4,
        is_causal=kind == "causal",
        scale=0.25,
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        reference[0],
        reference[1],
        reference[2],
        attn_mask=torch_mask,
        enable_gqa=heads != 4,
        is_causal=kind == "causal",
        scale=0.25,
    )
    assert [node.op_type for node in result.graph.nodes] == ["Attention"]
    _assert_forward_backward(result, expected, actual, reference)


@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize("use_ids", [True, False])
def test_rotary_partial_and_duplicate_positions(
    interleaved: bool, use_ids: bool
) -> None:
    shape = (5, 2) if use_ids else (2, 3, 2)
    positions = np.array([[0, 1, 2], [2, 2, 4]], dtype=np.int64) if use_ids else None
    inputs, reference = _inputs((2, 3, 16), shape, shape)
    result = ff.rotary_embedding(
        inputs[0],
        inputs[1],
        inputs[2],
        position_ids=positions,
        rotary_embedding_dim=4,
        num_heads=2,
        interleaved=interleaved,
    )
    x, cos, sin = reference
    if positions is not None:
        cos, sin = cos[positions], sin[positions]
    x = x.reshape(2, 3, 2, 8)
    cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
    if interleaved:
        left, right = x[..., :4:2], x[..., 1:4:2]
    else:
        left, right = x[..., :2], x[..., 2:4]
    pairs = (left * cos - right * sin, right * cos + left * sin)
    rotated = (
        torch.stack(pairs, dim=-1).flatten(-2)
        if interleaved
        else torch.cat(pairs, dim=-1)
    )
    expected = torch.cat((rotated, x[..., 4:]), dim=-1).flatten(-2)
    _assert_forward_backward(result, expected, inputs, reference)


@pytest.mark.parametrize("scale", [0.0, -0.5])
def test_sdpa_broadcast_masks_and_nonpositive_scale(scale: float) -> None:
    inputs, reference = _inputs((1, 2, 3, 4), (1, 2, 4, 4), (1, 2, 4, 4))
    mask = np.array([[True], [False], [True]])
    result = ff.scaled_dot_product_attention(
        inputs[0], inputs[1], inputs[2], mask, scale=scale
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        reference[0], reference[1], reference[2], torch.from_numpy(mask), scale=scale
    )
    _assert_forward_backward(result, expected, inputs, reference)


def test_attention_flat_head_layout() -> None:
    inputs, reference = _inputs((1, 3, 8), (1, 4, 4), (1, 4, 4))
    result = ff.attention(
        inputs[0], inputs[1], inputs[2], q_num_heads=2, kv_num_heads=1
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        reference[0].reshape(1, 3, 2, 4).transpose(1, 2),
        reference[1].unsqueeze(1),
        reference[2].unsqueeze(1),
        enable_gqa=True,
    )
    merged = expected.transpose(1, 2).reshape(1, 3, 8)
    _assert_forward_backward(result, merged, inputs, reference)


def test_kv_cache_and_gradients_across_chunks() -> None:
    inputs, reference = _inputs(
        *[(1, heads, length, 4) for length in (4, 2, 1) for heads in (4, 2, 2)]
    )
    outputs: list[ff.Tensor] = []
    past_key: ff.Tensor | None = None
    past_value: ff.Tensor | None = None
    for start in range(0, len(inputs), 3):
        part = ff.attention(
            *inputs[start : start + 3],
            is_causal=True,
            past_key=past_key,
            past_value=past_value,
            return_cache=True,
        )
        assert isinstance(part, tuple)
        y, past_key, past_value = part
        outputs.append(y)
    assert past_key is not None
    assert past_value is not None
    q, k, v = (torch.cat(reference[i::3], dim=2) for i in range(3))
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True, enable_gqa=True
    )
    assert_close(past_key.numpy(), k.detach().numpy())
    assert_close(past_value.numpy(), v.detach().numpy())
    _assert_forward_backward(ff.concat(outputs, axis=2), expected, inputs, reference)


def test_sdpa_unbatched_full_dropout() -> None:
    inputs, reference = _inputs((2, 4, 4), (2, 4, 4), (2, 4, 4))
    result = ff.scaled_dot_product_attention(
        inputs[0], inputs[1], inputs[2], dropout_p=1.0
    )
    expected = torch.nn.functional.scaled_dot_product_attention(
        reference[0], reference[1], reference[2], dropout_p=1.0
    )
    _assert_forward_backward(result, expected, inputs, reference)


@pytest.mark.parametrize("affine", [True, False])
def test_group_norm(affine: bool) -> None:
    inputs, reference = _inputs((3, 6, 2, 4))
    layer = ff.nn.GroupNorm(3, 6, affine=affine)
    baseline = torch.nn.GroupNorm(3, 6, affine=affine)
    if affine:
        with torch.no_grad():
            baseline.weight.copy_(torch.linspace(0.1, 1.0, 6))
            baseline.bias.copy_(torch.linspace(-1.0, 1.0, 6))
    copy_module_state(layer, baseline)
    y = layer(*inputs)
    assert isinstance(y, ff.Tensor)
    _assert_forward_backward(
        y,
        baseline(*reference),
        [*inputs, *layer.parameters()],
        [*reference, *baseline.parameters()],
    )


def test_attention_inside_scan_matches_unrolled_torch() -> None:
    inputs, reference = _inputs((2, 3, 8), (9, 2, 3, 8))

    def step(state: ff.Tensor, x: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
        normalized = ff.rms_norm(state + x, 8, epsilon=1e-5)
        heads = normalized.reshape((2, 3, 2, 4)).transpose(0, 2, 1, 3)
        output = ff.scaled_dot_product_attention(heads, heads, heads, is_causal=True)
        merged = ff.tanh(output.transpose(0, 2, 1, 3).reshape((2, 3, 8)))
        return merged, merged

    final, history = ff.scan(step, inputs[0], inputs[1])
    state, sequence = reference
    states = []
    for x in sequence:
        normalized = torch.nn.functional.rms_norm(state + x, (8,), eps=1e-5)
        heads = normalized.reshape(2, 3, 2, 4).transpose(1, 2)
        output = torch.nn.functional.scaled_dot_product_attention(
            heads, heads, heads, is_causal=True
        )
        state = torch.tanh(output.transpose(1, 2).reshape(2, 3, 8))
        states.append(state)
    _assert_forward_backward(
        final + history, state + torch.stack(states), inputs, reference
    )


def test_attention_training_with_rotary_and_shared_parameters() -> None:
    rng = np.random.default_rng(944)
    initial = rng.standard_normal((1, 2, 6, 4)).astype(np.float32)
    cos = np.cos(np.arange(12, dtype=np.float32).reshape(1, 6, 2))
    sin = np.sin(np.arange(12, dtype=np.float32).reshape(1, 6, 2))
    parameter = ff.Parameter(initial)
    reference = torch.nn.Parameter(torch.from_numpy(initial.copy()))
    optimizer = ff.optim.SGD([parameter], lr=0.03, momentum=0.6)
    torch_optimizer = torch.optim.SGD([reference], lr=0.03, momentum=0.6)
    for _ in range(24):
        target = rng.normal(size=initial.shape).astype(np.float32)
        normalized = ff.rms_norm(parameter, 4, epsilon=1e-5)
        rotated = ff.rotary_embedding(normalized, cos, sin)
        output = ff.scaled_dot_product_attention(
            rotated, rotated, ff.silu(parameter), is_causal=True
        )
        loss = ff.mse_loss(output, target)
        x = torch.nn.functional.rms_norm(reference, (4,), eps=1e-5)
        left, right = x.chunk(2, -1)
        c, s = torch.from_numpy(cos).unsqueeze(1), torch.from_numpy(sin).unsqueeze(1)
        qk = torch.cat((left * c - right * s, right * c + left * s), dim=-1)
        expected = torch.nn.functional.scaled_dot_product_attention(
            qk, qk, torch.nn.functional.silu(reference), is_causal=True
        )
        expected_loss = torch.nn.functional.mse_loss(expected, torch.from_numpy(target))
        assert_close(loss.numpy(), expected_loss.detach().numpy(), tolerance=_TOLERANCE)
        loss.backward()
        torch.autograd.backward(expected_loss)
        assert parameter.grad is not None
        assert reference.grad is not None
        assert_close(
            parameter.grad.numpy(), reference.grad.numpy(), tolerance=_TOLERANCE
        )
        optimizer.step()
        torch_optimizer.step()
        optimizer.zero_grad()
        torch_optimizer.zero_grad()
        assert_close(
            parameter.numpy(), reference.detach().numpy(), tolerance=_TOLERANCE
        )
