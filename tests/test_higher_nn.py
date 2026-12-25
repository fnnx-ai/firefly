from importlib.util import find_spec

import numpy as np
import pytest

import firefly as ff
from firefly.backends import get_backend
from firefly.ir import OPERATOR_REGISTRY


@pytest.mark.parametrize("batch_first", [False, True])
def test_multihead_attention_is_lazy_and_matches_torch_causal_attention(
    batch_first: bool,
) -> None:
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    import torch

    torch.manual_seed(601)
    reference = torch.nn.MultiheadAttention(
        8,
        2,
        dropout=0.0,
        batch_first=batch_first,
        dtype=torch.float64,
    )
    attention = ff.nn.MultiheadAttention(
        8,
        2,
        dropout=0.0,
        batch_first=batch_first,
        dtype=ff.float64,
    )
    attention.load_state_dict(
        {name: value.detach().numpy() for name, value in reference.state_dict().items()}
    )
    batch_first_values = np.random.default_rng(601).normal(size=(2, 4, 8))
    values = (
        batch_first_values
        if batch_first
        else np.transpose(batch_first_values, (1, 0, 2))
    )
    padding_mask = np.asarray(
        [[False, False, False, True], [False, False, False, False]]
    )
    backend = get_backend("numpy")
    compile_count = backend.compile_count

    output, weights = attention(
        ff.tensor(values, dtype=ff.float64, requires_grad=True),
        ff.tensor(values, dtype=ff.float64, requires_grad=True),
        ff.tensor(values, dtype=ff.float64, requires_grad=True),
        key_padding_mask=padding_mask,
        is_causal=True,
    )

    assert weights is not None
    assert backend.compile_count == compile_count
    assert {node.op_type for node in output.graph.nodes} <= set(OPERATOR_REGISTRY)
    assert {"MatMul", "Reshape", "Softmax", "Transpose"} <= {
        node.op_type for node in output.graph.nodes
    }
    causal_mask = torch.triu(torch.ones((4, 4), dtype=torch.bool), diagonal=1)
    expected_output, expected_weights = reference(
        torch.from_numpy(values),
        torch.from_numpy(values),
        torch.from_numpy(values),
        key_padding_mask=torch.from_numpy(padding_mask),
        attn_mask=causal_mask,
        is_causal=True,
    )
    np.testing.assert_allclose(
        output.numpy(),
        expected_output.detach().numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        weights.numpy(),
        expected_weights.detach().numpy(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_multihead_attention_supports_unbatched_cross_attention_and_gradients() -> None:
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    import torch

    torch.manual_seed(602)
    reference = torch.nn.MultiheadAttention(
        6,
        3,
        dropout=0.0,
        kdim=4,
        vdim=5,
        dtype=torch.float64,
    )
    attention = ff.nn.MultiheadAttention(
        6,
        3,
        dropout=0.0,
        kdim=4,
        vdim=5,
        dtype=ff.float64,
    )
    attention.load_state_dict(
        {name: value.detach().numpy() for name, value in reference.state_dict().items()}
    )
    random = np.random.default_rng(602)
    query_values = random.normal(size=(3, 6))
    key_values = random.normal(size=(4, 4))
    value_values = random.normal(size=(4, 5))
    float_mask = np.asarray(
        [
            [0.0, 0.0, -np.inf, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, -np.inf, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    query = ff.tensor(query_values, dtype=ff.float64, requires_grad=True)

    output, weights = attention(
        query,
        ff.tensor(key_values, dtype=ff.float64, requires_grad=True),
        ff.tensor(value_values, dtype=ff.float64, requires_grad=True),
        attn_mask=float_mask,
        average_attn_weights=False,
    )

    expected_output, expected_weights = reference(
        torch.from_numpy(query_values),
        torch.from_numpy(key_values),
        torch.from_numpy(value_values),
        attn_mask=torch.from_numpy(float_mask),
        average_attn_weights=False,
    )
    assert weights is not None
    np.testing.assert_allclose(
        output.numpy(),
        expected_output.detach().numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        weights.numpy(),
        expected_weights.detach().numpy(),
        rtol=1e-10,
        atol=1e-10,
    )

    ff.reduce_sum(output).backward()
    assert query.grad is not None
    assert all(parameter.grad is not None for parameter in attention.parameters())


def test_multihead_attention_scales_before_matmul_to_avoid_float32_overflow() -> None:
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    import torch

    width = 64
    identity = np.eye(width, dtype=np.float32)
    state = {
        "in_proj_weight": np.concatenate((identity, identity, identity)),
        "in_proj_bias": np.zeros(3 * width, dtype=np.float32),
        "out_proj.weight": identity,
        "out_proj.bias": np.zeros(width, dtype=np.float32),
    }
    attention = ff.nn.MultiheadAttention(width, 1, batch_first=True)
    reference = torch.nn.MultiheadAttention(width, 1, batch_first=True)
    attention.load_state_dict(state)
    reference.load_state_dict(
        {name: torch.from_numpy(value) for name, value in state.items()}
    )

    scale = np.float32(np.sqrt(1e37))
    query = np.full((1, 1, width), scale, dtype=np.float32)
    key = np.stack(
        (
            np.full(width, scale, dtype=np.float32),
            np.full(width, scale * np.float32(0.8), dtype=np.float32),
        )
    )[None]
    value = np.stack(
        (
            np.ones(width, dtype=np.float32),
            np.full(width, 2.0, dtype=np.float32),
        )
    )[None]

    output, weights = attention(ff.tensor(query), ff.tensor(key), ff.tensor(value))
    expected_output, expected_weights = reference(
        torch.from_numpy(query),
        torch.from_numpy(key),
        torch.from_numpy(value),
    )

    assert weights is not None
    assert np.isfinite(output.numpy()).all()
    assert np.isfinite(weights.numpy()).all()
    np.testing.assert_allclose(
        output.numpy(),
        expected_output.detach().numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        weights.numpy(),
        expected_weights.detach().numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("norm_first", [False, True])
def test_transformer_encoder_layer_matches_torch(norm_first: bool) -> None:
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    import torch

    torch.manual_seed(603)
    reference = torch.nn.TransformerEncoderLayer(
        6,
        2,
        dim_feedforward=10,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=norm_first,
        dtype=torch.float32,
    ).eval()
    encoder = ff.nn.TransformerEncoderLayer(
        6,
        2,
        dim_feedforward=10,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=norm_first,
        dtype=ff.float32,
    ).eval()
    assert encoder.state_dict().keys() == reference.state_dict().keys()
    encoder.load_state_dict(
        {name: value.detach().numpy() for name, value in reference.state_dict().items()}
    )
    values = np.random.default_rng(603).normal(size=(2, 4, 6)).astype(np.float32)
    padding_mask = np.asarray(
        [[False, False, False, True], [False, False, False, False]]
    )

    output = encoder(
        ff.tensor(values),
        src_key_padding_mask=padding_mask,
    )
    expected = reference(
        torch.from_numpy(values),
        src_key_padding_mask=torch.from_numpy(padding_mask),
    )

    np.testing.assert_allclose(
        output.numpy(),
        expected.detach().numpy(),
        rtol=1e-5,
        atol=1e-6,
    )


def test_higher_level_utility_modules_match_their_reference_semantics() -> None:
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    import torch

    values = np.random.default_rng(604).normal(size=(2, 3, 4, 5))
    tensor = ff.tensor(values, dtype=ff.float64)
    rms_norm = ff.nn.RMSNorm((4, 5), dtype=ff.float64)
    torch_rms_norm = torch.nn.RMSNorm((4, 5), dtype=torch.float64)
    flattened = ff.nn.Flatten(1, 2)(tensor)
    pooled = ff.nn.GlobalAvgPool2d()(tensor)
    identity = ff.nn.Identity()(tensor)

    np.testing.assert_allclose(
        rms_norm(tensor).numpy(),
        torch_rms_norm(torch.from_numpy(values)).detach().numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        flattened.numpy(),
        torch.nn.Flatten(1, 2)(torch.from_numpy(values)).numpy(),
    )
    np.testing.assert_allclose(
        pooled.numpy(),
        values.mean(axis=(-2, -1), keepdims=True),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(identity.numpy(), values)
    assert [node.op_type for node in identity.graph.nodes] == ["Identity"]

    unbatched = ff.nn.GlobalAvgPool2d()(ff.tensor(values[0], dtype=ff.float64))
    scalar = ff.nn.Flatten(0, -1)(ff.tensor(np.asarray(2.0)))
    assert unbatched.shape == (3, 1, 1)
    assert scalar.shape == (1,)


def test_attention_validates_shapes_and_unsupported_modes() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ff.nn.MultiheadAttention(7, 2)
    with pytest.raises(ValueError, match="add_bias_kv"):
        ff.nn.MultiheadAttention(8, 2, add_bias_kv=True)
    with pytest.raises(ValueError, match="add_zero_attn"):
        ff.nn.MultiheadAttention(8, 2, add_zero_attn=True)

    attention = ff.nn.MultiheadAttention(8, 2, batch_first=True)
    values = ff.tensor(np.ones((2, 4, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="attn_mask"):
        attention(values, values, values, attn_mask=np.zeros((3, 3), dtype=np.float32))
