import numpy as np
import pytest

import firefly as ff


def test_attention_rejects_mismatched_heads_and_invalid_caches() -> None:
    q = np.ones((1, 4, 3, 8), dtype=np.float32)
    k = q[:, :2]
    with pytest.raises(ValueError, match="enable_gqa"):
        ff.scaled_dot_product_attention(q, k, k)
    with pytest.raises(ValueError, match="non-divisible"):
        ff.attention(q[:, :3], k, k)
    with pytest.raises(ValueError, match="provided together"):
        ff.attention(q, k, k, past_value=k)
    with pytest.raises(ValueError, match="incompatible past"):
        ff.attention(q, k, k, past_key=k, past_value=k[:, :, :1])
    with pytest.raises(ValueError, match="q_num_heads"):
        ff.attention(q[0], k[0], k[0])


def test_attention_rejects_incompatible_masks_and_invalid_attributes() -> None:
    x = np.ones((1, 2, 3, 4), dtype=np.float32)
    mask = np.ones((3, 3), dtype=np.bool_)
    with pytest.raises(ValueError, match="cannot be combined"):
        ff.scaled_dot_product_attention(x, x, x, mask, is_causal=True)
    with pytest.raises(ValueError, match="key length"):
        ff.scaled_dot_product_attention(x, x, x, mask[:, :2])
    with pytest.raises(ValueError, match="cannot broadcast"):
        ff.attention(x, x, x, mask[:2])
    with pytest.raises(ValueError, match="boolean"):
        ff.attention(x, x, x, mask.astype(np.int64))
    with pytest.raises(ValueError, match="dropout_p"):
        ff.scaled_dot_product_attention(x, x, x, dropout_p=1.5)
    with pytest.raises(ValueError, match="scale"):
        ff.attention(x, x, x, scale=np.nan)


def test_rotary_requires_compatible_caches_and_even_dimensions() -> None:
    x = np.ones((1, 4, 3, 8), dtype=np.float32)
    cache = np.zeros((3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="without position_ids"):
        ff.rotary_embedding(x, cache, cache)
    with pytest.raises(ValueError, match="position_ids shape"):
        ff.rotary_embedding(x, cache, cache, np.arange(3, dtype=np.int64))
    with pytest.raises(ValueError, match="identical shapes"):
        ff.rotary_embedding(x, cache, cache[:2])
    with pytest.raises(ValueError, match="even"):
        ff.rotary_embedding(x, cache, cache, rotary_embedding_dim=3)


def test_group_norm_validates_affine_parameters_and_channels() -> None:
    x = np.zeros((2, 8, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="divisible"):
        ff.nn.GroupNorm(3, 8)
    with pytest.raises(ValueError, match="channels"):
        ff.nn.GroupNorm(2, 6)(x)
    with pytest.raises(ValueError, match="element per channel"):
        ff.group_norm(x, 2, np.ones(2, dtype=np.float32))
    with pytest.raises(ValueError, match="eps"):
        ff.group_norm(x, 2, eps=-0.1)
    with pytest.raises(ValueError, match="cannot broadcast"):
        ff.rms_norm(x, 4, np.ones(8, dtype=np.float32))


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_attention_dropout_after_dynamic_reshape(device: str) -> None:
    if device == "ort":
        pytest.importorskip("onnxruntime")
    ff.manual_seed(945)
    with ff.default_device(device):
        x = ff.tensor(np.ones((1, 3, 8), dtype=np.float32), requires_grad=True)
        layer = ff.nn.MultiheadAttention(8, 2, dropout=0.25, batch_first=True)
        output, weights = layer(x, x, x, need_weights=False, is_causal=True)
        assert weights is None
        assert {"Dropout", "Attention"} <= {node.op_type for node in output.graph.nodes}
        np.testing.assert_array_equal(output.numpy(), output.numpy())
        output.sum().backward()
        assert x.grad is not None
        assert np.isfinite(x.grad.numpy()).all()
        layer.eval()
        prediction, _ = layer(x, x, x, need_weights=False, is_causal=True)
        assert not any(node.op_type == "Dropout" for node in prediction.graph.nodes)
        reference, _ = layer(x, x, x, need_weights=True, is_causal=True)
        np.testing.assert_allclose(
            prediction.numpy(), reference.numpy(), atol=1e-6, rtol=1e-5
        )
