from importlib.util import find_spec

import numpy as np
import pytest

import firefly as ff


def test_initializers_return_arrays_and_follow_the_framework_seed() -> None:
    ff.manual_seed(701)
    first_uniform = ff.nn.init.uniform((4, 5), -0.5, 0.25, dtype=ff.float64)
    first_normal = ff.nn.init.normal((4, 5), mean=1.0, std=0.25)
    ff.manual_seed(701)
    second_uniform = ff.nn.init.uniform((4, 5), -0.5, 0.25, dtype=ff.float64)
    second_normal = ff.nn.init.normal((4, 5), mean=1.0, std=0.25)

    assert isinstance(first_uniform, np.ndarray)
    assert first_uniform.dtype == np.float64
    assert first_normal.dtype == np.float32
    np.testing.assert_array_equal(first_uniform, second_uniform)
    np.testing.assert_array_equal(first_normal, second_normal)
    np.testing.assert_array_equal(
        ff.nn.init.zeros((2, 3), dtype=ff.float16),
        np.zeros((2, 3), dtype=np.float16),
    )
    np.testing.assert_array_equal(
        ff.nn.init.ones(3, dtype=ff.float64),
        np.ones(3, dtype=np.float64),
    )


def test_xavier_and_kaiming_initializers_match_torch_distributions() -> None:
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    import torch

    shape = (512, 256)
    ff.manual_seed(702)
    xavier = ff.nn.init.xavier_uniform(shape, gain=1.3, dtype=ff.float64)
    xavier_normal = ff.nn.init.xavier_normal(shape, gain=0.7, dtype=ff.float64)
    kaiming_uniform = ff.nn.init.kaiming_uniform(
        shape,
        a=0.2,
        mode="fan_out",
        nonlinearity="leaky_relu",
        dtype=ff.float64,
    )
    kaiming_normal = ff.nn.init.kaiming_normal(
        shape,
        a=0.2,
        mode="fan_out",
        nonlinearity="leaky_relu",
        dtype=ff.float64,
    )
    torch.manual_seed(702)
    torch_xavier = torch.empty(shape, dtype=torch.float64)
    torch.nn.init.xavier_uniform_(torch_xavier, gain=1.3)
    torch_xavier_normal = torch.empty(shape, dtype=torch.float64)
    torch.nn.init.xavier_normal_(torch_xavier_normal, gain=0.7)
    torch_kaiming_uniform = torch.empty(shape, dtype=torch.float64)
    torch.nn.init.kaiming_uniform_(
        torch_kaiming_uniform,
        a=0.2,
        mode="fan_out",
        nonlinearity="leaky_relu",
    )
    torch_kaiming_normal = torch.empty(shape, dtype=torch.float64)
    torch.nn.init.kaiming_normal_(
        torch_kaiming_normal,
        a=0.2,
        mode="fan_out",
        nonlinearity="leaky_relu",
    )

    np.testing.assert_allclose(
        [
            [xavier.mean(), xavier.std()],
            [xavier_normal.mean(), xavier_normal.std()],
            [kaiming_uniform.mean(), kaiming_uniform.std()],
            [kaiming_normal.mean(), kaiming_normal.std()],
        ],
        [
            [torch_xavier.mean().item(), torch_xavier.std().item()],
            [
                torch_xavier_normal.mean().item(),
                torch_xavier_normal.std().item(),
            ],
            [
                torch_kaiming_uniform.mean().item(),
                torch_kaiming_uniform.std().item(),
            ],
            [
                torch_kaiming_normal.mean().item(),
                torch_kaiming_normal.std().item(),
            ],
        ],
        rtol=0.02,
        atol=5e-4,
    )


def test_parameterized_layer_defaults_match_torch_initialization_contracts() -> None:
    if find_spec("torch") is None:
        pytest.skip("torch is not installed")
    import torch

    ff.manual_seed(703)
    torch.manual_seed(703)
    layer = ff.nn.Linear(256, 512, dtype=ff.float64)
    reference = torch.nn.Linear(256, 512, dtype=torch.float64)
    attention = ff.nn.MultiheadAttention(128, 8, dtype=ff.float64)
    torch_attention = torch.nn.MultiheadAttention(128, 8, dtype=torch.float64)
    assert attention.in_proj_weight is not None

    np.testing.assert_allclose(
        [layer.weight.numpy().mean(), layer.weight.numpy().std()],
        [
            reference.weight.detach().mean().item(),
            reference.weight.detach().std().item(),
        ],
        rtol=0.03,
        atol=1e-3,
    )
    assert layer.bias is not None
    np.testing.assert_allclose(
        [layer.bias.numpy().mean(), layer.bias.numpy().std()],
        [
            reference.bias.detach().mean().item(),
            reference.bias.detach().std().item(),
        ],
        rtol=0.08,
        atol=2e-3,
    )
    np.testing.assert_allclose(
        [
            attention.in_proj_weight.numpy().mean(),
            attention.in_proj_weight.numpy().std(),
        ],
        [
            torch_attention.in_proj_weight.detach().mean().item(),
            torch_attention.in_proj_weight.detach().std().item(),
        ],
        rtol=0.03,
        atol=1e-3,
    )
    assert attention.in_proj_bias is not None
    assert attention.out_proj.bias is not None
    np.testing.assert_array_equal(
        attention.in_proj_bias.numpy(),
        torch_attention.in_proj_bias.detach().numpy(),
    )
    np.testing.assert_array_equal(
        attention.out_proj.bias.numpy(),
        torch_attention.out_proj.bias.detach().numpy(),
    )


def test_initializers_reject_invalid_shapes_and_hyperparameters() -> None:
    with pytest.raises(ValueError, match="shape"):
        ff.nn.init.ones((2, -1))
    with pytest.raises(ValueError, match="rank"):
        ff.nn.init.xavier_uniform((3,))
    with pytest.raises(ValueError, match="std"):
        ff.nn.init.normal((2, 3), std=-1.0)
    with pytest.raises(ValueError, match="mode"):
        ff.nn.init.kaiming_uniform((2, 3), mode="middle")
    with pytest.raises(ValueError, match="nonlinearity"):
        ff.nn.init.kaiming_normal((2, 3), nonlinearity="unknown")
