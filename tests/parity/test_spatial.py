from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import firefly as ff
from firefly.ir import Array, Shape
from tests.parity.harness import (
    Tolerance,
    assert_close,
    assert_parameter_gradients,
    copy_module_state,
)

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

_SPATIAL_FLOAT32 = Tolerance(atol=7e-6, rtol=2e-5)


def _assert_forward_and_backward(
    actual: ff.Tensor,
    expected: torch.Tensor,
    *inputs: tuple[ff.Tensor, torch.Tensor],
) -> None:
    assert_close(actual.numpy(), expected.detach().numpy(), tolerance=_SPATIAL_FLOAT32)
    dy = np.random.default_rng(42).normal(size=actual.shape).astype(np.float32)
    actual.backward(dy)
    torch.autograd.backward(expected, torch.from_numpy(dy))
    for value, reference in inputs:
        assert value.grad is not None
        assert reference.grad is not None
        assert_close(
            value.grad.numpy(),
            reference.grad.detach().numpy(),
            tolerance=_SPATIAL_FLOAT32,
        )


def _pair(values: Array) -> tuple[ff.Tensor, torch.Tensor]:
    return (
        ff.tensor(values, requires_grad=True),
        torch.tensor(values, requires_grad=True),
    )


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize(
    ("mode", "shape", "size", "align"),
    [
        ("linear", (2, 3, 5), (9,), False),
        ("linear", (2, 3, 5), (1,), True),
        ("nearest", (2, 3, 5, 6), (7, 3), None),
        ("nearest", (1, 2, 14), (18,), None),
        ("nearest-exact", (1, 2, 4, 5), (2, 7), None),
        ("bilinear", (2, 3, 5, 6), (7, 1), False),
        ("bilinear", (2, 3, 5, 6), (7, 3), True),
        ("bicubic", (2, 1, 5, 6), (8, 3), False),
        ("bicubic", (2, 1, 5, 6), (8, 3), True),
        ("trilinear", (2, 1, 3, 4, 2), (4, 2, 3), False),
        ("trilinear", (2, 1, 3, 4, 2), (4, 2, 3), True),
    ],
)
def test_interpolate(
    device: str, mode: str, shape: Shape, size: Shape, align: bool | None
) -> None:
    with ff.default_device(device):
        image, reference = _pair(
            np.random.default_rng(4).normal(size=shape).astype(np.float32)
        )
        result = ff.nn.functional.interpolate(
            image, size=size, mode=mode, align_corners=align
        )
        expected = torch.nn.functional.interpolate(
            reference, size=size, mode=mode, align_corners=align
        )
        assert [node.op_type for node in result.graph.nodes] == ["Resize"]
        _assert_forward_and_backward(result, expected, (image, reference))


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("recompute", [False, True])
def test_interpolate_scale_factor(device: str, recompute: bool) -> None:
    with ff.default_device(device):
        values = np.random.default_rng(2).normal(size=(2, 3, 4, 5)).astype(np.float32)
        image, reference = _pair(values)
        result = ff.interpolate(
            image,
            scale_factor=(1.625, 0.75),
            mode="bilinear",
            recompute_scale_factor=recompute,
        )
        expected = torch.nn.functional.interpolate(
            reference,
            scale_factor=(1.625, 0.75),
            mode="bilinear",
            recompute_scale_factor=recompute,
        )
        _assert_forward_and_backward(result, expected, (image, reference))


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("padding", ["zeros", "border", "reflection"])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize(
    ("shape", "mode"),
    [
        ((2, 3, 4, 5), "nearest"),
        ((2, 3, 4, 5), "bilinear"),
        ((2, 3, 4, 5), "bicubic"),
        ((2, 2, 3, 4, 1), "bilinear"),
        ((2, 2, 3, 4, 5), "nearest"),
    ],
)
def test_grid_sample(
    device: str, padding: str, align: bool, shape: Shape, mode: str
) -> None:
    rng = np.random.default_rng(18)
    rank = len(shape) - 2
    coords = rng.uniform(-3.2, 3.2, size=(2, *((3,) * rank), rank)).astype(np.float32)
    coords.reshape(-1, rank)[:5] = np.asarray([0, 0, 1, -1, 0.15])[:, None]
    with ff.default_device(device):
        image, image_ref = _pair(rng.normal(size=shape).astype(np.float32))
        grid, grid_ref = _pair(coords)
        prediction = ff.nn.functional.grid_sample(image, grid, mode, padding, align)
        expected = torch.nn.functional.grid_sample(
            image_ref, grid_ref, mode, padding, align
        )
        assert [node.op_type for node in prediction.graph.nodes] == ["GridSample"]
        _assert_forward_and_backward(
            prediction, expected, (image, image_ref), (grid, grid_ref)
        )


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_warp_and_resize_training(device: str) -> None:
    rng = np.random.default_rng(827)
    image = rng.normal(size=(1, 2, 3, 4)).astype(np.float32)
    coords = rng.uniform(-0.9, 0.9, size=(1, 3, 3, 2)).astype(np.float32)
    target = rng.normal(size=(1, 2, 5, 6)).astype(np.float32)
    with ff.default_device(device):
        data, grid = ff.Parameter(image), ff.Parameter(coords)
        source = torch.tensor(image, requires_grad=True)
        reference = torch.tensor(coords, requires_grad=True)
        optimizer = ff.optim.SGD((data, grid), lr=0.03)
        torch_optimizer = torch.optim.SGD((source, reference), lr=0.03)
        for _ in range(30):
            optimizer.zero_grad()
            torch_optimizer.zero_grad()
            output = ff.interpolate(ff.grid_sample(data, grid), (5, 6), mode="bilinear")
            torch_output = torch.nn.functional.interpolate(
                torch.nn.functional.grid_sample(source, reference, align_corners=False),
                (5, 6),
                mode="bilinear",
                align_corners=False,
            )
            loss = ff.mse_loss(output, target)
            torch_loss = torch.nn.functional.mse_loss(
                torch_output, torch.from_numpy(target)
            )
            assert_close(
                loss.numpy(), torch_loss.detach().numpy(), tolerance=_SPATIAL_FLOAT32
            )
            loss.backward()
            torch.autograd.backward(torch_loss)
            optimizer.step()
            torch_optimizer.step()
            assert_close(
                data.numpy(), source.detach().numpy(), tolerance=_SPATIAL_FLOAT32
            )
            assert_close(
                grid.numpy(), reference.detach().numpy(), tolerance=_SPATIAL_FLOAT32
            )


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize(
    ("spatial", "kernel", "stride", "dilation", "groups"),
    [
        ((7,), (3,), (2,), (1,), 4),
        ((6, 8), (3, 2), (2, 3), (2, 1), 2),
        ((5, 6), (2, 3), (1, 1), (1, 1), 1),
        ((4, 3, 5), (2, 2, 3), (2, 1, 1), (1, 2, 1), 2),
    ],
)
def test_convolution_weight_gradient(
    device: str,
    transposed: bool,
    spatial: Shape,
    kernel: Shape,
    stride: Shape,
    dilation: Shape,
    groups: int,
) -> None:
    rng = np.random.default_rng(951)
    channels = 8 if groups == 4 else 6
    filters = (4, channels // groups) if transposed else (channels, 4 // groups)
    rank = len(kernel)
    padding = (1,) * rank
    with ff.default_device(device):
        x, x_ref = _pair(rng.standard_normal((2, 4, *spatial), dtype=np.float32))
        w, w_ref = _pair(rng.standard_normal((*filters, *kernel), dtype=np.float32))
        b, b_ref = _pair(rng.standard_normal((channels,), dtype=np.float32))
        if transposed:
            extra = tuple(step - 1 for step in stride)
            actual = ff.conv_transpose(
                x,
                w,
                b,
                pads=padding * 2,
                strides=stride,
                dilations=dilation,
                group=groups,
                output_padding=extra,
            )
            expected = getattr(torch.nn.functional, f"conv_transpose{rank}d")(
                x_ref, w_ref, b_ref, stride, padding, extra, groups, dilation
            )
        else:
            actual = ff.conv(
                x,
                w,
                b,
                pads=padding * 2,
                strides=stride,
                dilations=dilation,
                group=groups,
            )
            expected = getattr(torch.nn.functional, f"conv{rank}d")(
                x_ref, w_ref, b_ref, stride, padding, dilation, groups
            )
        _assert_forward_and_backward(
            actual, expected, (x, x_ref), (w, w_ref), (b, b_ref)
        )
        assert w.grad is not None
        operations = {node.op_type for node in w.grad.graph.nodes}
        assert "Conv" in operations
        assert "GatherND" not in operations


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("include_pad", [False, True])
@pytest.mark.parametrize("ceil_mode", [False, True])
def test_average_pool_partial_windows(
    device: str, include_pad: bool, ceil_mode: bool
) -> None:
    with ff.default_device(device):
        x, x_ref = _pair(
            np.random.default_rng(340).standard_normal((2, 3, 6, 7), dtype=np.float32)
        )
        actual = ff.average_pool(
            x,
            (3, 2),
            pads=(1, 0, 1, 0),
            strides=(2, 2),
            count_include_pad=include_pad,
            ceil_mode=ceil_mode,
        )
        expected = torch.nn.functional.avg_pool2d(
            x_ref, (3, 2), (2, 2), (1, 0), ceil_mode, include_pad
        )
        _assert_forward_and_backward(actual, expected, (x, x_ref))


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("width", [8, 9])
def test_average_pool_backward_distributes_over_blocks(device: str, width: int) -> None:
    with ff.default_device(device):
        x, x_ref = _pair(
            np.random.default_rng(11).standard_normal(
                (2, 3, 6, width), dtype=np.float32
            )
        )
        actual = ff.average_pool(x, (3, 2), strides=(3, 2))
        expected = torch.nn.functional.avg_pool2d(x_ref, (3, 2))
        _assert_forward_and_backward(actual, expected, (x, x_ref))
        assert x.grad is not None
        assert "MatMul" not in {node.op_type for node in x.grad.graph.nodes}


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_multilayer_cnn_training_with_changing_batches(device: str) -> None:
    torch.manual_seed(337)
    rng = np.random.default_rng(550)
    with ff.default_device(device):
        model = ff.nn.Sequential(
            ff.nn.Conv2d(3, 8, 3, padding=1),
            ff.nn.ReLU(),
            ff.nn.Conv2d(8, 8, 3, padding=1, groups=2),
            ff.nn.AvgPool2d(2),
        )
        reference = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 8, 3, padding=1, groups=2),
            torch.nn.AvgPool2d(2),
        )
        copy_module_state(model, reference)
        optimizer = ff.optim.SGD(model.parameters(), lr=0.03)
        baseline = torch.optim.SGD(reference.parameters(), lr=0.03)
        for step in range(32):
            batch = 1 if step % 5 == 4 else 3
            data = rng.standard_normal((batch, 3, 8, 10), dtype=np.float32)
            optimizer.zero_grad()
            baseline.zero_grad()
            output = model(ff.tensor(data))
            expected = reference(torch.from_numpy(data))
            assert_close(output.numpy(), expected.detach().numpy())
            (output * output).mean().backward()
            torch.autograd.backward(expected.square().mean())
            optimizer.step()
            baseline.step()
            assert_parameter_gradients(model, reference)
            state = model.state_dict()
            for name, value in reference.state_dict().items():
                assert_close(state[name], value.numpy())
