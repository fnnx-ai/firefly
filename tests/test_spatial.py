import shutil
from pathlib import Path

import numpy as np
import pytest

import firefly as ff
import onnx
from firefly.ir import Shape


class _Warp(ff.nn.Module):
    def forward(self, image: ff.Tensor, grid: ff.Tensor) -> ff.Tensor:
        warped = ff.grid_sample(image, grid, padding_mode="reflection")
        return ff.interpolate(warped, size=(5, 6), mode="bilinear")


def test_warp_round_trip_preserves_dynamic_batch_and_gradients(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    model = _Warp().eval()
    image = rng.normal(size=(1, 2, 4, 3)).astype(np.float32)
    grid = rng.uniform(-1.3, 1.3, size=(1, 3, 2, 2)).astype(np.float32)
    path = tmp_path / "warp.onnx"
    ff.onnx.save(
        model,
        path,
        inputs=(image, grid),
        dynamic_axes={name: {0: "batch"} for name in ("image", "grid", "output")},
    )
    exported = onnx.load(path)
    onnx.checker.check_model(exported, full_check=True)
    assert [node.op_type for node in exported.graph.node] == ["GridSample", "Resize"]
    imported = ff.onnx.load(path)
    x = ff.tensor(np.repeat(image, 3, axis=0), requires_grad=True)
    coords = ff.tensor(np.repeat(grid, 3, axis=0), requires_grad=True)
    expected = model.forward(x, coords)
    actual = imported.forward(x, coords)
    assert isinstance(actual, ff.Tensor)
    assert actual.shape == (3, 2, 5, 6)
    np.testing.assert_allclose(actual.numpy(), expected.numpy())
    actual.sum().backward()
    assert x.grad is not None
    assert coords.grad is not None
    for gradient in (x.grad, coords.grad):
        onnx.checker.check_model(
            ff.onnx.to_model_proto(gradient.graph), full_check=True
        )
        assert np.isfinite(gradient.numpy()).all()


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_resize_uses_selected_axes_and_accumulates_repeats(device: str) -> None:
    with ff.default_device(device):
        x = ff.tensor(
            np.arange(6, dtype=np.float32).reshape(1, 1, 2, 3), requires_grad=True
        )
        y = ff.resize(
            x,
            sizes=(6,),
            axes=(-1,),
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )
        np.testing.assert_array_equal(y.numpy(), np.repeat(x.numpy(), 2, axis=-1))
        y.sum().backward()
        assert x.grad is not None
        np.testing.assert_array_equal(x.grad.numpy(), np.full(x.shape, 2, np.float32))


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_grid_gradient_changes_with_coordinate_values(device: str) -> None:
    with ff.default_device(device):
        x = ff.tensor(np.arange(4, dtype=np.float64).reshape(1, 1, 2, 2))
        for value in (0.25, 1.5):
            grid = ff.tensor(
                np.full((1, 1, 1, 2), value, np.float64), requires_grad=True
            )
            out = ff.grid_sample(x, grid, padding_mode="border", align_corners=True)
            out.sum().backward()
            assert grid.grad is not None
            expected = [0.5, 1.0] if value == 0.25 else [0.0, 0.0]
            np.testing.assert_allclose(grid.grad.numpy().reshape(2), expected)


def test_invalid_interpolation_arguments() -> None:
    image = np.zeros((1, 2, 3, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="exactly one"):
        ff.interpolate(image, 5, 0.5)
    with pytest.raises(ValueError, match="exactly one"):
        ff.resize(image)
    with pytest.raises(ValueError, match="align_corners"):
        ff.interpolate(image, 3, mode="nearest", align_corners=True)
    with pytest.raises(ValueError, match="Unsupported mode"):
        ff.interpolate(image, 4, mode="trilinear")
    with pytest.raises(ValueError, match="recompute_scale_factor"):
        ff.interpolate(image, 3, recompute_scale_factor=True)
    with pytest.raises(ValueError, match="positive finite"):
        ff.interpolate(image, scale_factor=(1.0, float("nan")))
    with pytest.raises(ValueError, match="positive"):
        ff.interpolate(image, scale_factor=0.1)
    with pytest.raises(TypeError, match="integers"):
        ff.interpolate(image, size=(True, False))
    with pytest.raises(ValueError, match="one element per axis"):
        ff.interpolate(image, size=(2, 3, 4))
    with pytest.raises(ValueError, match="unique"):
        ff.resize(image, sizes=(2, 3), axes=(2, -2))


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((1, 1, 2), "rank"),
        ((1, 2, 2, 3), "coordinate"),
        ((2, 2, 2, 2), "batch"),
        ((1, 0, 2, 2), "positive"),
    ],
)
def test_invalid_grid(shape: Shape, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ff.grid_sample(np.ones((1, 1, 2, 4)), np.ones(shape))


def test_grid_rejects_mismatched_dtypes_and_invalid_modes() -> None:
    image = np.zeros((1, 1, 2, 3), np.float32)
    grid = np.zeros((1, 1, 1, 2), np.float64)
    with pytest.raises(ValueError, match="matching"):
        ff.grid_sample(image, grid)
    with pytest.raises(ValueError, match="padding_mode"):
        ff.grid_sample(image, grid.astype(np.float32), padding_mode="replicate")
    with pytest.raises(ValueError, match="rank 4"):
        ff.grid_sample(np.ones((1, 1, 2, 3, 4)), np.ones((1, 1, 1, 1, 3)), "bicubic")


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_nearest_grid_rounds_before_reflection(device: str) -> None:
    with ff.default_device(device):
        image = ff.tensor(
            np.arange(4, dtype=np.float32).reshape(1, 1, 1, 4), requires_grad=True
        )
        grid = np.asarray([[[[1.5, 0.0], [2.0, 0.0], [2.5, 0.0]]]], np.float32)
        y = ff.grid_sample(image, grid, "nearest", "reflection")
        np.testing.assert_array_equal(y.numpy().reshape(-1), [3.0, 1.0, 1.0])
        y.sum().backward()
        assert image.grad is not None
        np.testing.assert_array_equal(image.grad.numpy().reshape(-1), [0, 2, 0, 1])


def test_native_warp(tmp_path: Path) -> None:
    compiler = pytest.importorskip("fnnx.extras.compilers.c")
    if shutil.which("cc") is None:
        pytest.skip("native inference requires a C compiler")
    rng = np.random.default_rng(42)
    model = _Warp().eval()
    image = rng.normal(size=(1, 2, 4, 3)).astype(np.float32)
    grid = rng.uniform(-1.3, 1.3, size=(1, 3, 2, 2)).astype(np.float32)
    path = tmp_path / "warp.fnnx"
    ff.save(model, path, (image, grid), static=True)
    artifact = compiler.compile_bundle(path, tmp_path / "compiled", prefix="warp")
    native = compiler.load_compiled(artifact.header_path)
    for coords in (grid, -grid):
        actual = native.run({"image": image, "grid": coords})["output"]
        expected = model.forward(ff.tensor(image), ff.tensor(coords)).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_resize_halfway_coordinates_round_to_larger_index(device: str) -> None:
    with ff.default_device(device):
        image = ff.tensor(
            np.arange(6, dtype=np.float32).reshape(1, 1, 6), requires_grad=True
        )
        result = ff.interpolate(image, 37, mode="nearest-exact")
        # At output 18 the exact source position is 2.5. PyTorch's float32
        # scale can round just below the tie for this particular ratio.
        expected = ((2 * np.arange(37) + 1) * 6) // (2 * 37)
        np.testing.assert_array_equal(result.numpy().reshape(-1), expected)
        result.sum().backward()
        assert image.grad is not None
        np.testing.assert_array_equal(
            image.grad.numpy().reshape(-1), np.bincount(expected)
        )
