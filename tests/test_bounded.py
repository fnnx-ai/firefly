import shutil
from pathlib import Path

import numpy as np
import pytest

import firefly as ff
import onnx
from firefly.backends import get_backend
from firefly.ir import Array

type State = tuple[ff.Tensor, ff.Tensor]


@pytest.mark.parametrize("device", ["numpy", "ort"])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_logical_prefix_and_functional_block_writes(device: str, axis: int) -> None:
    data = np.arange(60, dtype=np.float32).reshape(5, 3, 4)
    with ff.default_device(device):
        x = ff.Tensor(np.moveaxis(data, 0, axis))
        prefix = ff.BoundedTensor(storage=x, length=2, axis=axis)
        mask_shape = [1, 1, 1]
        mask_shape[axis] = 5
        assert prefix.capacity == 5
        assert prefix.mask().shape == tuple(mask_shape)
        assert prefix.mask().dtype == ff.bool
        expected = data.copy()
        expected[2:] = -1
        np.testing.assert_array_equal(
            prefix.masked(-1).numpy(), np.moveaxis(expected, 0, axis)
        )
        np.testing.assert_array_equal(prefix[0].numpy(), data[0])
        np.testing.assert_array_equal(prefix[-1].numpy(), data[1])
        for invalid in [-3, 2, 55]:
            np.testing.assert_array_equal(prefix.at(ff.Tensor(invalid), 7).numpy(), 7)
            np.testing.assert_array_equal(
                prefix.update(invalid, data[3]).storage.numpy(), x.numpy()
            )

        updated = prefix.update(-1, np.moveaxis(data[2:4], 0, axis))
        assert updated.length.item() == 2
        expected = data.copy()
        expected[1] = data[2]
        np.testing.assert_array_equal(
            updated.storage.numpy(), np.moveaxis(expected, 0, axis)
        )
        appended = updated.append(data[4]).append(np.moveaxis(data, 0, axis))
        assert appended.axis == axis % x.ndim
        assert appended.length.item() == 5
        expected[2] = data[4]
        expected[3:] = data[:2]
        np.testing.assert_array_equal(
            appended.append(data[0]).storage.numpy(), np.moveaxis(expected, 0, axis)
        )
        np.testing.assert_array_equal(
            prefix.storage.numpy(), np.moveaxis(data, 0, axis)
        )


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_scalar_items_and_empty_prefix(device: str) -> None:
    with ff.default_device(device):
        empty = ff.BoundedTensor(ff.Tensor([9, 8, 7]), 0)
        assert empty[-1].item() == 0
        assert empty.append([]) is empty
        assert empty.update(0, 10).length.item() == 0
        growing = empty.append(2).append([3, 5, 6, 8])
        assert growing.length.item() == 3
        np.testing.assert_array_equal(growing.storage.numpy(), [2, 3, 5])
        assert growing.update(ff.Tensor(-2), 11)[1].item() == 11
        with pytest.raises(TypeError):
            iter(growing)


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_runtime_bounds_reuse_one_executable(device: str) -> None:
    with ff.default_device(device):
        ff.clear_cache()
        backend = get_backend(device)
        before = backend.compile_count
        for n in [-1, 0, 1, 2, 3, 20]:
            state = ff.BoundedTensor(ff.Tensor([2, 4, 6]), ff.Tensor(n, dtype=ff.int32))
            assert state.length.dtype == ff.int64
            result = state.append(9)
            actual = ff.eval(result.masked(), result.length, result[-1])
            expected = ([2, 4, 6][: max(0, n)] + [9])[:3]
            assert isinstance(actual, tuple)
            np.testing.assert_array_equal(
                actual[0], expected + [0] * (3 - len(expected))
            )
            assert actual[1].item() == len(expected)
            assert actual[2].item() == expected[-1]
        assert backend.compile_count == before + 1


def test_bounded_tensor_validation() -> None:
    storage = ff.Tensor(np.zeros((2, 4), dtype=np.float32))
    for length in [-1, 3]:
        with pytest.raises(ValueError, match="length"):
            ff.BoundedTensor(storage, length)
    invalid: list[ff.Tensor | int] = [
        ff.Tensor([1]),
        ff.Tensor(1.0),
        ff.Tensor(True),
        True,
    ]
    for wrong in invalid:
        with pytest.raises(TypeError, match="length"):
            ff.BoundedTensor(storage, wrong)
    with pytest.raises(ValueError, match="axis"):
        ff.BoundedTensor(storage, 0, axis=-3)
    with pytest.raises(ValueError, match="positive capacity"):
        ff.BoundedTensor(ff.Tensor(np.empty((0, 2))), 0)
    with pytest.raises(ValueError, match="placement"):
        ff.BoundedTensor(storage, ff.Tensor(1, device="ort"))
    cache = ff.BoundedTensor(storage, 1)
    with pytest.raises(TypeError, match="index"):
        cache.at(ff.Tensor([0]))
    with pytest.raises(ValueError, match="shape"):
        cache.append([1.0, 2.0])
    with pytest.raises(ValueError, match="dtype"):
        cache.update(0, ff.arange(4))


class _Cache(ff.nn.Module):
    def forward(
        self, storage: ff.Tensor, length: ff.Tensor, items: ff.Tensor
    ) -> tuple[ff.Tensor, ff.Tensor, ff.Tensor]:
        def append(index: ff.Tensor, state: State) -> tuple[ff.Tensor, State]:
            cache = ff.BoundedTensor(*state, axis=1).append(items[index])
            return cache.length < cache.capacity, cache.state

        state = ff.loop(append, (storage, length), max_steps=items.shape[0])
        result = ff.BoundedTensor(*state, axis=1)
        return result.masked(-1), result.length, result[-1]


def _inputs(n: int) -> dict[str, Array]:
    return {
        "storage": np.arange(20, dtype=np.float32).reshape(2, 5, 2),
        "length": np.asarray(n, dtype=np.int64),
        "items": np.arange(12, dtype=np.float32).reshape(3, 2, 2),
    }


def _reference(n: int) -> tuple[Array, Array, Array]:
    inputs = _inputs(n)
    result = inputs["storage"].copy()
    length = min(n + 3, 5)
    result[:, n:length] = inputs["items"][: length - n].transpose(1, 0, 2)
    result[:, length:] = -1
    return result, np.asarray(length, dtype=np.int64), result[:, length - 1]


def test_bounded_loop_round_trip_declares_intermediate_shapes(tmp_path: Path) -> None:
    model = _Cache().eval()
    path = tmp_path / "cache.onnx"
    ff.onnx.save(model, path, _inputs(2))
    proto = onnx.load(path)
    onnx.checker.check_model(proto, full_check=True)
    loop = next(n for n in proto.graph.node if n.op_type == "Loop")
    assert {v.name for v in proto.graph.value_info} == set(loop.output)
    loaded = ff.onnx.load(path, parameters="none")
    for n in [0, 1, 4, 5]:
        actual = loaded(**_inputs(n))
        for value, expected in zip(actual, _reference(n), strict=True):
            np.testing.assert_array_equal(value.numpy(), expected)


def test_bounded_loop_native_inference(tmp_path: Path) -> None:
    compiler = pytest.importorskip("fnnx.extras.compilers.c")
    if not shutil.which("cc"):
        pytest.skip("native inference requires a C compiler")
    bundle = tmp_path / "cache.fnnx"
    names = ["masked", "size", "last"]
    ff.save(_Cache().eval(), bundle, _inputs(1), output_names=names, static=True)
    result = compiler.compile_bundle(bundle, tmp_path / "compiled", prefix="ff_cache")
    native = compiler.load_compiled(result.header_path)
    for n in [0, 2, 3, 5]:
        outputs = native.run(_inputs(n))
        for name, expected in zip(names, _reference(n), strict=True):
            np.testing.assert_array_equal(outputs[name], expected)
