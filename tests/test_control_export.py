import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import firefly as ff
import onnx
from firefly.ir import Array
from tests.parity.harness import assert_close

_WEIGHT = np.asarray([0.75, 0.5], dtype=np.float32)
_INITIAL = np.asarray([0.25, -0.5], dtype=np.float32)
_FEATURES = np.asarray(
    [[2, 1], [-3, 0.5], [2, -1], [1, 4], [0.5, 1], [-0.5, -0.5]],
    dtype=np.float32,
)
_INPUTS = (_FEATURES, -_FEATURES, np.zeros_like(_FEATURES))


class _Conditional(ff.nn.Module):
    weight: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = ff.Parameter(_WEIGHT)

    def forward(self, features: ff.Tensor) -> ff.Tensor:
        return ff.cond(
            features.sum() > 0.0,
            lambda: features * self.weight,
            lambda: features - self.weight,
        )


class _Scan(ff.nn.Module):
    weight: ff.Parameter
    initial: ff.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.weight = ff.Parameter(_WEIGHT)
        self.initial = ff.Parameter(_INITIAL)

    def step(self, state: ff.Tensor, item: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
        updated = state * self.weight + item
        return updated, updated

    def forward(self, features: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
        return ff.scan(self.step, self.initial, features, reverse=True, output_axis=1)


class _Loop(ff.nn.Module):
    weight: ff.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.weight = ff.Parameter(_WEIGHT)

    def forward(self, features: ff.Tensor) -> ff.Tensor:
        state = features.sum(axis=0)

        def step(iteration: ff.Tensor, value: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
            updated = value - self.weight
            return updated.sum() > 2.0, updated

        return ff.loop(step, state, max_steps=3, condition=state.sum() > -1.0)


class _Nested(_Scan):
    def step(self, state: ff.Tensor, item: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
        updated = ff.cond(
            item.sum() > 0.0,
            lambda: state * self.weight + item,
            lambda: state * self.weight - item,
        )
        return updated, updated * 2.0

    def forward(self, features: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
        final, outputs = ff.scan(self.step, self.initial, features)

        def refine(index: ff.Tensor, value: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
            return index < 1, value * self.weight + final

        return ff.loop(refine, final, max_steps=5), outputs


def _reference(model: ff.nn.Module, values: Array) -> tuple[Array, ...]:
    if isinstance(model, _Conditional):
        return (values * _WEIGHT if values.sum() > 0 else values - _WEIGHT,)
    if isinstance(model, _Loop):
        total = values.sum(axis=0)
        if total.sum() > -1:
            for _ in range(3):
                total = total - _WEIGHT
                if total.sum() <= 2:
                    break
        return (total,)
    state = _INITIAL
    history: list[Array] = []
    if isinstance(model, _Nested):
        for item in values:
            state = state * _WEIGHT + (item if item.sum() > 0 else -item)
            history.append(state * 2)
        refined = state
        for _ in range(2):
            refined = refined * _WEIGHT + state
        return refined, np.stack(history)
    for item in values[::-1]:
        state = state * _WEIGHT + item
        history.append(state)
    return state, np.stack(history[::-1], axis=1)


def _operators(graph: onnx.GraphProto) -> Iterator[str]:
    for node in graph.node:
        yield node.op_type
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                yield from _operators(attribute.g)


@pytest.mark.parametrize(
    ("factory", "operators"),
    [
        (_Conditional, ["If"]),
        (_Scan, ["Scan"]),
        (_Loop, ["Loop"]),
        (_Nested, ["Scan", "If", "Loop"]),
    ],
)
def test_control_flow_round_trip(
    tmp_path: Path, factory: type[ff.nn.Module], operators: list[str]
) -> None:
    model = factory().eval()
    path = tmp_path / "model.onnx"
    bundle = tmp_path / "model.fnnx"
    ff.onnx.save(model, path, inputs=_FEATURES)
    proto = onnx.load(path)
    onnx.checker.check_model(proto, full_check=True)
    assert [
        op for op in _operators(proto.graph) if op in {"If", "Scan", "Loop"}
    ] == operators
    ff.save(model, bundle, inputs=_FEATURES, static=True)
    for loader, source in ((ff.onnx.load, path), (ff.load, bundle)):
        loaded = loader(source)
        for values in _INPUTS:
            result = loaded.forward(values)
            outputs = result if isinstance(result, tuple) else (result,)
            for actual, expected in zip(
                outputs, _reference(model, values), strict=True
            ):
                assert_close(actual.numpy(), expected)


@pytest.mark.parametrize("factory", [_Conditional, _Scan, _Loop, _Nested])
def test_exported_control_flow_executes_in_ort(factory: type[ff.nn.Module]) -> None:
    ort = pytest.importorskip("onnxruntime")
    model = factory().eval()
    proto = ff.onnx.export(model, _FEATURES)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        proto.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    for values in _INPUTS:
        outputs = session.run(None, {"features": values})
        for actual, expected in zip(outputs, _reference(model, values), strict=True):
            assert_close(actual, expected)


@pytest.mark.parametrize("factory", [_Conditional, _Scan, _Loop, _Nested])
def test_control_flow_native_inference(
    tmp_path: Path, factory: type[ff.nn.Module]
) -> None:
    compiler = pytest.importorskip("fnnx.extras.compilers.c")
    if shutil.which("cc") is None:
        pytest.skip("native inference requires a C compiler")
    model = factory().eval()
    bundle = tmp_path / "model.fnnx"
    outputs = [f"output_{i}" for i in range(len(_reference(model, _FEATURES)))]
    ff.save(model, bundle, inputs=_FEATURES, output_names=outputs, static=True)
    compiled = compiler.compile_bundle(
        bundle, tmp_path / "compiled", prefix="firefly_control"
    )
    executable = compiler.load_compiled(compiled.header_path)
    for values in _INPUTS:
        result = executable.run({"features": values})
        for name, expected in zip(outputs, _reference(model, values), strict=True):
            assert_close(result[name], expected)


@pytest.mark.parametrize("device", ["numpy", "ort"])
def test_train_after_reloading_shared_nested_captures(
    device: str, tmp_path: Path
) -> None:
    with ff.default_device(device):
        model = _Nested()
        bundle = tmp_path / "nested.fnnx"
        ff.save(model, bundle, inputs=_FEATURES, static=True)
        loaded = ff.load(bundle, parameters=["initial", "weight"])
        assert set(dict(loaded.named_parameters())) == {"initial", "weight"}
        optimizers = [ff.optim.SGD(m.parameters(), lr=0.001) for m in (model, loaded)]
        for i in range(10):
            for m, opt in zip((model, loaded), optimizers, strict=True):
                inputs = ff.Tensor(_INPUTS[i % len(_INPUTS)])
                y, history = m(inputs)
                loss = (y * y).mean() + history.mean()
                loss.backward()
                opt.step()
                opt.zero_grad()
            for name, expected in model.state_dict().items():
                assert_close(loaded.state_dict()[name], expected)


def test_nested_dropout_mode_is_read_from_its_own_graph(tmp_path: Path) -> None:
    class Model(ff.nn.Module):
        def forward(self, x: ff.Tensor) -> ff.Tensor:
            return ff.cond(
                x.sum() > 0, lambda: ff.dropout(x, training=False), lambda: x
            )

    path = tmp_path / "dropout.fnnx"
    ff.save(Model().eval(), path, inputs=_FEATURES, static=True)
    assert_close(ff.load(path)(_FEATURES).numpy(), _FEATURES)


def test_static_empty_scan_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "empty.onnx"
    inputs = np.empty((0, 2), dtype=np.float32)
    ff.onnx.save(_Scan().eval(), path, inputs=inputs)
    proto = onnx.load(path)
    onnx.checker.check_model(proto, full_check=True)
    assert "Scan" not in _operators(proto.graph)
    state, history = ff.onnx.load(path)(inputs)
    np.testing.assert_array_equal(state.numpy(), _INITIAL)
    assert history.numpy().shape == (2, 0)
