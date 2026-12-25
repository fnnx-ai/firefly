from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
from examples import lstm, mini_gpt, mlp, native_inference, train_and_resume
from examples.mlp import synthetic_blobs

import firefly as ff
from firefly.ir import OPSET_VERSION
from onnx import AttributeProto, GraphProto, checker, load, load_model_from_string


@dataclass(frozen=True, slots=True)
class _ExampleCase:
    script: str
    required_operators: frozenset[str]
    bundle_tolerance: float


_ROOT = Path(__file__).parents[1]
_CASES = (
    _ExampleCase("mlp", frozenset(("MatMul", "Relu")), 1e-5),
    _ExampleCase(
        "cnn",
        frozenset(
            (
                "BatchNormalization",
                "GlobalAveragePool",
                "MatMulInteger",
                "MaxPool",
                "QLinearConv",
            )
        ),
        3e-2,
    ),
    _ExampleCase(
        "mini_gpt",
        frozenset(("Gather", "MatMul", "Attention", "Gelu", "RMSNormalization")),
        1e-5,
    ),
    _ExampleCase(
        "moe",
        frozenset(
            ("ScatterElements", "TopK", "Where", "CumSum", "ScatterND", "GatherND")
        ),
        1e-5,
    ),
    _ExampleCase("onnx_finetune", frozenset(("Gemm",)), 1e-5),
    _ExampleCase("lstm", frozenset(("Scan", "Sigmoid", "Tanh")), 1e-5),
    _ExampleCase("unet", frozenset(("Conv", "ConvTranspose", "Concat")), 1e-5),
    _ExampleCase("train_and_resume", frozenset(("MatMul", "Relu")), 1e-5),
    _ExampleCase("autoregressive", frozenset(("Loop", "If", "TopK", "ScatterND")), 0.0),
)


def _run_example(
    case: _ExampleCase, output: Path, device: str = "numpy"
) -> dict[str, object]:
    completed = subprocess.run(
        (
            sys.executable,
            str(_ROOT / "examples" / f"{case.script}.py"),
            "--smoke",
            "--device",
            device,
            "--output",
            str(output),
        ),
        cwd=_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert lines, completed.stdout
    return cast(dict[str, object], json.loads(lines[-1]))


def _bundle_operators(path: Path) -> set[str]:
    with tarfile.open(path, "r:") as archive:
        artifact = archive.extractfile("ops_artifacts/model/model.onnx")
        assert artifact is not None
        model = load_model_from_string(artifact.read())
    return _graph_operators(model.graph)


def test_numpy_example_verifies_bundle_without_ort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    path = tmp_path / "mlp.fnnx"
    with patch.object(ff, "load", wraps=ff.load) as load_bundle:
        result = mlp.run(smoke=True, output=path)
    load_bundle.assert_called_once_with(path, parameters="none")
    assert result["bundle_max_abs_error"] == pytest.approx(0.0, abs=1e-5)
    assert cast(float, result["final_loss"]) < cast(float, result["initial_loss"])


def _graph_operators(graph: GraphProto) -> set[str]:
    operators = {node.op_type for node in graph.node}
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == AttributeProto.GRAPH:
                operators.update(_graph_operators(attribute.g))
    return operators


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.script)
def test_reference_example_smoke_mode(
    case: _ExampleCase,
    device: str,
    tmp_path: Path,
) -> None:
    output = tmp_path / f"{case.script}.fnnx"

    result = _run_example(case, output, device)

    assert output.is_file()
    assert cast(float, result["final_loss"]) < cast(float, result["initial_loss"])
    assert cast(float, result["bundle_max_abs_error"]) <= case.bundle_tolerance
    assert case.required_operators <= _bundle_operators(output)
    if case.script == "autoregressive":
        assert result["tokens"] == [4, 3, 2, 1, -1, -1]


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.script)
def test_native_inference_matches_bundle(case: _ExampleCase, tmp_path: Path) -> None:
    if not shutil.which("cc"):
        pytest.skip("native inference requires a C compiler")
    compiler = pytest.importorskip("fnnx.extras.compilers.c")
    bundle = tmp_path / f"{case.script}.fnnx"
    _run_example(case, bundle)
    result = compiler.compile_bundle(bundle, tmp_path / "compiled", prefix="ff_test")
    native = compiler.load_compiled(result.header_path)
    with tarfile.open(bundle) as archive:
        manifest = archive.extractfile("manifest.json")
        assert manifest is not None
        (interface,) = json.load(manifest)["inputs"]
    dtype = np.dtype(interface["dtype"][6:-1])
    shape = tuple(interface["shape"])
    if dtype.kind == "f":
        data = np.random.default_rng(42).normal(size=shape).astype(dtype)
    else:
        data = np.ones(shape, dtype=dtype)
    inputs = {interface["name"]: data}
    model = ff.load(bundle, parameters="none")
    expected = model(**inputs).numpy()
    actual = native.run(inputs)[model.output_names[0]]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=case.bundle_tolerance)
    if case.script == "autoregressive":
        for start in (0, 1, 4, 6, 7):
            prompt = np.array([start], dtype=np.int64)
            countdown = list(range(start, 0, -1))[:6]
            expected_tokens = countdown + [-1] * (6 - len(countdown))
            result_tokens = native.run({"prompt": prompt})[model.output_names[0]]
            np.testing.assert_array_equal(result_tokens, expected_tokens)
            np.testing.assert_array_equal(model(prompt).numpy(), expected_tokens)


def test_mini_gpt_smoke_export_is_static_and_sampling_produces_tokens(
    tmp_path: Path,
) -> None:
    output = tmp_path / "mini_gpt.fnnx"

    result = _run_example(_CASES[2], output)

    with tarfile.open(output, "r:") as archive:
        manifest_file = archive.extractfile("manifest.json")
        assert manifest_file is not None
        manifest = cast(dict[str, Any], json.loads(manifest_file.read()))
    interfaces = (*manifest["inputs"], *manifest["outputs"])
    assert all(
        type(dimension) is int
        for interface in interfaces
        for dimension in interface["shape"]
    )
    assert len(cast(str, result["sample"])) > cast(int, result["context_length"])


def test_onnx_finetune_smoke_writes_checked_round_trip_model(
    tmp_path: Path,
) -> None:
    output = tmp_path / "onnx_finetune.fnnx"

    result = _run_example(_CASES[4], output)

    source = Path(cast(str, result["source_onnx"]))
    trained = Path(cast(str, result["trained_onnx"]))
    assert source.is_file()
    assert trained.is_file()
    for path in (source, trained):
        model = load(path)
        checker.check_model(model, full_check=True)
        assert [(op.domain, op.version) for op in model.opset_import] == [
            ("", OPSET_VERSION)
        ]
    assert result["parameter_names"] == ["weight", "bias"]


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_mini_gpt_cache_matches_full_prefix_and_sliding_window(device: str) -> None:
    with ff.default_device(device):
        ff.manual_seed(67)
        model = mini_gpt.MiniGPT(11, context_length=6, width=8, heads=2)
        model.eval()
        tokens = np.array([[1, 2, 3, 5, 6, 4], [3, 4, 8, 0, 7, 9]], np.int64)
        expected = model(tokens)["logits"].numpy()
        cache = None
        for start, end in [(0, 3), (3, 4), (4, 6)]:
            logits, cache = model.decode(tokens[:, start:end], cache)
            assert cache[0].shape == (2, 2, end, 4)
            assert cache[1].shape == cache[0].shape
            np.testing.assert_allclose(
                logits.numpy(), expected[:, start:end], rtol=1e-5, atol=2e-6
            )
        with pytest.raises(ValueError, match="context length"):
            model.decode(tokens[:, :1], cache)

        vocabulary = tuple("abcdefghijk")
        prompt = tokens[:1, :2]
        generated = prompt[0].tolist()
        for _ in range(9):
            window = np.array([generated[-model.context_length :]], np.int64)
            scores = model(window)["logits"].numpy()
            generated.append(int(scores[0, -1].argmax()))
        assert mini_gpt.sample(model, prompt, vocabulary, 9) == "".join(
            vocabulary[t] for t in generated
        )


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_cached_mlp_example_matches_torch(device: str, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    output = tmp_path / "mlp.fnnx"
    with ff.default_device(device), torch.random.fork_rng():
        ff.manual_seed(mlp._SEED)
        initial = mlp.MLPClassifier().network.state_dict()
        reference = torch.nn.Sequential(
            torch.nn.Linear(2, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)
        )
        reference.load_state_dict(
            {name: torch.from_numpy(value) for name, value in initial.items()}
        )
        optimizer = torch.optim.AdamW(reference.parameters(), lr=0.05, weight_decay=0)
        features, labels = synthetic_blobs(12)
        x, target = torch.from_numpy(features), torch.from_numpy(labels)
        result = mlp.run(smoke=False, output=output, device=device)
        assert result["steps"] == 40
        for step in range(40):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(reference(x), target)
            if step == 0:
                assert result["initial_loss"] == pytest.approx(loss.item(), rel=1e-5)
            torch.autograd.backward(loss)
            optimizer.step()

        logits = reference(x).detach()
        final = torch.nn.functional.cross_entropy(logits, target)
        assert result["final_loss"] == pytest.approx(final.item(), rel=1e-4, abs=1e-6)
        restored = ff.load(output, parameters="none")
        np.testing.assert_allclose(
            restored(features).numpy(), logits.numpy(), rtol=1e-4, atol=1e-5
        )


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_resumed_example_matches_uninterrupted_training(
    device: str, tmp_path: Path
) -> None:
    output = tmp_path / "resume.fnnx"
    result = train_and_resume.run(True, output, device)
    assert Path(str(result["checkpoint"])).is_file()
    assert result["checkpoint_step"] == 4
    assert result["steps"] == 8

    with ff.default_device(device):
        ff.manual_seed(2109)
        features, labels = synthetic_blobs(8)
        model = train_and_resume.Classifier()
        # The initial evaluation also allocates a seed for the Dropout node.
        model.eval()
        initial = ff.cross_entropy(model(features), labels).item()
        assert initial == result["initial_loss"]
        trainer = ff.Trainer(max_epochs=2, logger=ff.ConsoleLogger())
        trainer.fit(model, ff.data.DataLoader((features, labels), batch_size=6))
        model.eval()
        loaded = ff.load(output, parameters="none")
        np.testing.assert_allclose(
            loaded(features).numpy(), model(features).numpy(), rtol=1e-6, atol=1e-6
        )


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_native_inference_example(device: str, tmp_path: Path) -> None:
    if not shutil.which("cc"):
        pytest.skip("native inference requires a C compiler")
    pytest.importorskip("fnnx.extras.compilers.c")
    bundle = tmp_path / "classifier.fnnx"
    result = native_inference.run(True, bundle, device)
    assert bundle.is_file()
    assert Path(str(result["header"])).is_file()
    assert cast(float, result["native_max_abs_error"]) < 1e-5
    assert cast(float, result["accuracy"]) == 1.0


@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_scanned_forecaster_matches_torch_lstm(device: str) -> None:
    torch = pytest.importorskip("torch")
    with ff.default_device(device), torch.random.fork_rng():
        ff.manual_seed(41)
        model = lstm.LSTMForecaster(width=4)
        reference = torch.nn.LSTM(1, model.width, batch_first=True)
        weights = torch.tensor(model.gates.weight.numpy())
        assert model.gates.bias is not None
        assert model.readout.bias is not None
        with torch.no_grad():
            reference.weight_ih_l0.copy_(weights[:, :1])
            reference.weight_hh_l0.copy_(weights[:, 1:])
            reference.bias_ih_l0.copy_(torch.tensor(model.gates.bias.numpy()))
            reference.bias_hh_l0.zero_()

        data = np.random.default_rng(42).standard_normal((2, 32, 1)).astype(np.float32)
        series = ff.Tensor(data, requires_grad=True)
        source = torch.tensor(data, requires_grad=True)
        actual = model(series)
        hidden, _ = reference(source)
        expected = torch.nn.functional.linear(
            hidden,
            torch.tensor(model.readout.weight.numpy()),
            torch.tensor(model.readout.bias.numpy()),
        )
        np.testing.assert_allclose(actual.numpy(), expected.detach().numpy(), atol=1e-6)
        actual.sum().backward()
        expected.sum().backward()
        assert series.grad is not None
        assert model.gates.weight.grad is not None
        np.testing.assert_allclose(series.grad.numpy(), source.grad.numpy(), atol=1e-6)
        gate_grad = torch.cat(
            (reference.weight_ih_l0.grad, reference.weight_hh_l0.grad), dim=1
        )
        np.testing.assert_allclose(
            model.gates.weight.grad.numpy(), gate_grad.numpy(), rtol=1e-5, atol=2e-6
        )
