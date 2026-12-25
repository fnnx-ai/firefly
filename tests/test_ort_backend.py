from __future__ import annotations

from importlib.util import find_spec
from typing import Protocol, cast

import numpy as np
import pytest

import firefly as ff
from firefly.backends import (
    BackendCapabilityError,
    BackendExecutionError,
    OrtBackend,
    get_backend,
    ort as ort_backend,
)
from firefly.ir import Array, Graph, Initializer, Node, Value
from tests.test_numpy_backend import _CASES, _graph_for, _reference_outputs

if find_spec("onnxruntime") is None:
    pytest.skip("ORT backend tests require the 'ort' extra", allow_module_level=True)


class _OrtValue(Protocol):
    def device_name(self) -> str: ...


def _simple_graph() -> tuple[Graph, dict[str, Array]]:
    input_value = Value("input", ff.float32, (2, 3))
    weight = Initializer.from_array(
        "weight",
        np.arange(12, dtype=np.float32).reshape(3, 4) / 7,
    )
    hidden = Value("hidden", ff.float32, (2, 4))
    output = Value("output", ff.float32, (2, 4))
    graph = Graph(
        inputs=(input_value,),
        initializers=(weight,),
        nodes=(
            Node("MatMul", (input_value, weight.value), (hidden,), name="projection"),
            Node("Relu", (hidden,), (output,), name="activation"),
        ),
        outputs=(output,),
    )
    feeds = {
        "input": np.linspace(-1.0, 1.0, 6, dtype=np.float32).reshape(2, 3),
    }
    return graph, feeds


def _train_step(
    parameter: ff.Parameter,
    optimizer: ff.optim.SGD,
    target: ff.Tensor,
) -> None:
    loss = ff.reduce_sum((parameter - target) ** 2)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()


def test_ort_backend_registers_and_becomes_the_default() -> None:
    backend = get_backend("ort")

    assert isinstance(backend, OrtBackend)
    assert ff.get_default_device() == ff.Placement("ort", "cpu")
    assert "cpu" in backend.capabilities.devices


def test_ort_checks_available_providers_once_per_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = OrtBackend()
    calls = 0

    def available_providers() -> list[str]:
        nonlocal calls
        calls += 1
        return ["CPUExecutionProvider"]

    monkeypatch.setattr(
        backend._runtime, "get_available_providers", available_providers
    )
    backend.store(np.ones(2, dtype=np.float32))
    backend.store(np.zeros(4, dtype=np.int64))
    assert backend.capabilities.devices == {"cpu"}
    assert calls == 1


@pytest.mark.parametrize("op_type", sorted(_CASES))
def test_ort_matches_onnx_for_profile_operator(op_type: str) -> None:
    case = _CASES[op_type]
    expected = _reference_outputs(op_type, case)
    graph, feeds = _graph_for(op_type, case, expected)
    backend = OrtBackend()
    inputs = {name: backend.store(value) for name, value in feeds.items()}
    actual = backend.execute(backend.compile(graph), inputs)
    for output, reference in zip(actual, expected, strict=True):
        array = backend.to_numpy(output)
        if reference.dtype.kind == "f":
            np.testing.assert_allclose(array, reference, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(array, reference)


def test_ort_supports_float64_for_available_kernels() -> None:
    data = np.asarray([[1.25, -2.0], [1.0, 0.125]], dtype=np.float64)
    value = ff.tensor(data, device="ort:cpu")
    result = (value @ value).numpy()

    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, data @ data)


def test_missing_kernel_identifies_the_exported_node_and_reference_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = OrtBackend()
    source = Value("input", ff.float64, (2,))
    hidden = Value("hidden", ff.float64, (2,))
    result = Value("result", ff.float64, (2,))
    graph = Graph(
        inputs=(source,),
        initializers=(),
        nodes=(
            Node("Relu", (source,), (hidden,), name="unrelated"),
            Node("Erf", (hidden,), (result,), module_path="activation"),
        ),
        outputs=(result,),
    )

    def missing_kernel(*args: object, **kwargs: object) -> None:
        raise RuntimeError(
            "Could not find an implementation for Erf(13) "
            "node with name 'activation/Erf'"
        )

    monkeypatch.setattr(backend._runtime, "InferenceSession", missing_kernel)
    with pytest.raises(BackendCapabilityError) as failure:
        backend.compile(graph)

    message = str(failure.value)
    assert "activation/Erf" in message
    assert "float64" in message
    assert "ort:cpu" in message
    assert 'ff.default_device("numpy")' in message
    assert "unrelated" not in message
    assert isinstance(failure.value.__cause__, RuntimeError)
    assert backend.compile_count == 0


@pytest.mark.parametrize(("setting", "expected"), [(None, 1), ("2", 2)])
def test_ort_session_thread_budget(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, expected: int
) -> None:
    if setting is None:
        monkeypatch.delenv("FIREFLY_ORT_INTRA_OP_THREADS", raising=False)
    else:
        monkeypatch.setenv("FIREFLY_ORT_INTRA_OP_THREADS", setting)

    backend = OrtBackend()
    graph, _ = _simple_graph()
    session = backend.compile(graph)._session
    options = session.get_session_options()
    assert options.intra_op_num_threads == expected


@pytest.mark.parametrize("setting", ["0", "-1", "many"])
def test_invalid_ort_thread_budget(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    monkeypatch.setenv("FIREFLY_ORT_INTRA_OP_THREADS", setting)
    graph, _ = _simple_graph()
    with pytest.raises(BackendCapabilityError, match="FIREFLY_ORT_INTRA_OP_THREADS"):
        OrtBackend().compile(graph)


def test_ort_passthrough_output_keeps_owning_input_alive() -> None:
    backend = OrtBackend()
    value = Value("mask", ff.bool, (4,))
    executable = backend.compile(Graph((value,), (value,), ()))
    storage = backend.store(np.asarray([True, False, False, True]))
    (result,) = backend.execute(executable, {"mask": storage})
    assert result is storage


def test_ort_storage_and_execution_stay_in_ort_values() -> None:
    backend = cast(OrtBackend, get_backend("ort"))
    graph, feeds = _simple_graph()
    source = feeds["input"]
    stored = backend.store(source)
    source[0, 0] = 99

    executable = backend.compile(graph)
    outputs = backend.execute(executable, {"input": stored})

    assert cast(_OrtValue, stored).device_name() == "cpu"
    assert cast(_OrtValue, outputs[0]).device_name() == "cpu"
    assert backend.to_numpy(stored)[0, 0] != 99

    report = ff.testing.compare_backends(
        graph,
        {"input": backend.to_numpy(stored)},
        tolerance=1e-5,
    )
    assert report.passed
    assert report.reference_placement == "numpy"
    assert report.outputs[0].output_name == "output"
    assert report.outputs[0].placement == "ort:cpu"
    assert report.outputs[0].max_abs_difference <= 1e-5


def test_ort_execution_supports_values_without_dlpack_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = cast(OrtBackend, get_backend("ort"))
    graph, feeds = _simple_graph()
    stored = backend.store(feeds["input"])

    monkeypatch.setattr(ort_backend, "_storage_device_id", lambda storage: None)
    outputs = backend.execute(backend.compile(graph), {"input": stored})

    assert cast(_OrtValue, outputs[0]).device_name() == "cpu"


def test_ort_transfer_owns_storage_and_rejects_unavailable_cuda() -> None:
    backend = cast(OrtBackend, get_backend("ort"))
    stored = backend.store(np.arange(6, dtype=np.float32).reshape(2, 3))
    transferred = backend.transfer(stored, device="cpu")
    first_copy = backend.to_numpy(stored)
    first_copy[0, 0] = 99

    assert backend.to_numpy(transferred)[0, 0] != 99
    if "cuda" not in backend.capabilities.devices:
        with pytest.raises(BackendCapabilityError, match="cuda.*available"):
            backend.transfer(stored, device="cuda")


@pytest.mark.parametrize(
    ("feeds", "message"),
    [
        ({}, "missing input 'input'"),
        (
            {
                "input": np.ones((2, 3), dtype=np.float32),
                "extra": np.ones((2, 3), dtype=np.float32),
            },
            "unexpected input 'extra'",
        ),
        ({"input": np.ones((3, 2), dtype=np.float32)}, "OrtValue"),
    ],
)
def test_ort_execute_validates_runtime_inputs(
    feeds: dict[str, Array],
    message: str,
) -> None:
    backend = cast(OrtBackend, get_backend("ort"))
    graph, _ = _simple_graph()
    executable = backend.compile(graph)
    stored = {
        name: value
        if name == "input" and value.shape == (3, 2)
        else backend.store(value)
        for name, value in feeds.items()
    }

    with pytest.raises(BackendExecutionError, match=message):
        backend.execute(executable, stored)


def test_training_step_matches_numpy_and_reuses_sessions() -> None:
    initial = np.asarray([0.75, -1.25, 0.5], dtype=np.float32)
    target_values = np.asarray([0.1, -0.2, 0.3], dtype=np.float32)
    numpy_parameter = ff.Parameter(initial, device="numpy")
    ort_parameter = ff.Parameter(initial, device="ort:cpu")
    numpy_optimizer = ff.optim.SGD((numpy_parameter,), lr=0.05, momentum=0.9)
    ort_optimizer = ff.optim.SGD((ort_parameter,), lr=0.05, momentum=0.9)

    _train_step(
        numpy_parameter,
        numpy_optimizer,
        ff.tensor(target_values, device="numpy"),
    )
    _train_step(
        ort_parameter,
        ort_optimizer,
        ff.tensor(target_values, device="ort:cpu"),
    )

    np.testing.assert_allclose(
        ort_parameter.numpy(),
        numpy_parameter.numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    parameter_leaf = ort_parameter._expression.leaf
    momentum = next(iter(ort_optimizer._momentum_buffers.values()))
    momentum_leaf = momentum._expression.leaf
    assert parameter_leaf is not None
    assert momentum_leaf is not None
    assert cast(_OrtValue, parameter_leaf.storage).device_name() == "cpu"
    assert cast(_OrtValue, momentum_leaf.storage).device_name() == "cpu"

    ff.manual_seed(1401)
    backend = cast(OrtBackend, get_backend("ort"))
    parameter = ff.Parameter(initial, device="ort:cpu")
    target = ff.tensor(target_values, device="ort:cpu")
    optimizer = ff.optim.SGD((parameter,), lr=0.05, momentum=0.9)
    before = backend.compile_count

    _train_step(parameter, optimizer, target)
    compiled = backend.compile_count
    assert compiled == before + 1

    for step in range(10):
        if step == 4:
            optimizer.lr = 0.01
        _train_step(parameter, optimizer, target)

    assert backend.compile_count == compiled


def test_seeded_dropout_stream_advances_and_restarts_reproducibly() -> None:
    data = np.ones((32, 32), dtype=np.float32)
    backend = cast(OrtBackend, get_backend("ort"))
    ff.manual_seed(1402)
    before = backend.compile_count

    first = ff.dropout(
        ff.tensor(data, device="ort:cpu"),
        probability=0.4,
        training=True,
    ).numpy()
    second = ff.dropout(
        ff.tensor(data, device="ort:cpu"),
        probability=0.4,
        training=True,
    ).numpy()

    assert not np.array_equal(first, second)
    assert backend.compile_count == before + 1

    ff.manual_seed(1402)
    repeated = ff.dropout(
        ff.tensor(data, device="ort:cpu"),
        probability=0.4,
        training=True,
    ).numpy()

    np.testing.assert_array_equal(repeated, first)
    assert backend.compile_count == before + 2


def test_compare_backends_reports_a_perturbed_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph, feeds = _simple_graph()
    backend = cast(OrtBackend, get_backend("ort"))
    to_numpy = backend.to_numpy

    def perturbed(storage: object) -> Array:
        return to_numpy(storage) + np.asarray(0.25, dtype=np.float32)

    monkeypatch.setattr(backend, "to_numpy", perturbed)
    report = ff.testing.compare_backends(
        graph,
        feeds,
        tolerance=1e-5,
    )

    assert not report.passed
    assert len(report.outputs) == 1
    assert report.outputs[0].max_abs_difference == pytest.approx(0.25)
    assert not report.outputs[0].passed


def test_cuda_execution_matches_numpy_when_provider_is_available() -> None:
    backend = cast(OrtBackend, get_backend("ort"))
    if "cuda" not in backend.capabilities.devices:
        pytest.skip("CUDAExecutionProvider is not available")
    graph, feeds = _simple_graph()

    report = ff.testing.compare_backends(
        graph,
        feeds,
        ("numpy", "ort:cuda"),
        tolerance=1e-5,
    )

    assert report.passed
