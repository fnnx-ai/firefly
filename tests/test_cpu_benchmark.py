import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import pytest
from benchmarks import runner
from benchmarks.cpu import _WORKLOADS

import firefly as ff


def test_measure_excludes_warmup_and_reports_time_per_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def step() -> None:
        nonlocal calls
        calls += 1

    clock = iter((0, 6_000_000, 20_000_000, 32_000_000))
    monkeypatch.setattr(runner, "perf_counter_ns", lambda: next(clock))
    samples = runner.measure(step, warmup=4, repeats=2, iterations=3)
    assert calls == 10
    assert samples == [2.0, 4.0]


def test_all_calls_mean_includes_warmup_and_excludes_parity_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # First call 10 ms, parity check 100 ms, warmup 4 ms, two calls 1 ms each.
    clock = iter((0, 10, 110, 114, 116, 116))
    monkeypatch.setattr(runner, "perf_counter_ns", lambda: next(clock) * 1_000_000)
    row = next(
        runner.benchmark(
            "mlp-small", "train", warmup=1, repeats=1, iterations=2, compile_torch=False
        )
    )
    assert row.first_ms == 10.0
    assert row.median_ms == 1.0
    assert row.mean_all_ms == 4.0


def test_benchmark_rejects_mismatched_results() -> None:
    expected = {"weight.grad": np.ones(2, np.float32)}
    with pytest.raises(AssertionError, match="names"):
        runner.check_parity({}, expected)
    for wrong in (
        np.zeros(2, np.float32),
        np.ones(2, np.float64),
        np.ones((), np.float32),
        np.full(2, np.nan, np.float32),
    ):
        with pytest.raises(AssertionError, match=r"weight\.grad"):
            runner.check_parity({"weight.grad": wrong}, expected)


def test_training_benchmark_rejects_drift_after_first_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_step = runner._firefly_step

    def stalled_step(model: ff.nn.Module, x: ff.Tensor, *, graph: bool) -> runner.Step:
        update = make_step(model, x, graph=graph)
        first = True

        def step() -> None:
            nonlocal first
            if first:
                update()
                first = False

        return step

    monkeypatch.setattr(runner, "_firefly_step", stalled_step)
    rows = runner.benchmark(
        "mlp-small", "train", warmup=1, repeats=1, iterations=1, compile_torch=False
    )
    assert next(rows).engine == "torch"
    with pytest.raises(AssertionError, match="weight"):
        next(rows)


def test_compile_failure_is_not_reported_as_eager_performance() -> None:
    with patch(
        "torch.compile", side_effect=RuntimeError("compile failed")
    ) as compile_fn:
        rows = runner.benchmark(
            "mlp-small", "inference", warmup=1, repeats=1, iterations=1
        )
        with pytest.raises(RuntimeError, match="compile failed"):
            list(rows)
        assert compile_fn.call_args.kwargs["backend"] == "inductor"
        assert compile_fn.call_args.kwargs["fullgraph"]


def test_cpu_cli_checks_all_workloads_and_records_results(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.cpu",
            "--no-compile",
            "--warmup",
            "1",
            "--repeats",
            "1",
            "--iterations",
            "1",
            "--json",
            str(output),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=120,
    )
    report = json.loads(output.read_text())
    assert report["metadata"]["threads"] == 1
    assert report["metadata"]["dtype"] == "float32"
    assert report["metadata"]["calls_per_engine"] == 3
    for workload in _WORKLOADS:
        for mode in ("inference", "train"):
            rows = {
                row["engine"]: row
                for row in report["results"]
                if row["workload"] == workload and row["mode"] == mode
            }
            engines = {"torch", "numpy", "ort", "numpy-graph", "ort-graph"}
            assert rows.keys() == engines
            for row in rows.values():
                assert row["shape"] == rows["torch"]["shape"]
                assert len(row["samples_ms"]) == 1
                assert row["median_ms"] == median(row["samples_ms"])
                assert "mean_all_ms" in row
                assert (
                    row["latency_vs_torch"]
                    == row["median_ms"] / rows["torch"]["median_ms"]
                )
