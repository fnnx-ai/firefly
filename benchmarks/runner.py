from collections.abc import Callable, Iterator
from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

import firefly as ff
from benchmarks.workloads import build
from firefly.ir import Array

SEED = 42

type Step = Callable[[], Array | None]
type Snapshot = dict[str, Array]


@dataclass(frozen=True)
class Measurement:
    workload: str
    shape: tuple[int, ...]
    mode: str
    engine: str
    first_ms: float
    mean_all_ms: float
    samples_ms: list[float]

    @property
    def median_ms(self) -> float:
        return median(self.samples_ms)


def _torch_step(model: torch.nn.Module, x: torch.Tensor, compiled: bool) -> Step:
    forward = (
        torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
        if compiled
        else model
    )
    if not model.training:
        return lambda: forward(x).numpy().copy()

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    def update() -> None:
        optimizer.zero_grad(set_to_none=True)
        y = forward(x)
        (y * y).mean().backward()
        optimizer.step()

    return update


def _firefly_step(model: ff.nn.Module, x: ff.Tensor, *, graph: bool = False) -> Step:
    if not model.training:
        forward = ff.graph(model) if graph else model
        return lambda: forward(x).numpy()

    optimizer = ff.optim.SGD(model.parameters(), lr=0.01)

    def update(batch: ff.Tensor) -> None:
        optimizer.zero_grad()
        y = model(batch)
        (y * y).mean().backward()
        optimizer.step()

    train_step = ff.graph(update) if graph else update
    return lambda: train_step(x)


def _snapshot(model: ff.nn.Module | torch.nn.Module, output: Array | None) -> Snapshot:
    if output is not None:
        return {"output": output}
    result: Snapshot = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise AssertionError(f"Missing gradient for {name}")
        for key, tensor in ((name, parameter), (f"{name}.grad", parameter.grad)):
            if isinstance(tensor, torch.Tensor):
                result[key] = tensor.detach().numpy().copy()
            else:
                result[key] = tensor.numpy()
    return result


def check_parity(actual: Snapshot, expected: Snapshot) -> None:
    if actual.keys() != expected.keys():
        raise AssertionError("Mismatched outputs or parameter names")
    for key, value in actual.items():
        if not np.isfinite(value).all():
            raise AssertionError(f"Nonfinite result for {key}")
        np.testing.assert_allclose(
            value,
            expected[key],
            rtol=1e-4,
            atol=1e-5,
            equal_nan=False,
            strict=True,
            err_msg=key,
        )


def measure(step: Step, *, warmup: int, repeats: int, iterations: int) -> list[float]:
    for _ in range(warmup):
        step()
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for _ in range(iterations):
            step()
        samples.append((perf_counter_ns() - start) / iterations / 1e6)
    return samples


def benchmark(
    workload: str,
    mode: str,
    *,
    warmup: int,
    repeats: int,
    iterations: int,
    compile_torch: bool = True,
) -> Iterator[Measurement]:
    if mode not in ("inference", "train"):
        raise ValueError(f"Unknown benchmark mode {mode!r}")
    training = mode == "train"
    engines = ["torch", "numpy", "ort", "numpy-graph", "ort-graph"]
    if compile_torch:
        engines.append("torch.compile")

    reference = None
    final_reference = None
    for engine in engines:
        placement = "ort:cpu" if engine.startswith("ort") else "numpy"
        torch.manual_seed(SEED)
        ff.manual_seed(SEED)
        with ff.default_device(placement), torch.inference_mode(not training):
            case = build(workload)
            data = np.random.default_rng(SEED).standard_normal(
                case.shape, dtype=np.float32
            )
            model: torch.nn.Module | ff.nn.Module
            if engine.startswith("torch"):
                model = case.torch_model.train(training)
                step = _torch_step(
                    model, torch.from_numpy(data), engine == "torch.compile"
                )
            else:
                model = case.firefly.train(training)
                model.load_state_dict(
                    {k: v.numpy() for k, v in case.torch_model.state_dict().items()}
                )
                x = ff.Tensor(data)
                step = _firefly_step(model, x, graph=engine.endswith("-graph"))

            start = perf_counter_ns()
            output = step()
            first_ms = (perf_counter_ns() - start) / 1e6
            snapshot = _snapshot(model, output)
            if reference is None:
                reference = snapshot
            else:
                check_parity(snapshot, reference)
            start = perf_counter_ns()
            samples = measure(
                step, warmup=warmup, repeats=repeats, iterations=iterations
            )
            total_ms = first_ms + (perf_counter_ns() - start) / 1e6
            mean_all_ms = total_ms / (1 + warmup + repeats * iterations)
            if training:
                final = _snapshot(model, None)
                if final_reference is None:
                    final_reference = final
                else:
                    check_parity(final, final_reference)
        yield Measurement(
            workload, case.shape, mode, engine, first_ms, mean_all_ms, samples
        )
