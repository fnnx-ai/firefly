"""Compare Firefly and PyTorch latency on CPU using float32."""

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

_WORKLOADS = ("mlp-small", "mlp-large", "cnn", "attention", "scan")


def positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workloads", nargs="+", choices=_WORKLOADS, default=_WORKLOADS
    )
    parser.add_argument(
        "--mode", choices=("inference", "train", "both"), default="both"
    )
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--warmup", type=positive, default=3)
    parser.add_argument("--repeats", type=positive, default=9)
    parser.add_argument("--iterations", type=positive, default=3)
    parser.add_argument("--no-compile", action="store_true", help="skip TorchInductor")
    parser.add_argument("--json", type=Path, help="write metadata and all samples")
    return parser.parse_args()


def configure_threads(count: int) -> None:
    # BLAS and OpenMP read their thread counts when the libraries load.
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "FIREFLY_ORT_INTRA_OP_THREADS",
    ):
        os.environ[name] = str(count)
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

    import torch

    torch.set_num_threads(count)
    torch.set_num_interop_threads(1)


def cpu_model() -> str:
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return cpu


def main() -> None:
    args = parse_args()
    configure_threads(args.threads)

    from benchmarks.runner import SEED, benchmark

    modes = ("inference", "train") if args.mode == "both" else (args.mode,)
    cpu = cpu_model()
    versions = {name: version(name) for name in ("numpy", "onnxruntime", "torch")}
    versions["python"] = platform.python_version()
    calls = 1 + args.warmup + args.repeats * args.iterations
    metadata = {
        "cpu": cpu,
        "threads": args.threads,
        "versions": versions,
        "dtype": "float32",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "iterations": args.iterations,
        "calls_per_engine": calls,
        "seed": SEED,
    }
    sys.stdout.write(
        f"{cpu} | float32 | {args.threads} thread(s)\n"
        "Latency in ms. First call includes lazy compilation in a shared process. "
        "Disk caches may be warm.\n"
        f"Mean covers all {calls} calls including the first and {args.warmup} warmups. "
        f"Warm median and ratio use {args.repeats} groups of {args.iterations} calls.\n"
        "Inference copies output to NumPy. Graph rows use @ff.graph for the "
        "whole call, including backward and SGD during training.\n"
        "Training repeats one synthetic batch with forward, mean squared output, "
        "backward and SGD. "
        "torch.compile compiles the model.\n\n"
        f"{'workload':<13}{'input':<14}{'mode':<12}{'engine':<17}"
        f"{'first':>11}{'mean (all)':>13}{'warm median':>14}{'warm vs torch':>16}\n"
    )
    results = []
    for workload in args.workloads:
        for mode in modes:
            for row in benchmark(
                workload,
                mode,
                warmup=args.warmup,
                repeats=args.repeats,
                iterations=args.iterations,
                compile_torch=not args.no_compile,
            ):
                if row.engine == "torch":
                    baseline = row.median_ms
                ratio = row.median_ms / baseline
                shape = "x".join(map(str, row.shape))
                sys.stdout.write(
                    f"{workload:<13}{shape:<14}{mode:<12}{row.engine:<17}"
                    f"{row.first_ms:>11.3f}{row.mean_all_ms:>13.4f}"
                    f"{row.median_ms:>14.4f}{ratio:>15.2f}x\n"
                )
                sys.stdout.flush()
                results.append(
                    {
                        **asdict(row),
                        "median_ms": row.median_ms,
                        "latency_vs_torch": ratio,
                    }
                )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps({"metadata": metadata, "results": results}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
