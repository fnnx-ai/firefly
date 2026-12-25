from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

import firefly as ff
from examples._shared import (
    emit_result,
    parse_arguments,
    save_and_verify,
)

type FloatArray = npt.NDArray[np.float32]
type IntArray = npt.NDArray[np.int64]

_SEED = 2101


class MLPClassifier(ff.nn.Module):
    network: ff.nn.Sequential

    def __init__(self) -> None:
        super().__init__()
        self.network = ff.nn.Sequential(
            ff.nn.Linear(2, 8),
            ff.nn.ReLU(),
            ff.nn.Linear(8, 3),
        )

    def forward(self, features: ff.Tensor | npt.ArrayLike) -> dict[str, ff.Tensor]:
        return {"logits": cast(ff.Tensor, self.network(features))}


def synthetic_blobs(samples_per_class: int = 8) -> tuple[FloatArray, IntArray]:
    random = np.random.default_rng(_SEED)
    centers = np.asarray(
        ((-1.5, -1.0), (1.5, -1.0), (0.0, 1.5)),
        dtype=np.float32,
    )
    features = np.concatenate(
        tuple(
            center
            + random.normal(
                0.0,
                0.2,
                size=(samples_per_class, 2),
            ).astype(np.float32)
            for center in centers
        )
    )
    labels = np.repeat(
        np.arange(len(centers), dtype=np.int64),
        samples_per_class,
    )
    return features, labels


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(_SEED)
    features, labels = synthetic_blobs(4 if smoke else 12)
    steps = 5 if smoke else 40
    with ff.default_device(device):
        model = MLPClassifier()
        optimizer = ff.optim.AdamW(
            model.parameters(),
            lr=0.05,
            weight_decay=0.0,
        )

        @ff.graph
        def train_step(x: ff.Tensor, target: ff.Tensor) -> ff.Tensor:
            optimizer.zero_grad()
            loss = ff.cross_entropy(model(x)["logits"], target)
            loss.backward()
            optimizer.step()
            return loss

        x, target = ff.tensor(features), ff.tensor(labels)
        initial_loss = train_step(x, target).item()
        for _ in range(steps - 1):
            train_step(x, target)
        final_loss = ff.cross_entropy(model(x)["logits"], target).item()
        if final_loss >= initial_loss:
            raise AssertionError("MLP training did not reduce the loss")

        model.eval()
        maximum_error = save_and_verify(
            model,
            output,
            {"features": features},
        )
    return {
        "bundle_max_abs_error": maximum_error,
        "final_loss": final_loss,
        "initial_loss": initial_loss,
        "steps": steps,
    }


def main() -> None:
    arguments = parse_arguments("mlp")
    emit_result(run(arguments.smoke, arguments.output, arguments.device))


if __name__ == "__main__":
    main()
