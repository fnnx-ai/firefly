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

_SEED = 2104


class FixedCapacityMoE(ff.nn.Module):
    capacity: int
    expert_count: int
    router: ff.nn.Linear
    up: ff.Parameter
    down: ff.Parameter

    def __init__(
        self,
        capacity: int,
        input_width: int = 3,
        hidden_width: int = 5,
        output_width: int = 2,
        expert_count: int = 3,
    ) -> None:
        super().__init__()
        self.capacity = capacity
        self.expert_count = expert_count
        self.router = ff.nn.Linear(input_width, expert_count)
        self.up = ff.Parameter(
            ff.nn.init.uniform((expert_count, input_width, hidden_width), -0.5, 0.5)
        )
        self.down = ff.Parameter(
            ff.nn.init.uniform((expert_count, hidden_width, output_width), -0.5, 0.5)
        )

    def experts(self, packed: ff.Tensor) -> ff.Tensor:
        return ff.relu(packed @ self.up) @ self.down

    def forward(self, features: ff.Tensor | npt.ArrayLike) -> dict[str, ff.Tensor]:
        shape = (
            features.shape if isinstance(features, ff.Tensor) else np.shape(features)
        )
        if shape[0] != self.capacity:
            raise ValueError(
                f"fixed-capacity MoE expects {self.capacity} tokens, "
                f"received {shape[0]}"
            )
        output = ff.sparse_moe(
            features,
            self.router(features),
            self.experts,
            capacity=(self.capacity + self.expert_count - 1) // self.expert_count,
        )
        return {"prediction": output}


def synthetic_regression(capacity: int) -> tuple[FloatArray, FloatArray]:
    random = np.random.default_rng(_SEED)
    features = random.normal(size=(capacity, 3)).astype(np.float32)
    targets = np.stack(
        (
            features[:, 0] - features[:, 1],
            features[:, 1] + features[:, 2],
        ),
        axis=1,
    ).astype(np.float32)
    return features, targets


def _loss(
    model: ff.nn.Module,
    features: FloatArray,
    targets: FloatArray,
) -> ff.Tensor:
    outputs = cast(dict[str, ff.Tensor], model(features))
    return ff.mse_loss(outputs["prediction"], targets)


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(_SEED)
    capacity = 6 if smoke else 12
    features, targets = synthetic_regression(capacity)
    steps = 5 if smoke else 30
    with ff.default_device(device):
        model = FixedCapacityMoE(capacity)
        optimizer = ff.optim.Adam(model.parameters(), lr=0.03)
        initial_loss = _loss(model, features, targets).item()
        for _ in range(steps):
            loss = _loss(model, features, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        final_loss = _loss(model, features, targets).item()
        if final_loss >= initial_loss:
            raise AssertionError("MoE training did not reduce the loss")

        model.eval()
        maximum_error = save_and_verify(
            model,
            output,
            {"features": features},
        )
    return {
        "bundle_max_abs_error": maximum_error,
        "capacity": capacity,
        "final_loss": final_loss,
        "initial_loss": initial_loss,
        "steps": steps,
    }


def main() -> None:
    arguments = parse_arguments("moe")
    emit_result(run(arguments.smoke, arguments.output, arguments.device))


if __name__ == "__main__":
    main()
