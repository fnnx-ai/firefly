"""Predict the next sample of a sine wave with a scanned LSTM cell."""

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

import firefly as ff
from examples._shared import emit_result, parse_arguments, save_and_verify, train_steps

type State = tuple[ff.Tensor, ff.Tensor]


class LSTMForecaster(ff.nn.Module):
    width: int
    gates: ff.nn.Linear
    readout: ff.nn.Linear

    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.width = width
        self.gates = ff.nn.Linear(1 + width, 4 * width)
        self.readout = ff.nn.Linear(width, 1)

    def step(self, state: State, sample: ff.Tensor) -> tuple[State, ff.Tensor]:
        hidden, cell = state
        gates = self.gates(ff.concat((sample, hidden), axis=-1))
        write, forget, candidate, output = ff.chunk(gates, 4, axis=-1)
        cell = ff.sigmoid(forget) * cell + ff.sigmoid(write) * ff.tanh(candidate)
        hidden = ff.sigmoid(output) * ff.tanh(cell)
        return (hidden, cell), hidden

    def forward(self, series: ff.Tensor | npt.NDArray[np.float32]) -> ff.Tensor:
        if not isinstance(series, ff.Tensor):
            series = ff.Tensor(series)
        zeros = ff.constant_of_shape([series.shape[0], self.width])
        _, history = ff.scan(self.step, (zeros, zeros), series, axis=1)
        return cast(ff.Tensor, self.readout(history))


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(2106)
    steps = 5 if smoke else 60
    times = np.arange(13 if smoke else 33) * 0.3
    phases = np.linspace(0, 2 * np.pi, 4, endpoint=False)
    waves = np.sin(phases[:, None] + times).astype(np.float32)[..., None]
    series, targets = waves[:, :-1], waves[:, 1:]
    with ff.default_device(device):
        model = LSTMForecaster()
        initial, final = train_steps(
            ff.optim.Adam(model.parameters(), lr=0.03),
            lambda: ff.mse_loss(model(series), targets),
            steps,
        )
        error = save_and_verify(model.eval(), output, {"series": series}, static=True)
    return {
        "initial_loss": initial,
        "final_loss": final,
        "steps": steps,
        "bundle_max_abs_error": error,
    }


if __name__ == "__main__":
    args = parse_arguments("lstm")
    emit_result(run(args.smoke, args.output, args.device))
