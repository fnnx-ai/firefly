"""Learn a countdown and export the entire greedy decoder, including its stop rule."""

from pathlib import Path

import numpy as np
import numpy.typing as npt

import firefly as ff
from examples._shared import emit_result, parse_arguments, save_and_verify, train_steps

type State = tuple[ff.Tensor, ff.Tensor]


class Countdown(ff.nn.Module):
    logits: ff.Parameter
    capacity: int

    def __init__(self, vocabulary: int, capacity: int) -> None:
        super().__init__()
        self.logits = ff.Parameter(np.zeros((vocabulary, vocabulary), np.float32))
        self.capacity = capacity

    def step(self, index: ff.Tensor, state: State) -> tuple[ff.Tensor, State]:
        tokens = ff.BoundedTensor(*state)
        scores = ff.gather(self.logits, tokens[-1])
        _, best = ff.topk(scores, 1)
        token = ff.squeeze(best, 0)
        # Token zero ends the sequence and is excluded from the output.
        keep = token != 0
        updated = ff.cond(keep, lambda: tokens.append(token).state, lambda: state)
        return keep, updated

    def forward(self, prompt: ff.Tensor | npt.NDArray[np.int64]) -> ff.Tensor:
        padding = ff.constant_of_shape(
            [self.capacity - 1], value=np.array([0], np.int64)
        )
        active = ff.squeeze(prompt, 0) != 0
        tokens = ff.BoundedTensor(
            ff.concat((prompt, padding)), ff.cast(active, ff.int64)
        )
        state = ff.loop(
            self.step, tokens.state, max_steps=self.capacity - 1, condition=active
        )
        return ff.BoundedTensor(*state).masked(fill=-1)


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(2108)
    vocabulary = 8
    inputs = np.arange(vocabulary, dtype=np.int64)
    targets = np.maximum(inputs - 1, 0)
    steps = 4 if smoke else 20
    with ff.default_device(device):
        model = Countdown(vocabulary, capacity=6)
        initial, final = train_steps(
            ff.optim.Adam(model.parameters(), lr=0.3),
            lambda: ff.cross_entropy(ff.gather(model.logits, inputs), targets),
            steps,
        )
        prompt = np.array([4], dtype=np.int64)
        error = save_and_verify(model.eval(), output, {"prompt": prompt}, static=True)
        generated = model(prompt).tolist()
    return {
        "initial_loss": initial,
        "final_loss": final,
        "steps": steps,
        "tokens": generated,
        "bundle_max_abs_error": error,
    }


if __name__ == "__main__":
    args = parse_arguments("autoregressive")
    emit_result(run(args.smoke, args.output, args.device))
