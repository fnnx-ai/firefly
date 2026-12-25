"""Resume minibatch training at an epoch boundary with a fresh model and Trainer."""

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

import firefly as ff
from examples._shared import emit_result, parse_arguments, save_and_verify
from examples.mlp import synthetic_blobs

type Batch = tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]


class Classifier(ff.nn.Module):
    network: ff.nn.Sequential
    optimizer: ff.optim.Adam

    def __init__(self) -> None:
        super().__init__()
        self.network = ff.nn.Sequential(
            ff.nn.Linear(2, 8), ff.nn.ReLU(), ff.nn.Dropout(0.1), ff.nn.Linear(8, 3)
        )
        self.optimizer = ff.optim.Adam(self.parameters(), lr=0.03)

    def forward(self, features: ff.Tensor | npt.ArrayLike) -> ff.Tensor:
        return cast(ff.Tensor, self.network(features))

    def training_step(self, batch: Batch) -> ff.Tensor:
        features, labels = batch
        return ff.cross_entropy(self(features), labels)

    def configure_optimizers(self) -> ff.optim.Adam:
        return self.optimizer


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(2109)
    features, labels = synthetic_blobs(8)
    # The checkpoint stores Firefly's RNG state. Keep the loader order fixed.
    batches = ff.data.DataLoader((features, labels), batch_size=6)
    epochs = 1 if smoke else 5
    checkpoint = output.with_suffix(".ffckpt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with ff.default_device(device):
        model = Classifier()
        model.eval()
        initial = ff.cross_entropy(model(features), labels).item()
        first = ff.Trainer(max_epochs=epochs, graph=True, logger=ff.ConsoleLogger())
        first.fit(model, batches)
        ff.save_checkpoint(model, model.optimizer, checkpoint)

        restored = Classifier()
        ff.load_checkpoint(restored, restored.optimizer, checkpoint)
        resumed = ff.Trainer(max_epochs=epochs, graph=True, logger=ff.ConsoleLogger())
        resumed.fit(restored, batches)
        restored.eval()
        final = ff.cross_entropy(restored(features), labels).item()
        error = save_and_verify(restored, output, {"features": features}, static=True)
    return {
        "initial_loss": initial,
        "final_loss": final,
        "checkpoint": str(checkpoint),
        "checkpoint_step": first.global_step,
        "steps": resumed.global_step,
        "bundle_max_abs_error": error,
    }


if __name__ == "__main__":
    args = parse_arguments("train_and_resume")
    emit_result(run(args.smoke, args.output, args.device))
