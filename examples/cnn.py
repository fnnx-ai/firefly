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

_SEED = 2102


class ResidualStage(ff.nn.Module):
    first_conv: ff.nn.Conv2d
    first_norm: ff.nn.BatchNorm2d
    second_conv: ff.nn.Conv2d
    second_norm: ff.nn.BatchNorm2d

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first_conv = ff.nn.Conv2d(
            channels,
            channels,
            3,
            padding=1,
            bias=False,
        )
        self.first_norm = ff.nn.BatchNorm2d(channels)
        self.second_conv = ff.nn.Conv2d(
            channels,
            channels,
            3,
            padding=1,
            bias=False,
        )
        self.second_norm = ff.nn.BatchNorm2d(channels)

    def forward(self, inputs: ff.Tensor | npt.ArrayLike) -> ff.Tensor:
        hidden = ff.relu(self.first_norm(self.first_conv(inputs)))
        hidden = cast(ff.Tensor, self.second_norm(self.second_conv(hidden)))
        return ff.relu(ff.add(inputs, hidden))


class ResidualCNN(ff.nn.Module):
    stem_conv: ff.nn.Conv2d
    stem_norm: ff.nn.BatchNorm2d
    pool: ff.nn.MaxPool2d
    residual: ResidualStage
    global_pool: ff.nn.GlobalAvgPool2d
    flatten: ff.nn.Flatten
    classifier: ff.nn.Linear

    def __init__(self) -> None:
        super().__init__()
        self.stem_conv = ff.nn.Conv2d(1, 2, 3, padding=1)
        self.stem_norm = ff.nn.BatchNorm2d(2)
        self.pool = ff.nn.MaxPool2d(2)
        self.residual = ResidualStage(2)
        self.global_pool = ff.nn.GlobalAvgPool2d()
        self.flatten = ff.nn.Flatten()
        self.classifier = ff.nn.Linear(2, 2)

    def forward(self, images: ff.Tensor | npt.ArrayLike) -> dict[str, ff.Tensor]:
        hidden = ff.relu(self.stem_norm(self.stem_conv(images)))
        hidden = cast(ff.Tensor, self.pool(hidden))
        hidden = self.residual(hidden)
        hidden = cast(ff.Tensor, self.global_pool(hidden))
        hidden = cast(ff.Tensor, self.flatten(hidden))
        return {"logits": cast(ff.Tensor, self.classifier(hidden))}


def synthetic_images(samples: int = 6) -> tuple[FloatArray, IntArray]:
    random = np.random.default_rng(_SEED)
    labels = np.arange(samples, dtype=np.int64) % 2
    images = np.zeros((samples, 1, 6, 6), dtype=np.float32)
    for index, label in enumerate(labels):
        if label == 0:
            images[index, 0, :, 2:4] = 1.0
        else:
            images[index, 0, 2:4, :] = 1.0
    images += random.normal(0.0, 0.03, size=images.shape).astype(np.float32)
    return images, labels


def _loss(
    model: ff.nn.Module,
    images: FloatArray,
    labels: IntArray,
) -> ff.Tensor:
    outputs = cast(dict[str, ff.Tensor], model(images))
    return ff.cross_entropy(outputs["logits"], labels)


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(_SEED)
    images, labels = synthetic_images(6 if smoke else 12)
    steps = 3 if smoke else 12
    with ff.default_device(device):
        model = ff.quantization.prepare_qat(
            ResidualCNN(),
            images,
            config=ff.quantization.QConfig(weight_axis=None),
        )
        optimizer = ff.optim.SGD(
            model.parameters(),
            lr=0.08,
            momentum=0.2,
        )
        initial_loss = _loss(model, images, labels).item()
        for _ in range(steps):
            loss = _loss(model, images, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        final_loss = _loss(model, images, labels).item()
        if final_loss >= initial_loss:
            raise AssertionError("CNN training did not reduce the loss")

        ff.quantization.disable_observers(model)
        model.eval()
        deployed = ff.quantization.convert(model)
        maximum_error = save_and_verify(
            deployed,
            output,
            {"images": images},
            static=True,
            atol=3e-2,
        )
    return {
        "bundle_max_abs_error": maximum_error,
        "final_loss": final_loss,
        "initial_loss": initial_loss,
        "steps": steps,
    }


def main() -> None:
    arguments = parse_arguments("cnn")
    emit_result(run(arguments.smoke, arguments.output, arguments.device))


if __name__ == "__main__":
    main()
