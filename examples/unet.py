"""Segment disks in noisy grayscale images with a small U-Net."""

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

import firefly as ff
from examples._shared import emit_result, parse_arguments, save_and_verify, train_steps


def conv_block(inputs: int, outputs: int) -> ff.nn.Sequential:
    return ff.nn.Sequential(
        ff.nn.Conv2d(inputs, outputs, 3, padding=1),
        ff.nn.ReLU(),
        ff.nn.Conv2d(outputs, outputs, 3, padding=1),
        ff.nn.ReLU(),
    )


class UNet(ff.nn.Module):
    encoder: ff.nn.Sequential
    pool: ff.nn.MaxPool2d
    bottleneck: ff.nn.Sequential
    upsample: ff.nn.ConvTranspose2d
    decoder: ff.nn.Sequential
    classifier: ff.nn.Conv2d

    def __init__(self) -> None:
        super().__init__()
        self.encoder = conv_block(1, 4)
        self.pool = ff.nn.MaxPool2d(2)
        self.bottleneck = conv_block(4, 8)
        self.upsample = ff.nn.ConvTranspose2d(8, 4, 2, stride=2)
        self.decoder = conv_block(8, 4)
        self.classifier = ff.nn.Conv2d(4, 2, 1)

    def forward(self, images: ff.Tensor | npt.ArrayLike) -> ff.Tensor:
        skip = self.encoder(images)
        hidden = self.bottleneck(self.pool(skip))
        merged = ff.concat((skip, self.upsample(hidden)), axis=1)
        return cast(ff.Tensor, self.classifier(self.decoder(merged)))


def disks(size: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    rng = np.random.default_rng(2107)
    y, x = np.ogrid[:size, :size]
    cx, cy = rng.uniform(0.35, 0.65, (2, 4, 1, 1)) * size
    masks = (x - cx) ** 2 + (y - cy) ** 2 < (0.32 * size) ** 2
    images = masks + rng.normal(0.0, 0.15, masks.shape)
    return images[:, None].astype(np.float32), masks.astype(np.int64)


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(2107)
    images, masks = disks(8 if smoke else 12)
    steps = 4 if smoke else 20
    with ff.default_device(device):
        model = UNet()
        initial, final = train_steps(
            ff.optim.Adam(model.parameters(), lr=0.02),
            lambda: ff.cross_entropy(model(images[:2]), masks[:2]),
            steps,
        )
        model.eval()
        labels = model(images[2:]).numpy().argmax(axis=1)
        error = save_and_verify(model, output, {"images": images[2:3]}, static=True)
    return {
        "initial_loss": initial,
        "final_loss": final,
        "steps": steps,
        "validation_pixel_accuracy": float(np.mean(labels == masks[2:])),
        "bundle_max_abs_error": error,
    }


if __name__ == "__main__":
    args = parse_arguments("unet")
    emit_result(run(args.smoke, args.output, args.device))
