from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import torch

import firefly as ff
from examples._shared import (
    emit_result,
    parse_arguments,
    save_and_verify,
)
from firefly.ir import OPSET_VERSION

type FloatArray = npt.NDArray[np.float32]

_SEED = 2105


def synthetic_regression(samples: int) -> tuple[FloatArray, FloatArray]:
    random = np.random.default_rng(_SEED)
    features = random.normal(size=(samples, 3)).astype(np.float32)
    targets = np.stack(
        (
            features[:, 0] - 0.5 * features[:, 1],
            features[:, 1] + features[:, 2],
        ),
        axis=1,
    ).astype(np.float32)
    return features, targets


def export_torch_model(path: Path, features: FloatArray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(_SEED)
    model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.fill_(0.0)
        model.bias.fill_(0.0)
    torch.onnx.export(
        model.eval(),
        (torch.from_numpy(features),),
        path,
        input_names=("features",),
        output_names=("prediction",),
        opset_version=OPSET_VERSION,
        dynamo=True,
        # Keep the zero bias as an independent parameter for fine-tuning.
        optimize=False,
        external_data=False,
        verbose=False,
    )


def _loss(
    model: ff.nn.Module,
    features: FloatArray,
    targets: FloatArray,
) -> ff.Tensor:
    prediction = cast(ff.Tensor, model(features))
    return ff.mse_loss(prediction, targets)


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    ff.manual_seed(_SEED)
    features, targets = synthetic_regression(6 if smoke else 24)
    steps = 5 if smoke else 30
    source_onnx = output.with_suffix(".source.onnx")
    trained_onnx = output.with_suffix(".trained.onnx")
    export_torch_model(source_onnx, features)

    with ff.default_device(device):
        model = ff.onnx.load(source_onnx)
        optimizer = ff.optim.SGD(model.parameters(), lr=0.15)
        initial_loss = _loss(model, features, targets).item()
        for _ in range(steps):
            loss = _loss(model, features, targets)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        final_loss = _loss(model, features, targets).item()
        if final_loss >= initial_loss:
            raise AssertionError("ONNX fine-tuning did not reduce the loss")

        ff.onnx.save(
            model,
            trained_onnx,
            inputs={"features": features},
        )
        model.eval()
        maximum_error = save_and_verify(
            model,
            output,
            {"features": features},
            output_names=("prediction",),
        )
        parameter_names = list(dict(model.named_parameters()))
    return {
        "bundle_max_abs_error": maximum_error,
        "final_loss": final_loss,
        "initial_loss": initial_loss,
        "parameter_names": parameter_names,
        "source_onnx": str(source_onnx),
        "steps": steps,
        "trained_onnx": str(trained_onnx),
    }


def main() -> None:
    arguments = parse_arguments("onnx_finetune")
    emit_result(run(arguments.smoke, arguments.output, arguments.device))


if __name__ == "__main__":
    main()
