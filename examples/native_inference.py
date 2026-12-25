"""Train an MLP, compile its static FNNX bundle to C and run the generated model."""

from pathlib import Path

import numpy as np

import firefly as ff
from examples._shared import emit_result, parse_arguments, train_steps
from examples.mlp import MLPClassifier, synthetic_blobs


def run(smoke: bool, output: Path, device: str = "numpy") -> dict[str, object]:
    from fnnx.extras.compilers import c  # type: ignore[import-untyped]

    ff.manual_seed(2101)
    features, labels = synthetic_blobs()
    steps = 5 if smoke else 40
    with ff.default_device(device):
        model = MLPClassifier()
        initial, final = train_steps(
            ff.optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0),
            lambda: ff.cross_entropy(model(features)["logits"], labels),
            steps,
        )
        model.eval()
        batch = features[:1]
        output.parent.mkdir(parents=True, exist_ok=True)
        ff.save(model, output, inputs={"features": batch}, static=True)
        expected = model(features)["logits"].numpy()

    directory = output.parent / f"{output.stem}_c"
    compiled = c.compile_bundle(output, directory, prefix="classifier")
    native = c.load_compiled(compiled.header_path)
    logits = np.concatenate(
        [native.run({"features": row[None, :]})["logits"] for row in features]
    )
    np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=1e-5)
    return {
        "initial_loss": initial,
        "final_loss": final,
        "steps": steps,
        "header": str(compiled.header_path),
        "native_max_abs_error": float(np.max(np.abs(logits - expected))),
        "accuracy": float(np.mean(logits.argmax(axis=1) == labels)),
    }


if __name__ == "__main__":
    args = parse_arguments("native_inference")
    emit_result(run(args.smoke, args.output, args.device))
