# Export and inference

Call `model.eval()` before tracing an inference model. Use representative
inputs with the same names, shapes, and dtypes as the intended caller.

- `ff.onnx.save` writes an ONNX file. `ff.onnx.export` returns a ModelProto.
  Firefly supports a subset of ONNX opset 24. Use `dynamic_axes` for named
  variable dimensions.
- `ff.save` writes an FNNX bundle. Set `static=True` to check the fixed-shape
  requirements for C compilation.
- For resuming optimizer updates, use a [training checkpoint](training.md).

## Check the saved model

Compare reloaded predictions with the original on the same inputs.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import firefly as ff

ff.manual_seed(42)
model = ff.nn.Linear(2, 1).eval()
x = np.array([[1.0, -1.0]], dtype=np.float32)
expected = model(x).numpy()

with TemporaryDirectory() as folder:
    onnx_path = Path(folder) / "model.onnx"
    bundle = Path(folder) / "model.fnnx"
    ff.onnx.save(model, onnx_path, inputs=x)
    ff.save(model, bundle, inputs=x, static=True)
    for loaded in (ff.onnx.load(onnx_path, parameters="none"), ff.load(bundle)):
        np.testing.assert_allclose(loaded(x).numpy(), expected, rtol=1e-5, atol=1e-6)
```

Both loaders accept `parameters="none"` to freeze weights, `"all"` for
eligible floating-point initializers, or a sequence of names for fine-tuning.

## Native C

The `compiler` extra provides `from fnnx.extras.compilers import c`. Compile
with `compiled = c.compile_bundle(bundle, directory, prefix="model")` and load
the result with `c.load_compiled(compiled.header_path)`. The native model's
`run` method accepts a mapping of input names to arrays. Compare its outputs
by name with the original predictions. C is an inference export path.
