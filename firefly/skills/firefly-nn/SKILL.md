---
name: firefly-nn
description: Build, train, debug, and export neural networks with the Firefly Python framework (firefly-nn). Use when working on Firefly models, graph capture, ONNX control flow, or FNNX inference from Firefly.
---

# Firefly

The distribution is `firefly-nn` and the import is `import firefly as ff`.
Use the project's Python interpreter so the following commands describe the
same version that will run the model.

- `python -m firefly --search attention` finds functions and layers by topic.
- `python -m firefly nn.MultiheadAttention` shows the constructor and forward
  signature. Check arguments on the specific function or layer you plan to use.
- Append `--json` to an API lookup for structured output.

## Building a model

Subclass `ff.nn.Module`, call `super().__init__()`, and assign layers and
`ff.Parameter` objects there. Use `register_buffer` for persistent state
outside the optimizer. Implement `forward` and call the module as `model(x)`.

Firefly builds a lazy graph on either backend. Use `ff.eval` to evaluate
several results together, or `.numpy()` and `.item()` to read individual
results. `model.eval()` switches layer behavior and leaves gradients enabled.

NumPy works with the base install. The `ort` extra makes ONNX Runtime on CPU
the default. Choose a device with `ff.default_device` or move the model
before constructing the optimizer. Use float32 or float64 for gradients.

## Task references

- [Training and checkpoints](references/training.md) covers a complete
  `@ff.graph` step, retracing, `ff.Trainer`, and resuming training.
- [Control flow](references/control-flow.md) covers runtime branches,
  recurrence, early stopping, and variable-length state.
- [Export and inference](references/export.md) covers ONNX, FNNX bundles,
  round-trip checks, and native C inference.
