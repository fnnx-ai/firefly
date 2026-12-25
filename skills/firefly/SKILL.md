---
name: firefly
description: Use when building, training, debugging, or exporting neural networks with the Firefly Python framework (firefly-nn), including graph capture, ONNX control flow, and FNNX inference.
---

# Firefly

Firefly runs lazy graphs on NumPy or ONNX Runtime for training and inference.
FNNX C compiles exported models for inference.

Run `python -m firefly skills show firefly-nn` in the project environment
to read the skill for the installed version. In a uv project, prefix the
command with `uv run`.

For training, control flow, or export, append the relevant file path from
the output to the same command.

For a new project, install with `uv add firefly-nn` and import with
`import firefly as ff`.
