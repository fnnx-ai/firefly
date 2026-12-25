<div align="center">
  <img alt="Firefly logo" src="https://fnnx.ai/logos/firefly.svg" width="250" height="250">
</div>

# Firefly

Firefly is a deep learning framework for Python. Models are written as Python
modules. Their tensor operations form a graph of ONNX operators.

**NumPy and ONNX Runtime** execute the graph for training and inference.
**FNNX C** compiles an exported model for inference.

## Installation

Firefly requires Python 3.12 or newer. Install `firefly-nn` for your backend,
then use `import firefly as ff`.

| What you need | Command |
| --- | --- |
| NumPy | `uv add firefly-nn` |
| NumPy and ONNX Runtime | `uv add 'firefly-nn[ort]'` |
| FNNX C export tools | `uv add 'firefly-nn[compiler]'` |

## Reference

Run `uv run python -m firefly` to list the installed API. Append `--search TEXT`
to search names and descriptions, or a name such as `ff.nn.Linear` or
`ff.Tensor.backward` for its signature and usage notes. Add `--json` for
structured output.

`uv run python -m firefly skills show firefly-nn` prints the agent skill for
the installed version and lists its training, control flow and export references.

| Topic | Contents |
| --- | --- |
| [Model execution](#model-execution) | Tensors, parameters, evaluation and gradients |
| [Control flow](docs/control-flow.md) | Branches, scans, loops and variable-length state |
| [Operators and backends](docs/backends.md) | Graph representation, devices and the backend interface |
| [Saving and loading](#saving-and-loading) | Checkpoints, ONNX files, FNNX bundles and C export |

## Model execution

A module owns the state of a model. Its `forward` method defines how inputs
and state produce outputs. Calling the module builds the graph for those outputs.

| Type | Role |
| --- | --- |
| `ff.Tensor` | Input data or the result of an operation. Each tensor has a shape, dtype and device. |
| `ff.Parameter` | A tensor registered for optimization when assigned to a module. |
| `ff.nn.Module` | Groups parameters, child modules and buffers. Buffers hold state such as running statistics. |

### Evaluation

Tensor operations are lazy. Each result records the operations needed to
compute it. The backend runs those operations when a value is requested.

- `Tensor.item()` returns a Python scalar from a one-element tensor.
- `Tensor.numpy()` returns a NumPy array.
- `ff.eval` evaluates several tensors together so they can share computation.

`Module.eval()` changes how layers such as Dropout and BatchNorm behave.
It leaves gradient tracking enabled. `Module.train()` restores training mode.

### Gradients and updates

`Tensor.backward()` builds a gradient graph from the forward graph. The same
backend executes both. Gradients accumulate in `.grad` on leaf tensors with
`requires_grad=True`. Firefly supports gradients for `float32` and `float64`.

An optimizer updates its parameters with `step()` and clears accumulated
gradients with `zero_grad()`. Firefly provides `ff.optim.SGD`, `ff.optim.Adam`
and `ff.optim.AdamW`.

### Reusing a graph

`@ff.graph` traces a function on its first call and reuses the graph for
matching inputs. Changes to shape, dtype, device, gradient tracking, Python
arguments or public scalar layer settings can trigger another trace. Pass
values that change each step as tensors. Python side effects run only while tracing.

For training, put `backward()` and one final optimizer step inside the
function. Returned tensors are detached snapshots. With `ff.Trainer`, set
`graph=True` to cache the training step. See the [MLP](examples/mlp.py) and
[checkpoint](examples/train_and_resume.py) examples.

## Saving and loading

| Format | Save | Load | Contents |
| --- | --- | --- | --- |
| Checkpoint | `ff.save_checkpoint` | `ff.load_checkpoint` | Model state, optimizer state and random state |
| ONNX | `ff.onnx.save` | `ff.onnx.load` | Forward graph and weights |
| FNNX | `ff.save` | `ff.load` | ONNX model and bundle metadata |

A checkpoint restores state into an existing model and optimizer. Loading
an ONNX file or FNNX bundle creates a module from the stored graph.

### Model export

Both exporters trace the module in its current mode. For inference, the
module should be in evaluation mode. The `inputs` argument supplies the
shapes and dtypes for tracing. Shapes are fixed unless `dynamic_axes`
declares variable dimensions.

Firefly imports and exports ONNX opset 24. On import, `parameters="all"`
makes eligible floating-point initializers trainable. `"none"` freezes them.
A sequence of names selects individual parameters.

### C inference

The FNNX C compiler takes a static FNNX bundle. The `static=True` option on
`ff.save` validates the bundle before writing it. Compilation is a separate
step. [Loops](docs/control-flow.md#loop) require an explicit iteration bound
for C inference.

## Development

From a checkout,
`uv sync --locked --extra compiler --extra ort` installs the development
environment with ONNX Runtime and the FNNX C compiler.

[Runnable examples](examples/) and the [foundations tutorial](tutorials/1_foundations/step1_autograd_ops.md)
are separate from the reference. The tutorial uses its own NumPy implementation.

## Contributing

Run `uv run pytest`, `uv run mypy` and `uv run ruff check .` before opening a pull request.
For questions, open an issue or join [Discord](https://discord.com/invite/YDAbwuWK7V).

Related projects include [scikit-llm](https://github.com/iryna-kondr/scikit-llm),
[agent_dingo](https://github.com/OKUA1/agent_dingo) and [falcon](https://github.com/OKUA1/falcon).

## Citation

```bibtex
@software{FireFly,
  author = {Oleh Kostromin and Iryna Kondrashchenko},
  year = {2024},
  publisher = {beastbyte.ai},
  address = {Linz, Austria},
  title = {FireFly: A DIY Deep Learning Framework},
  url = {https://github.com/BeastByteAI/firefly}
}
```
