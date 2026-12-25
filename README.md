<div align="center">
  <img alt="Firefly logo" src="https://fnnx.ai/logos/firefly.svg" height="250">
</div>

# Firefly

Firefly is a small deep learning framework for Python with a PyTorch-style API.

- The whole package is under 25,000 lines of Python. That covers tensors,
  autograd, layers, optimizers and both backends.
- Execution is lazy. Operations build a graph, and NumPy or ONNX Runtime runs
  it when a value is requested.
- The graph is made of [ONNX](https://onnx.ai) operators. A trained model
  saves as an FNNX bundle, which can be compiled to static C.

## Installation

Firefly requires Python 3.12 or newer.

```bash
uv add firefly-nn
```

The base package runs on NumPy. Two extras add the rest.

| Extra | Adds |
| --- | --- |
| `firefly-nn[ort]` | ONNX Runtime backend, the default when installed |
| `firefly-nn[compiler]` | FNNX compiler that turns an exported model into C |

## Quick start

```python
import numpy as np

import firefly as ff


class Classifier(ff.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = ff.nn.Sequential(
            ff.nn.Linear(2, 16), ff.nn.ReLU(), ff.nn.Linear(16, 2)
        )

    def forward(self, points: ff.Tensor) -> ff.Tensor:
        return self.network(points)


rng = np.random.default_rng(0)
points = rng.normal(size=(256, 2)).astype(np.float32)
labels = (points[:, 0] * points[:, 1] > 0).astype(np.int64)

model = Classifier()
optimizer = ff.optim.Adam(model.parameters(), lr=0.05)


@ff.graph
def train_step(points: ff.Tensor, labels: ff.Tensor) -> ff.Tensor:
    optimizer.zero_grad()
    loss = ff.cross_entropy(model(points), labels)
    loss.backward()
    optimizer.step()
    return loss


for _ in range(200):
    loss = train_step(points, labels)
print(loss.item())
```

`@ff.graph` traces the training step on its first call and reuses the graph
afterwards. The loop also works without the decorator. Firefly then rebuilds
the graph on every step.

The trained model is saved as an FNNX bundle and loaded back as a module.

```python
model.eval()
ff.save(
    model,
    "classifier.fnnx",
    inputs={"points": points},
    dynamic_axes={"points": {0: "batch"}},
)

restored = ff.load("classifier.fnnx")
print(restored(points[:8]).numpy().argmax(axis=1))
```

## How it works

```python
x = ff.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()       # no arithmetic yet, y is a graph of Mul and ReduceSum
print(y.item())         # 14.0, computed now by the backend
y.backward()            # adds the gradient operators to the graph
print(x.grad.tolist())  # [2.0, 4.0, 6.0]
```

An operation on a tensor does no arithmetic. It adds an operator to a graph,
and a backend runs the graph when the program asks for a value. Gradients
work the same way. `backward()` extends the graph with gradient operators
instead of running a separate engine. A backend therefore only has to execute
operators to be able to train. The model also needs no conversion on export,
because it already consists of ONNX operators.

The device of a tensor decides which backend runs its graph: `numpy`,
`ort:cpu` or `ort:cuda`. `ff.default_device` sets the device for a block of
code. [Operators and backends](docs/backends.md) describes this layer.

The price of a graph is that it cannot contain a Python `if` or `while` that
depends on the value of a tensor. Such decisions are written with `ff.cond`,
`ff.scan` and `ff.loop`, which [Control flow](docs/control-flow.md) explains
with examples.

## Saving and loading

The format depends on what happens to the model next.

| Format | Functions | Use it to |
| --- | --- | --- |
| Checkpoint | `ff.save_checkpoint`, `ff.load_checkpoint` | Continue training later |
| FNNX | `ff.save`, `ff.load` | Deploy the model or compile it to C |
| ONNX | `ff.onnx.save`, `ff.onnx.load` | Exchange models with other frameworks and runtimes |

A checkpoint holds model, optimizer and random state, and restores them into
a model that the code constructs first. The other two formats store the graph
itself. Loading one needs no model class and returns a module that can run
or be trained further. The [fine-tuning example](examples/onnx_finetune.py)
does this with a model exported from PyTorch.

A stored graph is the model as it was traced, including its mode. Dropout
and BatchNorm behave differently during training, so call `model.eval()`
before saving a model for inference.

### C inference

The FNNX compiler turns a bundle into C source. Every shape in the bundle
must be fixed, which `static=True` checks at save time.

```python
from fnnx.extras.compilers import c

ff.save(model, "classifier.fnnx", inputs={"points": points[:1]}, static=True)
c.compile_bundle("classifier.fnnx", "classifier_c", prefix="classifier")
```

The output is `classifier_c/classifier.h`, a single C99 header that allocates
no memory and links only against libm. For the same reason a
[loop](docs/control-flow.md#repeating-until-a-condition) compiles only with
an iteration bound.

## Documentation

- [Examples](examples/) cover an MLP, CNN, LSTM, U-Net, mini GPT, mixture of
  experts, checkpoint resume and C inference. Run one with
  `uv run python -m examples.mlp`.
- [Control flow](docs/control-flow.md) describes branches, scans, loops and
  variable-length state.
- [Operators and backends](docs/backends.md) describes the supported
  operators, devices and the backend interface.
- The API reference is a command. `uv run python -m firefly --search attention`
  finds a symbol. `uv run python -m firefly ff.nn.Linear` prints its signature
  and usage notes.
- Coding agents can read the bundled skill with
  `uv run python -m firefly skills show firefly-nn`.
- The [foundations tutorial](tutorials/1_foundations/step1_autograd_ops.md)
  builds a small NumPy framework from scratch. It is independent of this
  package.

## Contributing

```bash
uv sync --locked --extra compiler --extra ort
uv run pytest
uv run mypy
uv run ruff check .
```

For questions, open an issue or join [Discord](https://discord.com/invite/YDAbwuWK7V).

Related projects include [scikit-llm](https://github.com/iryna-kondr/scikit-llm),
[agent_dingo](https://github.com/OKUA1/agent_dingo) and [falcon](https://github.com/OKUA1/falcon).

## Citation

```bibtex
@software{FireFly,
  author = {Oleh Kostromin and Iryna Kondrashchenko},
  year = {2026},
  organization = {fnnx.ai},
  title = {FireFly: A DIY Deep Learning Framework},
  url = {https://github.com/fnnx-ai/firefly}
}
```
