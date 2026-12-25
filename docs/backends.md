# Operators and backends

Firefly has three layers. The Python API turns a computation into a graph.
The graph is a list of ONNX operators. A backend executes the graph on a
device. The layers meet only at the graph, which is why the same model runs
on NumPy and on ONNX Runtime without changes.

```mermaid
flowchart LR
    api["Modules and tensor operations"] --> ir["Graph of ONNX operators"]
    ir --> np["NumPy backend"]
    ir --> ort["ONNX Runtime backend"]
    ir --> file["ONNX file or FNNX bundle"]
```

## The graph

Every tensor carries the graph that computes it.

```python
import firefly as ff

layer = ff.nn.Linear(3, 2)
output = layer(ff.tensor([1.0, 2.0, 3.0]))
print([node.op_type for node in output.graph.nodes])
# ['Transpose', 'MatMul', 'Add']
```

One call to a layer became three nodes, and each node is one ONNX operator.
Around the nodes, the graph lists its inputs, its outputs and its
initializers. Inputs are values supplied at run time, here the data tensor.
Initializers are values stored in the graph, here the weight and the bias.

`Graph.nodes` holds the top level only. A [branch, scan or loop](control-flow.md)
is a single node with its body stored as a nested graph, and
`Graph.walk_nodes()` visits those bodies too.

Calling `backward()` produces a gradient graph in the same form. Firefly
defines the gradient of each operator once, in terms of other operators. A
backend therefore never implements a backward pass. It executes operators,
and training comes with that.

## Operators

The [operator registry](../firefly/ir/registry.py) lists the operators a
graph may contain. It covers a subset of ONNX opset 24 and records the
inputs, attributes and dtypes of each operator. The functions under `ff` and
`ff.nn` are wrappers that emit one or several of these operators, as
`Linear` did above. To find a function, search the installed API with
`uv run python -m firefly --search TEXT`.

A backend does not have to implement every operator for every dtype. When a
graph contains one that the backend lacks, compilation fails with a
`BackendCapabilityError` that names it.

## Devices

A tensor lives on a placement, a string that names a backend and a device
together.

| Placement | Backend | Device |
| --- | --- | --- |
| `numpy` | [NumPy](../firefly/backends/numpy.py) | CPU |
| `ort` or `ort:cpu` | [ONNX Runtime](../firefly/backends/ort.py) | CPU |
| `ort:cuda` or `ort:cuda:<index>` | ONNX Runtime with the CUDA provider | GPU |

New tensors and layers use the default placement. That is `ort:cpu` when
ONNX Runtime is installed and `numpy` otherwise. `ff.default_device` changes
the default inside a `with` block.

```python
with ff.default_device("numpy"):
    model = ff.nn.Linear(3, 2)

model.to("ort:cpu")
```

A graph runs on one placement, so combining tensors from two placements
raises an error. `Tensor.to` returns a copy on the requested placement.
`Module.to` moves a module's parameters and buffers and replaces the
parameter objects in the process. An optimizer holds on to the objects it
was given, so move the model first and create the optimizer afterwards.

C inference is not a placement. It is compiled from an exported bundle and
runs without Firefly, as described under [C inference](../README.md#c-inference).

## Adding a backend

A backend implements the [backend protocol](../firefly/backends/base.py).
The protocol follows the life of one evaluation. `store` copies a NumPy
array to a device and returns the backend's own storage type. `compile`
prepares a graph for a device and returns a `CompiledGraph`. `execute` runs
a compiled graph on stored inputs, matched by name, and returns the outputs
in graph order. `to_numpy` reads a result back. `transfer` moves storage
between devices of the same backend.

Two properties describe the backend to the rest of Firefly. `capabilities`
declares the operators, dtypes and devices it supports. `compile_count`
reports how many graphs it has compiled, which tests use to check that a
cached graph was reused.

A new backend becomes available after two additions. `register_backend` in
the [runtime registry](../firefly/backends/runtime.py) maps its name to the
implementation. The [placement parser](../firefly/placement.py) decides
which placement strings the tensor API accepts, so it has to learn the new
name as well.

To check a backend against an existing one, `ff.testing.compare_backends`
runs one graph with the same inputs on several placements. The first
placement supplies the reference values.

```python
import numpy as np

graph = output.graph
inputs = {value.name: np.ones(value.shape, np.float32) for value in graph.inputs}
report = ff.testing.compare_backends(graph, inputs, ("numpy", "ort:cpu"))
print(report.passed, report.outputs[0].max_abs_difference)
# True 0.0
```
