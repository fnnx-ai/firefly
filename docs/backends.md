# Operators and backends

A Firefly module defines a computation in Python. Its tensor operations
produce a graph. A backend executes that graph on a device.

## Graph representation

A graph contains named inputs, stored values called initializers, an
ordered sequence of nodes and the requested outputs. Each node represents
one ONNX operator. A single Firefly function or layer can produce several nodes.

`Tensor.graph` contains the computation for that tensor. `Graph.nodes` lists
the top-level nodes. `Graph.walk_nodes()` also visits the nested graphs
inside [branches, scans and loops](control-flow.md).

The same representation is used for forward and gradient graphs. This
allows a backend to support training through its operator implementations.
Firefly defines the gradient rules centrally.

## Operators

The [operator registry](../firefly/ir/registry.py) defines the supported
subset of ONNX opset 24. Each entry specifies inputs, outputs, attributes
and allowed dtypes. Backend support depends on the operator, dtype and device.

| Operation | Python API |
| --- | --- |
| Indexing and updates | `ff.gather`, `ff.gather_nd`, `ff.scatter_elements`, `ff.scatter_nd` |
| Tensor composition | `ff.stack`, `ff.concat`, `ff.einsum`, `ff.matmul` |
| Token routing | `ff.topk`, `ff.cumsum`, `ff.segment_reduce`, `ff.sparse_moe` |
| Attention | `ff.scaled_dot_product_attention`, `ff.rotary_embedding`, `ff.rms_norm` |
| Spatial operations | `ff.conv2d`, `ff.conv_transpose2d`, `ff.interpolate`, `ff.grid_sample` |
| Quantization | `ff.quantize_linear`, `ff.dequantize_linear`, `ff.qlinear_conv` |

## Devices

A placement identifies the backend and the device that owns a tensor's data.
Firefly defaults to ONNX Runtime on CPU when installed, otherwise NumPy.

| Placement | Backend | Device |
| --- | --- | --- |
| `numpy` | [NumPy](../firefly/backends/numpy.py) | CPU |
| `ort` or `ort:cpu` | [ONNX Runtime](../firefly/backends/ort.py) | CPU |
| `ort:cuda` or `ort:cuda:<index>` | ONNX Runtime with the CUDA provider | GPU |

`ff.default_device` sets the default placement for new tensors within its
scope. `Tensor.to(placement)` returns a tensor on the requested device.
`Module.to(placement)` moves the module's parameters and buffers.

[FNNX C](../README.md#c-inference) is a separate compilation path for inference.
It has no tensor placement.

## Backend interface

The [backend protocol](../firefly/backends/base.py) separates tensor storage
from graph execution. Each backend defines its own storage type.

| Member | Responsibility |
| --- | --- |
| `name`, `capabilities` | Identify the backend and its supported operators, dtypes and devices |
| `store`, `transfer`, `to_numpy` | Create device storage, move it between devices and read it as a NumPy array |
| `compile` | Prepare a graph for a specific device and return a `CompiledGraph` |
| `execute` | Bind inputs by name and return results in graph output order |
| `compile_count` | Report the number of compilations |

The [runtime registry](../firefly/backends/runtime.py) maps backend names to
implementations. The [placement parser](../firefly/placement.py) defines
which backend names and devices the tensor API accepts.

`ff.testing.compare_backends` runs one graph with the same inputs on multiple
placements. The first placement supplies the reference values. The report
includes the maximum absolute difference for each output.
