# Control flow

Firefly represents branches and iteration as nested ONNX graphs. A branch
selects a result. A scan or loop carries state from one step to the next.

| Function | What determines execution | Result | ONNX |
| --- | --- | --- | --- |
| [`ff.cond`](#cond) | A scalar condition selects one branch | Selected branch output | `If` |
| [`ff.scan`](#scan) | One step per slice of an input sequence | Final state and stacked outputs | `Scan` |
| [`ff.loop`](#loop) | A condition or iteration bound ends the loop | Final state | `Loop` |

## Tracing and execution

Firefly calls each branch or step function once to build its graph. Python
side effects occur during tracing. The [backend](backends.md) evaluates the
graph's conditions and runs the selected branches and steps.

A function can capture tensors and parameters defined outside it. Trainable
parameters must exist before tracing. All participating tensors must share
a device.

## cond

`ff.cond(predicate, true_fn, false_fn)`

`predicate` is a scalar boolean tensor. Both functions take no arguments.
They must return the same structure, with matching shapes and dtypes.

Only the selected branch executes. Its output determines the gradient.
For elementwise selection between tensor values, the corresponding operation
is `ff.where`.

## scan

`ff.scan(step, initial, xs, *, axis=0, output_axis=None, reverse=False)`

**Step** — `step(state, item)` returns `(next_state, output)`.

**Result** — `(final_state, stacked_outputs)`. The state passes to the next
step. The output is collected separately and can have a different shape.

| Argument | Meaning |
| --- | --- |
| `initial` | State before the first step |
| `xs` | A tensor or tuple of tensors of equal length along the scan axis |
| `axis` | Dimension removed from each input to form one item |
| `output_axis` | Position of the new dimension in each stacked output. Defaults to `axis`. |
| `reverse` | Visits items in reverse order while keeping stacked outputs in input order |

An empty sequence returns the initial state and empty stacked outputs.

## loop

`ff.loop(step, initial, *, max_steps=None, condition=None)`

**Step** — `step(index, state)` returns `(keep_going, next_state)`.
The index is a scalar `int64` tensor starting at zero.

**Result** — The final state includes the update from the step that returned
false. If no step runs, the result is `initial`.

- `condition` is a scalar boolean tensor checked before the first step.
  It defaults to true.
- `keep_going` is a scalar boolean tensor checked after each step.
- `max_steps` is a nonnegative integer. Zero skips the loop.

Training and FNNX C export require `max_steps`. NumPy and ONNX Runtime
inference allow condition-only loops. Without a bound, the step must
eventually return false.

Backward visits only the steps that ran. Storage for the history of changing
state is reserved up to `max_steps`.

## State

Scan and loop state can be a tensor or a nonempty tuple of tensors.
Each step must preserve the structure, shape and dtype of every state value.

Firefly carries updates to registered module buffers through control flow.
BatchNorm running statistics reflect only executed steps. Training Dropout
reuses the forward masks during backward and requires a constant dropout
probability and training mode.

### BoundedTensor

`ff.BoundedTensor(storage, length, axis=0)`

A bounded tensor represents a variable-length prefix of fixed-size storage.
Its capacity is `storage.shape[axis]`. The length is shared across the other
dimensions. Integer lengths must be within capacity. Scalar integer tensor
lengths are clamped to that range.

| Member | Behavior |
| --- | --- |
| `.state` | The pair `(storage, length)` carried by a scan or loop. The axis is separate. |
| `.mask()` | Boolean mask of valid positions, broadcastable to the storage shape |
| `.masked(fill=0)` | Storage with invalid positions replaced by the fill value |
| `.at(index, default=0)` | Reads a position or returns the default. Negative indices count from the logical end. |
| `.append(value)` | Appends an item or block and discards any excess beyond capacity |
| `.update(index, value)` | Replaces existing entries and ignores writes outside the valid prefix |

Both `append` and `update` return a new bounded tensor. Indexing uses the
same rules as `at` with a default of zero.
