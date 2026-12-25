# Control flow

A Firefly model is a graph of operators, and a Python `if` or `while` is not
part of that graph. Python evaluates the statement itself while the model is
being built, and only the path it took is recorded. That works when the
decision depends on a Python value such as a layer count. It does not work
when the decision depends on the value of a tensor, because a lazy tensor
has no value yet.

```python
import firefly as ff

x = ff.tensor([1.0, -4.0])
if x.sum() > 0:  # TypeError: the truth value of a lazy Tensor is undefined
    ...
```

Reading the value with `.item()` avoids the error but settles the decision
in Python. An exported model then contains the one branch that was taken and
repeats it for every input. `@ff.graph` rejects the read for that reason.

Three functions put such a decision into the graph, where the
[backend](backends.md) evaluates it on real data.

| Function | Use | ONNX operator |
| --- | --- | --- |
| `ff.cond` | Choose between two computations | `If` |
| `ff.scan` | Apply a step to every item of a sequence | `Scan` |
| `ff.loop` | Repeat a step until a condition turns false | `Loop` |

All three take ordinary Python functions. Firefly calls each function once to
record its body as a nested graph, and the backend then runs that body as
often as the data requires. Two rules on this page follow from that. A side
effect such as `print` happens once, during recording, and not on every step.
A body recorded once has to fit every step, so the shapes and dtypes it
passes from one step to the next cannot change.

## Choosing a branch

```python
def absolute_sum(x: ff.Tensor) -> ff.Tensor:
    total = x.sum()
    return ff.cond(total > 0, lambda: total, lambda: -total)


print(absolute_sum(ff.tensor([1.0, -4.0])).item())  # 3.0
```

The predicate is a scalar boolean tensor. The two functions take no
arguments and use tensors from the surrounding code, here `total`. Both are
recorded, but only the selected one runs, and gradients flow only through
that one. The code after the `cond` receives a single result, so both
branches must return the same structure with the same shapes and dtypes.

For a choice made per element, use `ff.where`. It computes both tensors in
full and selects element by element.

## Stepping over a sequence

```python
def running_sum(total: ff.Tensor, item: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
    total = total + item
    return total, total


values = ff.tensor([1.0, 2.0, 3.0])
final, sums = ff.scan(running_sum, ff.tensor(0.0), values)
print(final.item(), sums.tolist())  # 6.0 [1.0, 3.0, 6.0]
```

The step receives the state and one item of the sequence. It returns the
next state and an output. The state is what one step hands to the next, and
`scan` returns its last value. The outputs of all steps are stacked, so
`sums` has one entry per item. The two are separate because they often
differ. An LSTM carries a hidden state and a cell state but emits only the
hidden state, as in the [LSTM example](../examples/lstm.py).

Items are slices along the first dimension. The LSTM example passes `axis=1`
because its input has the shape `(batch, time, features)`. To walk several
sequences together, pass them as a tuple, and the step receives a tuple of
items. With `reverse=True` the step visits the items from last to first,
while the stacked outputs stay in input order.

## Repeating until a condition

```python
def halve(index: ff.Tensor, value: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
    value = value / 2
    return value > 1, value


print(ff.loop(halve, ff.tensor(40.0), max_steps=10).item())  # 0.625
```

A loop has no sequence to consume, so the step decides when to stop. It
receives the step index and the state, and returns a boolean tensor and the
next state. The loop continues while that boolean is true. The update from
the final step is kept. Here 40 is halved down to 1.25, which still passes
`value > 1`. The next step produces 0.625, returns false, and 0.625 is the
result.

`max_steps` ends the loop after that many steps regardless of what the step
returns. NumPy and ONNX Runtime run inference without it, and the loop then
ends only when the step returns false. Training requires it. Backward walks
the executed steps in reverse and needs the state of each one, so Firefly
reserves room for `max_steps` states before the loop starts. Export to C
requires the bound as well, because the generated code allocates no memory
at run time.

A loop can also be skipped entirely. `condition` is a boolean tensor checked
before the first step, and a false value returns the initial state unchanged.

## Sequences that grow

State shapes are fixed, yet a loop that generates tokens produces a sequence
that gets longer with every step. `ff.BoundedTensor` reconciles the two. It
pairs a storage tensor of fixed capacity with a length that says how much of
the storage is in use.

```python
import numpy as np

type State = tuple[ff.Tensor, ff.Tensor, ff.Tensor]


def collect(index: ff.Tensor, state: State) -> tuple[ff.Tensor, State]:
    value, storage, length = state
    history = ff.BoundedTensor(storage, length)
    value = value / 2
    return value > 1, (value, *history.append(value).state)


empty = ff.BoundedTensor(ff.tensor(np.zeros(8, np.float32)), 0)
_, storage, length = ff.loop(collect, (ff.tensor(40.0), *empty.state), max_steps=8)
history = ff.BoundedTensor(storage, length)
print(length.item(), history.masked(fill=-1).tolist())
# 6 [20.0, 10.0, 5.0, 2.5, 1.25, 0.625, -1.0, -1.0]
```

A `BoundedTensor` is a Python wrapper around two tensors and cannot be loop
state itself. Its `.state` is the pair `(storage, length)`. The pair travels
through the loop, and the step rebuilds the wrapper from it. `append` returns
a new wrapper with the value written at position `length`, and an append
beyond the capacity is dropped.

Reading goes through the wrapper as well, so that unused storage never leaks
into a result. `history[-1]` is the last valid entry, `masked(fill)` returns
the storage with the unused part replaced, and `mask()` returns the matching
boolean mask. `update(index, value)` overwrites an existing entry. The
[autoregressive example](../examples/autoregressive.py) uses these pieces to
export a greedy decoder together with its stop rule.

## Layers that keep state

Two kinds of layer do more than map an input to an output. Both need extra
care in a body that is recorded once and run many times.

BatchNorm in training mode updates its running mean and variance on every
call. Inside a scan or loop, Firefly adds those buffers to the carried state
and writes the final values back to the module afterwards. The statistics
therefore count the steps that ran. A loop that stops after three steps
updates them three times, whatever `max_steps` says. The same applies to any
buffer created with `register_buffer` that the step assigns to.

Dropout in training mode needs a different random mask on every step, and
backward has to reuse the masks that forward used. Firefly draws the masks
for all steps before the loop starts, and each step picks its own. The
number of masks has to be known in advance, so Dropout inside a loop
requires `max_steps`. The dropout probability and the training flag must be
Python constants for the same reason. In evaluation mode Dropout does
nothing and none of this applies.
