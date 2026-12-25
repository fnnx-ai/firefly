# Control flow

Python conditionals choose a path while tracing. For a runtime decision,
use `ff.cond` with a scalar boolean tensor and two zero-argument functions.
Both functions are traced and must return matching structures, shapes, and
dtypes. Use `ff.where` for elementwise selection.

## One step per sequence item

`ff.scan` calls `step(state, item)` with a slice along the scan axis. Return
`(next_state, output)`. The result is the final state and all outputs stacked
along the output axis.

```python
import firefly as ff


def accumulate(total: ff.Tensor, item: ff.Tensor) -> tuple[ff.Tensor, ff.Tensor]:
    updated = ff.cond(item > 0, lambda: total + item, lambda: total)
    return updated, updated


values = ff.tensor([1.0, -2.0, 3.0], requires_grad=True)
final, prefix = ff.scan(accumulate, ff.tensor(0.0), values)
assert prefix.tolist() == [1.0, 1.0, 4.0]
final.backward()
assert values.grad is not None
assert values.grad.tolist() == [1.0, 0.0, 1.0]
```

## Stopping at runtime

`ff.loop` calls `step(index, state)` with a zero-based int64 tensor. Return
`(keep_going, next_state)`. The update that returns false is included in
the final state. A false initial `condition` skips the loop. Supply
`max_steps` for training and C export.

Both scans and loops keep state shapes and dtypes fixed. For a growing
sequence, carry `ff.BoundedTensor.state` as a pair of storage and length.
Reconstruct the bounded tensor with the same axis inside the step.
