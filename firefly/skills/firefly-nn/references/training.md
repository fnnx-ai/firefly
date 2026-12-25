# Training and checkpoints

## A cached training step

Create the model and optimizer once. Pass batches into the decorated function
so replay uses fresh data. For classification, pass raw logits and integer
class indices to `ff.cross_entropy`.

```python
import firefly as ff

ff.manual_seed(42)
model = ff.nn.Linear(2, 2)
optimizer = ff.optim.SGD(model.parameters(), lr=0.1)


@ff.graph
def train_step(x: ff.Tensor, labels: ff.Tensor) -> ff.Tensor:
    optimizer.zero_grad()
    loss = ff.cross_entropy(model(x), labels)
    loss.backward()
    optimizer.step()
    return loss


x = ff.tensor([[1.0, 0.0], [0.0, 1.0]])
labels = ff.tensor([0, 1], dtype=ff.int64)
initial = train_step(x, labels).item()
for _ in range(8):
    train_step(x, labels)
assert ff.cross_entropy(model(x), labels).item() < initial
```

Keep the step on one device. The optimizer update is the last operation.
Returned tensors are detached snapshots from before the update. Read them
outside the function. In an uncached loop, read the lazy loss before updating
parameters if you need the pre-update value.

## When a step retraces

Check batch shapes, dtypes, devices, gradient flags, Python arguments, and
public scalar settings on the model. Pass frequently changing scalars as
tensors. Python side effects run during tracing. If other captured Python
state changes, use `ff.clear_cache` to discard the old traces.

## Trainer and resume

With `ff.Trainer`, implement `training_step(batch)` to return a scalar loss
or a mapping containing `loss`. Return an optimizer or an optimizer and
schedule pair from `configure_optimizers()`. The trainer handles gradients
and updates. Set `graph=True` to cache the whole step.

Use `ff.save_checkpoint(model, optimizer, path)` to save training state.
Recreate the same architecture and its optimizer before calling
`ff.load_checkpoint(model, optimizer, path)`. Resume with that optimizer.
Checkpoints include Firefly random state. Restore the data order and batch
position separately when exact continuation matters.
