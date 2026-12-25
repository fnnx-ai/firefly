from firefly.ops.base import Array, DiffOp


class Add(DiffOp):
    def forward(self, *buffers: Array, **kwargs: object) -> Array:
        assert len(buffers) == 2, "Add requires exactly 2 inputs"
        self.buffers = buffers
        return buffers[0] + buffers[1]

    def backward(self, grad: Array) -> tuple[Array, ...]:
        grad_a = self.maybe_debroadcast_grad(grad, self.buffers[0])
        grad_b = self.maybe_debroadcast_grad(grad, self.buffers[1])
        return (grad_a, grad_b)
