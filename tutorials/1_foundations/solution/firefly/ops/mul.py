from firefly.ops.base import Array, DiffOp


class Mul(DiffOp):
    def forward(self, *buffers: Array, **kwargs: object) -> Array:
        assert len(buffers) == 2, "Mul requires exactly 2 inputs"
        self.inputs = buffers
        return buffers[0] * buffers[1]

    def backward(self, grad: Array) -> tuple[Array, Array]:
        a, b = self.inputs
        grad_a = self.maybe_debroadcast_grad(grad * b, a)
        grad_b = self.maybe_debroadcast_grad(grad * a, b)
        return (grad_a, grad_b)
