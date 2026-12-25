from firefly.ops.base import Array, DiffOp


class Sub(DiffOp):
    def forward(self, *buffers: Array, **kwargs: object) -> Array:
        assert len(buffers) == 2, "Sub requires exactly 2 inputs"
        self.buffers = buffers
        return buffers[0] - buffers[1]

    def backward(self, grad: Array) -> tuple[Array, Array]:
        a, b = self.buffers
        return (
            self.maybe_debroadcast_grad(grad, a),
            self.maybe_debroadcast_grad(-grad, b),
        )
