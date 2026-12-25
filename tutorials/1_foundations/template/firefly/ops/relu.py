from firefly.ops.base import Array, DiffOp


class ReLU(DiffOp):
    def forward(self, *buffers: Array, **kwargs: object) -> Array:
        assert len(buffers) == 1, "ReLU requires exactly 1 input"
        a = buffers[0]
        self.mask = a > 0.0
        return a * self.mask

    def backward(self, grad: Array) -> tuple[Array]:
        return (grad * self.mask,)
