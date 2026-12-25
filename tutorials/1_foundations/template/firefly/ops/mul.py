from firefly.ops.base import Array, DiffOp


class Mul(DiffOp):
    def forward(self, *buffers: Array, **kwargs: object) -> Array:
        # TODO
        raise NotImplementedError("This method needs to be implemented.")

    def backward(self, grad: Array) -> tuple[Array, Array]:
        # TODO
        raise NotImplementedError("This method needs to be implemented.")
