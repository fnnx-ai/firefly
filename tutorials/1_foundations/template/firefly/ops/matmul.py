import numpy as np

from firefly.ops.base import Array, DiffOp


class MatMul(DiffOp):
    def forward(self, *buffers: Array, **kwargs: object) -> Array:
        assert len(buffers) == 2, "MatMul requires exactly 2 inputs"
        self.inputs = buffers
        return self.inputs[0] @ self.inputs[1]

    def backward(self, grad: Array) -> tuple[Array, Array]:
        a, b = self.inputs

        axes_a = list(range(a.ndim))
        axes_a[-2], axes_a[-1] = axes_a[-1], axes_a[-2]
        a_transposed = np.transpose(a, axes=axes_a)

        axes_b = list(range(b.ndim))
        axes_b[-2], axes_b[-1] = axes_b[-1], axes_b[-2]
        b_transposed = np.transpose(b, axes=axes_b)

        grad_a = np.matmul(grad, b_transposed)
        grad_b = np.matmul(a_transposed, grad)

        return (
            self.maybe_debroadcast_grad(grad_a, a),
            self.maybe_debroadcast_grad(grad_b, b),
        )
