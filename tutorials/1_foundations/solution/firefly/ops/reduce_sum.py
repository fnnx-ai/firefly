from typing import cast

import numpy as np

from firefly.ops.base import Array, DiffOp


class ReduceSum(DiffOp):
    def forward(
        self,
        *buffers: Array,
        **kwargs: object,
    ) -> Array:
        assert len(buffers) == 1, "ReduceSum requires exactly 1 input"
        self.buffer = buffers[0]
        self.axis = cast(int | tuple[int, ...] | None, kwargs.get("axis"))
        self.keepdims = bool(kwargs.get("keepdims", False))
        if self.keepdims:
            return np.sum(self.buffer, axis=self.axis, keepdims=True)
        return np.asarray(np.sum(self.buffer, axis=self.axis))

    def backward(self, grad: Array) -> tuple[Array, ...]:
        input_shape = self.buffer.shape
        grad_shape = list(input_shape)

        if self.axis is None:
            grad_shape = [1] * len(input_shape)
        else:
            axes = [self.axis] if isinstance(self.axis, int) else self.axis
            for ax in axes:
                grad_shape[ax] = 1

        grad = np.reshape(grad, grad_shape)
        return (np.broadcast_to(grad, input_shape),)
