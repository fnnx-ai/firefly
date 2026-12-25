from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from firefly.ops import (
    Add,
    Div,
    MatMul,
    Mul as Mul,
    ReduceSum,
    ReLU,
    Sub,
)
from firefly.ops.base import Array, BaseOp


class Tensor:
    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        store_grad_non_leaf: bool = False,
    ) -> None:
        if isinstance(data, float):
            data = np.array([data], dtype=np.float32)
        elif isinstance(data, int):
            data = np.array([data], dtype=np.int64)
        self.buffer: Array = np.asarray(data)
        self.requires_grad = requires_grad
        self.store_grad_non_leaf = store_grad_non_leaf
        self.grad: Tensor | None = None
        self.creator: BaseOp | None = None
        self.parents: tuple[Tensor, ...] | None = None

    def __repr__(self) -> str:
        return (
            f"Tensor({self.buffer}, shape = {self.buffer.shape}, "
            f"requires_grad = {self.requires_grad})"
        )

    def __matmul__(self, other: Tensor) -> Tensor:
        return apply_op(MatMul, self, other)

    def __mul__(self, other: Tensor) -> Tensor:
        # TODO
        raise NotImplementedError("This method needs to be implemented.")

    def __add__(self, other: Tensor) -> Tensor:
        return apply_op(Add, self, other)

    def __sub__(self, other: Tensor) -> Tensor:
        return apply_op(Sub, self, other)

    def __truediv__(self, other: Tensor) -> Tensor:
        return apply_op(Div, self, other)

    def relu(self) -> Tensor:
        return apply_op(ReLU, self)

    def reduce_sum(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        return apply_op(ReduceSum, self, axis=axis, keepdims=keepdims)

    def to_numpy(self) -> Array:
        return self.buffer.copy()

    def backward(self, grad_output: Tensor | None = None) -> None:
        # TODO
        raise NotImplementedError("This method needs to be implemented.")

    def zero_grad(self) -> None:
        self.grad = None


def apply_op(op_class: type[BaseOp], *args: Tensor, **kwargs: object) -> Tensor:
    # TODO
    raise NotImplementedError("This method needs to be implemented.")
