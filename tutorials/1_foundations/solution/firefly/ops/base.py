from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.number[Any]]


class BaseOp(ABC):
    differentiable: bool

    @abstractmethod
    def forward(self, *buffers: Array, **kwargs: object) -> Array:
        pass

    @abstractmethod
    def backward(self, grad: Array) -> tuple[Array, ...]:
        pass


class DiffOp(BaseOp):
    differentiable = True

    def maybe_debroadcast_grad(self, grad: Array, source: Array) -> Array:
        input_shape = source.shape
        grad_shape = grad.shape

        if input_shape == grad_shape:
            return grad

        ndims_grad = len(grad_shape)
        ndims_input = len(input_shape)

        if ndims_grad > ndims_input:
            grad = np.sum(
                grad, axis=tuple(range(ndims_grad - ndims_input)), keepdims=False
            )

        grad_shape = grad.shape
        reduction_axes = []

        for i in range(len(grad_shape)):
            if grad_shape[i] > input_shape[i]:
                reduction_axes.append(i)

        if reduction_axes:
            grad = np.sum(grad, axis=tuple(reduction_axes), keepdims=True)

        return grad


class NonDiffOp(BaseOp):
    differentiable = False

    def backward(self, grad: Array) -> tuple[Array, ...]:
        raise RuntimeError("Called `backward()` of non-differentiable operation")
