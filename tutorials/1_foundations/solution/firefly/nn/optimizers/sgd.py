from firefly.nn.optimizers.base import BaseOptimizer
from firefly.nn.parameter import Parameter
from firefly.tensor import Tensor


class SGD(BaseOptimizer):
    def __init__(self, parameters: list[Parameter], lr: float = 0.01) -> None:
        super().__init__(parameters)
        self.lr = Tensor(lr)

    def step(self) -> None:
        for param in self.parameters:
            if param.tensor.grad is None:
                raise ValueError("Parameter has no gradient.")
            param.update(param.tensor - self.lr * param.tensor.grad)
