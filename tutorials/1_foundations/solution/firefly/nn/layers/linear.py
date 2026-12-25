from firefly.nn.module import Module
from firefly.nn.parameter import Parameter
from firefly.tensor import Tensor


class Linear(Module):
    def __init__(
        self, in_features: int, out_features: int, use_bias: bool = True
    ) -> None:
        super().__init__()
        self.weight = Parameter(shape=(in_features, out_features))
        if use_bias:
            self.bias = Parameter(shape=(out_features,))

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight.tensor
        if hasattr(self, "bias"):
            y = y + self.bias.tensor
        return y
