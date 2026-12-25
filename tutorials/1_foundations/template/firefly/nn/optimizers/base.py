from firefly.nn.parameter import Parameter


class BaseOptimizer:
    def __init__(self, parameters: list[Parameter]) -> None:
        self.parameters = parameters

    def zero_grad(self) -> None:
        for param in self.parameters:
            param.tensor.zero_grad()

    def step(self) -> None:
        raise NotImplementedError("Step method not implemented.")
