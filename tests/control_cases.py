import numpy as np

from firefly.dtypes import DType, float32, int64
from firefly.ir import Array, AttributeValue, Graph, Initializer, Node, Value

type Case = tuple[tuple[Array, ...], dict[str, AttributeValue], int]


def control_cases() -> dict[str, Case]:
    one = Initializer.from_array("one", np.asarray(1, np.float32))
    two = Initializer.from_array("two", np.asarray(2, np.float32))
    state = Value("state", float32, ())
    item = Value("item", float32, ())
    total = Value("total", float32, ())
    output = Value("projected", float32, ())
    active = Value("active", DType.BOOL, ())
    iteration = Value("iteration", int64, ())
    return {
        "If": (
            (np.asarray(True),),
            {
                "then_branch": Graph((), (one.value,), (), (one,)),
                "else_branch": Graph((), (two.value,), (), (two,)),
            },
            1,
        ),
        "Scan": (
            (np.asarray(0, np.float32), np.arange(5, dtype=np.float32)),
            {
                "num_scan_inputs": 1,
                "body": Graph(
                    (state, item),
                    (total, output),
                    (
                        Node("Add", (state, item), (total,)),
                        Node("Neg", (total,), (output,)),
                    ),
                ),
            },
            2,
        ),
        "Loop": (
            (np.asarray(3, np.int64), np.asarray(True), np.asarray(1, np.float32)),
            {
                "body": Graph(
                    (iteration, active, state),
                    (active, total),
                    (Node("Add", (state, one.value), (total,)),),
                    (one,),
                ),
            },
            1,
        ),
    }
