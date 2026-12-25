from collections.abc import Callable
from typing import cast

import numpy as np

from firefly.ir.control import _options
from firefly.ir.model import Array, Graph
from firefly.ir.reference.context import ReferenceKernelContext


def control_kernel(context: ReferenceKernelContext) -> tuple[Array, ...]:
    attrs = context.attributes
    key = "body"
    if context.op_type == "If":
        key = "then_branch" if bool(context.input(0)) else "else_branch"
    body = cast(Graph, attrs[key])
    executable = context.bodies[key]
    feeds = {v.name: context.scope[v.name] for v in body.captures}

    def run(*args: Array) -> tuple[Array, ...]:
        feeds.update((v.name, a) for v, a in zip(body.inputs, args, strict=True))
        return executable.run(feeds)

    if context.op_type == "If":
        return run()
    if context.op_type == "Scan":
        return _run_scan(context, run)
    active = context.input(1)
    states = tuple(context.input(i) for i in range(2, len(context.inputs)))
    limit = None if context.inputs[0] is None else int(context.input(0))
    index = 0
    while bool(active) and (limit is None or index < limit):
        result = run(np.asarray(index, dtype=np.int64), active, *states)
        active, states = result[0], result[1:]
        index += 1
    return states


def _run_scan(
    context: ReferenceKernelContext, run: Callable[..., tuple[Array, ...]]
) -> tuple[Array, ...]:
    attrs = context.attributes
    count = context.int_attribute("num_scan_inputs")
    n = len(context.inputs) - count
    states = tuple(context.input(i) for i in range(n))
    seqs = [
        np.moveaxis(context.input(i), a, 0)[:: (-1 if d else 1)]
        for i, (a, d) in enumerate(
            zip(
                _options(attrs, "scan_input_axes", count),
                _options(attrs, "scan_input_directions", count),
                strict=True,
            ),
            n,
        )
    ]
    out_specs = context.outputs[n:]
    arrays = [np.empty(v.shape, dtype=v.dtype.value) for v in out_specs]
    views = [
        np.moveaxis(v, a, 0)[:: (-1 if d else 1)]
        for v, a, d in zip(
            arrays,
            _options(attrs, "scan_output_axes", len(arrays)),
            _options(attrs, "scan_output_directions", len(arrays)),
            strict=True,
        )
    ]
    for i in range(len(seqs[0])):
        result = run(*states, *(np.asarray(seq[i]) for seq in seqs))
        states = result[:n]
        for view, item in zip(views, result[n:], strict=True):
            view[i] = item
    return (*states, *arrays)
