from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from firefly.dtypes import DType, int64
from firefly.ir.inference import InferenceContext, ValueSpec
from firefly.ir.model import AttributeValue, Graph, Value


def _options(attrs: Mapping[str, AttributeValue], key: str, n: int) -> tuple[int, ...]:
    values = cast(tuple[int, ...], attrs.get(key, (0,) * n))
    if len(values) != n or (
        key.endswith("directions") and any(d not in (0, 1) for d in values)
    ):
        raise ValueError(f"Scan requires {n} valid entries in {key}")
    return values


def _specs(values: Sequence[Value]) -> tuple[ValueSpec, ...]:
    return tuple(ValueSpec(v.dtype, v.shape) for v in values)


def control_inference(context: InferenceContext) -> tuple[ValueSpec, ...]:
    attrs = context.attributes
    if context.operator.name == "If":
        then = cast(Graph, attrs["then_branch"])
        other = cast(Graph, attrs["else_branch"])
        if context.input(0).shape or then.inputs or other.inputs:
            context.fail("expected scalar predicate and branches without formal inputs")
        if _specs(then.outputs) != _specs(other.outputs):
            context.fail("branches must have matching output shapes and dtypes")
        outputs = _specs(then.outputs)
    elif context.operator.name == "Loop":
        body = cast(Graph, attrs["body"])
        bound = context.inputs[0]
        args = (
            ValueSpec(int64, ())
            if bound is None
            else ValueSpec(bound.dtype, bound.shape),
            *_specs(tuple(context.input(i) for i in range(1, len(context.inputs)))),
        )
        if args[:2] != (ValueSpec(int64, ()), ValueSpec(DType.BOOL, ())):
            context.fail("requires a scalar int64 bound and scalar bool condition")
        if _specs(body.inputs) != args or _specs(body.outputs) != args[1:]:
            context.fail(
                "body must preserve state shapes and dtypes and return "
                "a scalar bool condition"
            )
        outputs = args[2:]
    else:
        outputs = _infer_scan(context)
    if not outputs or context.count(len(outputs)) != len(outputs):
        context.fail("invalid output count for control-flow body")
    return outputs


def _infer_scan(context: InferenceContext) -> tuple[ValueSpec, ...]:
    attrs = context.attributes
    body = cast(Graph, attrs["body"])
    n = cast(int, attrs["num_scan_inputs"])
    states = len(context.inputs) - n
    m = len(body.outputs) - states
    if states < 0 or m < 0 or len(body.inputs) != len(context.inputs):
        context.fail("invalid body arity")
    initial = _specs(tuple(context.input(i) for i in range(states)))
    if initial != _specs(body.inputs[:states]) or initial != _specs(
        body.outputs[:states]
    ):
        context.fail("state shapes and dtypes must be invariant")
    _options(attrs, "scan_input_directions", n)
    _options(attrs, "scan_output_directions", m)
    length = None
    for i, axis in enumerate(_options(attrs, "scan_input_axes", n), states):
        x = context.input(i)
        if not -len(x.shape) <= axis < len(x.shape):
            context.fail("invalid input axis")
        axis %= len(x.shape)
        if length is not None and length != x.shape[axis]:
            context.fail("sequences must have equal lengths")
        length = x.shape[axis]
        if _specs([body.inputs[i]]) != (
            ValueSpec(x.dtype, x.shape[:axis] + x.shape[axis + 1 :]),
        ):
            context.fail("scan body input does not match sequence slice")
    if length is None:
        context.fail("expected at least one input sequence")
    outputs = list(initial)
    for value, axis in zip(
        body.outputs[states:], _options(attrs, "scan_output_axes", m), strict=True
    ):
        rank = len(value.shape) + 1
        if not -rank <= axis < rank:
            context.fail("invalid output axis")
        axis %= rank
        outputs.append(
            ValueSpec(value.dtype, (*value.shape[:axis], length, *value.shape[axis:]))
        )
    return tuple(outputs)
