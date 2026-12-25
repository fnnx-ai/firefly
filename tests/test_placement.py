from typing import cast

import pytest

from firefly import Placement, parse_placement
from firefly.placement import BackendName, DeviceName


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("numpy", Placement("numpy", "cpu")),
        ("numpy:cpu", Placement("numpy", "cpu")),
        ("ort", Placement("ort", "cpu")),
        ("ort:cpu", Placement("ort", "cpu")),
        ("ort:cuda", Placement("ort", "cuda")),
        ("ort:cuda:1", Placement("ort", "cuda", 1)),
    ],
)
def test_parse_placement_accepts_supported_forms(
    value: str,
    expected: Placement,
) -> None:
    assert parse_placement(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "numpy:cuda",
        "numpy:cpu:0",
        "ort:",
        "ort:tpu",
        "ort:cpu:0",
        "ort:cuda:-1",
        "ort:cuda:not-an-index",
        "ort:cuda:1:extra",
    ],
)
def test_parse_placement_rejects_invalid_forms(value: str) -> None:
    with pytest.raises(ValueError, match="Invalid placement"):
        parse_placement(value)


def test_parse_placement_rejects_non_strings() -> None:
    with pytest.raises(TypeError, match="placement must be a string"):
        parse_placement(cast(str, 1))


def test_placement_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="backend"):
        Placement(cast(BackendName, "torch"), "cpu")


def test_placement_rejects_unknown_device() -> None:
    with pytest.raises(ValueError, match="device"):
        Placement("ort", cast(DeviceName, "tpu"))


@pytest.mark.parametrize("index", [True, 1.5])
def test_placement_rejects_non_integer_index(index: object) -> None:
    with pytest.raises(TypeError, match="index must be an integer"):
        Placement("ort", "cuda", cast(int, index))


def test_placement_has_a_canonical_string() -> None:
    assert str(parse_placement("numpy:cpu")) == "numpy"
    assert str(parse_placement("ort")) == "ort:cpu"
    assert str(parse_placement("ort:cuda:0")) == "ort:cuda:0"
