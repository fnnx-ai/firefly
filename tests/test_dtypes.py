import numpy as np
import pytest

from firefly import (
    DType,
    bool,
    float16,
    float32,
    float64,
    int8,
    int32,
    int64,
    normalize_dtype,
    uint8,
)
from firefly.dtypes import DTypeLike


def test_supported_dtypes_match_profile() -> None:
    assert set(DType) == {
        float16,
        float32,
        float64,
        int8,
        int32,
        int64,
        bool,
        uint8,
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("float32", float32),
        (np.dtype("float64"), float64),
        (np.float16, float16),
        (np.int64, int64),
        (np.bool_, bool),
    ],
)
def test_normalize_dtype_accepts_common_numpy_forms(
    value: DTypeLike,
    expected: DType,
) -> None:
    assert normalize_dtype(value) is expected


@pytest.mark.parametrize("value", ["complex64", "uint32", "object"])
def test_normalize_dtype_rejects_dtypes_outside_profile(value: str) -> None:
    with pytest.raises(TypeError, match="Supported dtypes"):
        normalize_dtype(value)
