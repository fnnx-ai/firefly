from enum import StrEnum
from typing import Any, Final

import numpy as np


class DType(StrEnum):
    """Tensor element types. Gradient tracking requires float32 or float64."""

    FLOAT32 = "float32"
    FLOAT64 = "float64"
    FLOAT16 = "float16"
    INT64 = "int64"
    INT32 = "int32"
    BOOL = "bool"
    INT8 = "int8"
    UINT8 = "uint8"


type DTypeLike = DType | str | np.dtype[Any] | type[np.generic]

float32: Final[DType] = DType.FLOAT32
float64: Final[DType] = DType.FLOAT64
float16: Final[DType] = DType.FLOAT16
int64: Final[DType] = DType.INT64
int32: Final[DType] = DType.INT32
bool: Final[DType] = DType.BOOL
int8: Final[DType] = DType.INT8
uint8: Final[DType] = DType.UINT8

_NUMPY_DTYPES: Final[dict[np.dtype[Any], DType]] = {
    np.dtype(dtype.value): dtype for dtype in DType
}
_SUPPORTED_NAMES: Final[str] = ", ".join(dtype.value for dtype in DType)


def normalize_dtype(value: DTypeLike) -> DType:
    if isinstance(value, DType):
        return value

    try:
        numpy_dtype = np.dtype(value)
    except TypeError as error:
        raise TypeError(
            f"Unsupported dtype {value!r}. Supported dtypes: {_SUPPORTED_NAMES}."
        ) from error

    try:
        return _NUMPY_DTYPES[numpy_dtype]
    except KeyError as error:
        raise TypeError(
            f"Unsupported dtype {numpy_dtype}. Supported dtypes: {_SUPPORTED_NAMES}."
        ) from error
