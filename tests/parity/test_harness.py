import numpy as np
import pytest

from tests.parity.harness import assert_close


def test_assert_close_rejects_broadcastable_shape_mismatches() -> None:
    with pytest.raises(AssertionError, match="shapes differ"):
        assert_close(np.ones((2, 1)), np.ones(2))


def test_assert_close_rejects_matching_nan_values() -> None:
    with pytest.raises(AssertionError):
        assert_close(np.asarray([np.nan]), np.asarray([np.nan]))
