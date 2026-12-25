from collections.abc import Iterator

import pytest

import firefly as ff


@pytest.fixture(autouse=True)
def use_numpy_for_reference_tests(request: pytest.FixtureRequest) -> Iterator[None]:
    if request.module.__name__ == "tests.test_ort_backend":
        yield
        return
    with ff.default_device("numpy"):
        yield
