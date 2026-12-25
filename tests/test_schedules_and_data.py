from typing import Any, cast

import numpy as np
import pytest

import firefly as ff
from firefly.backends import get_backend

type Array = np.ndarray[Any, np.dtype[Any]]


def test_learning_rate_schedules_have_deterministic_boundary_values() -> None:
    constant = ff.optim.schedules.constant(0.3)
    decay = ff.optim.schedules.step_decay(0.4, step_size=3, gamma=0.5)
    cosine = ff.optim.schedules.cosine(1.0, total_steps=4, min_lr=0.2)
    warmup = ff.optim.schedules.linear_warmup_cosine(
        1.0,
        warmup_steps=2,
        total_steps=6,
        min_lr=0.2,
    )

    assert [constant(step) for step in (0, 5, 100)] == [0.3, 0.3, 0.3]
    assert [decay(step) for step in range(7)] == [
        0.4,
        0.4,
        0.4,
        0.2,
        0.2,
        0.2,
        0.1,
    ]
    np.testing.assert_allclose(
        [cosine(step) for step in range(6)],
        [1.0, 0.882842712474619, 0.6, 0.317157287525381, 0.2, 0.2],
    )
    np.testing.assert_allclose(
        [warmup(step) for step in range(7)],
        [0.0, 0.5, 1.0, 0.882842712474619, 0.6, 0.317157287525381, 0.2],
    )


def test_schedule_values_feed_optimizer_without_recompilation() -> None:
    ff.manual_seed(704)
    backend = get_backend("numpy")
    parameter = ff.Parameter(np.asarray([1.0], dtype=np.float32))
    optimizer = ff.optim.SGD((parameter,), lr=0.1)
    schedule = ff.optim.schedules.step_decay(0.1, step_size=1, gamma=0.5)

    ff.reduce_sum(parameter).backward()
    optimizer.lr = schedule(0)
    optimizer.step()
    optimizer.zero_grad()
    ff.reduce_sum(parameter).backward()
    compile_count = backend.compile_count
    optimizer.lr = schedule(1)
    optimizer.step()

    assert optimizer.lr == 0.05
    assert backend.compile_count == compile_count


def test_schedules_validate_configuration_and_steps() -> None:
    with pytest.raises(ValueError, match="lr"):
        ff.optim.schedules.constant(-0.1)
    with pytest.raises(ValueError, match="step_size"):
        ff.optim.schedules.step_decay(0.1, step_size=0)
    with pytest.raises(ValueError, match="gamma"):
        ff.optim.schedules.step_decay(0.1, step_size=2, gamma=-1.0)
    with pytest.raises(ValueError, match="total_steps"):
        ff.optim.schedules.cosine(0.1, total_steps=0)
    with pytest.raises(ValueError, match="warmup_steps"):
        ff.optim.schedules.linear_warmup_cosine(
            0.1,
            warmup_steps=4,
            total_steps=4,
        )

    schedule = ff.optim.schedules.constant(0.1)
    with pytest.raises(ValueError, match="step"):
        schedule(-1)
    with pytest.raises(TypeError, match="step"):
        schedule(1.5)  # type: ignore[arg-type]


def test_data_loader_batches_arrays_and_honors_drop_last() -> None:
    values = np.arange(15, dtype=np.float32).reshape(5, 3)

    complete = cast(list[Array], list(ff.data.DataLoader(values, batch_size=2)))
    dropped = cast(
        list[Array],
        list(ff.data.DataLoader(values, batch_size=2, drop_last=True)),
    )

    assert [batch.shape for batch in complete] == [(2, 3), (2, 3), (1, 3)]
    assert [batch.shape for batch in dropped] == [(2, 3), (2, 3)]
    np.testing.assert_array_equal(np.concatenate(complete), values)
    assert len(ff.data.DataLoader(values, batch_size=2)) == 3
    assert len(ff.data.DataLoader(values, batch_size=2, drop_last=True)) == 2


def test_data_loader_preserves_tuple_and_dict_batch_structures() -> None:
    features = np.arange(24, dtype=np.float32).reshape(8, 3)
    labels = np.arange(8, dtype=np.int64)
    tuple_batch = next(iter(ff.data.DataLoader((features, labels), batch_size=3)))
    dict_batch = next(
        iter(
            ff.data.DataLoader(
                {"features": features, "labels": labels},
                batch_size=3,
            )
        )
    )

    assert isinstance(tuple_batch, tuple)
    assert [value.shape for value in tuple_batch] == [(3, 3), (3,)]
    assert isinstance(dict_batch, dict)
    assert list(dict_batch) == ["features", "labels"]
    assert [value.shape for value in dict_batch.values()] == [(3, 3), (3,)]


def test_data_loader_seeded_shuffle_is_reproducible_across_epochs() -> None:
    values = np.arange(20, dtype=np.int64)
    first = ff.data.DataLoader(values, batch_size=4, shuffle=True, seed=705)
    second = ff.data.DataLoader(values, batch_size=4, shuffle=True, seed=705)

    first_epochs = [np.concatenate(cast(list[Array], list(first))) for _ in range(2)]
    second_epochs = [np.concatenate(cast(list[Array], list(second))) for _ in range(2)]

    np.testing.assert_array_equal(first_epochs[0], second_epochs[0])
    np.testing.assert_array_equal(first_epochs[1], second_epochs[1])
    assert not np.array_equal(first_epochs[0], first_epochs[1])
    np.testing.assert_array_equal(np.sort(first_epochs[0]), values)


def test_data_loader_rejects_mismatched_or_invalid_datasets() -> None:
    with pytest.raises(ValueError, match="same first dimension"):
        ff.data.DataLoader(
            (np.zeros((3, 2)), np.zeros((4,))),
            batch_size=2,
        )
    with pytest.raises(ValueError, match="at least one"):
        ff.data.DataLoader({}, batch_size=2)
    with pytest.raises(ValueError, match="rank"):
        ff.data.DataLoader(np.asarray(1), batch_size=2)
    with pytest.raises(ValueError, match="batch_size"):
        ff.data.DataLoader(np.zeros((3, 2)), batch_size=0)
