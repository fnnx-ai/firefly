import inspect
import json
from types import ModuleType

import pytest

import firefly as ff
from firefly.__main__ import main


def test_overview_points_to_installed_api(capsys: pytest.CaptureFixture[str]) -> None:
    main([])
    output = capsys.readouterr().out
    assert ff.__version__ in output
    assert "import firefly as ff" in output
    assert "--search" in output
    assert "--json" in output
    assert "ff.optim.schedules" in output
    assert "MultiheadAttention" in output
    assert "_module_key" not in output


def test_catalog_matches_public_exports(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["version"] == ff.__version__
    symbols = {entry["name"]: entry for entry in data["symbols"]}
    assert len(symbols) == len(data["symbols"])
    pending: list[tuple[str, ModuleType]] = [("ff", ff)]
    while pending:
        path, module = pending.pop()
        assert symbols[path]["kind"] == "module"
        for key in module.__all__:
            name = f"{path}.{key}"
            assert name in symbols
            value = getattr(module, key)
            if isinstance(value, ModuleType):
                pending.append((name, value))
            elif inspect.isfunction(value):
                assert symbols[name]["signature"] == str(inspect.signature(value))
    assert "ff.nn.functional.scaled_dot_product_attention" in symbols
    assert "ff.nn.functional.sparse_moe" in symbols
    assert "ff.fnnx.save" in symbols
    assert "ff.Tensor.backward" in symbols
    assert "ff.nn.Module.register_buffer" in symbols
    assert "ff.nn.functional.Callable" not in symbols
    assert "ff._graph" not in symbols


@pytest.mark.parametrize(
    "name", ["nn.Linear", "ff.nn.Linear", "firefly.nn.Linear", "Linear"]
)
def test_layer_help_includes_call_signature(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    main([name])
    output = capsys.readouterr().out
    assert output.startswith("ff.nn.Linear(in_features:")
    assert "ff.nn.Linear.forward(self, input:" in output
    assert "ff.nn.Linear.parameters(" not in output


def test_exact_lookup_supports_inherited_methods_and_properties(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--json", "optim.AdamW.zero_grad"])
    (entry,) = json.loads(capsys.readouterr().out)["symbols"]
    assert entry["kind"] == "method"
    assert entry["signature"] == str(inspect.signature(ff.optim.AdamW.zero_grad))
    main(["Tensor.grad"])
    assert "gradient" in capsys.readouterr().out
    main(["Tensor.shape"])
    assert "tuple[int, ...]" in capsys.readouterr().out


def test_dtype_lookup_lists_supported_types(capsys: pytest.CaptureFixture[str]) -> None:
    main(["DType"])
    output = capsys.readouterr().out
    for dtype in ff.DType:
        assert f"ff.DType.{dtype.name}" in output


def test_search_matches_names_and_usage(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--search", "recurrent", "--json"])
    symbols = json.loads(capsys.readouterr().out)["symbols"]
    scan = next(entry for entry in symbols if entry["name"] == "ff.scan")
    assert scan["doc"] == inspect.getdoc(ff.scan)
    assert scan["signature"] == str(inspect.signature(ff.scan))
    main(["--search", "no-matching-api", "--json"])
    assert json.loads(capsys.readouterr().out)["symbols"] == []


@pytest.mark.parametrize(
    ("term", "name"),
    [
        ("CROSS ENTROPY", "ff.cross_entropy"),
        ("multi-head attention", "ff.nn.MultiheadAttention"),
        ("control flow", "ff.cond"),
        ("GPU", "ff.default_device"),
        ("checkpoint", "ff.load_checkpoint"),
    ],
)
def test_find_by_topic(
    term: str, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["--search", term])
    assert name in capsys.readouterr().out


@pytest.mark.parametrize(
    "name", ["ff.nn.Lineer", "ff.__dict__", "ff.nn.Module.__mro__"]
)
def test_invalid_api_shows_a_hint_without_a_traceback(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        main([name])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--search" in message
    assert "Traceback" not in message
    if name == "ff.nn.Lineer":
        assert "ff.nn.Linear" in message
