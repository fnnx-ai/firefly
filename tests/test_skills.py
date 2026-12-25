import posixpath
import re
import zipfile
from importlib.resources import files
from operator import attrgetter
from pathlib import Path
from unittest.mock import patch

import pytest

import firefly as ff
from firefly.__main__ import main

_SKILL = "firefly-nn"
_ROOT = files("firefly") / "skills" / _SKILL


def test_skill_discovery(capsys: pytest.CaptureFixture[str]) -> None:
    main([])
    assert f"python -m firefly skills show {_SKILL}" in capsys.readouterr().out
    main(["skills", "list"])
    listing = capsys.readouterr().out
    main(["skills", "show", _SKILL])
    rendered = capsys.readouterr().out
    main(["skills", "show", _SKILL, "SKILL.md"])
    entry = capsys.readouterr().out

    assert entry == (_ROOT / "SKILL.md").read_text(encoding="utf-8")
    fields = dict(line.split(": ", 1) for line in entry.split("---\n")[1].splitlines())
    assert fields["name"] == _SKILL
    assert fields["description"]
    assert listing == f"{_SKILL}: {fields['description']}\n"
    assert rendered.startswith(entry)
    assert f"python -m firefly skills show {_SKILL} <file>" in rendered


def test_skill_references_are_discoverable(capsys: pytest.CaptureFixture[str]) -> None:
    main(["skills", "files", _SKILL])
    paths = capsys.readouterr().out.splitlines()
    main(["skills", "show", _SKILL])
    rendered = capsys.readouterr().out
    links = re.findall(r"\]\((references/[^)]+)\)", rendered)
    assert links
    assert paths == sorted({"SKILL.md", *links})
    for path in paths:
        main(["skills", "show", _SKILL, path])
        content = capsys.readouterr().out
        assert content == _ROOT.joinpath(*path.split("/")).read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)#]+)\)", content):
            if "://" not in link:
                target = posixpath.join(posixpath.dirname(path), link)
                assert posixpath.normpath(target) in paths
        for name in re.findall(r"`ff\.([\w.]+)`", content):
            attrgetter(name)(ff)


def test_archived_skills(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = tmp_path / "package.zip"
    with zipfile.ZipFile(archive, "w") as package:
        for name in ("beta", "alpha"):
            package.writestr(
                f"skills/{name}/SKILL.md",
                f'---\nname: {name}\ndescription: "Use {name}."\n---\n',
            )
        package.writestr("skills/beta/references/model.md", "model reference\n")
        package.writestr("skills/beta/__pycache__/cached.pyc", b"")
        package.writestr("skills/beta/.hidden", "")
        package.writestr("skills/incomplete/notes.md", "")

    with (
        zipfile.ZipFile(archive) as package,
        patch("firefly._skills.files", return_value=zipfile.Path(package)),
    ):
        main(["skills", "list"])
        assert capsys.readouterr().out == "alpha: Use alpha.\nbeta: Use beta.\n"
        main(["skills", "files", "beta"])
        assert capsys.readouterr().out == "SKILL.md\nreferences/model.md\n"
        main(["skills", "show", "beta", "references/model.md"])
        assert capsys.readouterr().out == "model reference\n"
        main(["skills", "show", "alpha"])
        assert capsys.readouterr().out.endswith('description: "Use alpha."\n---\n')


@pytest.mark.parametrize(
    "arguments",
    [
        ["files", "unknown"],
        ["show", "../firefly-nn"],
        ["show", _SKILL, "missing.md"],
        ["show", _SKILL, "../../__init__.py"],
        ["show", _SKILL, "/SKILL.md"],
        ["show", _SKILL, "references//training.md"],
        ["show", _SKILL, "references\\training.md"],
        ["show", _SKILL, "references"],
    ],
)
def test_invalid_skill_request(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["skills", *arguments])
    assert error.value.code == 1
    result = capsys.readouterr()
    assert result.out == ""
    assert "python -m firefly skills" in result.err
    assert arguments[-1] in result.err
    assert "Traceback" not in result.err


@pytest.mark.parametrize("topic", ["training", "control-flow", "export"])
@pytest.mark.parametrize("device", ["numpy", "ort:cpu"])
def test_skill_examples(topic: str, device: str) -> None:
    text = (_ROOT / "references" / f"{topic}.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    assert blocks
    with ff.default_device(device):
        for block in blocks:
            exec(compile(block, f"{topic}.md", "exec"), {})
