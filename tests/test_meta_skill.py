import json
import re
from pathlib import Path

import pytest

from firefly.__main__ import main

_REPO = Path(__file__).resolve().parents[1]
_META_SKILL = _REPO / "skills/firefly/SKILL.md"


def test_marketplace_resolves_to_meta_skill() -> None:
    marketplace = json.loads((_REPO / ".claude-plugin/marketplace.json").read_text())
    (plugin,) = marketplace["plugins"]
    folder = _REPO / plugin["source"]
    assert folder / "SKILL.md" == _META_SKILL
    manifest = json.loads((folder / ".claude-plugin/plugin.json").read_text())
    header = _META_SKILL.read_text().split("---\n")[1]
    fields = dict(line.split(": ", 1) for line in header.splitlines())
    assert manifest["name"] == plugin["name"] == fields["name"] == "firefly"
    assert fields["description"]


def test_meta_skill_loads_packaged_skill(capsys: pytest.CaptureFixture[str]) -> None:
    text = _META_SKILL.read_text()
    (name,) = re.findall(r"`python -m firefly skills show ([\w-]+)`", text)
    main(["skills", "show", name])
    assert capsys.readouterr().out.startswith(f"---\nname: {name}\n")
