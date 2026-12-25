import inspect
import re
from operator import attrgetter
from pathlib import Path

import pytest

import firefly as ff

_ROOT = Path(__file__).resolve().parents[1]
_PAGES = [_ROOT / "README.md", *sorted((_ROOT / "docs").glob("*.md"))]


def test_readme_uses_fnnx_project_logo() -> None:
    readme = (_ROOT / "README.md").read_text()
    logo = re.search(
        r'<img\b[^>]*src="https://fnnx\.ai/logos/firefly\.svg"[^>]*>', readme
    )
    assert logo is not None
    # GitHub adds a background when both image dimensions are set.
    assert len(re.findall(r"\s(?:width|height)\s*=", logo[0])) == 1


@pytest.mark.parametrize("page", _PAGES, ids=lambda path: path.name)
def test_reference_api(page: Path) -> None:
    references = re.findall(r"`ff\.([\w.]+)(\([^`]*\))?`", page.read_text())
    assert references
    for name, signature in references:
        member = attrgetter(name)(ff)
        if signature:
            parameters = [
                p.replace(annotation=inspect.Parameter.empty)
                for p in inspect.signature(member).parameters.values()
            ]
            assert signature == str(inspect.Signature(parameters)), name


@pytest.mark.parametrize("page", _PAGES, ids=lambda path: path.name)
def test_reference_links(page: Path) -> None:
    for link in re.findall(r"\]\(([^)]+)\)", page.read_text()):
        if "://" in link:
            continue
        filename, _, anchor = link.partition("#")
        target = page.parent / filename if filename else page
        assert target.exists(), link
        if anchor:
            headings = re.findall(r"^#+ (.+)$", target.read_text(), re.MULTILINE)
            assert anchor in {h.lower().replace(" ", "-") for h in headings}, link
