import argparse
import sys
from collections.abc import Iterator, Sequence
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

_ENTRY = "SKILL.md"


def _entries(folder: Traversable) -> Iterator[Traversable]:
    if not folder.is_dir():
        return
    for entry in sorted(folder.iterdir(), key=lambda item: item.name):
        if entry.name.startswith(".") or entry.name in {"__init__.py", "__pycache__"}:
            continue
        if isinstance(entry, Path) and entry.is_symlink():
            continue
        yield entry


def _skill_files(
    folder: Traversable, prefix: str = ""
) -> Iterator[tuple[str, Traversable]]:
    for entry in _entries(folder):
        path = prefix + entry.name
        if entry.is_dir():
            yield from _skill_files(entry, path + "/")
        elif entry.is_file():
            yield path, entry


def _installed_skills() -> dict[str, dict[str, Traversable]]:
    skills = {}
    for folder in _entries(files("firefly") / "skills"):
        if folder.is_dir():
            resources = dict(_skill_files(folder))
            if _ENTRY in resources:
                skills[folder.name] = resources
    return skills


def _description(entry: Traversable) -> str:
    # Package skills keep the description on one line in the front matter.
    lines = entry.read_text(encoding="utf-8").splitlines()
    if lines and lines[0] == "---":
        for line in lines[1:]:
            if line == "---":
                break
            if line.startswith("description:"):
                return line.partition(":")[2].strip().strip("\"'")
    return ""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m firefly skills",
        description="Agent skills for the installed version of Firefly.",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List skills and their descriptions.")
    show = commands.add_parser("show", help="Print a skill or one of its files.")
    show.add_argument("name")
    show.add_argument("file", nargs="?", help="Relative path from the files command.")
    listing = commands.add_parser("files", help="List the files in a skill.")
    listing.add_argument("name")
    return parser


def run_cli(argv: Sequence[str]) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    skills = _installed_skills()
    if args.action == "list":
        if not skills:
            sys.stdout.write("No skills in this package.\n")
        for name, resources in skills.items():
            sys.stdout.write(f"{name}: {_description(resources[_ENTRY])}\n")
        return

    if args.name not in skills:
        available = ", ".join(skills) or "none"
        parser.exit(
            1, f"{parser.prog}: unknown skill '{args.name}'. Skills: {available}\n"
        )

    # Resolve requests only against the files advertised by this package.
    resources = skills[args.name]
    paths = sorted(resources)
    if args.action == "files":
        sys.stdout.write("\n".join(paths) + "\n")
        return

    if args.file is not None:
        if args.file not in resources:
            parser.exit(
                1,
                f"{parser.prog}: skill '{args.name}' has no file '{args.file}'. "
                f"Files: {', '.join(paths)}\n",
            )
        sys.stdout.write(resources[args.file].read_text(encoding="utf-8"))
        return

    sys.stdout.write(resources[_ENTRY].read_text(encoding="utf-8").rstrip("\n") + "\n")
    paths.remove(_ENTRY)
    if paths:
        sys.stdout.write(
            f"\n---\n\nRead a file with `{parser.prog} show {args.name} <file>`.\n\n"
        )
        for path in paths:
            sys.stdout.write(f"- {path}\n")
