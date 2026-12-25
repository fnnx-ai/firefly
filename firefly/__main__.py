"""Look up the installed Firefly API and its agent skills."""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import textwrap
from collections.abc import Iterator, Sequence
from difflib import get_close_matches
from enum import Enum
from types import ModuleType
from typing import TypeAliasType

import firefly as ff

_SKILL_HINT = "python -m firefly skills show firefly-nn"


def _members(value: object) -> dict[str, object]:
    if isinstance(value, ModuleType):
        return {key: getattr(value, key) for key in sorted(value.__all__)}
    if isinstance(value, type):
        if issubclass(value, Enum):
            return dict(value.__members__)
        return {
            key: member
            for key, member in inspect.getmembers_static(value)
            if not key.startswith("_")
            and (inspect.isfunction(member) or isinstance(member, property))
        }
    return {}


def _public_api(module: ModuleType, path: str) -> Iterator[tuple[str, object]]:
    yield path, module
    for name, value in _members(module).items():
        qualified = f"{path}.{name}"
        if isinstance(value, ModuleType):
            yield from _public_api(value, qualified)
            continue
        yield qualified, value
        if isinstance(value, type):
            for key, member in _members(value).items():
                if key in vars(value) or key == "forward":
                    yield f"{qualified}.{key}", member


def _describe(name: str, value: object) -> dict[str, str]:
    signature = ""
    if isinstance(value, TypeAliasType):
        kind = "type"
        doc = str(value.__value__)
    elif isinstance(value, ModuleType):
        kind = "module"
        doc = inspect.getdoc(value) or ""
    elif isinstance(value, property):
        kind = "property"
        doc = inspect.getdoc(value) or ""
        if value.fget is not None:
            result = inspect.signature(value.fget).return_annotation
            if result is not inspect.Signature.empty:
                hint = (
                    result
                    if isinstance(result, str)
                    else inspect.formatannotation(result)
                )
                signature = f": {hint}"
    elif isinstance(value, type) and issubclass(value, Enum):
        kind = "enum"
        doc = inspect.cleandoc(value.__doc__ or "")
    elif callable(value):
        kind = "function"
        spec = inspect.signature(value)
        if isinstance(value, type):
            kind = "class"
            spec = spec.replace(return_annotation=inspect.Signature.empty)
        elif "." in getattr(value, "__qualname__", ""):
            kind = "method"
        signature = str(spec)
        doc = inspect.cleandoc(value.__doc__ or "")
    else:
        kind = "constant"
        doc = repr(value)
    return {"name": name, "kind": kind, "signature": signature, "doc": doc}


def _lookup(api: dict[str, object], name: str) -> dict[str, object]:
    if "." not in name and f"ff.{name}" not in api:
        matches = [path for path in api if path.endswith(f".{name}")]
        if len(matches) == 1:
            name = matches[0]
    if name == "firefly" or name.startswith("firefly."):
        name = "ff" + name[len("firefly") :]
    if name != "ff" and not name.startswith("ff."):
        name = "ff." + name
    parent, _, key = name.rpartition(".")
    if name not in api and parent in api:
        members = _members(api[parent])
        if key in members:
            return {name: members[key]}
    if name not in api:
        suggestions = get_close_matches(name, api, n=3)
        hint = f" Did you mean {', '.join(suggestions)}?" if suggestions else ""
        raise ValueError(f"Unknown Firefly API {name!r}.{hint} Try --search {key}.")
    value = api[name]
    return {name: value} | {
        f"{name}.{key}": child for key, child in _members(value).items()
    }


def _overview(api: dict[str, object]) -> str:
    lines = [
        f"Firefly {ff.__version__}    import firefly as ff",
        "python -m firefly NAME     Show signatures and usage",
        "python -m firefly --search TEXT     Search names and help",
        "Add --json for machine-readable API output.",
        f"{_SKILL_HINT}     Read the embedded agent skill",
    ]
    for name, value in api.items():
        if isinstance(value, ModuleType):
            lines.extend(
                ("", name, textwrap.fill("  ".join(sorted(value.__all__)), 88))
            )
    return "\n".join(lines)


def _format(symbols: list[dict[str, str]], *, detail: bool) -> str:
    lines = []
    members = []
    for index, entry in enumerate(symbols):
        name, signature, doc = entry["name"], entry["signature"], entry["doc"]
        if detail and index == 0:
            lines.append(name + signature)
            if doc:
                lines.append(doc)
        elif detail and symbols[0]["kind"] == "class":
            if name.endswith(".forward") or len(symbols) == 2:
                lines.append(name + signature)
            else:
                members.append(name.rpartition(".")[2])
        else:
            summary = doc.partition("\n")[0]
            lines.append(f"{name}  {summary}".rstrip())
    if members:
        lines.extend(("", "Members", textwrap.fill("  ".join(members), 88)))
    return "\n".join(lines)


def _search_text(text: str) -> str:
    return re.sub(r"[\s_-]+", "", text.casefold())


def main(argv: Sequence[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "skills":
        from firefly._skills import run_cli

        run_cli(argv[1:])
        return
    parser = argparse.ArgumentParser(
        prog="python -m firefly",
        description=__doc__,
        epilog=f"Read the embedded agent skill with {_SKILL_HINT}.",
    )
    query = parser.add_mutually_exclusive_group()
    query.add_argument(
        "name", nargs="?", help="Public name such as nn.Linear or ff.scan"
    )
    query.add_argument("-s", "--search", metavar="TEXT", help="Search names and help")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    parser.add_argument("--version", action="version", version=ff.__version__)
    args = parser.parse_args(argv)
    api = dict(_public_api(ff, "ff"))
    if args.name is not None:
        try:
            api = _lookup(api, args.name)
        except ValueError as error:
            parser.error(str(error))
    elif args.search is None and not args.json:
        sys.stdout.write(_overview(api) + "\n")
        return

    symbols = [_describe(name, value) for name, value in api.items()]
    if args.search is not None:
        term = _search_text(args.search)
        if not term:
            parser.error("Provide a search term.")
        symbols = [
            entry
            for entry in symbols
            if term in _search_text(entry["name"]) or term in _search_text(entry["doc"])
        ]
    if args.json:
        sys.stdout.write(
            json.dumps({"version": ff.__version__, "symbols": symbols}) + "\n"
        )
    elif not symbols:
        parser.error(f"No public API matches {args.search!r}.")
    else:
        sys.stdout.write(_format(symbols, detail=args.name is not None) + "\n")


if __name__ == "__main__":
    main()
