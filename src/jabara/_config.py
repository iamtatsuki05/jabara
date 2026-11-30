"""Settings from a configuration file for a `jabara` command. See DESIGN.md, "CLI", "Configuration files".

The keys of a file are the destinations of the command's own parser, so an option added to a command is a key with no
edit here. `merge` validates the file against a pydantic model built from the parser and returns the arguments to
parse: the file's values as `--name=value` first, then the command line, so the command line wins, then the
positional arguments the command line left out.
"""

from __future__ import annotations

import json
import sys
from argparse import SUPPRESS, Action, ArgumentParser, ArgumentTypeError
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic_core import SchemaValidator, ValidationError, core_schema

from jabara.errors import MissingDependencyError

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

SUFFIXES = ".json, .yaml, .yml, or .toml"


class ConfigError(ValueError):
    """The file or one of its values is unusable. `jabara` reports it as a usage error."""


def load_config(path: str | Path) -> dict[str, Any]:
    """The mapping in a .json, .yaml, .yml, or .toml file. Any other suffix, a file that does not parse, and a top level
    that is not a mapping are a `ConfigError`; PyYAML is imported only for YAML."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in (".json", ".yaml", ".yml", ".toml"):
        raise ConfigError(f"{p}: a configuration file ends in {SUFFIXES}, not {p.suffix!r}")
    try:
        text = p.read_text(encoding="utf-8")
        if suffix == ".json":
            data = json.loads(text)
        elif suffix == ".toml":
            data = tomllib.loads(text)
        else:
            data = _yaml(text)
    except OSError as e:
        raise OSError(f"{p}: {e.strerror or e}") from None
    except (ValueError, RecursionError) as e:
        raise ConfigError(f"{p}: not valid {suffix[1:].upper()}: {' '.join(str(e).split())}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{p}: the top level must be a mapping of option names to values")
    return data


def _yaml(text: str) -> object:
    try:
        import yaml  # noqa: PLC0415 - only YAML needs PyYAML, an optional dependency
    except ImportError:
        raise MissingDependencyError(
            "reading a YAML file needs PyYAML; install it with: pip install 'jabara[yaml]'"
        ) from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(e) from None


def _converter(action: Action) -> Callable[[object], object]:
    """Check a value of the file with the type of its option, the one that checks the same value on the command line.
    The type's base class decides what the file may hold: a string for a path, an integer for a count, a list of
    strings (joined with commas) for a list."""
    # A Literal option has a function for its type: the file holds a string, and its choices are checked below.
    kind: Any = action.type if isinstance(action.type, type) else str
    accepted: Callable[[object], bool]
    if issubclass(kind, int):
        accepted, shape = (lambda v: isinstance(v, int) and not isinstance(v, bool)), "an integer"
    elif issubclass(kind, list):
        accepted, shape = (lambda v: isinstance(v, list) and all(isinstance(i, str) for i in v)), "a list of strings"
    else:
        accepted, shape = (lambda v: isinstance(v, str)), "a string"

    def convert(value: object) -> object:
        if not accepted(value):
            raise ValueError(f"expected {shape}, got {json.dumps(value, default=str)}")
        if action.choices is not None and value not in action.choices:
            raise ValueError(f"must be one of {', '.join(map(str, action.choices))}, got {json.dumps(value)}")
        try:
            return kind(",".join(value) if isinstance(value, list) else value)
        except ArgumentTypeError as e:
            raise ValueError(str(e)) from None

    return convert


def actions(parser: ArgumentParser) -> list[Action]:
    """The arguments of `parser`; argparse lists them only in `_actions`."""
    return parser._actions  # noqa: SLF001


def keys(parser: ArgumentParser, skip: frozenset[str]) -> list[str]:
    """The keys of a file for `parser`: the destination of each of its options and arguments, except those in `skip`."""
    return sorted({a.dest for a in actions(parser) if a.dest != SUPPRESS and a.dest not in skip})


def _model(parser: ArgumentParser, skip: frozenset[str]) -> SchemaValidator:
    """A validator for the file: each key of `parser` is optional, a switch is a bool, and no other key is accepted."""
    by_dest = {a.dest: a for a in actions(parser)}
    fields = {
        key: core_schema.typed_dict_field(
            core_schema.bool_schema(strict=True)
            if by_dest[key].nargs == 0
            else core_schema.no_info_plain_validator_function(_converter(by_dest[key])),
            required=False,
        )
        for key in keys(parser, skip)
    }
    return SchemaValidator(core_schema.typed_dict_schema(fields, extra_behavior="forbid"))


def _message(path: Path, command: str, e: ValidationError, valid: list[str]) -> str:
    err = e.errors()[0]
    key = str(err["loc"][0]) if err["loc"] else ""
    if err["type"] == "extra_forbidden":
        return f"{path}: unknown key {key!r}; the keys of {command} are {', '.join(valid)}"
    reason = err["msg"].removeprefix("Value error, ")
    if err["type"] == "bool_type":
        reason = f"expected true or false, got {json.dumps(err['input'], default=str)}"
    return f"{path}: key {key!r}: {reason}"


def _tokens(values: dict[str, Any], parser: ArgumentParser) -> tuple[list[str], dict[str, str]]:
    """The file's options as `--name=value` tokens, and its positional arguments by name."""
    options: list[str] = []
    positionals: dict[str, str] = {}
    positional = {a.dest for a in actions(parser) if not a.option_strings}
    for name, value in sorted(values.items()):
        flag = name.replace("_", "-")
        if name in positional:
            positionals[name] = str(value)
        elif isinstance(value, bool):
            options.append(f"--{flag}={str(value).lower()}")
        elif isinstance(value, list):
            options.append(f"--{flag}={','.join(value)}")
        else:
            options.append(f"--{flag}={value}")
    return options, positionals


def merge(parser: ArgumentParser, args: list[str], *, option: str, skip: frozenset[str]) -> list[str]:
    """`args` with the settings of the file that its `option` (a dest) names, or `args` itself without one.

    Values are validated before any is used. The returned list is for the parser to check as usual, so a missing
    positional argument or a value the file and the command line disagree on gets the same message as without a file.
    """
    probe = type(parser)(prog=parser.prog)
    probe.error = parser.error  # type: ignore[method-assign]  # a usage error shows the command's own usage line
    given_positionals = []
    for action in actions(probe):
        action.default = SUPPRESS
        if not action.option_strings:
            action.nargs, action.required = "?", False
            given_positionals.append(action.dest)
    # Before Python 3.12, argparse converts the default of an omitted optional positional with the argument's type, so
    # SUPPRESS comes back as a value; it still means "not given".
    seen = {k: v for k, v in vars(ArgumentParser.parse_args(probe, args)).items() if v != SUPPRESS}
    if option not in seen:
        return args
    path = Path(seen[option])
    command = parser.prog.split()[-1]
    try:
        values = _model(parser, skip).validate_python(load_config(path))
    except ValidationError as e:
        raise ConfigError(_message(path, command, e, keys(parser, skip))) from None
    options, positionals = _tokens(values, parser)
    # The command line fills the positional arguments from the left; the file fills the rest.
    rest = []
    for dest in (d for d in given_positionals if d not in seen):
        if dest not in positionals:
            break
        rest.append(positionals[dest])
    return [*options, *args, *rest]
