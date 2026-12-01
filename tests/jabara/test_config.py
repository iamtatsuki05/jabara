"""Running a command from a configuration file: formats, precedence, errors, and the keys."""

from __future__ import annotations

import json
import sys
from argparse import SUPPRESS
from pathlib import Path
from typing import Any

import pytest
import yaml

from jabara import _config
from jabara.cli import COMMANDS, _Configured, _parsers, main
from tests.jabara.test_cli import fails
from tests.jabara.test_files import write_safetensors_file

Capture = pytest.CaptureFixture[str]
CONFIGURED = [name for name, command in COMMANDS.items() if issubclass(command, _Configured)]
SETTINGS = {"path": "ckpt", "keep": True, "threads": 2, "base": "old"}
#: Every setting of `compress` at its default, `path` unset.
NO_SETTINGS = {
    "path": None,
    "keep": False,
    "threads": None,
    "base": None,
    "recursive": False,
    "dry_run": False,
    "delta": None,
    "part_size": None,
    "parts": None,
}


def dump(path: Path, data: dict[str, Any]) -> Path:
    """Write `data` in the format of the suffix of `path`."""
    if path.suffix == ".json":
        path.write_text(json.dumps(data))
    elif path.suffix in (".yaml", ".yml"):
        path.write_text(yaml.safe_dump(data))
    else:
        lines = []
        for key, value in data.items():
            toml = json.dumps(value)  # strings, integers, booleans, and lists of strings are the same in TOML
            lines.append(f"{key} = {toml}")
        path.write_text("\n".join(lines) + "\n")
    return path


def usage_error(capsys: Capture, *argv: str) -> str:
    """The one-line message of a command that must exit with status 2 for a bad file."""
    err = fails(capsys, *argv, code=2)
    assert err.startswith("jabara: ")
    assert len(err.splitlines()) == 1
    return err


def failure(capsys: Capture, *argv: str) -> str:
    """The one-line message of a command that must exit with status 1."""
    err = fails(capsys, *argv)
    assert err.startswith("jabara: ")
    assert len(err.splitlines()) == 1
    return err


def effective(capsys: Capture, *argv: str) -> dict[str, Any]:
    capsys.readouterr()
    main([*argv, "--show-config"])
    out, err = capsys.readouterr()
    assert err == ""
    shown: dict[str, Any] = json.loads(out)
    return shown


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml", ".toml", ".TOML"])
def test_each_format_is_read(tmp_path: Path, suffix: str) -> None:
    assert _config.load_config(dump(tmp_path / f"c{suffix}", SETTINGS)) == SETTINGS


@pytest.mark.parametrize("suffix", [".json", ".yaml", ".yml", ".toml"])
def test_each_format_runs_a_command(tmp_path: Path, capsys: Capture, suffix: str) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    config = dump(tmp_path / f"c{suffix}", {"path": str(tmp_path / "model.safetensors"), "keep": True, "threads": 2})
    capsys.readouterr()
    main(["compress", "--config", str(config)])
    assert (tmp_path / "model.safetensors").exists()
    assert (tmp_path / "model.safetensors.jbr").exists()
    assert capsys.readouterr().out.startswith(f"{tmp_path / 'model.safetensors.jbr'}: ")


def test_file_overrides_the_defaults(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.toml", SETTINGS)
    assert effective(capsys, "compress", "--config", str(config))["settings"] == {**NO_SETTINGS, **SETTINGS}
    assert effective(capsys, "compress", "x")["settings"] == {**NO_SETTINGS, "path": "x"}


def test_command_line_overrides_the_file(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.json", SETTINGS)
    shown = effective(capsys, "compress", "--config", str(config), "--keep=false", "--threads", "5", "other")
    assert shown["settings"] == {**NO_SETTINGS, "path": "other", "keep": False, "threads": 5, "base": "old"}
    # The command line wins wherever it stands relative to --config.
    shown = effective(capsys, "compress", "--threads=7", "--config", str(config))
    assert shown["settings"]["threads"] == 7


def test_jobs_is_a_key_of_decompress_and_the_command_line_wins(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.toml", {"path": "ckpt", "jobs": 4})
    assert effective(capsys, "decompress", "--config", str(config))["settings"]["jobs"] == 4
    assert effective(capsys, "decompress", "--config", str(config), "--jobs", "2")["settings"]["jobs"] == 2
    assert effective(capsys, "decompress", "ckpt")["settings"]["jobs"] == 1
    assert "jobs" in usage_error(capsys, "decompress", "--config", str(dump(tmp_path / "z.json", {"jobs": 0})), "x")


def test_command_line_positionals_fill_from_the_left(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.yaml", {"archive": "a.jbr", "out": "o.safetensors"})
    both = effective(capsys, "export-weights", "--config", str(config))
    assert both["settings"] == {"archive": "a.jbr", "out": "o.safetensors"}
    assert effective(capsys, "export-weights", "mine.jbr", "--config", str(config))["settings"] == {
        "archive": "mine.jbr",
        "out": "o.safetensors",
    }
    only_out = dump(tmp_path / "o.json", {"out": "o.safetensors"})
    # The file's OUT cannot become ARCHIVE: the command still lacks one.
    err = fails(capsys, "export-weights", "--config", str(only_out), "--show-config", code=2)
    assert "required" in err


def test_a_command_without_a_file_is_unchanged(capsys: Capture) -> None:
    assert effective(capsys, "ls", "x")["config"] is None


def test_command_name_and_file_are_shown(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.json", {"path": "x", "json": True})
    assert effective(capsys, "ls", "--config", str(config)) == {
        "command": "ls",
        "config": str(config),
        "settings": {"path": "x", "json": True, "recursive": False},
    }


def test_show_config_runs_nothing(tmp_path: Path, capsys: Capture) -> None:
    write_safetensors_file(tmp_path / "model.safetensors")
    effective(capsys, "compress", str(tmp_path / "model.safetensors"))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.safetensors"]


# Each case: the content of a JSON file, and what its error line must name.
BAD: dict[str, tuple[str, str]] = {
    "unknown key": ('{"path": "x", "bse": "y"}', "unknown key 'bse'"),
    "wrong command's key": ('{"path": "x", "repeats": 3}', "unknown key 'repeats'"),
    "the file's own option": ('{"path": "x", "config": "other.json"}', "unknown key 'config'"),
    "show_config is no key": ('{"path": "x", "show_config": true}', "unknown key 'show_config'"),
    "string for an integer": ('{"path": "x", "threads": "2"}', "key 'threads': expected an integer"),
    "zero threads": ('{"path": "x", "threads": 0}', "key 'threads': must be a positive integer"),
    "boolean for an integer": ('{"path": "x", "threads": true}', "key 'threads': expected an integer"),
    "string for a switch": ('{"path": "x", "keep": "true"}', "key 'keep': expected true or false"),
    "integer for a path": ('{"path": 5}', "key 'path': expected a string"),
    "empty path": ('{"path": ""}', "key 'path': an empty path is not accepted"),
    "dash path": ('{"path": "-x"}', "key 'path': '-x' starts with '-'"),
    "null": ('{"path": "x", "base": null}', "key 'base': expected a string, got null"),
    "list for a path": ('{"path": ["x"]}', "key 'path': expected a string"),
    "not valid JSON": ('{"path": ', "not valid JSON"),
    "top level is a list": ('["x"]', "the top level must be a mapping"),
}


@pytest.mark.parametrize("case", BAD)
def test_a_bad_file_is_a_usage_error_naming_file_and_key(tmp_path: Path, capsys: Capture, case: str) -> None:
    text, naming = BAD[case]
    config = tmp_path / "c.json"
    config.write_text(text)
    for extra in ([], ["--show-config"]):
        err = fails(capsys, "compress", "--config", str(config), *extra, code=2)
        assert err.startswith(f"jabara: {config}: ")
        assert len(err.splitlines()) == 1
        assert naming in err


def test_a_list_of_strings_is_a_list_of_codecs(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.toml", {"path": "x", "candidates": ["raw/1", "zstd/1"]})
    assert effective(capsys, "bench", "--config", str(config))["settings"]["candidates"] == ["raw/1", "zstd/1"]
    config = dump(tmp_path / "d.toml", {"path": "x", "candidates": "raw/1"})
    assert "key 'candidates': expected a list of strings" in usage_error(capsys, "bench", "--config", str(config))


def test_the_error_of_the_wrong_type_names_the_key_in_every_format(tmp_path: Path, capsys: Capture) -> None:
    for suffix in (".json", ".yaml", ".toml"):
        config = dump(tmp_path / f"c{suffix}", {"path": "x", "threads": "2"})
        assert f"{config}: key 'threads'" in usage_error(capsys, "compress", "--config", str(config))


def test_unsupported_suffix_is_a_usage_error(tmp_path: Path, capsys: Capture) -> None:
    config = tmp_path / "c.ini"
    config.write_text("path = x")
    err = usage_error(capsys, "compress", "--config", str(config))
    assert f"{config}: a configuration file ends in .json, .yaml, .yml, or .toml, not '.ini'" in err
    assert fails(capsys, "compress", "--config", str(config), "--show-config", code=2) == err


@pytest.mark.parametrize(("suffix", "text"), [(".toml", "path = "), (".yaml", "path: [x"), (".yml", "a: b: c")])
def test_malformed_files_are_usage_errors(tmp_path: Path, capsys: Capture, suffix: str, text: str) -> None:
    config = tmp_path / f"c{suffix}"
    config.write_text(text)
    err = fails(capsys, "compress", "--config", str(config), code=2)
    assert err.startswith(f"jabara: {config}: not valid {suffix[1:].upper()}")
    assert len(err.splitlines()) == 1


@pytest.mark.parametrize("text", ["just text", "- a\n- b\n", ""])
def test_a_yaml_top_level_that_is_no_mapping_is_refused(tmp_path: Path, capsys: Capture, text: str) -> None:
    config = tmp_path / "c.yaml"
    config.write_text(text)
    assert "top level must be a mapping" in usage_error(capsys, "compress", "--config", str(config))


def test_a_missing_file_is_an_error_of_status_1(tmp_path: Path, capsys: Capture) -> None:
    err = failure(capsys, "compress", "--config", str(tmp_path / "nope.toml"))
    assert err == f"jabara: {tmp_path / 'nope.toml'}: No such file or directory\n"


def test_yaml_without_pyyaml_says_how_to_install_it(
    tmp_path: Path, capsys: Capture, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = dump(tmp_path / "c.yaml", SETTINGS)
    monkeypatch.setitem(sys.modules, "yaml", None)
    err = failure(capsys, "compress", "--config", str(config))
    assert "PyYAML" in err
    assert "pip install 'jabara[yaml]'" in err
    # JSON and TOML do not need it.
    assert _config.load_config(dump(tmp_path / "c.toml", SETTINGS)) == SETTINGS


def test_yaml_is_read_with_safe_load(tmp_path: Path, capsys: Capture) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("path: !!python/object/apply:os.getcwd []\n")
    err = fails(capsys, "compress", "--config", str(config), code=2)
    assert "not valid YAML" in err
    assert len(err.splitlines()) == 1


def test_a_usage_error_of_the_command_line_still_shows_the_usage(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.toml", SETTINGS)
    err = fails(capsys, "compress", "--config", str(config), "--threads", "0", code=2)
    assert err.startswith("usage: jabara compress ")
    assert "[PATH]" not in err


@pytest.mark.parametrize("name", CONFIGURED)
def test_the_keys_are_the_options_of_the_command(name: str) -> None:
    """A file's keys are the command's parser destinations, so an option and its key cannot drift apart."""
    _, parsers = _parsers()
    parser = parsers[name]
    dests = {a.dest for a in _config.actions(parser) if a.dest != SUPPRESS}
    skip = frozenset({"config", "show_config"})
    keys = set(_config.keys(parser, skip))
    assert keys == dests - skip
    assert {"config", "show_config"} <= dests
    # Every long option is a key with underscores, and every positional argument is a key by its name.
    options = {
        o.lstrip("-").split("=")[0].replace("-", "_")
        for a in _config.actions(parser)
        if a.dest != SUPPRESS
        for o in a.option_strings
    }
    positionals = {a.dest for a in _config.actions(parser) if not a.option_strings}
    assert keys == (options | positionals) - skip


def test_every_command_with_options_takes_a_file() -> None:
    for name, command in COMMANDS.items():
        parser = command(prog=name)
        has_arguments = any(a.dest != SUPPRESS for a in _config.actions(parser))
        assert issubclass(command, _Configured) == (has_arguments and name not in ("help", "man")), name


@pytest.mark.parametrize("name", ["help", "man"])
def test_commands_without_options_refuse_a_file(capsys: Capture, name: str) -> None:
    fails(capsys, name, "--config", "c.toml", code=2)


def test_a_file_nested_too_deeply_is_a_usage_error(tmp_path: Path, capsys: Capture) -> None:
    config = tmp_path / "deep.json"
    config.write_text("[" * 200000)
    assert "not valid JSON" in usage_error(capsys, "compress", "--config", str(config))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"path": "x", "delta": "first"}, "--delta needs --recursive"),
        ({"path": "x", "recursive": True, "base": "b"}, "do not combine it with --base"),
    ],
)
def test_the_checks_between_options_apply_to_values_from_the_file(
    tmp_path: Path, capsys: Capture, settings: dict[str, Any], message: str
) -> None:
    config = dump(tmp_path / "c.toml", settings)
    assert message in fails(capsys, "compress", "--config", str(config), code=2)


def test_a_dashed_option_is_a_key_with_an_underscore(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.yaml", {"path": "x", "dry_run": True, "recursive": True, "delta": "first"})
    settings = effective(capsys, "compress", "--config", str(config))["settings"]
    assert (settings["dry_run"], settings["recursive"], settings["delta"]) == (True, True, "first")


def test_a_value_outside_the_choices_names_the_key(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.json", {"path": "x", "recursive": True, "delta": "last"})
    assert "key 'delta': must be one of first" in usage_error(capsys, "compress", "--config", str(config))


def test_codecs_takes_its_options_from_a_file(tmp_path: Path, capsys: Capture) -> None:
    config = dump(tmp_path / "c.toml", {"json": True, "codec": "raw/1"})
    shown = effective(capsys, "codecs", "--config", str(config))["settings"]
    assert shown == {"codec": "raw/1", "json": True, "long": False}
