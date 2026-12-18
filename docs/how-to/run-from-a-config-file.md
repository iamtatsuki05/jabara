# Run from a config file

Save repeated command options in a config file to review and share them. Pass the file with `--config FILE`. Supported formats are JSON (`.json`), YAML (`.yaml` or `.yml`), and TOML (`.toml`).

Command-line options override the config file. The config file overrides defaults. The supported commands and validation rules are listed at the end of this guide.

## Before you start

Start in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there and run it. Like the {doc}`../getting-started/tutorial`, this script requires the `torch` extra and `safetensors`, and it writes `checkpoint-1000/` for the examples below.

Save these configuration files in the same directory.

- [config-compress.toml](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-compress.toml)
- [config-verify.json](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-verify.json)
- [config-bench.yaml](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-bench.yaml)

```console
$ python make_checkpoint.py
```

## Write the file

Use the command's long option names and positional argument names as config keys. Replace hyphens in option names with underscores. For `compress`, the keys include `path`, `keep`, `threads`, and `base`. Here is a TOML example.

```{literalinclude} ../_snippets/config-compress.toml
:language: toml
```

Here are the same keys in JSON for `verify`.

```{literalinclude} ../_snippets/config-verify.json
:language: json
```

Here is a YAML example for `bench`, where `candidates` takes a list of strings.

```{literalinclude} ../_snippets/config-bench.yaml
:language: yaml
```

Reading YAML files requires PyYAML, which you can install via the `yaml` extra with `pip install "jabara[yaml]"`. JSON and TOML need no extra packages. On Python 3.10, Jabara installs `tomli` to read TOML files.

## See the settings, then run

`--show-config` prints the resolved settings as JSON and exits without running the command, making it safe to test a new file.

```console
$ jabara compress --config config-compress.toml --show-config
{
  "command": "compress",
  "config": "config-compress.toml",
  "settings": {
    "base": null,
    "delta": null,
    "dry_run": false,
    "keep": true,
    "part_size": null,
    "parts": null,
    "path": "checkpoint-1000",
    "recursive": false,
    "threads": 2
  }
}
```

Without `--show-config`, the command runs as if you had passed those options on the command line.

```console
$ jabara compress --config config-compress.toml
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara verify --config config-verify.json
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
$ jabara bench --config config-bench.yaml
... threads, best of 1, 1 warm-up, chunk ... bytes
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

## Override a value on the command line

Any option passed on the command line replaces the matching key from the config file, regardless of where `--config` appears. Positional arguments fill from left to right. A path on the command line replaces `path`. Omitted arguments use the file values. This lets you reuse one config file across runs.

```console
$ jabara compress --config config-compress.toml --threads 4 --keep=false --show-config
{
  "command": "compress",
  "config": "config-compress.toml",
  "settings": {
    "base": null,
    "delta": null,
    "dry_run": false,
    "keep": false,
    "part_size": null,
    "parts": null,
    "path": "checkpoint-1000",
    "recursive": false,
    "threads": 4
  }
}
```

## What a file may hold

- Jabara validates the entire file even when a command-line option overrides a key, so an invalid value in the file still fails.
- Unknown keys raise a usage error so misspelled options are caught immediately. `config` and `show_config` are not valid keys.
- Each value must match its option's type. Use a string for paths, an integer for counts such as `threads`, `true` or `false` for flags such as `keep`, and a list of strings for `candidates`. Wrong types such as `threads = "2"`, rejected values such as `threads = 0`, and `null` all raise a usage error.
- File extensions other than `.json`, `.yaml`, `.yml`, or `.toml`, unparseable files, and files whose top level is not a mapping also raise a usage error.
- A config usage error prints one line in the form `jabara: <file>: <what is wrong>`, names the offending key when applicable, runs nothing, and exits with status 2. Missing or unreadable files exit with status 1, like any missing input. Passing a YAML file without PyYAML installed also exits with status 1 and prints how to install it.
- Only `compress`, `decompress`, `ls`, `verify`, `export-weights`, `bench`, and `codecs` accept `--config`. `help` and `man` have no configurable options.
- Each config file holds options for one command. To run multiple commands, invoke `jabara` once for each.
- YAML files are loaded with `safe_load`, so a config file cannot construct Python objects.
