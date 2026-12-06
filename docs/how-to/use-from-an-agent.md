# Use Jabara from an AI agent

A coding agent runs `jabara` like a script, without an interactive terminal, relying on stdout, stderr, and exit status. This guide explains how to install the Jabara skill in Claude Code, Codex, GitHub Copilot, Gemini CLI, Cursor, and other agents that support the open Agent Skills format. It also covers the CLI guarantees for programmatic callers and walks through a sample agent session.

## Install the skill

The repository ships one agent skill in [skills/jabara/](https://github.com/iamtatsuki05/jabara/tree/main/skills/jabara), consisting of `SKILL.md` and the `reference.md` it links. The skill tells the agent when to use Jabara, when not to use it, the safe order of commands, how to interpret output, and how to avoid losing checkpoints. Both files are plain Markdown. Every agent configuration below points to this single folder, with no duplicate copies elsewhere in the repository.

Two plugin manifests make the repository installable as a plugin. `.claude-plugin/` serves Claude Code, Codex, and GitHub Copilot, while `.cursor-plugin/` serves Cursor. Both point to `skills/`. Although Copilot's documentation names `.github/plugin/marketplace.json` for a marketplace, Copilot CLI 1.0.117 installed from `.claude-plugin/` in the verification below. Agents without a plugin system read skills from a folder, most commonly `.agents/skills/`. To install manually, copy `skills/jabara/` to `~/.agents/skills/jabara/` for all projects or to `.agents/skills/jabara/` for one project.

| Agent | How the skill gets there | Checked |
| --- | --- | --- |
| Claude Code | plugin marketplace | Not run for this change; this is the path the manifests were originally written for. |
| Codex | plugin marketplace, or `.agents/skills/` | codex-cli 0.172.0 on 2026-12-01. Ran `codex plugin marketplace add`, `codex plugin add`, and `codex plugin list` on a local checkout with a scratch `CODEX_HOME`; the skill landed in the plugin cache. |
| GitHub Copilot CLI | plugin marketplace, or `.agents/skills/` | Copilot CLI 1.0.117 on 2026-12-01. Ran `copilot plugin marketplace add` and `copilot plugin install` with a scratch home and got "Installed 1 skill". |
| Gemini CLI | `gemini skills install` | Gemini CLI 0.38.2 on 2026-12-01. Ran `gemini skills link` and `gemini skills list` with a scratch home and saw the skill listed; `install` itself, which clones from GitHub, was not run. |
| Cursor | plugin marketplace, or `.agents/skills/` | Not run. The manifest follows the field list in the plugin reference read on 2026-12-01 at the address cursor.com redirects to (docs.grok.com). |
| opencode, Windsurf, Cline, Goose | `.agents/skills/` or the folder in the section below | Not run. Folder paths come from each tool's published documentation read on 2026-12-01. |

The "Checked" column records what was run, on which version, and when. Codex, Copilot CLI, and Gemini CLI were verified directly against the skill in this repository. Rows marked "Not run" rely on published documentation. The VS Code and cloud-agent surfaces of GitHub Copilot were not tested either.

### Claude Code

```text
/plugin marketplace add iamtatsuki05/jabara
/plugin install jabara@jabara
```

Claude Code loads the skill when a task matches its description, such as compressing or verifying a checkpoint directory. Without the plugin, copy `skills/jabara/` to `~/.claude/skills/jabara/` for all projects or to `.claude/skills/jabara/` in one project.

### Codex

```text
codex plugin marketplace add iamtatsuki05/jabara
codex plugin add jabara@jabara
codex plugin list
```

`codex plugin list` shows `jabara@jabara` as installed and enabled. Restart Codex if a session was already open. Without the plugin, copy `skills/jabara/` to `~/.agents/skills/jabara/` or to `.agents/skills/jabara/` in the repository. Codex searches that folder from the working directory up to the repository root.

### GitHub Copilot

In the Copilot CLI:

```text
copilot plugin marketplace add iamtatsuki05/jabara
copilot plugin install jabara@jabara
copilot plugin list
```

Copilot also reads skills from `.github/skills/`, `.claude/skills/`, and `.agents/skills/` in a repository, and from `~/.copilot/skills/` and `~/.agents/skills/` for all projects. Supported folders vary by Copilot surface, so check the surface you use.

### Gemini CLI

```text
gemini skills install https://github.com/iamtatsuki05/jabara.git --path skills/jabara --consent
gemini skills list
```

`install` places the skill in `~/.gemini/skills/`. Add `--scope workspace` to install into the project's `.gemini/skills/` instead. Gemini CLI also reads `.agents/skills/` in the workspace and `~/.agents/skills/`.

### Cursor

In Cursor, open Customize, select the option to add a plugin from a GitHub repository, and enter `iamtatsuki05/jabara`. The repository includes the `.cursor-plugin/marketplace.json` file that this flow requires. Without the plugin, copy `skills/jabara/` to `.cursor/skills/jabara/` or `.agents/skills/jabara/` in a project, or to `~/.cursor/skills/jabara/` for all projects.

### opencode, Windsurf, Cline, Goose

These agents read skills directly from a folder and need no plugin manifest in the repository.

- opencode: `.agents/skills/`, `.claude/skills/`, or `.opencode/skills/` in a project, and `~/.agents/skills/` or `~/.config/opencode/skills/` for all projects.
- Windsurf: `.agents/skills/` or `.devin/skills/` in a project, and `~/.agents/skills/` or `~/.config/devin/skills/` for all projects. `.windsurf/skills/` is the older path.
- Cline: `.cline/skills/` or `.claude/skills/` in a project, and `~/.cline/skills/` for all projects. Cline does not list `.agents/skills/`.
- Goose: `.agents/skills/` in a project and `~/.agents/skills/` for all projects.

Amp and other agents were not checked. If your agent reads `SKILL.md` files, place the folder where its documentation specifies. Otherwise, point it directly at `skills/jabara/SKILL.md`.

## The command contract

Every command satisfies the following guarantees, which `tests/jabara/test_agent_contract.py` verifies:

- No command prompts for input or reads standard input. Every input is passed as an argument. Every command writes to stdout and stderr and exits, except `jabara man`, which opens the `man` pager when stdout is a terminal. When stdout is not a terminal, `jabara man compress` prints the page's roff source to stdout and exits 0. Agents should use `jabara help COMMAND` instead.
- Results go to stdout, and errors and warnings go to stderr. Output is identical with or without a terminal, except that Python 3.14 and later colorize usage errors on a terminal unless `NO_COLOR=1` is set.
- Exit status is 0 on success, 1 when a command fails or refuses, 2 on a usage error, and 141 with no message when stdout closes early (such as when piped to `head`). A failing command still exits 1 or 2 even if stdout closes. On status 1, stderr ends with one `jabara: <message>` line naming the file, and stdout is empty except for lines already printed for earlier archives during directory `verify` or earlier checkpoints during `--recursive`. On status 2, no command runs and stderr contains the usage line and an error line; bare `jabara` prints a short overview instead, with no error line.
- A command that fails or refuses leaves every file unchanged. `compress` and `decompress` on a directory are all or nothing. With `--recursive`, each checkpoint is all or nothing, and the run stops at the first failure while earlier checkpoints remain complete.
- `ls --json` prints a list of objects with `path` and `tensors` keys, and `bench --json` prints one JSON line matching the schema in {doc}`../reference/schemas`. Other commands print text lines starting with a path, as documented in {doc}`../reference/cli`.
- `--help`, `codecs`, and usage errors do not import torch, so they return in a fraction of a second.

Status 1 covers several failure modes, including a missing file, a checksum mismatch, a missing base, or an existing output file. Read the error message to tell them apart.

`compress`, `decompress`, `verify`, and `ls` accept `--recursive` for a parent directory of checkpoints, such as a Trainer's `output_dir`. Before a recursive compress, run `jabara compress --dry-run --recursive PATH`. It lists the checkpoints and files in order without changing anything. Because dry-run checks names rather than contents, a listed file can still fail during the real run. With `--keep`, dry-run also restores each archive kept beside its original and compares the two, matching the real run. See {doc}`compress-many-runs` and {doc}`delta-checkpoints`.

Only two commands delete the files they read, and only after every output is written and verified:

- `compress` deletes the checkpoint files it compressed.
- `decompress` deletes the archives it restored.

Pass `--keep` to retain those input files. `split` and `join` rewrite only the single archive they are given. `split` replaces it with its parts, and `join` replaces the first part with the complete archive before deleting the other parts. Both write the new files first and replace the first part last, so a failure leaves the archive intact. No other command deletes or overwrites files.

## Documentation for agents

- [llms.txt](https://jabara.iamtatsuki05.com/llms.txt) lists every page of the site and this documentation with a one-line summary.
- [llms-full.txt](https://jabara.iamtatsuki05.com/llms-full.txt) combines the English documentation into one Markdown file generated from the sources, so an agent can read everything in a single request.
- `jabara help COMMAND` (or `jabara COMMAND -H`) prints full command help, including what it reads, writes, and prints, along with every option and example. Start there. `jabara -h` and `jabara COMMAND -h` print a short summary.

## An agent session

Start in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there and run it. It requires the `torch` extra and `safetensors`, and it writes `checkpoint-1000/`.

```console
$ python make_checkpoint.py
```

When asked to save disk space on this checkpoint, an agent following the skill checks the installation first, then compresses with `--keep` so the originals remain until the archives are verified.

```console
$ jabara codecs
bytegroup-zstd/1
quant8-linear/1
quant8-log/1
raw/1
sub-delta/1
xor-delta/1
zipnn/1
zstd/1
$ jabara compress --keep checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

Because both archives printed `ok`, the agent deletes `checkpoint-1000/model.safetensors` and `checkpoint-1000/optimizer.pt` by name without touching `trainer_state.json`. Running `jabara compress checkpoint-1000` without `--keep` would have verified the archives and deleted the originals automatically.

Running `jabara compress --keep checkpoint-1000` a second time changes nothing. While the originals remain, Jabara restores the archives, confirms they match the originals, prints `checkpoint-1000: skipped, already compressed`, and exits with status 0. Once the originals are deleted, it exits with status 1 and prints `jabara: checkpoint-1000: no checkpoint files to compress (...)`.

If an original changed after compression, such as being truncated by a crash, the command refuses with `jabara: checkpoint-1000: holds both model.safetensors and model.safetensors.jbr, and model.safetensors is not what was compressed: ...; the archive still holds what was compressed, so delete neither until you have compared them (copy the archive to an empty directory and run jabara decompress there)`. The archive holds the earlier content while the file holds something else. Because a later save might also overwrite the file intentionally under the same name, the user must decide which copy to keep, so the agent deletes neither and asks.

If the archive is damaged, Jabara compares the original against what the archive's index records. The original is confirmed intact only when the message ends with `the file is what was compressed, so remove the archive to compress the file again`. If the original also changed or is damaged, the line ends with `delete neither, and get the checkpoint from another copy`. If Jabara could not compare or examine them, the line says `delete neither until ...`. In all those cases, the agent deletes nothing and asks the user. The skill instructs the agent how to interpret each message.
