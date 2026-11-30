# Use Jabara from an AI agent

A coding agent such as Claude Code or Codex runs `jabara` the way a script does: without a terminal, reading the output and the exit status. This page shows how to give an agent the Jabara skill, what the command guarantees to a program that runs it, and what an agent session looks like.

## Install the skill

The repository ships an agent skill in [skills/jabara/](https://github.com/iamtatsuki05/jabara/tree/main/skills/jabara): `SKILL.md` and the `reference.md` that it links. It tells the agent when to use Jabara and when not to, the safe order of commands, how to read the results, and the rules that keep a checkpoint from being lost. Both files are plain Markdown.

The repository is also a Claude Code plugin marketplace. In Claude Code, add it and install the plugin:

```text
/plugin marketplace add iamtatsuki05/jabara
/plugin install jabara@jabara
```

Claude Code then loads the skill when a task matches its description, such as compressing or verifying a checkpoint directory. To install the skill without the plugin, copy `skills/jabara/` to `~/.claude/skills/jabara/` for every project or to `.claude/skills/jabara/` in one project. For another agent, copy the same folder to where that agent reads skills, or point it at `SKILL.md`.

## The command contract

These hold for every command, and `tests/jabara/test_agent_contract.py` checks them:

- No command prompts or reads standard input. Every input is an argument. Every command writes to standard output and standard error and returns, except that `jabara man` opens the `man` pager when standard output is a terminal; when it is not, `jabara man compress` prints the roff source of the page to standard output and exits 0. An agent should use `jabara help COMMAND` instead.
- Results go to standard output, and errors and warnings to standard error. The output is the same with or without a terminal, except that on Python 3.14 and later the usage errors are coloured on a terminal; `NO_COLOR=1` turns that off.
- The exit status is 0 on success, 1 when the command failed or refused, and 2 for a usage error. With status 1, standard error ends with one line, `jabara: <message>`, which names the file, and standard output is empty, except that `verify` on a directory has already printed `ok` for the archives before the one that failed, and a `--recursive` run has printed the lines of the checkpoints it finished. With status 2, no command ran, and standard error holds the usage line and an error line; bare `jabara` prints the short overview instead, with no error line.
- A command that fails or refuses leaves every file as it was. `compress` and `decompress` on a directory are all or nothing. With `--recursive` each checkpoint is all or nothing, and the run stops at the first failure: the checkpoints before it stay done.
- `ls --json` prints a list of objects with the keys `path` and `tensors`, and `bench --json` prints one line, a report with the schema in {doc}`../reference/schemas`. The other commands print text lines that start with a path, as {doc}`../reference/cli` describes.
- `--help`, `codecs`, and a usage error do not import torch, so they answer in a fraction of a second.

Status 1 has many causes: a file that does not exist, a checksum mismatch, a missing base, an output that already exists. Read the message to tell them apart.

`compress`, `decompress`, `verify`, and `ls` take `--recursive` for a parent of checkpoint directories, such as a Trainer's `output_dir`. Before a recursive compress, run `jabara compress --dry-run --recursive PATH`: it lists the checkpoints in order and the files, and changes nothing. See {doc}`compress-many-runs` and {doc}`delta-checkpoints`.

Only two commands delete files, and only after every output is written and verified:

- `compress` deletes the checkpoint files it compressed.
- `decompress` deletes the archives it restored.

`--keep` keeps them. No other command deletes or overwrites a file.

## Documentation for agents

- [llms.txt](https://iamtatsuki05.github.io/jabara/llms.txt) lists every page of the site and of this documentation with one line each.
- [llms-full.txt](https://iamtatsuki05.github.io/jabara/llms-full.txt) is the English documentation in one Markdown file, generated from the sources, so an agent can read all of it in one request.
- `jabara help COMMAND` (or `jabara COMMAND -H`) prints the full help of a command: what it reads, writes, and prints, every option, and examples. Start there. `jabara -h` and `jabara COMMAND -h` print a short form.

## An agent session

Start in an empty directory. Save [make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) there and run it. It needs the `torch` extra and `safetensors`, and writes `checkpoint-1000/`.

```console
$ python make_checkpoint.py
```

Asked to save disk space on this checkpoint, an agent that follows the skill first checks the installation, then compresses with `--keep`, so the originals stay until the archives are verified:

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

Both archives printed `ok`, so the agent deletes `checkpoint-1000/model.safetensors` and `checkpoint-1000/optimizer.pt` by name. `trainer_state.json` was never touched. Had it run `jabara compress checkpoint-1000` without `--keep`, the command would have verified the archives and deleted the originals itself.

Run again on the same directory, `jabara compress --keep checkpoint-1000` changes nothing. It exits with status 1 and prints a line such as `jabara: checkpoint-1000: holds both model.safetensors and model.safetensors.jbr; remove one` while the originals are still there, and `jabara: checkpoint-1000: no *.safetensors files or optimizer.pt to compress` once they are gone. The skill tells the agent how to read both.
