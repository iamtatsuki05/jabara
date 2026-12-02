---
name: jabara
description: Use when compressing, restoring, verifying, or listing training checkpoints with Jabara (the `jabara` command, `.jbr` archives), when freeing the disk space of checkpoint directories that hold `model.safetensors` or `optimizer.pt`, when comparing compression codecs on a checkpoint, or when resuming training from a compressed checkpoint. Not for general file compression (zip, tar, zstd of other files), model serving, or quantizing a model for inference.
---

# Jabara

Jabara replaces each tensor file of a checkpoint with a `.jbr` archive next to it. Every tensor comes back bit for
bit unless a lossy codec was chosen on purpose, and every read checks a CRC-32 per chunk.

## Before you start

- Jabara is for stored checkpoints: resuming, keeping, moving. A `.jbr` file cannot be memory-mapped and no other
  tool reads it (`safetensors`, `torch.load`, `from_pretrained`). Restore it first. `jabara export-weights` writes
  a safetensors file from the archive of a `*.safetensors` file, without restoring the rest.
- Do not touch the checkpoints of a run that is still training unless that `Trainer` has `jabara.hf.attach`: it may
  read a checkpoint again (resume, `load_best_model_at_end`) and deletes old ones (`save_total_limit`), which may be
  the bases of delta archives. `lsof +D DIR` lists the processes that have a file in `DIR` open. Ask the user if
  unsure.
- Check the installation: `jabara --version` prints `jabara <version>`, and `jabara codecs` exits 0 and lists codec
  ids. Without the `torch` extra, or with a torch older than 2.10, a torch file (`*.pt`, `*.pth`, `*.bin`, `*.ckpt`) is
  still compressed and restored, but its tensors get the role `other`, with one `jabara:` line on stderr that says so.

## Safe workflow for one checkpoint directory

```console
$ jabara ls --json DIR             # exit 1 "no *.jbr archives" means nothing is compressed yet
$ jabara compress DIR              # all or nothing: writes and verifies every archive, then deletes the originals
$ jabara verify DIR                # one "ok <path>" line per archive, exit 0
```

- `compress DIR` takes the checkpoint files of `DIR` (`*.safetensors`, `optimizer.pt`, `optimizer.bin`,
  `pytorch_model*.bin`, `*.ckpt`, and the DeepSpeed and Megatron-LM names), not recursively, and leaves every other
  file alone (`trainer_state.json`, `scheduler.pt`, `rng_state.pth`, `training_args.bin`, configs).
- To keep the originals until you have checked, use `jabara compress --keep DIR`, then `jabara verify DIR`, then
  delete only the originals whose archive printed `ok`. Delete them by name, never with a wildcard.
- A run directory of several checkpoints (`run/checkpoint-100`, `run/checkpoint-200`, ...): `jabara compress DIR`
  takes one checkpoint directory and exits 1 with `no checkpoint files to compress` on one that
  has none. For the parent, look first with `jabara compress --dry-run --recursive RUN`, which changes nothing and
  lists the checkpoints and files in order. Then run `jabara compress --recursive RUN` and
  `jabara verify --recursive RUN`. A checkpoint that is already done prints `skipped, already compressed`, so a rerun
  after a stop or an interruption is safe. The command stops at the first failure and the earlier checkpoints stay
  done. `--delta first` stores later checkpoints as differences from the first: never delete that first checkpoint. `--delta previous` chains each checkpoint to the one before it: never delete any checkpoint while a later one is compressed.

## Split an archive

`jabara compress --part-size 2GiB DIR` or `--parts N` writes each archive as parts, and `jabara split` and
`jabara join` change one that exists, without encoding it again. Use it only when the user needs files below a size
limit. Every command reads the set through the first part, the `.jbr` file.

## Resume or restore

- `jabara decompress DIR` restores every archive of `DIR`, all or nothing, and then deletes the archives unless you
  pass `--keep`. Pass `--keep` when other archives may use these as a base (rule 1); without `--keep`, the command refuses when a sibling checkpoint's delta archive needs them. For a parent, use `decompress --recursive`.
  `--jobs N` restores `N` archives at once: faster for many files, and memory grows with `N`, so leave it at the default 1 unless
  the user asks or the machine has memory to spare; `--threads` stays the total.
- Without restoring by hand: a Hugging Face `Trainer` with `jabara.hf.attach(trainer)` before `trainer.train(...)`;
  PyTorch Lightning with `plugins=[jabara.lightning.JabaraCheckpointIO()]`; a plain loop with
  `jabara.torch.load_state(path)`, which reads the archive of a `.pt` file (such as `optimizer.pt.jbr`) or one that
  `save_state` wrote. `attach` restores a delta archive when its base checkpoint is a sibling directory; `attach(trainer, delta="first")` writes deltas and keeps the first checkpoint through `save_total_limit`.

## Reading the result

- Exit 0: done. Exit 2: usage error, nothing ran (stderr has the usage and an error line; bare `jabara` prints a short overview). `jabara help COMMAND` prints the full help. Exit 1: failed or refused; the last line on stderr is
  `jabara: <message>`, which names the file, and nothing changed. Exit 1 has many causes (not found, checksum
  mismatch, refusal), so read the line. `verify` on a directory prints `ok` for the archives it checked before the
  one that failed.
- A run that was interrupted may have finished its work without printing anything. Look at the directory.
- `jabara ls` reads only the index. It does not check the data; `jabara verify` does.
- A restored file is byte for byte the original when its archive is lossless (the default), so `cmp` works. Only an
  archive that Jabara 0.1.0 wrote from a `.pt` file restores the same tensors in other bytes (see
  [reference.md](reference.md)).
- `ls --json` and `bench --json` are the machine-readable outputs. The other commands print text lines that start
  with the path. [reference.md](reference.md) has the exact formats.

## Rules that prevent data loss

1. Never delete a `.jbr` file that a delta archive needs, and never run `jabara decompress` without `--keep` on it,
   which deletes it too. An archive written with `--base` restores only with the archives it was written against.
   Before you delete or restore an archive, check the others for it (see "Delta archives" in
   [reference.md](reference.md)).
2. Never pick a lossy codec (`quant8-linear/1`, `quant8-log/1`) without the user's explicit consent. The command
   never writes one; the Python API needs `allow_lossy=True`. `jabara bench` with a lossy candidate only measures.
3. Never remove a file only because a command refused. A refusal changes nothing; follow the recovery below.
4. Do not write `zipnn/1` unless the user asks for it: every machine that restores the archive then needs the `zipnn`
   package. Decode a `zipnn/1` archive only when it comes from a writer you trust. `zipnn` decodes in native code that
   trusts the lengths in the payload, so a crafted chunk, or one damaged on disk or in transfer, can end the process
   (SIGABRT, SIGSEGV, or SIGBUS) before Jabara can check it. The CRC-32 does not help: it covers the decoded bytes, so
   it is checked only after `zipnn` returns. `jabara verify` then reports no `ChecksumError`, and `--recursive` stops
   at that archive.
5. Treat a split archive as one: the `.jbr` file and every `.jbr.002`, `.jbr.003`, ... beside it move, copy, and go
   together. Deleting or losing one part loses the archive (see "Split archives" in [reference.md](reference.md)).

## Recover from an interrupted or refused run

A kill (SIGTERM from a timeout or a job scheduler, SIGKILL, out of memory) can leave temporary files and originals
beside their archives. First make sure that no `jabara` process and no training job uses the directory
(`lsof +D DIR` prints nothing), then:

1. Delete the temporary files: a checkpoint file or archive name followed by `.<8 hex digits>.tmp`, once or twice
   (`model.safetensors.jbr.1a2b3c4d.tmp`, `model.safetensors.1a2b3c4d.tmp`,
   `model.safetensors.jbr.1a2b3c4d.tmp.5e6f7a8b.tmp`). They are unfinished writes that never got their final name; no
   archive depends on them, and an archive beside one is still complete.
2. `<dir>: holds both X and X.jbr; remove one`: run `jabara verify DIR/X.jbr`, with the `--base` it was written
   with if it is a delta archive. If it fails, keep both and ask the user. If the pair was left by an interrupted
   `jabara compress` or `decompress`, both hold the same tensors: after `ok`, delete `X`. If the archive could be
   older than `X` (for example, a Trainer saved that step again), copy `X.jbr` to an empty directory, run
   `jabara decompress --keep` on the copy there (with the same `--base`), and compare the result with `X`; delete `X`
   only if they match, and ask the user otherwise. `jabara compress --dry-run --keep DIR/X`, naming the file, makes
   that comparison without changing anything and prints `DIR/X: skipped, already compressed` when they match; on a
   directory it checks only the files that `compress` takes from a directory. When it refuses, the line says what
   differs:
   - `... and X is not what was compressed: ...; the archive still holds what was compressed, ...`: `X` changed after
     it was compressed. A crash can cut it short or empty it, and a later save can overwrite it on purpose under the
     same name. The archive holds the earlier content and `X` holds something else; which to keep is the user's
     choice. Delete neither; compare as above and ask the user.
   - `... and the archive cannot be checked without its base: ...`: rerun with the `--base` it was written with. If
     the line says a file `is part <n> of <m> of a split archive`, give the first part, the `.jbr` file, instead.
   - `... and its base is damaged: ...; delete neither`: the base archive that the line names fails its own check, so
     the pair cannot be checked. Delete nothing and ask the user for an intact copy of that base.
   - `... and the archive does not give that file back: ...; the file is what was compressed, so remove the archive
     ...`: the archive is damaged or a link, and `X` matches every checksum that the archive records. `X` is the
     good copy; ask the user before you delete the archive.
   - `... and neither gives the checkpoint back: ...; delete neither, ...`: the archive is damaged and `X` changed or
     cannot be read either, for example cut short by a crash. Delete nothing and ask the user for another copy of the
     checkpoint.
   - `... nor can the file be compared with what was compressed: ...`: nothing tells whether `X` is what was
     compressed. Delete nothing and ask the user.
   - `... and the file cannot be examined here: ...; install that package and run again`: tell the user which package
     the line names; delete nothing until it is installed and the run has said more.
3. Run the interrupted command again. `compress DIR` compresses the originals that are left and leaves existing
   archives alone.

## Choosing codecs

Default: `bytegroup-zstd/1` for float tensors, `zstd/1` for the rest; no flag is needed. To compare, run
`jabara bench --json DIR`: it tries every lossless codec that needs no base on the float tensors, and its `rows` hold
one entry per codec and `role`. Per role, take the row with `bit_exact` true and the smallest `stored_bytes`, leaving
out `zipnn/1` unless the user asked for it (rule 4). A codec with no row for a role was left out there, and stderr
says why in a `jabara: skipped ...` line; do not read a missing row as a measurement. The command cannot set a codec per role; that is the Python API
(`RoleAssigner`, see [reference.md](reference.md)).

## More

- [reference.md](reference.md): command contract, JSON shapes, delta archives, the Python API.
- https://jabara.iamtatsuki05.com/llms.txt (index), https://jabara.iamtatsuki05.com/llms-full.txt (all
  English documentation in one file), https://jabara.iamtatsuki05.com/docs/reference/cli.html (the command).
