---
title: Whole runs and delta chains
date: 2026-11-30T20:54:11Z
---

`--base` takes the directory of an earlier compressed checkpoint, so a whole checkpoint directory can be stored as a delta ([#82](https://github.com/iamtatsuki05/jabara/pull/82)). `--recursive` takes every checkpoint directory of a run, and `compress --dry-run` lists what it would compress ([#84](https://github.com/iamtatsuki05/jabara/pull/84)). `--delta first` codes each later checkpoint against the first, and `--delta previous` against the one before it. The delta guide measures that `previous` saves only a few points more and restores slower ([#97](https://github.com/iamtatsuki05/jabara/pull/97)).

`jabara.hf.attach(trainer, delta="first")` saves the checkpoints of a Hugging Face `Trainer` as deltas against the first and keeps the base when the `Trainer` rotates old checkpoints ([#99](https://github.com/iamtatsuki05/jabara/pull/99)).
