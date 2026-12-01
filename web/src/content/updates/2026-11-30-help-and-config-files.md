---
title: Help, manual pages, and config files
date: 2026-11-30T18:48:24Z
---

`jabara -h` prints a short help and `jabara -H` the full one, with the exit statuses and examples ([#85](https://github.com/iamtatsuki05/jabara/pull/85)). `jabara codecs --long` lists the properties of each codec and the works it builds on ([#87](https://github.com/iamtatsuki05/jabara/pull/87)). The package installs manual pages, and `jabara man COMMAND` shows one anywhere ([#92](https://github.com/iamtatsuki05/jabara/pull/92)).

Every command that takes options also reads them from a JSON, YAML, or TOML file with `--config FILE`, and `--show-config` prints the settings that would be used ([#93](https://github.com/iamtatsuki05/jabara/pull/93)).
