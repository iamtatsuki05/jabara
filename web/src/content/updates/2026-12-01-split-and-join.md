---
title: Split an archive and join it back
date: 2026-12-01T05:22:49Z
---

`jabara compress --part-size 2GB` or `--parts 4` writes each archive as several files, and `jabara split` and `jabara join` change an archive that exists without encoding it again. Every command reads the parts as one archive, and `join` gives back the archive byte for byte ([#101](https://github.com/iamtatsuki05/jabara/pull/101)).
