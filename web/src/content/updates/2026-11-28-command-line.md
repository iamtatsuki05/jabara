---
title: The jabara command
date: 2026-11-28T06:45:02Z
---

`jabara compress`, `decompress`, `ls`, `verify`, `export-weights`, and `bench` work on checkpoint files and directories without any Python code, and `jabara codecs` lists the codecs. The command reads and checks its whole argument list before it runs, so an argument list that it refuses changes no file ([#14](https://github.com/iamtatsuki05/jabara/pull/14)).
