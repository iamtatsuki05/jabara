---
title: One thread budget for all the tensors of a call
date: 2026-11-29T09:57:29Z
---

`threads` used to code the chunks of one tensor in parallel and the tensors one after another. Now the chunks of all the tensors of a call share one pool, so a checkpoint made of many small tensors is no longer coded on one thread. The archive holds the same bytes for every value of `threads`.

A source passed to `write_archive` must not change the bytes of a record until the call returns ([#43](https://github.com/iamtatsuki05/jabara/pull/43)).
