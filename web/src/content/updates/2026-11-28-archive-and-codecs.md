---
title: The archive format and eight codecs
date: 2026-11-28T01:47:46Z
---

Jabara writes a checkpoint into one `.jbr` archive. Each tensor is split into chunks, each chunk is coded on its own and carries a CRC-32, and a JSON index after the chunks lists them all.

The first codecs: `raw/1`, `zstd/1`, and `bytegroup-zstd/1` ([#2](https://github.com/iamtatsuki05/jabara/pull/2)); `xor-delta/1` and `sub-delta/1`, which code a tensor as its difference from the same tensor of an earlier checkpoint ([#3](https://github.com/iamtatsuki05/jabara/pull/3)); `quant8-linear/1` and `quant8-log/1`, which are lossy, so that writing them into an archive requires `allow_lossy=True` ([#4](https://github.com/iamtatsuki05/jabara/pull/4)); and `zipnn/1`, which needs the `zipnn` extra ([#6](https://github.com/iamtatsuki05/jabara/pull/6)).
