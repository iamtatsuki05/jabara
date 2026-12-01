# Built-in codecs

A codec turns one chunk of one tensor into bytes and back. Its id has the form `<name>/<version>`, and an archive records the id and the full parameters of the codec of every tensor. The table and the sections below are generated from the codec registry. The dtypes column lists the dtypes that a codec encodes, and any other dtype raises `UnsupportedDtypeError`.

- With no assigner, Jabara uses `DefaultAssigner`: `bytegroup-zstd/1` for `float16`, `bfloat16`, `float32`, and `float64`, and `zstd/1` for every other dtype.
- A lossless codec decodes every chunk to the exact bytes it encoded.
- Decode a `zipnn/1` archive only when it comes from a writer you trust. `zipnn` decodes in native code that trusts the lengths in the payload, so a crafted chunk, or one damaged on disk or in transfer, can end the process (SIGABRT, SIGSEGV, or SIGBUS) before Jabara can check it. The CRC-32 does not help: it covers the decoded bytes, so it is checked only after `zipnn` returns. `jabara verify` then reports no `ChecksumError`, and `--recursive` stops at that archive. Every other built-in codec reports such a chunk as `ChecksumError`.
- An archive can use a lossy codec only when the caller passes `allow_lossy=True`. Otherwise `write_archive` raises `LossyNotAllowedError`. The archive records the largest absolute error of each lossy tensor in `max_abs_err`.
- A codec that needs a base codes a tensor as its difference from the tensor with the same name, dtype, and shape in an earlier archive, the base. When the base has no such tensor, the writer uses the `fallback` of the `CodecChoice`, or raises `MissingBaseError` if there is none. Reading a delta tensor without its base raises `MissingBaseError`.
- `get_codec(codec_id, params)` checks `params` against the codec's `Params` model and raises `pydantic.ValidationError` for an unknown or invalid parameter. A delta codec also builds its inner codec, so an unknown `inner` raises `UnknownCodecError`, and an inner codec that is lossy or needs a base raises `ValueError`.

Each codec section names the works the codec builds on, and how it relates to each. "wraps" means that the codec calls this library. "describes" means that the work describes the method or the format of a library that the codec wraps. "related" means that the work has the same idea, and the codec is this project's own and does not reproduce the work's method.

`jabara codecs` prints the codec ids. `jabara codecs --long` adds what this page gives for each codec and whether its extra is installed, `jabara codecs ID` shows one codec, and `--json` prints the same as JSON:

```console
$ jabara codecs raw/1
raw/1: Stores the bytes unchanged.

type: lossless; needs no base; dtypes: every dtype; parameters: none
```

```{include} ../_generated/codecs.md
```
