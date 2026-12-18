# Built-in codecs

A codec encodes one chunk of one tensor into bytes and decodes it back. Each codec ID has the form `<name>/<version>`. Every archive records the codec ID and full parameters for each tensor. The table and sections below are generated from the codec registry. The dtypes column lists the dtypes each codec supports. Passing any other dtype raises `UnsupportedDtypeError`.

## Defaults

When no assigner is specified, Jabara uses `DefaultAssigner`. It assigns `bytegroup-zstd/1` to `float16`, `bfloat16`, `float32`, and `float64`, and `zstd/1` to every other dtype.

A lossless codec decodes every chunk to the exact bytes it encoded.

## Decoding safety

Decode a `zipnn/1` archive only if it comes from a trusted source. The `zipnn` library decodes in native code that trusts payload lengths without bounds checking. A crafted or corrupted chunk can terminate the process with SIGABRT, SIGSEGV, or SIGBUS before Jabara runs its checks. The chunk CRC-32 cannot prevent this because Jabara checks it on the decoded bytes after `zipnn` returns. If the process crashes, `jabara verify` cannot report a `ChecksumError` and `--recursive` stops at that archive. Every other built-in codec reports a corrupted chunk as `ChecksumError`.

## Lossy and delta codecs

An archive can use a lossy codec only when the caller passes `allow_lossy=True`. Otherwise `write_archive` raises `LossyNotAllowedError`. The archive records the largest absolute error of each lossy tensor in `max_abs_err`.

A delta codec encodes a tensor as its difference from a tensor with the same name, dtype, and shape in an earlier base archive. If the base archive has no matching tensor, the writer uses the `fallback` from `CodecChoice`, or raises `MissingBaseError` if no fallback is set. Reading a delta tensor without its base raises `MissingBaseError`.

## Parameters

`get_codec(codec_id, params)` validates `params` against the codec's `Params` model and raises `pydantic.ValidationError` for an unknown or invalid parameter. A delta codec also builds its inner codec. An unknown `inner` raises `UnknownCodecError`, and an inner codec that is lossy or needs a base raises `ValueError`.

Each codec section lists related libraries or papers with a relationship label. "wraps" means the codec calls that library directly. "describes" means the work documents the method or format of a library the codec wraps. "related" means the work uses a similar idea, while this codec is Jabara's own implementation and does not reproduce that work.

`jabara codecs` lists all codec IDs. `jabara codecs --long` adds the details shown on this page and whether each codec's extra is installed. `jabara codecs ID` inspects a single codec, and `--json` outputs the same data as JSON:

```console
$ jabara codecs raw/1
raw/1: Stores the bytes unchanged.

type: lossless; needs no base; dtypes: every dtype; parameters: none
```

```{include} ../_generated/codecs.md
```
