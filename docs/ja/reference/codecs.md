% translated-from: blob 707ee846d4f2
# 組み込みコーデック

コーデックは、テンソルのチャンクを一つずつバイト列に変換し、元に戻す。コーデックの ID は `<name>/<version>` の形で、アーカイブには、テンソルごとにコーデックの ID と全パラメータが記録される。下の表と各節は、コーデックのレジストリから生成している。dtype の列は、そのコーデックが符号化できる dtype を示し、それ以外の dtype では `UnsupportedDtypeError` が発生する。

- Assigner を指定しないと、Jabara は `DefaultAssigner` を使う。`float16`、`bfloat16`、`float32`、`float64` には `bytegroup-zstd/1` を、それ以外のすべての dtype には `zstd/1` を選ぶ。
- 可逆なコーデックは、すべてのチャンクを、符号化したバイト列と同一のバイト列に復号する。
- `zipnn/1` のアーカイブは、信頼できる書き手が作ったものだけを復号すること。`zipnn` はネイティブコードで復号し、ペイロード中の長さをそのまま信じるので、細工されたチャンクや、ディスク上や転送中に壊れたチャンクによって、Jabara が検査する前にプロセスが終了することがある（SIGABRT、SIGSEGV、SIGBUS）。CRC-32 は役に立たない。CRC-32 は復号したバイト列を対象とするので、`zipnn` が戻った後にしか確かめられないからである。このとき `jabara verify` は `ChecksumError` を報告できず、`--recursive` はそのアーカイブで止まる。ほかの組み込みコーデックは、そのようなチャンクを `ChecksumError` として報告する。
- アーカイブで非可逆なコーデックを使えるのは、呼び出し側が `allow_lossy=True` を渡したときだけである。渡さなければ、`write_archive` で `LossyNotAllowedError` が発生する。アーカイブには、非可逆なテンソルごとの絶対誤差の最大値が `max_abs_err` として記録される。
- ベースを必要とするコーデックは、テンソルを、以前のアーカイブ（ベース）にある、名前、dtype、形状が同じテンソルとの差分として符号化する。ベースにそのようなテンソルがなければ、書き出し側は `CodecChoice` の `fallback` を使い、`fallback` がなければ `MissingBaseError` を発生させる。ベースなしで差分のテンソルを読んでも、`MissingBaseError` が発生する。
- `get_codec(codec_id, params)` は、`params` をコーデックの `Params` モデルに照らして検査し、未知または不正なパラメータには `pydantic.ValidationError` を発生させる。差分コーデックは内側のコーデックも構築するので、未知の `inner` には `UnknownCodecError` が、非可逆である、またはベースを必要とする内側のコーデックには `ValueError` が発生する。

各コーデックの節には、そのコーデックが基にした文献やライブラリと、それとの関係を示す。"wraps" は、コーデックがそのライブラリを呼び出すことを表す。"describes" は、コーデックが呼び出すライブラリの手法や形式を、その文献が記述していることを表す。"related" は、文献が同じ考え方をとっていることを表す。この場合、コーデックはこのプロジェクト独自のもので、文献の手法を再現したものではない。

`jabara codecs` は、コーデックの ID を出力する。`jabara codecs --long` は、このページがコーデックごとに示す内容と、必要な extra がインストール済みかどうかを加えて出力する。`jabara codecs ID` は一つのコーデックを示し、`--json` は同じ内容を JSON で出力する。

```console
$ jabara codecs raw/1
raw/1: Stores the bytes unchanged.

type: lossless; needs no base; dtypes: every dtype; parameters: none
```

```{include} ../../_generated/codecs.md
```
