% translated-from: blob 7eedeec56683
# 組み込みコーデック

コーデックは、テンソルのチャンクを一つずつバイト列に符号化し、元のバイト列へ復号する。コーデックの ID は `<name>/<version>` の形をとる。アーカイブには、テンソルごとにコーデックの ID と全パラメータが記録される。下の表と各節は、コーデックのレジストリから生成している。dtype の列は各コーデックが対応する dtype を示し、それ以外の dtype を渡すと `UnsupportedDtypeError` が発生する。

## 既定の動作

Assigner を指定しない場合、Jabara は `DefaultAssigner` を使う。`float16`、`bfloat16`、`float32`、`float64` には `bytegroup-zstd/1` を、それ以外のすべての dtype には `zstd/1` を割り当てる。

可逆なコーデックは、すべてのチャンクを符号化前とビット単位で同一のバイト列に復号する。

## 復号時の安全性

`zipnn/1` のアーカイブは、信頼できる作成元から得たものだけを復号すること。`zipnn` ライブラリはネイティブコードで復号し、ペイロード内の長さを境界検査せずに信頼する。細工されたチャンクや破損したチャンクがあると、Jabara の検査より前に SIGABRT、SIGSEGV、SIGBUS でプロセスが終了することがある。チャンクの CRC-32 は復号後のバイト列に対して検査されるため、`zipnn` が戻る前に起きる異常終了は防げない。プロセスが異常終了した場合、`jabara verify` は `ChecksumError` を報告できず、`--recursive` はそのアーカイブで止まる。ほかの組み込みコーデックは、破損したチャンクを `ChecksumError` として報告する。

## 非可逆・差分コーデック

非可逆なコーデックを使えるのは、呼び出し側が `allow_lossy=True` を渡して許可したときだけである。指定がなければ `write_archive` が `LossyNotAllowedError` を発生させる。非可逆なテンソルでは、絶対誤差の最大値がアーカイブの `max_abs_err` に記録される。

差分コーデックは、以前のベースアーカイブにある、名前、dtype、形状が同じテンソルとの差分としてテンソルを符号化する。ベースアーカイブに一致するテンソルがなければ、書き出し側は `CodecChoice` の `fallback` へフォールバックする。`fallback` が未設定なら `MissingBaseError` が発生する。ベースなしで差分のテンソルを読み出しても `MissingBaseError` になる。

## パラメータ

`get_codec(codec_id, params)` は、`params` をコーデックの `Params` モデルで検査し、未知または不正なパラメータに対して `pydantic.ValidationError` を発生させる。差分コーデックは内側のコーデックも構築する。未知の `inner` を指定すると `UnknownCodecError` になり、非可逆またはベースを必要とする内側のコーデックを指定すると `ValueError` になる。

各コーデックの節には、関連するライブラリや文献とその関係を示す。"wraps" は、コーデックがそのライブラリを直接呼び出すことを意味する。"describes" は、コーデックが呼び出すライブラリの手法や形式をその文献が記述していることを意味する。"related" は、同じ考え方に基づく文献であることを意味し、このコーデックは Jabara 独自の実装であって文献の手法を再現したものではない。

`jabara codecs` はすべてのコーデック ID を出力する。`jabara codecs --long` はこのページに示す詳細と、各コーデックの extra がインストール済みかどうかを加えて出力する。`jabara codecs ID` は単一のコーデックを表示し、`--json` は同じ内容を JSON で出力する。

```console
$ jabara codecs raw/1
raw/1: Stores the bytes unchanged.

type: lossless; needs no base; dtypes: every dtype; parameters: none
```

```{include} ../../_generated/codecs.md
```
