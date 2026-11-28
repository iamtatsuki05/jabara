% translated-from: blob 32049a6c4dae
# 組み込みコーデック

コーデックは、一つのテンソルの一つのチャンクをバイト列に変換し、元に戻す。コーデックの ID は `<name>/<version>` の形で、アーカイブには、テンソルごとにコーデックの ID と全パラメータが記録される。下の表と各節は、コーデックのレジストリから生成している。dtype の列は、そのコーデックが符号化できる dtype を示す。それ以外の dtype では `UnsupportedDtypeError` が発生する。

- Assigner を指定しないと、Jabara は `DefaultAssigner` を使う。`float16`、`bfloat16`、`float32`、`float64` には `bytegroup-zstd/1` を、それ以外のすべての dtype には `zstd/1` を選ぶ。
- 可逆なコーデックは、すべてのチャンクを、符号化したバイト列と同一のバイト列に復号する。
- 非可逆なコーデックでアーカイブを書けるのは、呼び出し側が `allow_lossy=True` を渡したときだけである。渡さなければ、`write_archive` は `LossyNotAllowedError` を発生させる。アーカイブには、非可逆なテンソルごとの絶対誤差の最大値が `max_abs_err` として記録される。
- ベースを必要とするコーデックは、テンソルを、以前のアーカイブ（ベース）にある、名前、dtype、形状が同じテンソルとの差分として符号化する。ベースにそのようなテンソルがなければ、書き出し側は `CodecChoice` の `fallback` を使い、`fallback` がなければ `MissingBaseError` を発生させる。ベースなしで差分のテンソルを読んでも、`MissingBaseError` が発生する。
- `get_codec(codec_id, params)` は、`params` をコーデックの `Params` モデルに照らして検査し、未知または不正なパラメータには `pydantic.ValidationError` を発生させる。差分コーデックは内側のコーデックも構築するので、未知の `inner` には `UnknownCodecError` が、非可逆である、またはベースを必要とする内側のコーデックには `ValueError` が発生する。

```{include} ../../_generated/codecs.md
```
