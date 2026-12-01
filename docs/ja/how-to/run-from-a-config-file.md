% translated-from: blob ea29e77a2479
# 設定ファイルから実行する

繰り返す実行、たとえばスイープの全チェックポイントの圧縮は、オプションをファイルに書いておくと、確認も共有もしやすい。オプションを持つコマンドはすべて `--config FILE` を受け取る。`FILE` は JSON（`.json`）、YAML（`.yaml` または `.yml`）、TOML（`.toml`）のいずれかである。コマンドラインのオプションがファイルより優先され、ファイルの値がデフォルトより優先される。

## 始める前に

空のディレクトリで始める。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく、`torch` extra と `safetensors` が必要である。このスクリプトは、例で使う `checkpoint-1000/` を書き出す。次の三つのファイルも同じ場所に保存する。[config-compress.toml](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-compress.toml)、[config-verify.json](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-verify.json)、[config-bench.yaml](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-bench.yaml) である。

```console
$ python make_checkpoint.py
```

## ファイルを書く

ファイルのキーは、コマンドのオプションの長い名前（ハイフンの代わりにアンダースコアを使う）と、位置引数の名前である。`compress` のキーは `path`、`keep`、`threads`、`base` である。TOML のファイルは次のとおりである。

```{literalinclude} ../../_snippets/config-compress.toml
:language: toml
```

`verify` 用の、同じキーの JSON は次のとおりである。

```{literalinclude} ../../_snippets/config-verify.json
:language: json
```

`bench` 用の YAML は次のとおりである。`candidates` は文字列のリストで指定する。

```{literalinclude} ../../_snippets/config-bench.yaml
:language: yaml
```

YAML の読み込みには PyYAML が必要で、`yaml` extra がこれをインストールする。クローンからは `pip install ".[yaml]"` を実行する。JSON と TOML には追加のものは要らない。Python 3.10 は TOML を `tomli` で読み、Jabara がこれをインストールする。

## 設定を確認してから実行する

`--show-config` は、コマンドが使う設定を JSON で出力して終了する。何も実行しないので、新しいファイルを試すときも安全である。

```console
$ jabara compress --config config-compress.toml --show-config
{
  "command": "compress",
  "config": "config-compress.toml",
  "settings": {
    "base": null,
    "delta": null,
    "dry_run": false,
    "keep": true,
    "max_part_size": null,
    "parts": null,
    "path": "checkpoint-1000",
    "recursive": false,
    "threads": 2
  }
}
```

これを付けなければ、コマンドは、オプションをコマンドラインに書いたときと同じように実行される。

```console
$ jabara compress --config config-compress.toml
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara verify --config config-verify.json
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
$ jabara bench --config config-bench.yaml
... threads, best of 1, 1 warm-up, chunk ... bytes
raw/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
zstd/1 weight: ... bytes (...% of original), encode ... MB/s, decode ... MB/s, exact
```

## コマンドラインで値を上書きする

コマンドラインのオプションは、`--config` の位置にかかわらず、ファイルの同じキーを置き換える。位置引数は左から埋まる。コマンドラインに書いたパスが `path` を置き換え、書かなかった引数はファイルが補う。一つのファイルを多くの実行で使い回せる。

```console
$ jabara compress --config config-compress.toml --threads 4 --keep=false --show-config
{
  "command": "compress",
  "config": "config-compress.toml",
  "settings": {
    "base": null,
    "delta": null,
    "dry_run": false,
    "keep": false,
    "max_part_size": null,
    "parts": null,
    "path": "checkpoint-1000",
    "recursive": false,
    "threads": 4
  }
}
```

## ファイルに書けるもの

- コマンドラインが値を置き換える場合でも、ファイル全体が検査されるので、ファイルに不正な値があれば、その場合もエラーになる。
- コマンドにないキーは使い方のエラーになるので、キーの書き間違いを見逃さない。`config` と `show_config` はキーではない。
- 値は、オプションの型でなければならない。パスは文字列、`threads` のような個数は整数、`keep` のようなスイッチは `true` か `false`、`candidates` は文字列のリストである。`threads = "2"` のように型が違う値や、`threads = 0` のようにオプションが受け付けない値は、使い方のエラーになる。`null` も同じである。
- `.json`、`.yaml`、`.yml`、`.toml` 以外の拡張子、解釈できないファイル、トップレベルがマッピングでないファイルも、使い方のエラーになる。
- ファイルが原因の使い方のエラーは、`jabara: <file>: <what is wrong>` の 1 行を出力する。キーがあるときはそのキーを示す。何も実行せず、終了ステータス 2 で終了する。ファイルがない、または読めないときは、ほかの入力がないときと同じく終了ステータス 1 で終了する。PyYAML がないときの YAML ファイルも終了ステータス 1 で終了し、インストールの方法を伝える。
- `--config` を受け取るのは、`compress`、`decompress`、`ls`、`verify`、`export-weights`、`bench`、`codecs` だけである。`help` と `man` には設定するオプションがない。
- 一つのファイルに書けるのは、一つのコマンドのオプションである。複数のコマンドを実行するには、コマンドごとに `jabara` を呼び出す。
- YAML は `safe_load` で読むので、ファイルから Python のオブジェクトは作れない。
