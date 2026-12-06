% translated-from: blob 7d16689013a3
# 設定ファイルから実行する

スイープの全チェックポイントを圧縮する作業のように、同じコマンドを繰り返し実行するときは、オプションを設定ファイルに書いておくと確認も共有もしやすい。オプションを持つコマンドはすべて `--config FILE` を受け取り、`FILE` には JSON（`.json`）、YAML（`.yaml` または `.yml`）、TOML（`.toml`）を使える。優先順位は、コマンドラインのオプション、設定ファイル、既定値の順である。

## 始める前に

空のディレクトリを用意する。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。{doc}`../getting-started/tutorial` と同じく `torch` extra と `safetensors` が必要であり、実行すると例で使う `checkpoint-1000/` が作られる。あわせて、次の三つの設定ファイルを同じディレクトリに保存する。[config-compress.toml](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-compress.toml)、[config-verify.json](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-verify.json)、[config-bench.yaml](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/config-bench.yaml) である。

```console
$ python make_checkpoint.py
```

## ファイルを書く

設定キーには、コマンドの長いオプション名（ハイフンをアンダースコアに替えたもの）と位置引数の名前を使う。`compress` では `path`、`keep`、`threads`、`base` などがキーになる。TOML の例は次のとおりである。

```{literalinclude} ../../_snippets/config-compress.toml
:language: toml
```

`verify` 用の JSON では次のように書く。

```{literalinclude} ../../_snippets/config-verify.json
:language: json
```

`bench` 用の YAML の例は次のとおりで、`candidates` は文字列のリストとして指定する。

```{literalinclude} ../../_snippets/config-bench.yaml
:language: yaml
```

YAML ファイルの読み込みには PyYAML が必要であり、`yaml` extra を使って `pip install "jabara[yaml]"` でインストールする。JSON と TOML に追加パッケージは要らない。Python 3.10 では Jabara が `tomli` をインストールして TOML を読み込む。

## 設定を確認してから実行する

`--show-config` を付けると、適用される設定が JSON で出力され、コマンド本体を実行せずに終了する。新しい設定ファイルを試すときに安全に確認できる。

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
    "part_size": null,
    "parts": null,
    "path": "checkpoint-1000",
    "recursive": false,
    "threads": 2
  }
}
```

`--show-config` を付けずに実行すると、同じオプションをコマンドラインで渡したときと同様に動作する。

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

コマンドラインで指定したオプションは、`--config` の位置に関係なく、設定ファイル内の対応するキーを上書きする。位置引数は左から順に埋まる。コマンドラインでパスを渡せば `path` が置き換わり、省略した引数にはファイルの値が使われるため、一つの設定ファイルを複数の実行で使い回せる。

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
    "part_size": null,
    "parts": null,
    "path": "checkpoint-1000",
    "recursive": false,
    "threads": 4
  }
}
```

## ファイルに書けるもの

- コマンドラインでキーを上書きする場合でも設定ファイル全体が検査されるため、ファイル内に不正な値があればエラーになる。
- コマンドに存在しないキーは使い方のエラーとなり、書き間違いをすぐ検出できる。`config` と `show_config` はキーとして使えない。
- 各値はオプションの型に合わせる必要がある。パスは文字列、`threads` のような個数は整数、`keep` のようなフラグは `true` または `false`、`candidates` は文字列のリストにする。`threads = "2"` のような型違い、`threads = 0` のような範囲外の値、`null` はいずれも使い方のエラーになる。
- `.json`、`.yaml`、`.yml`、`.toml` 以外の拡張子、構文エラーのあるファイル、トップレベルがマッピングでないファイルも使い方のエラーになる。
- 設定ファイルに起因する使い方のエラーは、`jabara: <file>: <what is wrong>` の 1 行（該当するキーがあればそのキー名を含む）を出力し、何も実行せず終了ステータス 2 で終了する。ファイルがない、または読めない場合は、ほかの入力不足と同じく終了ステータス 1 で終了する。PyYAML がない環境で YAML ファイルを渡した場合も終了ステータス 1 で終了し、インストール方法を表示する。
- `--config` を受け取るのは `compress`、`decompress`、`ls`、`verify`、`export-weights`、`bench`、`codecs` だけである。`help` と `man` には設定できるオプションがない。
- 一つの設定ファイルに書けるのは一つのコマンドのオプションだけである。複数のコマンドを実行したいときは、コマンドごとに `jabara` を呼び出す。
- YAML ファイルは `safe_load` で読み込むため、設定ファイルから任意の Python オブジェクトは作れない。
