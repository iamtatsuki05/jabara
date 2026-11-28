% translated-from: blob 56409524f107
# インストール

Jabara には Python 3.10 以降が必要である。PyPI にはまだ公開していないので、クローンから仮想環境にインストールする。オペレーティングシステムや Homebrew が管理する Python では、仮想環境の外で `pip install .` を実行すると `externally-managed-environment` で止まる。

uv を使う場合、`uv sync` は `.venv` を作り、コアと、`--extra` で指定した extra について、ロックされた依存関係をインストールする。`--no-dev` を付けるとテスト用のツールは入らない。

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ uv sync --no-dev --extra torch
$ source .venv/bin/activate
```

pip を使う場合は、先に仮想環境を作って有効にし、extra を指定してインストールする。

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install ".[torch]"
```

Windows では、`source` の行の代わりに `.venv\Scripts\activate` を実行する。以降のページは、環境が有効になっているものとして書いている。uv では有効化を省き、各コマンドの先頭に `uv run` を付けてもよい。

コアが依存するのは `numpy`、`zstandard`、`pydantic` である。torch はインポートせず、GPU がなくても動く。

## オプションの extra

表の各機能を使うには、対応する extra が必要である。uv では `--extra` の後に、pip では角括弧の中に extra の名前を書く。複数の extra はまとめて指定できる。`uv sync --no-dev --extra hf --extra zipnn` と `pip install ".[hf,zipnn]"` は、同じ組み合わせをインストールする。

| extra | インストールされるもの | 必要になる場面 |
| --- | --- | --- |
| `torch` | `torch` | `jabara.torch`（`save_state`、`load_state`）、`.pt` ファイルと `.pth` ファイルに対する `jabara compress` と `jabara bench`、およびそのアーカイブに対する `jabara decompress` |
| `hf` | `torch`、`transformers`、`accelerate` | Hugging Face の `Trainer` のアダプタである `jabara.hf` |
| `lightning` | `torch`、`lightning` | PyTorch Lightning のプラグインである `jabara.lightning` |
| `zipnn` | `zipnn` | `zipnn/1` コーデック。この extra がないと `MissingDependencyError` が発生する（`jabara bench` はこのコーデックを省き、そのことを標準エラー出力で知らせる） |

## インストールの確認

`jabara codecs` は、登録されているコーデックを一覧表示する。

```console
$ jabara codecs
bytegroup-zstd/1
quant8-linear/1
quant8-log/1
raw/1
sub-delta/1
xor-delta/1
zipnn/1
zstd/1
```

## Jabara の開発

クローンで `uv sync` を実行すると、`dev` グループの依存関係がロックされた版でインストールされる。このグループには、すべての extra のパッケージとテスト用のツールが含まれる。`uv run tox` は、テスト、ruff、mypy を実行する。

次は、{doc}`tutorial` に進む。
