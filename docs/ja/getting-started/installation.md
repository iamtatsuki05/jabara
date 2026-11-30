% translated-from: blob 74fd9758a34c
# インストール

Jabara には Python 3.10 以降が必要である。PyPI にはまだ公開していないので、クローンから仮想環境にインストールする。オペレーティングシステムや Homebrew が管理する Python では、仮想環境の外で `pip install .` を実行すると `externally-managed-environment` で止まる。

uv では、`uv sync` が `.venv` を作り、コアと、`--extra` で指定した各 extra の依存関係を、ロックされた版でインストールする。`--no-dev` を付けると、テスト用のツールは入らない。

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ uv sync --no-dev --extra torch
$ source .venv/bin/activate
```

pip では、仮想環境を作って有効にしてから、インストールする。

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install ".[torch]"
```

Windows では、`source` の行の代わりに `.venv\Scripts\activate` を実行する。以降のページは、環境が有効になっているものとして書いている。uv では、有効にする代わりに、各コマンドの先頭に `uv run` を付けてもよい。

コアが依存するのは `numpy`、`zstandard`、`pydantic` である。torch はインポートせず、GPU も要らない。

## オプションの extra

オプションの機能を使うには、それぞれに対応する extra が必要である。uv では `--extra` の後に、pip では角括弧の中に extra の名前を書く。`uv sync --no-dev --extra hf --extra zipnn` と `pip install ".[hf,zipnn]"` は、同じ二つの extra をインストールする。

| extra | インストールされるもの | 必要になる場面 |
| --- | --- | --- |
| `torch` | `torch` | `jabara.torch`（`save_state`、`load_state`）、`jabara compress` や `jabara bench` が `torch.save` のファイルを読むときのテンソルの名前と役割（ないときは `storage/<key>` という名前で、役割は `other` になる）、および Jabara 0.1.0 が torch のファイルから書いたアーカイブに対する `jabara decompress` |
| `hf` | `torch`、`transformers`、`accelerate` | Hugging Face の `Trainer` のアダプタである `jabara.hf` |
| `lightning` | `torch`、`lightning` | PyTorch Lightning のプラグインである `jabara.lightning` |
| `zipnn` | `zipnn` | `zipnn/1` コーデック。この extra がないと `MissingDependencyError` が発生する（`jabara bench` はこのコーデックを省き、そのことを標準エラー出力で知らせる） |
| `yaml` | `pyyaml` | `.yaml` または `.yml` のファイルを指定する `--config`。この extra がないと、コマンドはインストールの方法を出力して終了ステータス 1 で終了する（{doc}`../how-to/run-from-a-config-file` を参照） |
| `hdf5` | `h5py` | HDF5 のファイル（`*.h5`、`*.hdf5`、Keras の `*.weights.h5`）と Keras の `*.keras` ファイルに対する `jabara compress` と `jabara bench`。この extra がないと、終了ステータス 1 で終了し、extra の名前を示す |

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

クローンで `uv sync` を実行すると、`dev` グループの依存関係がロックされた版でインストールされる。このグループには、すべての extra のパッケージとテスト用のツールが含まれる。`uv run tox` は、テスト、Ruff、mypy を実行する。

次は、{doc}`tutorial` に進む。
