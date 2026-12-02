% translated-from: blob dbec4ae28d37
# インストール

Jabara には Python 3.10 以降が必要である。[PyPI](https://pypi.org/project/jabara/) から仮想環境にインストールする。オペレーティングシステムや Homebrew が管理する Python では、仮想環境の外で `pip install` を実行すると `externally-managed-environment` で止まる。

pip では、仮想環境を作って有効にしてから、インストールする。

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

uv のプロジェクトでは、`uv add` が Jabara を `pyproject.toml` に記録し、プロジェクトの `.venv` にインストールする。

```console
$ uv add "jabara[torch]"
```

Windows では、`source` の行の代わりに `.venv\Scripts\activate` を実行する。以降のページは、環境が有効になっているものとして書いている。uv では、有効にする代わりに、各コマンドの先頭に `uv run` を付けてもよい。

ライブラリのテストは、Linux の Python 3.10 から 3.14 と、macOS（Apple シリコン）の Python 3.13 で実行しており、変更はテストが通ったときだけマージされる。Windows の Python 3.13 でも実行しているが、Windows では一部のテストが失敗したままでも変更がマージされうる。Windows では次のものが失敗する。

- `--keep` なしの `jabara compress` は、アーカイブを書いた後、`[WinError 32]` を示して終了ステータス 1 で終了する。まだ開いている入力を削除しようとするためである。`keep=False` の `compress_file` と `compress_dir` も、同じ理由で `PermissionError` を発生させる。`--keep` を付ければ `jabara compress` は動く。
- `jabara split` と、`--part-size` または `--parts` を付けた `jabara compress` は、パートでアーカイブを置き換えるときに、`[WinError 5]` を示して終了ステータス 1 で終了する。
- コマンドが出力するパスの区切りは、このドキュメントが示す `/` ではなく `\` になる。
- 出力を読むプログラムがパイプを閉じていると、`jabara --help` はトレースバックを出力し、終了ステータス 120 で終了する。

多くのテストは、ほかのコマンドを確かめる前に `--keep` なしでファイルを圧縮する。そのため Windows では、ほかのコマンドのテストが Linux や macOS より少ない。

コアが依存するのは `numpy`、`zstandard`、`pydantic` である。torch はインポートせず、GPU も要らない。

## オプションの extra

オプションの機能を使うには、それぞれに対応する extra が必要である。パッケージ名の後の角括弧の中に extra の名前を書く。`pip install "jabara[hf,zipnn]"` と `uv add "jabara[hf,zipnn]"` は、同じ二つの extra をインストールする。

| extra | インストールされるもの | 必要になる場面 |
| --- | --- | --- |
| `torch` | `torch` | `jabara.torch`（`save_state`、`load_state`）、`jabara compress` や `jabara bench` が `torch.save` のファイルを読むときのテンソルの名前と役割（ないときは `storage/<key>` という名前で、役割は `other` になる）、および Jabara 0.1.0 が torch のファイルから書いたアーカイブに対する `jabara decompress` |
| `hf` | `torch`、`transformers`、`accelerate` | Hugging Face の `Trainer` のアダプタである `jabara.hf` |
| `lightning` | `torch`、`lightning` | PyTorch Lightning のプラグインである `jabara.lightning` |
| `zipnn` | `zipnn` | `zipnn/1` コーデック。この extra がないと `MissingDependencyError` が発生する（`jabara bench` はこのコーデックを省き、そのことを標準エラー出力で知らせる） |
| `yaml` | `pyyaml` | `.yaml` または `.yml` のファイルを指定する `--config`。この extra がないと、コマンドはインストールの方法を出力して終了ステータス 1 で終了する（{doc}`../how-to/run-from-a-config-file` を参照） |
| `hdf5` | `h5py` | HDF5 のファイル（`*.h5`、`*.hdf5`、Keras の `*.weights.h5`）と Keras の `*.keras` ファイルに対する `jabara compress` と `jabara bench`。この extra がないと、終了ステータス 1 で終了し、extra の名前を示す |

`torch`、`hf`、`lightning` の extra は、torch 2.10 以降を必要とする。2.9.1 までの torch では、Jabara が torch のファイルに対して呼ぶ `torch.load(weights_only=True)` が、ファイルに含まれるコードを実行しうるからである（CVE-2026-24747。2.5.1 までは CVE-2025-32434 も）。ほかのパッケージが入れた古い torch のもとでは、Jabara はこれを呼ばない。torch のファイルのテンソルの役割は `other` になり、`load_state` は torch のファイルのアーカイブを拒否する。また、そのような torch では Lightning の `StochasticWeightAveraging` の状態が関数を含むため、これを使う学習では、最初の保存で `JabaraCheckpointIO` が `UnsupportedStateError` を発生させる。

`hf` extra は transformers 5.10 以降も、`lightning` extra は lightning 2.6.6 以降も必要とする。それより前の版には、修正版のある脆弱性がある（transformers では、モデルのリポジトリが指定するコードが読み込み時に実行されうることと、`save_pretrained` が保存先の外に書き込みうること。lightning では、`load_from_checkpoint` がチェックポイントの指定するコードを実行しうること）。

`zipnn` extra は Windows にはインストールできない。zipnn は Windows 用の wheel を公開しておらず、そのソースは Microsoft の C コンパイラではビルドできない。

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

Jabara 自体を変更するときは、代わりに https://github.com/iamtatsuki05/jabara のクローンからインストールする。クローンで `uv sync` を実行すると、`dev` グループの依存関係がロックされた版でインストールされる。このグループには、すべての extra のパッケージとテスト用のツールが含まれる。`uv run tox` は、テスト、Ruff、mypy を実行する。

次は、{doc}`tutorial` に進む。
