% translated-from: blob 59ee57dd9801
# インストール

Jabara には Python 3.10 以降が必要である。[PyPI](https://pypi.org/project/jabara/) から仮想環境にインストールする。オペレーティングシステムや Homebrew が管理する Python では、仮想環境の外で `pip install` を実行すると `externally-managed-environment` で止まる。

pip では、仮想環境を作って有効にしてから Jabara をインストールする。

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

uv のプロジェクトでは、`uv add` が Jabara を `pyproject.toml` に記録し、プロジェクトの `.venv` にインストールする。

```console
$ uv add "jabara[torch]"
```

Windows では、`source` の行の代わりに `.venv\Scripts\activate` を実行する。以降のページは仮想環境が有効になっている前提で書いている。uv を使う場合は、環境を有効にする代わりに各コマンドの先頭に `uv run` を付けてもよい。

テストスイートは、Linux の Python 3.10 から 3.14、macOS（Apple シリコン）と Windows の Python 3.13 で実行している。変更は 3 つのプラットフォームすべてでテストが通ったときだけマージされる。Windows には次の違いがある。

- `zipnn` extra は Windows にインストールできないため、`zipnn/1` コーデックは使えない。ほかのプラットフォームで `zipnn/1` を使って作成したアーカイブでも、一覧表示、分割、結合はできる。`zipnn/1` を復号するコマンド（`verify`、`decompress`、`export-weights`、`bench`）は、不足している extra を示して終了ステータス 1 で終了する。
- コマンドが出力するパスの区切りは、このドキュメントが示す `/` ではなく `\` になる。
- Windows では、別のプロセスが開いているファイルを置き換えることも削除することもできない。その場合、`compress`、`decompress`、`split`、`join` は終了ステータス 1 で終了し、`[WinError 5] Access is denied` や `[WinError 32] The process cannot access the file because it is being used by another process` のようなシステムエラーを出力する。ファイルを置き換えられなかったときは元のファイルがそのまま残るので、別のプログラムを閉じてからコマンドをもう一度実行する。新しいファイルを書き出したあとで古いファイルを削除できなかった場合、たとえば `--keep` なしの `compress` の元ファイル、`--keep` なしの `decompress` のアーカイブ、`join` 後の部品が残った場合は、新しいファイル自体はすでに完成している。アーカイブに対して `jabara verify` を実行して確認し、別のプログラムがファイルを閉じたあとで古いファイルを自分で削除する。コマンドをもう一度実行すると残ったファイルのところで止まる。
- Windows ではディレクトリのメタデータをディスクに同期できない。Jabara はファイルの中身を同期してから所定の位置へリネームするが、電源が急に落ちると完了したリネームがディスクに反映されず、古いファイルが残ることがある。
- `save_state` と `write_archive` は入れ子の状態構造を表すスケルトンを記録するが、Windows では 97 段、Linux と macOS では約 200 段を超えるスケルトンを拒否する。ほかのプラットフォームでより深いスケルトンを書き出したアーカイブでも Windows で開ける。一般的なモデルやオプティマイザの状態の入れ子は、これよりずっと浅い。
- シンボリックリンクを作成するテストは、Windows では管理者権限が必要である。
- `torchrun` による複数プロセスの学習は、Windows 版の PyTorch では起動しない。`torchrun` が libuv を必要とするのに対し、Windows 版の PyTorch には libuv が含まれていないためである。そのため、Hugging Face の `Trainer` アダプタの複数プロセス対応は Windows ではテストしていない。

コアパッケージが依存するのは `numpy`、`zstandard`、`pydantic` である。torch はインポートせず、GPU も要らない。

## オプションの extra

オプションの機能を使うには、パッケージ名の後ろの角括弧内に対応する extra を指定する。たとえば、`pip install "jabara[hf,zipnn]"` と `uv add "jabara[hf,zipnn]"` は同じ二つの extra をインストールする。

| extra | インストールされるもの | 必要になる場面 |
| --- | --- | --- |
| `torch` | `torch` | `jabara.torch`（`save_state` と `load_state`）、`jabara compress` や `jabara bench` で `torch.save` ファイルのテンソル名と役割を読む処理（ない場合は `storage/<key>` という名前で役割は `other` になる）、および Jabara 0.1.0 が torch ファイルから作成したアーカイブに対する `jabara decompress` |
| `hf` | `torch`、`transformers`、`accelerate` | Hugging Face の `Trainer` アダプタである `jabara.hf` |
| `lightning` | `torch`、`lightning` | PyTorch Lightning のプラグインである `jabara.lightning` |
| `zipnn` | `zipnn` | `zipnn/1` コーデック。ない場合、`zipnn/1` は `MissingDependencyError` を発生させ、`jabara bench` は標準エラー出力に通知を出してこのコーデックを省く |
| `yaml` | `pyyaml` | `--config` に `.yaml` または `.yml` ファイルを渡す場合。ない場合、コマンドはインストール方法を出力して終了ステータス 1 で終了する。{doc}`../how-to/run-from-a-config-file` を参照 |
| `hdf5` | `h5py` | HDF5 ファイル（`*.h5`、`*.hdf5`、Keras の `*.weights.h5`）と Keras の `*.keras` ファイルに対する `jabara compress` と `jabara bench`。ない場合、どちらのコマンドも終了ステータス 1 で終了し、不足している extra を示す |

`torch`、`hf`、`lightning` の extra には torch 2.10 以降が必要である。2.9.1 までの torch では、`torch.load(weights_only=True)` が torch ファイルに含まれるコードを実行しうる脆弱性（CVE-2026-24747）があり、2.5.1 までは CVE-2025-32434 の影響も受ける。ほかのパッケージが古い torch を入れている環境では、Jabara は `torch.load(weights_only=True)` を呼ばない。その結果、torch ファイル内のテンソルの役割は `other` になり、`load_state` は torch ファイルから作られたアーカイブの読み込みを拒否する。また、古い torch では Lightning の `StochasticWeightAveraging` の状態に関数が含まれるため、最初の保存時に `JabaraCheckpointIO` が `UnsupportedStateError` を発生させる。

`hf` extra には transformers 5.10 以降、`lightning` extra には lightning 2.6.6 以降も必要である。それより前の版には修正済みのセキュリティアドバイザリがある。古い transformers ではモデルの読み込み時にリポジトリが指定するコードが実行されるおそれがあり、`save_pretrained` が保存先ディレクトリの外へ書き込む問題もある。古い lightning では、`load_from_checkpoint` がチェックポイントの指定するコードを実行するおそれがある。

`zipnn` extra は Windows にインストールできない。zipnn が Windows 用の wheel を公開しておらず、そのソースも Microsoft の C コンパイラではビルドできないためである。

## インストールの確認

`jabara codecs` は登録されているコーデックを一覧表示する。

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

Jabara 自体を変更するときは、代わりに https://github.com/iamtatsuki05/jabara のクローンからインストールする。クローンで `uv sync` を実行すると、`dev` グループのロックされた依存関係がインストールされる。このグループにはすべての extra とテスト用ツールが含まれる。`uv run tox` を実行すると、テスト、Ruff、mypy が走る。

次は {doc}`tutorial` に進む。
