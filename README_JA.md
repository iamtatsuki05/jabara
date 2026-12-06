<!-- translated-from: blob a8c71870580b -->
<p align="center">
  <img alt="" src="web/public/icon-192.png" width="96" height="96">
</p>

<h1 align="center">Jabara</h1>

<p align="center">
  <a href="https://pypi.org/project/jabara/"><img alt="PyPI のバージョン" src="https://img.shields.io/pypi/v/jabara"></a>
  <a href="https://pypi.org/project/jabara/"><img alt="対応する Python のバージョン" src="https://img.shields.io/pypi/pyversions/jabara"></a>
  <a href="LICENSE"><img alt="ライセンス: MIT" src="https://img.shields.io/github/license/iamtatsuki05/jabara"></a>
</p>

<p align="center">
  <a href="https://jabara.iamtatsuki05.com/demo/"><img alt="ライブデモ（ブラウザ内で動く）" src="https://img.shields.io/badge/%E3%83%A9%E3%82%A4%E3%83%96%E3%83%87%E3%83%A2-%E3%83%96%E3%83%A9%E3%82%A6%E3%82%B6%E5%86%85%E3%81%A7%E5%8B%95%E3%81%8F-cb3000"></a>
  <a href="https://www.youtube.com/watch?v=McntTeEFmKM"><img alt="YouTube のデモ動画" src="https://img.shields.io/badge/%E3%83%87%E3%83%A2%E5%8B%95%E7%94%BB-YouTube-cb3000"></a>
  <a href="https://jabara.iamtatsuki05.com/docs/ja/"><img alt="日本語のドキュメント" src="https://img.shields.io/badge/%E3%83%89%E3%82%AD%E3%83%A5%E3%83%A1%E3%83%B3%E3%83%88-%E6%97%A5%E6%9C%AC%E8%AA%9E-cb3000"></a>
  <a href="https://jabara.iamtatsuki05.com/docs/"><img alt="英語のドキュメント" src="https://img.shields.io/badge/%E3%83%89%E3%82%AD%E3%83%A5%E3%83%A1%E3%83%B3%E3%83%88-English-cb3000"></a>
  <a href="https://jabara.iamtatsuki05.com/results/"><img alt="結果ビューア" src="https://img.shields.io/badge/%E7%B5%90%E6%9E%9C-%E3%83%93%E3%83%A5%E3%83%BC%E3%82%A2-cb3000"></a>
  <a href="https://jabara.iamtatsuki05.com/"><img alt="プロジェクトページ" src="https://img.shields.io/badge/%E3%83%97%E3%83%AD%E3%82%B8%E3%82%A7%E3%82%AF%E3%83%88-%E3%83%9A%E3%83%BC%E3%82%B8-cb3000"></a>
</p>

<h4 align="center">
  <p><a href="README.md">English</a> | <b>日本語</b></p>
</h4>

<h3 align="center">
  <p>LLM の学習チェックポイントを圧縮する: 重みとオプティマイザ状態</p>
</h3>

<p align="center">
  <img alt="ライブデモの結果。小さなチェックポイントについて、各コーデックの保存サイズを重み・一次モーメント・二次モーメントに分けた棒で示す。可逆な 5 コーデックにはビット単位で一致した印が、非可逆な 2 コーデックには最大誤差が付く。" src="docs/assets/readme-demo.png" width="840">
</p>

Jabara は、学習チェックポイントに含まれるモデルの重みとオプティマイザ状態を圧縮する。可逆圧縮、以前のチェックポイントとの差分符号化、量子化は、どれも一つのコーデックインタフェースで実装されている。既定では、すべてのテンソルをビット単位で同一に復元し、読み出すたびに CRC-32 チェックサムを検査する。非可逆なコーデックで書き出すのは、利用者が明示的に選んだときだけである。

[ライブデモ](https://jabara.iamtatsuki05.com/demo/)はブラウザ内で動き、ファイルをアップロードしない。ベンチマークの測定結果は[結果ビューア](https://jabara.iamtatsuki05.com/results/)で確認できる。ドキュメントは [English](https://jabara.iamtatsuki05.com/docs/) と[日本語](https://jabara.iamtatsuki05.com/docs/ja/)がある。2 分の[デモ動画](https://www.youtube.com/watch?v=McntTeEFmKM)（英語）では、ライブデモ、チェックポイントのディレクトリに対する `jabara` コマンドの実行、ベンチマーク結果を順に見られる。

## 対象とする用途

Jabara は、保管しておいて後で読み込むチェックポイントに向いている。シードやハイパーパラメータのスイープで生成されたチェックポイント、分析用に残す途中のチェックポイント、中断後に再開する学習やほかの開発者に渡す学習のチェックポイントが代表例である。圧縮していないファイルより保存と読み込みに時間がかかり、フレームワークは `.jbr` アーカイブをメモリマップできない。そのため、モデルの推論配信には向かない。測定したサイズと所要時間は [Jabara の用途](https://jabara.iamtatsuki05.com/docs/ja/explanation/use-cases.html)に、終わったスイープを圧縮するコマンドは[多数の学習のチェックポイントを圧縮する](https://jabara.iamtatsuki05.com/docs/ja/how-to/compress-many-runs.html)にある。`tar`、`zip`、`gzip`、`zstd` との比較は [Jabara と汎用のアーカイバ](https://jabara.iamtatsuki05.com/docs/ja/explanation/archivers.html)にまとめている。

## できること

- **多くのファイル形式を一つのレジストリで圧縮する。** `jabara compress` は safetensors、`torch.save` のファイル、NumPy、GGUF、Keras と HDF5、ONNX、TensorFlow と MindSpore のチェックポイント、Core ML の重みファイル、Flax の msgpack ファイルを読み出す。`torch.save` のファイルでは、pickle を実行せずにオペコードから分解し、テンソル名を PyTorch の制限付き unpickler から取得する。可逆なアーカイブからは、対応するすべてのファイルがバイト単位で同一に復元される。新しい形式は `CheckpointFormat` のサブクラスとテンソルのバイト列を見つけるコードで追加でき、組み込みの形式モジュールはそれぞれ 97 行から 340 行である（[チェックポイントのファイル形式](https://jabara.iamtatsuki05.com/docs/ja/reference/formats.html)）。
- **アーカイブをサイズや個数で分割し、結合して戻す。** `--part-size 2GB` や `--parts 4` を指定すると、圧縮時にアーカイブを分割できる。既存のアーカイブを再符号化せずに分割・結合するには `jabara split` と `jabara join` を使う（[アーカイブを分割し、結合して戻す](https://jabara.iamtatsuki05.com/docs/ja/how-to/split-archives.html)）。
- **学習全体をまとめて圧縮する。** `--recursive` を付けると、学習ディレクトリ配下のチェックポイントディレクトリをすべて処理する。`compress --dry-run` は、ファイルを変更する前に実行予定の処理を一覧表示する（[多数の学習のチェックポイントを圧縮する](https://jabara.iamtatsuki05.com/docs/ja/how-to/compress-many-runs.html)）。
- **差分チェックポイントを保存する。** `--delta first` は後続の各チェックポイントを最初のチェックポイントとの差分として符号化する。`--delta previous` は直前のチェックポイントとの差分にするが、容量の削減は数ポイント増える程度で、復元は遅くなる。`--base` にはディレクトリも渡せる。Hugging Face の `Trainer` から直接差分を保存するには `jabara.hf.attach(trainer, delta="first")` を使う（[ベースとの差分としてチェックポイントを保存する](https://jabara.iamtatsuki05.com/docs/ja/how-to/delta-checkpoints.html)）。
- **設定ファイルからオプションを読み込む。** `--config FILE` で JSON、YAML、TOML の設定ファイルを指定できる。`--show-config` を付けると、コマンドを実行せずに適用される設定を表示する（[設定ファイルから実行する](https://jabara.iamtatsuki05.com/docs/ja/how-to/run-from-a-config-file.html)）。
- **CLI のヘルプとコーデックを調べる。** `-h` で短いヘルプ、`-H` で完全なヘルプを表示する。`jabara man COMMAND` はマニュアルページを、`jabara codecs --long` は各コーデックと参考文献を表示する（[コマンドライン](https://jabara.iamtatsuki05.com/docs/ja/reference/cli.html)）。
- **AI エージェントから Jabara を使う。** リポジトリには Claude Code、Codex CLI、GitHub Copilot CLI、Cursor、Gemini CLI 向けのエージェントスキル、`AGENTS.md`、CLI の契約テストが含まれる（[AI エージェントから Jabara を使う](https://jabara.iamtatsuki05.com/docs/ja/how-to/use-from-an-agent.html)）。

## インストール

Python 3.10 以降が必要である。テストは Linux、macOS、Windows で実行している。PyPI から仮想環境にインストールする。

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

uv のプロジェクトでは、代わりに `uv add "jabara[torch]"` を実行する。

フレームワークや形式への対応はオプションの extra で追加する。詳しくは[インストール](https://jabara.iamtatsuki05.com/docs/ja/getting-started/installation.html)を参照。

- `torch` は PyTorch の状態の読み書きと、`.pt` ファイルのテンソル名・役割の取得を追加する。
- `hf` は Hugging Face の `Trainer` アダプタを追加する。
- `lightning` は PyTorch Lightning のプラグインを追加する。
- `zipnn` は `zipnn/1` コーデックを追加する。この extra は Windows にはインストールできない。
- `yaml` は YAML の設定ファイルへの対応を追加する。
- `hdf5` は HDF5 と Keras ファイルへの対応を追加する。

## クイックスタート

`jabara` CLI でチェックポイントのディレクトリを圧縮し、検証し、復元する。既定では、`compress` は各 `*.safetensors` ファイルと `optimizer.pt` を検証済みの `.jbr` アーカイブに置き換え、ほかのファイルは変更しない。

ディレクトリの圧縮では、Accelerate、PyTorch Lightning、DeepSpeed、Megatron-LM が `torch.save` で書いたファイルのほか、TensorFlow のデータシャード、MindSpore の `.ckpt` ファイル、Flax の `flax_model.msgpack` ファイルも対象になる。`torch.save` のファイルでは、pickle を実行せずにオペコードから分解し、テンソル名を PyTorch の制限付き unpickler から取得する。ファイルパスを明示して渡せば、NumPy の `.npy` と `.npz`、GGUF、Keras の `.keras` と HDF5 ファイル、ONNX モデルとその外部データ、Core ML の `weight.bin` ファイル、Flax の `.msgpack` ファイルも圧縮できる。各形式はレジストリに一つのクラスとして登録されており、可逆なアーカイブからは元のファイルがバイト単位で同一に復元される。[チェックポイントのファイル形式](https://jabara.iamtatsuki05.com/docs/ja/reference/formats.html)を参照。

```console
$ jabara compress checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
$ jabara decompress checkpoint-1000
checkpoint-1000/model.safetensors
checkpoint-1000/optimizer.pt
```

PyTorch の状態を Python から保存して読み込む。

```python
import torch
from jabara.torch import load_state, save_state

model = torch.nn.Linear(16, 16)
optimizer = torch.optim.AdamW(model.parameters())
model(torch.randn(4, 16)).sum().backward()
optimizer.step()

save_state(optimizer.state_dict(), "optimizer.jbr")
optimizer.load_state_dict(load_state("optimizer.jbr"))
```

二つの例は[チュートリアル](https://jabara.iamtatsuki05.com/docs/ja/getting-started/tutorial.html)で順を追って説明している。オプションを持つコマンドはすべて、`--config FILE` で JSON、YAML、TOML のファイルからオプションを読み込める。[設定ファイルから実行する](https://jabara.iamtatsuki05.com/docs/ja/how-to/run-from-a-config-file.html)を参照。

アーカイブは、`jabara compress --part-size 2GiB` で 1 ファイルあたりの最大サイズを指定するか、`--parts 4` で分割数を指定して複数ファイルに分けられる。どのコマンドも分割された部品を一つのアーカイブとして読み出し、`jabara join` で元のアーカイブをバイト単位で同一に結合できる。[アーカイブを分割し、結合して戻す](https://jabara.iamtatsuki05.com/docs/ja/how-to/split-archives.html)を参照。

## コーデック

| コーデック | 種類 | ベースが必要か |
| --- | --- | --- |
| `bytegroup-zstd/1` | 可逆 | いいえ |
| `quant8-linear/1` | 非可逆 | いいえ |
| `quant8-log/1` | 非可逆 | いいえ |
| `raw/1` | 可逆 | いいえ |
| `sub-delta/1` | 可逆 | はい |
| `xor-delta/1` | 可逆 | はい |
| `zipnn/1` | 可逆 | いいえ |
| `zstd/1` | 可逆 | いいえ |

ベースが必要なコーデックは、各テンソルを、以前のアーカイブにある同じテンソルとの差分として保存する。対応する dtype、パラメータ、非可逆なコーデックの誤差上限は[コーデックのリファレンス](https://jabara.iamtatsuki05.com/docs/ja/reference/codecs.html)にある。

## Jabara を拡張する

Jabara を拡張するには、次の抽象基底クラスのいずれかを継承する。ほかのコードを変更する必要はない。リンク先の各例は完全なスクリプトで、テストスイートですべて実行される。

- `Codec` は、一つのテンソルチャンクを符号化し、復号する。基本的な例は [examples/extend/custom_codec.py](examples/extend/custom_codec.py)、パラメータを検証する例は [examples/extend/codec_with_params.py](examples/extend/codec_with_params.py) にある。
- `Assigner` は、各テンソルのコーデックを選ぶ。例は [examples/extend/custom_assigner.py](examples/extend/custom_assigner.py) にある。
- `StateSchema` は、入れ子の状態の中のパスから各テンソルの役割を決める。例は [examples/extend/custom_schema.py](examples/extend/custom_schema.py) にある。

## ドキュメント

ドキュメントは[公開サイト](https://jabara.iamtatsuki05.com/docs/ja/)で読む。GitHub では MyST のソースが生のテキストとして表示される。

- [インストール](https://jabara.iamtatsuki05.com/docs/ja/getting-started/installation.html)と[チュートリアル](https://jabara.iamtatsuki05.com/docs/ja/getting-started/tutorial.html)
- [コマンドライン](https://jabara.iamtatsuki05.com/docs/ja/reference/cli.html)と[AI エージェントから Jabara を使う](https://jabara.iamtatsuki05.com/docs/ja/how-to/use-from-an-agent.html)。エージェント用のスキルは [skills/jabara/](skills/jabara/SKILL.md) にあり、Claude Code、Codex、GitHub Copilot、Gemini CLI、Cursor などで使える
- [組み込みコーデック](https://jabara.iamtatsuki05.com/docs/ja/reference/codecs.html)
- [アーカイブ形式](https://jabara.iamtatsuki05.com/docs/ja/reference/archive-format.html)と [JSON スキーマ](https://jabara.iamtatsuki05.com/docs/ja/reference/schemas.html)
- [Python API](https://jabara.iamtatsuki05.com/docs/ja/reference/api.html)
- [DESIGN.md](DESIGN.md)（英語）は、データの形とモジュールの境界を定めている。

ローカルのクローンからサイトをビルドするには、`uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` を実行し、`docs/_build/html/index.html` を開く。日本語サイトのビルド方法とソースのテスト方法は [docs/README.md](docs/README.md)（英語）にある。

Jabara を開発するときは、クローンで `uv sync` を実行してロックされた `dev` グループをインストールし、`uv run tox` でテスト、ruff、mypy を実行する。

## ライセンス

MIT。[LICENSE](LICENSE) を参照。
