<!-- translated-from: blob b0d2fac795e2 -->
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

Jabara は、学習チェックポイント（モデルの重みとオプティマイザ状態）を圧縮する。可逆圧縮、以前のチェックポイントとの差分、量子化は、どれも同じコーデックインタフェースで扱う。既定では、すべてのテンソルをビット単位で同一に復元し、読み出すたびに CRC-32 を検査する。非可逆なコーデックを使うのは、利用者が明示的に選んだときだけである。

[ライブデモ](https://jabara.iamtatsuki05.com/demo/)はブラウザ内で動き、何もアップロードしない。測定結果は[結果ビューア](https://jabara.iamtatsuki05.com/results/)で見られる。ドキュメントは [English](https://jabara.iamtatsuki05.com/docs/) と[日本語](https://jabara.iamtatsuki05.com/docs/ja/)がある。2 分の[デモ動画](https://www.youtube.com/watch?v=McntTeEFmKM)（英語）では、ライブデモ、チェックポイントのディレクトリに対する `jabara` コマンド、測定結果を順に見られる。

## 対象とする用途

Jabara は、残しておいて後で読み込むチェックポイントを対象にする。シードやハイパーパラメータのスイープのチェックポイント、分析のために残す途中のチェックポイント、中断のあとに再開する学習やほかの人が再開する学習のチェックポイントがこれに当たる。保存と読み込みは Jabara を使わないときより時間がかかり、フレームワークはアーカイブをメモリマップできないので、モデルを配信するための形式ではない。測定したサイズと時間は [Jabara の用途](https://jabara.iamtatsuki05.com/docs/ja/explanation/use-cases.html)に、終わったスイープを圧縮するコマンドは[多数の学習のチェックポイントを圧縮する](https://jabara.iamtatsuki05.com/docs/ja/how-to/compress-many-runs.html)にある。`tar`、`zip`、`gzip`、`zstd` との違いは [Jabara と汎用のアーカイバ](https://jabara.iamtatsuki05.com/docs/ja/explanation/archivers.html)にまとめている。

## できること

- **多くのファイル形式を一つのレジストリで扱う。** `jabara compress` は safetensors、`torch.save` のファイル（pickle を実行せずにオペコードから分解し、テンソルの名前は PyTorch の制限付き unpickler から得る）、NumPy、GGUF、Keras と HDF5、ONNX、TensorFlow と MindSpore のチェックポイント、Core ML の重みのファイル、Flax の msgpack ファイルを読み、可逆なアーカイブからは各ファイルがバイト単位で同一に復元される。新しい形式は、`CheckpointFormat` のサブクラスと、ファイルの中でテンソルのバイト列を見つけるコードで足せる。組み込みの形式のモジュールは、それぞれ 97 行から 340 行である（[チェックポイントのファイル形式](https://jabara.iamtatsuki05.com/docs/ja/reference/formats.html)）。
- **アーカイブをサイズや個数で分割し、結合して戻す。** `--part-size 2GB` か `--parts 4` で各アーカイブを分割でき、`jabara split` と `jabara join` は、すでにあるアーカイブを符号化し直さずに分割し、結合する（[アーカイブを分割し、結合して戻す](https://jabara.iamtatsuki05.com/docs/ja/how-to/split-archives.html)）。
- **学習全体を一度に扱う。** `--recursive` は学習の下にあるチェックポイントのディレクトリをすべて対象にし、`compress --dry-run` は、何も変更する前に実行内容を一覧にする（[多数の学習のチェックポイントを圧縮する](https://jabara.iamtatsuki05.com/docs/ja/how-to/compress-many-runs.html)）。
- **差分で保存する。** `--delta first` は後続の各チェックポイントを最初のものとの差分に、`--delta previous` は直前のものとの差分にする。後者は縮む量が数ポイント増える程度で、復元は遅くなる。`--base` にはディレクトリも渡せ、`jabara.hf.attach(trainer, delta="first")` は `Trainer` から差分を保存する（[ベースとの差分としてチェックポイントを保存する](https://jabara.iamtatsuki05.com/docs/ja/how-to/delta-checkpoints.html)）。
- **オプションをファイルから読む。** `--config FILE` は JSON、YAML、TOML を受け取り、`--show-config` はコマンドを実行せずに設定を表示する（[設定ファイルから実行する](https://jabara.iamtatsuki05.com/docs/ja/how-to/run-from-a-config-file.html)）。
- **コマンドの使い方をコマンドで調べる。** `-h` と `-H` は短いヘルプと完全なヘルプを表示し、`jabara man COMMAND` はマニュアルページを、`jabara codecs --long` は各コーデックとその土台になった文献を表示する（[コマンドライン](https://jabara.iamtatsuki05.com/docs/ja/reference/cli.html)）。
- **エージェントに任せる。** リポジトリには、Claude Code、Codex CLI、GitHub Copilot CLI、Cursor、Gemini CLI 向けのエージェントスキルと `AGENTS.md`、コマンドの契約のテストがある（[AI エージェントから Jabara を使う](https://jabara.iamtatsuki05.com/docs/ja/how-to/use-from-an-agent.html)）。

## インストール

Python 3.10 以降が必要である。テストは Linux、macOS、Windows で実行している。PyPI から仮想環境にインストールする。

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

uv のプロジェクトでは、代わりに `uv add "jabara[torch]"` を実行する。

extra は次のとおり。詳しくは[インストール](https://jabara.iamtatsuki05.com/docs/ja/getting-started/installation.html)を参照。

- `torch`: PyTorch の状態と、`.pt` ファイルのテンソルの名前と役割
- `hf`: Hugging Face の `Trainer` のアダプタ
- `lightning`: PyTorch Lightning のプラグイン
- `zipnn`: `zipnn/1` コーデック
- `yaml`: YAML の設定ファイル
- `hdf5`: HDF5 と Keras のファイル

`zipnn` extra は Windows にはインストールできない。

## クイックスタート

チェックポイントのディレクトリを圧縮し、検証し、復元する。`compress` は、各 `*.safetensors` ファイルと `optimizer.pt` を検証済みの `.jbr` アーカイブに置き換え、ほかのファイルは変更しない。Accelerate、PyTorch Lightning、DeepSpeed、Megatron-LM が `torch.save` で書いたファイルも受け取り（pickle を実行せずにオペコードから分解し、テンソルの名前は PyTorch の制限付き unpickler から得る）、TensorFlow のデータシャード、MindSpore の `.ckpt`、Flax のモデルの `flax_model.msgpack` も受け取る。ファイルを指定すれば、NumPy の `.npy` と `.npz`、GGUF、Keras の `.keras` と HDF5、ONNX のモデルとその外部データ、Core ML の `weight.bin`、Flax の `.msgpack` のファイルも受け取る。形式はそれぞれレジストリの一つのクラスで、可逆なアーカイブからはファイルがバイト単位で同一に復元される（[チェックポイントのファイル形式](https://jabara.iamtatsuki05.com/docs/ja/reference/formats.html)を参照）。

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

二つの例は[チュートリアル](https://jabara.iamtatsuki05.com/docs/ja/getting-started/tutorial.html)で詳しく説明している。オプションを持つコマンドはすべて、`--config FILE` で JSON、YAML、TOML のファイルからもオプションを読める。[設定ファイルから実行する](https://jabara.iamtatsuki05.com/docs/ja/how-to/run-from-a-config-file.html)を参照。

アーカイブは、1 つが指定したサイズまでの部品（`jabara compress --part-size 2GiB`）か、指定した数の部品（`--parts 4`）として、複数のファイルに分けて書くこともできる。どのコマンドも部品をまとめて 1 つのアーカイブとして読み出し、`jabara join` は元のアーカイブをバイト単位で同一に戻す。[アーカイブを分割し、結合して戻す](https://jabara.iamtatsuki05.com/docs/ja/how-to/split-archives.html)を参照。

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

ベースが必要なコーデックは、各テンソルを、以前のアーカイブにある同じテンソルとの差分として保存する。dtype、パラメータ、非可逆なコーデックの誤差の上限は[コーデックのリファレンス](https://jabara.iamtatsuki05.com/docs/ja/reference/codecs.html)にある。

## Jabara を拡張する

Jabara を拡張するには、次の抽象基底クラスのどれかのサブクラスを作る。ほかのコードは変更しない。各例は完全なスクリプトで、テストがすべて実行する。

- `Codec` は、一つのテンソルの一つのチャンクをバイト列に変換し、元に戻す。例は [examples/extend/custom_codec.py](examples/extend/custom_codec.py)、パラメータを検証するものは [examples/extend/codec_with_params.py](examples/extend/codec_with_params.py)。
- `Assigner` は、各テンソルのコーデックを選ぶ。例は [examples/extend/custom_assigner.py](examples/extend/custom_assigner.py)。
- `StateSchema` は、入れ子の状態の中のパスから各テンソルの役割を決める。例は [examples/extend/custom_schema.py](examples/extend/custom_schema.py)。

## ドキュメント

ドキュメントは[公開サイト](https://jabara.iamtatsuki05.com/docs/ja/)で読む。GitHub は MyST のソースを生のテキストとして表示する。

- [インストール](https://jabara.iamtatsuki05.com/docs/ja/getting-started/installation.html)と[チュートリアル](https://jabara.iamtatsuki05.com/docs/ja/getting-started/tutorial.html)
- [コマンドライン](https://jabara.iamtatsuki05.com/docs/ja/reference/cli.html)、[AI エージェントから Jabara を使う](https://jabara.iamtatsuki05.com/docs/ja/how-to/use-from-an-agent.html)（エージェント用のスキルは [skills/jabara/](skills/jabara/SKILL.md)。Claude Code、Codex、GitHub Copilot、Gemini CLI、Cursor などで使える）
- [組み込みコーデック](https://jabara.iamtatsuki05.com/docs/ja/reference/codecs.html)
- [アーカイブ形式](https://jabara.iamtatsuki05.com/docs/ja/reference/archive-format.html)と [JSON スキーマ](https://jabara.iamtatsuki05.com/docs/ja/reference/schemas.html)
- [Python API](https://jabara.iamtatsuki05.com/docs/ja/reference/api.html)
- [DESIGN.md](DESIGN.md)（英語）は、データの形とモジュールの境界を定めている。

サイトをクローンからビルドするには、`uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` を実行し、`docs/_build/html/index.html` を開く。日本語サイトのビルド方法とソースのテスト方法は [docs/README.md](docs/README.md)（英語）にある。

Jabara を開発するときは、クローンで `uv sync` を実行してロックされた `dev` グループをインストールし、`uv run tox` でテスト、ruff、mypy を実行する。

## ライセンス

MIT。[LICENSE](LICENSE) を参照。
