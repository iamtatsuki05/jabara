<!-- translated-from: blob d489494d36e7 -->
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

Jabara は学習中に保存したモデルの重みとオプティマイザ状態を圧縮する。保管したチェックポイントは、後で分析や学習の再開に使える。既定の設定では、元のファイルをバイト単位で同一に復元できる。読み出す際には、チャンクごとに CRC-32 チェックサムを検査する。

ファイルをアップロードせずに[ブラウザで試せる](https://jabara.iamtatsuki05.com/demo/)。操作の流れは[2 分のデモ動画](https://www.youtube.com/watch?v=McntTeEFmKM)（英語）でも確認できる。

## インストール

Python 3.10 以降が必要である。Linux や macOS で PyTorch のチェックポイントを扱う場合は、次のコマンドを実行する。

```console
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install "jabara[torch]"
```

uv のプロジェクトでは `uv add "jabara[torch]"` を実行する。ほかのフレームワークや追加パッケージについては[インストール手順](https://jabara.iamtatsuki05.com/docs/ja/getting-started/installation.html)を参照。テストは Linux、macOS、Windows で実行している。

## クイックスタート

### ディレクトリを圧縮して復元する

チェックポイントのディレクトリをコピーし、名前を `checkpoint-1000` にする。手元にデータがなければ、[チュートリアルでサンプルを作成できる](https://jabara.iamtatsuki05.com/docs/ja/getting-started/tutorial.html)。

まず `jabara compress --dry-run checkpoint-1000` で対象ファイルを確認する。このコマンドは何も変更しない。

**既定では、`compress` と `decompress` は入力ファイルを置き換える。**

このサンプルでは、`compress` が `model.safetensors` と `optimizer.pt` を検証済みの `.jbr` アーカイブに置き換える。`trainer_state.json` はそのまま残る。続いて `verify` で両方が `ok` になることを確認する。最後に `decompress` で元のファイルを復元する。復元後にアーカイブは削除される。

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

### 元のファイルを残す場合

`decompress` は既存ファイルを上書きしない。出力先を指定するオプションもないため、元のファイルを残す場合は別のディレクトリで復元する。

1. 先の圧縮の代わりに `jabara compress --keep checkpoint-1000` を実行する。
2. できた 2 個の `.jbr` ファイルを新しい空ディレクトリ `restored` にコピーする。
3. `jabara decompress --keep restored` でファイルを復元する。コピーしたアーカイブも残る。

### Python でオプティマイザ状態を保存して読み込む

次の例では線形層を 1 ステップ学習する。その後、AdamW の状態を保存し、同じオプティマイザに読み込む。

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

学習中に自動で保存する手順は、[Hugging Face Trainer](https://jabara.iamtatsuki05.com/docs/ja/how-to/hugging-face-trainer.html) と [PyTorch Lightning](https://jabara.iamtatsuki05.com/docs/ja/how-to/pytorch-lightning.html) のガイドにある。

## Jabara が向いている用途

実験を繰り返してチェックポイントをいくつも残す場合、圧縮すると保存容量を減らせる。一方、保存と読み込みには時間がかかる。フレームワークから `.jbr` アーカイブをメモリマップできないため、推論配信には向かない。[容量と所要時間の実測値](https://jabara.iamtatsuki05.com/docs/ja/explanation/use-cases.html)や[汎用アーカイバとの比較](https://jabara.iamtatsuki05.com/docs/ja/explanation/archivers.html)を参照。

| 目的 | 手順 |
| --- | --- |
| ディレクトリ内で `compress` が対象にするファイル名を調べる | [ディレクトリの圧縮](https://jabara.iamtatsuki05.com/docs/ja/reference/cli.html#directory-patterns) |
| 1 回の学習で保存したチェックポイントをまとめて圧縮する | [対象の確認と一括圧縮](https://jabara.iamtatsuki05.com/docs/ja/how-to/compress-many-runs.html) |
| 以前のチェックポイントとの差分を保存する | [ベースの保持と復元](https://jabara.iamtatsuki05.com/docs/ja/how-to/delta-checkpoints.html) |
| アーカイブを小さなファイルに分ける | [分割と結合](https://jabara.iamtatsuki05.com/docs/ja/how-to/split-archives.html) |
| コマンドのオプションを再利用する | [JSON、YAML、TOML での設定](https://jabara.iamtatsuki05.com/docs/ja/how-to/run-from-a-config-file.html) |

## コーデック

圧縮方式は[手元のチェックポイントで比較する](https://jabara.iamtatsuki05.com/docs/ja/how-to/compare-codecs.html)か、[ベンチマーク結果](https://jabara.iamtatsuki05.com/results/)から選べる。[ライブデモ](https://jabara.iamtatsuki05.com/demo/)では、重みとオプティマイザ状態がそれぞれどれだけの容量を占めるかを確認できる。

<p align="center">
  <img alt="ライブデモの結果。小さなチェックポイントについて、各コーデックの保存サイズを重み・一次モーメント・二次モーメントに分けた棒で示す。可逆な 5 コーデックにはビット単位で一致した印が、非可逆な 2 コーデックには最大誤差が付く。" src="docs/assets/readme-demo.png" width="840">
</p>

差分を復元するには、ベースにした以前のアーカイブが必要になる。ベースは削除せずに残しておく。非可逆圧縮を使うには Python で `allow_lossy=True` を指定する。対応するデータ型と誤差の上限は[コーデックの仕様](https://jabara.iamtatsuki05.com/docs/ja/reference/codecs.html)にある。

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

## Jabara を拡張する

以下の例では、圧縮処理の一部をクラスごとに実装する。

- `Codec` はテンソルのチャンクを符号化・復号する。[基本の実装例](examples/extend/custom_codec.py)と[パラメータを取る例](examples/extend/codec_with_params.py)がある。
- `Assigner` は[テンソルごとにコーデックを選ぶ](examples/extend/custom_assigner.py)。
- `StateSchema` は状態内のパスから[テンソルの役割を判定する](examples/extend/custom_schema.py)。

[ファイル形式を追加する](https://jabara.iamtatsuki05.com/docs/ja/how-to/extend.html)には、`CheckpointFormat` を継承し、ファイル内のテンソルの位置を特定する。組み込みの形式モジュールはそれぞれ 97 行から 340 行である。

## ドキュメント

[ガイド一覧](https://jabara.iamtatsuki05.com/docs/ja/) · [コマンドライン](https://jabara.iamtatsuki05.com/docs/ja/reference/cli.html) · [Python API](https://jabara.iamtatsuki05.com/docs/ja/reference/api.html) · [アーカイブ形式](https://jabara.iamtatsuki05.com/docs/ja/reference/archive-format.html) · [JSON スキーマ](https://jabara.iamtatsuki05.com/docs/ja/reference/schemas.html)

AI エージェントから使う場合は、[設定手順](https://jabara.iamtatsuki05.com/docs/ja/how-to/use-from-an-agent.html)に沿って [Jabara のスキル](skills/jabara/SKILL.md)を導入する。

開発時はリポジトリのルートで `uv sync` を実行し、続けて `uv run tox` を実行する。データ構造とモジュールの境界は [DESIGN.md](DESIGN.md) に、ドキュメントのビルドとテストの手順は [docs/README.md](docs/README.md) にある。

英語版を手元で確認するには、`uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` を実行して `docs/_build/html/index.html` を開く。

## ライセンス

[MIT](LICENSE)
