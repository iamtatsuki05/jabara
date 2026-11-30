<!-- translated-from: blob 0c94d74c6507 -->
# Jabara

[English](README.md) / 日本語

Jabara は、学習チェックポイントに含まれるモデルの重みとオプティマイザ状態を圧縮する。可逆符号化器、以前のチェックポイントとの差分、量子化器はどれも一つのコーデックインタフェースを実装している。既定では、すべてのテンソルをビット単位で同一に復元し、読み出すたびに CRC-32 を検査する。非可逆なコーデックでアーカイブを書くのは、利用者が明示的に選んだときだけである。

![ライブデモの結果。小さなチェックポイントについて、各コーデックの保存サイズを重み・一次モーメント・二次モーメントに分けた棒で示す。可逆な 5 コーデックにはビット単位で一致した印が、非可逆な 2 コーデックには最大誤差が付く。](docs/assets/readme-demo.png)

- **ライブデモ:** https://iamtatsuki05.github.io/jabara/demo/ （ライブラリをブラウザ内で実行する。何もアップロードしない）
- **プロジェクトページ:** https://iamtatsuki05.github.io/jabara/
- **結果ビューア:** https://iamtatsuki05.github.io/jabara/results/
- **ドキュメント:** [English](https://iamtatsuki05.github.io/jabara/docs/) / [日本語](https://iamtatsuki05.github.io/jabara/docs/ja/)
- **設計文書:** [DESIGN.md](DESIGN.md)

## インストール

Jabara はまだ PyPI にない。Python 3.10 以降の仮想環境に、クローンからインストールする。

```console
$ git clone https://github.com/iamtatsuki05/jabara
$ cd jabara
$ python -m venv .venv
$ source .venv/bin/activate
$ pip install ".[torch]"
```

uv を使う場合は、最後の三行の代わりに、クローンで `uv sync --no-dev --extra torch` を実行し、`source .venv/bin/activate` を実行する。

extra には次のものがある。詳しくは[インストール](https://iamtatsuki05.github.io/jabara/docs/ja/getting-started/installation.html)を参照。

- `torch`: PyTorch の状態と `.pt` ファイル
- `hf`: Hugging Face の `Trainer` のアダプタ
- `lightning`: PyTorch Lightning のプラグイン
- `zipnn`: `zipnn/1` コーデック

## クイックスタート

チェックポイントのディレクトリを圧縮し、検証し、復元する。`compress` は、各 `*.safetensors` ファイルと `optimizer.pt` を、検証済みの `.jbr` アーカイブに置き換え、ほかのファイルには触れない。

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

[チュートリアル](https://iamtatsuki05.github.io/jabara/docs/ja/getting-started/tutorial.html)では、この二つを順に説明している。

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

ベースを必要とするコーデックは、テンソルを、以前のアーカイブにある同じテンソルとの差分として保存する。dtype、パラメータ、非可逆なコーデックの誤差の上限は、[コーデックのリファレンス](https://iamtatsuki05.github.io/jabara/docs/ja/reference/codecs.html)にある。

## Jabara を拡張する

拡張点は、どれも抽象基底クラスである。Jabara を拡張するには、そのどれかのサブクラスを作る。ほかのコードを変更する必要はない。以下の各例は完全なスクリプトで、テストがすべて実行する。

- `Codec` は、一つのテンソルの一つのチャンクをバイト列に変換し、元に戻す。例: [examples/extend/custom_codec.py](examples/extend/custom_codec.py)。
- パラメータを検証する `Codec`。例: [examples/extend/codec_with_params.py](examples/extend/codec_with_params.py)。
- `Assigner` は、各テンソルのコーデックを選ぶ。例: [examples/extend/custom_assigner.py](examples/extend/custom_assigner.py)。
- `StateSchema` は、各テンソルのパス（入れ子の状態のどこにあるか）から役割を決める。例: [examples/extend/custom_schema.py](examples/extend/custom_schema.py)。

## ドキュメント

ドキュメントは [iamtatsuki05.github.io/jabara/docs/ja](https://iamtatsuki05.github.io/jabara/docs/ja/) で公開している。Sphinx のサイトで、ページには MyST のディレクティブが使われていて、GitHub では生のテキストとして表示されるので、公開しているサイトで読むこと。

- [インストール](https://iamtatsuki05.github.io/jabara/docs/ja/getting-started/installation.html)と[チュートリアル](https://iamtatsuki05.github.io/jabara/docs/ja/getting-started/tutorial.html)
- [コマンドラインのリファレンス](https://iamtatsuki05.github.io/jabara/docs/ja/reference/cli.html)
- [組み込みコーデック](https://iamtatsuki05.github.io/jabara/docs/ja/reference/codecs.html)
- [アーカイブ形式](https://iamtatsuki05.github.io/jabara/docs/ja/reference/archive-format.html)と [JSON スキーマ](https://iamtatsuki05.github.io/jabara/docs/ja/reference/schemas.html)
- [Python API](https://iamtatsuki05.github.io/jabara/docs/ja/reference/api.html)
- [DESIGN.md](DESIGN.md)（英語）は、データの形とモジュールの境界を定めている。

オフラインで読むときや、ドキュメントの変更を確かめるときは、クローンで `uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html` を実行してビルドし、`docs/_build/html/index.html` を開く。日本語のサイトは、同じフォルダに `uv run --group docs sphinx-build -W --keep-going -b html docs/ja docs/_build/html/ja` でビルドし、`docs/_build/html/ja/index.html` を開く。ソースの構成とテストの方法は、[docs/README.md](docs/README.md)（英語）に書いてある。

Jabara の開発では、クローンで `uv sync` を実行して `dev` グループのロックされた依存関係をインストールし、`uv run tox` でテスト、ruff、mypy を実行する。

## ライセンス

MIT。[LICENSE](LICENSE) を参照。
