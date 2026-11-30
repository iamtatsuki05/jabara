# スクリプト

[English](README.md) / 日本語

論文の実験を実行するスクリプト群である。各スクリプトは [Fire](https://github.com/google/python-fire) のエントリポイントで、
JSON の設定を一つ pydantic のモデルとして読み込み、`src/jabara_experiments/` の関数を一つ呼ぶ。処理とそのテストはこのパッケージにある。
このパッケージは `jabara` の wheel に含まれない。依存パッケージは `experiments` 依存グループにあり、`uv sync` が既定でインストールする。

## 実行方法

リポジトリのルートで次のように実行する。

```bash
uv run python scripts/<pipeline>/<stage>/<script>.py config/<pipeline>/<stage>/<script>/<variant>.json
```

設定のフィールドを置き換えるには、設定ファイルのパスの後に `--<field>=<value>` を付ける（例: `--device=cpu`）。
結果ファイルには置き換えを反映した設定と git のコミットが記録されるので、そこから実行を再現できる。

各スクリプトは JSON の結果ファイルを一つ書く。結果ファイルは pydantic のモデルで、読むときに検証される。
中身は設定、実行環境（パッケージのバージョン、CPU、デバイス、git のコミットとソースがそこから変わっていたか、シード、ロードアベレージ、コードのハッシュ）、
設定と実行環境と入力から求めた `run_key` である。

- 同じ `run_key` の実行は、ファイルを見つけて何もせずに終わる。
- 設定、実行環境、入力のいずれかが違う実行は、ファイルを消してから再実行し、新しいファイルを書く。そのため、途中で止まった実行が古い結果を残すことはない。
- 検証に通らない結果ファイルがあると、そのファイルを消さずにエラーで止まる。

出力は git が無視する `data/outputs/` の下に置く。測定した結果は `web/scripts/publish_report.py` がサイトにコピーする。[web/README.md](../web/README.md)（英語）を参照。

## パイプライン

| ディレクトリ | 内容 |
|---|---|
| [`llm/`](llm/README_JA.md) | 因果言語モデルを AdamW または Muon でファインチューニングし、そのチェックポイントで全コーデックを比較し、Jabara のアーカイブから学習を再開し、`Trainer` の保存と読み込みの時間を Jabara 付きで測り、それらの結果と画像分類の比較から論文のすべての数値を書く |
| [`vision/`](vision/README_JA.md) | `resnet18` を CIFAR-10 で SGD とモーメンタムにより学習し、そのチェックポイントで `llm/` の比較段階を使って全コーデックを比較する |
