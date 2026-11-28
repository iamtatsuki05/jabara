% translated-from: blob d1ced758a7be
# Jabara

Jabara は、学習のチェックポイントに含まれるモデルの重みとオプティマイザ状態を圧縮する。可逆符号化器、以前のチェックポイントとの差分、量子化はどれも一つのコーデックインタフェースを実装しているので、同じ方法で使い、比較し、自作のものを追加できる。

既定では、すべてのテンソルをビット単位で同一に復元し、読み出すたびにチャンクごとの CRC-32 を検査する。非可逆コーデックでアーカイブを書くには `allow_lossy=True` が必要で、アーカイブにはそのコーデックが生じさせた最大の誤差が記録される。

Jabara は `jabara` コマンド、Python、Hugging Face の `Trainer` と PyTorch Lightning のアダプタから使える。

このサイトは英語版のドキュメントと同じ構成で、ページごとに対応する。リファレンスのうち、コマンドラインのヘルプ、コーデックの表、JSON スキーマ、API リファレンスの docstring はコードから生成するので、英語のままである。日本語のページには同じ内容を取り込み、その前後の説明だけを訳している。コードブロック、コマンド、実行結果、コード中のコメントも英語版と同一である。各ページのサイドバーから、英語版の同じページに移れる。

検索は、入力した語を単語に分けないので、複合語は単語ごとにスペースで区切るか（「オプティマイザ 状態」）、短い語で（「量子化」ではなく「量子」）検索する。

```{toctree}
:maxdepth: 2
:caption: はじめに

getting-started/installation
getting-started/tutorial
```

```{toctree}
:maxdepth: 2
:caption: ハウツーガイド

how-to/hugging-face-trainer
how-to/pytorch-lightning
how-to/pytorch-loop
how-to/choose-codecs
how-to/delta-checkpoints
how-to/lossy
how-to/export-weights
how-to/compare-codecs
how-to/extend
```

```{toctree}
:maxdepth: 2
:caption: 解説

explanation/tensor-roles
explanation/lossless-by-default
explanation/synchronous-save
explanation/scope
```

```{toctree}
:maxdepth: 2
:caption: リファレンス

reference/cli
reference/codecs
reference/archive-format
reference/schemas
reference/api
```
