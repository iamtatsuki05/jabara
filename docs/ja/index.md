% translated-from: blob f5ad81499866
# Jabara

Jabara は、学習のチェックポイントに含まれるモデルの重みとオプティマイザ状態を圧縮する。可逆圧縮、以前のチェックポイントとの差分、量子化はどれも一つのコーデックインタフェースを実装しているので、どのコーデックも同じ方法で使い、比較し、追加できる。

Jabara は、残しておいて後で読み込むチェックポイント、つまり学習の再開や分析に使うチェックポイントを対象にする。シードのスイープのチェックポイントがその例である。モデルを配信するための形式ではない。{doc}`explanation/use-cases` では、用途ごとに Jabara が何をし、何が遅くなるかを説明する。

既定では、すべてのテンソルをビット単位で同一に復元し、読み出すたびにチャンクごとの CRC-32 を検査する。非可逆なコーデックでアーカイブを書くには `allow_lossy=True` が必要で、アーカイブには、そのコーデックで生じた最大の誤差が記録される。

Jabara は `jabara` コマンド、Python、Hugging Face の `Trainer` と PyTorch Lightning のアダプタから使える。

このサイトのページは、英語版のドキュメントのページと一つずつ対応する。コマンドラインのヘルプ、コーデックの表、JSON スキーマ、API リファレンスの docstring はコードから生成するので英語のままであり、日本語のページはそれを取り込んで、前後の説明だけを訳している。コードブロック、コマンド、実行結果、コード中のコメントも英語版と同じである。各ページのサイドバーから、英語版の同じページに移れる。

検索は入力した語を単語に分けないので、複合語は単語ごとにスペースで区切るか（「オプティマイザ 状態」）、短い語で（「量子化」ではなく「量子」）検索する。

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
how-to/compress-many-runs
how-to/choose-codecs
how-to/delta-checkpoints
how-to/lossy
how-to/export-weights
how-to/split-archives
how-to/run-from-a-config-file
how-to/compare-codecs
how-to/use-from-an-agent
how-to/extend
```

```{toctree}
:maxdepth: 2
:caption: 解説

explanation/use-cases
explanation/archivers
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
reference/formats
reference/archive-format
reference/schemas
reference/api
```
