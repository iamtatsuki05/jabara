% translated-from: blob 983af9d7ad5e
# Jabara

Jabara は、学習チェックポイントに含まれるモデルの重みとオプティマイザ状態を圧縮する。可逆圧縮、以前のチェックポイントとの差分符号化、量子化はどれも一つのコーデックインタフェースを実装しているので、どのコーデックも同じ方法で使い、比較し、追加できる。

Jabara は、保管しておいて後で読み込むチェックポイントに向いている。学習の再開や分析に使うチェックポイント、たとえばシードのスイープのチェックポイントがその例である。モデルの推論配信には向かない。{doc}`explanation/use-cases` では、用途ごとに Jabara が行う処理と所要時間の増加を説明する。

既定では、すべてのテンソルをビット単位で同一に復元し、読み出すたびにチャンクごとの CRC-32 チェックサムを検査する。非可逆なコーデックでアーカイブを書くには `allow_lossy=True` が必要で、アーカイブにはそのコーデックで生じた最大誤差が記録される。

できること:

- **多くのファイル形式を一つのレジストリで圧縮する。** `jabara compress` は safetensors、`torch.save` のファイル、NumPy、GGUF、Keras と HDF5、ONNX、TensorFlow と MindSpore のチェックポイント、Core ML の重みファイル、Flax の msgpack ファイルを読み出す。`torch.save` のファイルでは、pickle を実行せずにオペコードから分解し、テンソル名を PyTorch の制限付き unpickler から取得する。可逆なアーカイブからは、対応するすべてのファイルがバイト単位で同一に復元される。新しい形式は `CheckpointFormat` のサブクラスとテンソルのバイト列を見つけるコードで追加でき、組み込みの形式モジュールはそれぞれ 97 行から 340 行である（{doc}`reference/formats`）。
- **アーカイブをサイズや個数で分割し、結合して戻す。** `--part-size 2GB` や `--parts 4` を指定すると、圧縮時にアーカイブを分割できる。既存のアーカイブを再符号化せずに分割・結合するには `jabara split` と `jabara join` を使う（{doc}`how-to/split-archives`）。
- **学習全体をまとめて圧縮する。** `--recursive` を付けると、学習ディレクトリ配下のチェックポイントディレクトリをすべて処理する。`compress --dry-run` は、ファイルを変更する前に実行予定の処理を一覧表示する（{doc}`how-to/compress-many-runs`）。
- **差分チェックポイントを保存する。** `--delta first` は後続の各チェックポイントを最初のチェックポイントとの差分として符号化する。`--delta previous` は直前のチェックポイントとの差分にするが、容量の削減は数ポイント増える程度で、復元は遅くなる。`--base` にはディレクトリも渡せる。Hugging Face の `Trainer` から直接差分を保存するには `jabara.hf.attach(trainer, delta="first")` を使う（{doc}`how-to/delta-checkpoints`）。
- **設定ファイルからオプションを読み込む。** `--config FILE` で JSON、YAML、TOML の設定ファイルを指定できる。`--show-config` を付けると、コマンドを実行せずに適用される設定を表示する（{doc}`how-to/run-from-a-config-file`）。
- **CLI のヘルプとコーデックを調べる。** `-h` で短いヘルプ、`-H` で完全なヘルプを表示する。`jabara man COMMAND` はマニュアルページを、`jabara codecs --long` は各コーデックと参考文献を表示する（{doc}`reference/cli`）。
- **AI エージェントから Jabara を使う。** リポジトリには Claude Code、Codex CLI、GitHub Copilot CLI、Cursor、Gemini CLI 向けのエージェントスキル、`AGENTS.md`、CLI の契約テストが含まれる（{doc}`how-to/use-from-an-agent`）。

Jabara は `jabara` コマンド、Python、Hugging Face の `Trainer` と PyTorch Lightning のアダプタから使える。

[ライブデモ](https://jabara.iamtatsuki05.com/demo/)はブラウザ内で Jabara を動かし、[結果ビューア](https://jabara.iamtatsuki05.com/results/)はベンチマークの測定結果を示す。YouTube の 2 分の[デモ動画](https://www.youtube.com/watch?v=McntTeEFmKM)（英語）では、この二つと `jabara` コマンドを見られる。

このサイトのページは、英語版のドキュメントのページと一つずつ対応する。コマンドラインのヘルプ、コーデックの表、JSON スキーマ、API リファレンスの docstring はコードから生成するため英語のままであり、日本語のページはそれを取り込んで前後の説明だけを訳している。コードブロック、コマンド、実行結果、コード中のコメントも英語版と同じである。各ページのサイドバーから英語版の同じページへ移れる。

検索は入力した語を単語に分けないため、複合語は「オプティマイザ 状態」のように単語ごとにスペースで区切って検索する。短い語で検索する場合は、「量子化」の代わりに「量子」と入力する。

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
how-to/restore-many-files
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
