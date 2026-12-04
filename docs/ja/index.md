% translated-from: blob 87452a09f69a
# Jabara

Jabara は、学習のチェックポイントに含まれるモデルの重みとオプティマイザ状態を圧縮する。可逆圧縮、以前のチェックポイントとの差分、量子化はどれも一つのコーデックインタフェースを実装しているので、どのコーデックも同じ方法で使い、比較し、追加できる。

Jabara は、残しておいて後で読み込むチェックポイント、つまり学習の再開や分析に使うチェックポイントを対象にする。シードのスイープのチェックポイントがその例である。モデルを配信するための形式ではない。{doc}`explanation/use-cases` では、用途ごとに Jabara が何をし、何が遅くなるかを説明する。

既定では、すべてのテンソルをビット単位で同一に復元し、読み出すたびにチャンクごとの CRC-32 を検査する。非可逆なコーデックでアーカイブを書くには `allow_lossy=True` が必要で、アーカイブには、そのコーデックで生じた最大の誤差が記録される。

できること:

- **多くのファイル形式を一つのレジストリで扱う。** `jabara compress` は safetensors、`torch.save` のファイル（pickle を実行せずにオペコードから分解し、テンソルの名前は PyTorch の制限付き unpickler から得る）、NumPy、GGUF、Keras と HDF5、ONNX、TensorFlow と MindSpore のチェックポイント、Core ML の重みのファイル、Flax の msgpack ファイルを読み、可逆なアーカイブからは各ファイルがバイト単位で同一に復元される。新しい形式は、`CheckpointFormat` のサブクラスと、ファイルの中でテンソルのバイト列を見つけるコードで足せる。組み込みの形式のモジュールは、それぞれ 97 行から 340 行である（{doc}`reference/formats`）。
- **アーカイブをサイズや個数で分割し、結合して戻す。** `--part-size 2GB` か `--parts 4` で各アーカイブを分割でき、`jabara split` と `jabara join` は、すでにあるアーカイブを符号化し直さずに分割し、結合する（{doc}`how-to/split-archives`）。
- **学習全体を一度に扱う。** `--recursive` は学習の下にあるチェックポイントのディレクトリをすべて対象にし、`compress --dry-run` は、何も変更する前に実行内容を一覧にする（{doc}`how-to/compress-many-runs`）。
- **差分で保存する。** `--delta first` は後続の各チェックポイントを最初のものとの差分に、`--delta previous` は直前のものとの差分にする。後者は縮む量が数ポイント増える程度で、復元は遅くなる。`--base` にはディレクトリも渡せ、`jabara.hf.attach(trainer, delta="first")` は `Trainer` から差分を保存する（{doc}`how-to/delta-checkpoints`）。
- **オプションをファイルから読む。** `--config FILE` は JSON、YAML、TOML を受け取り、`--show-config` はコマンドを実行せずに設定を表示する（{doc}`how-to/run-from-a-config-file`）。
- **コマンドの使い方をコマンドで調べる。** `-h` と `-H` は短いヘルプと完全なヘルプを表示し、`jabara man COMMAND` はマニュアルページを、`jabara codecs --long` は各コーデックとその土台になった文献を表示する（{doc}`reference/cli`）。
- **エージェントに任せる。** リポジトリには、Claude Code、Codex CLI、GitHub Copilot CLI、Cursor、Gemini CLI 向けのエージェントスキルと `AGENTS.md`、コマンドの契約のテストがある（{doc}`how-to/use-from-an-agent`）。

Jabara は `jabara` コマンド、Python、Hugging Face の `Trainer` と PyTorch Lightning のアダプタから使える。

[ライブデモ](https://jabara.iamtatsuki05.com/demo/)はブラウザ内でライブラリを動かし、[結果ビューア](https://jabara.iamtatsuki05.com/results/)は測定結果を示す。YouTube の 2 分の[デモ動画](https://www.youtube.com/watch?v=McntTeEFmKM)（英語）では、この二つと `jabara` コマンドを順に見られる。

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
