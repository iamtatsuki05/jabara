# 統合スクリプト

[English](README.md) / 日本語

ここにあるのは、各フレームワークの公式サンプルをそのまま複製し、Jabara に必要な行を囲みのブロックで加えたスクリプトである。チェックポイントを圧縮するために学習スクリプトで書き換える箇所は、このブロックがすべてである。どのスクリプトも `--jabara` オプションを持ち、付けなければ複製元と同じように学習してチェックポイントを保存する。残る違いは各スクリプトの README にある。

## スクリプト一覧

| スクリプト | 複製元のファイル | 使うアダプタ |
| --- | --- | --- |
| [`transformers/run_clm.py`](transformers/README_JA.md) | `huggingface/transformers` の `examples/pytorch/language-modeling/run_clm.py`（`v5.19.0`） | `jabara.hf.attach` |
| [`pytorch_imagenet/main.py`](pytorch_imagenet/README_JA.md) | `pytorch/examples` の `imagenet/main.py`（コミット `42068585f7da`） | `jabara.torch.save_state`、`jabara.torch.load_state` |
| [`pytorch_lightning/imagenet.py`](pytorch_lightning/README_JA.md) | `Lightning-AI/pytorch-lightning` の `examples/pytorch/domain_templates/imagenet.py`（`2.6.6`） | `jabara.lightning.JabaraCheckpointIO` |

[`upstream.json`](upstream.json) には、スクリプトごとに複製元のリポジトリ、パス、リリースタグ（リポジトリにタグがなければ `null`）、コミット SHA、複製元ファイルの SHA-256 を記録してある。複製元のライセンスは [`THIRD_PARTY.md`](THIRD_PARTY.md) にまとめ、全文は各スクリプトのディレクトリに置いた。

## Jabara ブロックの書き方

ブロックは何をするかを書いたコメントで始まり、終わりを示すコメントで終わる。

```python
# >>> jabara: <このブロックがすること>
...
# <<< jabara
```

ブロックの外の行は改行コードも含めてバイト単位で複製元と同一である。複製元の行を置き換えるブロックは、元の行を `# upstream: ` で始まるコメントとして、置き換えた行と同じインデントで残す。

```python
    # >>> jabara: parse the Jabara options alongside the upstream ones
    # upstream: parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, JabaraArguments))
    # <<< jabara
```

これらのスクリプトは `ruff format` と mypy の対象外である。`pyproject.toml` は ruff の pycodestyle（E）と Pyflakes（F）のルールだけを適用するので、リポジトリのルールがブロックの外の編集を求めることはない。

## 複製元との一致を確かめる

[`check_upstream.py`](check_upstream.py) は、ブロックをすべて取り除いて `# upstream: ` の行を元に戻し、その結果の SHA-256 を `upstream.json` の値と比べる。ブロックは行番号つきで表示される。

```bash
uv run python scripts/integrations/check_upstream.py
```

```text
ok transformers/run_clm.py: huggingface/transformers@v5.19.0:examples/pytorch/language-modeling/run_clm.py plus 8 jabara blocks
  line 15: state that this copy is modified, as Apache License 2.0 section 4(b) requires
  line 70: import the Hugging Face Trainer adapter
  line 247: define the --jabara and --jabara_threads options
  line 307: parse the Jabara options alongside the upstream ones
  line 314: receive the Jabara options from a JSON file
  line 319: receive the Jabara options from the command line
  line 323: refuse unsupported options before the Trainer creates a Hub repository
  line 680: compress the checkpoints this Trainer saves, and restore them on resume
ok pytorch_imagenet/main.py: pytorch/examples@42068585f7da:imagenet/main.py plus 6 jabara blocks
  line 1: keep the upstream copyright notice, which BSD-3-Clause requires of a source redistribution
  line 27: import Jabara's torch layer, and give the model weights of a checkpoint the role "weight"
  line 95: define the --jabara option, which save_checkpoint reads through use_jabara
  line 126: refuse distributed training before anything is trained, and tell save_checkpoint that --jabara is on
  line 238: read a Jabara archive with load_state, mapped to the device torch.load maps to below
  line 461: write the checkpoint with save_state in place of torch.save, and copy that archive as the best model
ok pytorch_lightning/imagenet.py: Lightning-AI/pytorch-lightning@2.6.6:examples/pytorch/domain_templates/imagenet.py plus 4 jabara blocks
  line 14: state that this copy is modified, as Apache License 2.0 section 4(b) requires
  line 57: import the checkpoint IO plugin that writes and reads Jabara archives, and the reader of one, and the base class of checkpoint IO plugins
  line 186: define --jabara, put the Jabara checkpoint IO in the Trainer, and let ckpt_path name an archive
  line 235: run the CLI that understands --jabara
```

この確認が保証するのは、ブロックの外の行が 1 行も変わっていないことだけで、ブロックの中身の正しさではない。複数行の文字列リテラル内にある囲みの行は、複製元の行を文字列に変えてしまうので拒否する。確認はネットワークなしで動き、`tests/integrations/test_check_upstream.py` がマニフェストの全スクリプトに対して実行する。

`--fetch` を付けると、記録したコミットの複製元ファイルを取得し、SHA-256 が記録と一致するかも確かめる。さらに、記録したタグがそのコミットを指すこと、タグが `null` ならリポジトリにタグがないことを確かめる。食い違えば最初に違う行を表示する。ネットワークなしではハッシュの不一致だけを報告する。

CI ではジョブが `GITHUB_TOKEN` を環境変数で渡し、確認スクリプトはそれを `api.github.com` と `raw.githubusercontent.com` にだけ送る。ローカルのようにトークンがなければ匿名のリクエストになり、API は IP アドレスあたり 1 時間 60 回までになる。`GITHUB_TOKEN` が表示可能な ASCII 文字でなければ、値を表示せずに拒否する。一時的な障害（ネットワーク障害、応答の途中で切れる接続、HTTP 5xx）は 2 回まで再試行し、レート制限とそれ以外の 4xx の応答は再試行しない。

終了ステータス 3 と 4 は、比較が行われていないことを示す。

| 終了ステータス | 意味 |
|---|---|
| 0 | 全スクリプトが複製元のファイルと一致した。 |
| 1 | スクリプトが複製元のファイルまたはマニフェストと食い違っている。または、マニフェストが不正な場合など、捕捉されなかったエラーが起きた。食い違いのあとに取得が失敗しても 1 のままである。 |
| 2 | コマンドラインの指定が不正（argparse）。 |
| 3 | `--fetch` が複製元から応答を得られなかった。レート制限、3 回試しても続くネットワーク障害・接続の切断・HTTP 5xx、想定した JSON ではない API の応答、それ以外の 4xx の応答（レート制限ではない 401 や 403 など）、不正な `GITHUB_TOKEN` が該当する。時間を置いて再実行すれば通る場合がある。 |
| 4 | 固定した複製元がその場所に存在しない。記録したコミットのファイル、タグ、リポジトリのいずれかに対する HTTP 404 または 410 である。再試行せず、食い違いとも扱わない。`upstream.json` のリポジトリ、タグ、パスを確認して更新する。 |

## スクリプトの実行

実行には既定の `dev` グループに加えて `integrations` 依存グループが要る。

```bash
uv sync --group integrations
```

Jabara あり、なし、再開のコマンドは各スクリプトのディレクトリの README にある。スクリプトは `uv run <script>` ではなく `uv run python <script>` で起動する。`uv run <script>` は、スクリプトに残る複製元のインラインスクリプトメタデータ（PEP 723）から、Jabara を含まない別の環境を作るからである。
