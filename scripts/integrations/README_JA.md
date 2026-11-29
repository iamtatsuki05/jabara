# 統合スクリプト

[English](README.md) / 日本語

このディレクトリのスクリプトは、各フレームワークの公式サンプルをそのまま複製し、Jabara に必要な行だけを囲みのブロックとして加えたものである。ブロックを読めば、学習スクリプトのチェックポイントを Jabara で圧縮するために書き換える箇所がすべてわかる。

## スクリプト一覧

| スクリプト | 複製元のファイル | 使うアダプタ |
| --- | --- | --- |
| [`transformers/run_clm.py`](transformers/README_JA.md) | `huggingface/transformers` の `examples/pytorch/language-modeling/run_clm.py`（`v5.19.0`） | `jabara.hf.attach` |
| [`pytorch_imagenet/main.py`](pytorch_imagenet/README_JA.md) | `pytorch/examples` の `imagenet/main.py`（コミット `42068585f7da`） | `jabara.torch.save_state`、`jabara.torch.load_state` |
| [`pytorch_lightning/imagenet.py`](pytorch_lightning/README_JA.md) | `Lightning-AI/pytorch-lightning` の `examples/pytorch/domain_templates/imagenet.py`（`2.6.6`） | `jabara.lightning.JabaraCheckpointIO` |

[`upstream.json`](upstream.json) には、スクリプトごとに複製元のリポジトリ、パス、リリースタグ（リポジトリにあれば）、コミット SHA、複製元ファイルの SHA-256 を記録してある。複製元のライセンスは [`THIRD_PARTY.md`](THIRD_PARTY.md) にまとめ、ライセンスの全文は各スクリプトのディレクトリに置いた。

## Jabara ブロックの書き方

ブロックは、何をするかを書いたコメントで始まり、閉じのコメントで終わる。

```python
# >>> jabara: <このブロックがすること>
...
# <<< jabara
```

ブロックの外の行は、改行コードも含めて 1 バイトも変えずに複製元のままにする。複製元の行を置き換えるときは、元の行を `# upstream: ` で始まるコメントとしてブロック内に残す。コメントのインデントは置き換えた行に揃える。

```python
    # >>> jabara: parse the Jabara options alongside the upstream ones
    # upstream: parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, JabaraArguments))
    # <<< jabara
```

これらのスクリプトは `ruff format` の対象から外してある。`pyproject.toml` ではスクリプト名を指定し、ruff の pycodestyle（E）と Pyflakes（F）のルールだけを適用する。リポジトリのほかの部分で採用したルールが、ブロックの外の編集を求めることはない。mypy の対象からも外している。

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
  line 57: import the checkpoint IO plugin that writes and reads Jabara archives
  line 183: define --jabara, put the Jabara checkpoint IO in the Trainer, and let ckpt_path name an archive
  line 203: run the CLI that understands --jabara
```

この確認で保証されるのは、ブロックの外の行が一行も変わっていないことであり、ブロックの中身の妥当性は対象外である。確認はネットワークなしで動き、`tests/integrations/test_check_upstream.py` がマニフェストの全スクリプトに対して実行する。`--fetch` を付けると、記録したコミットの複製元ファイルを取得し、記録した SHA-256 と一致するか、タグのあるエントリではタグが記録したコミットを指しているかも確かめる。スクリプトが複製元と食い違えば、最初に違う行を表示する。ネットワークなしの場合、食い違いはハッシュの不一致としてだけ報告される。終了コードは何が起きたかを表し、3 と 4 はどちらも比較が行われていないことを示す(下の表)。CI ではジョブの `GITHUB_TOKEN` を環境変数として渡し、確認スクリプトはそれを `api.github.com` と `raw.githubusercontent.com` にだけ送る。トークンがない場合(ローカルなど)は匿名のリクエストになり、API は IP アドレスあたり 1 時間 60 回までに制限される。一時的な障害(ネットワーク障害、応答の途中で切れる接続、HTTP 5xx)は 2 回まで再試行する。レート制限と、それ以外の 4xx の応答は再試行しない。`GITHUB_TOKEN` が表示可能な ASCII 文字でないときは、値を表示せずに拒否する。

| 終了コード | 意味 |
|---|---|
| 0 | 全スクリプトが複製元のファイルと一致した。 |
| 1 | スクリプトが複製元のファイルまたはマニフェストと食い違っている。マニフェストが不正な場合など、捕捉されなかったエラーも 1 になる。あるスクリプトが食い違っていれば、後続の取得失敗があっても 1 のままである。 |
| 2 | コマンドラインの指定が不正(argparse)。 |
| 3 | `--fetch` が複製元から応答を得られず、比較が行われていない。レート制限、3 回試しても続くネットワーク障害・接続の切断・HTTP 5xx、チェッカーが想定する JSON ではない API の応答、それ以外の 4xx の応答(レート制限ではない 401 や 403 など)、不正な `GITHUB_TOKEN` が該当する。時間を置いて再実行すれば通る場合がある。 |
| 4 | 固定した複製元がその場所に存在しない。記録したコミットのファイル、タグ、リポジトリのいずれかに対する HTTP 404 または 410。再試行せず、食い違いとも扱わない。`upstream.json` のリポジトリ、タグ、パスを確認して更新する。 |

## スクリプトの実行

実行には、既定の `dev` グループに加えて `integrations` 依存グループが要る。

```bash
uv sync --group integrations
```

Jabara あり、なし、再開の各コマンドは、スクリプトごとのディレクトリの README に書いてある。スクリプトは `uv run <script>` ではなく `uv run python <script>` で起動する。スクリプトには複製元のインラインスクリプトメタデータ（PEP 723）が残っているため、`uv run <script>` はそのメタデータから Jabara を含まない別の環境を作ってしまう。
