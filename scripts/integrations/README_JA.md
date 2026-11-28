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

これらのスクリプトは `ruff format` の対象から外してある。複製元のコードが違反する lint ルールは、`pyproject.toml` でスクリプト名を指定して無効にした。mypy の対象からも外している。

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

この確認で保証されるのは、ブロックの外の行が一行も変わっていないことであり、ブロックの中身の妥当性は対象外である。確認はネットワークなしで動き、`tests/integrations/test_check_upstream.py` がマニフェストの全スクリプトに対して実行する。`--fetch` を付けると、記録したコミットの複製元ファイルを取得し、記録した SHA-256 と一致するか、タグのあるエントリではタグが記録したコミットを指しているかも確かめる。スクリプトが複製元と食い違えば、最初に違う行を表示する。ネットワークなしの場合、食い違いはハッシュの不一致としてだけ報告される。終了コードは、全スクリプトが一致すれば 0、複製元との食い違いがあれば 1、`--fetch` が GitHub に接続できなければ(レート制限やネットワーク障害)3 である。3 のときは比較が行われておらず、メッセージにもそう表示される。CI ではジョブの `GITHUB_TOKEN` を環境変数として渡し、確認スクリプトはそれを `api.github.com` と `raw.githubusercontent.com` にだけ送る。トークンがない場合(ローカルなど)は匿名のリクエストになり、API は IP アドレスあたり 1 時間 60 回までに制限される。一時的な障害は 2 回まで再試行し、レート制限は再試行しない。

## スクリプトの実行

実行には、既定の `dev` グループに加えて `integrations` 依存グループが要る。

```bash
uv sync --group integrations
```

Jabara あり、なし、再開の各コマンドは、スクリプトごとのディレクトリの README に書いてある。スクリプトは `uv run <script>` ではなく `uv run python <script>` で起動する。スクリプトには複製元のインラインスクリプトメタデータ（PEP 723）が残っているため、`uv run <script>` はそのメタデータから Jabara を含まない別の環境を作ってしまう。
