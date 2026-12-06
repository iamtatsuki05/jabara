# 統合スクリプト

[English](README.md) / 日本語

各フレームワークの公式サンプルをそのまま複製し、Jabara に必要な行を囲みブロックとして加えたスクリプト群である。チェックポイントを圧縮するために学習スクリプトで書き換える箇所は、このブロックがすべてである。どのスクリプトにも `--jabara` オプションがあり、付けなければ複製元と同じように学習してチェックポイントを保存する。残る違いは各スクリプトの README に記してある。

## スクリプト一覧

| スクリプト | 複製元のファイル | 使うアダプタ |
| --- | --- | --- |
| [`transformers/run_clm.py`](transformers/README_JA.md) | `huggingface/transformers` の `examples/pytorch/language-modeling/run_clm.py`（`v5.19.0`） | `jabara.hf.attach` |
| [`pytorch_imagenet/main.py`](pytorch_imagenet/README_JA.md) | `pytorch/examples` の `imagenet/main.py`（コミット `42068585f7da`） | `jabara.torch.save_state`、`jabara.torch.load_state` |
| [`pytorch_lightning/imagenet.py`](pytorch_lightning/README_JA.md) | `Lightning-AI/pytorch-lightning` の `examples/pytorch/domain_templates/imagenet.py`（`2.6.6`） | `jabara.lightning.JabaraCheckpointIO` |

[`upstream.json`](upstream.json) には、スクリプトごとに複製元のリポジトリ、パス、リリースタグ（タグがないリポジトリでは `null`）、コミット SHA、複製元ファイルの SHA-256 を記録している。複製元のライセンスは [`THIRD_PARTY.md`](THIRD_PARTY.md) にまとめ、全文を各スクリプトのディレクトリに置いた。

## Jabara ブロックの書き方

ブロックは目的を示すコメントで始まり、終了コメントで閉じる。

```python
# >>> jabara: <このブロックがすること>
...
# <<< jabara
```

ブロックの外の行は、改行コードを含めバイト単位で複製元と同一である。複製元の行を置き換えるブロックは、元の行を `# upstream: ` で始まるコメントとして同じインデントで残す。

```python
    # >>> jabara: parse the Jabara options alongside the upstream ones
    # upstream: parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments, JabaraArguments))
    # <<< jabara
```

これらのスクリプトは `ruff format` と mypy の対象外である。`pyproject.toml` は ruff の pycodestyle（E）と Pyflakes（F）のルールだけを適用するため、リポジトリの lint ルールがブロック外の編集を求めることはない。

## 複製元との一致を確かめる

[`check_upstream.py`](check_upstream.py) は、ブロックをすべて取り除いて `# upstream: ` の行を元に戻し、その結果の SHA-256 を `upstream.json` の値と比べる。各ブロックは行番号つきで表示される。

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

この検査が保証するのはブロック外の行が 1 行も変わっていないことであり、ブロック内の動作の正しさまでは検証しない。複数行の文字列リテラル内にある囲み行は、複製元のコードを文字列へ変えてしまうため拒否する。検査はオフラインで動作し、`tests/integrations/test_check_upstream.py` がマニフェストの全スクリプトに対して実行する。

`--fetch` を付けると、記録したコミットの複製元ファイルを取得し、SHA-256 の一致も検査する。あわせて、記録したタグがそのコミットを指すこと、タグが `null` の場合はリポジトリにタグがないことも確認する。食い違いがあれば最初の異なる行を表示する。オフラインではハッシュの不一致だけを報告する。

CI ではジョブが `GITHUB_TOKEN` を環境変数で渡し、チェッカはそれを `api.github.com` と `raw.githubusercontent.com` にだけ送る。ローカル実行のようにトークンがない場合は匿名リクエストになり、API の上限は IP アドレスあたり 1 時間 60 回となる。`GITHUB_TOKEN` に表示不可能な文字や非 ASCII 文字が含まれる場合は、値を表示せずに拒否する。一時的な障害（ネットワーク障害、応答途中の切断、HTTP 5xx）は 2 回まで再試行し、レート制限とその他の 4xx 応答は再試行しない。

終了ステータス 3 と 4 は、比較を完了できなかったことを示す。

| 終了ステータス | 意味 |
|---|---|
| 0 | 全スクリプトが複製元のファイルと一致した。 |
| 1 | スクリプトが複製元のファイルまたはマニフェストと食い違っているか、マニフェスト不正などの捕捉されないエラーが起きた。食い違いのあとに取得が失敗しても終了ステータスは 1 のままである。 |
| 2 | コマンドライン引数が不正である（`argparse`）。 |
| 3 | `--fetch` が複製元から有効な応答を得られなかった。レート制限、3 回試しても続くネットワーク障害・接続切断・HTTP 5xx、想定外の API JSON、その他の 4xx 応答（レート制限以外の 401 や 403 など）、不正な `GITHUB_TOKEN` が該当する。時間を置いて再実行すると通る場合がある。 |
| 4 | 固定した複製元がその場所に存在しない（記録したコミットのファイル、タグ、リポジトリのいずれかに対する HTTP 404 または 410）。再試行せず、食い違いとも扱わない。`upstream.json` のリポジトリ、タグ、パスを確認して更新する。 |

## スクリプトの実行

実行には既定の `dev` グループに加えて `integrations` 依存グループが必要である。

```bash
uv sync --group integrations
```

Jabara あり・なしでの学習と再開のコマンドは、各スクリプトのディレクトリの README に記載している。スクリプトは必ず `uv run python <script>` で起動する。`uv run <script>` を直接実行すると、スクリプトに残っている複製元のインラインスクリプトメタデータ（PEP 723）が読み込まれ、Jabara を含まない別の環境が作られてしまう。
