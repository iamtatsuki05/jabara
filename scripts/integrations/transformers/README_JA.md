# Hugging Face Trainer による因果言語モデルの学習

[English](README.md) / 日本語

[`run_clm.py`](run_clm.py) は、Hugging Face の因果言語モデル学習の公式サンプルに、Jabara を囲みブロックで加えたものである。`--jabara` を付けると、`Trainer` が保存するチェックポイントはすべて圧縮され、再開時には圧縮したチェックポイントから読み込む。`--jabara` を付けなければ、複製元と同じように動く。

## 複製元

- リポジトリ: [huggingface/transformers](https://github.com/huggingface/transformers)
- パス: `examples/pytorch/language-modeling/run_clm.py`
- タグ: `v5.19.0`
- コミット: [`c4c4605f961877852b89b97478536bb3a26b6fd1`](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/examples/pytorch/language-modeling/run_clm.py)
- 複製元ファイルの SHA-256: `51c31563702ccf37c5e2924737725b872c5424cf66140c1c6a5193619ebd843f`
- ライセンス: Apache License 2.0。複製元のライセンスヘッダはファイル先頭にそのまま残してある。[`../THIRD_PARTY.md`](../THIRD_PARTY.md) も参照。

このファイルを含む transformers のリリースは `v5.19.0` が最後である。複製元は [huggingface/transformers#49357](https://github.com/huggingface/transformers/pull/49357) で `examples/pytorch/` を削除したため、`uv.lock` が固定するリリース（Python 3.11 以降は 5.24.1、Python 3.10 は 5.20.2）には含まれていない。スクリプトは既定のインタプリタを対象とし、テストは両方のインタプリタで実行している。スクリプト自身のバージョン確認 `check_min_version("4.57.0.dev0")` は、固定された両リリースで通る。

## Jabara ブロック

1. 15 行目: Apache License 2.0 の第 4 条 (b) に従い、このファイルが改変版であることを示す注記。
2. 70 行目: `import jabara.hf`。
3. 247 行目: `TrainingArguments` のサブクラス `JabaraTrainingArguments` を定義し、オプションを二つ加える。`--jabara` で圧縮を有効にし、`--jabara_threads` で圧縮と復元に使うスレッド数を指定する（既定値は `min(8, CPU 数)`）。
4. 303 行目: 引数パーサに `TrainingArguments` の代わりに `JabaraTrainingArguments` を渡す。ブロックが置き換える複製元の行はここだけである。
5. 666 行目: `--jabara` が指定されていれば、`Trainer` を作った後、学習を始める前に `jabara.hf.attach(trainer, threads=training_args.jabara_threads)` を呼ぶ。

`uv run python scripts/integrations/check_upstream.py` を実行すると、同じ一覧がファイルから表示される。

## 実行方法

`uv sync --group integrations` を済ませてから、リポジトリのルートで実行する。以下のコマンドは `HuggingFaceTB/SmolLM2-135M` を WikiText-2 で 20 ステップ学習し、10 ステップごとにチェックポイントを保存する。デバイスは `Trainer` が選ぶ。

Jabara なし:

```bash
uv run python scripts/integrations/transformers/run_clm.py \
	--model_name_or_path HuggingFaceTB/SmolLM2-135M \
	--dataset_name Salesforce/wikitext --dataset_config_name wikitext-2-raw-v1 \
	--do_train --block_size 512 --per_device_train_batch_size 4 \
	--max_steps 20 --save_steps 10 --logging_steps 5 --report_to none \
	--output_dir data/outputs/integrations/transformers/run_clm-plain
```

Jabara あり（`--jabara` を加え、必要なら `--jabara_threads` も指定する）:

```bash
uv run python scripts/integrations/transformers/run_clm.py \
	--model_name_or_path HuggingFaceTB/SmolLM2-135M \
	--dataset_name Salesforce/wikitext --dataset_config_name wikitext-2-raw-v1 \
	--do_train --block_size 512 --per_device_train_batch_size 4 \
	--max_steps 20 --save_steps 10 --logging_steps 5 --report_to none \
	--output_dir data/outputs/integrations/transformers/run_clm-jabara \
	--jabara
```

Jabara ありの学習をチェックポイントから再開するには、同じコマンドに `--resume_from_checkpoint` を加える。

```bash
uv run python scripts/integrations/transformers/run_clm.py \
	--model_name_or_path HuggingFaceTB/SmolLM2-135M \
	--dataset_name Salesforce/wikitext --dataset_config_name wikitext-2-raw-v1 \
	--do_train --block_size 512 --per_device_train_batch_size 4 \
	--max_steps 20 --save_steps 10 --logging_steps 5 --report_to none \
	--output_dir data/outputs/integrations/transformers/run_clm-jabara \
	--jabara \
	--resume_from_checkpoint data/outputs/integrations/transformers/run_clm-jabara/checkpoint-10
```

圧縮したチェックポイントから再開するときは、必ず `--jabara` を付ける。付けないと、`Trainer` はチェックポイント内に `model.safetensors` を見つけられず、`ValueError: Can't find a valid checkpoint at ...` で止まる。

## 出力ディレクトリ

各 `checkpoint-<step>/` には `Trainer` が書き出すファイルが入る。`--jabara` を付けると、そのうち二つがアーカイブに置き換わる。

| `--jabara` なし | `--jabara` あり |
| --- | --- |
| `model.safetensors` | `model.safetensors.jbr` |
| `optimizer.pt` | `optimizer.pt.jbr` |

ほかのファイル（`config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、`trainer_state.json`、`scheduler.pt`、`rng_state.pth`、`training_args.bin`）は、どちらの実行でも同じである。

出力ディレクトリの直下には、最終モデルが `model.safetensors` として置かれる。`trainer.save_model()` はチェックポイントの保存ではないので、どちらの実行でも圧縮されない。同じ場所に、設定とトークナイザのファイル、`train_results.json`、`all_results.json`、`trainer_state.json`、`training_args.bin`、モデルカードの `README.md` も書き出される。
