# Hugging Face Trainer による因果言語モデルの学習

[English](README.md) / 日本語

[`run_clm.py`](run_clm.py) は、Hugging Face の因果言語モデル学習の公式サンプルに、Jabara を[囲みのブロック](../README_JA.md)で加えたものである。`--jabara` を付けると、`Trainer` が保存するチェックポイントはすべて圧縮され、再開時には圧縮したチェックポイントを読み込む。

## 複製元

- リポジトリ: [huggingface/transformers](https://github.com/huggingface/transformers)
- パス: `examples/pytorch/language-modeling/run_clm.py`
- タグ: `v5.19.0`
- コミット: [`c4c4605f961877852b89b97478536bb3a26b6fd1`](https://github.com/huggingface/transformers/blob/c4c4605f961877852b89b97478536bb3a26b6fd1/examples/pytorch/language-modeling/run_clm.py)
- 複製元ファイルの SHA-256: `51c31563702ccf37c5e2924737725b872c5424cf66140c1c6a5193619ebd843f`
- ライセンス: Apache License 2.0。全文は [`LICENSE`](LICENSE) にある。複製元のライセンスヘッダはファイルの先頭に残してある。[`../THIRD_PARTY.md`](../THIRD_PARTY.md) も参照。

このファイルを含む transformers のリリースは `v5.19.0` が最後である。複製元は [huggingface/transformers#49357](https://github.com/huggingface/transformers/pull/49357) で `examples/pytorch/` を削除したため、`uv.lock` が固定するリリース（Python 3.11 以降は 5.24.1、Python 3.10 は 5.20.2）には含まれていない。スクリプトはサポート範囲で最新の Python と 5.24.1 の組み合わせを対象とし、テストでは Python 3.10 と 5.20.2 の組み合わせでも実行している。スクリプトの `check_min_version("4.57.0.dev0")` はどちらでも通る。

## Jabara ブロック

1. 15 行目: Apache License 2.0 の第 4 条 (b) に従い、このファイルが改変版であることを示す注記。
2. 70 行目: `import jabara.hf`。
3. 247 行目: データクラス `JabaraArguments`。`--jabara` で圧縮を有効にし、`--jabara_threads` で圧縮と復元に使うスレッド数を指定する（既定値は `min(8, CPU count)`）。
4. 307 行目: 引数パーサに 4 番目のデータクラスとして `JabaraArguments` を渡す。
5. 314 行目と 319 行目: JSON ファイルから読む分岐とコマンドラインから読む分岐の両方で、4 番目の戻り値 `jabara_args` を受け取る。
6. 323 行目: `--jabara` のとき、`jabara.hf.check_arguments` が、解析済みの引数から未対応の指定を拒否する。対象は 1 未満の `--jabara_threads`、`--hub_strategy checkpoint` または `all_checkpoints` での `--push_to_hub`、分散データ並列以外での複数プロセス、複数プロセスでの `--save_on_each_node` である。`Trainer(...)` は Hub リポジトリを作るので、この確認は `Trainer` を作る前に行う。`attach` も同じ確認を行う。
7. 680 行目: `--jabara` のとき、`Trainer` を作った後、学習を始める前に `jabara.hf.attach(trainer, threads=jabara_args.jabara_threads)` を呼ぶ。

ブロック 4 と 5 のあとも `training_args` は素の `TrainingArguments` のままなので、`training_args.bin` はこのスクリプトがなくても読み込める。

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

Jabara ありの学習を再開するには、`--resume_from_checkpoint` を加える。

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

`--jabara` を付けると、各 `checkpoint-<step>/` のファイルのうち二つがアーカイブになる。

| `--jabara` なし | `--jabara` あり |
| --- | --- |
| `model.safetensors` | `model.safetensors.jbr` |
| `optimizer.pt` | `optimizer.pt.jbr` |

ほかのチェックポイントのファイル（`config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、`trainer_state.json`、`scheduler.pt`、`rng_state.pth`、`training_args.bin`）は、どちらの実行でも同じである。

出力ディレクトリ直下の最終モデル `model.safetensors` はどちらの実行でも圧縮されない。`trainer.save_model()` はチェックポイントの保存ではないからである。
