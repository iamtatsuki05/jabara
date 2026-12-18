% translated-from: blob 8f695b3136df
# Jabara

Jabara は学習中に保存したモデルの重みとオプティマイザ状態を圧縮する。既定の設定では、元のファイルをバイト単位で同一に復元できる。読み出す際には、チャンクごとに CRC-32 チェックサムを検査する。

## まず試す

[ブラウザでデモを試す](https://jabara.iamtatsuki05.com/demo/) · [2 分の動画で操作を見る](https://www.youtube.com/watch?v=McntTeEFmKM)（英語）

手元で試すには、まず [Jabara をインストールする](getting-started/installation.md)。[チュートリアル](getting-started/tutorial.md)では、サンプルのチェックポイントを圧縮し、検証してから復元する。

## チェックポイントを扱う

- **学習中の保存と再開**　[Hugging Face Trainer](how-to/hugging-face-trainer.md) · [PyTorch Lightning](how-to/pytorch-lightning.md) · [自作の学習ループ](how-to/pytorch-loop.md)
- **学習後の整理**　[一括圧縮](how-to/compress-many-runs.md) · [並列での復元](how-to/restore-many-files.md) · [重みの書き出し](how-to/export-weights.md)
- **圧縮方式の比較**　[ベンチマーク結果を見る](https://jabara.iamtatsuki05.com/results/) · [手元のデータで比較する](how-to/compare-codecs.md)

[差分圧縮](how-to/delta-checkpoints.md)を使うときは、復元に必要なベースのアーカイブを残す。[非可逆圧縮](how-to/lossy.md)を使うには `allow_lossy=True` を指定する。

## コマンドや形式を調べる

[コマンドの一覧](reference/cli.md)、[Python API](reference/api.md)、[対応するファイル形式](reference/formats.md)から調べられる。

[形式を追加する](how-to/extend.md)には `CheckpointFormat` を実装する。組み込みの形式モジュールはそれぞれ 97 行から 340 行である。

## 日本語で検索するには

複合語は「オプティマイザ 状態」のように空白で区切る。「量子化」で見つからない場合は「量子」で検索する。

サイドバーから同じページの英語版を開ける。コード例と出力、ヘルプや表などの自動生成部分は英語版と共通である。

```{toctree}
:hidden:
:maxdepth: 1
:caption: はじめに

getting-started/installation
getting-started/tutorial
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: 学習中に保存する

how-to/hugging-face-trainer
how-to/pytorch-lightning
how-to/pytorch-loop
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: ファイルを操作する

how-to/compress-many-runs
how-to/restore-many-files
how-to/export-weights
how-to/split-archives
how-to/run-from-a-config-file
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: 圧縮方式を選ぶ

how-to/choose-codecs
how-to/compare-codecs
how-to/delta-checkpoints
how-to/lossy
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: 自動化と拡張

how-to/use-from-an-agent
how-to/extend
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: 仕組みと用途

explanation/use-cases
explanation/archivers
explanation/tensor-roles
explanation/lossless-by-default
explanation/synchronous-save
explanation/scope
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: 仕様を調べる

reference/cli
reference/api
reference/formats
reference/codecs
reference/archive-format
reference/schemas
```
