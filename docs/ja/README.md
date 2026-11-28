# 日本語版ドキュメントの保守メモ

このディレクトリは、英語版ドキュメント（`docs/`）の日本語版である。ページの構成と相対パスは英語版と同じで、サイトにはならない保守者向けのメモがこのファイルである。構成、ビルド、ずれを検出するテストは [../README.md](../README.md) の「Japanese translation」にある。

## 書き方

- 文体は常体（である）とし、`scripts/README_JA.md` などの既存の日本語 README と、論文の日本語版に合わせる。
- 英語の文の意味を訳す。英語の文より多くも少なくも言わない。英語の文が曖昧なときは、コードか `DESIGN.md` で事実を確かめて訳し、英語の文は直さずに報告する。
- 識別子、オプション名、コーデックの ID、エラーメッセージ、ファイル名は、コードにあるとおりに書く。コードブロック、コマンド、出力、コード中のコメントは英語版と同一にする。バッククォートで囲んだ語は、英語版と同じものを残す。`<path>` のようなプレースホルダも英語のままにする。
- 速度や圧縮率の数値は、地の文に書かない。
- 英語版のページを変えたら、日本語版を読み直して直し、先頭行の `translated-from` のハッシュを更新する（`shasum -a 256 docs/<page>.md | cut -c1-12`）。

## 用語

初出に英語を添えるのは、読み手が英語の名前で探す語に限る。コード、API、コマンドの名前は訳さない。

| 英語 | 日本語 |
| --- | --- |
| checkpoint | チェックポイント |
| model weights | モデルの重み |
| optimizer state | オプティマイザ状態 |
| optimizer | オプティマイザ |
| codec | コーデック |
| lossless / lossy | 可逆 / 非可逆 |
| bit for bit, byte for byte | ビット単位で同一に、バイト単位で同一に |
| tensor | テンソル |
| role | 役割 |
| archive | アーカイブ |
| index (of an archive) | インデックス |
| chunk | チャンク |
| checksum | チェックサム |
| base (of a delta) | ベース |
| delta | 差分 |
| fallback | フォールバック |
| restore, decompress | 復元する |
| compress | 圧縮する |
| verify | 検証する |
| save, load | 保存する、読み込む |
| resume | 再開する |
| assigner | Assigner（クラス名は `Assigner` と書く） |
| state schema | 状態スキーマ（クラス名は `StateSchema`） |
| quantization, quantizer | 量子化、量子化器 |
| first / second moment | 一次モーメント / 二次モーメント |
| throughput | スループット |
| exit status | 終了ステータス |
| thread pool | スレッドプール |
| virtual environment | 仮想環境 |
| extra | extra（`torch` extra のように書く） |
| attach (an adapter) | アタッチする |
| opt in | 明示的に選ぶ、許可する（`allow_lossy=True` など） |
| usage error | 使い方のエラー |
| warm-up | ウォームアップ |
| reference (of a delta chunk) | 参照 |
