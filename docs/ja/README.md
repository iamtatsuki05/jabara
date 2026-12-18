# 日本語版ドキュメントの保守メモ

日本語版は英語版（`docs/`）と同じ構成で、各ページの相対パスも共通である。このメモはサイトには掲載しない。ビルドとテストの手順は [ドキュメントの保守手順](../README.md) を参照。

## 翻訳を更新する

英語版を変更したら、対応する日本語版も更新する。`tests/docs/test_translation.py` が訳のずれを検出すると、差分を表示するコマンドと新しい ID を出力する。

1. リポジトリのルートで `git diff <記録した ID> $(git hash-object -w docs/<page>.md)` を実行する。`-w` を付けると、未コミットの英語版も比較できる。浅いクローン（`--depth 1`）では先に `git fetch --unshallow` で過去の履歴を取得する。
2. 差分を訳す。意味が曖昧ならコードか `DESIGN.md` で事実を確認し、英語の原文は変えずに報告する。
3. `git hash-object docs/<page>.md | cut -c1-12` で英語版の Git blob ID の先頭 12 桁を取得する。日本語版の先頭行に `% translated-from: blob <id>` と記す。ルートの `README_JA.md` では `README.md` の ID を HTML コメントに記す。

日本語版があるファイルには、日本語版へのリンクを張る。対応関係は `tests/docs/test_translation.py` の `TRANSLATED_FILES` に登録する。未登録のリンクは英語版と同じ宛先にする。

## 書き方

`scripts/README_JA.md` や論文の日本語版と同じ常体で書く。原文の意味を過不足なく伝え、英語の語順をなぞらずに、だれが何をするかを示す。

- 識別子、オプション名、コーデックの ID、エラーメッセージ、ファイル名はコードどおりに書く。
- コードブロック、コマンド、出力、コード中のコメント、バッククォートで囲んだ語は英語版とそろえる。`<path>` などのプレースホルダも訳さない。
- 速度や圧縮率の数値を本文に書くのは、測定条件を併記する `explanation/use-cases.md` と `explanation/archivers.md` に限る。値は英語版に合わせる。
- 「読み手」「書き手」は人を指す。アーカイブを扱うコードには「読み出し側」「書き出し側」を使う。

### カタカナ語の長音符

英語の -er、-or、-ar に当たる語末は、論文の日本語版に合わせる。

- 3 音以上では長音符を省く。例はオプティマイザ、アダプタ、パラメータ、ヘッダ、パーサ、ワーカ。
- 2 音以下では長音符を付ける。エラー、キー、ビュー、コピーのほか、サイドバーのように短い語で終わる複合語も同様に扱う。
- マジックナンバーだけは慣用に従う。

## 検索の制限

日本語版のトップページには、複合語を空白で区切るよう案内を載せる。「量子化」「オプティマイザ状態」「差分チェックポイント」では 0 件でも、「量子」「オプティマイザ 状態」なら見つかる。

Sphinx 9.2 は索引を作るときに日本語を単語に分ける。一方、検索ページでは空白でしか分割しない。日本語には JavaScript 用の `js_splitter_code` がなく、`html_search_options` で指定する TinySegmenter、MeCab、Janome は索引にしか適用されない。これは設定では解消できない既知の制限である。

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
| fallback, fall back to | フォールバック、フォールバックする（「切り替える」とは書かない） |
| restore, decompress | 復元する |
| compress | 圧縮する |
| verify | 検証する |
| save, load | 保存する、読み込む |
| read (an archive, a chunk) | 読み出す |
| read back | 読み込む（「読み戻す」とは書かない） |
| reader, writer (code that reads or writes an archive) | 読み出し側、書き出し側（論文と同じ） |
| loader (a function that loads a checkpoint) | 読み込み処理 |
| check (a checksum, a CRC, a length) | 検査する（「照合する」とは書かない） |
| name (a codec, a class), as in "a choice that names a codec" | 指定する、（アーカイブに）名前が書かれた（「名指し」とは書かない） |
| resume | 再開する |
| assigner | Assigner（クラス名は `Assigner` と書く） |
| state schema | 状態スキーマ（クラス名は `StateSchema`） |
| quantization, quantizer | 量子化、量子化器 |
| first / second moment | 一次モーメント / 二次モーメント |
| throughput | スループット |
| exit status | 終了ステータス |
| encode, decode | 符号化する、復号する |
| thread pool | スレッドプール（「プール」だけにしない） |
| virtual environment | 仮想環境 |
| extra | extra（`torch` extra のように書く） |
| attach (an adapter) | アタッチする |
| opt in | 明示的に選ぶ、許可する（`allow_lossy=True` など）。「選ぶ」「選択する」だけにしない |
| usage error | 使い方のエラー |
| warm-up | ウォームアップ |
| reference (of a delta chunk) | 参照 |
