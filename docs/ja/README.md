# 日本語版ドキュメントの保守メモ

このディレクトリは英語版ドキュメント（`docs/`）の日本語版で、ページの構成と相対パスは英語版と同じである。このファイルはサイトに載らない保守者向けのメモである。構成、ビルド、ずれを検出するテストは [../README.md](../README.md) の「Japanese translation」にある。

## 書き方

- 文体は常体（である）とし、`scripts/README_JA.md` などの既存の日本語 README と、論文の日本語版に合わせる。
- 英語の文の意味を、過不足なく訳す。英語の文が曖昧なときは、コードか `DESIGN.md` で事実を確かめて訳し、英語の文は直さずに報告する。
- 識別子、オプション名、コーデックの ID、エラーメッセージ、ファイル名は、コードにあるとおりに書く。コードブロック、コマンド、出力、コード中のコメント、バッククォートで囲んだ語は英語版と同じにする。`<path>` のようなプレースホルダも英語のままにする。
- 速度や圧縮率の数値は、地の文に書かない。例外は、測定の条件を添えて結果を示す `explanation/use-cases.md` と `explanation/archivers.md` で、英語版と同じ数値を書く。
- 英語の語や構文を一語ずつ置き換えない。何が起きるかを日本語で書く。たとえば "never reach" を「届かない」、"what it cost" を「代償」、"is not a ranking" を「それは順位ではない」、"of exactly that type" を「ちょうどその型の」とは訳さない。
- 読み手と書き手は人を指すので、アーカイブを読み書きするコードには使わない。用語の表の「読み出し側」「書き出し側」を使う。
- カタカナ語の語末の長音符は、論文の日本語版に合わせる。英語の -er、-or、-ar に当たる語末は、3 音以上の語では長音符を付けない（オプティマイザ、アダプタ、パラメータ、ヘッダ、パーサ、ワーカ）。2 音以下の語（エラー、キー、ビュー、コピー）と、それで終わる複合語（サイドバー）には付ける。例外は、慣用に合わせる「マジックナンバー」だけである。
- 日本語版の各ページの先頭行には、訳した時点の英語版のページの git blob ID（先頭 12 桁）を `% translated-from: blob <id>` の形で記録する。`README_JA.md` では HTML コメントにする。英語版のページを変えると `tests/docs/test_translation.py` が失敗するので、次の手順で日本語版を直す。
  1. `git diff <記録した ID> $(git hash-object -w docs/<page>.md)` で、訳した時点の英語版と今の英語版の差分を表示する。`-w` を付けると、まだコミットしていない英語版のページも比べられる。浅いクローン（`--depth 1`）には古い blob がないので、先に `git fetch --unshallow` を実行する。
  2. 差分の部分を訳し直す。
  3. 先頭行の ID を `git hash-object docs/<page>.md | cut -c1-12` の出力に置き換える。手順 1 のコマンドと新しい ID は、テストの失敗メッセージにも出る。
- 英語版のページが日本語版のあるファイル（`README.md` など）にリンクしているときは、日本語版のページから日本語版のファイルにリンクする。この対応は `tests/docs/test_translation.py` の `TRANSLATED_FILES` に宣言する。宣言していないリンク先が違うと、テストが失敗する。

## 検索の制限

Sphinx 9.2 は日本語の索引を単語に分けて作るが、検索ページは入力を空白でしか分けない。日本語には JavaScript 側の分割処理（`js_splitter_code`）がなく、`html_search_options` の分割器（TinySegmenter、MeCab、Janome）は索引側にだけ働く。そのため「量子化」「オプティマイザ状態」「差分チェックポイント」は 0 件になり、「量子」「オプティマイザ 状態」は見つかる。設定では直せないので、日本語版のトップページで検索のしかたを案内している。既知の制限なので、不具合として報告し直さない。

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
