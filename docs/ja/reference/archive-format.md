% translated-from: blob 6c63bbe783db
# アーカイブ形式

アーカイブは一つのファイルで、名前は慣例として `<original name>.jbr` とする。書き出し側は先頭から末尾まで一度で書き出し、読み出し側は末尾から読み始める。このページはバージョン 1 と 2 を説明する。両者の違いは、バージョン 2 のインデックスが `base` に複数のベースのアーカイブを並べることだけである。

## レイアウト

```text
offset 0      MAGIC      8 bytes   b"JABARA\x00\x01"
              chunks     ...       encoded chunks, back to back
              index      N bytes   UTF-8 JSON
              N          8 bytes   unsigned little-endian
              crc        4 bytes   CRC-32 of the index bytes, unsigned little-endian
end           MAGIC_END  8 bytes   b"\x01\x00ARABAJ"
```

## インデックス

インデックスは、pydantic のモデル `jabara.container.ArchiveIndex` の JSON 表現で、その JSON スキーマは {doc}`schemas` にある。次のアーカイブは、`raw/1` で保存した一つのテンソルを持つので、チャンクの長さは元の長さと等しい。

```{testcode}
import numpy as np
from jabara.assign import CodecChoice, UniformAssigner
from jabara.container import Archive, write_archive
from jabara.types import TensorMeta, TensorRecord

meta = TensorMeta(name="w", dtype="float32", shape=(2, 2), role="weight")
record = TensorRecord(meta, np.arange(4, dtype="<f4"))
write_archive("w.jbr", [record], assign=UniformAssigner(CodecChoice(codec_id="raw/1")))
with Archive.open("w.jbr") as archive:
    print(archive.index.model_dump_json(indent=2))
```

```{testoutput}
{
  "format": 1,
  "writer": "jabara 0.3.0",
  "tensors": [
    {
      "name": "w",
      "dtype": "float32",
      "shape": [
        2,
        2
      ],
      "role": "weight",
      "codec": "raw/1",
      "params": {},
      "lossless": true,
      "max_abs_err": null,
      "chunks": [
        {
          "offset": 8,
          "length": 16,
          "raw_length": 16,
          "crc32": 627055499
        }
      ]
    }
  ],
  "skeleton": null,
  "source": {
    "kind": "tensors"
  },
  "base": null
}
```

| フィールド | 意味 |
| --- | --- |
| `format` | `1`。`base` がリストのときは `2`。Jabara 0.1.0 が読めるのは `1` だけである。 |
| `writer` | アーカイブを書き出した Jabara のバージョン（`jabara <version>`）。 |
| `tensors` | テンソルごとに一つの要素。書き出し側が受け取った順に並ぶ。 |
| `skeleton` | 保存した状態の入れ子の構造。`jabara.skeleton.flatten` が返すもので、各テンソルはその名前への参照に置き換えられている。`save_state` が書き込む。`write_archive` に渡されなかったときは `null`。 |
| `source` | アーカイブの復元先。Jabara は `{"kind": "tensors"}`（復元先のファイルがない単純なテンソル。`write_archive` に何も渡されなかったときもこの値になる）、`{"kind": "safetensors", "header": "<the file's JSON header>"}`、`{"kind": "torch"}`（`save_state` が書いた状態）を書き込み、ほかの形式のファイルでは、その形式の kind と下の表のキーを書き込む。 |
| `base` | テンソルが差分コーデックを使わない限り `null`。使う場合は `{"name": "<file name of the base archive>", "index_crc": <CRC-32 of the base index>}` になる。差分のテンソルが複数のベースのアーカイブを参照するときは、このオブジェクト二つ以上のリストになる。テンソルの参照は、リストの中で、名前、dtype、形状が等しいテンソルを持つ最初のアーカイブにある。 |

safetensors 以外の形式のファイルでは、`kind` は {doc}`formats` が挙げるその形式の kind（`torch-zip`、`npy`、`gguf` など）で、`source` にはほかに次のキーがある。

| キー | 型 | 意味 |
| --- | --- | --- |
| `size` | 整数 | ファイルのバイト数。 |
| `crc32` | 整数 | ファイル全体の CRC-32（`zlib.crc32`）。 |
| `storages` | `[offset, length, crc_at]` のリスト | テンソルごとに一つ。ファイルと `tensors` の順に並ぶ。テンソルのバイト列がファイルのどこから始まるか、何バイトあるか、そしてちょうどそのバイト列の CRC-32 をファイルが記録している 4 バイトのリトルエンディアンのフィールドの位置である。テンソルだけを持つ zip のメンバがその例である。そのようなフィールドがなければ `crc_at` は空のリストである。 |
| `members` | `[offset, length, crc_at]` のリスト | テンソルとほかのバイト列を含み、独自の CRC-32 を持つ範囲。`.npz` の zip のメンバがその例である。形は `storages` と同じ。なければ空のリスト。 |
| `remainder` | 文字列 | `"(remainder)"`。最後のテンソルの名前で、このテンソルは、ファイルのそれ以外のバイト列を順につないだ `uint8` のテンソルである。ファイルにほかのバイト列がなければ、このキーはない。 |

テンソルの要素には、`TensorMeta` のフィールド（`name`、`dtype`、`shape`、`role`）と、次のフィールドがある。

| フィールド | 意味 |
| --- | --- |
| `codec` | コーデックの ID。 |
| `params` | コーデックの全パラメータ。既定値も含む。 |
| `lossless` | コーデックの `lossless` フラグ。 |
| `max_abs_err` | 非可逆なコーデックでは、書き出し側が測った、テンソル全体での入力と復号した値との絶対差の最大値。可逆なコーデックでは `null`。 |
| `chunks` | テンソルのチャンク。順に並ぶ。バイト数が 0 のテンソルにはチャンクがない。 |

チャンクの要素には、符号化したチャンクのファイル内での位置とサイズを表す `offset` と `length`、復号したチャンクのサイズを表す `raw_length`、読み出し側が復号して得るべきバイト列の CRC-32（`zlib.crc32`）を表す `crc32` がある。このバイト列は、可逆なコーデックでは元のバイト列、非可逆なコーデックでは復号したバイト列である。

## チャンク

- 書き出し側は、各テンソルの元のバイト列を、`chunk_size` バイトのチャンクに分ける。`chunk_size` は、要素の整数個分に切り捨て、1 要素より小さくはしない。既定値は 16 MiB（`CHUNK_SIZE`）で、指定できる最大値は 256 MiB（`MAX_CHUNK_SIZE`）である。
- 各チャンクは単独で符号化されるので、`threads` 個のワーカを持つスレッドプールでチャンクを並列に符号化でき、異なるテンソルのチャンクも一緒に符号化できる。どのチャンクが先に終わっても、書き出し側はテンソルとチャンクの順にチャンクを書く。
- 差分のテンソルのチャンクの境界は、ベースにある参照のテンソルと同じなので、チャンク *k* の参照は、ベースのテンソルのチャンク *k* である。

## 読み出し側が検査すること

- チャンクを読む前に、`Archive.open` は次の場合に `ArchiveFormatError` を発生させる。どちらかの端のマジックナンバーが違う、インデックスの CRC-32 が一致しない、`format` が未知である、インデックスが自己矛盾しているか、ファイルと矛盾している。インデックスは、次の条件を満たさなければならない。
  - テンソル名が一意である。
  - チャンクのサイズが要素の整数個分で、その合計が各テンソルのサイズに一致する。
  - チャンクが、マジックナンバーとインデックスの間に重ならずに収まっている。
  - 登録済みのコーデックでは、そのコーデックがテンソルの `params` を受け付け、`lossless` がコーデック自身のフラグと一致し、`max_abs_err` がロスレスのときに限って null である。登録されていないコーデックや、パッケージが入っていないコーデックがあってもアーカイブは開ける。そのテンソルを読むと `UnknownCodecError` か `MissingDependencyError` が発生する。
- チャンクを復号した後、読み出し側はその長さと CRC-32 をインデックスと比べ、一致しなければ `ChecksumError` を発生させる。
- 差分アーカイブにはベースが必要である。ベースなしで差分のテンソルを読むと `MissingBaseError` が発生し、同じ名前、dtype、形状のテンソルがないベースで読むと `BaseMismatchError` が発生する。記録されている `index_crc` を持つアーカイブが含まれないベースで差分アーカイブを開いた場合も、`BaseMismatchError` が発生し、足りないベースの名前が示される。差分アーカイブは別の差分アーカイブを参照してもよい（`jabara compress --recursive --delta previous`）ので、復元に必要なのは、そのアーカイブと、その先にある完全なアーカイブまでのすべてのアーカイブである。Jabara が書くのは、一つのアーカイブの先にあるアーカイブが 100 個まで、連鎖全体で 101 個までの連鎖である（`jabara.container.MAX_CHAIN`）。以前のバージョンが `write_archive` で書けた、それより長い連鎖も、ライブラリからなら開くことができ、Python のスタックが足りる限り読める。足りなくなると、読み出しで `BaseMismatchError` が発生し、この深さでは連鎖が長すぎて読めないことが示される。コマンドは、これまでどおりそうした連鎖を拒否する。インデックスに連鎖のためのフィールドはない。各アーカイブは自分のベースだけを、ファイル名とインデックスの CRC-32 で指し、形式のバージョンは変わらない。Jabara 0.1.0 は連鎖を書かず、連鎖の途中のアーカイブをベースとして渡されると、差分のテンソルを読むときに `MissingBaseError` を発生させる。

## 書き出し側がファイルを保護する方法

- `write_archive` は、書き込み先の隣に新しい一時ファイルを作って書く。名前は書き込み先の名前に `.<random hex>.tmp` を付けたもので、既存のファイルを置き換えられないように作成する。ファイルをディスクに同期してから書き込み先に名前を変更し、POSIX ではさらにディレクトリを同期する。クラッシュしても、途中まで書いたアーカイブが最終的な名前で残ることはない。macOS では、`fsync` はドライブの書き込みキャッシュをフラッシュしない。
- `write_archive` には、ジェネレータのように、レコードを一つずつ作るイテラブルを渡せる。`write_archive` は各レコードのバイト列をコピーせずにそのまま読む。`threads` が 2 以上のときは、前のレコードのチャンクを符号化している間に次のレコードを取り出す。そのため、レコードのバイト列は `write_archive` が戻るまで変更してはならず、ジェネレータはレコードごとに新しいバッファを作る必要がある。一つのバッファを書き換えて使い回すジェネレータは検出されない。その場合、アーカイブには誤ったバイト列が入るが、エラーは発生しない。
- `write_archive` は、ファイルを作る前に、格納できない `skeleton` や `source` を拒否する。たとえば、読み出し側のパーサが受け付ける深さを超えて入れ子になった JSON がそうである。この深さは、アーカイブを書くプラットフォームによって異なる。Linux と macOS では約 200 段、Windows では 97 段である。Windows では、`write_archive` が確かめのために組み立てるインデックスについて、pydantic-core が検証する段数が少ないためである。読み出しではもっと深くまで読めるので、Linux や macOS でより深い `skeleton` を書いたアーカイブも、Windows で開ける。
- 非可逆なテンソルについて、書き出し側はすべてのチャンクを一度復号し、入力と比較して、その結果を `max_abs_err` に記録する。誤差が有限でなければ `ValueError` を発生させる。

## 分割したアーカイブ

アーカイブは、中身を変えずに、部品と呼ぶ複数のファイルに分けて置ける。部品に切って結合し直すと、同じバイト列が戻る。アーカイブの `format` は 1 か 2 のままで、1 つのファイルは従来どおりに置かれるので、これまでに書いたアーカイブもそのまま読める。部品のファイルの先頭は `MAGIC` ではなく部品自身のヘッダなので、部品を知らない読み出し側は、マジックナンバーの誤りとして `ArchiveFormatError` を上げ、読み誤ることはない。

```text
part file     PART_MAGIC  8 bytes   b"JABARAP\x01"
              number      4 bytes   this part, from 1
              count       4 bytes   how many parts the archive has
              total       8 bytes   the size of the whole archive
              index crc   4 bytes   CRC-32 of the archive's index, the one a delta archive records
              start       8 bytes   where this part's bytes begin in the whole archive
              length      8 bytes   how many bytes this part holds
              data crc    4 bytes   CRC-32 of this part's data
              header crc  4 bytes   CRC-32 of the 48 bytes above
              data        length    bytes start to start + length of the whole archive
```

整数はすべて符号なしのリトルエンディアンである。ヘッダは 52 バイトで、部品のデータを `number` の順に並べてつなげたものがアーカイブである。

- 最初の部品はアーカイブのパスを持ち、第 *n* 部品はそのパスに `.` と、3 桁以上で書いた *n* を付けたパスを持つ（`model.safetensors.jbr.002`）。
- 切る位置は、チャンクの終わり、インデックスの始まり、ファイルの終わりのいずれかのオフセットである（`Archive.boundaries`）。そのため、チャンク、インデックス、トレーラは分割されず、インデックスのオフセットは部品のものではなく、アーカイブ全体のものである。部品は 1 バイト以上を持ち、アーカイブの部品は 100,000 個までである。
- 最初の部品に対する `Archive.open` は、チャンクを読む前に、すべての部品を検査する。各ヘッダの CRC-32、`count`、`total`、`index crc` が一致していること、`number` がファイルの位置と合っていること、`start` が前の部品の終わりに続くこと、データの合計が `total` になること、各ファイルが `52 + length` バイトであることである。そうでなければ `ArchiveFormatError` を上げる。結合したバイト列から読んだインデックスが、記録された CRC-32 を持たないときも同じである。そのあとのチャンクの検査は、1 つのファイルの場合と同じである。
- `jabara.files.split_archive` は、すべての部品を一時的な名前で書き、最初の部品以外をリネームしてから最初の部品をリネームする。そのため、部品の組がそろうまで、最初の部品のパスには元のアーカイブが残る。`join_archive` は、コピーしながら各部品のデータを `data crc` と照らして検査し（`Archive.open` は検査しない。読み出しではチャンクの CRC が守る）、アーカイブ全体を一時的な名前で書き、最初の部品の上にリネームしてから、残りを削除する。
