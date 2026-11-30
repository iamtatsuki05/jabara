% translated-from: blob e2e8ef145370
# アーカイブ形式

アーカイブは一つのファイルで、名前は慣例として `<original name>.jbr` とする。書き出し側は先頭から末尾まで一度で書き出し、読み出し側は末尾から読み始める。このページが説明するのはバージョン 1 で、これが唯一のバージョンである。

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
  "writer": "jabara 0.1.0",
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
| `source` | アーカイブの復元先。Jabara は `{"kind": "tensors"}`（復元先のファイルがない単純なテンソル。`write_archive` に何も渡されなかったときもこの値になる）、`{"kind": "safetensors", "header": "<the file's JSON header>"}`、`{"kind": "torch"}`（`save_state` が書いた状態）を書き込む。 |
| `base` | テンソルが差分コーデックを使わない限り `null`。使う場合は `{"name": "<file name of the base archive>", "index_crc": <CRC-32 of the base index>}` になる。差分のテンソルが複数のベースのアーカイブを参照するときは、このオブジェクト二つ以上のリストになる。テンソルの参照は、リストの中で、名前、dtype、形状が等しいテンソルを持つ最初のアーカイブにある。 |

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
- チャンクを復号した後、読み出し側はその長さと CRC-32 をインデックスと比べ、一致しなければ `ChecksumError` を発生させる。
- 差分アーカイブにはベースが必要である。ベースなしで差分のテンソルを読むと `MissingBaseError` が発生し、同じ名前、dtype、形状のテンソルがないベースで読むと `BaseMismatchError` が発生する。記録されている `index_crc` を持つアーカイブが含まれないベースで差分アーカイブを開いた場合も、`BaseMismatchError` が発生し、足りないベースの名前が示される。差分アーカイブは別の差分アーカイブを参照してもよい（`jabara compress --recursive --delta previous`）ので、復元に必要なのは、そのアーカイブと、その先にある完全なアーカイブまでのすべてのアーカイブである。インデックスに連鎖のためのフィールドはない。各アーカイブは自分のベースだけを、ファイル名とインデックスの CRC-32 で指し、形式のバージョンは変わらない。Jabara 0.1.0 は連鎖を書かず、連鎖の途中のアーカイブをベースとして渡されると、差分のテンソルを読むときに `MissingBaseError` を発生させる。

## 書き出し側がファイルを保護する方法

- `write_archive` は、書き込み先の隣に新しい一時ファイルを作って書く。名前は書き込み先の名前に `.<random hex>.tmp` を付けたもので、既存のファイルを置き換えられないように作成する。ファイルをディスクに同期してから書き込み先に名前を変更し、POSIX ではさらにディレクトリを同期する。クラッシュしても、途中まで書いたアーカイブが最終的な名前で残ることはない。macOS では、`fsync` はドライブの書き込みキャッシュをフラッシュしない。
- `write_archive` には、ジェネレータのように、レコードを一つずつ作るイテラブルを渡せる。`write_archive` は各レコードのバイト列をコピーせずにそのまま読む。`threads` が 2 以上のときは、前のレコードのチャンクを符号化している間に次のレコードを取り出す。そのため、レコードのバイト列は `write_archive` が戻るまで変更してはならず、ジェネレータはレコードごとに新しいバッファを作る必要がある。一つのバッファを書き換えて使い回すジェネレータは検出されない。その場合、アーカイブには誤ったバイト列が入るが、エラーは発生しない。
- `write_archive` は、ファイルを作る前に、書いても読み出せない `skeleton` や `source` を拒否する。たとえば、読み出し側のパーサが受け付ける深さを超えて入れ子になった JSON がそうである。
- 非可逆なテンソルについて、書き出し側はすべてのチャンクを一度復号し、入力と比較して、その結果を `max_abs_err` に記録する。誤差が有限でなければ `ValueError` を発生させる。
