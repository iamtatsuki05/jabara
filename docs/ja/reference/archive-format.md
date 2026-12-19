% translated-from: blob 204774877565
# アーカイブ形式

アーカイブは一つのファイルである。慣例として `<original name>.jbr` という名前を付ける。書き出し側は先頭から末尾まで一度で書き込む。読み出し側は末尾から読み始める。このページではアーカイブ形式のバージョン 1 と 2 を説明する。バージョン 2 の違いは、`base` に複数のベースアーカイブをリストで並べられる点だけである。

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



インデックスは、pydantic モデル `jabara.container.ArchiveIndex` の JSON 表現である。JSON スキーマは {doc}`schemas` にある。次の例では `raw/1` で保存したテンソルが一つだけ入るため、符号化後のチャンク長は元の長さと一致する。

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
  "writer": "jabara 0.3.3",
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
| `format` | `1`。`base` がリストのときは `2`。Jabara 0.1.0 が読めるのは `1` のみである。 |
| `writer` | アーカイブを書き出した Jabara のバージョン（`jabara <version>`）。 |
| `tensors` | テンソルごとに一つの要素。書き出し側が受け取った順に並ぶ。 |
| `skeleton` | `jabara.skeleton.flatten` が返す保存済み状態の入れ子構造。各テンソルは名前への参照に置き換えられる。`save_state` が書き込み、指定がなければ `null` になる。 |
| `source` | アーカイブの復元先を示す。元のファイルを持たない単純なテンソルでは `{"kind": "tensors"}` になり、既定値もこれである。safetensors ファイルは `{"kind": "safetensors", "header": "<the file's JSON header>"}`、`save_state` が書き出した状態は `{"kind": "torch"}` を使う。それ以外のファイル形式では、その形式の kind と下の表のキーを使う。 |
| `base` | 差分コーデックを使うテンソルがなければ `null`。単一のベースアーカイブを参照する場合は `{"name": "<file name of the base archive>", "index_crc": <CRC-32 of the base index>}` になる。複数のベースアーカイブを参照する場合は、このオブジェクトを二つ以上並べたリストになる。各テンソルの参照は、リスト内で名前、dtype、形状が一致するテンソルを持つ最初のアーカイブから取る。 |

safetensors 以外のファイル形式では、`kind` は {doc}`formats` に記載された形式の kind（`torch-zip`、`npy`、`gguf` など）になり、`source` に次のキーが加わる。

| キー | 型 | 意味 |
| --- | --- | --- |
| `size` | 整数 | ファイルのバイト数。 |
| `crc32` | 整数 | ファイル全体の CRC-32（`zlib.crc32`）。 |
| `storages` | `[offset, length, crc_at]` のリスト | テンソルごとに一つ、ファイルおよび `tensors` と同じ順に並ぶ。ファイル内でのテンソルの開始位置と長さ、およびそのバイト列だけを対象にした CRC-32 を記録する 4 バイトのリトルエンディアンフィールドの位置（テンソルのみを格納する zip メンバなど）を示す。該当フィールドがなければ `crc_at` は空のリストになる。 |
| `members` | `[offset, length, crc_at]` のリスト | テンソルとほかのバイト列の両方を含み、独自の CRC-32 を持つ範囲（`.npz` の zip メンバなど）。形式は `storages` と同じで、該当がなければ空のリストになる。 |
| `remainder` | 文字列 | `"(remainder)"`。ファイルの残りのバイト列を順にまとめた最後の `uint8` テンソルの名前。残りのバイト列がなければ省略される。 |

各テンソル要素には、`TensorMeta` のフィールド（`name`、`dtype`、`shape`、`role`）に加えて次のフィールドが入る。

| フィールド | 意味 |
| --- | --- |
| `codec` | コーデックの ID。 |
| `params` | 既定値を含むコーデックの全パラメータ。 |
| `lossless` | コーデックの `lossless` フラグ。 |
| `max_abs_err` | 非可逆なコーデックで、書き出し側が測定したテンソル全体における入力値と復号値の絶対差の最大値。可逆なコーデックでは `null`。 |
| `chunks` | テンソルのチャンクを順に並べたリスト。0 バイトのテンソルでは空のリストになる。 |

各チャンク要素には、ファイル内での符号化済みチャンクの位置とバイト数を示す `offset` と `length`、復号後のチャンクサイズを示す `raw_length`、読み出し側が復号して得るべきバイト列の CRC-32（`zlib.crc32`）を示す `crc32` が入る。このバイト列は、可逆なコーデックでは元のバイト列、非可逆なコーデックでは復号後のバイト列である。

## チャンク

- 書き出し側は各テンソルの生バイト列を `chunk_size` バイトのチャンクに分割する。サイズは要素の整数個分に切り捨てられ、1 要素より小さくはならない。既定値は 16 MiB（`CHUNK_SIZE`）、許容される最大値は 256 MiB（`MAX_CHUNK_SIZE`）である。
- 各チャンクは独立して符号化されるため、`threads` 個のワーカを持つスレッドプールで同じテンソルまたは異なるテンソルのチャンクを並列に処理できる。完了順にかかわらず、書き出し側はテンソルとチャンクの順に書き出す。
- 差分テンソルのチャンク境界はベースアーカイブ側の参照テンソルと一致する。チャンク *k* は常にベーステンソルのチャンク *k* を参照する。

## 読み出し側が検査すること

### インデックスの検査

チャンクを読み出す前に、`Archive.open` は次のいずれかに該当する場合に `ArchiveFormatError` を発生させる。両端のマジックナンバーの誤り、インデックスの CRC-32 不一致、未知の `format`、インデックス自体の矛盾やファイルとの不整合である。

インデックスは、テンソル名が一意であること、各チャンクサイズが要素の整数個分で合計がテンソルのバイト数に一致すること、各チャンクが先頭のマジックナンバーとインデックスの間に重なりなく収まることを満たさなければならない。

登録済みコーデックについては、コーデックがテンソルの `params` を受け付け、`lossless` がコーデック自身のフラグと一致し、`max_abs_err` が可逆なコーデックのときに限って null である必要がある。

未登録のコーデックや不足しているオプション依存関係があってもアーカイブ自体は開けるが、該当テンソルの読み出し時に `UnknownCodecError` または `MissingDependencyError` が発生する。

### チャンクの検査

各チャンクの復号後、読み出し側は長さと CRC-32 をインデックスと比べ、一致しなければ `ChecksumError` を発生させる。

### ベースの検査

差分アーカイブにはベースが必要である。ベースなしで差分テンソルを読み出すと `MissingBaseError` が発生し、同じ名前、dtype、形状のテンソルを持たないベースを渡すと `BaseMismatchError` になる。記録されている `index_crc` に一致するアーカイブが渡したベースに含まれない場合も、不足しているベース名を示して `BaseMismatchError` が発生する。

### 差分の連鎖

`jabara compress --recursive --delta previous` のように、差分アーカイブが別の差分アーカイブを参照することもできる。復元には、完全なアーカイブにたどり着くまでの連鎖内のすべてのアーカイブが必要になる。Jabara が書き出す連鎖は一つの差分の先に最大 100 個、連鎖全体で 101 個までである（`jabara.container.MAX_CHAIN`）。

以前のバージョンが `write_archive` で書き出したより長い連鎖も、ライブラリからは Python の再帰上限に達するまで開いて読み出せるが、上限を超えると `BaseMismatchError` が発生する。

コマンドラインは上限を超える連鎖を拒否する。インデックスに連鎖用のフィールドはなく、形式のバージョンも変わらない。各アーカイブは直前のベースだけをファイル名とインデックスの CRC-32 で記録する。Jabara 0.1.0 は連鎖を書き出さず、連鎖の途中のアーカイブをベースとして渡すと、差分テンソルの読み出し時に `MissingBaseError` を発生させる。

## 書き出し側がファイルを保護する方法

### 書き込みの完了と置換

`write_archive` は、書き込み先の隣に書き込み先の名前に `.<random hex>.tmp` を付けた新しい一時ファイルを作成して書き込む。既存のファイルを上書きしない方法で作成し、ディスクへ同期してから書き込み先へリネームし、POSIX 環境ではディレクトリも同期する。クラッシュしても、書き込み途中のアーカイブが最終的なパスに残ることはない。macOS では、`fsync` はドライブの書き込みキャッシュをフラッシュしない。

### レコードのバッファ

`write_archive` はジェネレータなどの遅延イテラブルを受け取り、各レコードのバイト列をコピーせずそのまま読み出す。`threads` が 2 以上のときは、前のレコードのチャンクを符号化している間に次のレコードを取り出す。

レコードのバイト列は `write_archive` が戻るまで変更してはならない。ジェネレータはレコードごとに新しいバッファを確保する必要がある。単一のバッファを書き換えて使い回しても検出されず、エラーにならないまま破損したバイト列が書き込まれる。

### インデックスの入れ子

ファイルを作成する前に、`write_archive` は読み出し側のパーサが許容する深さを超えた入れ子 JSON など、格納できない `skeleton` や `source` を拒否する。入れ子の上限は書き込み時のプラットフォームに依存する。Linux と macOS では約 200 段、Windows では 97 段である。Windows で上限が低いのは、`write_archive` の検査時に pydantic-core が検証できるインデックスの段数が少ないためである。読み出し時はより深い入れ子に対応しているため、Linux や macOS で書き出した深い `skeleton` を持つアーカイブも Windows で開ける。

### 非可逆圧縮の誤差測定

非可逆なテンソルでは、書き出し側がすべてのチャンクを一度復号して入力と比較し、結果を `max_abs_err` に記録する。誤差が有限でなければ `ValueError` を発生させる。

## 分割したアーカイブ

アーカイブは、中身を変えずに部品と呼ぶ複数のファイルに分割できる。分割して結合し直すと、元のバイト列とバイト単位で同一に戻る。アーカイブの `format` は 1 または 2 のままで、単一ファイルのレイアウトも従来どおり変わらない。各部品ファイルは `MAGIC` ではなく独自のヘッダで始まるため、分割アーカイブに対応していない読み出し側はマジックナンバーの誤りとして `ArchiveFormatError` を発生させ、誤って読み込むことはない。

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

整数はすべて符号なしリトルエンディアンである。ヘッダは 52 バイトで、各部品のデータを `number` 順に連結すると元のアーカイブになる。

- 最初の部品はアーカイブのパスをそのまま使う。第 *n* 部品は、そのパスに `.` と 3 桁以上の *n* を付けたパスになる（`model.safetensors.jbr.002` など）。
- 分割位置はチャンクの境界、インデックスの先頭、ファイルの末尾のいずれかに限られる（`Archive.boundaries`）。チャンク、インデックス、トレーラは分割されず、インデックス内のオフセットはアーカイブ全体のオフセットのまま保たれる。各部品は 1 バイト以上を持ち、1 アーカイブあたりの部品数は最大 100,000 個である。
- 最初の部品に対して `Archive.open` を呼ぶと、チャンクを読み出す前にすべての部品を検査する。各ヘッダの CRC-32 が正しいこと、`count`、`total`、`index crc` が全部品で一致すること、`number` がファイルの順序と一致すること、各 `start` が前の部品の末尾に続くこと、データ長の合計が `total` と一致すること、各ファイルのサイズが `52 + length` バイトであることを確認する。いずれかに不整合がある場合や、連結後のデータから読んだインデックスの CRC-32 が記録値と一致しない場合は `ArchiveFormatError` を発生させる。その後のチャンク検査は単一ファイルと同じである。
- `jabara.files.split_archive` は全部品を一時ファイルに書き出し、2 番目以降の部品を先にリネームしてから、最後に最初の部品をリネームする。そのため、全部品がそろうまで最初の部品のパスには元のアーカイブ全体が残る。`join_archive` はコピーしながら各部品の `data crc` を検査し、結合したアーカイブを一時ファイルに書き出して最初の部品へ上書きリネームした後、残りの部品を削除する。`Archive.open` は `data crc` の検査を省くが、読み出し時はチャンク単位の CRC で検査される。
