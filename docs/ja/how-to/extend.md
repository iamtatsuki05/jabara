% translated-from: blob cbead3e5ebb2
# コーデック、Assigner、状態スキーマ、ファイル形式を追加する

コーデック、Assigner、状態スキーマ、チェックポイントのファイル形式は、Jabara のほかの部分を変えずに追加できる。どれも抽象基底クラスのサブクラスである。コーデック、Assigner、状態スキーマの四つの例は、クローンの `examples/extend/` にある完全なスクリプトである。各スクリプトはクラスを定義し、一時ディレクトリにアーカイブを書き出し、読み込んだ内容を検査する。リポジトリのテストは、この四つをすべて実行する。ファイル形式は、組み込みの形式とそのテストで示す。

## コーデックを追加する

コーデックは、一つのテンソルのチャンク一つをバイト列に変換し、元に戻す。`Codec` のサブクラスを作り、`id` と `lossless` を設定し、`encode` と `decode` を実装して、そのクラスを `@register_codec` で登録する。次のコーデックは、各チャンクをバイトプレーンに分け、各プレーンを標準ライブラリの `lzma` で圧縮する。

```{literalinclude} ../../../examples/extend/custom_codec.py
:language: python
```

- `id` は `<name>/<version>` の形式である。アーカイブはこれを保存し、読み出し側はこれでコーデックを探す。ペイロードの形式を変えたら、バージョンを変える。`register_codec` は登録済みの ID に対して `ValueError` を発生させるので、コーデックを登録するモジュールは一度だけインポートする。
- `meta` からテンソルの dtype、形状、役割が分かるので、コーデックはこれらから方式を選べる。`data` と `payload` は `memoryview` オブジェクトで、`encode` は `bytes` を返す。
- `dtypes` には、コーデックが符号化できる dtype を並べる。狭めなければすべての dtype になる。`write_archive` は、ほかの dtype のテンソルを、コーデックを呼ぶ前に `UnsupportedDtypeError` で拒否する。差分コーデックは内側のコーデックの dtype を検査しないので、`dtypes` を狭めるコーデックは `encode` でも `UnsupportedDtypeError` を発生させる。
- `decode` は、`bytes`、新しい `bytearray`、または新しいバッファの上にある符号なしバイトの `memoryview`（形式 `B`、連続した 1 次元）を返す。返したバッファは呼び出し側が所有する。これ以外の型を返すと、コーデックの名前を含む `TypeError` が発生する。1 次元で形式が `B` の連続した `memoryview` でないもの、たとえば `float32` 配列の `arr.data` やストライド付きのビューを返したときも同じである。
- 出力を `bytearray` や NumPy 配列に組み立てるコーデックは、それをコピーせずに返せる。スレッドプール上ではこの違いが大きい。チャンク全体のコピーは GIL を保持したまま行われるので、プールのスレッドはチャンクを一つずつしかコピーできないからである。
- 可逆なコーデックでは、長さが `meta.itemsize` の倍数であるすべてのチャンク（長さ 0 のチャンクを含む）について、`decode(encode(x))` が `x` と同じバイト列を返さなければならない。`decode` は、返すべきバイト列の長さを `raw_length` として受け取る。
- Jabara はチャンクをスレッドプール上で処理し、異なるテンソルのチャンクも同時に扱うので、複数のスレッドが一つのコーデックのインスタンスを同時に呼び出すことがある。呼び出しごとの状態を `self` に持たせない。
- 非可逆なコーデックは `lossless = False` を設定し、決定的でなければならない。つまり、同じペイロードは常に同じバイト列に復号される必要がある。このコーデックでアーカイブを書き出すには `allow_lossy=True` が必要になる（{doc}`lossy` を参照）。
- 差分コーデックは `needs_ref = True` を設定し、ベースのテンソルの同じチャンクを `ref` として受け取る（{doc}`delta-checkpoints` を参照）。

`jabara` コマンドが扱えるのは組み込みのコーデックだけである。自分のモジュールで登録したコーデックは、そのモジュールをインポートする Python のコードで、`write_archive`、`save_state`、`jabara.bench.compare` と組み合わせて使える。

## パラメータを持つコーデックを追加する

コーデックは、設定を入れ子の `Params` モデルとして宣言し、`self.params` から読む。`Params` は、`frozen=True` と `extra="forbid"` を指定した pydantic の `BaseModel` である。次のコーデックは、標準ライブラリの `zlib` で各チャンクを圧縮し、圧縮レベルをパラメータとして受け取る。

```{literalinclude} ../../../examples/extend/codec_with_params.py
:language: python
```

- `Params` のフィールドには、すべて既定値を与える。`CodecChoice` がパラメータを省くと、既定値が使われる。
- `CodecChoice.params` は JSON オブジェクトで、`CodecChoice` 自体はこれを検査しない。`write_archive` が選択からテンソルごとにコーデックを作るときに、`Params` モデルがオブジェクトを検査する。未知の名前や型の違う値があると、`pydantic.ValidationError` が発生する。スクリプトは、保存と読み込みの往復を確かめたあとで、この二つを試す。
- アーカイブのインデックスには、テンソルごとの全パラメータが既定値を補った形で保存されるので、読み出し側はインデックスだけからコーデックを作れる。スクリプトは `archive.index_by_name` から `params` を読む。
- `Archive.open` は保存されたパラメータを `Params` で検査し、受け付けられないアーカイブを `ArchiveFormatError` で拒否する。フィールドの名前を変える、削る、型を変えるときは、`id` のバージョンも変える。そうすれば、古い `Params` で書いたアーカイブは古いコーデックで開ける。
- クラス本体の `params: Params` は、`self.params` の型を型チェッカに伝えるだけである。

## Assigner を追加する

Assigner は、各テンソルの `CodecChoice` を選ぶ。`Assigner` のサブクラスを作り、`choose` を実装する。次の例は、重みをビット単位で同一に保ち、Adam のモーメントをすべて 8 ビットのコードとして保存する。

```{literalinclude} ../../../examples/extend/custom_assigner.py
:language: python
```

`choose` はすべてのテンソルについて呼ばれ、そのテンソルの `TensorMeta`、つまり名前、dtype、形状、役割を参照できる。非可逆なコーデックを選ぶなら、その Assigner を使う場所で `allow_lossy=True` が必要になる。インスタンスは、このスクリプトのように `assign=` として渡すか、`compress_file`、`save_state`、`jabara.hf.attach` に渡す。`JabaraCheckpointIO` も `assign=` を受け取るが、非可逆なテンソルは書き出さないので、この Assigner では `LossyNotAllowedError` が発生する。役割だけで選ぶなら、自分でクラスを書かずに `RoleAssigner` を使う（{doc}`choose-codecs` を参照）。

## 状態スキーマを追加する

スキーマは、入れ子の状態の中での各テンソルのパスから、そのテンソルの役割を決める。`StateSchema` のサブクラスを作り、`role` を実装する。次の例は、Adam とはキーが異なる Adafactor の状態に役割を付ける。

```{literalinclude} ../../../examples/extend/custom_schema.py
:language: python
```

`path` は、テンソルに至るキーとインデックスのタプルなので、`path[-1]` はテンソル自身のキーである。このスクリプトは、NumPy 配列の入れ子の状態を平坦化し、`write_archive` でアーカイブを書き出す。PyTorch の状態では、{doc}`pytorch-loop` と同じように、スキーマのインスタンスを `schema=` として `save_state` に渡す。役割は任意の文字列なので、スキーマで `adafactor_row` のような役割を追加でき、`RoleAssigner` でそれらの役割にコーデックを選べる。

## チェックポイントのファイル形式を追加する

形式は、チェックポイントのファイルをテンソルに分解し、元のファイルに組み立て直す。形式を追加すると、`compress_file`、`decompress_file`、`load_records` がそのファイルを受け取るようになる。`CheckpointFormat` のサブクラスを作り、`kind`、`names`、`in_directory`、`frameworks` を設定し、`split` と `join` を実装して、`@register_format` で登録する。NumPy の `.npy` ファイルの組み込みの形式が、エントリ一つの全体である。`.npy` ファイルは、テキストのヘッダのあとに一つの配列のバイト列が続く。`Npy` クラスは空行を除いて 23 行で、ヘッダを読むために呼ぶ二つの関数がさらに 38 行である（テストが両方の行数を確かめる）。

```{literalinclude} ../../_generated/format-entry.txt
:language: python
```

テストは `np.save` でファイルを書き、圧縮して復元し、バイト列を比べる。

```{literalinclude} ../../_generated/format-entry-test.txt
:language: python
```

- `kind` はアーカイブのインデックスに保存され、`decompress_file` はそれで形式を見つける。そのため、一度決めたら変えないこと。登録済みの kind を登録すると、`register_format` は `ValueError` を発生させる。ほかの形式が取る名前のパターンを登録したときも同じだが、二つのどちらかが `claims` をオーバーライドしていれば登録できる。複数の形式が名前を取るファイルについて、`claims(head)` はその先頭 128 バイトを受け取り、そのファイルがこの形式のものかを返す。MindSpore の形式は protocol buffer で始まる `.ckpt` を自分のものとし、zip の `.ckpt` は `torch-zip` が取る。
- `names` は、単独で指定されたファイルの `fnmatch` パターンである。`in_directory` は、`compress_dir` と `jabara compress DIR` がチェックポイントのディレクトリから取るファイルのパターンである。スケジューラの状態のように、チェックポイントがテンソルと並べて保存するファイルは含めないこと。ディレクトリはチェックポイントではなくデータとして `.npy` ファイルを持つこともあるので、`Npy` は何も挙げない。
- `split` は、各テンソルがファイルのどこにあるかを `Span` として求め、それを `jabara.formats.splice.cut` に渡す。`cut` は、レコード、アーカイブのインデックスに保存する `source`、ファイルのそれ以外のバイト列である `remainder` を返す。Jabara は remainder をもう一つのテンソル `(remainder)` として常に可逆に保存する。`join` はそれらを `splice.join` に渡し、`splice.join` がファイルを書き戻す。形式が `Split` を自分で組み立ててもよい。`join` が受け取る `source` は `split` が返したもので、アーカイブのインデックスが加える `kind` と `remainder` は含まない。`split` が `cut` の返す `source` に独自のキーを加える形式は、`join` の中で `splice.join` を呼ぶ前にそのキーを取り除く。`splice.join` は知らないキーを拒否する。
- `split` は、ファイルが持つコードを実行してはならない。pickle は実行せずにオペコードから分解すること。形式が呼んでよい unpickler は PyTorch の制限付き unpickler である `torch.load(weights_only=True)` だけで、`TorchZip` のように、torch 2.10 以降で、zip のヘッダで始まるファイルにだけ呼ぶ。`Npy` は、Python のリテラルであるヘッダを、コードを実行しない `ast.literal_eval` で読む。Python オブジェクトの配列は pickle なので、そのバイト列は `uint8` として保持し、オブジェクトとして読むことはない。
- テンソルがビット単位で同一に戻るとき、`join(split(f))` は `f` をバイト単位で同一に組み立て直さなければならない。同一に戻ったかどうかは `exact` が `join` に伝える。非可逆なコーデックがどれかのテンソルを保存したときは偽になる。`join` は、書き込み用に開いた空のファイル `out` にファイルを書く。`exact` が真のときは、シークも読み出しもせずに先頭から末尾まで書かなければならない。`compress_file` は、元のファイルを削除する前に、CRC-32 だけを残す書き込み先に `join` を実行して、結果を元のファイルと比べる。そのため、例外を発生させる `join` や別のバイト列を書く `join` では、元のファイルは残る。`ArchiveFormatError` はファイル名を付けずに発生させる。ファイル名は Jabara が付ける。zip のように独自のチェックサムを持つファイルは、それを記録する位置を `cut` に渡し（`Span.crc_at`、`Checksum`）、非可逆に復元したあと `splice.join` が書き直す。インデックスがチェックサムを持つ TensorFlow のシャードのように、`join` が書き直せないチェックサムを持つファイルは、その理由を `Split.lossless_only` に入れる。`compress_file` はそのファイルに非可逆なコーデックを使わせない。
- `join` は各テンソルを `bytes` ではなく `TensorBytes`（`jabara.formats`）として受け取る。`len(tensor)` はそのバイト数で、一度だけ反復でき、反復するとテンソルのバイト列がいくつかのバッファに分かれて順に得られる。復元では、`join` が受け取るときに初めて次のバッファを復号する。バッファを受け取った順に書けば（`out.writelines(tensor)`、または `for part in tensor: out.write(part)`）、復元はテンソル全体を保持しない。`splice.join` はそのように書く。テンソル全体が必要な `join` は `tensor.read()` を呼ぶ。これにはテンソルの大きさのバッファが一つ要る。各テンソルを `bytes` として使っていた 0.2.1 向けの `join` は、テンソルを書き込む、連結する、チェックサムを取る、変換する箇所で `TypeError` を発生させるようになる（`bytes` との比較は単に偽になる）。その箇所でテンソルを `tensor.read()` に置き換えるか、バッファを書くようにする。`join` を自分で呼ぶテストは、各バッファを `TensorBytes(data)` で包む。`join` は、一度に一つのスレッドから、テンソルを一つずつ順に読む。あるテンソルを読み終える前に次のテンソルを取るのは構わず、残りはメモリに保持される。読むスレッドは `join` を呼んだスレッドでなくてもよいが、あるスレッドがテンソルを読んでいる間に別のスレッドが次のテンソルを取るなど、二つのスレッドから同時に読むことはサポートしておらず、`ValueError` が発生することがある。0.2.1 からシグネチャは `join(self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[bytes], out: Path, *, exact: bool)` から `join(self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[TensorBytes], out: BinaryIO, *, exact: bool)` に変わった。
- `jabara` コマンドが知っているのは組み込みの形式だけで、{doc}`../reference/formats` に各エントリの大きさとともに一覧がある。自分のモジュールで登録した形式は、そのモジュールを import する Python のコードで、`compress_file`、`decompress_file`、`compress_dir`、`load_records` とともに使える。
