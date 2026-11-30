% translated-from: blob 99582a842bd1
# コーデック、Assigner、状態スキーマ、ファイル形式を追加する

コーデック、Assigner、状態スキーマ、チェックポイントのファイル形式は、Jabara のほかの部分を変えずに追加できる。どれも抽象基底クラスのサブクラスである。五つの例は、クローンの `examples/extend/` にある完全なスクリプトである。各スクリプトはクラスを定義し、一時ディレクトリにアーカイブを書き出し、読み込んだ内容を検査する。リポジトリのテストは、この五つをすべて実行する。

## コーデックを追加する

コーデックは、一つのテンソルのチャンク一つをバイト列に変換し、元に戻す。`Codec` のサブクラスを作り、`id` と `lossless` を設定し、`encode` と `decode` を実装して、そのクラスを `@register_codec` で登録する。次のコーデックは、各チャンクをバイトプレーンに分け、各プレーンを標準ライブラリの `lzma` で圧縮する。

```{literalinclude} ../../../examples/extend/custom_codec.py
:language: python
```

- `id` は `<name>/<version>` の形式である。アーカイブはこれを保存し、読み出し側はこれでコーデックを探す。ペイロードの形式を変えたら、バージョンを変える。`register_codec` は登録済みの ID に対して `ValueError` を発生させるので、コーデックを登録するモジュールは一度だけインポートする。
- `meta` からテンソルの dtype、形状、役割が分かるので、コーデックはこれらから方式を選べる。`data` と `payload` は `memoryview` オブジェクトで、`encode` は `bytes` を返す。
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

形式は、チェックポイントのファイルをテンソルに分解し、元のファイルに組み立て直す。形式を追加すると、`compress_file`、`decompress_file`、`load_records` がそのファイルを受け取るようになる。`CheckpointFormat` のサブクラスを作り、`kind`、`names`、`in_directory`、`frameworks` を設定し、`split` と `join` を実装して、`@register_format` で登録する。この形式は、テキストのヘッダのあとに一つの配列のバイト列が続く、NumPy の `.npy` ファイルを受け取る。クラスは空行を除いて 22 行である（行数は `examples/extend/README.md` に記録してあり、テストが確かめる）。

```{literalinclude} ../../../examples/extend/custom_format.py
:language: python
```

- `kind` はアーカイブのインデックスに保存され、`decompress_file` はそれで形式を見つける。そのため、一度決めたら変えないこと。登録済みの kind や名前のパターンを登録すると、`register_format` は `ValueError` を発生させる。
- `names` は、単独で指定されたファイルの `fnmatch` パターンである。`in_directory` は、`compress_dir` と `jabara compress DIR` がチェックポイントのディレクトリから取るファイルのパターンである。スケジューラの状態のように、チェックポイントがテンソルと並べて保存するファイルは含めないこと。
- `split` は `Split` を返す。中身は、`join` がバイト列を受け取る順に並べたテンソルと、それ以外に `join` が必要とする JSON の `source` で、`source` はアーカイブのインデックスに保存される。テンソル以外のバイト列を持つファイルの形式は、それを `remainder` として返せる。Jabara はそれをもう一つのテンソル `(remainder)` として常に可逆に保存し、`join` に返す。組み込みの `torch-zip` 形式は、`torch.save` のファイルの pickle と zip のヘッダをこの方法で保持する。
- `split` は、ファイルが持つコードを実行してはならない。この例は、Python のリテラルである `.npy` のヘッダを、コードを実行しない `ast.literal_eval` で読み、バイト列が pickle になる Python オブジェクトの配列は拒否する。
- テンソルがビット単位で同一に戻るとき、`join(split(f))` は `f` をバイト単位で同一に組み立て直さなければならない。同一に戻ったかどうかは `exact` が `join` に伝える。非可逆なコーデックがどれかのテンソルを保存したときは偽になり、独自のチェックサムを持つ形式は、`torch-zip` のように新しいチェックサムを書き込む。
- `jabara` コマンドが知っているのは組み込みの形式だけで、{doc}`../reference/formats` に各モジュールの大きさとともに一覧がある。自分のモジュールで登録した形式は、そのモジュールを import する Python のコードで、`compress_file`、`decompress_file`、`compress_dir`、`load_records` とともに使える。
