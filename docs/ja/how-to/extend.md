% translated-from: blob 403e8a5fdecf
# コーデック、Assigner、状態スキーマを追加する

コーデック、Assigner、状態スキーマの三つは、Jabara のほかの部分に手を加えずに差し替えられる。このガイドでは、それぞれを追加する方法を説明する。どれも抽象基底クラスのサブクラスである。四つの例は、クローンの `examples/extend/` にある完全なスクリプトである。各スクリプトは、クラスを定義し、一時ディレクトリにアーカイブを書き、読み込んだ内容を検査する。リポジトリのテストは、この四つのファイルをすべて実行する。

## コーデックを追加する

コーデックは、テンソルのチャンクを一つずつバイト列に変換し、元に戻す。`Codec` のサブクラスを作り、`id` と `lossless` を設定し、`encode` と `decode` を実装して、そのクラスを `@register_codec` で登録する。このコーデックは、各チャンクをバイトプレーンに分け、標準ライブラリの `lzma` で各プレーンを圧縮する。

```{literalinclude} ../../../examples/extend/custom_codec.py
:language: python
```

- `id` は `<name>/<version>` である。アーカイブがこれを保存し、読み出し側はこれでコーデックを見つける。ペイロードの形式を変えるときは、バージョンを変えること。`register_codec` は、すでに登録されている ID に対して `ValueError` を発生させるので、コーデックを登録するモジュールは、一度だけインポートされなければならない。
- `meta` は、テンソルの dtype、形状、役割をコーデックに伝える。コーデックは、これらから方式を選べる。`data` と `payload` は `memoryview` オブジェクトで、`encode` は `bytes` を返す。`decode` は、`bytes`、新しい `bytearray`、または新しいバッファの上にある符号なしバイトの `memoryview`（形式 `B`、連続した 1 次元）を返し、そのバッファは呼び出し側が所有する。出力を `bytearray` や numpy 配列に組み立てるコーデックは、コピーせずにそのまま返せる。スレッドプール上では、コピーの有無が速度を左右する。チャンク全体のコピーは GIL を保持したまま行われ、プールのスレッドは順番にしかコピーできないためである。Jabara は、結果を受け取る場所で検査する。これ以外の型、または 1 次元でない、形式が `B` でない、連続していない memoryview（たとえば `float32` 配列の `arr.data` や、飛び飛びのビュー）は、コーデックを指定した `TypeError` を発生させる。
- 可逆なコーデックは、長さが `meta.itemsize` の倍数であるすべてのチャンク（長さ 0 のチャンクを含む）について、`decode(encode(x))` から `x` と同じバイト列を返さなければならない。`decode` は、返すべきバイト列の長さ `raw_length` を受け取る。
- Jabara は、チャンクをスレッドプール上で符号化し、異なるテンソルのチャンクも同時に符号化する。そのため、複数のスレッドが、一つのコーデックのインスタンスを同時に呼び出すことがある。呼び出しごとの状態を `self` に持たせないこと。
- 非可逆なコーデックは、`lossless = False` を設定し、決定的でなければならない。同じペイロードは、常に同じバイト列に復号される。このコーデックでアーカイブを書くには、`allow_lossy=True` が必要になる（{doc}`lossy` を参照）。
- 設定を持つコーデックは、`Params` モデルを宣言し、`self.params` を読む。`Params` は、`frozen=True` と `extra="forbid"` を持つ pydantic の `BaseModel` である。差分コーデックは `needs_ref = True` を設定し、ベースのテンソルの同じチャンクを `ref` として受け取る（{doc}`delta-checkpoints` を参照）。

`jabara` コマンドが知っているのは、起動時に登録されているコーデック、つまり組み込みのコーデックだけである。自分のモジュールが登録したコーデックは、そのモジュールをインポートする Python のコード、たとえば `write_archive`、`save_state`、`jabara.bench.compare` で使える。

## パラメータを持つコーデックを追加する

コーデックは、設定を入れ子の `Params` モデルとして宣言し、`self.params` から読む。このコーデックは、標準ライブラリの `zlib` で各チャンクを圧縮し、圧縮レベルをパラメータとして受け取る。

```{literalinclude} ../../../examples/extend/codec_with_params.py
:language: python
```

- `Params` のフィールドには、すべて既定値を与える。`CodecChoice` がパラメータを省くと、既定値が使われる。
- `CodecChoice.params` は JSON オブジェクトで、`CodecChoice` はこれを検査しない。`write_archive` は、選択からテンソルごとにコーデックを作り、そのときに `Params` モデルがオブジェクトを検査する。未知の名前や型の違う値は、`pydantic.ValidationError` を発生させる。スクリプトは、読み込みの確認のあとで、この二つを試す。
- アーカイブのインデックスは、テンソルごとの全パラメータを、既定値を補って保存する。読み出し側は、インデックスからコーデックを作るので、呼び出し側からパラメータを受け取る必要がない。スクリプトは、`archive.index_by_name` から `params` を読む。
- クラス本体の `params: Params` は、`self.params` の型を型チェッカに伝えるだけである。

## Assigner を追加する

Assigner は、各テンソルの `CodecChoice` を選ぶ。`Assigner` のサブクラスを作り、`choose` を実装する。この例は、重みをビット単位で同一に保ち、Adam のモーメントをすべて 8 ビットのコードとして保存する。

```{literalinclude} ../../../examples/extend/custom_assigner.py
:language: python
```

`choose` は `TensorMeta` を見られるので、名前、dtype、形状、役割を使える。`choose` はすべてのテンソルに対して呼ばれる。非可逆なコーデックを指定する選択を返すなら、その Assigner を使う場所で `allow_lossy=True` が必要になる。インスタンスは、このスクリプトのように `assign=` として渡すか、`compress_file`、`save_state`、`jabara.hf.attach` に渡す。`JabaraCheckpointIO` も `assign=` を受け取るが、非可逆なテンソルは書かないので、この Assigner では `LossyNotAllowedError` が発生する。役割だけで選ぶなら、`RoleAssigner` が、クラスを書かずに同じことを行う（{doc}`choose-codecs` を参照）。

## 状態スキーマを追加する

スキーマは、各テンソルのパス（入れ子の状態のどこにあるか）から役割を決める。`StateSchema` のサブクラスを作り、`role` を実装する。この例は、Adam とはキーが異なる Adafactor の状態の役割を決める。

```{literalinclude} ../../../examples/extend/custom_schema.py
:language: python
```

`path` は、テンソルに至るキーとインデックスのタプルなので、`path[-1]` はテンソル自身のキーである。このスクリプトは、NumPy 配列の入れ子の状態を平坦化し、`write_archive` でアーカイブを書く。PyTorch の状態では、{doc}`pytorch-loop` のように、スキーマのインスタンスを `save_state` に `schema=` として渡す。役割は任意の文字列なので、新しいスキーマは `adafactor_row` のような役割を導入でき、`RoleAssigner` は、それらにコーデックを選べる。
