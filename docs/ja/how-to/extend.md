% translated-from: blob b83960fc9f07
# コーデックや形式を追加する

Jabara 本体を変更せずに、コーデック、Assigner、状態スキーマ、チェックポイントのファイル形式を追加できる。いずれも抽象基底クラスのサブクラスとして実装する。

リポジトリの `examples/extend/` には、コーデック、Assigner、状態スキーマの完全なサンプルスクリプトが 4 つある。各スクリプトはクラスを定義し、一時ディレクトリへアーカイブを書き出し、読み込んだ内容を検証する。リポジトリのテストスイートはこの 4 つをすべて実行する。チェックポイントのファイル形式は、組み込み形式とそのテストで説明する。

## コーデックを追加する

コーデックは、テンソルの 1 チャンクをバイト列へ符号化し、元へ復号する。`Codec` のサブクラスを作って `id` と `lossless` を設定し、`encode` と `decode` を実装して `@register_codec` で登録する。次の例は、各チャンクをバイトプレーンに分け、標準ライブラリの `lzma` で各プレーンを圧縮する。

```{literalinclude} ../../../examples/extend/custom_codec.py
:language: python
```

### 識別子と入力

- `id` は `<name>/<version>` の形式にする。アーカイブにこの ID が保存され、読み出し側は ID からコーデックを探す。ペイロード形式を変えたらバージョンを上げる。登録済みの ID を重ねて登録すると `register_codec` が `ValueError` を発生させるため、コーデックを登録するモジュールは 1 回だけインポートする。
- `meta` にはテンソルの dtype、形状、役割が入っており、コーデックはこれに応じて方式を選べる。`data` と `payload` は `memoryview` オブジェクトであり、`encode` は `bytes` を返す。
- `dtypes` には対応する dtype を指定する（絞らなければすべての dtype が対象になる）。`write_archive` は非対応の dtype をコーデック呼び出し前に `UnsupportedDtypeError` で拒否する。差分コーデックは内側のコーデックの dtype を検査しないため、`dtypes` を絞るコーデックは `encode` 内でも `UnsupportedDtypeError` を発生させる必要がある。

### 復号と並列実行

`decode` が返せる型は次の 3 つである。

- `bytes`
- 新しい `bytearray`
- 呼び出し側が所有する新規バッファ上の `memoryview`。1 次元で連続しており、符号なしバイト形式 `B` でなければならない。

それ以外の型や、ストライド付き・多次元・形式 `B` 以外の `memoryview`（`float32` 配列の `arr.data` など）を返すと、コーデック名を含む `TypeError` が発生する。

- 出力を `bytearray` や NumPy 配列に組み立てるコーデックは、そのまま返せば余分なコピーを避けられる。スレッドプール上ではチャンク全体のコピーが GIL を保持して並列実行を妨げるため、コピー回避の効果が大きい。
- 可逆なコーデックでは、長さが `meta.itemsize` の倍数であるすべてのチャンク（長さ 0 を含む）について、`decode(encode(x))` が `x` と同一のバイト列を返さなければならない。`decode` には返すべきバイト長が `raw_length` として渡される。
- Jabara は異なるテンソルのチャンクも含めてスレッドプール上で並列に符号化・復号するため、複数のスレッドが同じコーデックインスタンスを同時に呼び出すことがある。呼び出しごとの状態は `self` に持たせない。

### 非可逆圧縮と差分圧縮

- 非可逆なコーデックは `lossless = False` を設定し、同じペイロードが常に同じバイト列へ復号されるよう決定的に実装する。書き込みには `allow_lossy=True` が必要になる（{doc}`lossy` を参照）。
- 差分コーデックは `needs_ref = True` を設定し、ベーステンソルの対応するチャンクを `ref` として受け取る（{doc}`delta-checkpoints` を参照）。

`jabara` CLI が扱えるのは組み込みコーデックだけである。自作モジュールで登録したコーデックは、そのモジュールをインポートする Python コード内で、`write_archive`、`save_state`、`jabara.bench.compare` と組み合わせて使える。

## パラメータを持つコーデックを追加する

設定値を受け取るには、`frozen=True` と `extra="forbid"` を付けた pydantic の `BaseModel` として入れ子の `Params` クラスを宣言し、`self.params` から参照する。次の例は、標準ライブラリの `zlib` で各チャンクを圧縮し、圧縮レベルをパラメータとして受け取る。

```{literalinclude} ../../../examples/extend/codec_with_params.py
:language: python
```

- `Params` の全フィールドに既定値を設定する。`CodecChoice` でパラメータを省略すると既定値が使われる。
- `CodecChoice.params` は JSON オブジェクトであり、`CodecChoice` 生成時には検証されない。`write_archive` が選択結果からテンソルごとのコーデックを構築するときに `Params` で検証される。未知のフィールド名や型違いがあると `pydantic.ValidationError` が発生し、サンプルスクリプトは往復テストの後に両方を検証している。
- アーカイブのインデックスには、既定値を補った完全なパラメータがテンソルごとに保存されるため、読み出し側はインデックスだけでコーデックを構築できる。スクリプトは `archive.index_by_name` から `params` を読み出している。
- `Archive.open` は保存されたパラメータを `Params` で検査し、不正なアーカイブを `ArchiveFormatError` で拒否する。フィールド名の変更・削除や型変更を行うときは `id` のバージョンも上げ、旧アーカイブが旧コーデックで開けるようにする。
- クラス本体の `params: Params` は、`self.params` の型を型チェッカへ伝えるためだけに書く。

## Assigner を追加する

Assigner は各テンソルに `CodecChoice` を割り当てる。`Assigner` のサブクラスを作って `choose` を実装する。次の例は、モデルの重みをビット単位で同一に保ち、Adam のモーメントを 8 ビットのコードとして保存する。

```{literalinclude} ../../../examples/extend/custom_assigner.py
:language: python
```

`choose` はすべてのテンソルに対して呼ばれ、名前、dtype、形状、役割を含む `TensorMeta` を受け取る。非可逆なコーデックを選ぶ場合、その Assigner を使う箇所で `allow_lossy=True` を渡す。インスタンスは、スクリプトのように `assign=` で渡すほか、`compress_file`、`save_state`、`jabara.hf.attach` にも渡せる。`JabaraCheckpointIO` も `assign=` を受け取るが非可逆なテンソルは書き出さないため、この Assigner を渡すと `LossyNotAllowedError` が発生する。役割だけで割り当てるなら、自作クラスを書かずに `RoleAssigner` を使う（{doc}`choose-codecs` を参照）。

## 状態スキーマを追加する

状態スキーマは、入れ子の状態辞書における各テンソルのパスから役割を決める。`StateSchema` のサブクラスを作って `role` を実装する。次の例は、Adam とキー構成が異なる Adafactor の状態に役割を割り当てる。

```{literalinclude} ../../../examples/extend/custom_schema.py
:language: python
```

`path` はテンソルに至るキーとインデックスのタプルであり、`path[-1]` がテンソル自身のキーになる。このスクリプトは NumPy 配列の入れ子状態を平坦化し、`write_archive` でアーカイブを書き出す。PyTorch の状態では、{doc}`pytorch-loop` と同様にスキーマのインスタンスを `schema=` として `save_state` へ渡す。役割には任意の文字列を使えるため、`adafactor_row` のような独自役割を定義して `RoleAssigner` と組み合わせられる。

## チェックポイントのファイル形式を追加する

組み込みの形式モジュールはそれぞれ 97 行から 340 行である。

チェックポイントのファイル形式は、ファイルをテンソルへ分解し、元のファイルへ組み立て直す仕組みである。追加すると、`compress_file`、`decompress_file`、`load_records` でその形式を扱えるようになる。`CheckpointFormat` のサブクラスを作って `kind`、`names`、`in_directory`、`frameworks` を設定し、`split` と `join` を実装して `@register_format` で登録する。以下は NumPy の `.npy` ファイル（テキストヘッダの後に配列 1 つ分のバイト列が続く形式）に対する組み込み実装の全体である。`Npy` クラスは空行を除いて 23 行、ヘッダを読む補助関数 2 つがさらに 38 行である（テストが両方の行数を検査する）。

```{literalinclude} ../../_generated/format-entry.txt
:language: python
```

対応するテストは、`np.save` で書いたファイルを圧縮・復元し、バイト列を比較する。

```{literalinclude} ../../_generated/format-entry-test.txt
:language: python
```

### 形式の識別

- `kind` はアーカイブのインデックスに保存され、`decompress_file` が形式を特定するのに使うため、一度決めたら変えない。すでに登録済みの `kind` を登録すると `register_format` が `ValueError` を発生させる。ほかの形式とファイル名パターンが重なる場合も同様だが、どちらかが `claims` をオーバーライドしていれば登録できる。複数の形式が一致するファイルでは、`claims(head)` が先頭 128 バイトを受け取って自形式かどうかを返す。たとえば MindSpore の形式は protocol buffer で始まる `.ckpt` を担当し、zip の `.ckpt` は `torch-zip` が担当する。
- `names` は単独指定されたファイルに一致させる `fnmatch` パターンである。`in_directory` は `compress_dir` や `jabara compress DIR` がチェックポイントディレクトリから拾うパターンであり、スケジューラ状態のような非テンソルファイルは含めない。ディレクトリにはチェックポイントではない `.npy` データファイルが入っていることもあるため、`Npy` では `in_directory` を空にしている。

### 分割と復元

#### 分割結果とメタデータ

`split` は各テンソルのファイル内位置を `Span` として求め、`jabara.formats.splice.cut` へ渡す。`cut` はレコード、アーカイブのインデックスに保存する `source` メタデータ、残りのバイト列である `remainder` を返す。Jabara は remainder を `(remainder)` という追加テンソルとして常に可逆に保存する。`join` はこれらを `splice.join` へ渡してファイルを組み立て直す。形式側で `Split` を直接構築してもよい。

`join` が受け取る `source` は `split` が返したものであり、インデックスが付与する `kind` と `remainder` は含まない。`cut` の返した `source` に `split` で独自キーを足した場合は、`splice.join` を呼ぶ前に `join` で取り除く。`splice.join` は未知のキーを拒否する。
#### 埋め込みコードを実行しない

`split` はファイルに含まれるコードを実行してはならない。pickle は実行せずオペコードから分解する。形式が呼び出してよい unpickler は PyTorch の制限付き `torch.load(weights_only=True)` だけであり、`TorchZip` と同様、torch 2.10 以降かつ zip ヘッダで始まるファイルに限る。`Npy` は Python リテラル形式のヘッダを、コードを実行しない `ast.literal_eval` で読む。Python オブジェクト配列は pickle のため、バイト列を `uint8` として保持し、オブジェクトとして復元しない。
#### 完全な復元とチェックサム

すべてのテンソルがビット単位で同一に復元されるとき、`join(split(f))` は `f` をバイト単位で同一に再構築しなければならない。同一に復元されたかどうかは `exact` フラグで渡され、非可逆なコーデックを使ったテンソルがあれば偽になる。`join` は書き込み用に開かれた空ファイル `out` へ出力し、`exact` が真のときはシークも読み出しもせず先頭から末尾へ順に書く。`compress_file` は元ファイルを削除する前に、出力と元ファイルを比較する検証用の書き込み先へ `join` を実行するため、例外やバイト不一致があれば元ファイルが残る。`ArchiveFormatError` はファイル名を付けずに発生させる（Jabara が先頭に付与する）。

zip のように内部チェックサムを持つファイルでは、`Span.crc_at` と `Checksum` で位置を `cut` へ渡せば、非可逆復元後に `splice.join` がチェックサムを書き直す。インデックスにチェックサムを持つ TensorFlow シャードのように `join` で書き直せない場合は、その理由を `Split.lossless_only` に設定し、`compress_file` に非可逆コーデックを拒否させる。
#### テンソルを順に読み出す

`join` は各テンソルを `bytes` ではなく `TensorBytes`（`jabara.formats`）として受け取る。`len(tensor)` でバイト長を取得でき、1 回だけ反復すると、`join` が消費するタイミングで順に復号されたバッファ列が得られる。`out.writelines(tensor)` や `for part in tensor: out.write(part)` のように届いたバッファをそのまま書き出せば、テンソル全体をメモリに保持せずに済む（`splice.join` もこの方式である）。テンソル全体が一度に必要な場合は `tensor.read()` を呼ぶが、テンソルと同じ大きさのバッファを確保する。

`join` は 1 度に 1 つのスレッドからテンソルを順に読む必要がある。現在のテンソルを読み終える前に次のテンソルを取り始めることは可能で、未読分はメモリに保持される。読むスレッドは `join` を呼んだスレッドと別でもよいが、あるスレッドが現在のテンソルを読んでいる最中に別スレッドが次のテンソルを取るなど、2 スレッドからの同時読み出しはサポートしておらず `ValueError` が発生することがある。
#### 既存の実装を更新する

0.2.1 でシグネチャが `join(self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[bytes], out: Path, *, exact: bool)` から `join(self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[TensorBytes], out: BinaryIO, *, exact: bool)` に変わった。各テンソルを `bytes` として扱っていた 0.2.1 向けの `join` は、書き込み・連結・チェックサム計算・型変換の箇所で `TypeError` を発生させる（`bytes` との比較は単に偽になる）。バッファの逐次書き込みか `tensor.read()` に置き換え、`join` を直接呼ぶテストでは各バッファを `TensorBytes(data)` で包む。
#### 自作形式を使う

`jabara` CLI が扱うのは組み込み形式だけであり、{doc}`../reference/formats` に各エントリの規模とともに一覧がある。自作モジュールで登録した形式は、そのモジュールをインポートする Python コード内で、`compress_file`、`decompress_file`、`compress_dir`、`load_records` とともに使える。
