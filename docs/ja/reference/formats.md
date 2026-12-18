% translated-from: blob 6cdcb9b749e6
# チェックポイントのファイル形式

`jabara compress` と `compress_file` は形式レジストリ `jabara.formats` を使い、ファイル内のテンソルを特定する。可逆圧縮したファイルは `jabara decompress` でバイト単位で同一に復元できる。

## 圧縮の対象

ディレクトリを指定すると、`compress` は登録済みのファイル名だけを探す。たとえば Lightning や MindSpore の `*.ckpt`、TensorFlow のシャード（`*.data-?????-of-?????`）、`flax_model*.msgpack` が対象になる。`scheduler.pt`、`rng_state.pth`、`training_args.bin`、`scheduler.bin` はそのまま残る。

ディレクトリを指定した場合、同じ場所にあるデータセットや書き出し済みのモデルを誤って圧縮しないよう、対象のファイル名を限定している。NumPy、GGUF、HDF5、Keras、ONNX、Core ML、`flax_model*.msgpack` 以外の Flax msgpack ファイルは、パスを直接 `compress` に渡して圧縮する。対象の一覧は [ディレクトリの圧縮](cli.md#directory-patterns) を参照。

複数のファイルからなるチェックポイントでは、テンソルのバイト列を格納したファイルを個別に圧縮する。位置情報を記録した `.index` や `.onnx` はそのまま残す。圧縮したファイルの復元にはアーカイブだけがあればよい。

extra が必要なのは `hdf5` と `keras` だけで、ほかの形式は Python の標準ライブラリで読み込める。

## 対応形式と実装

最初の表は対応形式と未対応の理由を示す。次の表には形式ごとにクラスとモジュールの行数を示す。

```{include} ../../_generated/formats.md
```

## `safetensors`

JSON ヘッダをテキストのまま保持し、すべてのテンソルを圧縮する。safetensors の仕様にはあるが Jabara が型として持たない dtype（`F8_E4M3`、`F4`、`F6_E2M3`、`F6_E3M2` など）のテンソルは、役割 `other` の `uint8` バイト列として保持する。仕様外の dtype は拒否する。

## `torch-zip`

`torch.save` が zip 形式で書き出したファイル（PyTorch 1.6 以降）を対象にする。各テンソルのストレージを個別に圧縮し、pickle ストリームや zip ヘッダなどの周辺バイト列は `(remainder)` という名前の追加テンソルとして保持する。pickle は実行せず、オペコードを直接解析して各ストレージの dtype とサイズを読む。

テンソル名と役割は PyTorch の制限付き unpickler である `torch.load(weights_only=True)` から取得する。Jabara がこれを呼ぶのは、torch 2.10 以降で、zip ヘッダで始まるファイルに限られる。

PyTorch の許可リストにないクラスを含むために `torch.load(weights_only=True)` がファイルを拒否した場合、すべてのストレージに役割 `other` を割り当て、標準エラーに `jabara:` で始まる行を 1 行出力したうえで、バイト単位で同一に復元できるよう圧縮する。DeepSpeed ZeRO のオプティマイザ状態、`argparse.Namespace` を含む Megatron-LM のチェックポイント、オブジェクトとして保存した Lightning のハイパーパラメータなどがこれに該当する。この場合、役割に基づく Assigner は非可逆なコーデックを選ばない。
`torch-zip` は、ビッグエンディアンのホストで保存されたファイル（`byteorder` レコードが `big` のもの）について、すべてのストレージを役割 `other` の `uint8` バイト列として保持する。コーデックが値をリトルエンディアンとして解釈するのを防ぎつつ、ファイルはバイト単位で同一に復元する。

`torch-zip` は、PyTorch 1.6 より前の旧形式の `torch.save` ファイルと、メンバが圧縮された zip ファイルを拒否し、変更せずに残す。

## `npy` と `npz`

NumPy の配列ファイルと、`np.savez` または MLX の `mx.savez` が書き出した非圧縮 zip ファイルを対象にする。ヘッダはコードを実行しない `ast.literal_eval` で解析する。64 KiB を超えるヘッダは解析前に拒否する。なお `np.load` の既定では 10000 文字を超えるヘッダが拒否される。NumPy の上限である 64 次元を超える形状も拒否する。

Jabara が型として扱わない dtype（ビッグエンディアン、構造体、Python オブジェクト）の配列は役割 `other` の `uint8` バイト列として保持し、Python オブジェクトの配列は unpickle しない。

Fortran 順の配列は dtype と形状を保つが、バイト列が列順に並ぶため役割 `other` になる。

`np.savez_compressed` のファイルは拒否する。メンバを再び deflate して元のバイト列を再現できるのは、同一の zlib ビルドを使う場合に限られるからである。

## `gguf`

バージョン 2 と 3 の GGUF ファイルを `struct` のみで読み込む。ヘッダとメタデータはそのまま残す。浮動小数点数型と整数型のテンソルは dtype を保ち、量子化済みテンソルは役割 `other` の `uint8` バイト列として保持する。テンソルがなくメタデータのみのファイルは全体をそのまま保持する。

## `hdf5` と `keras`

Keras 3 の `.weights.h5` などの HDF5 ファイルと、それを格納した Keras 3 の `.keras` zip アーカイブを対象にする。どちらも各データセットの位置を取得するために `hdf5` extra（`h5py`）を必要とする。チャンク化、圧縮、外部、仮想の各データセットはバイト列が連続していないため拒否する。`optimizer/`（Keras 3）と `optimizer_weights/`（旧 Keras）の下にあるデータセットは役割 `other` になる。

## `onnx` と `onnx-data`

ONNX モデルとその外部データファイルを対象にする。モデルは `onnx` パッケージを使わず protocol buffer として読み込む。グラフの各 initializer の `raw_data` を圧縮し、グラフ本体やノード・サブグラフのテンソルなど残りの部分はそのまま保持する。外部データファイルは、`<model>.onnx` の隣に `<model>.onnx.data` または `<model>.onnx_data` の名前で置かれている場合に対象になる。各テンソルのオフセットとサイズは `<model>.onnx` から読み取る。

## `mindspore`

`mindspore.save_checkpoint` が書き出す `.ckpt` ファイルを、MindSpore を使わず protocol buffer として読み込む。PyTorch Lightning のように実体が zip である `.ckpt` は、先頭バイトの判定で引き続き `torch-zip` に振り分ける。MindSpore のオプティマイザ状態はテンソル名から役割を決める（`moment1.` は `adam_m`、`moment2.` は `adam_v`）。`crc_check=True` で保存したチェックポイントは末尾に MindSpore が検査する CRC-32 を持つため、可逆にしか圧縮しない。暗号化されたチェックポイントは拒否する。

## `tensorflow`

`<prefix>.data-00000-of-00001` の形式を持つ TensorFlow チェックポイントのデータシャードを対象にする。各テンソルの位置は隣の `<prefix>.index` から TensorFlow を使わずに読み取り、インデックス自体は変更せずに残す。インデックスは各テンソルの CRC32C を保持しており TensorFlow がそれを検査するため、シャードは可逆にしか圧縮しない。非可逆なコーデックで `compress_file(..., allow_lossy=True)` を呼ぶと `LossyNotAllowedError` が発生する。

## `coreml-weights`

`.mlpackage` 内の `Data/com.apple.CoreML/weights/` にある Core ML の ML プログラム用 `weight.bin` を対象にする。各 blob を、プログラムから参照されるオフセットを名前としたテンソルとして扱う。実体が zip である `weight.bin` は `torch-zip` に振り分ける。

## `flax-msgpack`

Hugging Face Flax モデルの `flax_model.msgpack` など、`flax.serialization.to_bytes` で書き出したファイルを msgpack も Flax も使わずに読み込む。各配列のバイト列を木構造上のパス（`params/dense/kernel`）で名付けたテンソルとし、周辺の msgpack バイト列はそのまま保持する。`opt_state` 以下の配列は役割 `other` になる。Flax がチャンクに分割した配列は、チャンクごとに一つのテンソルとして扱う。

## Orbax

Jabara は Orbax が保存した JAX チェックポイントを拒否する。Orbax 0.12 は OCDBT の有無にかかわらず、すべてのチャンクを zstd で圧縮済みである。

## ファイル形式を追加する

手順は {doc}`../how-to/extend` を参照。`safetensors` 以外は `jabara.formats.splice` でテンソルを切り出して元の位置に戻す。zip 系の形式は非圧縮メンバを読み出す処理を共有する。ONNX、MindSpore、TensorFlow は protocol buffer のワイヤ形式を読み出す処理を共有する。
