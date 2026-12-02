% translated-from: blob d19879e8c041
# チェックポイントのファイル形式

形式は、チェックポイントのファイルをテンソルに分解し、元のファイルに組み立て直す。`jabara compress` と `compress_file` は下の対応しているどの形式のファイルも受け取り、アーカイブが可逆なら、`jabara decompress` はそれをバイト単位で同一に書き戻す。表は、形式のレジストリ `jabara.formats` から生成していて、どのエントリも受け取らない形式とその理由も挙げる。

- `safetensors`：JSON のヘッダはテキストとして保持し、すべてのテンソルを圧縮する。
- `torch-zip`：`torch.save` が zip の形式（PyTorch 1.6 以降）で書いたファイルなら何でも受け取る。テンソルのストレージをそれぞれ圧縮し、ストレージのまわりのバイト列（pickle と zip のヘッダ）は、もう一つのテンソル `(remainder)` として保持する。ファイルは、pickle を実行せずにオペコードから分解する。各ストレージの dtype と大きさは、そのオペコードから読む。テンソルの名前と役割は、PyTorch の制限付き unpickler である `torch.load(weights_only=True)` から得る。Jabara がこれを呼ぶのは、torch 2.10 以降で、zip のヘッダで始まるファイルに限る。ファイルが PyTorch の許可リストにないクラスを持つため、これが拒否するとき（DeepSpeed の ZeRO のオプティマイザ状態、`argparse.Namespace` を持つ Megatron-LM のチェックポイント、オブジェクトとして保存した Lightning のハイパーパラメータ）は、すべてのストレージの役割が `other` になり、コマンドは標準エラー出力に `jabara:` で始まる行を一つ出力する。それでもファイルは圧縮され、バイト単位で同一に復元される。役割で選ぶ Assigner は、このファイルに非可逆なコーデックを選ばない。
- `torch-zip` は、PyTorch 1.6 より前の旧形式の `torch.save` のファイルと、メンバーが圧縮された zip を拒否し、そのまま残す。
- `npy` と `npz`：NumPy の配列のファイルと、`np.savez` が書くその zip（MLX の `mx.savez` も同じものを書く）。ヘッダは、コードを実行しない `ast.literal_eval` で読む。Jabara が扱わない dtype（ビッグエンディアン、構造体、Python オブジェクト）の配列は、役割 `other` の `uint8` のバイト列として保持し、Python オブジェクトの配列を unpickle することはない。Fortran 順の配列は、dtype と形状を保つが、バイト列が列の順に並ぶので役割は `other` になる。`np.savez_compressed` の `.npz` は拒否する。メンバーをもう一度 deflate して元のバイト列になるのは、同じ zlib のビルドを使うときだけだからである。
- `gguf`：バージョン 2 または 3 の GGUF ファイルで、`struct` だけで読む。ヘッダとメタデータはそのまま残す。浮動小数点数型と整数型のテンソルは dtype を保ち、量子化されたテンソルは役割 `other` の `uint8` のバイト列として保持する。テンソルがなくメタデータだけのファイルは、全体をそのまま保持する。
- `hdf5` と `keras`：Keras 3 の `.weights.h5` のような HDF5 ファイルと、それを含む Keras 3 の `.keras` の zip。`hdf5` extra（`h5py`）が必要で、`h5py` が各データセットのファイル内の位置を示す。チャンク化、圧縮、外部、仮想のデータセットは、バイト列が一か所にないので拒否する。`optimizer/`（Keras 3）と `optimizer_weights/`（旧 Keras）の下のデータセットの役割は `other` になる。
- `onnx` と `onnx-data`：ONNX のモデルと、その外部データのファイル。モデルは `onnx` パッケージを使わず protocol buffer として読む。グラフの各 initializer の `raw_data` を圧縮し、モデルの残り（グラフ、ノードとサブグラフのテンソル）はそのまま保持する。外部データのファイルは、`<model>.onnx` の隣にあって `<model>.onnx.data` または `<model>.onnx_data` という名前のときに取る。各テンソルがそのファイルのどこにあるかは、モデルが示す。
- `mindspore`：`mindspore.save_checkpoint` が書く `.ckpt` で、MindSpore を使わず protocol buffer として読む。zip である `.ckpt`（PyTorch Lightning）はこれまでどおり `torch-zip` が取る。Jabara は先頭のバイト列で二つを見分ける。MindSpore のオプティマイザの状態は、名前から役割を得る（`moment1.` は `adam_m`、`moment2.` は `adam_v`）。`crc_check=True` で保存したチェックポイントは、ファイルのそれ以外の部分の CRC-32 で終わり、MindSpore がそれを検査するので、可逆にしか圧縮しない。暗号化したものは拒否する。
- `tensorflow`：TensorFlow のチェックポイントのデータシャード `<prefix>.data-00000-of-00001`。テンソルの位置は、隣の `<prefix>.index` が示す。Jabara はこの表を TensorFlow を使わずに読み、インデックスはそのまま残す。インデックスは各テンソルの CRC32C を持ち、TensorFlow がそれを検査するので、シャードは可逆にしか圧縮しない。非可逆なコーデックで `compress_file(..., allow_lossy=True)` を呼ぶと `LossyNotAllowedError` になる。
- `coreml-weights`：Core ML の ML プログラムの `weight.bin` で、`.mlpackage` の `Data/com.apple.CoreML/weights/` にある。各 blob が一つのテンソルで、プログラムがそれを参照するオフセットで名前を付ける。zip である `weight.bin` は `torch-zip` が取る。
- `flax-msgpack`：Hugging Face の Flax モデルの `flax_model.msgpack` のように、`flax.serialization.to_bytes` が書いたファイル。msgpack も Flax も使わずに読む。各配列のバイト列が、木の中のパス（`params/dense/kernel`）で名付けたテンソルになり、そのまわりの msgpack はそのまま保持する。`opt_state` の下の配列の役割は `other` になる。Flax がチャンクに分けた配列は、チャンクごとに一つのテンソルになる。
- これらの形式は extra を必要としない。どれも標準ライブラリだけでファイルを読む。extra が必要な形式は `hdf5` と `keras` だけである。
- 複数のファイルからなるチェックポイントは、ファイルを一つずつ取る。テンソルのバイト列を持つファイル（TensorFlow のデータシャード、ONNX の外部データのファイル）を圧縮し、その位置を示すファイル（`.index`、`.onnx` のモデル）はそのまま残す。復元にはアーカイブだけがあればよい。
- チェックポイントのディレクトリでは、`compress` は各形式がディレクトリ用に挙げるファイル名だけを取るので、`scheduler.pt`、`rng_state.pth`、`training_args.bin`、`scheduler.bin` はそのまま残る。`*.ckpt`（Lightning または MindSpore）、TensorFlow のデータシャード `*.data-?????-of-?????`、`flax_model*.msgpack` は取る。`.npy`、`.npz`、`.gguf`、`.h5`、`.keras`、`.onnx`、Core ML の `weight.bin`、そのほかの `.msgpack` のファイルは、ディレクトリがデータやエクスポートしたモデルとして持つこともあるので、単独で指定したときだけ取る。単独で指定したファイルは、形式のパターンに合う名前なら何でもよい。`*.safetensors`、`*.pt`、`*.pth`、`*.bin`、`*.ckpt`、`*.npy`、`*.npz`、`*.gguf`、`*.h5`、`*.hdf5`、`*.keras`、`*.onnx`、`*.onnx.data`、`*.onnx_data`、`*.data-?????-of-?????`、`weight.bin`、`*.msgpack` である。
- 形式を追加するには、{doc}`../how-to/extend` を参照。二つ目の表は、各形式のクラスとモジュール全体の大きさである。`safetensors` 以外はテンソルを切り出して戻す `jabara.formats.splice` を共有し、zip の形式は、格納されたまま（stored）の zip のメンバーを読む部分を、ONNX、MindSpore、TensorFlow の形式は protocol buffer のワイヤ形式を読む部分を共有する。Orbax が書く JAX のチェックポイントは引き続き拒否する。Orbax 0.12 が書くファイルでは、OCDBT の有無にかかわらず、すべてのチャンクが zstd で圧縮されているからである。

```{include} ../../_generated/formats.md
```
