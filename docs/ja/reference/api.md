% translated-from: blob 32093b871a67
# Python API

Python の型、関数、アダプタの仕様を確認するためのページである。各項目は `src/jabara` の docstring とシグネチャから生成している。モジュールはコアの型から学習用アダプタの順に並ぶ。

## 型

```{eval-rst}
.. automodule:: jabara.types
```

## コーデック

```{eval-rst}
.. automodule:: jabara.codecs.base
.. automodule:: jabara.codecs.registry
.. automodule:: jabara.codecs.builtin
.. automodule:: jabara.codecs.delta
.. automodule:: jabara.codecs.quant
.. automodule:: jabara.codecs.zipnn
```

## 割り当て

```{eval-rst}
.. automodule:: jabara.assign
```

## 役割

```{eval-rst}
.. automodule:: jabara.schemas
```

## アーカイブ

```{eval-rst}
.. automodule:: jabara.container
```

## 入れ子の状態

```{eval-rst}
.. automodule:: jabara.skeleton
```

## torch の状態

```{eval-rst}
.. automodule:: jabara.torch
```

## ファイルとディレクトリ

```{eval-rst}
.. automodule:: jabara.files
.. automodule:: jabara.parts
.. automodule:: jabara.formats.base
.. automodule:: jabara.formats.registry
.. automodule:: jabara.formats.safetensors
.. automodule:: jabara.formats.torch_zip
.. automodule:: jabara.formats.splice
.. automodule:: jabara.formats.npy
.. automodule:: jabara.formats.gguf
.. automodule:: jabara.formats.hdf5
.. automodule:: jabara.formats.onnx
.. automodule:: jabara.formats.mindspore
.. automodule:: jabara.formats.tensorflow
.. automodule:: jabara.formats.coreml
.. automodule:: jabara.formats.flax_msgpack
```

## 比較

```{eval-rst}
.. automodule:: jabara.bench
```

## コマンドライン

```{eval-rst}
.. automodule:: jabara.cli
   :no-members:

.. autofunction:: jabara.cli.main
.. autoclass:: jabara.cli.Listing
```

## Hugging Face Trainer

```{eval-rst}
.. automodule:: jabara.hf
```

## PyTorch Lightning

```{eval-rst}
.. automodule:: jabara.lightning
```

## エラー

```{eval-rst}
.. automodule:: jabara.errors
```
