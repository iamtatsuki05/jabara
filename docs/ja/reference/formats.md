% translated-from: blob 0b5aef0cb7cf
# チェックポイントのファイル形式

形式は、チェックポイントのファイルをテンソルに分解し、元のファイルに組み立て直す。`jabara compress` と `compress_file` は下のどの形式のファイルも受け取り、アーカイブが可逆なら、`jabara decompress` はそれをバイト単位で同一に書き戻す。表は、形式のレジストリ `jabara.formats` から生成している。

- `safetensors`：JSON のヘッダはテキストとして保持し、すべてのテンソルを圧縮する。
- `torch-zip`：`torch.save` が zip の形式（PyTorch 1.6 以降）で書いたファイルなら何でも受け取る。テンソルのストレージをそれぞれ圧縮し、ストレージのまわりのバイト列（pickle と zip のヘッダ）は、もう一つのテンソル `(remainder)` として保持する。pickle は実行しない。各ストレージの dtype と大きさは、pickle のオペコードから読む。テンソルの名前と役割は `torch.load(weights_only=True)` から得る。ファイルが PyTorch の許可リストにないクラスを持つため、これが拒否するとき（DeepSpeed の ZeRO のオプティマイザ状態、`argparse.Namespace` を持つ Megatron-LM のチェックポイント、オブジェクトとして保存した Lightning のハイパーパラメータ）は、すべてのストレージの役割が `other` になり、コマンドは標準エラー出力に `jabara:` で始まる行を一つ出力する。それでもファイルは圧縮され、バイト単位で同一に復元される。役割で選ぶ Assigner は、このファイルに非可逆なコーデックを選ばない。
- `torch-zip` は、PyTorch 1.6 より前の旧形式の `torch.save` のファイルと、メンバーが圧縮された zip を拒否し、そのまま残す。
- チェックポイントのディレクトリでは、`compress` は Files の列にあるファイル名だけを取るので、`scheduler.pt`、`rng_state.pth`、`training_args.bin`、`scheduler.bin` はそのまま残る。単独で指定したファイルは、形式のパターンに合う名前なら何でもよい。`*.safetensors`、`*.pt`、`*.pth`、`*.bin`、`*.ckpt` である。
- 形式を追加するには、{doc}`../how-to/extend` を参照。二つ目の表は、組み込みの各形式のモジュールの大きさである。

```{include} ../../_generated/formats.md
```
