% translated-from: blob 0923a15cee66
# コマンドライン

`jabara` コマンドは、チェックポイントの圧縮、復元、一覧表示、検証、分割、結合、比較を行う。`PATH` はチェックポイントのファイルまたはディレクトリである。下のコマンドごとの節は、引数パーサから生成している。

## コマンド

```{include} ../../_generated/cli.md
```

## ファイルとディレクトリ

### ファイルの圧縮

単一ファイルに対する `compress` は、次の拡張子・名前を受け付ける。

- safetensors・PyTorch: `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.ckpt`
- NumPy・GGUF: `*.npy`, `*.npz`, `*.gguf`
- HDF5・Keras: `*.h5`, `*.hdf5`, `*.keras`
- ONNX: `*.onnx`, `*.onnx.data`, `*.onnx_data`
- その他: `*.data-?????-of-?????`, `weight.bin`, `*.msgpack`

同じディレクトリに `<name>.jbr` を書き出す。リンクされたファイルは拒否する。

(directory-patterns)=
### ディレクトリの圧縮

ディレクトリに対する `compress` は、次の名前に一致する通常ファイルだけを処理する。

- Safetensors: `*.safetensors`
- PyTorch: `optimizer.pt`, `optimizer.bin`, `pytorch_model*.bin`, `*.ckpt`
- Megatron / DeepSpeed: `mp_rank_*_model_states.pt`, `*_optim_states.pt`, `model_optim_rng.pt`
- TensorFlow: `*.data-?????-of-?????`
- Flax: `flax_model*.msgpack`

再帰せず、ほかのファイルには触れない。これらのファイルを書き出すフレームワークの一覧は {doc}`formats` にある。アーカイブが可逆なら、`decompress` は各ファイルをバイト単位で同一に書き戻す。

`model-00001-of-00002.safetensors` のような分割モデルのファイルはそれぞれ個別のアーカイブになり、`model.safetensors.index.json` はそのまま残る。対象ファイルが一つもないディレクトリはエラーになる。

### ファイルの復元

単一ファイルに対する `decompress` は `*.jbr` を受け取り、`.jbr` 接尾辞を除いた名前で書き出す。既存のファイルへの上書きは拒否する。ディレクトリに対しては、リンクされていないすべての `*.jbr` ファイルを復元する。

### リンクされたファイル

`compress` と `decompress` はリンクされたファイル（シンボリックリンク、およびハードリンクが 2 つ以上あるファイル）に触れない。

置き換えてもデータが別名の下に残るため空き容量が増えず、Hugging Face hub のスナップショットのようにリンクで構成された配置も壊れてしまう。

同じディレクトリ内の別チェックポイントファイルを指すシンボリックリンクにも触れないが、リンク先自体は圧縮されるため、`decompress` でリンク先を復元するまでリンクは切れた状態になる。`compress` は常にリンクされたファイルを飛ばす。

`decompress --keep` はアーカイブを読み出すだけで何も削除しないため、リンクされたアーカイブからも通常どおり復元でき、復元したファイルにアーカイブのパーミッションビットを引き継ぐ。

- ディレクトリ、`--recursive`、`--dry-run` では、リンクされたファイルごとに標準エラーへ 1 行出力し、ほかのファイルは通常どおり処理する。出力は `jabara: <path>: is a symbolic link; left alone` または `jabara: <path>: is one of <n> hard links to its data; left alone` である。

- ディレクトリ内のチェックポイントファイルがすべてリンクである場合、`compress` はそれらの行を出力したあと `jabara: <dir>: no checkpoint files to compress, only links to them, which compress leaves alone` を出力し、終了ステータス 1 で終了する。

  `--recursive` でサブディレクトリにリンクファイルしかない親ディレクトリでは `jabara: <parent>: no checkpoint directories to compress, only directories of links to checkpoint files, which compress leaves alone` を出力する。

  `decompress` でアーカイブがすべてリンクであるディレクトリでは `jabara: <dir>: no archives to restore, only links to them, which decompress leaves alone` になる。

  `--recursive` では `decompress` も `compress` と同様に該当チェックポイントを各行と合計から除外し、ほかに何もない親ディレクトリでは `jabara: <parent>: no checkpoint directories to restore, only directories of linked archives, which decompress leaves alone` を出力する。

- リンクされたファイルを `compress` に、または `--keep` なしの `decompress` に単独で指定すると、`jabara: <path>: is a symbolic link; compress and decompress leave such a file alone` を出力して終了ステータス 1 で終了する。

- 最初の部品か後続の部品かを問わず、部品のいずれかがリンクである分割アーカイブは、リンクされたアーカイブとして扱う。`--keep` なしの `decompress` はすべての部品を削除するため、リンクされた部品のリンク先が取り残される。エラー行には最初のリンク部品が示され（`jabara: <archive>.002: is a symbolic link; left alone`）、`compress` はそのようなアーカイブを置き換えない。`verify` と `decompress --keep` は通常どおり読み出す。

- シンボリックリンクの先のデータを圧縮するには、リンク先のパスかそのコピーを指定する。ハードリンクではデータへのどのパスもリンクなので、コピーしか使えない。`ls`、`verify`、`bench`、`decompress --keep`、`--base` はいずれもリンクをたどって読み出す。

- アーカイブを持たないリンク済みチェックポイントファイルを含む `--base` ディレクトリは、`compress` がそのファイルのアーカイブを作成できないため拒否する。メッセージは `jabara: <dir>: base directory holds <names> without an archive, and compress leaves a linked file alone; put a copy of its target in its place and compress it first` である。

- リンクされた差分アーカイブは削除されずに残るため、ベースを必要とし続ける。

  `--keep` なしの `decompress` は、ディレクトリでも `--recursive` でも、リンクされた差分アーカイブが参照するアーカイブの削除を復元開始前に拒否する。

  メッセージは `jabara: <path>: <archives> are linked delta archives, which decompress leaves alone, written against archives that this would delete; nothing was restored; pass --keep` である。

  そのアーカイブへのシンボリックリンクはアーカイブ削除後に切れるため、コピーの代わりにはならない。

### ファイルの権限

Linux と macOS では、アーカイブは置き換えるファイルのパーミッションビットを受け継ぐ（分割アーカイブではすべての部品）。`decompress` も `gzip` と同様に、復元ファイルへアーカイブのビットを戻す。

`export-weights` は safetensors アーカイブの復元時は同じ挙動をとり、それ以外のアーカイブからは通常の既定パーミッションで新規ファイルを作成する（既存の `OUT` は拒否する）。

一時ファイルは最終ビットを付与するまで所有者のみ読み取り可能な権限で作られるため、所有者だけが読めるチェックポイントは実行中もその権限が保たれる。`split` と `join` は変更対象のアーカイブのビットを保持する。

FAT や SMB のマウントのようにモード変更を許さないファイルシステムでは、メッセージを出さずにファイルシステムのモードがそのまま使われる。

### 元ファイルとアーカイブの併存

ファイルを変更する前に、`compress`、`decompress`、およびディレクトリに対する `bench` は、自身のアーカイブと並んでいるファイル（`model.safetensors` と `model.safetensors.jbr` など）を拒否する。

メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, which may differ; nothing was changed; to see which to keep, run jabara compress --dry-run --keep <path>, with --base for a delta archive` である。

`<path>` はそのまま貼り付けて実行できるよう、必要に応じてシェル向けに引用符で囲まれる。`--base B` を指定した場合は、末尾が `run jabara compress --dry-run --keep --base B <path>` に変わる。

`decompress` は単一のアーカイブを指定した場合も同じように拒否する。ファイルが新しい保存結果である可能性も、アーカイブが破損している可能性もあるため、メッセージが一方の削除を勧めることはない。

まず `jabara compress --dry-run --keep <file>`（差分アーカイブなら `--base` を追加）を実行して組を確かめる。このコマンドは何も変更せず、ファイルの種類を問わずアーカイブをメモリ上で復号してファイルと比べる。

`<file>: skipped, already compressed` を出力して終了ステータス 0 になれば、アーカイブからファイルが完全に復元できるため、ファイルを削除しても失うものはない。そうでなければ、判明した内容と対処手順が出力される。

ディレクトリに対して同じコマンドを実行した場合に検査するのは `compress` がディレクトリ走査で対象にするファイルだけなので、`x.npy` と `x.npy.jbr` のような組は無視される。

- `compress --keep` は各ファイルをアーカイブの隣に残すため、再実行時に拒否するのはアーカイブがファイルを再現できない場合だけである。判定はファイル名だけに頼らず、`verify` と同様にアーカイブをメモリ上で復号し、サイズと CRC-32 チェックサムをファイルと比較して行う。拒否メッセージは唯一の正しいコピーを失わないよう、次のどの状況に当たるかを示す。
  - アーカイブは復号できるが、ファイルとバイト列が異なる。

    圧縮後にファイルが変更された場合（保存中のクラッシュで途中切断されたり空になったりした場合など）に起き、アーカイブには以前の内容が残っている。

    メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and <file> is not what was compressed: the archive restores <n> bytes with CRC-32 <c>, not the <m> bytes with CRC-32 <d> of the file; the archive still holds what was compressed, so delete neither until you have compared them (copy the archive to an empty directory and run jabara decompress there)` である。

    両者を比較するまでどちらも削除しないこと。
  - アーカイブが必要とするベースが欠けているか一致しない（アーカイブでないファイルや分割アーカイブの 2 番目以降の部品を渡した場合を含む）。

    ファイルやディレクトリでは `--base` を渡し、`--recursive` ではベースを含むチェックポイントを親ディレクトリに戻す。

    メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and the archive cannot be checked without its base: <why>; pass --base with the archives it was written against`、`--recursive` では `...; compress that checkpoint on its own with --base, or put the checkpoint that holds its base back in the parent` である。

    `<why>` には `base <name> (index crc <c>) is missing or changed` や `<part> is part <n> of <m> of a split archive, and a split base is given by its first part, the .jbr file` などが入る。

    その分割セットの最初の部品が隣にあり、記録されたベースと一致する場合は、`the .jbr file` の代わりにそのファイル名が示される。
  - 記録されたベースはアーカイブだが破損している（`--base` や `--recursive` でインデックスが破損したベースを含む）。

    メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and its base is damaged: <why>; the archive cannot be checked until an intact copy of that base is back in its place; delete neither` であり、`<why>` にはチェックサム不一致などベース自身のエラーが入る。

    ベースが元に戻るまで、ファイルとアーカイブのどちらが正しいかは判別できない。
  - アーカイブが破損している（`<why>` に読み出し側のエラーが入る）、リンクである（`the archive is a symbolic link, which decompress leaves alone`）、または非可逆であるためアーカイブから復元できない。

    このとき Jabara はアーカイブを復号せず、`compress` と同様にファイルを分解してアーカイブのインデックス（各チャンクのチェックサムとテンソル以外のバイト列）と比較する。

    `<why>` にはアーカイブのエラーに続けてファイルについて判明した内容が入り、次の四つのケースに分かれる。
    - ファイルが圧縮時の内容と一致し、正しいコピーである。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back: <why>; the file is what was compressed, so remove the archive to compress the file again` である。
    - ファイルが圧縮時の内容と一致しない。

      インデックスの記録と異なる（`<file> is not what was compressed: tensor <name> differs` や `it differs outside its tensors`）か、同じ種類のファイルから作られたアーカイブであるにもかかわらずファイルを読めない（保存中のクラッシュで途中切断されたり空になったりした場合など）。

      メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and neither gives the checkpoint back: <why>; delete neither, and get the checkpoint from another copy` である。

      アーカイブを削除すると変更または破損したファイルだけが残り、アーカイブには損傷していないテンソルが残っている可能性がある。
    - ファイルを比較できない。

      アーカイブのインデックスが破損している、アーカイブが非可逆である、ファイルを分解するとアーカイブの記録と異なるテンソルになる（torch なしで torch ファイルを読んだ場合）、または形式が一致しない（`compress` も拒否する `np.savez_compressed` ファイルなど。

      この場合 `<why>` は形式エラーをそのまま引用する）のいずれかである。

      メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back, nor can the file be compared with what was compressed: <why>; delete neither until you have checked the file another way: removing the archive would leave it as the only copy` である。
    - ファイルの形式が必要とするパッケージがインストールされていないため調べられない。

      必要なパッケージ名は `<why>` に示される。

      メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back, and the file cannot be examined here: <why>; install that package and run again; delete neither until then` である。

- ディレクトリ内のすべてのファイル、または指定したファイルに一致する有効なアーカイブがすでにある場合、`compress --keep` は `<path>: skipped, already compressed` を出力して何も変更せず、終了ステータス 0 で終了する。一部のファイルにだけ一致するアーカイブがあるディレクトリでは残りのファイルだけを圧縮し、既存の組は実行が失敗してもそのまま残る。

### 失敗時の復旧

ディレクトリに対する `compress` と `decompress` はディレクトリ単位で原子的である。まずすべての出力を書き出して検証し、`--keep` がない場合に限ってその後で入力を削除する。1 ファイルでも失敗すると、その実行で書いた出力を削除し、すべての入力をそのまま残す。

### 一覧と検証

`ls` と `verify` はアーカイブまたはディレクトリを受け取る。ディレクトリではすべての `*.jbr` ファイルを読み出し、アーカイブがないディレクトリはエラーになる。

### ベースアーカイブ

`compress`、`decompress`、`verify` では、`PATH` がファイルかディレクトリかにかかわらず、`--base` に以前のチェックポイントのアーカイブまたはディレクトリを指定できる。

ディレクトリを指定した場合、各テンソルはそのディレクトリ内のいずれかのアーカイブにある同名テンソルとの差分として符号化される。そのディレクトリに未圧縮のチェックポイントファイルが残っていてはならない。

`compress --base` で作成したアーカイブの `decompress` と `verify` には、ベースアーカイブを含む `--base` が必要である。

一致しないアーカイブを指定すると `<archive>: written against base '<name>' (index crc <c>), got '<path>' (index crc <d>)` で失敗する。

`bench` の `--base` は、`bench` が読み込める任意の種類のパスを受け取る。

### 分割と結合

`compress --part-size SIZE` と `compress --parts N` は各アーカイブを複数の部品ファイルに分けて書き出し、`split` と `join` は既存のアーカイブを変換する。

最初の部品はアーカイブ名（`model.safetensors.jbr`）のままで、後続の部品は隣に `model.safetensors.jbr.002`、`.003` のように配置される。

アーカイブを受け取るすべてのコマンドは、最初の部品またはそれを含むディレクトリを受け取り、全部品を 1 つのアーカイブとして読み出す。`decompress` は `--keep` がない限りすべての部品を削除する。

配置の詳細とコマンド例は {doc}`../how-to/split-archives` にある。

- `SIZE` は整数と任意の単位の組である。`KB`、`MB`、`GB`、`TB` は 1000 のべき乗、`KiB`、`MiB`、`GiB`、`TiB` は 1024 のべき乗、`B` または単位なしはバイト数を表す。単位の大文字・小文字は区別しない。各部品は 52 バイトのヘッダを含めて `SIZE` バイト以下に収まる。`--parts N` はほぼ同じサイズの部品をちょうど `N` 個作り、`N` は 2 以上である。

- 分割位置はチャンクの境界に限られるため、チャンクが途中で切られることはない。最大チャンクやインデックスより小さい `SIZE`、または分割可能な箇所より大きい `N` を指定すると、何も変更せずエラーになる。`SIZE` 以下に収まるアーカイブは単一ファイルのまま残る。

- `split` と `join` は再符号化を行わず、`join` は元のアーカイブをバイト単位で同一に戻す。

  どちらもアーカイブまたはディレクトリを受け取る。

  ディレクトリですでに目的の状態にあるアーカイブは `<path>: skipped, already split` または `<path>: skipped, not split` を出力し、そのようなファイルを単独で指定した場合は終了ステータス 1 で終了する。

  全部品を一時名で書き出して最初の部品を最後にリネームするため、半端に分割・結合された状態にはならない。ディレクトリ処理で失敗しても、それより前のアーカイブは完了したまま残る。

- `split` と `join` は、`compress` がリンクファイルを飛ばすのと同様に、リンクされたアーカイブに触れない。

  置き換えるとリンクが壊れるか、データの重複コピーが残るためである。ディレクトリでは、変更対象となるリンク済みアーカイブごとに標準エラーへ 1 行出力する。

  行には `split` ではアーカイブ名、`join` では最初のリンク部品名が入り、`jabara: <path>: is a symbolic link; left alone` の形式になる。

  ほかのアーカイブは通常どおり処理され、すでに目的の状態にあるアーカイブには `skipped` 行が出力される。

  すべてのアーカイブがリンクのため飛ばされた場合は、`jabara: <dir>: no archives to split, only links to them, which split leaves alone`（`join` では `... to join ..., which join leaves alone`）を出力して終了ステータス 1 で終了する。

  単独で指定した場合は `jabara: <path>: is a symbolic link; split and join leave such a file alone` を出力して何も変更せず終了ステータス 1 で終了する。

  リンク先のデータを分割・結合するには、リンク先ファイルかそのコピーを指定する。

- 分割アーカイブを開くとすべての部品を検査する。部品の欠落、配置誤り、サイズ不足・超過、別アーカイブの部品混入があると `ArchiveFormatError` となり、`jabara:` 行を 1 行出力して何も変更せず終了ステータス 1 で終了する。部品のパスに既存のファイルがあっても上書きされない。

- `compress --dry-run` は読み込むファイルだけを表示する。部品サイズは符号化後にしか決まらないため、部品ファイルは表示しない。

### 重みの書き出し

`export-weights` は役割が `weight` のテンソルを safetensors ファイルへ書き出す。

- safetensors ファイルのアーカイブでは、FP8 のように役割 `other` の生バイト列として保持したテンソルを含め、元のファイルとバイト単位で同一に出力する。

- それ以外のアーカイブでは、役割が `weight` のテンソルだけを書き出し、残りは省く。`save_state` と `WeightsSchema` で作ったアーカイブには `weight` テンソルしか入っていない。

- `compress` はパスから torch ファイルにオプティマイザの役割を割り当てるため、モデルの `state_dict` のテンソルには役割 `other` が付く。`export-weights` はそのアーカイブを拒否し、`jabara: model.pt.jbr: no tensors with role 'weight'` を出力して終了ステータス 1 で終了する。`optimizer.pt` のアーカイブも同じである。

- `OUT` はすでに存在していてはならない。

- `export-weights` は `--base` を受け取らないため、差分アーカイブは読み出せない。

### コーデックの比較

`bench` はアーカイブ、`compress` が受け付けるファイル、またはディレクトリを読み込む。ディレクトリでは `compress` が対象にするファイル（リンクされたファイルを含む）とすべての `*.jbr` ファイルを読み込み、各テンソル名の先頭にファイル名と `/` を付ける。アーカイブは復元後のファイル名で扱うため、圧縮済みディレクトリと未圧縮ディレクトリでテンソル名が一致する。ファイルとそのアーカイブが共存するディレクトリはエラーになる。`bench` は差分アーカイブを読み出せない。

## チェックポイントの親ディレクトリ

`compress`、`decompress`、`verify`、`ls` は `--recursive` を受け取る。このとき `PATH` は Hugging Face `Trainer` の `output_dir` のような親ディレクトリであり、コマンドはその中のチェックポイントを順に処理する。

### チェックポイントの探索

チェックポイントディレクトリとは、`compress` がディレクトリ走査で対象にする通常ファイル、または `*.jbr` アーカイブを直下に持つディレクトリである。

直下の該当サブディレクトリを名前の自然順（`checkpoint-200` が `checkpoint-1000` より前）に並べ、`PATH` 自身も該当すれば末尾に加える。

`best` のような名前は `checkpoint-*` より前に並び、`--delta` で最初のチェックポイントになるため、順序は `--dry-run` で確認すること。走査は一階層のみで、隠しディレクトリとディレクトリへのシンボリックリンクは飛ばす。

チェックポイント以外のファイルには触れない。Python では `jabara.files.checkpoint_dirs(path)` が同じ一覧を返す。

`--recursive` なしで、直下に処理対象ファイルのない `PATH` を渡すとエラーになる。エラーメッセージには見つかったチェックポイントサブディレクトリの一覧と、`--recursive` の案内が入る。

### 進行と再実行

`compress` と `decompress` はチェックポイントを一つずつ原子的に処理し、最初の失敗で停止する。完了済みのチェックポイントはそのまま残るため処理の進行に合わせてディスク容量が空き、失敗したチェックポイントとそれ以降は元のまま残る。

コマンドは `jabara: <checkpoint>: <error>; stopped there: <k> checkpoints done or skipped before it, this one and <n> after it left as they were` を出力して終了ステータス 1 で終了する。

変更を始める前に、いずれかのチェックポイントに自身のアーカイブと並んだファイルがあれば拒否する。

処理が不要なチェックポイントは `<dir>: skipped, already compressed`（`decompress` では `already decompressed`）を出力し、エラーにはならない。停止後は同じコマンドを再実行すれば再開できる。

`--keep` では、すべてのファイルに内容を再現できるアーカイブがある場合のみ完了済みとみなす。確認のために残したアーカイブをすべて復号し、残した元ファイルもすべて読み込む（`verify` と同程度の時間がかかる）ため、残したチェックポイントが増えるほど再実行に時間がかかる。

### 変更のプレビュー

`compress --dry-run` は任意の `PATH` で使え、何も変更せずに実際の実行が処理するファイルとディスク上のサイズを出力する。

ファイルの中身を解析せずに済む事前検査（ファイル名、複数形式で共通する拡張子の先頭バイト、リンクファイル、自身のアーカイブと並んだファイル、`--base` アーカイブのインデックス、`--delta` 時の最初のチェックポイントのアーカイブ）は実際の実行と同様に実施する。

形式の解析やテンソルの読み出しは行わないため、後で形式検査に失敗するファイルも `would compress` と表示され、実際の実行時に失敗する（ディレクトリではそのチェックポイント全体が中止される）。

途中切断されたファイル、`np.savez_compressed` ファイル、旧形式の `torch.save` ファイル、インデックスが欠けた TensorFlow シャード、モデルが欠けた ONNX データファイル、h5py 未導入時の HDF5 ファイルなどが該当する。

唯一の例外は `--keep` で、アーカイブの隣にあるファイルごとにアーカイブを復号し、ファイルを読んで完了済みかどうかを判定する。

### 差分チェックポイント

`compress --recursive --delta first` は自然順の最初のチェックポイントを完全なアーカイブとして圧縮する。すでに完全なアーカイブだけを持つ場合はそのまま使う。`PATH` 自身を含むほかのすべてのチェックポイントは、その最初のチェックポイントに対する差分として圧縮する。最初のチェックポイントに差分アーカイブが含まれている場合は拒否する。

`compress --recursive --delta previous` は 2 番目以降の各チェックポイントを直前のチェックポイントに対する差分として圧縮し、連鎖を作る。以前に圧縮したチェックポイントは変更しないため、後続の実行では新しいチェックポイントが末尾のチェックポイントに連なる。

位置 *k* の復元にはテンソルごとに *k* 個のアーカイブを復号する必要があり、連鎖内のアーカイブを一つでも失うとそれ以降のチェックポイントは復元できなくなる。

任意のチェックポイントがいつでも必要になりうる場合は `first` を、古いチェックポイントをめったに読まずディスク容量を優先する場合は `previous` を使う（測定値はハウツーガイドにある）。

`--delta` は `--recursive` が必須で `--base` とは併用できず、`--recursive` と `--base` の併用も使い方のエラーになる。

`decompress --recursive` と `verify --recursive` は、差分アーカイブに記録されたインデックスの CRC-32 を手がかりに、周辺の場所（アーカイブ自身のディレクトリとそのサブディレクトリ、親ディレクトリ内の兄弟ディレクトリ、親ディレクトリ自身）からベースを探す。

隠しディレクトリとディレクトリへのシンボリックリンクは除く。記録されたファイル名は CRC が同じアーカイブが複数ある場合の判別にのみ使うため、名前変更や移動をしたベースも見つかる。CRC が同じ二つについては、その位置から自身のベースを見つけられない側を飛ばす。

インデックスを開けないベースは `<archive>: base <name> (index crc <c>) is damaged: <reason>` として報告する。

`decompress --recursive` は差分アーカイブを含むチェックポイントを依存先より先に復元するため、連鎖では末尾から先頭へ向かって処理する。復元を始める前にすべての連鎖をたどってベースを検査する。

連鎖のさらに先にあるアーカイブが欠けている場合は、二つのアーカイブを挙げて `<archive>: <owner>: base <name> (index crc <c>) is missing or changed` と報告する。

`--keep` なしでチェックポイントディレクトリまたは単一アーカイブを `decompress` するとき、削除対象のアーカイブに依存する差分アーカイブが残る場合は、何も変更せずに拒否する。

探索範囲は同一ディレクトリとそのサブディレクトリ、親ディレクトリ内の全兄弟ディレクトリ（隠しディレクトリとリンクを含む）、および親ディレクトリ自身で、インデックスが開けないベースも対象に含める。

その範囲内の別箇所にベースのコピーがある場合、残るベースからそのコピーを完全に復元できるときに限って削除を許可する。確認のため、`verify` と同様にコピー全体を復号して検査する。

検査に失敗したコピーは拒否メッセージの末尾に `; the copy <copy> does not count, since it does not restore: <reason>` と付記される。依存するチェックポイントを先に復元するか、`--keep` を渡すこと。

`decompress --recursive` も、リンクされたアーカイブや復元対象外のチェックポイントにあるアーカイブなど、残存する差分アーカイブに対して同じ検査を行う。

ベースが親ディレクトリの外にある差分アーカイブがあると `decompress --recursive` は停止するため、そのチェックポイントだけを `--base` 付きで復元する。

### 必要なベースの保持

`--delta` で圧縮した親ディレクトリでは、後続のチェックポイントが圧縮されたままの間、以前のチェックポイントを削除したり移動したりしてはならない。`jabara.hf.attach(trainer, delta="first")` は `first` と同じ配置を書き出し、`Trainer` が古いチェックポイントをローテーションするときも最初のチェックポイントを残す。

### 比較の制限

`bench` はすべてのテンソルをメモリに読み込むため、親ディレクトリでメモリ使用量が増大するのを防ぐ目的で `--recursive` を受け付けない。

## 出力

サイズはファイルサイズではなくテンソルのバイト数を示す。`<raw>` は非圧縮テンソルのバイト数、`<stored>` は符号化済みチャンクのバイト数である。割合は `100 * stored / raw` を小数第 1 位まで表示し、`raw` が 0 のときは `empty` になる。

`<path>` はプラットフォームのパス区切り文字で出力される。Linux と macOS では `ckpt/model.safetensors.jbr`、Windows では `ckpt\model.safetensors.jbr` となる。このドキュメントの例では `/` を使う。

- `compress` はアーカイブごとに `<path>: <raw> -> <stored> bytes (<p>% of original)` を 1 行出力する。

- `decompress` は復元した各ファイルのパスを出力する。

- `--recursive` を付けた `compress` と `decompress` は、ファイルごとの通常行に続けてチェックポイントごとに `<dir>: <n> archives, <raw> -> <stored> bytes (<p>% of original)` を出力し、最後に `total: <k> checkpoints, <s> skipped, <raw> -> <stored> bytes (<p>% of original)` を出力する。

  `<k>` は見つかったチェックポイント総数、`<s>` は飛ばした数である。`decompress` は復元前にアーカイブからサイズを取得する。

- `compress --dry-run` はファイルごとに `<path>: would compress, <n> bytes on disk` を出力し、末尾に `total: <n> files, <size> bytes on disk` を出力する。

  `--recursive` ではチェックポイントごとに `<dir>: <n> files, <size> bytes on disk`（`--delta` では末尾に `, delta against <base>` が付く）も出力し、末尾が `total: <k> checkpoints, <s> skipped, <n> files, <size> bytes on disk` になる。

- `ls` はアーカイブごとに `<path>: <n> tensors, <raw> -> <stored> bytes (<p>% of original)` を出力し、続けてテンソルごとに名前、dtype、形状、役割、コーデック、サイズを 1 行ずつ出力する。`ls --json` は `--recursive` 時も含め、`path` と `tensors` のキーを持つオブジェクトの JSON 配列を出力する。

- `verify` はアーカイブごとに `ok <path>` を出力する。

  `verify --recursive` は最初の失敗で止まらずすべてのアーカイブを検査する。

  失敗したアーカイブには `FAILED <path>: <reason>`（`base <name> (index crc <c>) is missing or changed` や `base <name> (index crc <c>) is damaged: <reason>` など）を出力し、最後に `jabara: <m> of <n> archives failed` を出力して終了ステータス 1 で終了する。

- `split` はアーカイブごとに `<path>: <n> parts`（1 ファイルに収まる場合は `1 part`）を出力する。`join` は `<path>: joined <n> parts` を出力する。

- `export-weights` は何も出力しない。

- `codecs` はコーデック ID を 1 行に一つずつ出力する。`codecs --long`、`codecs ID`、`codecs --json` の詳細は {doc}`codecs` を参照。

- `bench` は先頭にヘッダ行（`<n> threads, best of <repeats>, <w> warm-up, chunk <size> bytes`）を出力し、続けて候補と役割の組ごとにサイズ、符号化と復号のスループット（MB/s、1 秒あたり 10^6 バイト）、`exact` または `NOT EXACT` を 1 行で出力する。
  - スループットは元のバイト数を計測実行の最小時間で割った値である。計測対象はメモリ上でのチャンクの符号化・復号のみで、ファイル I/O は含まない。最初に計測しないウォームアップを `<w>` ラウンド実行する。各ラウンドではすべての候補が一度ずつ符号化と復号を行い、計測ラウンドでは一回おきに候補の順序を逆にする。計測する符号化・復号の直前には、スレッドプールのワーカと呼び出し元スレッドが計測外のビジーループを 0.1 秒間実行する。
  - 復号に成功した非可逆な行の末尾には `max_abs_err=<value>` が付く。復号に失敗した場合は復号スループットの代わりに `decode failed (<message>)` と出力される。一部のテンソルでフォールバックした差分候補では、末尾に `, 1 tensor used the fallback` または `, <n> tensors used the fallback` が付く。`NOT EXACT` の行があっても終了ステータスは 0 である。
  - 実行されなかった候補には行が出力されず、Python の警告フィルタにかかわらず標準エラーに理由が 1 行出力される。

    オプションのパッケージが不足している既定のコーデックは `jabara: skipped <id>: <reason>`、ある役割のテンソルの dtype を受け付けない候補は `jabara: skipped <candidate> on role <role>: <reason>`（拒否した最初のテンソル名を挙げ、ほかにもあれば末尾に `(and <n> more tensors)` を付ける）となる。

    終了ステータスは 0 のままだが、どの候補もどのテンソルも受け付けない場合は `jabara: no candidate takes any tensor: ...` を出力して終了ステータス 1 で終了する。
  - `bench --json` は {doc}`schemas` で説明しているレポートを出力する。

## 引数の解析規則

`jabara` はコマンドを実行する前に引数リスト全体を解析して検査するため、拒否される呼び出しやヘルプの表示でファイルが変更されることはない。次の規則のうち最初に一致したものが適用される。

1. `-h`、`-H`、`--help` をこの綴りのまま任意の位置に指定すると、最初に指定したコマンドのヘルプを出力する（最初の引数がコマンドでなければ概要を出力する）。`-h` は短いヘルプ、`-H` と `--help` は完全なヘルプを出力し、何も実行せず終了ステータス 0 で終了する。`-hx`、`-hh`、`--help=x` などの別表記は使い方のエラーになる。ほかの短いフラグは存在しない。
2. `--` はコマンドライン上のどこにあっても使い方のエラーになる。
3. `-` で始まるそのほかの引数はすべてそのコマンドの有効なフラグでなければならず、パスや値として扱われることはない。

   `-` で始まるパスは `./-name` と書く。未知のフラグ、綴りの誤ったフラグ、フラグの接頭辞（`--kee`）、別コマンドのフラグは使い方のエラーになる。ヘルプフラグ以外に `jabara` 自身が受け付けるフラグは `--version` のみである。

   `jabara --version` は `jabara <version>`（`jabara 0.3.3` など）を出力して終了ステータス 0 で終了する。

   `--version` をほかの引数と併用すると使い方のエラーになり、コマンドの後に書くと未知のフラグになる。
4. そのほかの引数は Python のリテラルではなく文字列として扱うため、`run#2`、`123`、`a,b`、`True` はパスになる。未設定の `"$CKPT"` から生じるような空のパスや、位置引数の不足・過剰は使い方のエラーになる。
5. `--keep`、`--json`、`--recursive`、`--dry-run` はスイッチである。`--keep`、`--keep=true`、`--keep=false` は有効で、`--keep=0` のようなほかの値は使い方のエラーになる。スイッチは別引数として値を取らないため、`--keep false` の `false` は過剰な引数になる。
6. `--threads`、`--jobs`、`--repeats`、`--parts` は ASCII 数字による正の整数を `--threads 2` または `--threads=2` の形で取る。

   `--part-size` は `500MiB` のように数字と単位を取る。`--parts` と `--part-size` は併用できず、`split` にはどちらか一方が必要で、`--parts` は 2 以上でなければならない。

   `--candidates` はコンマ区切りで一つ以上のコーデック ID を取る。同じフラグを複数回指定すると最後の値が有効になる。

## 設定ファイル

`compress`、`decompress`、`ls`、`verify`、`split`、`join`、`export-weights`、`bench`、`codecs` は `--config FILE` を受け取る。このファイルはマッピングを記述した `.json`、`.yaml`、`.yml`、`.toml` ファイルである。各形式の例は {doc}`../how-to/run-from-a-config-file` にある。

- キーはコマンドのオプションの格納先に対応し、アンダースコア表記の長いオプション名（`base`、`keep`、`threads`、`candidates`）と位置引数名（`path`、`archive`、`out`）を使う。上の生成された節に一覧がある。将来のバージョンで追加されたオプションもそのまま有効なキーになる。

- 優先順位はコマンドライン、設定ファイル、既定値の順である。コマンドラインの位置引数は左から順にファイルの対応項目を上書きする。

- 値の型はコマンドラインと一致する。パスとサイズは文字列（`part_size = "2GiB"`）、個数は整数、スイッチは `true` または `false`、`candidates` は文字列のリストである。各値は対応オプションの検査を通るため、`threads = 0` は `--threads 0` と同じく失敗する。未知のキー、型の不一致、`null`、未対応の拡張子、構文エラー、マッピングでないトップレベル値はいずれも使い方のエラーになる。`config` と `show_config` はキーとして使えない。

- 設定ファイルに起因する使い方のエラーは、`jabara: <file>: key '<key>': <reason>` または `jabara: <file>: <reason>` を出力して終了ステータス 2 で終了する。ファイルを読めない場合は終了ステータス 1 になる。PyYAML 未導入の環境で YAML ファイルを読み込むと終了ステータス 1 で終了し、`jabara[yaml]` のインストールを案内する。

- `--show-config` はコマンドのすべてのキーを含む `{"command": ..., "config": ..., "settings": {...}}` を JSON で出力し、何も実行せず終了ステータス 0 で終了する。

- YAML は PyYAML の `safe_load` で解析する。TOML は `tomllib`（Python 3.10 では `tomli`）で解析する。

## ヘルプとマニュアルページ

`jabara help COMMAND` は `jabara COMMAND --help` と同じ内容を出力する。引数なしで `jabara` を実行すると、短い概要を標準エラーに出力して使い方のエラーとして終了ステータス 2 で終了する。

パッケージは `jabara` と各サブコマンドのマニュアルページ（`jabara-compress(1)` など）を環境の `share/man/man1` にインストールする。

有効化した仮想環境や `pipx install` のように環境の `bin` ディレクトリが `PATH` に含まれていれば `man jabara` で表示できる。`uv tool install` はマニュアルページをリンクしない。

`jabara man COMMAND` はどの環境でも同じページを表示し、標準出力が端末でない場合は roff ソースを出力する。

## 終了ステータス

| ステータス | 条件 |
| --- | --- |
| 0 | コマンドが成功した、またはヘルプかバージョンを出力した。 |
| 1 | コマンドが `JabaraError`、`OSError`、`ValueError` を発生させた。`jabara` は標準エラーに `jabara: <message>` を 1 行出力する。 |
| 2 | 使い方のエラー。`jabara` は標準エラーに使い方の行とエラー行を 1 行出力し、コマンドを実行しない。設定ファイルが不正な場合は使い方の行を出さず、`jabara: <file>: <message>` だけを出力する。 |
| 141 | `head` へのパイプ時など、コマンド完了前に標準出力が閉じられた。コマンドは即座に停止し、それ以上何も出力しない。コマンド自体が失敗した場合は自身の終了ステータス（1 または 2）が常に 141 より優先されるため、損傷を検出した `verify` は読み出し側が終了していても 1 で終了する。標準出力なしで起動した場合（`>&-`）は出力が破棄され、コマンド自身のステータスが返る。141 は SIGPIPE に対する標準的なシェル終了ステータスであり、`jabara` は全プラットフォームでこの値を返す。 |

それ以外の例外は捕捉されず、Python のトレースバックを出力して終了する。
