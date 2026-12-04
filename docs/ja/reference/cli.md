% translated-from: blob 271a0af55d6a
# コマンドライン

`jabara` コマンドは、チェックポイントの圧縮、復元、一覧表示、検証、分割、結合、比較を行う。`PATH` は、チェックポイントのファイルまたはディレクトリである。下のコマンドごとの節は、引数パーサから生成している。

## コマンド

```{include} ../../_generated/cli.md
```

## ファイルとディレクトリ

- ファイルに対する `compress` が対象にするのは `*.safetensors`、`*.pt`、`*.pth`、`*.bin`、`*.ckpt`、`*.npy`、`*.npz`、`*.gguf`、`*.h5`、`*.hdf5`、`*.keras`、`*.onnx`、`*.onnx.data`、`*.onnx_data`、`*.data-?????-of-?????`、`weight.bin`、`*.msgpack` で、隣に `<name>.jbr` を書く。リンクしたファイルは拒否する（下記）。ディレクトリに対しては、名前が `*.safetensors`、`optimizer.pt`、`optimizer.bin`、`pytorch_model*.bin`、`*.ckpt`、`mp_rank_*_model_states.pt`、`*_optim_states.pt`、`model_optim_rng.pt`、`*.data-?????-of-?????`、`flax_model*.msgpack` の通常のファイルを、再帰せずに対象にし、ほかのファイルには触れない。これらのファイルを書くフレームワークは {doc}`formats` にある。アーカイブが可逆なら、`decompress` は各ファイルをバイト単位で同一に書き戻す。`model-00001-of-00002.safetensors` のように分割したモデルのファイルは、それぞれ一つのアーカイブになり、`model.safetensors.index.json` はそのまま残る。どれもないディレクトリはエラーになる。
- ファイルに対する `decompress` が対象にするのは `*.jbr` で、接尾辞を除いた名前で書き出す。既存のファイルへの上書きは拒否する。ディレクトリに対しては、リンクしていないすべての `*.jbr` ファイルを復元する。
- `compress` と `decompress` は、リンクしたファイル、つまりシンボリックリンクと、ハードリンクが 2 つ以上あるファイルには触れない。置き換えてもデータは別の名前に残るので空き容量は増えず、リンクでできた Hugging Face hub のスナップショットは壊れる。同じディレクトリにある別のチェックポイントのファイルを指すシンボリックリンクにも触れないが、リンク先は圧縮されるので、`decompress` がリンク先を戻すまでリンクは切れたままになる。`compress` は常に触れない。`decompress --keep` はアーカイブを読むだけで何も削除しないので、リンクしたアーカイブからもほかのアーカイブと同じように復元し、復元したファイルにはアーカイブのビットを与える。
  - ディレクトリ、`--recursive`、`--dry-run` では、リンクしたファイルごとに標準エラーへ 1 行を出力し、ほかのファイルはいつもどおり処理する。行は `jabara: <path>: is a symbolic link; left alone` または `jabara: <path>: is one of <n> hard links to its data; left alone` である。
  - チェックポイントのファイルがすべてリンクであるディレクトリは、それらの行のあとにエラーになり、終了ステータスは 1 である。メッセージは `jabara: <dir>: no checkpoint files to compress, only links to them, which compress leaves alone` である。`--recursive` で、サブディレクトリにリンクしたファイルしかない親ディレクトリは `jabara: <parent>: no checkpoint directories to compress, only directories of links to checkpoint files, which compress leaves alone` になる。`decompress` で、アーカイブがすべてリンクであるディレクトリは `jabara: <dir>: no archives to restore, only links to them, which decompress leaves alone` になる。`--recursive` では、`decompress` も `compress` と同じくそのようなチェックポイントを除外し、行にも合計にも含めない。ほかに何もない親ディレクトリは `jabara: <parent>: no checkpoint directories to restore, only directories of linked archives, which decompress leaves alone` になる。
  - リンクしたファイルを `compress` に、または `--keep` なしの `decompress` に単独で指定すると、`jabara: <path>: is a symbolic link; compress and decompress leave such a file alone` の 1 行を出力して拒否し、終了ステータス 1 で終わる。
  - 部品のどれか（最初の部品でも後の部品でもよい）がリンクである分割したアーカイブは、リンクしたアーカイブとして扱う。`--keep` なしの `decompress` はすべての部品を削除するので、リンクした部品のリンク先が取り残されるからである。行は最初にリンクしている部品を示し（`jabara: <archive>.002: is a symbolic link; left alone`）、`compress` はそのようなアーカイブを置き換えない。`verify` と `decompress --keep` はほかのアーカイブと同じように読む。
  - シンボリックリンクの先のデータを圧縮するには、リンク先のファイルかそのコピーを指定する。ハードリンクではデータのどの名前もリンクなので、コピーしか使えない。`ls`、`verify`、`bench`、`decompress --keep`、`--base` はリンクをたどって読む。
  - アーカイブのないリンクしたチェックポイントのファイルを含む `--base` のディレクトリは、compress がそのファイルのアーカイブを作れないので拒否する。メッセージは `jabara: <dir>: base directory holds <names> without an archive, and compress leaves a linked file alone; put a copy of its target in its place and compress it first` である。
  - リンクした差分アーカイブは残るので、そのベースは引き続き必要である。`--keep` がなければ、`decompress` はそのようなリンクが参照するアーカイブの削除を、ディレクトリでも `--recursive` でも何かを復元する前に拒否する。メッセージは `jabara: <path>: <archives> are linked delta archives, which decompress leaves alone, written against archives that this would delete; nothing was restored; pass --keep` である。そのアーカイブへのシンボリックリンクはコピーではない。アーカイブを削除するとリンクは切れるからである。
- Linux と macOS では、アーカイブは置き換えるファイルのパーミッションビットを受け継ぎ（分割したアーカイブではすべての部品）、`decompress` は復元するファイルにアーカイブのビットを与える。`gzip` と同じである。`export-weights` も、safetensors ファイルのアーカイブではそのファイルを復元するので同じである。ほかのファイルのアーカイブからは新しいファイルを書き出し、そのファイルは新しいファイルに与えられる通常のモードになる（既にある `OUT` は受け付けない）。所有者だけが読めるチェックポイントは、コマンドの実行中もそのまま所有者だけが読める。一時ファイルは、ビットを与えるまで所有者だけが読める。`split` と `join` は、変更するアーカイブのビットを保つ。FAT や SMB のマウントのように、モードの変更を拒否するファイルシステムでは、ファイルはそのファイルシステムが示すモードになり、メッセージは出ない。
- `compress` と `decompress` は、何かを変更する前に、隣に自身のアーカイブがあるファイル（`model.safetensors` と `model.safetensors.jbr`）を拒否する。ディレクトリに対する `bench` も拒否する。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, which may differ; nothing was changed; to see which to keep, run jabara compress --dry-run --keep <path>, with --base for a delta archive` で、`<path>` は組のファイルである。表示どおりに貼り付けて実行できるよう、`<path>` は必要なときシェル向けに引用符で囲む。`--base B` を指定したときは、行は `run jabara compress --dry-run --keep --base B <path>` で終わる。`decompress` は、アーカイブを単独で指定したときも同じように拒否する。ファイルが後の保存かもしれず、アーカイブが壊れているかもしれないので、メッセージはどちらも削除してよいとは言わない。どちらかを削除する前に、組を確かめる。組のファイルを指定して `jabara compress --dry-run --keep <file>` を実行すると、ファイルの種類にかかわらず、何も変更せずにそのアーカイブをメモリ上で復元し、`compress --keep` と同じようにファイルと比べる（下記）。差分アーカイブなら、書き込み時の `--base` を加える。`<file>: skipped, already compressed` を出力して終了ステータス 0 で終われば、アーカイブからそのファイルが戻るので、ファイルを削除しても失うものはない。そうでなければ、メッセージが分かったことと取るべき手順を示す。ディレクトリに同じコマンドを実行した場合に確かめるのは、`compress` がディレクトリから取るファイルだけなので、`x.npy` と `x.npy.jbr` のような組は確かめない。
  - `compress --keep` は各ファイルをそのアーカイブの隣に残すので、`compress --keep` をもう一度実行したときに拒否するのは、アーカイブがそのファイルを元に戻せないものだけである。判定のために、`verify` と同じようにアーカイブをメモリ上で復元し、結果のサイズと CRC-32 チェックサムをファイルのものと比べる。`compress` が元のファイルを削除する前に行う確認と同じである。名前だけで判断することはない。拒否のメッセージは分かったことを示し、その助言に従っても唯一の正しいコピーを失うことはない。
    - アーカイブは復元できるが、ファイルの今の中身とは違う。圧縮した後でファイルが変わった場合で、たとえば保存中のクラッシュで途中で切れたり空になったりしたときである。アーカイブは以前の中身を保持している。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and <file> is not what was compressed: the archive restores <n> bytes with CRC-32 <c>, not the <m> bytes with CRC-32 <d> of the file; the archive still holds what was compressed, so delete neither until you have compared them (copy the archive to an empty directory and run jabara decompress there)` である。比べ終わるまでどちらも削除しない。
    - アーカイブに必要なベースが手元にない（ファイルやディレクトリでは `--base`、`--recursive` ではほかのチェックポイント）か、渡したベースが書き込み時のベースではない（アーカイブでないファイルや、分割したアーカイブの 2 番目以降の部品を含む）。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and the archive cannot be checked without its base: <why>; pass --base with the archives it was written against`、`--recursive` では `...; compress that checkpoint on its own with --base, or put the checkpoint that holds its base back in the parent` である。`<why>` はたとえば `base <name> (index crc <c>) is missing or changed` や `<part> is part <n> of <m> of a split archive, and a split base is given by its first part, the .jbr file` である（その組の最初の部品が隣にあり、アーカイブが記録しているベースであるときは、`the .jbr file` の代わりにその名前を示す）。
    - アーカイブが記録しているベースはアーカイブだが、壊れている。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and its base is damaged: <why>; the archive cannot be checked until an intact copy of that base is back in its place; delete neither` である。`<why>` はそのベース自身のエラーで、ベースの名前を含む。たとえばチェックサムの不一致である。`--base` や `--recursive` では、インデックスが壊れたベースもこれに当たる。ベースが元どおりになるまで、ファイルとアーカイブのどちらが正しいコピーかはわからない。
    - アーカイブからファイルを戻せない。壊れている（`<why>` はチェックサムの不一致などの読み込み時のエラー）、リンクである（`the archive is a symbolic link, which decompress leaves alone`）、非可逆に保存されている、のどれかである。このときコマンドは、`compress` と同じようにファイルを分解し、アーカイブのインデックスがなお記録している内容（各チャンクのチェックサムと、テンソル以外のバイト）と比べる。アーカイブは復号しない。メッセージは次の四つのどれに当たるかを示し、`<why>` はアーカイブのエラーに続けて、ファイルについてわかったことを示す。
      - ファイルは圧縮したものと同じで、正しいコピーである。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back: <why>; the file is what was compressed, so remove the archive to compress the file again` である。
      - ファイルは圧縮したものではない。インデックスの記録と違う（`<file> is not what was compressed: tensor <name> differs` や `it differs outside its tensors`）か、アーカイブが同じ種類のファイルから作られたのに読めない（たとえば保存中のクラッシュで途中で切れたり空になったりしたとき）。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and neither gives the checkpoint back: <why>; delete neither, and get the checkpoint from another copy` である。アーカイブを削除すると、変わったか壊れたファイルだけが残る。アーカイブには、壊れていない部分のテンソルが残っているかもしれない。
      - ファイルを比べられない。アーカイブのインデックスが壊れている、アーカイブが非可逆である、ファイルを分解するとアーカイブの記録と違うテンソルになる（torch なしで読んだ torch のファイル）、またはアーカイブがその種類のファイルのものではない（`compress` も拒否する `np.savez_compressed` のファイルなど。`<why>` は形式の理由をそのまま示す）。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back, nor can the file be compared with what was compressed: <why>; delete neither until you have checked the file another way: removing the archive would leave it as the only copy` である。
      - 形式が必要とするパッケージが入っていないので、ここではファイルを調べられない。`<why>` がパッケージを示す。メッセージは `jabara: <dir>: holds both <file> and <file>.jbr, and the archive does not give that file back, and the file cannot be examined here: <why>; install that package and run again; delete neither until then` である。
  - ディレクトリのすべてのファイル、または指定したファイルに、それを元に戻せるアーカイブがあるとき、`compress --keep` は `<path>: skipped, already compressed` を出力し、何も変更せず、終了ステータス 0 で終わる。一部のファイルにだけそのようなアーカイブがあるディレクトリでは、残りのファイルだけを圧縮する。アーカイブがあるファイルとそのアーカイブは、実行が失敗してもそのまま残る。
- ディレクトリに対する `compress` と `decompress` は、すべてが成功するか、何も変わらないかのどちらかである。まずすべての出力を書いて検証し、`--keep` を渡さない限り、そのあとで入力を削除する。一つのファイルでも失敗すると、書き出した出力を削除し、入力はすべて元の場所に残る。
- `ls` と `verify` は、アーカイブまたはディレクトリを受け取る。ディレクトリに対しては `*.jbr` ファイルを読み、アーカイブがないディレクトリはエラーになる。
- `compress`、`decompress`、`verify` では、`--base` が以前のチェックポイントのアーカイブか、そのチェックポイントのディレクトリを指す。`PATH` がファイルでもディレクトリでも使える。ディレクトリを指定すると、各テンソルはそのどれかのアーカイブにある同じ名前のテンソルとの差分になり、そのディレクトリにはアーカイブのないチェックポイントのファイルがあってはならない。`compress --base` で書いたアーカイブには、`decompress` と `verify` でも、そのベースのアーカイブを含む `--base` が必要である。記録されたベースでないアーカイブを指定すると拒否される。メッセージは `<archive>: written against base '<name>' (index crc <c>), got '<path>' (index crc <d>)` である。`bench` では、`--base` は `bench` が読める任意の種類のパスである。
- `compress --part-size SIZE` と `compress --parts N` は、各アーカイブを複数のファイルに分けて書く。`split` と `join` は、すでにあるアーカイブを変更する。最初の部品はアーカイブの名前（`model.safetensors.jbr`）のままで、残りはその隣に `model.safetensors.jbr.002`、`.003` と続く名前で置かれる。アーカイブを受け取るどのコマンドも、最初の部品か、それを含むディレクトリを受け取り、部品をまとめて 1 つのアーカイブとして読み出す。`decompress` は、`--keep` を付けない限り、そのすべてを削除する。配置の説明とコマンドの例は{doc}`../how-to/split-archives`にある。
  - `SIZE` は、整数と単位である。`KB`、`MB`、`GB`、`TB` は 1000 のべき乗、`KiB`、`MiB`、`GiB`、`TiB` は 1024 のべき乗で数え、単位なしか `B` はバイト数である。単位の大文字と小文字は区別しない。1 つの部品は、52 バイトのヘッダを含めて `SIZE` バイト以下である。`--parts N` は、ほぼ同じサイズの部品をちょうど `N` 個作り、`N` は 2 以上である。
  - 切る位置はチャンクの間なので、チャンクは分割されない。最大のチャンクより小さい `SIZE`、インデックスより小さい `SIZE`、切れ目の数より大きい `N` はエラーになり、何も変更しない。`SIZE` に収まるアーカイブは 1 つのファイルのままである。
  - `split` と `join` は何も符号化しない。`join` は、切る前のアーカイブをバイト単位で同一に戻す。どちらもアーカイブかディレクトリを受け取る。ディレクトリでは、作ろうとする状態にすでにあるアーカイブについて `<path>: skipped, already split` か `<path>: skipped, not split` を出力する。ファイルを指定してその状態にあるときは、終了ステータス 1 で終了する。すべての部品を一時的な名前で書き、最初の部品を最後にリネームするので、アーカイブが半端に分割されたり結合されたりすることはない。ディレクトリでの失敗は、それより前のアーカイブを完了のままにする。
  - `split` と `join` は、`compress` がリンクしたファイルに触れないのと同じく、リンクしたアーカイブに触れない。置き換えるとリンクが壊れるか、データの 2 つ目のコピーが残るからである。ディレクトリでは、コマンドが変えるはずのアーカイブがリンクしているとき（`split` ではまだ分割していないもの、`join` ではリンクした部品を 1 つでも持つ分割済みのもの）、アーカイブごとに標準エラーへ 1 行を出力する。行はアーカイブを、`join` では最初のリンクした部品を名前で示し、`jabara: <path>: is a symbolic link; left alone` の形になる。ほかのアーカイブは処理し、すでにコマンドが作る状態にあるアーカイブにはこれまでどおり `skipped` の行を出力する。すべてのアーカイブがリンクのために残ったときは、最後に `jabara: <dir>: no archives to split, only links to them, which split leaves alone`（`join` では `... to join ..., which join leaves alone`）を出力し、終了ステータス 1 で終了する。名前で指定したときは `jabara: <path>: is a symbolic link; split and join leave such a file alone` の 1 行で拒否し、終了ステータス 1 で終了し、何も変えない。リンクの先のデータを分割や結合するには、リンク先のファイルかそのコピーを対象にする。
  - 分割したアーカイブを開くと、すべての部品を検査する。部品が欠けている、置き場所が違う、ヘッダの値より短いか長い、別のアーカイブのものである、のいずれかなら `ArchiveFormatError` で、`jabara:` の 1 行を出力し、終了ステータス 1 で終了して、何も変更しない。部品の場所にあるファイルは、上書きされない。
  - `compress --dry-run` は、読むファイルを表示する。部品は表示しない。サイズはテンソルを符号化した後でないと分からないからである。
- `export-weights` は、役割が `weight` のテンソルを safetensors ファイルに書き出す。
  - safetensors ファイルのアーカイブでは、出力は元のファイルとバイト単位で同一になる。FP8 など役割 `other` のバイト列として保持したテンソルも含め、すべてのテンソルが書き出される。
  - それ以外のアーカイブでは、出力には役割が `weight` のテンソルが入り、残りは含まれない。`save_state` と `WeightsSchema` で作ったアーカイブには、そのようなテンソルしかない。
  - `compress` は、torch のファイルのテンソルに、パスからオプティマイザの役割を付けるので、モデルの `state_dict` のテンソルには役割 `other` が付く。`export-weights` はそのアーカイブを拒否し、`jabara: model.pt.jbr: no tensors with role 'weight'` を出力して終了ステータス 1 で終了する。`optimizer.pt` のアーカイブも同じである。
  - `OUT` は存在してはならない。
  - `export-weights` はベースを受け取らないので、差分アーカイブは読めない。
- `bench` は、アーカイブ、`compress` が対象にするファイル、ディレクトリのどれかを読む。ディレクトリでは、`compress` が対象にするファイル（リンクしたものを含む）と `*.jbr` ファイルを読み、各テンソルの名前の前にファイル名と `/` を付ける。アーカイブは、復元先のファイルの名前で数えるので、圧縮したディレクトリと圧縮していないディレクトリで、テンソル名は同じになる。ファイルとそのアーカイブが並んでいるディレクトリはエラーになる。`bench` は差分アーカイブを読めない。

## チェックポイントの親ディレクトリ

`compress`、`decompress`、`verify`、`ls` は `--recursive` を受け取る。このとき `PATH` は、Hugging Face の `Trainer` の `output_dir` のような親ディレクトリで、コマンドはその中のチェックポイントを一つずつ順に処理する。

- チェックポイントのディレクトリとは、`compress` がディレクトリで対象にする通常のファイルか、`*.jbr` アーカイブを直接に持つディレクトリである。チェックポイントは、そのようなディレクトリである直下のサブディレクトリを、名前の自然順（`checkpoint-200` が `checkpoint-1000` より前）に並べたもので、`PATH` 自身がそのようなディレクトリなら最後に加わる。`best` のような名前は `checkpoint-*` より前に並び、`--delta` ではそれが最初のチェックポイントになるので、順序は `--dry-run` で確認すること。たどるのは一階層だけで、それより深くは入らず、隠しディレクトリとディレクトリへのシンボリックリンクは飛ばす。チェックポイントのファイルでないものには触れない。Python では `jabara.files.checkpoint_dirs(path)` が同じ一覧を返す。
- `--recursive` がないとき、自分で処理するファイルを持たない `PATH` は、これまでどおりエラーである。メッセージには、見つけたチェックポイントのディレクトリの名前と、`--recursive` を使う案内が入る。
- `compress` と `decompress` は、チェックポイントを一つずつ、それぞれすべて成功するか何も変わらないかのどちらかで処理し、最初の失敗で止まる。それより前のチェックポイントは完了したままなので、実行しながらディスク容量が空く。失敗したものと、それ以降のものは元のままである。コマンドは終了ステータス 1 で終了し、`jabara: <checkpoint>: <error>; stopped there: <k> checkpoints done or skipped before it, this one and <n> after it left as they were` の一行を出力する。何かを変更する前に、どのチェックポイントでも、隣に自身のアーカイブがあるファイルを拒否する。
- やることがないチェックポイントは `<dir>: skipped, already compressed`（`decompress` では `already decompressed`）を出力し、エラーにはならない。止まったあとは、同じコマンドをもう一度実行する。`--keep` では、すべてのファイルにそれを元に戻せるアーカイブがあるチェックポイントを、やることがないものとして扱う。その確認のために、再実行のたびに残したアーカイブをすべて復号し、残した元のファイルをすべて読む（上を参照）。かかる時間はそれらの `verify` と同程度で、残したチェックポイントが増えるほど再実行に時間がかかる。
- `compress --dry-run` はどの `PATH` でも使える。実際の実行が対象にするファイルとそのディスク上のサイズを出力し、何も変更しない。ファイルを分解しなくてもできる確認は、実際の実行が最初に行うのと同じように行う。ファイルの名前（複数の形式が同じ名前を対象にするファイルでは先頭のバイトも）、リンクしたファイル、自身のアーカイブの隣にあるファイル、各 `--base` アーカイブのインデックス、`--delta` では最初のチェックポイントのアーカイブである。テンソルを読まず、ファイルを形式に従って分解もしないので、実際の実行がそのファイルを読めるかは分からない。たとえば、途中で切れたファイル、`np.savez_compressed` で書いたファイル、旧形式の `torch.save` ファイル、インデックスのない TensorFlow のシャード、モデルのない ONNX のデータファイル、h5py がないときの HDF5 ファイルは `would compress` と表示され、実際の実行では拒否される。ディレクトリでは、そのチェックポイント全体が失敗する。`--keep` では例外が一つある。アーカイブの隣にあるファイルごとに、実際の実行と同じ確認を行うので、その組がすでに済んでいるかを決めるために、そのアーカイブを復号し、そのファイルを読む（上を参照）。
- `compress --recursive --delta first` は、上の順序の最初のチェックポイントを完全なアーカイブとして圧縮する。すでに完全なアーカイブだけを持つなら、そのまま使う。それ以外のすべてのチェックポイントは、`PATH` 自身も含めて、ディレクトリに対する `--base` と同じように、その最初のものとの差分にする。最初のチェックポイントに差分アーカイブがあると拒否する。`compress --recursive --delta previous` は、最初のもの以外のすべてのチェックポイントを、上の順序で一つ前のチェックポイントとの差分にするので、アーカイブは連鎖になる。先に圧縮したチェックポイントはそのままにするので、後からの実行は、新しいチェックポイントを最後のものとの差分にする。復元は連鎖をたどる。位置 *k* のチェックポイントは、テンソルごとに *k* 個のアーカイブを復号し、アーカイブを一つ失うと、それ以降のすべてのチェックポイントを失う。どのチェックポイントがいつ必要になるか分からないときは `first` を、多くはめったに読まず、ディスクが制約のときは `previous` を使う（ハウツーガイドに測定値がある）。`--delta` には `--recursive` が必要で、`--base` とは併用できない。`--recursive` も `--base` と併用できない。いずれも使い方のエラーである。
- `decompress --recursive` と `verify --recursive` は、差分アーカイブのベースを、記録されたインデックスの CRC-32 で、そのアーカイブの周りから見つける。探すのは、アーカイブ自身のディレクトリとそのサブディレクトリ、親ディレクトリの他のディレクトリ、親ディレクトリ自身である。隠しディレクトリとディレクトリへのシンボリックリンクは除く。記録されたファイル名は、CRC が同じアーカイブが二つあるときにどちらを選ぶかを決めるだけなので、名前を変えたベースや移動したベースも見つかる。CRC が同じ二つのうち、その場所から自身のベースが見つからないものは選ばない。ベースはあるがインデックスが開けないときは、壊れていると報告する。メッセージは `<archive>: base <name> (index crc <c>) is damaged: <reason>` である。`decompress --recursive` は、差分アーカイブを持つチェックポイントを、それが必要とするチェックポイントより先に復元するので、連鎖では最後のチェックポイントが最初になる。先にすべてのベースを連鎖の先まで確認するので、欠けているか壊れているベースがあれば、何も復元せずに止まる。アーカイブ自身のベースより先にある連鎖の途中のものが欠けているときは、メッセージは二つのアーカイブを挙げて `<archive>: <owner>: base <name> (index crc <c>) is missing or changed` となる。
- `--keep` なしの、チェックポイントのディレクトリまたは一つのアーカイブに対する `decompress` は、削除するアーカイブをベースにした差分アーカイブが残るとき、何も変更せずに拒否される。調べるのは、同じディレクトリとそのサブディレクトリ、親ディレクトリのすべてのディレクトリ（隠しディレクトリとリンクも含む）、親ディレクトリ自身である。インデックスが開けないベースも数える。拒否されないのは、削除するアーカイブがなくなった後にその差分アーカイブがベースの代わりに読むコピーが、そのとき見つかるベースから復元できる場合に限る。それを確かめるために、コピーを `verify` と同じく全体を復号して検査する。そのためコピー全体を一度読む。検査に失敗したコピーは、拒否のメッセージの末尾で `; the copy <copy> does not count, since it does not restore: <reason>` と示す。先にそちらを復元するか、`--keep` を渡す。`decompress --recursive` も、残る差分アーカイブ（リンクされたものや、復元するチェックポイントの外にあるもの）について同じ確認を行う。ベースが親ディレクトリの外にある差分アーカイブがあると、`decompress --recursive` は止まる。そのチェックポイントだけを `--base` を付けて復元すること。
- `--delta` で圧縮した親ディレクトリのチェックポイントは、後のものが圧縮されている間、削除も移動もしないこと。`jabara.hf.attach(trainer, delta="first")` は `first` と同じ配置を書き、`Trainer` が古いチェックポイントを回転させるときも最初のチェックポイントを残す。
- `bench` は `--recursive` を受け取らない。すべてのテンソルをメモリに載せるので、親ディレクトリではその量が増える。

## 出力

サイズはファイルのサイズではなくテンソルのバイト数である。`<raw>` はテンソルのバイト数、`<stored>` は符号化したチャンクのバイト数を数える。パーセントは `100 * stored / raw` を小数第 1 位まで表したもので、`raw` が 0 のときは `empty` になる。

`<path>` は、プラットフォームの区切り文字で出力する。Linux と macOS では `ckpt/model.safetensors.jbr`、Windows では `ckpt\model.safetensors.jbr` になる。このドキュメントの例は `/` で示す。

- `compress` は、アーカイブごとに一行を出力する。`<path>: <raw> -> <stored> bytes (<p>% of original)`。
- `decompress` は、復元した各ファイルのパスを出力する。
- `--recursive` を付けた `compress` と `decompress` は、チェックポイントごとに通常の行を出力し、続けて `<dir>: <n> archives, <raw> -> <stored> bytes (<p>% of original)` を出力する。最後に `total: <k> checkpoints, <s> skipped, <raw> -> <stored> bytes (<p>% of original)` を出力する。`<k>` は見つけたチェックポイントすべて、`<s>` は飛ばしたものの数である。`decompress` のサイズは、復元する前にアーカイブから取る。
- `compress --dry-run` は、ファイルごとに `<path>: would compress, <n> bytes on disk` を出力し、最後の行は `total: <n> files, <size> bytes on disk` である。`--recursive` では、チェックポイントごとに `<dir>: <n> files, <size> bytes on disk` も出力し（`--delta` では末尾に `, delta against <base>` が付く）、最後の行は `total: <k> checkpoints, <s> skipped, <n> files, <size> bytes on disk` になる。
- `ls` は、アーカイブごとに一行、`<path>: <n> tensors, <raw> -> <stored> bytes (<p>% of original)` を出力し、続けてテンソルごとに一行、名前、dtype、形状、役割、コーデック、サイズを出力する。`ls --json` は、キー `path` と `tensors` を持つオブジェクトの JSON リストを、`--recursive` でも出力する。
- `verify` は、アーカイブごとに `ok <path>` を出力する。`verify --recursive` は、すべてのアーカイブを検査し、最初の失敗では止まらない。失敗したアーカイブには `FAILED <path>: <reason>` を出力し（たとえば `base <name> (index crc <c>) is missing or changed` や `base <name> (index crc <c>) is damaged: <reason>`）、`jabara: <m> of <n> archives failed` のあと、終了ステータス 1 で終了する。
- `split` は、アーカイブごとに `<path>: <n> parts` を出力する（収まるアーカイブは `1 part`）。`join` は `<path>: joined <n> parts` を出力する。
- `export-weights` は何も出力しない。
- `codecs` は、コーデックの ID を一行に一つずつ出力する。`codecs --long`、`codecs ID`、`codecs --json` については {doc}`codecs` を参照。
- `bench` は、まずヘッダの行 `<n> threads, best of <repeats>, <w> warm-up, chunk <size> bytes` を出力し、続けて候補と役割の組ごとに一行を出力する。この行には、サイズ、符号化と復号のスループット（MB/s、1 秒あたり 10^6 バイト）、`exact` または `NOT EXACT` が入る。スループットは、元のバイト数を、計測した実行のうち最小の時間で割った値である。一回の実行が計測するのは、メモリ上でのコーデックによるチャンクの符号化または復号だけで、ファイルの読み書きは含まない。計測しない `<w>` 回のラウンドを最初に実行する。どのラウンドでも、各候補が順に一度ずつ符号化と復号を行い、計測するラウンドでは、候補の順序を一回おきに逆にする。計測する符号化と復号の直前には、スレッドプールのスレッドと呼び出し元のスレッドが、計測せずに 0.1 秒間ビジーループを実行する。復号まで行った非可逆な行には `max_abs_err=<value>` が付く。復号が失敗したときは、復号のスループットの代わりに `decode failed (<message>)` と表示される。差分の候補が一部のテンソルでフォールバックしたときは、行の末尾が、テンソルが一つなら `, 1 tensor used the fallback`、複数なら `, <n> tensors used the fallback` になる。`NOT EXACT` の行があっても、終了ステータスは 0 である。実行されなかった候補は行を持たず、Python の警告フィルタにかかわらず、候補ごと、または候補と役割の組ごとに一行で、標準エラー出力にその理由が出る。オプションのパッケージがない既定のコーデックでは `jabara: skipped <id>: <reason>`、ある役割のテンソルの dtype をコーデックが受け付けない候補では `jabara: skipped <candidate> on role <role>: <reason>`（理由の部分は、受け付けなかった最初のテンソルの名前を示し、その役割にほかにもあれば末尾に `(and <n> more tensors)` が付く）であり、終了ステータスは 0 のままである。どの候補もどのテンソルも受け付けないときは、`jabara: no candidate takes any tensor: ...` の一行を出して、終了ステータス 1 で終わる。`bench --json` は、{doc}`schemas` で説明しているレポートを出力する。

## 引数の解析規則

`jabara` は、コマンドを実行する前に引数リスト全体を解析して検査するので、拒否される引数リストやヘルプを求める引数リストでは、ファイルは変更されない。次の規則のうち、最初に一致したものが結果を決める。

1. `-h`、`-H`、`--help` のいずれかをこの綴りのとおりに書くと、位置を問わず、最初に指定したコマンドのヘルプを出力する。最初の引数がコマンドでなければ、概要を出力する。`-h` は短いヘルプを、`-H` と `--help` は完全なヘルプを出力する。終了ステータス 0 で終了し、何も実行しない。`-hx`、`-hh`、`--help=x` のような別の綴りは、使い方のエラーである。ほかの短いフラグは存在しない。
2. `--` は、どこにあっても使い方のエラーである。
3. `-` で始まるほかの引数は、すべてそのコマンドのフラグでなければならない。パスや値として扱われることはない。`-` で始まるパスは `./-name` と書く。未知のフラグ、綴りの誤ったフラグ、フラグの接頭辞（`--kee`）、ほかのコマンドのフラグは、使い方のエラーである。ヘルプのフラグのほかに `jabara` 自身が持つフラグは `--version` だけで、`jabara --version` は `jabara <version>`（`jabara 0.3.0` など）を出力し、終了ステータス 0 で終了する。ほかの引数と一緒に書いた `--version` は使い方のエラーで、コマンドの後に書いた `--version` は未知のフラグである。
4. ほかの引数は、すべて文字列である。Python のリテラルとしては読まれないので、`run#2`、`123`、`a,b`、`True` はパスである。未設定の `"$CKPT"` を展開したときのような空のパスは、使い方のエラーである。位置引数の不足や過剰も、使い方のエラーである。
5. `--keep`、`--json`、`--recursive`、`--dry-run` はスイッチである。`--keep`、`--keep=true`、`--keep=false` は受け付け、`--keep=0` のようなほかの値は使い方のエラーである。スイッチは別の値を取らないので、`--keep false` の `false` は、過剰な引数である。
6. `--threads`、`--jobs`、`--repeats`、`--parts` は、ASCII の数字による正の整数を、`--threads 2` や `--threads=2` の形で取る。`--part-size` は、`500MiB` のように数字と単位を取る。`--parts` と `--part-size` は同時に指定できず、`split` はどちらか一方を必要とし、`--parts` は 2 以上である。`--candidates` は、コーデックの ID を一つ、または複数をコンマで区切って取る。同じフラグを二回指定すると、最後の値が使われる。

## 設定ファイル

`compress`、`decompress`、`ls`、`verify`、`split`、`join`、`export-weights`、`bench`、`codecs` は `--config FILE` を受け取る。ファイルは、マッピングを書いた `.json`、`.yaml`、`.yml`、`.toml` のファイルである。それぞれの例は{doc}`../how-to/run-from-a-config-file`にある。

- キーは、コマンド自身のオプションと引数の宛先である。長いオプション名（ハイフンの代わりにアンダースコアを使う。`base`、`keep`、`threads`、`candidates`）と、位置引数の名前（`path`、`archive`、`out`）がキーになる。上の生成されたセクションにキーの一覧がある。あとのバージョンで追加されたオプションは、ほかに変更しなくてもキーになる。
- 優先順位は、コマンドライン、ファイル、デフォルトの順である。コマンドラインの位置引数は、ファイルの同じ引数を置き換え、左から埋まる。
- 値の型はコマンドラインと同じである。パスとサイズは文字列（`part_size = "2GiB"`）、個数は整数、スイッチは `true` か `false`、`candidates` は文字列のリストである。値はそれぞれのオプションの検査を通るので、`threads = 0` は `--threads 0` と同じように失敗する。コマンドにないキー、別の型の値、`null`、一覧にない拡張子、解釈できないテキスト、マッピングでないトップレベルは、使い方のエラーになる。`config` と `show_config` はキーではない。
- ファイルが原因の使い方のエラーは、`jabara: <file>: key '<key>': <reason>` か `jabara: <file>: <reason>` の一行を出力し、終了ステータス 2 で終了する。読めないファイルは終了ステータス 1 で終了する。PyYAML がないときの YAML ファイルも終了ステータス 1 で終了し、`jabara[yaml]` をインストールするよう伝える。
- `--show-config` は、`{"command": ..., "config": ..., "settings": {...}}` を JSON で出力し、終了ステータス 0 で終了する。設定にはコマンドのすべてのキーが入る。何も実行しない。
- YAML は PyYAML の `safe_load` で読む。TOML は `tomllib` で、Python 3.10 では `tomli` で読む。

## ヘルプとマニュアルページ

`jabara help COMMAND` は、`jabara COMMAND --help` と同じ内容を出力する。引数なしの `jabara` は、短い概要を標準エラー出力に出力し、使い方のエラーとして終了ステータス 2 で終了する。

パッケージは、`jabara` と各コマンドのマニュアルページ（`jabara-compress(1)` など）を、環境の `share/man/man1` にインストールする。環境の `bin` ディレクトリが `PATH` にあれば、`man jabara` で表示できる。有効にした仮想環境や、`pipx install` でインストールした場合がこれにあたる。`uv tool install` は、マニュアルページをリンクしない。`jabara man COMMAND` は、どの環境でも同じページを表示する。標準出力が端末でなければ、ページの roff ソースを出力する。

## 終了ステータス

| ステータス | 条件 |
| --- | --- |
| 0 | コマンドが成功した、またはヘルプかバージョンを出力した。 |
| 1 | コマンドが `JabaraError`、`OSError`、`ValueError` を発生させた。`jabara` は `jabara: <message>` の一行を標準エラー出力に出力する。 |
| 2 | 使い方のエラー。`jabara` は使い方の行とエラーの一行を標準エラー出力に出力し、コマンドは実行しない。設定ファイルが不正なときは、使い方の行は出さず、`jabara: <file>: <message>` の一行を出力する。 |
| 141 | コマンドが終わる前に標準出力が閉じられた。`head` にパイプでつないだときなどである。コマンドはその時点で止まり、メッセージも含めて何も出力しない。ただし、失敗したコマンドは自身のステータスで終了する。1 と 2 は常に 141 より優先されるので、損傷を見つけた `verify` は、読み手がいなくなっていても 1 で終了する。標準出力がまったくない（`>&-` で起動した）ときは、出力はどこにも行かず、ステータスはコマンド自身のものになる。141 は、SIGPIPE シグナルで終了したプログラムについてシェルが報告する値で、`jabara` はどのプラットフォームでもこの値で終了する。 |

それ以外の例外は捕捉されず、Python のトレースバックを出力してコマンドが終了する。
