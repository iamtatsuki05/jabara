% translated-from: blob 24bd05313b5a
# AI エージェントから Jabara を使う

Claude Code や Codex のようなコーディングエージェントは、`jabara` をスクリプトと同じように実行する。端末を使わず、出力と終了ステータスを読む。このページでは、エージェントに Jabara のスキルを渡す方法、コマンドを実行するプログラムに対してコマンドが保証すること、エージェントによる作業の例を示す。

## スキルをインストールする

リポジトリには、エージェント用のスキルが [skills/jabara/](https://github.com/iamtatsuki05/jabara/tree/main/skills/jabara) に入っている。`SKILL.md` と、そこからリンクされた `reference.md` である。Jabara を使うべき場面と使うべきでない場面、安全なコマンドの順序、結果の読み方、チェックポイントを失わないための規則をエージェントに伝える。どちらも普通の Markdown である。

このリポジトリは Claude Code のプラグインのマーケットプレイスでもある。Claude Code で、マーケットプレイスを追加してプラグインをインストールする。

```text
/plugin marketplace add iamtatsuki05/jabara
/plugin install jabara@jabara
```

以後 Claude Code は、チェックポイントのディレクトリの圧縮や検証のように、作業がスキルの説明に合うときにスキルを読み込む。プラグインを使わずにスキルだけをインストールするには、`skills/jabara/` を、すべてのプロジェクトで使うなら `~/.claude/skills/jabara/` に、一つのプロジェクトで使うならそのプロジェクトの `.claude/skills/jabara/` にコピーする。ほかのエージェントでは、同じフォルダをそのエージェントがスキルを読む場所にコピーするか、`SKILL.md` を読むように指示する。

## コマンドの約束事

次のことはすべてのコマンドで成り立ち、`tests/jabara/test_agent_contract.py` が検査する。

- どのコマンドも、入力を求めず、標準入力を読まない。入力はすべて引数で渡す。どのコマンドも標準出力と標準エラー出力に書いて終了する。ただし `jabara man` は、標準出力が端末のときだけ `man` のページャを開く。端末でないときの `jabara man compress` は、ページの roff ソースを標準出力に出力して、ステータス 0 で終わる。エージェントは代わりに `jabara help COMMAND` を使う。
- 結果は標準出力に、エラーと警告は標準エラー出力に出る。出力は端末の有無で変わらない。例外として、Python 3.14 以降では、使い方のエラーが端末上で色付きになる。`NO_COLOR=1` を設定すると色は付かない。
- 終了ステータスは、成功で 0、コマンドが失敗したか処理を拒んだときに 1、使い方のエラーで 2 である。ステータスが 1 のとき、標準エラー出力の最後の行は、ファイル名を含む `jabara: <message>` である。標準出力は空だが、ディレクトリに対する `verify` は、失敗したアーカイブより前に検査したアーカイブの `ok` をすでに出力しており、`--recursive` の実行も、終えたチェックポイントの行をすでに出力している。ステータスが 2 のときは、どのコマンドも実行されておらず、標準エラー出力には usage の行とエラーの行が出る。引数なしの `jabara` だけは、エラーの行を出さずに短い概要を出力する。
- 失敗したか処理を拒んだコマンドは、どのファイルも変えない。ディレクトリに対する `compress` と `decompress` は、すべて成功するか何も変えないかのどちらかである。`--recursive` では、チェックポイントごとにすべて成功するか何も変えないかのどちらかで、最初の失敗で止まる。それより前のチェックポイントは処理済みのままである。
- `ls --json` はキー `path` と `tensors` を持つオブジェクトのリストを出力し、`bench --json` は {doc}`../reference/schemas` のスキーマに従うレポートを一行で出力する。ほかのコマンドは、{doc}`../reference/cli` に書いたとおり、パスで始まるテキストの行を出力する。
- `--help`、`codecs`、使い方のエラーは torch を読み込まないので、1 秒もかからずに終わる。

ステータス 1 の原因は、ファイルがない、チェックサムが一致しない、ベースがない、出力先がすでにある、などいくつもある。どれかはメッセージを読んで見分ける。

`compress`、`decompress`、`verify`、`ls` は、`--recursive` を付けると、Trainer の `output_dir` のようなチェックポイントディレクトリの親を扱える。再帰的に圧縮する前に、`jabara compress --dry-run --recursive PATH` を実行する。チェックポイントとファイルを順に挙げるだけで、何も変えない。{doc}`compress-many-runs` と {doc}`delta-checkpoints` も参照。

ファイルを削除するコマンドは二つだけで、どちらもすべての出力を書き出して検証した後にだけ削除する。

- `compress` は、圧縮したチェックポイントのファイルを削除する。
- `decompress` は、復元したアーカイブを削除する。

`--keep` を付けると削除しない。ほかのコマンドは、ファイルを削除も上書きもしない。

## エージェント向けの文書

- [llms.txt](https://iamtatsuki05.github.io/jabara/llms.txt) は、サイトとこのドキュメントのすべてのページを一行ずつ説明付きで挙げる。
- [llms-full.txt](https://iamtatsuki05.github.io/jabara/llms-full.txt) は、英語版のドキュメントをソースから生成した一つの Markdown ファイルで、エージェントは一回のリクエストで全体を読める。
- `jabara help COMMAND`(または `jabara COMMAND -H`)は、コマンドの完全なヘルプとして、読むもの、書くもの、出力、すべてのオプション、例を示す。まずここから始める。`jabara -h` と `jabara COMMAND -h` は短い形式を出力する。

## エージェントによる作業の例

空のディレクトリで始める。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。このスクリプトは `torch` extra と `safetensors` を必要とし、`checkpoint-1000/` を書き出す。

```console
$ python make_checkpoint.py
```

このチェックポイントのディスク容量を減らすように頼まれると、スキルに従うエージェントは、まずインストールを確かめ、次に `--keep` を付けて圧縮する。アーカイブを検証するまで元のファイルを残すためである。

```console
$ jabara codecs
bytegroup-zstd/1
quant8-linear/1
quant8-log/1
raw/1
sub-delta/1
xor-delta/1
zipnn/1
zstd/1
$ jabara compress --keep checkpoint-1000
checkpoint-1000/model.safetensors.jbr: ... -> ... bytes (...% of original)
checkpoint-1000/optimizer.pt.jbr: ... -> ... bytes (...% of original)
$ jabara verify checkpoint-1000
ok checkpoint-1000/model.safetensors.jbr
ok checkpoint-1000/optimizer.pt.jbr
```

どちらのアーカイブにも `ok` が出たので、エージェントは `checkpoint-1000/model.safetensors` と `checkpoint-1000/optimizer.pt` をファイル名を指定して削除する。`trainer_state.json` には一度も触れていない。`--keep` を付けずに `jabara compress checkpoint-1000` を実行していれば、コマンド自身がアーカイブを検証してから元のファイルを削除していた。

同じディレクトリでもう一度 `jabara compress --keep checkpoint-1000` を実行しても、何も変わらない。終了ステータス 1 で終わり、元のファイルが残っている間は `jabara: checkpoint-1000: holds both model.safetensors and model.safetensors.jbr; remove one` のような行を、元のファイルを削除した後は `jabara: checkpoint-1000: no *.safetensors files or optimizer.pt to compress` を出力する。どちらの読み方もスキルがエージェントに伝える。
