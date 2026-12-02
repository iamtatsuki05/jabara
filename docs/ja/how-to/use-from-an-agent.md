% translated-from: blob aec2307ec901
# AI エージェントから Jabara を使う

コーディングエージェントは、`jabara` をスクリプトと同じように実行する。端末を使わず、出力と終了ステータスを読む。このページでは、Claude Code、Codex、GitHub Copilot、Gemini CLI、Cursor、そのほか Agent Skills の形式を読むエージェントに Jabara のスキルを渡す方法、コマンドを実行するプログラムに対してコマンドが保証すること、エージェントによる作業の例を示す。

## スキルをインストールする

リポジトリには、エージェント用のスキルが一つ、[skills/jabara/](https://github.com/iamtatsuki05/jabara/tree/main/skills/jabara) に入っている。`SKILL.md` と、そこからリンクされた `reference.md` である。Jabara を使うべき場面と使うべきでない場面、安全なコマンドの順序、結果の読み方、チェックポイントを失わないための規則をエージェントに伝える。どちらも普通の Markdown で、以下のエージェントにはこの一つのフォルダを指す。リポジトリ内のほかの場所にコピーは置かない。

リポジトリをプラグインとしてインストールできるように、二つのマニフェストがある。Claude Code、Codex、GitHub Copilot 用の `.claude-plugin/` と、Cursor 用の `.cursor-plugin/` である。Copilot 自身のドキュメントは、マーケットプレイスに `.github/plugin/marketplace.json` を挙げているが、Copilot CLI 1.0.117 は、下の確認で `.claude-plugin/` のものからインストールできた。どちらも `skills/` を指す。プラグインの仕組みがないエージェントは、フォルダからスキルを読む。多くのエージェントが共通に読むフォルダは `.agents/skills/` である。使うには、`skills/jabara/` をそこにコピーする。すべてのプロジェクトで使うなら `~/.agents/skills/jabara/` に、一つのプロジェクトで使うなら `.agents/skills/jabara/` にコピーする。

| エージェント | スキルを渡す方法 | 確認したこと |
| --- | --- | --- |
| Claude Code | プラグインのマーケットプレイス | この変更では実行していない。マニフェストは最初にこの経路のために書いた |
| Codex | プラグインのマーケットプレイス、または `.agents/skills/` | codex-cli 0.172.0、2026-12-01。ローカルのチェックアウトに対して `codex plugin marketplace add`、`codex plugin add`、`codex plugin list` を、一時的な `CODEX_HOME` で実行した。スキルはプラグインのキャッシュに入った |
| GitHub Copilot CLI | プラグインのマーケットプレイス、または `.agents/skills/` | Copilot CLI 1.0.117、2026-12-01。一時的なホームで `copilot plugin marketplace add` と `copilot plugin install` を実行し、「Installed 1 skill」と出た |
| Gemini CLI | `gemini skills install` | Gemini CLI 0.38.2、2026-12-01。一時的なホームで `gemini skills link` と `gemini skills list` を実行し、スキルが一覧に出た。GitHub から clone する `install` 自体は実行していない |
| Cursor | プラグインのマーケットプレイス、または `.agents/skills/` | 実行していない。マニフェストは、2026-12-01 に読んだプラグインリファレンス(cursor.com から docs.grok.com にリダイレクトされる)の項目一覧に従った |
| opencode、Windsurf、Cline、Goose | `.agents/skills/`、または下の節のフォルダ | 実行していない。フォルダは、2026-12-01 に読んだ各ツールの公開ドキュメントによる |

「確認したこと」には、何を、どのバージョンで、いつ実行したかを書いた。Codex、Copilot CLI、Gemini CLI は、このリポジトリのスキルで動作を確かめた。「実行していない」のエージェントは起動していないので、その行はドキュメントだけを根拠にしている。GitHub Copilot の VS Code とクラウドエージェントも試していない。

### Claude Code

```text
/plugin marketplace add iamtatsuki05/jabara
/plugin install jabara@jabara
```

Claude Code は、チェックポイントのディレクトリの圧縮や検証のように、作業がスキルの説明に合うときにスキルを読み込む。プラグインを使わない場合は、`skills/jabara/` を `~/.claude/skills/jabara/` か、一つのプロジェクトの `.claude/skills/jabara/` にコピーする。

### Codex

```text
codex plugin marketplace add iamtatsuki05/jabara
codex plugin add jabara@jabara
codex plugin list
```

`codex plugin list` に、`jabara@jabara` がインストール済みかつ有効として出る。セッションをすでに開いていたら、Codex を再起動する。プラグインを使わない場合は、`skills/jabara/` を `~/.agents/skills/jabara/` か、リポジトリの `.agents/skills/jabara/` にコピーする。Codex はこのフォルダを、作業ディレクトリからリポジトリのルートまでたどって読む。

### GitHub Copilot

Copilot CLI で次のようにする。

```text
copilot plugin marketplace add iamtatsuki05/jabara
copilot plugin install jabara@jabara
copilot plugin list
```

Copilot は、リポジトリの `.github/skills/`、`.claude/skills/`、`.agents/skills/` と、すべてのプロジェクト向けの `~/.copilot/skills/`、`~/.agents/skills/` からもスキルを読む。どれが使えるかは使う画面によって違うので、自分が使う画面で確かめる。

### Gemini CLI

```text
gemini skills install https://github.com/iamtatsuki05/jabara.git --path skills/jabara --consent
gemini skills list
```

`install` はスキルを `~/.gemini/skills/` に置く。プロジェクトの `.gemini/skills/` に置くには `--scope workspace` を付ける。Gemini CLI は、ワークスペースの `.agents/skills/` と `~/.agents/skills/` も読む。

### Cursor

Cursor で Customize を開き、GitHub のリポジトリからプラグインを追加する項目を選んで、`iamtatsuki05/jabara` を入力する。これに必要な `.cursor-plugin/marketplace.json` がリポジトリにある。プラグインを使わない場合は、`skills/jabara/` を、プロジェクトの `.cursor/skills/jabara/` か `.agents/skills/jabara/` に、すべてのプロジェクトで使うなら `~/.cursor/skills/jabara/` にコピーする。

### opencode、Windsurf、Cline、Goose

これらはフォルダからスキルを読む。リポジトリが用意すべきマニフェストはない。

- opencode: プロジェクトの `.agents/skills/`、`.claude/skills/`、`.opencode/skills/`。すべてのプロジェクト向けには `~/.agents/skills/` か `~/.config/opencode/skills/`。
- Windsurf: プロジェクトの `.agents/skills/` か `.devin/skills/`。すべてのプロジェクト向けには `~/.agents/skills/` か `~/.config/devin/skills/`。`.windsurf/skills/` は古いフォルダである。
- Cline: プロジェクトの `.cline/skills/` か `.claude/skills/`。すべてのプロジェクト向けには `~/.cline/skills/`。Cline のドキュメントに `.agents/skills/` は挙がっていない。
- Goose: プロジェクトの `.agents/skills/`。すべてのプロジェクト向けには `~/.agents/skills/`。

Amp とそのほかのエージェントは確認していない。`SKILL.md` を読むエージェントなら、そのドキュメントが示す場所にフォルダを置く。読まないなら、`skills/jabara/SKILL.md` を読むように指示する。

## コマンドの約束事

次のことはすべてのコマンドで成り立ち、`tests/jabara/test_agent_contract.py` が検査する。

- どのコマンドも、入力を求めず、標準入力を読まない。入力はすべて引数で渡す。どのコマンドも標準出力と標準エラー出力に書いて終了する。ただし `jabara man` は、標準出力が端末のときだけ `man` のページャを開く。端末でないときの `jabara man compress` は、ページの roff ソースを標準出力に出力して、ステータス 0 で終わる。エージェントは代わりに `jabara help COMMAND` を使う。
- 結果は標準出力に、エラーと警告は標準エラー出力に出る。出力は端末の有無で変わらない。例外として、Python 3.14 以降では、使い方のエラーが端末上で色付きになる。`NO_COLOR=1` を設定すると色は付かない。
- 終了ステータスは、成功で 0、コマンドが失敗したか処理を拒んだときに 1、使い方のエラーで 2、コマンドが終わる前に標準出力が閉じられたとき（`head` につないだときなど）に 141 で、141 のときはメッセージを出力しない。失敗したコマンドは、そのときでも 1 か 2 で終了する。ステータスが 1 のとき、標準エラー出力の最後の行は、ファイル名を含む `jabara: <message>` である。標準出力は空だが、ディレクトリに対する `verify` は、失敗したアーカイブより前に検査したアーカイブの `ok` をすでに出力しており、`--recursive` の実行も、終えたチェックポイントの行をすでに出力している。ステータスが 2 のときは、どのコマンドも実行されておらず、標準エラー出力には usage の行とエラーの行が出る。引数なしの `jabara` だけは、エラーの行を出さずに短い概要を出力する。
- 失敗したか処理を拒んだコマンドは、どのファイルも変えない。ディレクトリに対する `compress` と `decompress` は、すべて成功するか何も変えないかのどちらかである。`--recursive` では、チェックポイントごとにすべて成功するか何も変えないかのどちらかで、最初の失敗で止まる。それより前のチェックポイントは処理済みのままである。
- `ls --json` はキー `path` と `tensors` を持つオブジェクトのリストを出力し、`bench --json` は {doc}`../reference/schemas` のスキーマに従うレポートを一行で出力する。ほかのコマンドは、{doc}`../reference/cli` に書いたとおり、パスで始まるテキストの行を出力する。
- `--help`、`codecs`、使い方のエラーは torch を読み込まないので、1 秒もかからずに終わる。

ステータス 1 の原因は、ファイルがない、チェックサムが一致しない、ベースがない、出力先がすでにある、などいくつもある。どれかはメッセージを読んで見分ける。

`compress`、`decompress`、`verify`、`ls` は、`--recursive` を付けると、Trainer の `output_dir` のようなチェックポイントディレクトリの親を扱える。再帰的に圧縮する前に、`jabara compress --dry-run --recursive PATH` を実行する。チェックポイントとファイルを順に挙げるだけで、何も変えない。確認するのは名前で中身ではないので、挙がったファイルが実際の実行で失敗することはある。`--keep` を付けたときは、実際の実行と同じように、元のファイルの隣に残したアーカイブも復元して両者を比べる。{doc}`compress-many-runs` と {doc}`delta-checkpoints` も参照。

読み込んだファイルを削除するコマンドは二つだけで、どちらもすべての出力を書き出して検証した後にだけ削除する。

- `compress` は、圧縮したチェックポイントのファイルを削除する。
- `decompress` は、復元したアーカイブを削除する。

`--keep` を付けると削除しない。`split` と `join` は、渡された 1 つのアーカイブを書き換える。`split` はアーカイブをその部品に置き換え、`join` は最初の部品を丸ごとのアーカイブに置き換えてから、残りの部品を削除する。新しいファイルを先に書き、最初の部品を最後に置き換えるので、失敗してもアーカイブは元のままである。ほかのコマンドは、ファイルを削除も上書きもしない。

## エージェント向けの文書

- [llms.txt](https://jabara.iamtatsuki05.com/llms.txt) は、サイトとこのドキュメントのすべてのページを一行ずつ説明付きで挙げる。
- [llms-full.txt](https://jabara.iamtatsuki05.com/llms-full.txt) は、英語版のドキュメントをソースから生成した一つの Markdown ファイルで、エージェントは一回のリクエストで全体を読める。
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

同じディレクトリでもう一度 `jabara compress --keep checkpoint-1000` を実行しても、何も変わらない。元のファイルが残っている間は、アーカイブを復元して元のファイルに戻ることを確かめ、`checkpoint-1000: skipped, already compressed` を出力して終了ステータス 0 で終わる。元のファイルを削除した後は、終了ステータス 1 で終わり、`jabara: checkpoint-1000: no *.safetensors files or optimizer.pt to compress` を出力する。圧縮した後で元のファイルが変わっていれば（たとえばクラッシュで途中で切れたとき）、`jabara: checkpoint-1000: holds both model.safetensors and model.safetensors.jbr, and model.safetensors is not what was compressed: ...; the archive still holds what was compressed, so delete neither until you have compared them (copy the archive to an empty directory and run jabara decompress there)` を出力して拒否する。このときアーカイブは以前の中身を保持し、ファイルは別の中身を保持している。後の保存が同じ名前でファイルを意図して上書きすることもあるので、どちらを残すかは利用者が決める。エージェントはどちらも削除せず、利用者に尋ねる。アーカイブが壊れていれば、元のファイルをアーカイブのインデックスの記録と比べる。元のファイルが正しいコピーなのは、行が `the file is what was compressed, so remove the archive to compress the file again` で終わるときだけである。元のファイルも変わっているか壊れていれば、行は `delete neither, and get the checkpoint from another copy` で終わる。比べられないか調べられなければ、行は `delete neither until ...` を含む。これらのときエージェントは何も削除せず、利用者に尋ねる。これらの読み方はスキルがエージェントに伝える。
