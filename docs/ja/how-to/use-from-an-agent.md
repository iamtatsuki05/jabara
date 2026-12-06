% translated-from: blob 093a44453926
# AI エージェントから Jabara を使う

コーディングエージェントは、対話端末を使わずスクリプトと同様に `jabara` を実行し、標準出力、標準エラー出力、終了ステータスを読んで判断する。このページでは、Claude Code、Codex、GitHub Copilot、Gemini CLI、Cursor、そのほか Agent Skills 形式に対応するエージェントへ Jabara のスキルを導入する方法を説明する。あわせて、プログラムから呼び出す際のコマンド仕様と、エージェントによる作業例を示す。

## スキルをインストールする

リポジトリの [skills/jabara/](https://github.com/iamtatsuki05/jabara/tree/main/skills/jabara) には、`SKILL.md` とそこからリンクされた `reference.md` からなるエージェント用スキルが 1 つ入っている。Jabara を使うべき場面と避けるべき場面、安全なコマンド手順、出力の読み方、チェックポイントを失わないための規則が書かれている。どちらも通常の Markdown ファイルであり、以下のエージェント設定はすべてこの 1 つのフォルダを参照する。リポジトリ内の別箇所に複製は置かない。

プラグインとしてインストールできるよう、リポジトリには 2 つのマニフェストがある。Claude Code、Codex、GitHub Copilot 向けの `.claude-plugin/` と、Cursor 向けの `.cursor-plugin/` であり、どちらも `skills/` を指す。Copilot のドキュメントではマーケットプレイスに `.github/plugin/marketplace.json` が挙げられているが、下の確認では Copilot CLI 1.0.117 が `.claude-plugin/` からインストールできた。プラグイン機能がないエージェントはフォルダからスキルを読み込み、多くの場合 `.agents/skills/` を共通パスとして使う。手動で導入する場合は、`skills/jabara/` を全プロジェクト向けの `~/.agents/skills/jabara/` か、個別プロジェクトの `.agents/skills/jabara/` へコピーする。

| エージェント | スキルを渡す方法 | 確認したこと |
| --- | --- | --- |
| Claude Code | プラグインのマーケットプレイス | この変更では実行していない。マニフェストはもともとこの経路向けに書いた。 |
| Codex | プラグインのマーケットプレイス、または `.agents/skills/` | 2026-12-01 に codex-cli 0.172.0 で確認した。一時的な `CODEX_HOME` とローカルのチェックアウトで `codex plugin marketplace add`、`codex plugin add`、`codex plugin list` を実行し、スキルがプラグインキャッシュに入ることを確かめた。 |
| GitHub Copilot CLI | プラグインのマーケットプレイス、または `.agents/skills/` | 2026-12-01 に Copilot CLI 1.0.117 で確認した。一時的なホームで `copilot plugin marketplace add` と `copilot plugin install` を実行し、「Installed 1 skill」と表示された。 |
| Gemini CLI | `gemini skills install` | 2026-12-01 に Gemini CLI 0.38.2 で確認した。一時的なホームで `gemini skills link` と `gemini skills list` を実行し、スキルが一覧に出ることを確かめた。GitHub から clone する `install` 自体は実行していない。 |
| Cursor | プラグインのマーケットプレイス、または `.agents/skills/` | 実行していない。マニフェストは 2026-12-01 に確認したプラグインリファレンス（cursor.com から docs.grok.com へリダイレクトされるページ）の項目一覧に従った。 |
| opencode、Windsurf、Cline、Goose | `.agents/skills/`、または下の節のフォルダ | 実行していない。フォルダパスは 2026-12-01 に確認した各ツールの公開ドキュメントに基づく。 |

「確認したこと」列には、実行した内容、バージョン、日付を記した。Codex、Copilot CLI、Gemini CLI はこのリポジトリのスキルで直接動作を確認した。「実行していない」の行は公開ドキュメントに基づく。GitHub Copilot の VS Code 版およびクラウドエージェント版も未検証である。

### Claude Code

```text
/plugin marketplace add iamtatsuki05/jabara
/plugin install jabara@jabara
```

チェックポイントディレクトリの圧縮や検証など、作業内容がスキルの説明に合うと Claude Code がスキルを読み込む。プラグインを使わない場合は、`skills/jabara/` を全プロジェクト向けの `~/.claude/skills/jabara/` か、個別プロジェクトの `.claude/skills/jabara/` にコピーする。

### Codex

```text
codex plugin marketplace add iamtatsuki05/jabara
codex plugin add jabara@jabara
codex plugin list
```

`codex plugin list` に `jabara@jabara` がインストール済みかつ有効と表示される。すでにセッションを開いている場合は Codex を再起動する。プラグインを使わない場合は、`skills/jabara/` を `~/.agents/skills/jabara/` かリポジトリ内の `.agents/skills/jabara/` にコピーする。Codex は作業ディレクトリからリポジトリルートまで遡ってこのフォルダを読み込む。

### GitHub Copilot

Copilot CLI では次のコマンドを実行する。

```text
copilot plugin marketplace add iamtatsuki05/jabara
copilot plugin install jabara@jabara
copilot plugin list
```

Copilot はリポジトリ内の `.github/skills/`、`.claude/skills/`、`.agents/skills/`、および全プロジェクト向けの `~/.copilot/skills/` と `~/.agents/skills/` からもスキルを読み込む。対応するフォルダは利用する Copilot 環境によって異なるため、自分の環境で確認する。

### Gemini CLI

```text
gemini skills install https://github.com/iamtatsuki05/jabara.git --path skills/jabara --consent
gemini skills list
```

`install` はスキルを `~/.gemini/skills/` に配置する。プロジェクト内の `.gemini/skills/` に置くには `--scope workspace` を付ける。Gemini CLI はワークスペースの `.agents/skills/` と `~/.agents/skills/` も読み込む。

### Cursor

Cursor で Customize を開き、GitHub リポジトリからプラグインを追加する項目を選んで `iamtatsuki05/jabara` を入力する。この手順に必要な `.cursor-plugin/marketplace.json` はリポジトリに含まれている。プラグインを使わない場合は、`skills/jabara/` をプロジェクト内の `.cursor/skills/jabara/` か `.agents/skills/jabara/`、あるいは全プロジェクト向けの `~/.cursor/skills/jabara/` にコピーする。

### opencode、Windsurf、Cline、Goose

これらのエージェントはフォルダから直接スキルを読み込むため、リポジトリ側にプラグインマニフェストを置く必要はない。

- opencode: プロジェクト内は `.agents/skills/`、`.claude/skills/`、`.opencode/skills/`、全プロジェクト向けは `~/.agents/skills/` または `~/.config/opencode/skills/`。
- Windsurf: プロジェクト内は `.agents/skills/` または `.devin/skills/`、全プロジェクト向けは `~/.agents/skills/` または `~/.config/devin/skills/`。`.windsurf/skills/` は旧パスである。
- Cline: プロジェクト内は `.cline/skills/` または `.claude/skills/`、全プロジェクト向けは `~/.cline/skills/`。Cline のドキュメントには `.agents/skills/` の記載がない。
- Goose: プロジェクト内は `.agents/skills/`、全プロジェクト向けは `~/.agents/skills/`。

Amp やその他のエージェントは未確認である。`SKILL.md` に対応するエージェントであれば、ドキュメントで指定された場所にフォルダを置く。対応していない場合は `skills/jabara/SKILL.md` を直接参照させる。

## コマンドの約束事

すべてのコマンドは次の仕様を満たしており、`tests/jabara/test_agent_contract.py` で検証されている。

- 対話的な入力待ちや標準入力の読み取りは行わず、すべての入力を引数で受け取る。コマンドは標準出力と標準エラー出力へ書き出して終了する。例外は `jabara man` で、標準出力が端末のときは `man` ページャを開く。端末でない場合、`jabara man compress` はページの roff ソースを標準出力へ出して終了ステータス 0 で終わる。エージェントからは代わりに `jabara help COMMAND` を使う。
- 結果は標準出力に、エラーと警告は標準エラー出力に出る。端末の有無で出力内容は変わらない。ただし Python 3.14 以降では端末上の使い方のエラーに色が付くため、無効にするには `NO_COLOR=1` を設定する。
- 終了ステータスは、成功が 0、失敗または拒否が 1、使い方のエラーが 2 である。`head` につないだ場合など、終了前に標準出力が閉じられるとメッセージなしで 141 になるが、コマンド自体が失敗した場合はその状況でも 1 または 2 で終了する。ステータス 1 では標準エラー出力の末尾にファイル名入りの `jabara: <message>` が 1 行出力され、標準出力は空になる（ただしディレクトリに対する `verify` で失敗前に出た `ok` や、`--recursive` で完了済みチェックポイントの行はそのまま残る）。ステータス 2 ではコマンド本体は実行されず、標準エラー出力に usage 行とエラー行が出る。引数なしの `jabara` だけはエラー行を出さず短い概要を表示する。
- 失敗または拒否で終わったコマンドは、どのファイルも変更しない。ディレクトリ単位の `compress` と `decompress` は全体成功か無変更のどちらかである。`--recursive` ではチェックポイント単位で全体成功か無変更になり、最初の失敗で停止する（それ以前に完了したチェックポイントはそのまま残る）。
- `ls --json` はキー `path` と `tensors` を持つオブジェクトの配列を出力し、`bench --json` は {doc}`../reference/schemas` のスキーマに従う JSON を 1 行で出力する。ほかのコマンドは {doc}`../reference/cli` のとおりパスで始まるテキスト行を出力する。
- `--help`、`codecs`、使い方のエラーは torch をインポートしないため、1 秒未満で応答する。

ステータス 1 の原因には、ファイル不在、チェックサム不一致、ベース欠如、出力先の既存ファイルなど複数のケースがある。エラーメッセージを読んで区別する。

`compress`、`decompress`、`verify`、`ls` は、Trainer の `output_dir` のように複数のチェックポイントを収めた親ディレクトリに対して `--recursive` を受け付ける。再帰的に圧縮する前に `jabara compress --dry-run --recursive PATH` を実行すると、何も変更せずに処理対象のチェックポイントとファイルを順に一覧表示できる。ドライランは名前だけを確認して中身は読まないため、一覧に出たファイルが本実行で失敗することはある。`--keep` を付けた場合は本実行と同様、元ファイルの隣にあるアーカイブを復元して元ファイルと比較する。詳細は {doc}`compress-many-runs` と {doc}`delta-checkpoints` を参照する。

読み込んだファイルを削除するコマンドは二つだけで、いずれもすべての出力を書き出して検証した後に削除する。

- `compress` は圧縮元のチェックポイントファイルを削除する。
- `decompress` は復元元のアーカイブを削除する。

入力ファイルを残すには `--keep` を付ける。`split` と `join` は指定された 1 つのアーカイブだけを書き換える。`split` はアーカイブを分割部品に置き換え、`join` は最初の部品を結合後のアーカイブに置き換えてから残りの部品を削除する。いずれも新しいファイルを先に書き、最初の部品を最後に置き換えるため、失敗してもアーカイブは元のまま残る。これら以外のコマンドがファイルを削除・上書きすることはない。

## エージェント向けの文書

- [llms.txt](https://jabara.iamtatsuki05.com/llms.txt) は、サイトとこのドキュメントの全ページを 1 行ずつの説明付きで一覧表示する。
- [llms-full.txt](https://jabara.iamtatsuki05.com/llms-full.txt) は、英語版ドキュメントをソースからまとめた単一の Markdown ファイルであり、エージェントが 1 回のリクエストで全体を読める。
- `jabara help COMMAND`（または `jabara COMMAND -H`）は、コマンドの入出力、全オプション、実行例を含む完全なヘルプを表示する。まずここから確認する。短い概要を見るには `jabara -h` や `jabara COMMAND -h` を使う。

## エージェントによる作業の例

空のディレクトリを用意する。[make_checkpoint.py](https://github.com/iamtatsuki05/jabara/blob/main/docs/_snippets/make_checkpoint.py) をそこに保存して実行する。`torch` extra と `safetensors` が必要であり、実行すると `checkpoint-1000/` が作られる。

```console
$ python make_checkpoint.py
```

このチェックポイントのディスク容量を削減するよう依頼されると、スキルに従うエージェントはまずインストール状態を確認し、アーカイブを検証するまで元ファイルを残すために `--keep` 付きで圧縮する。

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

どちらのアーカイブにも `ok` が出たため、エージェントは `trainer_state.json` には触れず、`checkpoint-1000/model.safetensors` と `checkpoint-1000/optimizer.pt` を名前指定で削除する。`--keep` を付けずに `jabara compress checkpoint-1000` を実行していれば、コマンド自身がアーカイブを検証したうえで元ファイルを自動削除していた。

同じディレクトリで `jabara compress --keep checkpoint-1000` を再度実行しても何も変わらない。元ファイルが残っている間は、アーカイブを復元して元ファイルとの一致を確認し、`checkpoint-1000: skipped, already compressed` を出力して終了ステータス 0 で終了する。元ファイルを削除した後は終了ステータス 1 となり、`jabara: checkpoint-1000: no checkpoint files to compress (...)` を出力する。

圧縮後に元ファイルが変わっていた場合（クラッシュで途中切断された場合など）、コマンドは `jabara: checkpoint-1000: holds both model.safetensors and model.safetensors.jbr, and model.safetensors is not what was compressed: ...; the archive still holds what was compressed, so delete neither until you have compared them (copy the archive to an empty directory and run jabara decompress there)` を出力して処理を拒否する。この場合、アーカイブには以前の内容が残り、ファイルには別の内容が入っている。後の保存処理が同名ファイルを意図的に上書きしている可能性もあるため、どちらを残すかは利用者が判断し、エージェントはどちらも消さずに確認を求める。

アーカイブが壊れている場合、Jabara は元ファイルとアーカイブのインデックスの記録を比較する。元ファイルが正常なコピーだと確定できるのは、メッセージが `the file is what was compressed, so remove the archive to compress the file again` で終わるときだけである。元ファイルも変更・破損している場合は `delete neither, and get the checkpoint from another copy` で終わる。比較や検査ができなかった場合は `delete neither until ...` が含まれる。これらの場合、エージェントは何も削除せず利用者に尋ねる。各メッセージの判断基準はスキルに書かれている。
