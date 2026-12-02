% translated-from: blob cbcec8d4e834
# テンソルの役割

役割とは、テンソルに付けるラベルである。`weight`、`adam_m`、`adam_v`、`adam_vmax`、`momentum`、`muon_momentum`、`step`、`other` のいずれかになる。役割はテンソルのバイト列には含まれない。役割は、保存する状態の中でのテンソルのパスから状態スキーマが決め、Assigner はそれを読んでコーデックを選べる。

## テンソルに役割がある理由

役割があると、コーデックや分析で、一次モーメント、二次モーメント、重みを区別して扱える。Assigner は各テンソルの役割を読んでコーデックを選ぶので、重みには同じコーデックを使ったまま、モーメントには別のコーデックを使える（{doc}`../how-to/choose-codecs` を参照）。`jabara bench` と `jabara.bench.compare` は、候補と役割の組ごとに一行を報告する。

## 役割がデータではなくラベルである理由

役割はバイト列に含まれないので、テンソルをベースと対応付けるときにも使われない。ベースに名前、dtype、形状が同じテンソルがあれば、どちらのテンソルにどの役割が付いていても、差分アーカイブを読み込める。新しいオプティマイザに必要なのは、新しいスキーマであり、新しいアーカイブ形式ではない（{doc}`../how-to/extend` を参照）。

## 役割の由来

`OptimizerSchema` は、パスの最後の要素から、テンソルの役割を決める。`exp_avg` は `adam_m`、`exp_avg_sq` は `adam_v`、`max_exp_avg_sq` は `adam_vmax`、`momentum_buffer` は `momentum`、`step` は `step`、それ以外は `other` である。`MuonSchema` は、`momentum_buffer` に役割 `muon_momentum` を与える。`WeightsSchema` はすべてのテンソルに `weight` を与え、safetensors ファイルのテンソルも `weight` である。ただし、Jabara に対応する型がない dtype（FP8 の型、`F4`、`F6_E2M3`、`F6_E3M2`）のテンソルは、役割 `other` の `uint8` のバイト列として保持する。

`save_state` の既定のスキーマは `OptimizerSchema` なので、`WeightsSchema` を渡さない限り、モデルの `state_dict` のテンソルの役割は `other` になる（{doc}`../how-to/pytorch-loop` を参照）。
