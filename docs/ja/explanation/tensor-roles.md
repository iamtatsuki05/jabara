% translated-from: blob afe8f7c8f4ee
# テンソルの役割

役割とは、テンソルに付けるラベルである。`weight`、`adam_m`、`adam_v`、`adam_vmax`、`momentum`、`muon_momentum`、`step`、`other` のいずれかになる。役割はテンソルのバイト列には含まれない。役割はスキーマが割り当てる。スキーマは、保存する状態の中でテンソルがある位置、つまりパスから役割を決める。Assigner は、その役割を読んでコーデックを選べる。

## テンソルに役割がある理由

役割があると、コーデックや分析で、一次モーメント、二次モーメント、重みを区別して扱える。Assigner は各テンソルの役割を読んでコーデックを選ぶので、重みには一つのコーデックを使い続け、モーメントには別のコーデックを使える（{doc}`../how-to/choose-codecs` を参照）。`jabara bench` と `jabara.bench.compare` は、候補と役割の組ごとに一行を報告する。

コーデックインタフェースが符号化するのは、一度に一つのテンソルである。複数のテンソルをまとめて符号化するコーデックは、このインタフェースに含まれない。

## 役割がデータではなくラベルである理由

役割はバイト列に関与しないので、テンソルをそのベースと対応付けるときにも関与しない。差分アーカイブは、名前、dtype、形状が同じテンソルを持つベースがあれば読み込める。どちらのテンソルにどの役割が付いていても関係ない。新しいオプティマイザに必要なのは、新しいスキーマであり、新しいアーカイブ形式ではない（{doc}`../how-to/extend` を参照）。

## 役割の由来

`OptimizerSchema` は、パスの最後の要素から、テンソルの役割を決める。`exp_avg` は `adam_m`、`exp_avg_sq` は `adam_v`、`max_exp_avg_sq` は `adam_vmax`、`momentum_buffer` は `momentum`、`step` は `step`、それ以外は `other` である。`MuonSchema` は、`momentum_buffer` に役割 `muon_momentum` を与える。`WeightsSchema` は、すべてのテンソルに `weight` を与える。safetensors ファイルのテンソルは `weight` である。

`save_state` の既定のスキーマは `OptimizerSchema` なので、`WeightsSchema` を渡さない限り、モデルの `state_dict` は `other` になる（{doc}`../how-to/pytorch-loop` を参照）。
