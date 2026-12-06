% translated-from: blob 1d4d7d4aa7a9
# テンソルの役割

役割とは、テンソルに付けるメタデータのラベルである。組み込みの役割は `weight`、`adam_m`、`adam_v`、`adam_vmax`、`momentum`、`muon_momentum`、`step`、`other` の 8 種類である。役割はテンソルのバイト列には含まれない。状態スキーマが保存対象の状態内にあるテンソルのパスから役割を決め、Assigner がその役割を参照してコーデックを選ぶ。

## テンソルに役割がある理由

役割があると、コーデックの選択やベンチマークで、重み、一次モーメント、二次モーメントを分けて扱える。Assigner は各テンソルの役割をもとにコーデックを選ぶため、重みとオプティマイザのモーメントで異なるコーデックを使い分けられる（{doc}`../how-to/choose-codecs` を参照）。`jabara bench` と `jabara.bench.compare` も、候補と役割の組ごとに 1 行を出力する。

## 役割がデータではなくラベルである理由

役割はテンソルのバイト列に含まれないため、テンソルをベースと対応付ける際にも使われない。ベースに名前、dtype、形状が一致するテンソルがあれば、双方の役割が何であっても差分アーカイブを復元できる。新しいオプティマイザに対応するために必要なのは新しい状態スキーマだけであり、アーカイブ形式を変更する必要はない（{doc}`../how-to/extend` を参照）。

## 役割の由来

`OptimizerSchema` は、テンソルのパスの末尾の要素から役割を決める。`exp_avg` は `adam_m`、`exp_avg_sq` は `adam_v`、`max_exp_avg_sq` は `adam_vmax`、`momentum_buffer` は `momentum`、`step` は `step` に対応付け、それ以外は `other` とする。`MuonSchema` は `momentum_buffer` に `muon_momentum` を割り当てる。

`WeightsSchema` はすべてのテンソルに `weight` を割り当てる。safetensors ファイルのテンソルも同様に `weight` になるが、例外が 1 つある。FP8 の型、`F4`、`F6_E2M3`、`F6_E3M2` のように Jabara に対応する型がない dtype のテンソルは、役割 `other` の `uint8` のバイト列として保持される。

`save_state` の既定のスキーマは `OptimizerSchema` である。そのため、`WeightsSchema` を渡さない限り、モデルの `state_dict` に含まれるテンソルの役割は `other` になる（{doc}`../how-to/pytorch-loop` を参照）。
