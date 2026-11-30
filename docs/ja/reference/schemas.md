% translated-from: blob c3e168806d7f
# JSON スキーマ

二つの JSON 形式について、pydantic のモデルから `model_json_schema()` で生成したスキーマを公開している。

## アーカイブのインデックス

すべてのアーカイブの末尾にあるインデックスは、`ArchiveIndex` である（{doc}`archive-format` を参照）。`ArchiveIndex.model_validate_json(...)` で読めるほか、`Archive.open` でアーカイブを開き、`archive.index` を使ってもよい。

```{literalinclude} ../../_generated/archive-index.schema.json
:language: json
```

## 比較レポート

`jabara bench --json` は `BenchReport` を出力し、`jabara.bench.compare` はそれを返す。`report.model_dump_json()` は、結果ビューアが読む JSON テキストを返す。レポートには、マシン、バージョン、実行の設定を記録した `environment` と、候補と役割の組ごとの行がある。

```{literalinclude} ../../_generated/bench-report.schema.json
:language: json
```
