% translated-from: blob 16958358dc14
# JSON スキーマ

二つの JSON 形式について、pydantic モデルから `model_json_schema()` で生成したスキーマを公開している。

## アーカイブのインデックス

すべてのアーカイブの末尾にあるインデックスは `ArchiveIndex` である。構造の詳細は {doc}`archive-format` を参照。インデックスは `ArchiveIndex.model_validate_json(...)` で解析できるほか、`Archive.open` でアーカイブを開いて `archive.index` を参照することもできる。

```{literalinclude} ../../_generated/archive-index.schema.json
:language: json
```

## 比較レポート

`jabara bench --json` は `BenchReport` を出力し、`jabara.bench.compare` は同じ型のオブジェクトを返す。`report.model_dump_json()` は、結果ビューアで読み込める JSON テキストを返す。レポートは、`environment` オブジェクトと、候補と役割の組ごとの行で構成される。`environment` には、マシン、バージョン、実行時の設定が記録される。

```{literalinclude} ../../_generated/bench-report.schema.json
:language: json
```
