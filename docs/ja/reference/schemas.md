% translated-from: blob 52e280493027
# JSON スキーマ

アーカイブのインデックスと比較レポートの JSON スキーマを示す。どちらも pydantic モデルから `model_json_schema()` で生成している。

## アーカイブのインデックス

すべてのアーカイブの末尾にあるインデックスは `ArchiveIndex` である。構造の詳細は {doc}`archive-format` を参照。インデックスは `ArchiveIndex.model_validate_json(...)` で解析できる。アーカイブから読む場合は、`Archive.open` で開いて `archive.index` を参照する。

```{literalinclude} ../../_generated/archive-index.schema.json
:language: json
```

## 比較レポート

`jabara bench --json` は `BenchReport` を出力する。`jabara.bench.compare` は同じ型のオブジェクトを返す。`report.model_dump_json()` は、結果ビューアで読み込める JSON テキストを返す。レポートは、`environment` オブジェクトと、候補と役割の組ごとの行で構成される。`environment` には、マシン、バージョン、実行時の設定が記録される。

```{literalinclude} ../../_generated/bench-report.schema.json
:language: json
```
