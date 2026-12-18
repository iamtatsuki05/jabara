# JSON schemas

This page provides the JSON schemas for archive indices and comparison reports. Both come from pydantic models through `model_json_schema()`.

## Archive index

The index at the end of every archive is an `ArchiveIndex`. See {doc}`archive-format` for the full layout. Parse an index with `ArchiveIndex.model_validate_json(...)`, or open the archive with `Archive.open` and read `archive.index`.

```{literalinclude} ../_generated/archive-index.schema.json
:language: json
```

## Comparison report

`jabara bench --json` prints a `BenchReport`. `jabara.bench.compare` returns the same type. `report.model_dump_json()` serializes it to the JSON text that the results viewer reads. A report contains an `environment` object and one row per candidate and role. The `environment` object records the machine, software versions, and run settings.

```{literalinclude} ../_generated/bench-report.schema.json
:language: json
```
