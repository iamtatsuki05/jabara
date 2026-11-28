# JSON schemas

Two JSON files have published schemas. Both schemas are generated from the pydantic models with `model_json_schema()`.

## Archive index

The index at the end of every archive is an `ArchiveIndex` (see {doc}`archive-format`). Read one with `ArchiveIndex.model_validate_json(...)`, or open the archive with `Archive.open` and use `archive.index`.

```{literalinclude} ../_generated/archive-index.schema.json
:language: json
```

## Comparison report

`jabara bench --json` prints a `BenchReport`, and `jabara.bench.compare` returns one. `report.model_dump_json()` returns the JSON text that the results viewer reads. A report has an `environment` that records the machine, the versions, and the settings of the run, and one row per candidate and role.

```{literalinclude} ../_generated/bench-report.schema.json
:language: json
```
