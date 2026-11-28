# Extension examples

Each file defines one extension, uses it through `write_archive` and `Archive`, and checks the round trip.
`tests/examples/test_extend.py` runs every file.

The table records the size of the code that a reader writes to extend Jabara: the non-blank lines of the listed
top-level definitions, decorator included, counted from the file. The test fails when a count changes, so edit the
file and this table together. Figures quoted elsewhere come from this table.

<!-- extension-lines -->
| File | Definitions | Non-blank lines |
| --- | --- | --- |
| `custom_codec.py` | `ByteGroupLzma` | 16 |
| `codec_with_params.py` | `ZlibCodec` | 11 |
| `custom_assigner.py` | `MomentsLossy` | 5 |
| `custom_schema.py` | `ROLES`, `AdafactorSchema` | 4 |
<!-- /extension-lines -->
