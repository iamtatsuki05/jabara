# Extension examples

Each file defines one extension, uses it through `write_archive` and `Archive`, and checks the round trip.

The how-to page shows a checkpoint file format with a built-in one, `jabara.formats.npy.Npy`.
`tests/examples/test_extend.py` runs every file.

## Code size

The table counts the code a reader writes to extend Jabara: the non-blank lines of the listed top-level definitions,
decorators included. The test fails when a count changes, so edit the file and its row together. Figures quoted
elsewhere come from this table.

<!-- extension-lines -->
| File | Definitions | Non-blank lines |
| --- | --- | --- |
| `custom_codec.py` | `ByteGroupLzma` | 16 |
| `codec_with_params.py` | `ZlibCodec` | 11 |
| `custom_assigner.py` | `MomentsLossy` | 5 |
| `custom_schema.py` | `ROLES`, `AdafactorSchema` | 4 |
<!-- /extension-lines -->
