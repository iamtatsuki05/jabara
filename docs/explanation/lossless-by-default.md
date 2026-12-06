# Lossless by default

Jabara restores every tensor bit for bit unless you explicitly opt in to a lossy codec, so training can resume as if it had never stopped. An approximate checkpoint cannot guarantee identical resumption. To use lossy compression, you opt in per tensor in code, and the archive records the error introduced.

## What is verified, and when

- **Every read, every chunk.** Each chunk stores a CRC-32 of the bytes that a reader must produce. The reader checks this value after decoding and raises `ChecksumError` on a mismatch. For a lossless chunk, those bytes are the original bytes, so a passing check confirms that the original data is intact.
- **Every file compression.** `compress_file` writes the archive to a temporary path, reopens it, and restores the file into a sink that compares the output against the source. Every chunk is decoded and checked, the format handler rebuilds the file, and the result must match the source byte for byte. Only after this check passes does `compress_file` rename the archive to its final path and delete the source. Any archive at its final path has passed this check, so `decompress` reproduces the source. A lossy archive cannot reproduce the source byte for byte, so `compress_file` checks every chunk and verifies that the format handler can rebuild the file from the decoded tensors. `compress_dir` verifies every archive before deleting any original file.
- **Every lossy write.** The writer decodes each lossy chunk once and stores the largest absolute difference from the input as `max_abs_err`. Because the checksum of a lossy chunk covers the decoded bytes, `verify` confirms that the archive decodes to what the writer measured. It cannot measure closeness to the original input because the archive does not store the original bytes (see {doc}`../how-to/lossy`).
- **On demand.** `jabara verify` and `Archive.verify()` decode every chunk and check every checksum.
- **The index.** The index carries its own CRC-32, and the archive has a magic number at both ends. A reader rejects an unrecognized file before reading any chunk.

## What lossless means for each file type

Files in any format accepted by `jabara compress`, whether safetensors or a `torch.save` zip, are restored byte for byte (see {doc}`../reference/formats`). Archives written from a torch file by Jabara 0.1.0 are an exception. Restoring them preserves the exact nested types, key order, dtypes, shapes, and tensor bits, including NaN and `-0.0`, but the output file bytes can differ because restoration re-pickles the state with `torch.save`.

## The opt-in

Every codec declares whether it is lossless. When an assigner selects a lossy codec for a write, Jabara raises `LossyNotAllowedError` unless the caller passes `allow_lossy=True`. Neither the PyTorch Lightning plugin nor `jabara compress` exposes this opt-in, so they never write lossy tensors. `jabara bench` runs lossy candidates freely because it writes no archives.
