# Lossless by default

Jabara restores every tensor bit for bit unless you opt in to a lossy codec. The aim is that training resumes as if nothing had happened. A checkpoint that restores approximately cannot promise that, so approximation is something you ask for in code, per tensor, and the archive records what it cost.

## What is verified, and when

- **Every read, every chunk.** Each chunk stores a CRC-32 of the bytes that a reader must produce. A reader checks it after decoding and raises `ChecksumError` on a mismatch. A lossless chunk's checksum is of the original bytes, so a pass means the original is back.
- **Every compression of a file.** `compress_file` writes the archive under a temporary name, reopens it, verifies it, and only then renames it and deletes the source. An archive under the final name has been verified. `compress_dir` verifies every archive before it deletes any original.
- **Every lossy write.** The writer decodes each lossy chunk once, compares it with the input, and stores the largest absolute difference as `max_abs_err`. A lossy chunk's checksum is of the decoded bytes. `verify` on such an archive confirms that it decodes to what the writer measured. It cannot confirm closeness to the original, which the archive does not hold. See {doc}`../how-to/lossy`.
- **On demand.** `jabara verify` and `Archive.verify()` decode everything and check every checksum.
- **The index.** The index has its own CRC-32 and the file has a magic number at each end. A reader rejects a file it does not understand before it touches a chunk.

## What lossless means for each file type

A safetensors file is restored byte for byte. A torch file is restored with the same nested types, key order, dtypes, shapes, and tensor bits, NaN and `-0.0` included. Its file bytes can differ, because the restore pickles it again with `torch.save`.

## The opt-in

A codec declares whether it is lossless. A write with an assigner that picks a lossy codec raises `LossyNotAllowedError` unless the caller passes `allow_lossy=True`. The Lightning plugin has no such flag. The `jabara compress` command cannot choose a lossy codec. `jabara bench` runs lossy candidates freely, because it writes nothing.
