# Extend Jabara

You can add a codec, an assigner, a state schema, or a checkpoint file format without modifying the rest of Jabara. Each extension subclasses an abstract base class.

The repository includes four complete example scripts in `examples/extend/` covering codecs, assigners, and state schemas. Each script defines a class, writes an archive in a temporary directory, and verifies what it reads back; the repository test suite runs all four. Checkpoint file formats are illustrated below using a built-in format and its test.

## Add a codec

A codec converts one chunk of a tensor into bytes and back. Subclass `Codec`, set `id` and `lossless`, implement `encode` and `decode`, and register the class with `@register_codec`. The example below splits each chunk into byte planes and compresses each plane with `lzma` from the standard library.

```{literalinclude} ../../examples/extend/custom_codec.py
:language: python
```

### Identity and input

- `id` uses the format `<name>/<version>`. Archives store this ID, and readers look up the codec by it. Bump the version whenever the payload format changes. Because `register_codec` raises `ValueError` if an ID is already registered, import a module that registers a codec only once.
- `meta` provides the tensor's dtype, shape, and role so the codec can choose a strategy accordingly. `data` and `payload` are `memoryview` objects, and `encode` returns `bytes`.
- `dtypes` lists the dtypes the codec supports (all dtypes unless narrowed). `write_archive` rejects unsupported dtypes with `UnsupportedDtypeError` before calling the codec. Because delta codecs do not check the dtypes of their inner codec, any codec that narrows `dtypes` must also raise `UnsupportedDtypeError` inside `encode`.

### Decoding and concurrency

`decode` must return one of these types.

- `bytes`
- A new `bytearray`
- A `memoryview` over a newly allocated buffer owned by the caller. It must be one-dimensional, contiguous, and use unsigned-byte format `B`.

Returning any other type, or a `memoryview` that is strided, multi-dimensional, or not format `B` (such as `arr.data` on a `float32` array), raises `TypeError` naming the codec.

- If a codec builds its output in a `bytearray` or a NumPy array, returning it avoids an extra copy. On the thread pool this avoids holding the GIL for a full-chunk copy, which would otherwise serialize threads one chunk at a time.
- For a lossless codec, `decode(encode(x))` must return the exact bytes of `x` for every chunk whose length is a multiple of `meta.itemsize`, including length zero. `decode` receives `raw_length`, the exact byte length it must return.
- Because Jabara runs chunk coding concurrently on a thread pool across different tensors, multiple threads can call the same codec instance at once. Do not store per-call state on `self`.

### Lossy and delta codecs

- A lossy codec sets `lossless = False` and must be deterministic so the same payload always decodes to the same bytes. Writing with it requires `allow_lossy=True` (see {doc}`lossy`).
- A delta codec sets `needs_ref = True` and receives the corresponding chunk of the base tensor as `ref` (see {doc}`delta-checkpoints`).

The `jabara` CLI knows only the built-in codecs. A custom codec registered by your module works in Python code that imports that module, including with `write_archive`, `save_state`, and `jabara.bench.compare`.

## Add a codec with parameters

To accept settings, declare a nested `Params` class as a pydantic `BaseModel` with `frozen=True` and `extra="forbid"`, and read values from `self.params`. The example below compresses each chunk with `zlib` from the standard library and accepts a compression level parameter.

```{literalinclude} ../../examples/extend/codec_with_params.py
:language: python
```

- Give every field in `Params` a default value. Any `CodecChoice` that omits a parameter uses its default.
- `CodecChoice.params` is a JSON object that `CodecChoice` does not validate on creation. `write_archive` constructs each tensor's codec from the choice and validates `params` against `Params` at that time. Unknown field names or invalid types raise `pydantic.ValidationError`, which the script tests after the round trip.
- The archive index stores every tensor's full parameters with defaults filled in, so a reader can construct the codec from the index alone. The script inspects `params` via `archive.index_by_name`.
- `Archive.open` validates stored parameters with `Params` and raises `ArchiveFormatError` if validation fails. Whenever you rename a field, remove a field, or change a field type, bump the version in `id` so existing archives still open with the old codec.
- Declaring `params: Params` in the class body only informs type checkers of the type of `self.params`.

## Add an assigner

An assigner chooses a `CodecChoice` for each tensor. Subclass `Assigner` and implement `choose`. The example below keeps model weights bit-exact and stores Adam moments as 8-bit codes.

```{literalinclude} ../../examples/extend/custom_assigner.py
:language: python
```

`choose` runs for every tensor and receives its `TensorMeta`, which contains the name, dtype, shape, and role. If the assigner chooses a lossy codec, pass `allow_lossy=True` wherever you use it. Pass an assigner instance via `assign=` as shown in the script, or to `compress_file`, `save_state`, or `jabara.hf.attach`. `JabaraCheckpointIO` also accepts `assign=`, but it never writes lossy tensors and raises `LossyNotAllowedError` for this assigner. If you only need per-role selection, use `RoleAssigner` instead of writing a custom class (see {doc}`choose-codecs`).

## Add a state schema

A state schema derives each tensor's role from its path in a nested state dictionary. Subclass `StateSchema` and implement `role`. The example below assigns roles for an Adafactor state, whose keys differ from Adam's.

```{literalinclude} ../../examples/extend/custom_schema.py
:language: python
```

`path` is the tuple of keys and indices leading to the tensor, so `path[-1]` is the tensor's own key. This script flattens a nested state of NumPy arrays and writes the archive with `write_archive`. For a PyTorch state, pass a schema instance via `schema=` to `save_state`, as shown in {doc}`pytorch-loop`. Because a role can be any string, a schema can define custom roles such as `adafactor_row` and pair them with `RoleAssigner`.

## Add a checkpoint file format

For comparison, each built-in format module is 97 to 340 lines.

A checkpoint file format splits a file into tensors and reassembles it so that `compress_file`, `decompress_file`, and `load_records` can handle that file type. Subclass `CheckpointFormat`, set `kind`, `names`, `in_directory`, and `frameworks`, implement `split` and `join`, and register the class with `@register_format`. Below is the complete built-in entry for NumPy `.npy` files, which consist of a text header followed by one array's raw bytes. The `Npy` class is 23 non-blank lines, and its two header-parsing helper functions are 38 more (a test checks both counts).

```{literalinclude} ../_generated/format-entry.txt
:language: python
```

Its test writes a file with `np.save`, compresses and restores it, and compares the bytes.

```{literalinclude} ../_generated/format-entry-test.txt
:language: python
```

### Format identity

- `kind` is stored in the archive index so `decompress_file` can locate the format; never change it. `register_format` raises `ValueError` if a `kind` is already registered, or if a filename pattern overlaps another format unless one of them overrides `claims`. When multiple formats match a filename, `claims(head)` inspects the first 128 bytes and returns whether the file belongs to this format. For example, MindSpore's format claims `.ckpt` files starting with a protocol buffer, while zip `.ckpt` files go to `torch-zip`.
- `names` lists `fnmatch` patterns for files passed directly by name. `in_directory` lists patterns that `compress_dir` and `jabara compress DIR` pick up from a checkpoint directory; omit non-tensor sidecar files such as scheduler state. `Npy` leaves `in_directory` empty because directories often contain `.npy` data files that are not checkpoints.

### Splitting and restoring

#### Split results and metadata

`split` locates each tensor in the file as a `Span` and passes those spans to `jabara.formats.splice.cut`, which returns the records, the `source` metadata stored in the archive index, and every remaining byte as `remainder`. Jabara always stores the remainder losslessly as an extra tensor named `(remainder)`. `join` passes them to `splice.join` to rebuild the file. A format may also construct a `Split` directly.

`join` receives `source` as returned by `split`, without the `kind` and `remainder` keys added by the index. If `split` adds custom keys to the `source` returned by `cut`, remove them in `join` before calling `splice.join`, which rejects unknown keys.
#### Do not execute embedded code

`split` must never execute code embedded in the file. Parse pickles from their opcodes without executing them. The only unpickler a format may call is PyTorch's restricted `torch.load(weights_only=True)`, and only on torch 2.10 or later for files starting with a zip header, as `TorchZip` does. `Npy` parses its Python-literal header with `ast.literal_eval`, which executes no code. An array of Python objects is a pickle; keep its bytes as `uint8` and never deserialize it as objects.
#### Exact restoration and checksums

`join(split(f))` must rebuild `f` byte for byte whenever all tensors restore bit for bit. The `exact` flag tells `join` whether they did; it is false when any tensor used a lossy codec. `join` writes to `out`, an empty file opened for writing. When `exact` is true, `join` must write sequentially from start to end without seeking or reading. Before `compress_file` deletes the original, it runs `join` into a verification sink that compares the output against the original, so any error or byte mismatch leaves the original untouched. Raise `ArchiveFormatError` without the filename; Jabara prepends it.

For files with embedded checksums such as zip archives, pass their offsets to `cut` via `Span.crc_at` and `Checksum` so `splice.join` rewrites them after a lossy restore. For formats whose checksums `join` cannot rewrite (such as TensorFlow shards with index checksums), set `Split.lossless_only` to the reason so `compress_file` refuses lossy codecs.
#### Read tensors in sequence

`join` receives each tensor as a `TensorBytes` (`jabara.formats`) rather than `bytes`. `len(tensor)` gives its byte length, and iterating it once yields its bytes in order as buffers decoded on demand as `join` consumes them. Writing buffers as they arrive (`out.writelines(tensor)` or `for part in tensor: out.write(part)`) avoids holding a full tensor in memory, which is how `splice.join` works. If `join` needs a whole tensor at once, call `tensor.read()`, which allocates a buffer of the tensor's size.

`join` must read tensors from one thread at a time in sequence; starting the next tensor before finishing the current one is allowed and keeps the remainder in memory. That thread need not be the one that called `join`, but reading from two threads at once (such as one thread advancing to the next tensor while another still reads the current one) is unsupported and may raise `ValueError`.
#### Update an existing implementation

In 0.2.1, the signature changed from `join(self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[bytes], out: Path, *, exact: bool)` to `join(self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[TensorBytes], out: BinaryIO, *, exact: bool)`. A `join` written for 0.2.1 that treated each tensor as `bytes` now raises `TypeError` when writing, joining, checksumming, or converting a tensor (and comparisons against `bytes` evaluate to false). Update those sites to stream buffers or call `tensor.read()`, and wrap buffers with `TensorBytes(data)` in tests that call `join` directly.
#### Use a custom format

The `jabara` CLI knows only the built-in formats, which {doc}`../reference/formats` lists along with each entry's size. A custom format registered by your module works in Python code that imports that module, including with `compress_file`, `decompress_file`, `compress_dir`, and `load_records`.
