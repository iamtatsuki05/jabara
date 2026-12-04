# Add a codec, an assigner, a state schema, or a file format

You can add a codec, an assigner, a state schema, or a checkpoint file format without changing the rest of Jabara. Each is a subclass of an abstract base class. The four examples of a codec, an assigner, and a state schema are complete scripts in `examples/extend/` in the clone. Each defines its class, writes an archive in a temporary directory, and checks what it reads back. The repository's tests run all four. A file format is shown with a built-in one and its test.

## Add a codec

A codec turns one chunk of one tensor into bytes and back. Subclass `Codec`, set `id` and `lossless`, implement `encode` and `decode`, and register the class with `@register_codec`. This codec splits each chunk into byte planes and compresses each plane with `lzma` from the standard library:

```{literalinclude} ../../examples/extend/custom_codec.py
:language: python
```

- `id` is `<name>/<version>`. The archive stores it, and a reader looks up the codec by it. Change the version when the payload format changes. `register_codec` raises `ValueError` for an id that is already registered, so import a module that registers a codec only once.
- `meta` gives the tensor's dtype, shape, and role, so the codec can choose a strategy from them. `data` and `payload` are `memoryview` objects, and `encode` returns `bytes`.
- `dtypes` lists the dtypes the codec encodes, every dtype unless you narrow it. `write_archive` refuses a tensor of another dtype with `UnsupportedDtypeError` before it calls the codec. A delta codec does not check the dtypes of its inner codec, so a codec that narrows `dtypes` also raises `UnsupportedDtypeError` in `encode`.
- `decode` returns `bytes`, a new `bytearray`, or a `memoryview` of unsigned bytes (format `B`, one contiguous dimension) over a new buffer, which the caller then owns. Any other type raises `TypeError` that names the codec, and so does a `memoryview` that is not one-dimensional, of format `B`, and contiguous, such as `arr.data` of a `float32` array or a strided view.
- A codec that builds its output in a `bytearray` or a NumPy array can return it without a copy. This matters on the thread pool, because a copy of a whole chunk holds the GIL, and the pool's threads then copy one chunk at a time.
- For a lossless codec, `decode(encode(x))` must return the same bytes as `x` for every chunk whose length is a multiple of `meta.itemsize`, including a chunk of length zero. `decode` receives `raw_length`, the length of the bytes that it must return.
- Jabara codes chunks on a thread pool, the chunks of different tensors at the same time, and several threads can call one codec instance at the same time. Keep no per-call state on `self`.
- A lossy codec sets `lossless = False` and must be deterministic: the same payload always decodes to the same bytes. The writer then needs `allow_lossy=True` (see {doc}`lossy`).
- A delta codec sets `needs_ref = True` and receives the same chunk of the base tensor as `ref` (see {doc}`delta-checkpoints`).

The `jabara` command knows only the built-in codecs. A codec that your module registers works in Python code that imports the module, with `write_archive`, `save_state`, and `jabara.bench.compare`.

## Add a codec with parameters

A codec declares its settings as a nested `Params` model, a pydantic `BaseModel` with `frozen=True` and `extra="forbid"`, and reads them from `self.params`. This codec compresses each chunk with `zlib` from the standard library and takes the compression level as a parameter:

```{literalinclude} ../../examples/extend/codec_with_params.py
:language: python
```

- Give every field of `Params` a default. A `CodecChoice` that leaves a parameter out gets the default.
- `CodecChoice.params` is a JSON object that `CodecChoice` does not check. `write_archive` builds the codec of each tensor from the choice, and the `Params` model checks the object at that point. An unknown name or a value of the wrong type raises `pydantic.ValidationError`. The script tries both after the round trip.
- The archive index stores the full parameters of each tensor, with the defaults filled in, so a reader builds the codec from the index alone. The script reads `params` from `archive.index_by_name`.
- `Archive.open` checks the stored parameters with `Params`, and refuses an archive whose parameters it rejects with `ArchiveFormatError`. When you rename or remove a field, or change its type, change the version in `id` too, so that archives written with the old `Params` still open with the old codec.
- `params: Params` in the class body only tells a type checker the type of `self.params`.

## Add an assigner

An assigner picks a `CodecChoice` for each tensor. Subclass `Assigner` and implement `choose`. This one keeps the weights bit-exact and stores every Adam moment as 8-bit codes:

```{literalinclude} ../../examples/extend/custom_assigner.py
:language: python
```

`choose` runs for every tensor and sees its `TensorMeta`: the name, dtype, shape, and role. A choice of a lossy codec needs `allow_lossy=True` where you use the assigner. Pass an instance as `assign=`, as the script does, or to `compress_file`, `save_state`, or `jabara.hf.attach`. `JabaraCheckpointIO` also takes `assign=`, but it never writes a lossy tensor, so it raises `LossyNotAllowedError` for this assigner. To choose by role alone, use `RoleAssigner` without a class of your own (see {doc}`choose-codecs`).

## Add a state schema

A schema sets the role of each tensor from its path in the nested state. Subclass `StateSchema` and implement `role`. This one names the roles of an Adafactor state, whose keys differ from Adam's:

```{literalinclude} ../../examples/extend/custom_schema.py
:language: python
```

`path` is the tuple of keys and indices that lead to the tensor, so `path[-1]` is the tensor's own key. The script flattens a nested state of NumPy arrays and writes the archive with `write_archive`. For a PyTorch state, pass an instance of the schema as `schema=` to `save_state`, as in {doc}`pytorch-loop`. A role is any string, so a schema can add roles such as `adafactor_row`, and a `RoleAssigner` can then choose codecs for them.

## Add a checkpoint file format

A format takes a checkpoint file apart into tensors and puts it back together, so that `compress_file`, `decompress_file`, and `load_records` take the file. Subclass `CheckpointFormat`, set `kind`, `names`, `in_directory`, and `frameworks`, implement `split` and `join`, and register the class with `@register_format`. The built-in format for NumPy's `.npy` files is the whole of one entry. A `.npy` file holds a text header and then the bytes of one array. The `Npy` class is 23 non-blank lines, and the two functions it calls to read the header are 38 more (a test checks both counts):

```{literalinclude} ../_generated/format-entry.txt
:language: python
```

Its test writes a file with `np.save`, compresses and restores it, and compares the bytes:

```{literalinclude} ../_generated/format-entry-test.txt
:language: python
```

- `kind` is stored in the archive index, and `decompress_file` finds the format by it, so never change it. `register_format` raises `ValueError` for a kind that is already registered, and for a name pattern that another format takes unless one of the two overrides `claims`. `claims(head)` gets the first 128 bytes of a file whose name several formats take, and says whether the file is this format's: MindSpore's format claims a `.ckpt` that starts as a protocol buffer, and a zip `.ckpt` goes to `torch-zip`.
- `names` are the `fnmatch` patterns of a file that is named on its own. `in_directory` are the patterns of the files that `compress_dir` and `jabara compress DIR` take from a checkpoint directory; leave out files that a checkpoint keeps beside its tensors, such as a scheduler state. `Npy` takes none, because a directory may hold `.npy` files that are data, not a checkpoint.
- `split` finds where each tensor sits in the file as a `Span` and hands the spans to `jabara.formats.splice.cut`, which returns the records, the `source` that the archive index stores, and every other byte of the file as the `remainder`. Jabara stores the remainder as one more tensor, `(remainder)`, always losslessly. `join` hands them to `splice.join`, which writes the file back. A format can also build a `Split` itself. `join` receives `source` as `split` returned it, without the `kind` and `remainder` that the archive index adds. A format whose `split` adds keys of its own to the `source` that `cut` returns takes them out in `join` before it calls `splice.join`, which refuses keys it does not know.
- `split` must not run code that the file holds. Take a pickle apart from its opcodes without running it: the only unpickler a format may call is PyTorch's restricted one, `torch.load(weights_only=True)`, and only under torch 2.10 or later on a file that starts with a zip header, as `TorchZip` does. `Npy` reads the header, a Python literal, with `ast.literal_eval`, which runs no code. An array of Python objects is a pickle; its bytes are kept as `uint8` and never read as objects.
- `join(split(f))` must rebuild `f` byte for byte when the tensors come back bit for bit. `exact` tells `join` whether they did: it is false when a lossy codec stored some tensor. `join` writes the file to `out`, an empty file open for writing; with `exact` it must write from the start to the end without seeking or reading. Before `compress_file` deletes the original, it runs `join` into a sink that keeps only a CRC-32 and compares the result with the original, so a `join` that raises or writes other bytes leaves the original in place. Raise `ArchiveFormatError` without the file's name; Jabara adds it. A file with checksums of its own, such as a zip, passes where it records them to `cut` (`Span.crc_at`, `Checksum`), and `splice.join` rewrites them after a lossy restore. A file whose checksums `join` cannot rewrite, such as a TensorFlow shard whose index keeps them, sets `Split.lossless_only` to the reason, and `compress_file` then refuses a lossy codec for it.
- `join` receives each tensor as a `TensorBytes` (`jabara.formats`), not as `bytes`: `len(tensor)` is its size in bytes, and iterating it once gives its bytes in order as a few buffers, which a restore decodes only as `join` takes them. Write each buffer as it comes (`out.writelines(tensor)`, or `for part in tensor: out.write(part)`) and the restore holds no tensor whole; `splice.join` does that. A `join` that needs a tensor whole calls `tensor.read()`, which costs a buffer of the tensor's size. A `join` written for 0.2.1, which used each tensor as `bytes`, now raises `TypeError` where it writes, joins, checksums or converts a tensor (a comparison with `bytes` is just false); replace the tensor by `tensor.read()` there, or write its buffers. A test that calls `join` itself wraps each buffer as `TensorBytes(data)`. A `join` reads the tensors from one thread at a time, one after another; taking the next before it finished this one is allowed and keeps the rest of this one in memory. That thread need not be the one that called `join`, but reading from two threads at once, such as one thread taking the next tensor while another still reads this one, is not supported and can raise `ValueError`. From 0.2.1 the signature changed from `join(self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[bytes], out: Path, *, exact: bool)` to `join(self, source: dict[str, JsonValue], remainder: bytes, tensors: Iterable[TensorBytes], out: BinaryIO, *, exact: bool)`.
- The `jabara` command knows only the built-in formats, which {doc}`../reference/formats` lists with the size of each entry. A format that your module registers works in Python code that imports the module, with `compress_file`, `decompress_file`, `compress_dir`, and `load_records`.
