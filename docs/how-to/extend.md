# Add a codec, an assigner, or a state schema

You can add a codec, an assigner, or a state schema without changing the rest of Jabara. Each is a subclass of an abstract base class. The four examples are complete scripts in `examples/extend/` in the clone. Each defines its class, writes an archive in a temporary directory, and checks what it reads back. The repository's tests run all four.

## Add a codec

A codec turns one chunk of one tensor into bytes and back. Subclass `Codec`, set `id` and `lossless`, implement `encode` and `decode`, and register the class with `@register_codec`. This codec splits each chunk into byte planes and compresses each plane with `lzma` from the standard library:

```{literalinclude} ../../examples/extend/custom_codec.py
:language: python
```

- `id` is `<name>/<version>`. The archive stores it, and a reader looks up the codec by it. Change the version when the payload format changes. `register_codec` raises `ValueError` for an id that is already registered, so import a module that registers a codec only once.
- `meta` gives the tensor's dtype, shape, and role, so the codec can choose a strategy from them. `data` and `payload` are `memoryview` objects, and `encode` returns `bytes`.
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
