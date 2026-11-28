# Add a codec, an assigner, or a state schema

This guide shows how to add each of the three things that you can replace without touching the rest of Jabara: a codec, an assigner, and a state schema. Each is a subclass of an abstract base class. The three examples are complete scripts in `examples/extend/` in the clone. Each one defines its class, writes an archive in a temporary directory, and checks what it reads back. The repository's tests run all three files.

## Add a codec

A codec turns one chunk of one tensor into bytes and back. Subclass `Codec`, set `id` and `lossless`, implement `encode` and `decode`, and register the class with `@register_codec`. This codec splits each chunk into byte planes and compresses every plane with `lzma` from the standard library:

```{literalinclude} ../../examples/extend/custom_codec.py
:language: python
```

- `id` is `<name>/<version>`. The archive stores it, and a reader finds the codec by it. Change the version when the payload format changes. `register_codec` raises `ValueError` for an id that is already registered, so a module that registers a codec must be imported once.
- `meta` tells the codec the tensor's dtype, shape, and role. The codec can choose a strategy from them. `data` and `payload` are `memoryview` objects, and `encode` and `decode` return `bytes`.
- A lossless codec must return, from `decode(encode(x))`, the same bytes as `x` for every chunk whose length is a multiple of `meta.itemsize`, including a chunk of length zero. `decode` receives `raw_length`, the length of the bytes that it must return.
- Jabara codes the chunks of one tensor on a thread pool with one codec instance. Keep no per-call state on `self`.
- A lossy codec sets `lossless = False` and must be deterministic: the same payload always decodes to the same bytes. The writer then needs `allow_lossy=True` (see {doc}`lossy`).
- A codec with settings declares a `Params` model, a pydantic `BaseModel` with `frozen=True` and `extra="forbid"`, and reads `self.params`. A delta codec sets `needs_ref = True` and receives the same chunk of the base tensor as `ref` (see {doc}`delta-checkpoints`).

The `jabara` command knows only the codecs that are registered when it starts, which are the built-in ones. A codec that your module registers is available to Python code that imports the module, such as `write_archive`, `save_state`, and `jabara.bench.compare`.

## Add an assigner

An assigner picks a `CodecChoice` for each tensor. Subclass `Assigner` and implement `choose`. This one keeps the weights bit-exact and stores every Adam moment as 8-bit codes:

```{literalinclude} ../../examples/extend/custom_assigner.py
:language: python
```

`choose` sees the `TensorMeta`, so it can use the name, dtype, shape, and role. It runs for every tensor, and a choice that names a lossy codec needs `allow_lossy=True` where you use the assigner. Pass an instance as `assign=`, as in this script, or to `compress_file`, `save_state`, or `jabara.hf.attach`. `JabaraCheckpointIO` also takes `assign=`, but it never writes a lossy tensor, so it raises `LossyNotAllowedError` for this assigner. For a choice by role alone, `RoleAssigner` does the same without a class (see {doc}`choose-codecs`).

## Add a state schema

A schema names the role of each tensor from its path in the nested state. Subclass `StateSchema` and implement `role`. This one names the roles of an Adafactor state, whose keys differ from Adam's:

```{literalinclude} ../../examples/extend/custom_schema.py
:language: python
```

`path` is the tuple of keys and indices that lead to the tensor, so `path[-1]` is the key of the tensor itself. The script flattens a nested state of NumPy arrays and writes the archive with `write_archive`. For a PyTorch state, pass an instance of the schema as `schema=` to `save_state`, as in {doc}`pytorch-loop`. A role is any string, so a new schema can introduce roles such as `adafactor_row`, and a `RoleAssigner` can then choose a codec for them.
