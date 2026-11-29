# Jabara design

Jabara is a unified library for compressing training checkpoints: model weights and optimizer state. Compression methods sit behind one codec interface (lossless coders, checkpoint differences, quantization), so they can be used, compared, and extended in the same way. The default is lossless: a checkpoint is restored bit for bit and training resumes as if nothing happened. This file fixes the data shapes and module boundaries. Code follows it; change this file first when a shape has to change.

## Goals and non-goals

- One interface for many methods. Lossless coders, checkpoint differences (delta), and quantization are all codecs. A user picks a codec per tensor role; a method author adds one class.
- Lossless by default. A restored tensor is bit-identical to the saved one, checked by a per-chunk checksum on every read. A lossy codec runs only when the caller opts in, and the archive records the error it introduced.
- Fair comparison is built in. `jabara.bench` runs any set of codecs on the same tensors with the same measurement (ratio, speed, round-trip check), in memory.
- Works inside the training loop: it needs no GPU. `threads` sets how many threads code chunks in parallel, the chunks of different tensors of one call together; the files of a directory are coded one after another, and the adapters compress inside the save call, so a save returns when the archive is written.
- Three things are replaceable without touching the rest: the codec, the optimizer state schema, and the framework adapter.
- Not a goal: a new compression method, beating existing codecs on ratio, GPU compression.
- Open: codecs that code several tensors jointly (ExCP prunes weights and moments together). The interface below codes one tensor at a time. Revisit after the first comparison run.

## Conventions

- Extension points are abstract base classes (`abc.ABC`): `Codec`, `Assigner`, `StateSchema`. A user extends Jabara by subclassing one of them; nothing else changes.
- Every value that crosses a boundary (archive index, codec parameters, codec choice, bench report, CLI output) is a pydantic v2 model with `frozen=True` and `extra="forbid"`. Reading a file means `Model.model_validate_json(...)`; a malformed file fails there, not deep in the code. `TensorRecord` stays a plain dataclass because it carries a buffer, not data to validate.
- Prefer a library over hand-written code: `pydantic` for schemas and JSON, `zstandard` for entropy coding, `typed-argument-parser` (over `argparse`) for the CLI, `numpy` for byte plane and arithmetic transforms.

## Layers

```
adapters   jabara.hf, jabara.lightning          framework glue (imports the framework lazily)
torch      jabara.torch                         nested state <-> archive (imports torch lazily)
core       jabara.container, codecs, assign,    bytes + dtype names + shapes only; depends on
           skeleton, schemas, formats, bench    numpy and zstandard, never on torch
files      jabara.files                         checkpoint files and directories <-> archives (imports torch lazily)
cli        jabara.cli                           `typed-argument-parser` front end over the layers above
```

The core modules never import torch. (The optional `zipnn/1` codec is the one exception at run time: see its entry under the codecs.) The core depends on numpy, zstandard, and pydantic. It handles a tensor as raw little-endian bytes plus a `TensorMeta`. `bfloat16`, which numpy lacks, is carried as 2-byte items with the dtype name `"bfloat16"`.

## Core types (`jabara.types`)

```python
Role = str  # "weight", "adam_m", "adam_v", "adam_vmax", "momentum", "muon_momentum", "step", "other"


class TensorMeta(BaseModel, frozen=True, extra="forbid"):
    name: str  # unique within an archive, e.g. "state/0/exp_avg"
    dtype: str  # validated against DTYPE_ITEMSIZE, e.g. "float32", "bfloat16", "int64"
    shape: tuple[int, ...]  # non-negative sizes
    role: Role = "other"
    # itemsize and nbytes are derived properties


@dataclass(frozen=True)
class TensorRecord:
    meta: TensorMeta
    data: Buffer  # raw little-endian bytes, len == meta.nbytes (bytes, memoryview, or a C-contiguous ndarray)
```

## Codec interface (`jabara.codecs`)

A codec turns one chunk of one tensor into bytes and back. It sees the tensor's metadata, so it can pick a strategy by dtype or role.

```python
class Codec(ABC):
    id: ClassVar[str]  # "<name>/<version>", stored in the index, e.g. "bytegroup-zstd/1"
    lossless: ClassVar[bool]  # True: decode(encode(x)) == x byte for byte
    needs_ref: ClassVar[bool] = False  # True: a delta codec; encode and decode require `ref`
    Params: ClassVar[type[BaseModel]]  # pydantic model of this codec's parameters (frozen, extra="forbid")

    def __init__(self, params: BaseModel | None = None) -> None: ...  # self.params = params or self.Params()
    @abstractmethod
    def encode(self, data: memoryview, meta: TensorMeta, ref: memoryview | None = None) -> bytes: ...
    @abstractmethod
    def decode(
        self, payload: memoryview, meta: TensorMeta, raw_length: int, ref: memoryview | None = None
    ) -> bytes | bytearray | memoryview: ...
    def with_threads(self, threads: int) -> "Codec | None": ...  # default: None
```

Adding a codec is one subclass plus `@register_codec`:

```python
@register_codec
class Zstd(Codec):
    id = "zstd/1"
    lossless = True

    class Params(BaseModel, frozen=True, extra="forbid"):
        level: int = 3

    def encode(self, data, meta, ref=None): ...
    def decode(self, payload, meta, raw_length, ref=None): ...
```

- `decode(encode(x)) == x` byte for byte for every lossless codec, for any chunk whose length is a multiple of `meta.itemsize` (including zero).
- `decode` returns `bytes`, a new `bytearray`, or a memoryview of unsigned bytes (format `B`, one contiguous dimension) over a new buffer, which the caller then owns. A codec whose library returns a `bytearray`, or that builds the chunk in a numpy array, does not copy it: on the container's thread pool such a copy holds the GIL, so the pool's threads would make it one at a time. Where the container takes a result (`decode_chunks`, which `Archive.read`, `verify`, and `compare` use, and `seal_chunks`), any other type, or a memoryview that is not one-dimensional, of format `B`, and contiguous, raises `TypeError` naming the codec and what was wrong, before the length and CRC-32 checks, so a codec's mistake is not reported as a corrupt archive. The check copies nothing. The buffer must be a new one for every call: a codec that reuses its output buffer across chunks returns wrong data that the per-chunk check cannot catch, because the check runs before the next call overwrites the buffer.
- `ref` is the same chunk of the same tensor in a base checkpoint. Only codecs with `needs_ref` read it; the container passes `None` to the others. A delta codec given no `ref` raises `MissingBaseError`.
- A lossy codec (`lossless = False`) must be deterministic: decoding the same payload always yields the same bytes. That is a property of decode only: it does not make two writers produce the same payload (see `quant8-log/1` below). `params` carry its settings (for example the number of bits).
- `with_threads(threads)` returns a copy of the codec that codes one chunk with at most `threads` threads of its own, or `None` for a codec without threads of its own, which is the default. It is for a codec that holds the GIL while it works, so the container's thread pool cannot run two of its chunks at once. When it returns a copy and the caller asked for more than one thread, `encode_chunks` and `decode_chunks` code the chunks one after another with that copy instead of on the pool, so the codec's threads are the only ones working. In a call that codes several tensors, such a tensor waits until no pool thread works, is coded alone in that way on the calling thread, and only then do the chunks of the next tensors go to the pool. `decode_chunks` decodes every chunk before it checks the lengths and CRC-32 values, and runs the checks on the pool, so the copy's threads and the pool's never work at the same time. The copy must be an instance of the same class with the same `id` and `params`; `encode_chunks` and `decode_chunks` raise `TypeError` naming the codec otherwise. The copy must also encode every chunk to the same payload as the original and decode every payload to the same bytes, which the container does not check: the index records the original's id and params, `seal_chunks` computes a lossy chunk's CRC-32 from the original's decode, and a reader at `threads=1` decodes with the original, so a copy that differs would make an archive's bytes, or whether it reads back, depend on `threads`. The instance `get_codec` returns uses one thread. The check decode of a lossy chunk (`seal_chunks`) stays on the pool.
- A codec instance is built with its parameters: `get_codec(codec_id, params)` validates `params` (a JSON object, for example `{"level": 3}`) with the codec's `Params` model and returns a configured instance. The index records the id and the full `params` dump, so a reader rebuilds the same instance. Invalid parameters raise `pydantic.ValidationError`.
- Registry: `register_codec(cls)` is a class decorator keyed by `cls.id`; registering the same id twice raises `ValueError`. `get_codec(codec_id, params=None) -> Codec`. `codec_ids() -> list[str]`. An unknown id raises `UnknownCodecError` naming the id.
- Built-in codecs:
  - `raw/1`: identity.
  - `zstd/1`: Zstandard on the chunk as is.
  - `xor-delta/1` and `sub-delta/1`: difference against `ref` (bitwise XOR of the bytes; wrap-around subtraction of the values viewed as unsigned integers of `itemsize` bytes), then an inner lossless codec named in `params` (`inner: str = "bytegroup-zstd/1"`, `inner_params: dict`). The inner codec must be lossless and must not need a ref. Lossless, `needs_ref = True`. `sub-delta/1` has no unsigned integer for 16-byte items, so `complex128` raises `UnsupportedDtypeError`; `xor-delta/1` takes every dtype.
  - `quant8-linear/1` and `quant8-log/1`: 8-bit quantization of a float chunk, then Zstandard (`params`: `level: int = 3`). Lossy, deterministic. Float dtypes (`float16`, `bfloat16`, `float32`, `float64`) only; any other dtype raises `UnsupportedDtypeError`. NaN, an infinity, or a value range that overflows float64 raises `NonFiniteError`; nothing is clamped. Values are widened to float64 (`bfloat16` through its float32 bit pattern) and quantized per chunk. Each chunk stores at most 256 reconstruction values, rounded once to the tensor's dtype (nearest, ties to even), and decoding looks them up: no floating-point arithmetic runs on the reader, so a payload decodes to the same bytes, and passes the same CRC-32, on every machine. The same input does not give the same payload on every machine for `quant8-log/1`: its encoder builds the grid with the platform's `log` and `exp`. Layouts and bounds are below.
  - `zipnn/1`: wraps the `zipnn` package (extra `jabara[zipnn]`). Lossless. Accepts `float16`, `bfloat16`, and `float32`; any other dtype raises `UnsupportedDtypeError`. `zipnn` holds the GIL for a whole call and runs the call on threads of its own, so `zipnn/1` overrides `with_threads` to pass it the caller's thread count; its payloads are the same for every thread count. `zipnn` 0.5 writes into `float32` and `bfloat16` input, even read-only input, so `zipnn/1` encodes a private copy of those chunks; `float16` input, which it leaves as it is, and payloads go to `zipnn` without a copy (the extra pins `zipnn>=0.5,<0.6` for that reason, and a test checks it), and `decode` returns the `bytearray` that `zipnn` returns. The package is imported on first use, not when `jabara` or `jabara.codecs` is imported. A missing package raises `MissingDependencyError` naming the extra (it tells a uv user to add `--extra zipnn` to the `uv sync --no-dev` command, because `uv sync` installs exactly the extras it names and `--no-dev` leaves out the test tools, and a pip user to run `pip install ".[zipnn]"`, as the installation page words it). `zipnn` itself imports torch at module level (and requires it), so the first `zipnn/1` encode or decode in a process loads torch; the codec filters torch's `torch.jit.script` `FutureWarning` around that one import, so it reaches no caller. The import runs once per process, under a lock, so threads that race on the first call import in turn and the later ones find the class; after it, no encode or decode touches the warnings filters. `warnings.catch_warnings` is not thread-safe, so a filter another thread installs during that single import may be lost; a failed import is not kept, and the next call tries again. The other codecs do not load torch.
  - `bytegroup-zstd/1`: split the chunk into `itemsize` byte planes (all first bytes, all second bytes, ...), compress each plane with Zstandard, and concatenate with a small header of plane lengths. Decoding writes each plane into a numpy array and returns a memoryview of it. Trained floats have near-random low mantissa bytes and compressible sign/exponent bytes, so separating the planes lets the entropy coder work on each on its own. For `itemsize == 1` it behaves like `zstd/1`.

### Quantization payloads and error bounds

Both payloads start with the table size in bytes (uint16, little-endian) and the table: `K <= 256` entries of `itemsize` bytes, little-endian values of the tensor's dtype. The Zstandard-coded 8-bit codes, one per item, come last. Decoding replaces each code with its table entry. The layout changed in place under the `/1` ids before any release; there is no other `/1` layout.

- `quant8-linear/1`: table, then codes. `lo` is the chunk minimum and `scale` is `(max - min) / 255` in float64. When that quotient is subnormal, rounding can shrink it (to zero, or until the top code would pass 255), so `scale` is raised to the next float64 until `rint((max - min) / scale) <= 255`. Code `c` is `rint((x - lo) / scale)`. Entry `c` is `lo + c * scale` kept inside `[min, max]` and rounded to the dtype, for `c` up to the largest code used, except entry 0, which is `lo` itself. When the minimum is zero, `lo` is `-0.0` if the chunk holds a `-0.0` and `+0.0` otherwise; any other entry that is zero in the dtype is stored as `+0.0`, so no entry but entry 0 is `-0.0`. A chunk whose items all have the same bits has one entry, `lo`, and decodes exactly, `-0.0` included.
- `quant8-log/1`: table, then the sign plane, `ceil(n / 8)` bytes of `numpy.packbits` over the sign bits (`-0.0` counts as negative), then codes. Code 0 means an exact zero; entry 0 is `+0.0`. For the nonzero items, `ln_min` is the smallest `ln|x|` in the chunk and `step` is `(ln max - ln min) / 254`, raised like `scale` when needed. Code `c` in 1..255 is `1 + rint((ln|x| - ln_min) / step)`, and entry `c` is `exp(ln_min + (c - 1) * step)` kept inside `[min|x|, max|x|]` and rounded to the dtype. Decoding sets the sign bit from the plane. A chunk whose nonzero items share one magnitude decodes exactly. The encoder computes `ln_min`, `step`, and the table entries with the platform's `log` and `exp`, which can round differently in the last bit on another platform, so the same input can give a different payload there, and the archive's bytes then differ. The table is stored in the payload and decoding calls neither `log` nor `exp`, so every payload decodes to the same values on every platform, passes the same CRC-32, and passes `verify` there. In a test that moved `log` and `exp` by one unit in the last place, the payloads of float64 chunks changed in 200 of 200 chunks; in the same test, the payloads of float16 and float32 chunks did not change in that sample. The error bound below held for every changed payload.
- Keeping each entry inside the chunk's range never moves it away from an input, and it keeps `exp` of a rounded exponent from overflowing near the largest float64. `bfloat16` entries are rounded from float64 once (round-to-odd to float32, then to nearest even), not twice.

Bounds, per chunk, with `x` the original value, `x_hat` the decoded one, `scale = (max - min) / 255` and `step = (ln max|x| - ln min|x|) / 254` the exact quotients, and `tiny` the smallest positive subnormal of the dtype (2^-1074 for `float64`, 2^-149 for `float32`, 2^-133 for `bfloat16`, 2^-24 for `float16`):

- Linear: `|x - x_hat| <= m * scale / 2 + 2^-48 * max|x| + tiny`.
- Log: `|x - x_hat| <= m * |x| * (exp(step / 2) - 1) + 2^-40 * |x| + tiny`.
- `m` is 1 for `float64` and 2 for `float16`, `bfloat16`, and `float32`: `x` is a value of the dtype, so rounding a float64 entry to the nearest value of the dtype lands at most as far from the entry as `x` is.
- The relative terms are float64 evaluation error. `exp` and `ln` of arguments up to about 745 in magnitude lose up to about 745 * 2^-52, roughly 2^-42.5, relative, which is why the log term is larger. `tiny` covers rounding near zero, which is absolute, not relative, and the raised `scale` or `step` of a subnormal range.
- Linear raises `NonFiniteError` when `max - min` overflows float64 (for example `[-1e308, 1e308]`). Every other finite chunk is coded within these bounds. Its error is then finite: it is at most `max - min` (linear) or `max|x|` (log), so the writer's refusal of a non-finite `max_abs_err` never applies to these codecs.
- Log keeps exact zeros, including `-0.0`, and every sign. Linear stores no sign for a zero. In a chunk whose minimum is zero, every zero decodes to `-0.0` if the chunk holds a `-0.0` and to `+0.0` otherwise; so a chunk that mixes `0.0` and `-0.0` decodes all its zeros to `-0.0`. In a chunk with a negative value, a zero decodes to `+0.0` or to a nonzero value within the bound. No decoded value leaves `[min, max]` (linear) or `[min|x|, max|x|]` in magnitude (log).
- The writer decodes each lossy chunk once and stores the measured largest absolute difference in `max_abs_err`. `tests/jabara/test_quant.py` checks that value and these bounds on random, wide, constant, single-item, subnormal, and near-maximum chunks of every float dtype.

## Assignment (`jabara.assign`)

```python
class CodecChoice(BaseModel, frozen=True, extra="forbid"):
    codec_id: str
    params: dict[str, JsonValue] = {}
    fallback: "CodecChoice | None" = (
        None  # used when a delta codec is chosen but the base has no matching tensor; must not need a ref
    )


class Assigner(ABC):
    @abstractmethod
    def choose(self, meta: TensorMeta) -> CodecChoice: ...
```

Built in: `DefaultAssigner` sends float dtypes (`float16`, `bfloat16`, `float32`, `float64`) to `bytegroup-zstd/1` and everything else to `zstd/1`. `UniformAssigner(choice)` applies one choice to float tensors and the default to the rest. `RoleAssigner({role: choice}, default=DefaultAssigner())` picks by role, so weights and each kind of optimizer state can use different codecs.

## Archive format, version 1 (`jabara.container`)

One file, conventionally `<original name>.jbr`. Written front to back in one pass; read from the back.

```
offset 0      MAGIC      8 bytes   b"JABARA\x00\x01"
              chunks     ...       encoded chunks, back to back, in any order
              index      N bytes   UTF-8 JSON
              N          8 bytes   unsigned little-endian
              crc        4 bytes   CRC-32 of the index bytes, unsigned little-endian
end           MAGIC_END  8 bytes   b"\x01\x00ARABAJ"
```

Index:

```json
{
  "format": 1,
  "writer": "jabara 0.0.1",
  "tensors": [
    {
      "name": "state/0/exp_avg", "dtype": "float32", "shape": [1024, 1024], "role": "adam_m",
      "codec": "bytegroup-zstd/1", "params": {"level": 3}, "lossless": true, "max_abs_err": null,
      "chunks": [{"offset": 8, "length": 3301201, "raw_length": 4194304, "crc32": 2868790293}]
    }
  ],
  "skeleton": null,
  "source": {"kind": "tensors"},
  "base": null
}
```

- A tensor's raw bytes are split into chunks of `chunk_size` bytes (default 16 MiB, rounded down to a multiple of `itemsize`, at least one item). `chunk_size` is at most `MAX_CHUNK_SIZE`, 256 MiB; `write_archive` raises `ValueError` above it. Each chunk is encoded on its own, so chunks compress and decompress in parallel and memory stays bounded. A zero-byte tensor has an empty `chunks` list.
- `crc32` is the CRC-32 (`zlib.crc32`) of the bytes a reader must produce for the chunk: the original bytes for a lossless codec, the decoded bytes for a lossy one. A reader checks it after decoding and raises `ChecksumError` on mismatch.
- `lossless` copies the codec's flag. For a lossy codec the writer decodes each chunk once, compares it with the input, and stores the largest absolute difference over the tensor in `max_abs_err` (a finite JSON number; `null` for lossless tensors). Equal items, and NaN decoded as NaN, count 0; NaN against a number counts as infinite. `write_archive` raises `ValueError` when a lossy chunk decodes to a length other than its raw length, or when the error of a tensor is not finite.
- `skeleton` and `source` are opaque JSON to the container. `write_archive` stores `source` as `{"kind": "tensors"}` when the caller gives none. Before it creates the file, `write_archive` checks that an index holding them serializes and parses back, and raises `ValueError` if not: the reader's JSON parser stops at a fixed nesting depth (about 200 levels with pydantic 2.14), so deeper JSON is refused at write time instead of producing an archive no reader can open. The writers in this repository use three shapes: `{"kind": "tensors"}` (plain tensors, no file to restore), `{"kind": "safetensors", "header": "<the file's JSON header, UTF-8 text>"}`, and `{"kind": "torch"}` (written by `jabara.torch.save_state`; `skeleton` holds the nested structure).
- The index is the pydantic model `ArchiveIndex` (`format: Literal[1]`, `writer`, `tensors: list[TensorEntry]`, `skeleton`, `source`, `base: BaseRef | None`), with `TensorEntry` (the `TensorMeta` fields plus `codec`, `params`, `lossless`, `max_abs_err`, `chunks: list[ChunkEntry]`) and `ChunkEntry` (`offset`, `length`, `raw_length`, `crc32`). `ArchiveIndex.model_json_schema()` is the published schema of the format.
- The index must agree with itself and with the file. In `ChunkEntry`, `offset` and `length` are non-negative, `raw_length` is 1 to `MAX_CHUNK_SIZE`, and `crc32` fits in 32 bits. In `TensorEntry`, every `raw_length` is a multiple of `itemsize` and the `raw_length`s add up to `nbytes` (so a zero-byte tensor has no chunks, and a tensor with a chunk missing is refused). In `ArchiveIndex`, tensor names are unique. Every chunk lies between the magic and the index. The pydantic validators check the first three when the index is parsed and `Archive.open` checks the last; any violation raises `ArchiveFormatError` before a chunk is read. `verify` therefore cannot pass with bytes missing. The built-in codecs decode a chunk of a crafted file in memory proportional to its `raw_length`, so at most a small multiple of `MAX_CHUNK_SIZE`: `zstd/1` and `bytegroup-zstd/1` raise `ValueError`, before decompressing, for a Zstandard frame whose header declares more bytes than the chunk (or byte plane) holds, and they stop a frame that declares no size at that many bytes. The reader reports either as `ChecksumError`.
- `base` is `null` unless some tensor uses a delta codec. Then it is `{"name": "<file name of the base archive>", "index_crc": <its index CRC-32>}`. A reader given a base whose index CRC differs raises `BaseMismatchError`. A delta archive always refers to a full archive, never to another delta, so restoring needs exactly two files.
- A reader rejects a file whose magic, index CRC, or `format` it does not understand with `ArchiveFormatError`, before touching any chunk.

API:

```python
def write_archive(
    path,
    tensors: Iterable[TensorRecord],
    *,
    skeleton=None,
    source=None,
    assign: Assigner | None = None,
    threads: int | None = None,
    chunk_size: int = 16 << 20,
    base: "Archive | None" = None,
    allow_lossy: bool = False,
) -> ArchiveInfo: ...


class Archive:  # reader; also a context manager
    @classmethod
    def open(cls, path, *, base: "Archive | None" = None) -> "Archive": ...

    index: ArchiveIndex  # validated index

    def names(self) -> list[str]: ...
    def meta(self, name: str) -> TensorMeta: ...
    def read(
        self, name: str, *, threads: int | None = None
    ) -> bytes: ...  # raw little-endian bytes, checksum-verified
    def verify(self, *, threads: int | None = None) -> None: ...  # decode everything, raise on any mismatch
    def stats(self) -> list[TensorStats]: ...  # per-tensor raw and stored sizes, codec, role
    def close(self) -> None: ...
```

- `write_archive` writes to a new file next to `path`, named `path` plus `.<random hex>.tmp` and created exclusively, so a user's file that happens to have that name is never overwritten or deleted. It fsyncs it, renames it, and fsyncs the directory (on POSIX; Windows cannot sync a directory). A crash never leaves a half-written file under the final name, and once `write_archive` returns the archive survives a power loss, which `compress_file` relies on when it deletes the source. `write_safetensors` and the torch path of `decompress_file` do the same. On macOS `fsync` does not flush the drive's write cache (`F_FULLFSYNC` would), so there the guarantee stops at the drive. It consumes `tensors` lazily: it takes the next tensor when fewer than `2 × threads` chunks are in flight (below), so it holds the data of at most `2 × threads + 1` tensors at once, and of one with `threads=1`.
- `threads=None` means `min(8, os.cpu_count() or 1)`. `threads=1` runs inline with no pool. `threads < 1` raises `ValueError`. A tensor of one chunk that is read by itself (`Archive.read`, or the base of a delta tensor) is decoded on the calling thread, so such a `read` starts no thread. A tensor of one chunk in a call that codes several tensors goes to the pool like any other, which costs more than coding it inline when the chunk is a few kB. One call has one budget of `threads` threads, and the chunks of all its tensors share it: `write_archive` (and so `save_state`, `compress_file`, and the adapters), reading several tensors (`load_state`, `decompress_file`, `load_records`, the adapters' restore), and `verify` hand the chunks of every tensor to one pool in tensor and chunk order, so the chunks of different tensors are coded together. A delta tensor waits until no earlier chunk is in flight, then its base tensor is decoded on the same pool, and its own chunks follow. The files of a directory run one after another. A codec whose `with_threads` returns a copy codes the chunks of its tensor one after another with all `threads` threads inside each chunk while no pool thread works, and the archive is the same bytes as with `threads=1`.
- Order and bytes do not depend on which chunk finishes first: results are taken back in tensor and chunk order, the writer writes each payload when every earlier one is written, and the index lists tensors and chunks in that order, so the file is the same bytes for every `threads`. Errors come out in the same order as when each tensor was coded to the end before the next was looked at: an error of a chunk is raised after every earlier chunk's result, a refusal of a tensor (a duplicate name, a wrong length, `LossyNotAllowedError`, `MissingBaseError`, an exception from the `tensors` iterable) once every earlier tensor is written, and a failed check decode of a lossy chunk once every chunk of its tensor is encoded. On an error or an interrupt, chunks not yet started are cancelled, the call waits for the running ones, and no pool thread outlives it.
- Memory in flight: at most `2 × threads` chunks are in flight at once, counting a chunk from when it goes to the pool until the caller takes its result in order, so a fast chunk waits for a slow earlier one in that count. A write holds the encoded payload of each, about `2 × threads × chunk_size` bytes, and writes it out when its turn comes; a read holds the stored payload and the decoded bytes of each, reads a chunk from the file only when it goes to the pool, and holds the decoded chunks of the tensor it returns, which `read` and `load_state` return whole; `verify` drops each decoded chunk once it is checked. A tensor coded with a codec whose `with_threads` returns a copy is coded whole, as before: its payloads, or its stored and decoded chunks, are held together. A delta tensor also holds its whole decoded base tensor while it is coded, as before; the base's chunks count in the same `2 × threads`, because they start when no earlier chunk is in flight.
- `ArchiveInfo` and `TensorStats` are pydantic models. `ArchiveInfo` reports raw bytes, stored bytes, and elapsed seconds.
- `jabara.bench` uses the same chunking, thread pool, and per-chunk checks as the archive writer and reader: the chunk tasks that `write_archive` and `Archive.read` hand to the pool (codec `encode` per chunk; decode, then length and CRC-32 check), `encode_chunks` and `decode_chunks` for a codec whose `with_threads` returns a copy, and `seal_chunks` (per chunk, the CRC-32 a reader must produce and the largest absolute error). `CHUNK_SIZE` is the default chunk size.
- `write_archive` raises `LossyNotAllowedError` when `assign` picks a lossy codec and `allow_lossy` is false, `BaseMismatchError` when `base` is itself a delta archive, and `ValueError` when `path` is the file `base` reads (compared by device and inode, so a symlink or another spelling of the path counts; the new archive would replace the base it needs) and for a duplicate tensor name, data whose length is not `meta.nbytes`, a lossy decode of the wrong length, a `max_abs_err` that is not finite, or a `skeleton` or `source` that would not read back.
- `Archive` also exposes `path`, `index_crc` (the CRC-32 of the index, which a delta archive records), and `chunk_lengths(name)`. `read` raises `MissingBaseError` for a delta tensor when no base was given, and `BaseMismatchError` when the base has no tensor of that name, dtype, and shape.
- A base tensor is the reference of a tensor when name, dtype, and shape agree (`is_reference`). The role takes no part: it is a label for assigners and analysis, not part of the bytes, so a delta written against a base whose tensor has another role reads back. The writer, `Archive.read`, and `jabara.bench` all use this one rule.
- Chunk boundaries of a delta tensor are the same as in the base, so `ref` for chunk *k* is chunk *k* of the reference. A tensor with no reference falls back to the assigner's non-delta choice (`CodecChoice.fallback`).

## Comparison (`jabara.bench`)

```python
def compare(
    tensors: Sequence[TensorRecord],
    candidates: Mapping[str, Assigner],
    *,
    base: Sequence[TensorRecord] | None = None,
    threads: int | None = None,
    repeats: int = 1,
) -> BenchReport: ...
def candidates_for(names: Sequence[str] | None = None, *, with_base: bool = False) -> dict[str, Assigner]: ...
```

- Everything runs in memory, with no archive and no file. Every candidate codes the same tensors with the container's chunking (`CHUNK_SIZE`) and the same thread pool. There is one row per candidate and role. A candidate that is lossy runs without any opt-in. `repeats < 1` raises `ValueError`, and so does a record whose data length is not `meta.nbytes`, naming the tensor, as `write_archive` does.
- `base` holds the tensors delta candidates refer to, matched by `is_reference` (name, dtype, and shape). A tensor with no match uses the choice's `fallback`, or raises `MissingBaseError` if it has none. Each row counts such tensors in `fallback_tensors`. A candidate that chose a delta codec for some tensors but found a reference for none of them raises `MissingBaseError` instead of reporting rows that measure only its fallback, and so does a delta candidate run with no `base`.
- Before the first row, once per call: every candidate's tensors are resolved (so a `MissingBaseError` or a bad record fails before any timing), then each distinct codec and parameters encodes, seals, and decodes a slice of at most `WARMUP_BYTES` (64 KiB) of the first tensor it codes, split into one chunk per pool thread, so that no row pays for starting the pool's threads or for a codec's lazy imports and first call. It does not remove every order effect. The probe, run before the spin existed, is one codec (`zstd/1`) under two names, one 64 MiB float32 tensor, `threads=1`, a fresh process per run, both listing orders (issue #13); a difference is the first-listed row against the second-listed row, positive when the first-listed row is slower. Before the rounds, when each row ran all its repeats before the next row, at `repeats=3`: on a Core i5-7600K (60 runs), +0.05% in encode (95% bootstrap interval −0.16 to +0.20) and −0.27% in decode (−0.39 to −0.06), and at `repeats=1` −0.15% in encode (−0.24 to +0.12) and +0.04% in decode (−0.13 to +0.17); on a Xeon Gold 6226R, −0.36% in encode (−0.60 to −0.21) and +0.53% in decode (+0.42 to +0.80). The size and sign of the effect before the rounds depended on the machine. A bias of this size is below the single-run spread, but it is a bias, so a comparison that rests on differences of a few tenths of a percent runs each order or repeats the run.
- Per role, before timing: each candidate encodes once and computes the chunk CRC-32 values (`seal_chunks`); the payloads are then dropped. Timing runs in rounds across the candidates of the role, in the order of `candidates`: `warmup_passes` (1) untimed round, then `repeats` timed rounds. In a round each candidate in turn encodes (timed in a timed round), decodes the payloads it just encoded (timed in a timed round), and drops them. Each decode is checked against checksums sealed from the encode that produced its payloads: the CRC-32 of every payload is kept, and a pass whose payloads differ from the sealed ones (a lossy codec with a random encode, whose decode is still deterministic) is sealed again, untimed. Only one candidate's payloads are held at a time, as when each row ran alone, and each candidate encodes and decodes as many times as when each row ran alone. This changes when the warm-up happens: a candidate's warm-up decode now follows its warm-up encode in the first round, instead of following all its timed encodes, and each timed decode follows a timed encode of the same candidate. Every pass is timed with `time.perf_counter`. Roles run one after another, and rows are reported by candidate, then role. The passes of different candidates are close in time, and the order of the candidates reverses on every other timed round, so a steady drift in the machine's speed does not favour the same candidate in every round. Measured with this loop and without the spin (the probe above, 60 fresh processes per setting, on a Core i5-7600K with 2 pinned cores; the second machine was not measured with this loop), the median difference at `repeats=3` was +0.14% in encode (+0.03 to +0.19) and +0.13% in decode (+0.01 to +0.24), at most about 0.15%. At `repeats=1` it was −0.04% in encode (−0.14 to +0.16) and +0.32% in decode (+0.17 to +0.45): there is one timed round, in the order of `candidates`, so the order is never reversed. With an odd `repeats` one more round runs in the forward order than in reverse. Round-robin does not remove run-to-run noise either, so a difference below the spread of `encode_seconds_all` and `decode_seconds_all` is not a ranking. `encode_seconds_all` and `decode_seconds_all` hold every run in run order, so the spread is visible, and `encode_seconds` and `decode_seconds` are the smallest of them.
- The seconds are the codec's own encode and decode over the chunks: `Codec.encode` (or `Codec.decode` plus the length and CRC-32 check of each decoded chunk) of every chunk of every tensor of the role, on the thread pool with the chunks of different tensors of the role in flight together, at most `2 × threads` at a time, as in a real write and read (or, for a tensor whose codec's `with_threads` returns a copy, with that copy one chunk after another, and then the decode checks on the pool), starting from bytes in memory. They are the codec's share of a save or load, not its cost, and they leave out creating the thread pool, building codecs, joining chunks, and comparing the output. Throughput is `raw_bytes / seconds`.
- A timed pass allocates its output, as a real save or load does: the payloads of an encode and the decoded chunks of a decode are new memory, and `compare` does not reuse buffers across passes. On Linux the first write to each new 4 KiB page is a minor page fault, which the pass pays (measured before the spin existed: `zstd/1`, `threads=1`, a 64 MiB float32 tensor, Core i5-7600K, glibc 2.39: a decode that writes into fresh memory takes about 16,000 faults and a third more time than one that reuses freed memory). How many pages a pass faults in depends on the allocator's history: glibc keeps freed blocks for reuse only below a threshold that it raises to at most 32 MiB, so 16 MiB chunks are partly reused and larger blocks never are. `Archive.read` and `write_archive` pay the same faults.
- What a real save or load adds, which no row times: `write_archive` also computes the CRC-32 of the input, decodes the whole base tensor before coding a delta tensor (`base.read`), decodes every chunk of a lossy tensor once more to check it and compute `max_abs_err` (`seal_chunks`), and writes the file; `Archive.read` also decodes the whole base tensor before decoding a delta tensor, and reads the file. Each row says which of these applies to it: `needs_base` (a tensor of the row is coded with a delta codec, so a save and a load decode the base tensor first) and `check_decode` (a tensor is coded with a lossy codec, so a save decodes it once more; always `not lossless`). End-to-end save and load times are measured by the experiment harness on real files, not here.
- A row's thread scaling is what `write_archive` and reading the tensors of an archive get from `threads`: the codec under a Python thread pool that codes the chunks of all tensors of the role together, or, for a codec whose `with_threads` returns a copy (`zipnn/1`), that copy with all `threads` threads coding one chunk at a time. A codec on the pool scales only as far as its work runs without the GIL. A step that holds the GIL runs on one thread at a time, and when it writes a whole chunk into fresh memory, such as `bytes` of a numpy array or a `+` of two `bytes`, the page faults run under the GIL as well. Such a copy kept the decode of `bytegroup-zstd/1` at about 1.1x of its 1-thread speed with 8 threads; the built-in codecs therefore return a memoryview of the array they decode into and assemble a payload with one `b"".join`. What this change changed, from the diff: the encode and decode of `bytegroup-zstd/1`, `xor-delta/1`, `sub-delta/1`, `quant8-linear/1`, and `quant8-log/1`, which copied a whole chunk (`tobytes()`, or a `+` of `bytes`) while holding the GIL. The code of `raw/1`, `zstd/1`, and `zipnn/1` is the same before and after, so no measured change of those rows is an effect of this change. Of the changed codecs only `bytegroup-zstd/1` was measured. Measured before the spin existed: on 8 cores of a Xeon Gold 6226R without hyperthreads, one synthetic 128 MiB float32 tensor, `repeats=3`, median [min..max] of 5 fresh processes per cell, in MB/s (MB = 10^6 bytes); stored sizes are identical and every row is bit-exact. `bytegroup-zstd/1` at 1 and 8 threads: encode 304 and 753 [713..804] before, 331 and 1729 [1631..1762] after; decode 594 and 672 [649..680] before, 703 and 3825 [3671..3900] after. At 8 threads that is 2.3x in encode and 5.7x in decode the speed before the change; after it, 8 threads give 5.2x (encode) and 5.4x (decode) of the 1-thread speed. The other candidates moved too, in the same runs, and their code did not change: `zstd/1` encode 424 and 1558 [1519..1578] before, 415 and 2338 [2173..2358] after (at 4 threads 1082 and 1612), decode 646 and 3890 before, 646 and 3939 after; `zipnn/1` encode 379 and 1271 before, 377 and 1430 after, decode 671 and 4928 before, 662 and 5275 after. These are not effects of this change. In every process all three candidates ran in one `compare` call, so the unchanged candidates were measured together with the changed codec. A later measurement on the same cores, before the spin described below existed, showed that this is why they moved: `zstd/1` encoded at 1539 to 1558 MB/s in a call with the `bytegroup-zstd/1` of before this change and `zipnn/1`, at 2327 to 2334 MB/s with the current `bytegroup-zstd/1`, and at 2338 to 2359 MB/s alone (medians of 9 fresh processes per cell). The 8-thread speed is below 8 times the 1-thread speed: a 16 MiB `memcpy` on the same cores scales 6.7x at 8 threads with the default allocator (8.5x with `MALLOC_MMAP_MAX_=0`), and what bounds the rest was not isolated. Not established: other tensors (this table has no real weights), other machines, other dtypes, or the speed of a whole `write_archive` or `Archive.read`, which also compute and check the CRC-32 values and write the file; the raw data are kept outside this repository. `xor-delta/1` and `sub-delta/1` do not forward `with_threads` to their inner codec, so with `inner: "zipnn/1"` they are correct but gain nothing from `threads > 1`: each chunk runs zipnn with one thread on the pool, and zipnn holds the GIL, so the pool codes one chunk at a time.
- Right before each timed encode and each timed decode, the threads that code the pass spin for `SPIN_SECONDS` (0.1 s), untimed: each thread runs `zlib.crc32` over an 8 MiB buffer in a loop, which releases the GIL. With a pool, every pool thread and the calling thread spin at the same time, and a barrier holds each spin on a pool thread of its own. The calling thread spins too because it runs a codec whose `with_threads` returns a copy; the copy's own threads are out of `compare`'s reach. With `threads=1` there is no pool, and only the calling thread spins, so the spin starts no thread (the Pyodide demo runs this way). Once per call, before the warm-up, every pool thread and the calling thread also spin once on the new pool, which starts every pool thread; the barrier needs them all. The untimed round does not spin. `BenchEnvironment.spin_seconds` records the length.
- What led to the spin: without it, a candidate's time depended on the other candidates of the call, because the state of the processors when a pass starts depends on what ran before it. Measured before the spin existed on 8 physical cores of a Xeon Gold 6226R (`schedutil` frequency governor, glibc 2.39), one synthetic 128 MiB float32 tensor, `threads=8`, `repeats=3`, 9 fresh processes per cell. In a three-candidate call with the `bytegroup-zstd/1` of before the thread-scaling change and `zipnn/1`, `zstd/1` encoded at 0.65 of its throughput alone. With the current codecs, in an earlier job on an earlier tree, the median ratio of encode throughput in company to throughput alone, over the calls of two, three, and four candidates, was about 0.95 for `zstd/1`, 0.91 for `bytegroup-zstd/1`, 1.10 for `zipnn/1`, and 0.58 for `raw/1`. At `threads=1` the three codecs moved by at most about 5%. Loading all 8 cores for 100 ms before each pass removed the effect for `zstd/1` and `bytegroup-zstd/1` at `threads=8` and for the decode of `raw/1` at `threads=1`; 30 ms did not (`zstd/1`: 0.84). In that measurement the spin ran on 8 threads of its own, also at `threads=1`, and not on the pool's threads. Whether it acts through the processors' clock frequency or through another warm-up of loaded cores was not isolated.
- Measured with the spin as built and without it (`main` before the spin), on the same machine with the same tensor, at `threads=8` and `threads=1`, `repeats=3`, 9 rounds with a fresh process per cell. A company-to-alone ratio is, per round, the geometric mean of a candidate's throughput in each of its six calls with others (with each of two partners in both orders, and all four candidates in two orders) over its throughput alone in the same round; the figure is the median over the rounds, with its 95% bootstrap interval over rounds. The spin is kept for one result: at `threads=8` it narrowed the spread of `zstd/1` and `bytegroup-zstd/1` measured alone. Over 9 fresh processes, `zstd/1` encoded at 2187 to 2629 MB/s before the spin and at 2649 to 2712 MB/s after it, and decoded at 3844 to 4636 and at 4641 to 4713 MB/s; `bytegroup-zstd/1` encoded at 1761 to 1980 and at 2013 to 2043 MB/s, and decoded at 3869 to 4285 and at 4162 to 4292 MB/s. It did not narrow the spread of `zipnn/1` (encode 1176 to 1240 before, 1189 to 1249 after; decode 4991 to 5179 and 5224 to 5474) or of `raw/1` (encode 1308 to 2902 and 1951 to 3688). It also raised the figures alone (`zstd/1` encode median 2341 MB/s before, 2672 after), so rows from before and after the spin do not compare. The spin is not a fix for the effect that candidates have on each other: it moved the ratios in both directions (each pair below is before, then after). At `threads=8`, towards 1: `zstd/1` encode 0.885 (0.792 to 0.922) and 0.926 (0.910 to 0.936); `bytegroup-zstd/1` encode 0.855 (0.824 to 0.925) and 0.942 (0.922 to 0.959), decode 0.904 (0.860 to 0.940) and 0.969 (0.956 to 0.975); `raw/1` encode 0.650 (0.493 to 0.729) and 0.735 (0.575 to 0.774). Away from 1: `zipnn/1` encode 1.111 (1.102 to 1.126) and 1.160 (1.150 to 1.169), decode 1.024 (1.009 to 1.030) and 1.112 (1.105 to 1.131); `zstd/1` decode 0.959 (0.819 to 0.972) and 0.936 (0.917 to 0.943), and in its two calls with `raw/1` alone, `zstd/1` listed first and second, 0.926 (0.799 to 0.966) and 0.952 (0.809 to 0.960) before, 0.831 (0.830 to 0.840) and 0.831 (0.816 to 0.837) after. At `threads=1`: `raw/1` decode towards 1, 0.955 (0.940 to 0.964) and 0.999 (0.994 to 1.004), and 0.752 and 0.998 in the call of all four with `raw/1` last; `raw/1` encode away from 1, 1.006 (0.989 to 1.009) and 1.073 (1.040 to 1.093), and 0.864 and 1.195 in the call of all four with `raw/1` last; the pooled ratios of `zstd/1`, `bytegroup-zstd/1`, and `zipnn/1` stayed within 4% of 1 before and after. The intervals before and after do not overlap for the two `zipnn/1` ratios at `threads=8`, the decode ratio of `bytegroup-zstd/1`, the two `raw/1` ratios at `threads=1`, and the two `raw/1` cells at `threads=1` named above. They overlap for the others, so those moves are within the spread of 9 rounds. The causes of the differences that remain and of the ones that grew were not isolated. Before the spin, an intervention traced the faster encode of `zipnn/1` beside `zstd/1` to the allocator (below); no intervention ran with the spin, so that cause is not established for any figure after it. What follows for users: with the spin, a codec's number in one call with other candidates differed from its number alone by a factor of 0.82 to 1.23 on this machine (the median over rounds of each call, for `zstd/1`, `bytegroup-zstd/1`, and `zipnn/1`; for `raw/1`, 0.61 to 0.84 at `threads=8` and 0.99 to 1.20 at `threads=1`), so numbers meant for publication come from one candidate per process: `jabara bench --candidates <id>` once per codec, each in a process of its own.
- What the spin changes about the seconds: each timed run starts on processors that the pool's threads and the calling thread have just kept busy for `SPIN_SECONDS`. What this was observed to change is the spread of a candidate measured alone (above). The seconds stay the codec's share of a save or load and are not a prediction of how long a save or load takes; whether the processors are in the same state during a long save or load was not measured. On the machine above at `threads=8`, with the same 128 MiB float32 tensor (on a tree before the spin; `write_archive` does not spin), the first `write_archive` in a fresh process encoded the chunks with `zstd/1` at 1983 MB/s on tmpfs and 1988 MB/s on a local disk (medians of 9 processes; a second job: 2057 and 2009 MB/s). In `compare`, `zstd/1` alone encoded at 2338 MB/s without the spin and at 2672 MB/s with the spin as built (medians of 9 processes, other jobs). A second save in the same process, after the first save and a read, encoded the chunks at 2292 to 2335 MB/s (both jobs, both file systems, with the library's fsync), nearer the figure of `compare` without the spin than with it. With an external 100 ms load of all 8 cores before each phase of a save, the first save encoded at 1817 MB/s on tmpfs and 2359 MB/s on a local disk, and the second at 3201 and 3186 MB/s. In the first job, the encode of the chunks was 33% (local disk) to 51% (tmpfs) of the time of the first save, and the decode 19% of the time of the first read.
- Candidates that share one call can also change each other's time through the allocator: the memory one pass frees decides how many pages the next pass faults in (see the page faults above). Measured before the spin existed, on the machine above at `threads=8`, 4 rounds: `zipnn/1` encoded at 1.175 (95% bootstrap interval 1.140 to 1.206) of its throughput alone when `zstd/1` shared the call. The effect stayed with a 100 ms load of all cores before each pass by 8 threads of their own (1.154), and went away when glibc kept freed memory in the process (`MALLOC_MMAP_THRESHOLD_=33554432`, `MALLOC_TRIM_THRESHOLD_=1073741824`, `MALLOC_TOP_PAD_=268435456`: 1.003). With both that load and an allocator that returns no freed memory (`MALLOC_MMAP_MAX_=0` with the same trim and top-pad settings), the ratios of `zstd/1`, `bytegroup-zstd/1`, and `zipnn/1` were 1.010, 0.999, and 1.003. The spin does not change the allocator's state, and a process cannot reset its allocator.
- `stored_bytes` is the sum of chunk payload lengths. It leaves out the archive index and magic.
- The report has no memory number. A `tracemalloc` peak is mostly the payloads and decoded chunks held at once, misses the memory that native code allocates (which differs by codec), and grows with `threads`, so it does not compare codecs. `compare` does not trace.
- `bit_exact` and `max_abs_err` are recomputed from the decoded bytes. `lossless` is the codec's own flag. When any decode pass (warm-up or timed) raises `ChecksumError`, the row records the reader's message in `decode_error` and has `decode_seconds = null`, `bit_exact = false`, and `max_abs_err = null`. A failed decode stops at the first bad chunk, so a time for it would rank a broken codec as fast; the model refuses a row with both a `decode_error` and a `decode_seconds`, or with neither.
- `BenchReport` is a pydantic model: `bench: Literal[1]`, `environment: BenchEnvironment`, `rows: list[BenchRow]`. `report.model_dump_json()` is the file the demo page and the paper tables read, and `BenchReport.model_json_schema()` is its schema.
- `BenchEnvironment`: `jabara`, `python`, `platform`, `machine` (`platform.machine()`), `cpu_model` (`str | None`, the processor name: `sysctl machdep.cpu.brand_string` on macOS, `model name` in `/proc/cpuinfo` on Linux, `null` where the OS reports none), `cpu_count` (`int | None`), `load_average_1m` (`float | None`, read once before the first candidate runs; `null` where the OS has none), `threads`, `repeats`, `warmup_passes`, `spin_seconds` (`SPIN_SECONDS`, the untimed spin before each timed pass), `chunk_size`, `numpy`, `zstandard` (versions), `optional_packages` (versions of `torch` and `zipnn`, each included when it is loaded in the process at the end of the run; `zipnn/1` loads both).
- `BenchRow`: `candidate`, `role`, `codecs` (list of `CodecUse`: `codec_id`, `params`, `tensors`), `raw_bytes`, `stored_bytes`, `encode_seconds`, `encode_seconds_all` (`list[float]`), `decode_seconds` (`float | None`), `decode_seconds_all` (`list[float] | None`), `decode_error` (`str | None`), `lossless`, `needs_base`, `check_decode`, `bit_exact`, `max_abs_err` (`float | None`), `fallback_tensors` (tensors for which the candidate chose a delta codec and the fallback ran). A row covers all tensors of one role, in one pass over them. A candidate is an assigner, so a row can code its tensors with more than one codec (a non-float tensor under `UniformAssigner`, a fallback, a `RoleAssigner`); `codecs` lists each distinct pair of codec id and full parameters (defaults filled in, as `TensorEntry.params` records them) with the number of tensors it coded, sorted by id. The model refuses a row whose `encode_seconds` is not the smallest of `encode_seconds_all`, and likewise for decode. The compression measure is `stored_bytes / raw_bytes`, reported as percent of the original size.
- `candidates_for` builds candidates keyed by codec id, each applied to float tensors with `UniformAssigner` (other tensors get the default choice). Without `names` it is every registered lossless codec that needs no ref, plus the delta codecs when `with_base` is true, minus each codec whose optional package is missing (found by encoding one float32 value, which raises `MissingDependencyError`); each skipped codec is named in a `UserWarning`, so an install without the `zipnn` extra runs the default set without `zipnn/1`. Named codecs are taken as given, lossy ones included; a named codec whose package is missing raises `MissingDependencyError` when `compare` runs it. A delta candidate's fallback is `bytegroup-zstd/1`.

## Nested state (`jabara.skeleton`)

Optimizer and model state are nested dicts and lists whose leaves are tensors or plain values. `flatten` separates the two; `unflatten` puts them back.

```python
def flatten(
    obj, is_tensor: Callable[[object], bool], attrs: Callable[[object], dict[str, JSON]] | None = None
) -> tuple[JSON, list[tuple[str, object]]]: ...
def unflatten(
    skeleton: JSON, tensors: Mapping[str, object], rebuild: Callable[[object, dict[str, JSON]], object] | None = None
) -> object: ...
```

- A tensor leaf is replaced by `{"$t": "<name>"}`; its name is the path joined with `/` (`"state/0/exp_avg"`). With the optional `attrs` callback, a leaf it gives a non-empty dict of JSON attributes becomes `{"$t": ["<name>", {...}]}`, and `unflatten(skeleton, tensors, rebuild)` returns `rebuild(tensor, attrs)` for it; attributes with no `rebuild` raise `ArchiveFormatError`.
- Plain leaves: `None`, `bool`, `int`, `str`, and finite `float` are stored as JSON. Non-finite floats become `{"$f": "inf" | "-inf" | "nan"}`.
- `tuple` becomes `{"$tuple": [...]}`. A `collections.OrderedDict` (a module's `state_dict()` is one) becomes `{"$odict": [[key, value], ...]}` with keys encoded as plain leaves and order preserved, and `unflatten` restores an `OrderedDict`. Subclasses of `dict`, `list`, `tuple`, and `OrderedDict` are unsupported, because they would not restore as the same type. A dict whose keys are all `str` stays a JSON object, with any key that starts with `$` escaped (so no user key can collide with a marker); any other dict becomes `{"$dict": [[key, value], ...]}` with keys encoded as plain leaves. Key order is preserved.
- An `OrderedDict` that has a `_metadata` attribute (`nn.Module.state_dict()` sets one, an `OrderedDict` mapping each module prefix to `{"version": n}`, which `load_state_dict` hands to each module's `_load_from_state_dict`) becomes `{"$odict": [...], "$metadata": <value>}`, and `unflatten` sets the value back as `_metadata`. The value is encoded by these same rules, so its types and key order come back; it may not hold a tensor. A tensor or an unsupported type in it raises `UnsupportedStateError` naming its path, `<path>/_metadata/...`, at save time; a tensor marker under `$metadata` raises `ArchiveFormatError`. An `OrderedDict` without the attribute is stored as before and comes back without it. No other attribute of a container is stored: an `OrderedDict`'s other instance attributes are dropped without an error, and `dict`, `list`, and `tuple` cannot have any.
- Anything else raises `UnsupportedStateError` naming the path and the type. No pickle, ever.
- `unflatten(*flatten(x))` reproduces `x` exactly: same container types, same key types and order, same values, and the same `_metadata` on every `OrderedDict` that has one. Object identity is not kept: an object that appears twice in `x` comes back as two equal copies.

## Roles (`jabara.schemas`)

A schema names the role of each tensor from its path, so a codec or an analysis can treat first moments, second moments, and weights differently.

```python
class StateSchema(ABC):
    @abstractmethod
    def role(self, path: tuple[object, ...]) -> Role: ...
```

Built in: `OptimizerSchema` (last path element: `exp_avg` -> `adam_m`, `exp_avg_sq` -> `adam_v`, `max_exp_avg_sq` -> `adam_vmax`, `momentum_buffer` -> `momentum`, `step` -> `step`, otherwise `other`), `MuonSchema` (same, but `momentum_buffer` -> `muon_momentum`), and `WeightsSchema` (everything is `weight`). Supporting a new optimizer is one subclass.

## safetensors files (`jabara.formats.safetensors`)

A safetensors file is an 8-byte little-endian header length, a JSON header, and tensor data. Jabara parses it directly (no dependency) and stores the header bytes verbatim in `source`, so `decompress` rebuilds a byte-identical file.

```python
def read_safetensors(
    path,
) -> tuple[bytes, list[TensorRecord]]: ...  # header bytes, records in file order backed by an mmap
def write_safetensors(path, header: bytes, tensors: Iterable[bytes]) -> None: ...
```

## Torch layer (`jabara.torch`)

```python
def save_state(
    obj,
    path,
    *,
    schema: StateSchema | None = None,
    threads=None,
    assign: Assigner | None = None,
    base: Archive | None = None,
    allow_lossy=False,
) -> ArchiveInfo: ...  # schema defaults to OptimizerSchema()
def load_state(path, *, map_location: str | torch.device | None = "cpu", threads=None, base: Archive | None = None) -> object: ...
def tensor_records(obj, schema: StateSchema | None = None) -> list[TensorRecord]: ...
```

`save_state` flattens `obj`, moves each tensor to CPU, and hands its bytes to `write_archive` with `source = {"kind": "torch"}`. `load_state` rebuilds the same nested structure with tensors of the same dtype and shape, and raises `ArchiveFormatError` for an archive with another `source`. `map_location` is a device only: `None` (CPU), a `str`, or a `torch.device`. Anything else (a dtype, a tuple, a dict, a callable) raises `ValueError` before the archive is opened, because `Tensor.to` would cast a dtype and the loader restores tensors bit for bit; `meta` raises `ValueError` too, because the tensors it gives have no data and `save_state` refuses meta tensors for the same reason; a string that is not a device fails with PyTorch's own `RuntimeError`, also before any tensor is read. `jabara.lightning` shares this check. As with `torch.save`, an `nn.Parameter` leaf comes back as an `nn.Parameter` and every tensor keeps `requires_grad`: the skeleton marks such a leaf `{"$t": [name, {"parameter": true, "requires_grad": true}]}` (each key present only when true). `base` is an open full `Archive`. `save_state(..., base=base, assign=...)` writes delta tensors against it, and `load_state(path, base=base)` needs the same archive: without it a delta archive raises `MissingBaseError`, and with another one `BaseMismatchError`. `tensor_records` gives the tensors a `save_state` call would write, named and given roles the same way. Every `OrderedDict` comes back with the `_metadata` it had when saved, wherever it sits (see the skeleton), so `model.load_state_dict(load_state(path)["state_dict"])` sees the module versions that `torch.load` would give it; a module whose `_load_from_state_dict` requires its version, such as torchvision's MNASNet, loads.

A tensor leaf is a `torch.Tensor` or `nn.Parameter` of exactly that type. A subclass would restore as its base class, and restoring the subclass itself would mean importing a class named in the archive, which is what pickle does; so a subclass is refused like any other unsupported value, with `UnsupportedStateError` naming the path. A sparse tensor (any layout other than `torch.strided`) and a meta tensor have no dense data to store and raise `UnsupportedStateError` naming the path. A conjugate or negative view is stored as the values it shows, the way a non-contiguous view is stored contiguous; the lazy bit is not kept.

## Files (`jabara.files`)

Compression of checkpoint files next to themselves. An archive is the file name plus `.jbr`.

```python
def compress_file(path, *, keep=False, threads=None, assign=None, allow_lossy=False, base=None) -> ArchiveInfo: ...
def decompress_file(path, *, keep=False, threads=None, base=None) -> Path: ...
def compress_dir(path, *, keep=False, threads=None, assign=None, allow_lossy=False) -> list[ArchiveInfo]: ...
def decompress_dir(path, *, keep=False, threads=None) -> list[Path]: ...
def export_weights(archive_path, out) -> None: ...
def load_records(path, *, threads=None) -> list[TensorRecord]: ...
```

- `compress_file` takes `*.safetensors` (source kind `safetensors`) and `*.pt` or `*.pth` (loaded with `torch.load(..., weights_only=True)`, stored with `save_state`, source kind `torch`); any other name raises `ValueError` and leaves the file alone. It writes the archive under a temporary name (named as `write_archive` names one), reopens and verifies it there, and only then renames it to `<name>.jbr`, so an archive under that name has always been verified. Any failure before the rename deletes the temporary file and leaves an existing `<name>.jbr` as it was. A failure in the directory sync right after the rename leaves the verified archive beside the source. It deletes the source unless `keep`.
- `base` is the path of a full archive of an earlier checkpoint. With no `assign`, float tensors are stored as `xor-delta/1` against it, a tensor the base lacks or whose dtype or shape differs as `bytegroup-zstd/1`, and non-float tensors as `zstd/1`. `decompress_file` needs the same `base` for such an archive. Before it puts an archive in place, `compress_file` raises `ValueError` when the archive it would write is the base (`compress_file(x, base=x.jbr)`, through any spelling or symlink), `BaseMismatchError` when the base is itself a delta archive, and `FileNotFoundError` when it does not exist; the source stays in each case. `decompress_file` cannot write over its base, because it refuses an output that exists.
- `decompress_file` takes a `*.jbr` file and writes the name without the suffix, through a temporary file named as `write_archive` names one. It raises `FileExistsError` if that exists, and `ArchiveFormatError` for a `source` kind with no file to restore (`tensors`). It deletes the archive unless `keep`.
- Equal means: a safetensors file is restored byte-identical (header text from `source`, tensor bytes from the archive). A torch file is restored with `torch.save` of the state `load_state` returns: same nested types and key order, same dtype, shape, and bits for every tensor, NaN and `-0.0` included, and the same `_metadata` on every `OrderedDict`. The file bytes may differ, because pickling is redone and shared storages are not preserved.
- `compress_dir` takes the regular files in the directory (not recursively) that end in `.safetensors` or are named `optimizer.pt`, in name order, and leaves every other file alone, `*.pt` files with other names included. `decompress_dir` restores every `*.jbr` file in the directory, all or nothing as `compress_dir`: it restores and checks every file before it deletes any archive (unless `keep`), and a failure deletes the files that call restored and re-raises, so every archive is still in place. A delta archive in the directory fails it, as `decompress_dir` takes no base. `compress_dir` passes `assign` and `allow_lossy` on to each file. Neither takes `base`.
- `compress_dir` is all or nothing, so a checkpoint directory stays loadable without Jabara when anything fails. It writes and verifies every archive next to its original first, then deletes the originals (unless `keep`). A failure deletes the archives that call put in place, an archive it replaced included, and re-raises; every original is still in place. It tells them by inode, not by what `compress_file` returned, so an archive that got its name before `compress_file` raised is removed too. An archive the call did not replace stays: it may be the only copy of older tensors, the base of a delta archive for instance. A crash during the deletes leaves originals next to their archives; both are complete, and `jabara.hf` uses such an original as it is. The cost is disk space for the originals and the archives at once.
- `export_weights` writes a safetensors file from an archive. For a `safetensors` source it is the byte-identical original. Otherwise it writes the tensors with role `weight` in archive order, with a header padded with spaces to a multiple of 8 bytes. A dtype safetensors cannot hold raises `UnsupportedDtypeError`, and an archive with no weight tensor raises `ArchiveFormatError`.
- `load_records` returns the tensors of an archive, a safetensors file, a torch file, or a directory as raw records, for `jabara.bench`. A directory contributes the files `compress_dir` takes plus its `*.jbr` files, each tensor name prefixed with the name of the checkpoint file and `/`. An archive counts under the name of the file it restores (`model.safetensors.jbr` as `model.safetensors/...`), so a compressed directory matches an uncompressed one. A directory holding both a file and its archive, or nothing recognised, raises `ValueError`. A delta archive cannot be read this way.

## Adapters

### `jabara.hf`

```python
def attach(
    trainer: Trainer, *, threads: int | None = None, assign: Assigner | None = None, allow_lossy: bool = False
) -> None: ...
def detach(trainer: Trainer) -> None: ...
def check_arguments(args: TrainingArguments, *, threads: int | None = None) -> None: ...
```

`attach` changes one `transformers.Trainer` instance. It sets four bound methods in the instance `__dict__`, so the `Trainer` class and other instances are untouched. Each wrapper calls the method it replaced.

- `_save_checkpoint(model, trial)`: the original runs first and writes its usual files, including its own rotation of old checkpoints. Then `compress_dir` runs on the new `checkpoint-<global_step>` directory with the given `threads`, `assign`, and `allow_lossy`. It turns every `*.safetensors` file and `optimizer.pt` into a `.jbr` archive, verifies each, and deletes the originals once all are written; if one fails, the checkpoint is left uncompressed (see the interrupted-save states below). Other files (`trainer_state.json`, `scheduler.pt`, `rng_state.pth`, configs) stay as they are. The call is synchronous: `_save_checkpoint` returns after the archives are written and verified, and no thread outlives it. An error, such as `LossyNotAllowedError`, propagates out of `Trainer.train`.
- `_load_from_checkpoint(path, model)`, `_load_optimizer_and_scheduler(path)`, and `_load_best_model()`: the Trainer's loaders open `model.safetensors` and `optimizer.pt` by name, so each wrapper first rebuilds the originals in the checkpoint directory (`state.best_model_checkpoint` for the last one) with `decompress_file(archive, keep=True)`, runs the original loader, and deletes the files it rebuilt. The archives are never touched. An original that already sits next to its archive is used as it is and is not deleted afterwards (see below). `_load_from_checkpoint` restores `*.safetensors.jbr`; `_load_optimizer_and_scheduler` restores `optimizer.pt.jbr`. A corrupted archive raises `ChecksumError` from the loader. A path that is `None` or not a directory is passed through.
- Interrupted saves. An `Exception`, `KeyboardInterrupt`, or `SystemExit` raised in `_save_checkpoint` after the Trainer has written the checkpoint leaves each `*.safetensors` file and `optimizer.pt` in one of three forms: the original alone, the original beside an archive, or the archive alone. Every archive is verified and complete (`compress_file` names an archive only after verifying it), and cleanup leaves no temporary file. Which forms occur depends on when the interrupt comes:
  - While the archives are written (`compress_dir` has not verified all of them): `compress_dir` removes the archives this save put in place, and every original is there, so the plain Trainer loads the directory. An archive that an older save into the same directory left beside an original stays until a save replaces it; it may not encode that original, and the resume below uses the original.
  - Once every archive is written and verified, while the originals are deleted: each file is its original beside its archive, or its archive alone, and every archive encodes the original the Trainer saved. The plain Trainer cannot load a directory where an original is gone; it needs Jabara.
- A resume with Jabara attached reads every one of these states as the Trainer saved it: an original where there is one, the archive otherwise. It leaves the directory as it found it, archive bytes and directory mtime included, also when the resume itself is interrupted: each wrapper records a file to remove before it starts restoring it. The Trainer saving the same step again overwrites the originals and ends with the checkpoint compressed; rotation removes the whole directory.
- A resume never deletes an original beside its archive. Such an original is either the one the interrupted deletes left, or one beside an archive that an older save into the same directory left (above, or when the Trainer's own save is interrupted), and only the first may be deleted; nothing on disk tells them apart. The original costs disk space until the Trainer saves that step again or rotates the checkpoint away, and `jabara decompress` refuses the directory (the original exists) until the original or its archive is removed.
- A hard crash (power loss, `SIGKILL`) runs no cleanup, and neither does an interrupt that lands inside cleanup or bookkeeping code itself, or in the instant between creating a temporary file and the `try` that guards it. During a save it can also leave a `*.tmp` file, and, while the archives are written, archives beside every original, an older save's archive included; a resume uses the originals. During a resume it can leave a restored original beside its archive; that file is complete, because every restore is renamed into place, and a later resume uses it.
- mtime: the Trainer sorts checkpoints by directory mtime when it rotates them, and creating or deleting files changes that mtime. Compression, and the rebuild and removal on resume, each record the directory's access and modification times first and set them back afterwards, so Jabara never changes which checkpoint looks newest.
- Refused at `attach` with `ValueError`: `threads` below 1, `push_to_hub` with `hub_strategy` `checkpoint` or `all_checkpoints` (the Hub upload of a checkpoint folder runs in the background and would race with compression), `args.world_size > 1` (single-process training only), DeepSpeed, and FSDP. DeepSpeed and FSDP are detected the way the `Trainer` (transformers 5.24.1) detects them, from its own flags `is_deepspeed_enabled`, `is_fsdp_enabled` (the accelerator's plugins), and `is_fsdp_xla_enabled`. Both save sharded state in their own layouts and load it through their own code, past the loaders `attach` wraps. The checks run before anything is changed.
- `check_arguments(args, threads=...)` raises the same `ValueError` for the refusals that `TrainingArguments` and `threads` already show: `threads` below 1, the two Hub strategies, and `world_size > 1`. `attach` calls it, so the two cannot disagree. A script calls it before it builds the `Trainer`, because `Trainer(...)` creates the Hub repository for `push_to_hub` before `attach` can refuse the strategy. DeepSpeed and FSDP are refused by `attach` only: only the built `Trainer` reports them.
- `attach` calls `detach` first, so attaching twice replaces the earlier settings. `detach` puts back what `attach` replaced: a method that was absent from the instance `__dict__` is deleted, one that was there is restored. Checkpoints already compressed stay compressed and need Jabara to resume. If one of the four methods was replaced after `attach`, `detach` raises `RuntimeError` and changes nothing.

### `jabara.lightning`

`JabaraCheckpointIO(*, threads=None, assign=None)` is a Lightning `CheckpointIO`. Pass it as `plugins=[...]` to the `Trainer`; the checkpoint file at the path Lightning chooses is a `.jbr` archive. `threads` below 1 raises `ValueError` when the plugin is constructed.

- Local paths only. `save_checkpoint`, `load_checkpoint`, and `remove_checkpoint` raise `ValueError` naming the path, before anything is touched, when `fsspec.core.split_protocol` finds a URL scheme in it (`s3://`, `memory://`, `gs://`, `file://`). `file://` is refused too: pass a plain path. A Trainer whose `default_root_dir` or `ModelCheckpoint(dirpath=...)` is remote therefore fails at its first save. Windows drive paths such as `C:/x` are local.
- `save_checkpoint(checkpoint, path)` writes `checkpoint` itself with `save_state`, creating parent directories, so tensor names are its key paths (`state_dict/net.0.weight`). Tensors under `checkpoint["state_dict"]` get the role `weight`; the rest follow `OptimizerSchema`. The skeleton keeps the `_metadata` of every `OrderedDict` that has one (the module `state_dict`, `StochasticWeightAveraging`'s `average_model_state`, `WeightAveraging`'s `current_model_state`); the plugin adds nothing of its own. An `OrderedDict` without `_metadata` comes back without it, as `TorchCheckpointIO` returns it. `storage_options` is not supported and raises `TypeError`. Lossy codecs are never allowed here: there is no `allow_lossy`.
- `load_checkpoint(path, map_location=None)` takes `None`, a `str`, or a `torch.device` for `map_location`, checked by `load_state`; a dtype, a dict, or a callable (which `TorchCheckpointIO` accepts) raises `ValueError`. It returns the dict that was saved, tensors bit for bit, with every `OrderedDict` carrying its `_metadata`. `weights_only` is ignored: Jabara never unpickles.
- `remove_checkpoint(path)` deletes the file if it exists.
- What reads an archive. The calls that go through the `Trainer`'s `CheckpointIO` read it: `fit`, `validate`, `test`, and `predict` with `ckpt_path`, on a `Trainer` that has the plugin. Two Lightning calls open the file with `torch.load` and do not ask the plugin, so on an archive they raise `UnpicklingError`: `LightningModule.load_from_checkpoint(path)`, and `LightningCLI` with `--ckpt_path` in Lightning 2.5.5 and later, which reads the checkpoint's hyperparameters (the method that does it, `_parse_ckpt_path`, is private and absent before 2.5.5). The library does not patch either, because it never unpickles and does not replace `torch.load`. To load a module: `load_state(path)["state_dict"]` with `load_state_dict`; or `load_from_checkpoint` on an in-memory buffer that holds `torch.save(load_state(path))`; or `decompress_file` (`jabara decompress`) on a copy of the archive named `*.jbr`, which writes a plain checkpoint that both calls read. `scripts/integrations/pytorch_lightning/imagenet.py` overrides `_parse_ckpt_path` for the second call and refuses an archive that holds hyperparameters.
- A value that is not a tensor, a JSON value, or a dict, list, or tuple of them raises `UnsupportedStateError` at save.

## CLI (`jabara.cli`)

Built with `typed-argument-parser`; the command is `jabara`. Each command is a `Tap` class whose typed attributes are its arguments and whose help text is written in code, not as source comments that an install without source would lose; `main` parses the arguments of the command named first with its class and runs it. Only `jabara.cli` imports the package. `PATH` is a file or a checkpoint directory.

Parsing. The whole argument list is parsed and checked before any command runs, by one parser, so an argument list the command refuses or answers with help changes no file. `fire` is not used: it calls the command as soon as it has bound arguments and reports leftover arguments only afterwards, reads `--` as the start of its own flags, and fills a flag from a surplus positional argument.

The rules apply in this order; the first that matches decides.

1. `-h` or `--help`, exactly and anywhere (after `--` and after an error included), prints the help of the command named first (the overview if the first argument is not a command), exits 0, and runs nothing. Another spelling (`-hx`, `-hh`, `--help=x`) is a usage error. No other short flag exists.
2. `--` is a usage error wherever it stands; `argparse` reads it differently across Python versions and positions.
3. Every other argument that starts with `-` is a flag of the command, or a usage error. It is never a path or a value, on any Python version: a path that starts with `-` is written `./-1e3`, and `--base -1` is an error. So are an unknown flag, a misspelled one, a prefix of one (`--kee`, `--thr`), a flag of another command, and a token such as `"--kepp now"`.
4. Every other argument is a string; nothing is read as a Python literal. `run#2`, `123`, `a,b`, `True`, and `x=y` are paths, and `--base 123` names the file `123`. An empty path (`""`, which an unset `"$CKPT"` gives) is a usage error. A surplus positional argument, or a missing one, is a usage error.
5. `--keep` and `--json` are switches: `--keep`, `--keep=true`, and `--keep=false` are accepted, and any other value (`--keep=0`, `--keep=FALSE`) is a usage error. A switch takes no separate value, so `--keep false` is a surplus argument.
6. `--threads` and `--repeats` take a positive integer in ASCII digits (`--threads 2` or `--threads=2`; not `1_0` or `٢`). `--candidates` takes one codec id or several, comma-separated. A flag given twice takes the last value.

- `jabara compress PATH [--keep] [--threads N] [--base ARCHIVE]` and `jabara decompress PATH [--keep] [--threads N] [--base ARCHIVE]`: `compress_file` or `compress_dir`, and `decompress_file` or `decompress_dir`. `--base` works on a single file only; with a directory it is an error. Output: one line per archive, `<path>: <raw> -> <stored> bytes (<p>% of original)` with `p = 100 * stored / raw` (`empty` when `raw` is 0), and for `decompress` the restored path. Every command reports sizes as stored over raw, as `BenchRow`, the viewer, and the paper do.
- `jabara ls PATH [--json]`, `jabara verify PATH [--threads N] [--base ARCHIVE]`: `PATH` is an archive or a directory (its `*.jbr` files); a directory with no archive exits 1 with a message. `verify --base` names the archive a delta archive was written against, as `decompress --base` does; without it a delta archive fails with `MissingBaseError`. It works on a single file only; with a directory it is an error. `--json` prints a list of `{path, tensors}` models. The text output of `ls` gives one line per archive, `<path>: <n> tensors, <raw> -> <stored> bytes (<p>% of original)`, then one line per tensor.
- `jabara export-weights ARCHIVE OUT.safetensors`: `export_weights`. An `OUT` that exists is an error, as the restored file of `decompress` is. `jabara codecs`: registered codec ids, one per line.
- `jabara bench PATH [--json] [--base BASE] [--repeats N] [--threads N] [--candidates a,b,c]`: `PATH` is an archive, a safetensors file, a torch file, or a directory, read with `load_records`. `--base` is a path of the same kinds and supplies the base tensors. `--repeats` defaults to 3. `--threads` is the `threads` of `load_records` and `compare`, recorded in `BenchEnvironment.threads`. Candidates are `candidates_for`: with no `--candidates`, the lossless codecs that need no ref, plus the delta codecs when `--base` is given. `--candidates` names codecs instead, lossy ones included; a delta codec named without `--base`, or with a base that holds no reference for any of its tensors, fails with `MissingBaseError`. When a default candidate is skipped because its package is missing, `bench` prints `jabara: skipped <id>: <reason>` on stderr, one line per codec, and still exits 0; stdout stays exactly the report. `--json` prints `BenchReport.model_dump_json()`. Without it, a header line (threads, repeats, warm-up, chunk size) and one line per row with sizes as above, encode and decode MB/s (`decode failed` in place of the decode MB/s when `decode_error` is set), `exact` or `NOT EXACT`, and `<n> tensors used the fallback` when `fallback_tensors` is not 0. A row that is not exact still exits 0; read it.
- Exit codes: 0 on success and for help. 1 when a command raises a `JabaraError`, `OSError`, or `ValueError`, after one line `jabara: <message>` on stderr. 2 for a usage error, after the usage line and one error line on stderr, before any command runs. Any other exception is not caught.

## Errors (`jabara.errors`)

`JabaraError` is the base. `ArchiveFormatError`, `ChecksumError`, `UnknownCodecError`, `UnsupportedStateError`, `UnsupportedDtypeError`, `MissingDependencyError`, `MissingBaseError`, `BaseMismatchError`, `LossyNotAllowedError`, and `NonFiniteError` derive from it. `NonFiniteError` is raised by the quantizing codecs for NaN, an infinity, or a range that overflows float64. Errors name the file, tensor, and chunk they concern.
