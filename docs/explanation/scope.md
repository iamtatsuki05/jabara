# Scope

Jabara is a library for storing checkpoints and for comparing ways to store them.

## What Jabara does not do

- **It does not introduce a compression method.** Zstandard, byte grouping, XOR and subtraction deltas, and 8-bit quantization are known techniques. Jabara puts them behind one interface, so you can use, compare, and extend them in the same way. It does not aim to beat other codecs on ratio.
- **It does not compress on a GPU.** It needs none, and it runs in the training loop on CPU.
- **It does not support multi-process training, DeepSpeed, or FSDP in the Trainer adapter.** `attach` refuses all three. DeepSpeed and FSDP save sharded state in their own layouts and load it through their own code, which the adapter's loaders never reach.
- **It does not read or write remote paths in the Lightning plugin.** A URL path is refused.
- **It stores no arbitrary objects.** Tensors, plain values, and dicts, lists, and tuples of them are stored. An archive holds no pickle data, so a tensor subclass or a custom object is refused. Pickle is involved only for a `.pt` or `.pth` file, because PyTorch's file format uses it: Jabara reads such a file with `torch.load(..., weights_only=True)`, which limits what PyTorch unpickles to tensors and plain types, to compress or compare it, and writes it back with `torch.save` to restore it.
- **It does not code several tensors jointly.** The codec interface sees one chunk of one tensor at a time. A method that prunes or quantizes weights together with their optimizer moments, as ExCP does, does not fit it. This is an open question, and Jabara does not claim to cover it.
- **It does not measure a whole save or load in `bench`.** The report times the codec's share, in memory.

## What it keeps replaceable

The codec, the assigner, the state schema, and the framework adapter can each change without touching the rest (see {doc}`../how-to/extend`).
