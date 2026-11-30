# Scope

Jabara is a library for storing checkpoints and for comparing ways to store them.

## What Jabara does not do

- **It does not introduce a compression method.** Zstandard, byte grouping, XOR and subtraction deltas, and 8-bit quantization are known techniques. Jabara puts them behind one interface, so you can use, compare, and extend them in the same way. It does not aim to store checkpoints in fewer bytes than other tools.
- **It does not compress on a GPU.** It needs no GPU and runs on CPU in the training loop.
- **It does not support multi-process training, DeepSpeed, or FSDP in the Hugging Face Trainer adapter.** `attach` refuses all three. DeepSpeed and FSDP save and load sharded state with their own code, which never calls the loaders that the adapter wraps. Weights that `save_pretrained` splits over several `*.safetensors` files are a different case: `attach` compresses each file.
- **It does not read or write remote paths in the PyTorch Lightning plugin.** A URL path is refused.
- **It stores no arbitrary objects.** It stores tensors, plain values, and dicts, lists, and tuples of them. An archive holds no pickle data, so a tensor subclass or a custom object is refused. Only `.pt` and `.pth` files involve pickle, because PyTorch's file format uses it. To compress or compare such a file, Jabara reads it with `torch.load(..., weights_only=True)`, which unpickles only tensors and plain types. To restore it, Jabara writes it with `torch.save`.
- **It does not code several tensors jointly.** The codec interface sees one chunk of one tensor at a time. A method that prunes or quantizes weights together with their optimizer moments, as ExCP does, does not fit this interface. Whether one interface can cover such methods is an open question, and Jabara does not claim to.
- **It does not measure a whole save or load in `bench`.** The report times the codec's share, in memory.

## What it keeps replaceable

The codec, the assigner, the state schema, and the framework adapter can each change without touching the rest (see {doc}`../how-to/extend`).
