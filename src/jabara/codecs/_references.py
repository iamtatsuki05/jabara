"""The works the built-in codecs cite. Each title, author list, year and address was checked against the work's own
page (publisher, arXiv, RFC Editor, or repository and package index) before it was added."""

from __future__ import annotations

from jabara.codecs.base import Work

RFC_8878 = Work(
    kind="specification",
    title="Zstandard Compression and the 'application/zstd' Media Type",
    authors=("Y. Collet", "M. Kucherawy"),
    year=2021,
    url="https://www.rfc-editor.org/info/rfc8878",
)
#: The C library; the `zstandard` package bundles it (version 1.5.7 in zstandard 0.25.0).
ZSTD = Work(
    kind="implementation",
    title="Zstandard - Fast real-time compression algorithm",
    authors=("Meta Platforms, Inc. and affiliates",),
    year=2025,
    url="https://github.com/meta/zstd",
)
#: The `zstandard` package, which the codecs import; 0.25.0 is the version uv.lock pins.
PYTHON_ZSTANDARD = Work(
    kind="implementation",
    title="python-zstandard",
    authors=("Gregory Szorc",),
    year=2025,
    url="https://github.com/indygreg/python-zstandard",
)
ZIPNN_PAPER = Work(
    kind="paper",
    title="ZipNN: Lossless Compression for AI Models",
    authors=(
        "Moshik Hershcovitch",
        "Andrew Wood",
        "Leshem Choshen",
        "Guy Girmonsky",
        "Roy Leibovitz",
        "Or Ozeri",
        "Ilias Ennmouri",
        "Michal Malka",
        "Peter Chin",
        "Swaminathan Sundararaman",
        "Danny Harnik",
    ),
    year=2025,
    url="https://doi.org/10.1109/CLOUD67622.2025.00028",
)
#: The `zipnn` package; 0.5.4 is the version uv.lock pins.
ZIPNN = Work(
    kind="implementation",
    title="ZipNN: A Lossless Compression Library for AI pipelines",
    authors=("ZipNN Contributors",),
    year=2026,
    url="https://github.com/zipnn/zipnn",
)
LMC = Work(
    kind="paper",
    title="Lossless Compression for LLM Tensor Incremental Snapshots",
    authors=("Daniel Waddington", "Cornel Constantinescu"),
    year=2025,
    url="https://arxiv.org/abs/2505.09810",
)
ULPACK = Work(
    kind="paper",
    title="ULPack: Reference-Conditioned Lossless Compression of Checkpoint Trajectories",
    authors=("Aniket Srinivasan Ashok",),
    year=2026,
    url="https://arxiv.org/abs/2610.14184",
)
BITSNAP = Work(
    kind="paper",
    title="BitSnap: Checkpoint Sparsification and Quantization in LLM Training",
    authors=("Yanxin Peng", "Qingping Li", "Baodong Wu", "Shigang Li", "Guohao Dai", "Shengen Yan", "Yu Wang"),
    year=2025,
    url="https://arxiv.org/abs/2511.12376",
)
EIGHT_BIT_OPTIMIZERS = Work(
    kind="paper",
    title="8-bit Optimizers via Block-wise Quantization",
    authors=("Tim Dettmers", "Mike Lewis", "Sam Shleifer", "Luke Zettlemoyer"),
    year=2021,
    url="https://arxiv.org/abs/2110.02861",
)
