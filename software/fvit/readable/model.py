"""The model: what the archive gives the program, and the few numbers of it that the kernels depend on.

The fViT encoder (tinySTT v4, layout A) is defined by one file, the model archive ``tinystt_v4_layoutA.bin``
(``software/fvit/reference/README.md``): int8 weights and biases, folded norms, power-of-two exponents, the token
boxes, and the test vectors of 16 crops with every intermediate. This module reads it and extracts what the readable
program needs.

What depends on what. The *weights* never appear in an instruction word: the host packs them once into tile frames
that stay resident in the on-chip store, and the command list streams them into the array with FETCH.CHIP and
LDG.TILE (``program.py``). The kernels do depend on a handful of *exponents*: every requantisation is a rounding
shift by the difference of two exponents (value = int8 x 2^e), and that shift is an immediate or a width in the
words. ``PassConstants`` holds exactly those numbers for one pass, named as in the archive, so that a reader can see
which word changes with which number.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from readable import paths

#: Where ``software/fvit/reference/fetch_archive.sh`` puts the archive, and its SHA-256 (reference README).
ARCHIVE = paths.REPO / "build" / "fvit" / "tinystt_v4_layoutA.bin"
ARCHIVE_SHA256 = "60d26b1b2aa24a8494882f83841723b398ba4116f9bdd59198e949ab772b5930"

#: Model sizes (``software/fvit/README.md``): tokens, model width, heads, head width, MLP width, latent width, and
#: the 108 values of a token picture (3 colours x 6 x 6).
TOKENS, D, HEADS, HEAD_DIM, HIDDEN, LATENT, PICTURE = 100, 72, 6, 12, 144, 16, 108

_DTYPES = {1: np.int8, 4: np.int32}


def load_archive(path: Path = ARCHIVE, *, check_hash: bool = True) -> dict[str, np.ndarray]:
    """All tensors of a ``TSTT`` archive by name (read-only NumPy views).

    Format: ``TSTT``, a uint32 count, then per tensor a 48-byte name, dtype (1 int8, 4 int32), rank, 4 dims, offset
    and size; then the data.
    """
    raw = Path(path).read_bytes()
    if check_hash and hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"{path} is not the tinySTT v4 layout A archive (SHA-256 differs); "
                         "run software/fvit/reference/fetch_archive.sh")
    magic, count = struct.unpack_from("<4sI", raw, 0)
    if magic != b"TSTT":
        raise ValueError(f"{path} is not a TSTT archive")
    entry = struct.Struct("<48sII4IQQ")
    tensors, offset = {}, 8
    for _ in range(count):
        name, dtype, ndim, d0, d1, d2, d3, data_offset, nbytes = entry.unpack_from(raw, offset)
        offset += entry.size
        kind = _DTYPES[dtype]
        values = np.frombuffer(raw, kind, nbytes // np.dtype(kind).itemsize, data_offset)
        tensors[name.rstrip(b"\0").decode()] = values.reshape((d0, d1, d2, d3)[:ndim])
    return tensors


def scalar(archive: dict[str, np.ndarray], name: str) -> int:
    return int(archive[name].reshape(-1)[0])


@dataclass(frozen=True)
class PassConstants:
    """The numbers of one pass that appear in instruction words (all from the archive).

    ``e_*`` are exponents (a tensor's value is int8 x 2^e); the kernels use their differences as rounding shifts.
    """

    number: int            # 1-based
    block: str             # "A" (pass 1) or "B" (passes 2-6, shared weights)
    norm1_shift: int       # folded norm: y = clip8(round((g x + b) / 2^shift))
    norm2_shift: int
    e_qkv: int             # the qkv layer's output
    e_q: int               # q, k, v after requantisation
    e_k: int
    e_v: int
    relu_shift: int        # attention weights: P = round(max(s, 0) / 2^relu_shift) (= e_p - e_s + 6)
    e_attn_out: int        # the proj layer's output (added to the stream)
    hidden_shift: int      # ff1: hidden = round(max(y, 0) / 2^hidden_shift) (= e_hid - e_ff1)
    e_mlp_out: int         # the ff2 layer's output (added to the stream)


@dataclass(frozen=True)
class ModelConstants:
    """Everything outside the weights that the readable program reads from the archive."""

    n_passes: int
    e_stream: int          # the residual stream x
    e_embed_out: int       # the embedding layer's output
    e_extra: int           # the per-token constant added to it
    passes: tuple[PassConstants, ...]
    boxes: tuple[tuple[int, int, int], ...]   # each token's box in the crop: (y0, x0, size)


def model_constants(archive: dict[str, np.ndarray], n_passes: int) -> ModelConstants:
    """The constants of a ``n_passes``-pass encoder (fViT: 6, fViT-small: 3)."""
    available = scalar(archive, "n_passes")
    if not 1 <= n_passes <= available:
        raise ValueError(f"the archive has {available} passes, not {n_passes}")
    passes = []
    for k in range(1, n_passes + 1):
        p = f"pass{k}."
        passes.append(PassConstants(
            number=k,
            block="B" if scalar(archive, p + "block") else "A",
            norm1_shift=scalar(archive, p + "norm1.shift"),
            norm2_shift=scalar(archive, p + "norm2.shift"),
            e_qkv=scalar(archive, p + "e_qkv"),
            e_q=scalar(archive, p + "e_q"),
            e_k=scalar(archive, p + "e_k"),
            e_v=scalar(archive, p + "e_v"),
            relu_shift=scalar(archive, p + "e_p") - scalar(archive, p + "e_s") + 6,
            e_attn_out=scalar(archive, p + "e_attn_out"),
            hidden_shift=scalar(archive, p + "e_hid") - scalar(archive, p + "e_ff1"),
            e_mlp_out=scalar(archive, p + "e_mlp_out"),
        ))
    boxes = tuple(tuple(int(v) for v in row) for row in archive["boxes"])
    return ModelConstants(n_passes, scalar(archive, "e.stream"), scalar(archive, "e.embed_out"),
                          scalar(archive, "e.extra"), tuple(passes), boxes)
