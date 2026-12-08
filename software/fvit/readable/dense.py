"""Dense layers on the MAC lanes, with their weights streamed from the on-chip store (LDG.TILE).

What a dense layer computes. For every token t (one per patch) and output row r:
``y[t, r] = clip8((32 + sum_k a[t, k] W[r, k] + 64 bw[r]) >> 6)``, the reference's lane layer.

How it maps onto the array.

* **Activations, lane-replicated.** The packer turns the token's input slots (36 channels a slot, one per PE) into
  *activation words* with IMPORT.REPL.SEL: word ``act + k`` holds input k in all four lanes. Every patch has its
  own token's words, so the same instruction serves 100 tokens at once.
* **Weights, packed and streamed.** Group g of a layer is its output rows 4g .. 4g+3; its weight word for input k is
  the int8 quad (W[4g, k], W[4g+1, k], W[4g+2, k], W[4g+3, k]). The host lays out the words of all groups, group by
  group, input by input (word x = group x // n_in, input x % n_in), 80 words to a *tile frame* (10 bands x 8 bits),
  once, into the store. Per layer the command list fetches the frames one by one (FETCH.CHIP) and each body kernel
  loads one with ten LDG.TILE bursts: every patch receives the same 80 words.
* **MACs.** For each group: START; MAC(act + k, weight word) for every k; MAC(c64, bias word) adds 64 b (the word
  {64, 64, 64, 64} times the packed bias); SCALE_CLIP writes the result word (four output channels). Every MAC runs
  in all 100 patches and 4 lanes: 400 multiply-accumulates per cycle.

The stream's period. A frame boundary does not fall on a group boundary in general: ``period`` = n_in / gcd(80,
n_in) frames hold exactly ``groups_per_period`` whole groups (72 inputs: 9 frames, 10 groups; 144: 9 frames, 5
groups; the embedding's 128: 8 frames, 5 groups). So there are only ``period`` distinct body kernels per input
width, reused period after period and by every layer of that width. Their results go to ``period_results + j``
(group j of the period) and their biases come from ``period_bias + j``; a small *period kernel* files the results
into ``out + g`` and stages the next period's biases from ``bias + g``.

Software pipelining. A word loaded by LDG.TILE cannot be read by a MAC in the same launch, so body kernel ``pos``
loads frame ``pos`` into staging buffer ``pos % n_buffers`` and runs the MACs of the frame loaded one launch earlier
(position ``pos - 1``, which is why a layer ends with one body that loads nothing). Two quirks of the deployed
program are kept for word identity, and cost cycles:

* the first body of every layer (position 0) also runs the MACs of position ``period - 1``, on whatever that
  staging buffer holds: the results are overwritten before they are filed, so they are harmless but wasted;
* the last period of a layer runs every group its frames could hold, including padding groups past the layer's
  end (zero weights, results never filed).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, gcd

import numpy as np

from cereals.program import Kernel

import isa
from layout import PATCH, SIDE, WORDS_PER_TILE, bind, builder, plane, slot


@dataclass(frozen=True)
class Stream:
    """The weight stream of one input width (shared by every layer of that width)."""

    n_in: int                # inputs per output group (the embedding's 108 are padded to 128)
    bias: bool = True

    @property
    def period(self) -> int:
        """Frames after which a frame boundary meets a group boundary again."""
        return self.n_in // gcd(WORDS_PER_TILE, self.n_in)

    @property
    def groups_per_period(self) -> int:
        return WORDS_PER_TILE * self.period // self.n_in

    @property
    def n_buffers(self) -> int:
        """Staging buffers: 3 if they divide the period, else 2."""
        return 3 if self.period % 3 == 0 else 2


EMBED_STREAM = Stream(128)       # 108 picture values, padded to 128 (the pad words carry zero weights)
D72 = Stream(72)                 # qkv, proj, ff1, latent
D144 = Stream(144)               # ff2


@dataclass(frozen=True)
class DenseLayer:
    """One layer: its archive name, stream and output groups (with the row / column permutations, if any)."""

    name: str                          # archive tensor prefix, e.g. "A.qkv"
    stream: Stream
    n_out: int                         # output rows actually used (groups = ceil(n_out / 4))
    rows: tuple[int, ...] | None = None   # stream output row r = archive row rows[r] (None: identity)
    cols: tuple[int, ...] | None = None   # stream input k = archive column cols[k] (None: identity)

    @property
    def groups(self) -> int:
        return ceil(self.n_out / 4)

    @property
    def n_words(self) -> int:
        return self.groups * self.stream.n_in

    @property
    def frames(self) -> int:
        """Weight tile frames streamed per layer."""
        return ceil(self.n_words / WORDS_PER_TILE)

    @property
    def periods(self) -> int:
        return ceil(self.groups / self.stream.groups_per_period)

    @property
    def bias_frames(self) -> int:
        return ceil(self.groups / WORDS_PER_TILE)

    # ── the host side: the packed words and tile frames the store holds (built once, untimed) ─────────────────
    def weight_words(self, archive: dict[str, np.ndarray]) -> np.ndarray:
        """The stream's packed words as int8 quads, shape (groups * n_in, 4): word x = group x // n_in, input
        x % n_in, lane l = W[row(4 g + l), col(k)] (0 for padding)."""
        w = archive[self.name + ".w"]
        n_in_real = w.shape[1]
        out = np.zeros((self.groups, self.stream.n_in, 4), np.int8)
        for g in range(self.groups):
            for lane in range(4):
                r = 4 * g + lane
                row = (self.rows[r] if self.rows else r) if r < self.n_out else -1
                if row < 0:
                    continue
                for k in range(self.stream.n_in):
                    c = (self.cols[k] if k < len(self.cols) else -1) if self.cols else (k if k < n_in_real else -1)
                    if c >= 0:
                        out[g, k, lane] = w[row, c]
        return out.reshape(-1, 4)

    def bias_words(self, archive: dict[str, np.ndarray]) -> np.ndarray:
        bw = archive[self.name + ".bw"]
        out = np.zeros((self.groups, 4), np.int8)
        for g in range(self.groups):
            for lane in range(4):
                r = 4 * g + lane
                row = (self.rows[r] if self.rows else r) if r < self.n_out else -1
                if row >= 0:
                    out[g, lane] = bw[row]
        return out


def tile_frame(words: np.ndarray) -> np.ndarray:
    """Up to 80 packed words (int8 quads) -> one tile frame image (6 x 60 bytes).

    Word j sits at band j // 8, bit j % 8; bit i of lane l of the word goes to the byte of PE p = 8 l + i of the band
    (PE p = row p // 6, column p % 6 of the 6 x 6 block of the band). LDG.TILE then gives every patch plane
    ``dst + j`` = that word.
    """
    img = np.zeros((PATCH, SIDE), np.uint8)
    for j, quad in enumerate(words):
        band, bit = divmod(j, 8)
        bits = np.unpackbits(quad.astype(np.uint8)[:, None], axis=1, bitorder="little").reshape(-1)  # PE 8 l + i
        for pe in np.nonzero(bits)[0]:
            img[pe // PATCH, band * PATCH + pe % PATCH] |= np.uint8(1 << bit)
    return img


def uniform_tile_frame(patterns: list[int]) -> np.ndarray:
    """Up to 80 patch-uniform planes (bit p of pattern j = PE p of every patch) -> one tile frame image."""
    img = np.zeros((PATCH, SIDE), np.uint8)
    for j, pattern in enumerate(patterns):
        band, bit = divmod(j, 8)
        for pe in range(PATCH * PATCH):
            if (pattern >> pe) & 1:
                img[pe // PATCH, band * PATCH + pe % PATCH] |= np.uint8(1 << bit)
    return img


def norm_tile_frame(archive: dict[str, np.ndarray], name: str) -> np.ndarray:
    """The resident frame of a folded norm: 16 gain planes (int8, 2 slots) then 48 offset planes (24 bit, 2 slots),
    each the same in every patch (channel 36 s + p in PE p)."""
    gain, offset = archive[name + ".g"].astype(np.int64), archive[name + ".b"].astype(np.int64)
    patterns = [0] * 64
    for s in range(2):
        for pe in range(36):
            c = 36 * s + pe
            for i in range(8):
                if (int(gain[c]) & 0xFF) >> i & 1:
                    patterns[8 * s + i] |= 1 << pe
            for i in range(24):
                if (int(offset[c]) & 0xFFFFFFFF) >> i & 1:
                    patterns[16 + 24 * s + i] |= 1 << pe
    return uniform_tile_frame(patterns)


# ── kernels ───────────────────────────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def body(stream: Stream, pos: int, load: bool, stores: tuple[tuple[str, int, int], ...] = ()) -> Kernel:
    """Body kernel ``pos`` of a stream: [load frame pos] + the MACs of frame pos - 1.

    ``stores``: STGs (field, plane offset, capture bit) to interleave with the MACs (the K words parked during the
    qkv layer, see ``attention``); they are placed after the loads by ``isa.place_stores``.
    """
    n_in, period, nb = stream.n_in, stream.period, stream.n_buffers
    name = f"body[{n_in},pos={pos}{',load' if load else ''}{',stg' if stores else ''}]"
    b = builder(name)
    staging = bind(b, "weight_staging")
    act = bind(b, "act", n_in)
    results, biases = bind(b, "period_results"), bind(b, "period_bias")
    b.setp()
    if load:
        isa.load_tile_words(b, [plane(staging, WORDS_PER_TILE * (pos % nb) + j) for j in range(WORDS_PER_TILE)])
    after_loads = len(b.program.instructions)
    q = (pos + period - 1) % period                       # the frame loaded one launch earlier
    buffer = WORDS_PER_TILE * (q % nb)
    if load and q % nb == pos % nb:
        raise AssertionError("a body would read the buffer it loads")
    w = WORDS_PER_TILE * q
    while w < WORDS_PER_TILE * (q + 1):
        group, k = divmod(w, n_in)
        end = min(WORDS_PER_TILE * (q + 1), (group + 1) * n_in)
        if k == 0:
            isa.start(b)
        with b.repeat(end - w, destination_stride=1, source_stride=1):     # REPEAT even for one MAC, as deployed
            isa.mac(b, plane(act, k), plane(staging, buffer + w - WORDS_PER_TILE * q))
        if end == (group + 1) * n_in:
            if stream.bias:
                isa.mac(b, bind(b, "c64"), plane(biases, group))
            isa.scale_clip(b, plane(results, group))
        w = end
    if stores:
        isa.place_stores(b, after_loads, [isa.capture(_field_plane(b, f, o), bit) for f, o, bit in stores])
    return b.build()


def _field_plane(b, field: str, offset: int):
    return plane(bind(b, field), offset)


@lru_cache(maxsize=None)
def period_kernel(stream: Stream, groups: int, c: int) -> Kernel:
    """Period kernel c: file period c-1's results into ``out + g``, stage period c's biases from ``bias + g``."""
    gpc, n_periods = stream.groups_per_period, ceil(groups / stream.groups_per_period)
    b = builder(f"period[{stream.n_in},G={groups},c={c}]")
    out, results = bind(b, "out"), bind(b, "period_results")
    bias, biases = bind(b, "bias"), bind(b, "period_bias")
    b.setp()
    if c > 0:
        for j in range(gpc):
            g = gpc * (c - 1) + j
            if g < groups:
                b.mov(plane(out, g), plane(results, j))
    if stream.bias and c < n_periods:
        for j in range(gpc):
            g = gpc * c + j
            if g < groups:
                b.mov(plane(biases, j), plane(bias, g))
    return b.build()


@lru_cache(maxsize=None)
def load_biases(n: int, frame: int) -> Kernel:
    """The layer's bias words ``80 frame .. 80 frame + n - 1`` from a fetched tile frame into ``bias``."""
    b = builder(f"load_biases[n={n},frame={frame}]")
    bias = bind(b, "bias")
    b.setp()
    isa.load_tile_words(b, [plane(bias, WORDS_PER_TILE * frame + j) for j in range(n)])
    return b.build()


@lru_cache(maxsize=None)
def load_norm() -> Kernel:
    """A folded norm's 64 patch-uniform planes (gain 16, offset 48) from a fetched tile frame."""
    b = builder("load_norm")
    gain, offset = bind(b, "norm_gain"), bind(b, "norm_offset")
    b.setp()
    isa.load_tile_words(b, [plane(gain, j) for j in range(16)] + [plane(offset, j) for j in range(48)])
    return b.build()


@lru_cache(maxsize=None)
def pack(source: str, n_channels: int, first_slot: int = 0, first_word: int = 0) -> Kernel:
    """Packer: channels-across slots -> lane-replicated activation words, ``act + first_word + c`` = channel c.

    One BCAST.SELECT of PE 0, then per slot a REPEAT of IMPORT.REPL.SEL whose destination advances by one word per
    iteration; the hardware advances the selected PE by one each time and wraps at 36, so slot after slot needs no
    new BCAST.SELECT. 17 cycles a word.
    """
    b = builder(f"pack[{source}{'' if first_slot == 0 else f' slot {first_slot}'},{n_channels}]")
    src, act = bind(b, source), bind(b, "act")
    b.setp()
    b.select_broadcast_pe(0)
    for s in range(ceil(n_channels / 36)):
        n = min(36, n_channels - 36 * s)
        if n > 1:
            with b.repeat(n, destination_stride=1, source_stride=0):
                isa.import_replicated(b, plane(act, first_word + 36 * s), slot(src, first_slot + s))
        else:
            isa.import_replicated(b, plane(act, first_word + 36 * s), slot(src, first_slot + s))
    return b.build()

