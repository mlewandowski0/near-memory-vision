"""Where everything lives: the geometry of the mapping and the PE memory map.

Geometry
--------
The array is 60 x 60 PEs. A 64 x 64 frame is too large for one pixel per PE, so the CNN stores **16 pixels per PE**
(virtual patching): a frame occupies one 16 x 16-PE *tile*, and tile PE ``(y, x)`` holds the 4 x 4 pixels
``(4y + ry, 4x + rx)``. The index ``r = 4 ry + rx`` of a pixel inside its PE is its *region* (16 regions per PE). Nine
tiles at ``(16 Ty, 16 Tx)``, ``Ty, Tx in {0, 1, 2}``, hold nine *different* frames at once (the CNN does not read the
hidden state, so frames are independent).

The recurrence works on the pooled 64 x 64 *mosaic* with **4 pixels per PE**: a 32 x 32-PE region R at (16, 16), PE
``(y', x')`` of R holds the 2 x 2 pixels ``(2y' + py, 2x' + px)``; ``q = py + 2 px`` is the pixel's *phase*.

Memory map
----------
Every PE has 1,024 one-bit planes; an n-bit value takes n consecutive planes, least-significant first. ``FIELDS``
lists every named field with its first plane, width, kind (for ``readable.figures.plane_map``) and lifetime. Plane
addresses appear only in this module (as data, or computed from the field starts by the small functions below);
kernels ask ``Planes`` for named registers.

Several CNN fields are re-used: the horizontal 5-sums alias the vertical / diagonal copies (made after the box sums),
the shared tap terms re-use planes dead after ``prepare``, and the recurrence's scratch aliases the CNN scratch (the
two never run at the same time). Every address below is the one of the deployed generator
(``software/pixelrnn/cereals/m1.hpp``, "Plane map"); the word-identity test would fail on any other choice.
"""

from __future__ import annotations

from dataclasses import dataclass

from cereals import KernelBuilder, Register

# ── geometry (m1.hpp "Geometry", at PPA 10) ───────────────────────────────────────────────────────────────────────
SIDE = 60                 #: array side in PEs (10 x 10 patches of 6 x 6)
TILE = 16                 #: a 64 x 64 frame at 16 pixels per PE
TILE_GRID = 3             #: 3 x 3 tiles
TILES = TILE_GRID ** 2
FRAMES = 16               #: frames per sequence (one output)
REGION_ORIGIN = 16        #: R = PEs [16, 48) x [16, 48): the recurrent region (both axes)
REGION_SIDE = 32
HAZARD_PLANE = 999        #: the driver's hazard-gap plane; never used
USABLE_PLANES = 999       #: planes 0 .. 998 are available to the program


def tile_origin(tile: int) -> tuple[int, int]:
    """PE of pixel (0, 0) of the frame held in tile ``tile`` (row-major, 0..8)."""
    return TILE * (tile // TILE_GRID), TILE * (tile % TILE_GRID)


def _staging(t: int) -> int:
    return min(max(TILE * t, 0), SIDE - REGION_SIDE)


def staging_origin(tile: int) -> tuple[int, int]:
    """Top-left PE of the 32 x 32 staging image of tile ``tile``'s frame.

    It is the tile's own origin, except that the third tile row / column (origin 32) would overflow the 60-PE array
    and is clamped 4 PEs inwards, to 28.
    """
    return _staging(tile // TILE_GRID), _staging(tile % TILE_GRID)


def in_region(y: int, x: int) -> bool:
    """Whether PE (y, x) lies in the recurrent region R."""
    lo, hi = REGION_ORIGIN, REGION_ORIGIN + REGION_SIDE
    return lo <= y < hi and lo <= x < hi


# ── fields ────────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Field:
    name: str
    start: int
    bits: int
    kind: str         #: persistent / input / output / constant / transient (readable.figures.FIELD_KINDS)
    row: str          #: plane-map row (fields that alias each other sit in different rows)
    meaning: str


CODE_BITS = 2             #: input codes: -1 = 11, 0 = 00, +1 = 01 (two's complement)
COPY_BITS = 4             #: a shifted input code, sign-extended so that sums of up to 7 need no extension
HSUM_BITS = 6             #: a horizontal 5-sum (-5..5) and the box sum Box (-25..25)
BOX_STRIDE = 6            #: Box, A, NG and the per-region accumulators use 6-plane slots
TERM_BITS = 4             #: a shared tap sub-sum of up to 7 taps (-7..7)
ACC_BITS = 5              #: the per-channel sign test value, in [-14, 12]
CONV_BITS = 7             #: a recurrent convolution sum, in [-50, 50]
COUNT_BITS = 5            #: a popcount of up to 25 planes

_ROWS = ("constants", "recurrent state", "staging (per round)", "CNN scratch (per round)",
         "CNN scratch, aliased", "recurrence scratch (per frame)")

FIELDS: tuple[Field, ...] = (
    Field("zero", 0, 1, "constant", _ROWS[0], "all-zero plane (fills output bit 7)"),
    Field("region", 1, 1, "constant", _ROWS[0], "1 inside R, 0 elsewhere (predicate for gate and output)"),
    Field("x", 2, 8, "transient", _ROWS[1], "mosaic x of the current frame, 2-bit codes: bit 0 of the 4 phases, "
          "then the 4 sign planes"),
    Field("hidden", 10, 8, "persistent", _ROWS[1], "hidden state h, same format; carried from frame to frame"),
    Field("gate", 18, 4, "transient", _ROWS[1], "gate sign of the 4 phases (1 = gate -1)"),
    Field("output", 22, 28, "output", _ROWS[1], "conv18(x) + conv19(h) of frame 15, 7 bits x 4 phases"),
    Field("k_constants", 50, 112, "constant", _ROWS[0], "K of conv 16..19 (the sum of the in-image weights), "
          "7 bits x 4 phases each"),
    Field("tile_edges", 162, 4, "constant", _ROWS[0], "0 on a tile's top / bottom / left / right edge row/column"),
    Field("compaction_masks", 166, 12, "constant", _ROWS[0], "where each 2 x 2 decimation stage writes"),
    Field("row_block_masks", 178, 12, "constant", _ROWS[0], "1 on an 8-PE row block of a staging image"),
    Field("column_block_masks", 190, 12, "constant", _ROWS[0], "1 on an 8-PE column block of a staging image"),
    Field("staged_x", 202, 36, "transient", _ROWS[2], "each tile's frame as a 32 x 32 polyphase sign image "
          "(4 planes per tile)"),
    Field("compaction_rows", 238, 2, "transient", _ROWS[2], "row-decimated pooled map (U)"),
    Field("bundle", 240, 4, "transient", _ROWS[2], "fully decimated 4-phase bundle (V)"),
    Field("hop_a", 244, 4, "transient", _ROWS[2], "NEWS ping-pong buffer (T1)"),
    Field("hop_b", 248, 4, "transient", _ROWS[2], "NEWS ping-pong buffer (T2)"),
    Field("pooled", 252, 16, "transient", _ROWS[2], "per channel: 1 where the pooled, thresholded value is -1"),
    Field("input_codes", 268, 32, "input", _ROWS[3], "16 regions x 2-bit input codes (LDG target)"),
    Field("copies", 300, 256, "transient", _ROWS[3], "64 shifted, edge-masked, sign-extended input copies"),
    Field("hsums", 428, 192, "transient", _ROWS[4], "horizontal 5-sums (alias the N/S/diagonal copies)"),
    Field("box", 620, 96, "transient", _ROWS[3], "Box = 5 x 5 sum of the inputs, then A = (Box - 1) >> 1"),
    Field("ng", 716, 96, "transient", _ROWS[3], "NG = -(Box >> 1) - 1"),
    Field("tap_work", 812, 20, "transient", _ROWS[3], "two partial-sum / accumulator sets of the tap kernels"),
    Field("shared_terms", 832, 128, "transient", _ROWS[3], "the 32 shared tap sub-sums of a region (4 planes each)"),
    Field("recurrent_copies", 300, 64, "transient", _ROWS[5], "the 8 neighbour offsets of x and of h, 4 phases"),
    Field("popcount", 364, 8, "transient", _ROWS[5], "counter Q (5), chunk L (2), temporary T (1)"),
    Field("shared_chunks", 372, 18, "transient", _ROWS[5], "full-adder sums of up to 9 triples shared by phases"),
    Field("conv_sum", 876, 28, "transient", _ROWS[5], "conv16 + conv17 (or conv18 + conv19), 7 bits x 4 phases"),
)
FIELD = {f.name: f for f in FIELDS}

# ── addresses derived from the field starts ───────────────────────────────────────────────────────────────────────
_X, _H = FIELD["x"].start, FIELD["hidden"].start
_EDGE = FIELD["tile_edges"].start
NOT_TOP, NOT_BOTTOM, NOT_LEFT, NOT_RIGHT = range(_EDGE, _EDGE + 4)


def _copy_order() -> dict[tuple[int, int, int, int], int]:
    """First plane of each CNN input copy, keyed (oy, ox, sy, sx).

    A copy is region (sy, sx) of the input moved by PE offset (oy, ox) in {-1, 0, 1}^2, so that PE (y, x) sees the
    pixel of PE (y + oy, x + ox). The 5 x 5 window of a pixel reaches 2 pixels each way, i.e. at most one PE: a copy
    at offset o is only needed for source regions s with 4 o + s in [-2, 5], which leaves 64 copies.
    """
    def needed(o: int, s: int) -> bool:
        return o == 0 or (s < 2 if o > 0 else s >= 2)

    planes, nxt = {}, FIELD["copies"].start
    for oy, ox in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        for sy in range(4):
            for sx in range(4):
                if needed(oy, sy) and needed(ox, sx):
                    planes[oy, ox, sy, sx] = nxt
                    nxt += COPY_BITS
    assert nxt == FIELD["copies"].start + FIELD["copies"].bits
    return planes


def _hsum_order() -> dict[tuple[int, int, int], int]:
    """First plane of each horizontal 5-sum, keyed (oy, sy, rx): the sum of region (sy, rx) moved by PE row oy."""
    planes, nxt = {}, FIELD["hsums"].start
    for oy in (0, 1, -1):
        for sy in range(4):
            for rx in range(4):
                if oy == 0 or (sy < 2 if oy > 0 else sy >= 2):
                    planes[oy, sy, rx] = nxt
                    nxt += HSUM_BITS
    assert nxt <= FIELD["box"].start
    return planes


COPY_PLANES = _copy_order()
HSUM_PLANES = _hsum_order()


def needs_copy(o: int, s: int) -> bool:
    """Whether region index ``s`` at PE offset ``o`` (one axis) is ever read by a 5 x 5 window."""
    return o == 0 or (s < 2 if o > 0 else s >= 2)


def split(index: int, period: int) -> tuple[int, int]:
    """Write a pixel index relative to a PE as (PE offset, index inside the PE): 5 -> (1, 1) with period 4."""
    offset = -1 if index < 0 else 1 if index >= period else 0
    return offset, index - period * offset


def term_slots(count: int) -> list[int]:
    """First planes of ``count`` four-plane shared-term slots, in the deployed allocation order.

    The terms live in CNN scratch that is dead once ``prepare`` has run: after the two working partial /
    accumulator sets (up to the hazard plane), then behind the 64 copies (up to the box sums), then the input codes.
    The deployed weights need 32 terms, which all fit the first range (planes 832 .. 959).
    """
    slots: list[int] = []
    for lo, hi in ((FIELD["shared_terms"].start, HAZARD_PLANE),
                   (FIELD["copies"].start + FIELD["copies"].bits, FIELD["box"].start),
                   (FIELD["input_codes"].start, FIELD["input_codes"].start + FIELD["input_codes"].bits)):
        slots += list(range(lo, hi - TERM_BITS + 1, TERM_BITS))
    if len(slots) < count:
        raise ValueError("too many shared terms for the free planes")
    return slots[:count]


#: The 8 neighbour offsets of the recurrent copies, in plane order.
RECURRENT_OFFSETS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def recurrent_sign_plane(state: int, ty: int, tx: int) -> int:
    """Plane holding the sign of mosaic pixel (2y' + ty, 2x' + tx) at PE (y', x') of R; ``state`` 0 = x, 1 = h.

    ``ty, tx`` range over -2 .. 3 (a 5 x 5 window around one of the 4 phases); pixels of the own PE are the state's
    own sign planes, the others come from one of the 8 neighbour-offset copies.
    """
    (oy, py), (ox, px) = split(ty, 2), split(tx, 2)
    q = py + 2 * px
    if oy == 0 and ox == 0:
        return (_H if state else _X) + 4 + q
    return recurrent_copy(state, oy, ox) + q


def recurrent_copy(state: int, oy: int, ox: int) -> int:
    """First of the 4 phase planes of the copy of x (state 0) or h (1) taken from the PE at offset (oy, ox)."""
    return FIELD["recurrent_copies"].start + 32 * state + 4 * RECURRENT_OFFSETS.index((oy, ox))


def compaction_mask(dim: int, anchor: int, stage: int) -> int:
    """Plane of compaction mask (axis ``dim`` 0 = rows, 1 = columns; anchor 0/1; stage 0..2)."""
    return FIELD["compaction_masks"].start + 6 * dim + 3 * anchor + stage


def block_starts(axis: int) -> list[int]:
    """Distinct starts of the 8-PE blocks of every staging image along one axis (0 = rows), ascending."""
    return sorted({staging_origin(t)[axis] + 8 * b for t in range(TILES) for b in range(4)})


def block_mask(axis: int, start: int) -> int:
    """Plane of the row (axis 0) or column (axis 1) block mask of the 8-PE block starting at ``start``."""
    base = FIELD["row_block_masks" if axis == 0 else "column_block_masks"].start
    return base + block_starts(axis).index(start)


# ── named registers for a kernel ──────────────────────────────────────────────────────────────────────────────────
class Planes:
    """Named views of the PE memory for one ``KernelBuilder``.

    The builder gets one register spanning the usable planes; every value a kernel touches is a named *view* of it
    (``KernelBuilder`` accepts views of its registers), so aliasing fields can be used side by side, as the deployed
    program does.
    """

    def __init__(self, builder: KernelBuilder) -> None:
        self._memory = builder.reg("pe_memory", USABLE_PLANES, address=0)

    def at(self, address: int, bits: int, name: str) -> Register:
        return self._memory.view(address, bits, name=name)

    def field(self, name: str, offset: int = 0, bits: int | None = None, *, label: str | None = None) -> Register:
        f = FIELD[name]
        bits = f.bits - offset if bits is None else bits
        if offset < 0 or offset + bits > f.bits:
            raise ValueError(f"{name}[{offset}:{offset + bits}] is outside the field")
        return self.at(f.start + offset, bits, label or (name if (offset, bits) == (0, f.bits)
                                                         else f"{name}[{offset}:{offset + bits}]"))

    def window(self, register: Register, bits: int) -> Register:
        """``bits`` planes from ``register``'s first plane: the operand window an instruction of that width reads.

        Used after an XOP prefix that narrows the source: the instruction word names the wider window, the prefix
        makes the planes beyond ``register.bits`` read as zero (or as the sign).
        """
        return self.at(register.address, bits, register.name)

    # CNN
    def input_code(self, region: int) -> Register:
        return self.field("input_codes", CODE_BITS * region, CODE_BITS, label=f"input[r{region}]")

    def copy(self, oy: int, ox: int, sy: int, sx: int) -> Register:
        return self.at(COPY_PLANES[oy, ox, sy, sx], COPY_BITS, f"copy({oy:+d},{ox:+d})[r{4 * sy + sx}]")

    def tap(self, ry: int, rx: int, dy: int, dx: int) -> Register:
        """The copy holding input pixel (4y + ry + dy, 4x + rx + dx) at PE (y, x)."""
        (oy, sy), (ox, sx) = split(ry + dy, 4), split(rx + dx, 4)
        return self.copy(oy, ox, sy, sx)

    def hsum(self, oy: int, sy: int, rx: int) -> Register:
        return self.at(HSUM_PLANES[oy, sy, rx], HSUM_BITS, f"hsum({oy:+d})[r{4 * sy + rx}]")

    def box(self, region: int, offset: int = 0, bits: int = HSUM_BITS) -> Register:
        return self.field("box", BOX_STRIDE * region + offset, bits,
                          label=f"{'A' if offset else 'box'}[r{region}]")

    def ng(self, region: int) -> Register:
        return self.field("ng", BOX_STRIDE * region, ACC_BITS, label=f"NG[r{region}]")

    # recurrence
    def neighbour_copy(self, state: int, oy: int, ox: int) -> Register:
        return self.at(recurrent_copy(state, oy, ox), 4, f"{'xh'[state]}({oy:+d},{ox:+d})")

    def conv_sum(self, phase: int) -> Register:
        return self.field("conv_sum", CONV_BITS * phase, CONV_BITS, label=f"conv_sum[q{phase}]")

    def k_constant(self, conv: int, phase: int) -> Register:
        return self.field("k_constants", 28 * conv + CONV_BITS * phase, CONV_BITS, label=f"K{16 + conv}[q{phase}]")


#: Two partial-sum / accumulator sets of the tap kernels, so that two channels can interleave (channel c uses c & 1).
TAP_PARTIAL = (FIELD["tap_work"].start, FIELD["tap_work"].start + 4)
TAP_ACC = (FIELD["tap_work"].start + 8, FIELD["tap_work"].start + 14)
#: The recurrent popcount scratch.
COUNTER, CHUNK, TEMP = FIELD["popcount"].start, FIELD["popcount"].start + 5, FIELD["popcount"].start + 7
SHARED_CHUNKS = FIELD["shared_chunks"].start
