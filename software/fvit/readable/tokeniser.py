"""The on-array tokeniser: a 120 x 120 RGB crop -> 100 token pictures of 3 x 6 x 6 int8, one per patch.

What it computes (layout A, the reference's ``pictures``): 64 fovea tokens of 6 x 6 pixels in the centre (pixels
36..83), 20 middle tokens of 12 x 12 pixels around them and 16 outer tokens of 24 x 24 pixels at the edge; each token
is resampled to 6 x 6 per colour (the rounded mean of each 2 x 2 or 4 x 4 cell for the middle and outer tokens, the
pixel itself in the fovea) minus 128.

How the input arrives. The host splits the crop into three colour planes and loads them into the on-chip store
(one LOAD.DRAM each). The fetch engine does the layout work: FETCH.CHIP builds an LDG frame from any store address
with a row stride and a column step, so

* the 4 *phase* frames of a colour (base + 120 a + b, row stride 240, step 2) give PE (py, px) pixel
  (2 py + a, 2 px + b): every PE holds a 2 x 2 block of the crop (virtual patching, ``tok_phases``);
* the *fovea* frame (base + 120 x 30 + 30, row stride 120, step 1) gives PE (r, c) pixel (30 + r, 30 + c): the 64
  fovea tokens arrive already at native resolution in the central 48 x 48 PEs, straight into ``pictures``.

The kernel (one launch, 292 words): flip the fovea bytes to int8 (XOR 128); box-filter every PE's 2 x 2 block, and
4 x 4 with the east and south neighbours (rounded, selected per PE by two masks); pack each outer token's stride-2
picture into one patch; move the 36 peripheral pictures to the 36 border patches (in order of angle around the
centre). Every movement uses one primitive, ``Router.route``: copy the source once, shift the copy one PE per step,
and at each step commit into the destination only where a constant 1-bit mask says a value has arrived. The 32
masks are layout constants, loaded once at set-up and kept resident (``tok_masks``).

Which token lands in which patch is decided here (``patch_of_token``), and nothing downstream depends on it: the
attention runs over all 100 tokens. This module is a cleaned-up re-expression of the deployed generator
(cereals-benchmarks ``cereals/results/2026-10-26_fvit_tokeniser_onarray/src/tokeniser_fetch.py`` with
``tokeniser_60.py``, exported by ``gen_tok_fetch.py``); the words are identical.
"""

from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache

import numpy as np

from cereals import KernelBuilder, NEWS_DIR
from cereals.program import Kernel, Register

from layout import PATCH, SIDE, TOKENISER_MASK_PLANES, bind, builder

CROP = 120
DIRECTIONS = {(-1, 0): NEWS_DIR.NORTH, (1, 0): NEWS_DIR.SOUTH, (0, -1): NEWS_DIR.WEST, (0, 1): NEWS_DIR.EAST}
Box = tuple[int, int, int]


def layout_a() -> list[Box]:
    """The 100 token boxes (y0, x0, size) in the archive's order: fovea 6 px, middle ring 12 px, outer ring 24 px."""
    boxes = []
    for size, inner_lo, inner_hi, lo, hi in ((6, None, None, 36, 84), (12, 36, 84, 24, 96), (24, 24, 96, 0, 120)):
        for y in range(lo, hi, size):
            for x in range(lo, hi, size):
                if inner_lo is not None and inner_lo <= y < inner_hi and inner_lo <= x < inner_hi:
                    continue
                boxes.append((y, x, size))
    return boxes


def border_assignment(boxes: list[Box]) -> dict[Box, tuple[int, int]]:
    """Peripheral token -> border patch (row, column): both sorted by angle around the centre."""
    peripheral = [t for t in boxes if t[2] > PATCH]
    border = [(py, px) for py in range(10) for px in range(10) if py in (0, 9) or px in (0, 9)]
    tokens = sorted(peripheral, key=lambda t: math.atan2(t[0] + t[2] / 2 - 60, t[1] + t[2] / 2 - 60))
    patches = sorted(border, key=lambda p: math.atan2(p[0] * 6 + 3 - 30, p[1] * 6 + 3 - 30))
    return dict(zip(tokens, patches))


def patch_of_token(boxes: list[Box]) -> list[int]:
    """The patch (10 py + px) that holds token t's picture after the tokeniser."""
    assignment = border_assignment(boxes)
    out = []
    for y0, x0, size in boxes:
        py, px = ((y0 - 30) // 6, (x0 - 30) // 6) if size == PATCH else assignment[(y0, x0, size)]
        out.append(10 * py + px)
    return out


def holding_registers(items: list[tuple[Box, tuple[int, int]]]) -> tuple[dict[Box, int], int]:
    """Greedy colouring: (token, holding patch) -> holding register, so that no patch holds two values at once."""
    used: list[set] = []
    register: dict[Box, int] = {}
    for key, pe in items:
        for r, taken in enumerate(used):
            if pe not in taken:
                taken.add(pe)
                register[key] = r
                break
        else:
            used.append({pe})
            register[key] = len(used) - 1
    return register, len(used)


Move = tuple[int, tuple[int, int], int, tuple[int, int]]   # (source slot, (r, c), destination slot, (r2, c2))


class Router:
    """Straight-line moves as translating copies with per-step commit masks; collects the masks it needs.

    A move takes the 24-bit value in slot ``si`` of PE (r, c) to slot ``di`` of PE (r2, c2), with r2 == r or
    c2 == c. Moves are grouped by direction and distance: per direction, the source slots are copied once into
    ``flight``, the copy is shifted one PE per step, and after step k the PEs where a move of distance k ends commit
    (predicated by a mask plane). Since the copy is a pure translation, no two values can collide.
    """

    def __init__(self, b: KernelBuilder, mask_names: list[str]) -> None:
        self.b = b
        self.masks: dict[str, np.ndarray] = {}
        self._mask_regs: dict[bytes, Register] = {}
        self._names = mask_names

    def mask(self, plane: np.ndarray) -> Register:
        """The resident mask plane with this pattern (allocated in order of first use)."""
        key = plane.tobytes()
        if key not in self._mask_regs:
            name = f"m{len(self._mask_regs)}"
            address = TOKENISER_MASK_PLANES[len(self._names) + len(self._mask_regs)]
            self._mask_regs[key] = self.b.reg(name, 1, address=address)
            self.masks[name] = plane.astype(np.uint8)
        return self._mask_regs[key]

    def route(self, src: Register, dst: Register, flight: Register, moves: list[Move]) -> None:
        b = self.b
        groups: dict = defaultdict(lambda: defaultdict(lambda: np.zeros((SIDE, SIDE), bool)))
        for si, (r, c), di, (r2, c2) in moves:
            dy, dx = r2 - r, c2 - c
            assert dy == 0 or dx == 0
            k = abs(dy) + abs(dx)
            direction = (int(np.sign(dy)), int(np.sign(dx))) if k else (0, 0)
            groups[(direction, k)][(si, di)][r2, c2] = True

        def view(reg: Register, i: int) -> Register:
            return reg.view(24 * i, 24)

        for (si, di), plane in sorted(groups.pop(((0, 0), 0), {}).items()):       # moves of distance 0
            b.predicate_from(self.mask(plane)).mov(view(dst, di), view(src, si))
        for direction in sorted({d for d, _ in groups}):
            steps = max(k for d, k in groups if d == direction)
            slots = sorted({si for (d, _), g in groups.items() if d == direction for si, _ in g})
            b.setp()
            for si in slots:                       # an instruction moves at most 32 bits: one 24-bit slot each
                b.mov(view(flight, si), view(src, si))
            for k in range(1, steps + 1):
                b.setp()
                for si in slots:
                    b.news(view(flight, si), view(flight, si), DIRECTIONS[direction])
                for (si, di), plane in sorted(groups.get((direction, k), {}).items()):
                    b.predicate_from(self.mask(plane)).mov(view(dst, di), view(flight, si))
        b.setp()


def build_tokeniser() -> tuple[Kernel, dict[str, np.ndarray]]:
    """The tokeniser kernel and its resident mask planes (name -> 60 x 60 array of 0 / 1)."""
    boxes = layout_a()
    assignment = border_assignment(boxes)
    b = builder("tokenise", "Layout A tokeniser; the fovea and the 2 x 2 phases come from FETCH.CHIP.")
    phases = bind(b, "tok_phases")              # slot q = 2 a + b of 24 bits (3 colours x 8)
    box2, box4, tmp = bind(b, "tok_box2"), bind(b, "tok_box4"), bind(b, "tok_tmp")
    ring, cols, packed = bind(b, "tok_ring"), bind(b, "tok_cols"), bind(b, "tok_packed")
    hold, pictures, flight = bind(b, "tok_hold"), bind(b, "pictures"), bind(b, "tok_flight")
    mask_mid = b.reg("mask_mid", 1, address=TOKENISER_MASK_PLANES[0])
    mask_out = b.reg("mask_out", 1, address=TOKENISER_MASK_PLANES[1])
    router = Router(b, ["mask_mid", "mask_out"])

    # 0. the fovea pixels (fetched straight into the picture slots) to int8, in every PE (the border patches are
    #    overwritten by step 3)
    b.setp()
    for c in range(3):
        b.xori(pictures.view(8 * c, 8), 128)
    # 1. box filter, every PE at once
    for c in range(3):
        pixel = [phases.view(24 * q + 8 * c, 8) for q in range(4)]
        b.movi(box2, 0).mov(box2.view(0, 8), pixel[0])                 # 2 x 2 inside the PE
        b.movi(tmp, 0)
        for q in (1, 2, 3):
            b.mov(tmp.view(0, 8), pixel[q]).add(box2, tmp.view(0, 10))
        b.movi(box4, 0).mov(box4.view(0, 10), box2)                     # 4 x 4 with the east and south PEs
        b.news(tmp, box4, NEWS_DIR.WEST).add(box4, tmp)
        b.news(tmp, box4, NEWS_DIR.NORTH).add(box4, tmp)
        b.addi(box2, 2).addi(box4, 8)                                   # round half up
        value = ring.view(8 * c, 8)
        b.predicate_from(mask_mid).mov(value, box2.view(2, 8))          # middle ring: sum >> 2
        b.predicate_from(mask_out).mov(value, box4.view(4, 8))          # outer ring: sum >> 4
        b.setp().xori(value, 128)
    # 2. pack the outer pictures (stride 2 -> 1, columns then rows); the middle pictures are already dense
    along_rows, along_cols, in_place = [], [], []
    for y0, x0, size in boxes:
        y, x = y0 // 2, x0 // 2
        for i in range(PATCH):
            for j in range(PATCH):
                if size == 24:
                    along_rows.append((0, (y + 2 * i, x + 2 * j), 0, (y + 2 * i, x + j)))
                    along_cols.append((0, (y + 2 * i, x + j), 0, (y + i, x + j)))
                elif size == 12:
                    in_place.append((0, (y + i, x + j), 0, (y + i, x + j)))
    router.route(ring, cols, flight, along_rows)
    router.route(cols, packed, flight, along_cols)
    router.route(ring, packed, flight, in_place)
    # 3. each peripheral picture to its border patch: rows first into a holding register, then columns
    items = [(t, (py, t[1] // 12)) for t, (py, px) in assignment.items()]
    register, n_hold = holding_registers(items)
    assert n_hold <= 2
    vertical, horizontal = [], []
    for t, (py, px) in assignment.items():
        sy, sx = t[0] // 12, t[1] // 12
        for i in range(PATCH):
            for j in range(PATCH):
                vertical.append((0, (sy * PATCH + i, sx * PATCH + j), register[t], (py * PATCH + i, sx * PATCH + j)))
                horizontal.append((register[t], (py * PATCH + i, sx * PATCH + j), 0,
                                   (py * PATCH + i, px * PATCH + j)))
    router.route(packed, hold, flight, vertical)
    router.route(hold, pictures, flight, horizontal)
    masks = {"mask_mid": _ring_mask(boxes, 12), "mask_out": _ring_mask(boxes, 24), **router.masks}
    return b.build(), masks


def _ring_mask(boxes: list[Box], size: int) -> np.ndarray:
    """1 in the PEs whose 2 x 2 block belongs to a token of this size (6 x 6 or 12 x 12 PEs per token)."""
    mask = np.zeros((SIDE, SIDE), np.uint8)
    for y0, x0, s in boxes:
        if s == size:
            mask[y0 // 2:y0 // 2 + s // 2, x0 // 2:x0 // 2 + s // 2] = 1
    return mask


@lru_cache(maxsize=None)
def tokenise() -> Kernel:
    return build_tokeniser()[0]
