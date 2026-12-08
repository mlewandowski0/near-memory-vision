"""The CNN half: from the sign of nine input frames to their pooled mosaics, staged for the recurrence.

Per round (9 frames at once, one per 16 x 16-PE tile, 16 pixels per PE), four kinds of kernel run:

``ldg[p]``      input packet p (pixel row 4y + p of every PE: regions 4p .. 4p + 3) into ``input_codes``.
``prepare``     for every region, the 64 shifted copies of the input that a 5 x 5 window can reach, and the plain
                5 x 5 sum ``Box``; from it ``A = (Box - 1) >> 1`` and ``NG = -(Box >> 1) - 1``.
``taps[r]``     region r of all 16 channels: the sign of each channel's correlation, AND-ed over the 16 regions into
                ``pooled[c]`` (1 where the 4 x 4 max-pool is <= 0, i.e. the mosaic pixel is -1).
``stage[c]``    channel c's pooled 16 x 16 map of each tile, decimated into 4 phases and moved into the 32 x 32
                staging image of its frame.

Per frame of the recurrence, ``move[t]`` then brings tile t's staged mosaic into the recurrent region R.

Why the sign test is so cheap. The input is -1, 0 or +1 and every weight is ±1. Let ``Box`` be the plain 5 x 5 sum
of the inputs and ``P`` the sum over the channel's minority-sign taps M only (|M| <= 12). If the minority weights are
-1, ``conv = Box - 2 P`` and ``conv > 0  <=>  A - P >= 0``; if they are +1, ``conv = 2 P - Box`` and
``conv > 0  <=>  NG + P >= 0``. Only the sign of a value in [-14, 12] is needed, so five planes suffice, and the
threshold (0.14) of the reference reduces to "some correlation in the 4 x 4 block is positive".
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

from cereals import Kernel, KernelBuilder, Register
from sim.golden_module import NEWS_DIR

import layout
import plans
from isa import EAST, NORTH, SOUTH, WEST, direction, hop, prefixed
from layout import Planes


def _builder(name: str) -> tuple[KernelBuilder, Planes]:
    b = KernelBuilder(name)
    return b, Planes(b)


# ── ldg ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def ldg(packet: int) -> Kernel:
    """``input_codes[4p .. 4p + 3] = input frame`` (8 planes: the 2-bit codes of four regions).

    The host packs pixel row 4y + p of each PE, i.e. its four pixels (4y + p, 4x .. 4x + 3), into one byte; one LDG
    per bit plane.
    """
    b, pl = _builder(f"ldg[{packet}]")
    b.setp()
    b.load_u8(pl.field("input_codes", 8 * packet, 8, label=f"input[r{4 * packet}..r{4 * packet + 3}]"))
    return b.build()


# ── prepare ───────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class _Move:
    dst: Register
    src: Register
    toward: NEWS_DIR
    mask: int          # plane of the tile-edge mask


def _fetch(oy: int, ox: int) -> tuple[NEWS_DIR, int]:
    """Direction and tile-edge mask that bring the value of the PE at offset (oy, ox) to every PE.

    The mask is 0 on the tile's edge row / column facing that neighbour: there the neighbour belongs to another tile
    (another frame), so the copy must read zero, which is the frame's zero padding.
    """
    if oy:
        mask = layout.NOT_BOTTOM if oy > 0 else layout.NOT_TOP
    else:
        mask = layout.NOT_RIGHT if ox > 0 else layout.NOT_LEFT
    return direction(-oy, -ox), mask


def _masked_moves(b: KernelBuilder, pl: Planes, jobs: list[_Move], bits: int, extend: int) -> None:
    """For each job: ``dst = shift(src) & tile_edge_mask``, then sign-extend dst by ``extend`` planes.

    Software-pipelined: the NEWS of job k, the masks of job k - 1 and the extension of job k - 2 are interleaved, so
    no instruction reads the result of the one right before it.
    """
    for k in range(len(jobs) + 2):
        if k < len(jobs):
            b.news(pl.window(jobs[k].dst, bits), jobs[k].src, jobs[k].toward)
        if 1 <= k <= len(jobs):
            job = jobs[k - 1]
            for bit in range(bits):
                b.and_(pl.at(job.dst.address + bit, 1, job.dst.name), pl.at(job.mask, 1, "tile_edge"))
        if k >= 2:
            dst = jobs[k - 2].dst
            b.sext(pl.at(dst.address + bits, extend, dst.name), pl.window(dst, bits))


def prepare() -> Kernel:
    """Copies and box sums for all nine tiles (once per round).

    ``copy(oy, ox)[r] = sext(shift(input[r'], (oy, ox)) & edge mask)`` for the 64 needed (offset, region) pairs;
    ``Box[r] = sum of the 25 inputs of region r's 5 x 5 window`` (as 5 horizontal sums of 5);
    ``A[r] = (Box[r] - 1) >> 1`` (in Box's planes 1..5) and ``NG[r] = ~(Box[r] >> 1) = -(Box[r] >> 1) - 1``.

    Also zeroes the staging image of this round's frames.
    """
    b, pl = _builder("prepare")
    b.setp()
    staged = pl.field("staged_x")
    b.movi(pl.window(staged, 32), 0)                    # a macro sweeps at most 32 planes: 36 = 32 + 4
    b.movi(pl.field("staged_x", 32, 4), 0)
    # Region r at offset (0, 0): the code itself, sign-extended to four planes.
    for r in range(16):
        b.mov(pl.window(pl.copy(0, 0, r // 4, r % 4), 2), pl.input_code(r))
    for r in range(16):
        c = pl.copy(0, 0, r // 4, r % 4)
        b.sext(pl.at(c.address + 2, 2, c.name), pl.window(c, 2))
    # Horizontal neighbours (offset (0, +-1)) of the regions a window reaches across the PE's left / right side.
    jobs = []
    for sy in range(4):
        for i in range(2):
            for ox in (1, -1):
                sx = i if ox > 0 else 2 + i
                toward, mask = _fetch(0, ox)
                jobs.append(_Move(pl.copy(0, ox, sy, sx), pl.input_code(4 * sy + sx), toward, mask))
    _masked_moves(b, pl, jobs, 2, 2)
    # Horizontal 5-sums: hsum[r] = copy(dx = -2) + copy(-1) (three-address), then + copy(0), (+1), (+2).
    for r in range(16):
        hs = pl.hsum(0, r // 4, r % 4)
        prefixed(b, pl, "add", pl.tap(r // 4, r % 4, 0, -2), pl.tap(r // 4, r % 4, 0, -1),
                 into=pl.window(hs, 4), narrow=False)
    for dx in range(3):
        for r in range(16):
            b.add(pl.window(pl.hsum(0, r // 4, r % 4), 4), pl.tap(r // 4, r % 4, 0, dx))
    for r in range(16):                                 # |hsum| <= 5: four planes computed, extended to six
        hs = pl.hsum(0, r // 4, r % 4)
        b.sext(pl.at(hs.address + 4, 2, hs.name), pl.window(hs, 4))
    # The 5-sums of the rows above and below, moved in from the neighbouring PE row where the window reaches it.
    jobs = []
    for sy in range(4):
        for rx in range(4):
            for oy in (1, -1):
                if layout.needs_copy(oy, sy):
                    toward, mask = _fetch(oy, 0)
                    jobs.append(_Move(pl.hsum(oy, sy, rx), pl.window(pl.hsum(0, sy, rx), 4), toward, mask))
    _masked_moves(b, pl, jobs, 4, 2)

    def row_sum(r: int, dy: int) -> Register:
        (oy, sy) = layout.split(r // 4 + dy, 4)
        return pl.hsum(oy, sy, r % 4)

    # Box[r] = hsum(dy = -2) + hsum(-1) (three-address), then + hsum(0), (+1), (+2). |Box| <= 25: six planes.
    for r in range(16):
        prefixed(b, pl, "add", row_sum(r, -2), row_sum(r, -1), into=pl.box(r), narrow=False)
    for dy in range(3):
        for r in range(16):
            b.add(pl.box(r), row_sum(r, dy))
    # NG = ~(Box >> 1); then Box -= 1, so that Box's planes 1..5 hold A = (Box - 1) >> 1.
    for r in range(16):
        b.not_(pl.ng(r), pl.box(r, 1, 5))
    for r in range(16):
        b.subi(pl.box(r), 1)
    # The vertical and diagonal copies (they overwrite the 5-sums, which are no longer needed).
    jobs = []
    for oy in (1, -1):
        for sy in range(4):
            for sx in range(4):
                for ox in (0, 1, -1):
                    if layout.needs_copy(oy, sy) and layout.needs_copy(ox, sx):
                        src = pl.input_code(4 * sy + sx) if ox == 0 else pl.window(pl.copy(0, ox, sy, sx), 2)
                        toward, mask = _fetch(oy, 0)
                        jobs.append(_Move(pl.copy(oy, ox, sy, sx), src, toward, mask))
    _masked_moves(b, pl, jobs, 2, 2)
    return b.build()


# ── taps ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def taps(region: int, channels: list[plans.ChannelPlan], cse: plans.CsePlan) -> tuple[Kernel, int]:
    """Region r of all 16 channels: ``pooled[c] (&)= [conv_c(region r) <= 0]``.

    Per channel: ``acc = A - P`` or ``NG + P`` (5 planes), P being the sum of the channel's minority taps, computed
    as a few shared *terms* (``plans.CsePlan``): a term is built once per region from two taps or earlier terms
    (one three-address XOP ADD), and each channel adds up its own few. The sign plane of ``acc`` is 1 exactly when
    the correlation is <= 0; ``pooled[c]`` is MOV-ed for region 0 and AND-ed for the others, so after ``taps[15]``
    it is the AND over the 4 x 4 pixels of the pooling block of "conv <= 0", i.e. "max-pool <= 0", i.e. mosaic = -1.

    The macros (with their prefixes) are reordered by ``plans.schedule`` so that no macro reads what the previous
    one wrote. Returns the kernel and the number of back-to-back dependencies left (0 for the deployed weights).
    """
    b, pl = _builder(f"taps[{region}]")
    ry, rx = region // 4, region % 4
    slots = layout.term_slots(len(cse.terms))

    def operand(i: int) -> Register:
        if i < plans.TAPS:
            return pl.tap(ry, rx, i // 5 - 2, i % 5 - 2)
        return pl.at(slots[i - plans.TAPS], layout.TERM_BITS, f"term{i - plans.TAPS}")

    # Collect every macro as a unit (what to emit, which planes it reads and writes); the scheduler orders them.
    units: list[plans.Unit] = []

    def unit(emit: Callable[[], None], reads: list[Register], writes: list[Register]) -> None:
        units.append(plans.Unit(emit, [(r.address, r.stop) for r in reads], [(w.address, w.stop) for w in writes]))

    add_into = partial(prefixed, b, pl, "add", narrow=False)     # into = dst + src, both full width

    for j, term in enumerate(cse.terms):          # term_j = operand a + operand b (three-address)
        t, a, c = operand(plans.TAPS + j), operand(term.a), operand(term.b)
        unit(partial(add_into, a, c, into=t), [a, c], [t])
    for ch, plan in enumerate(channels):
        part = pl.at(layout.TAP_PARTIAL[ch & 1], layout.TERM_BITS, f"partial{ch & 1}")
        acc = pl.at(layout.TAP_ACC[ch & 1], layout.ACC_BITS, f"acc{ch & 1}")
        base = pl.box(region, 1, layout.ACC_BITS) if plan.negative else pl.ng(region)
        op = "sub" if plan.negative else "add"
        for g, group in enumerate(cse.groups[ch]):
            first = g == 0                        # the first merge reads A or NG and writes acc (three-address)
            rd = base if first else acc
            into = acc if first else None
            if len(group) == 1:                   # acc (op)= sext(term): a 4-plane operand into 5 planes
                src = operand(group[0])
                unit(partial(prefixed, b, pl, op, rd, src, into=into, sign_extend=True), [rd, src], [into or rd])
                continue
            w = plans.group_width(sum(cse.size(i) for i in group))
            p = pl.window(part, w)
            x0, x1 = pl.window(operand(group[0]), w), pl.window(operand(group[1]), w)
            unit(partial(add_into, x0, x1, into=p), [x0, x1], [p])          # partial = x0 + x1
            for i in group[2:]:
                xi = pl.window(operand(i), w)
                unit(partial(b.add, p, xi), [p, xi], [p])
            unit(partial(prefixed, b, pl, op, rd, p, into=into, sign_extend=True), [rd, p], [into or rd])
        sign, pooled = pl.at(acc.address + 4, 1, "sign(acc)"), pl.field("pooled", ch, 1, label=f"pooled[{ch}]")
        unit(partial(b.mov if region == 0 else b.and_, pooled, sign), [sign, pooled], [pooled])
    b.setp()
    order, adjacent = plans.schedule(units)
    for u in order:
        u.emit()
    return b.build(), adjacent


# ── stage ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _toward(dim: int, anchor: int) -> NEWS_DIR:
    return (SOUTH if anchor else NORTH) if dim == 0 else (EAST if anchor else WEST)


def _compact(b: KernelBuilder, pl: Planes, bundle: Register, dim: int, anchor: int) -> None:
    """Decimate one axis in place: three masked shift-and-merge stages (shift 1, 2, 4 PEs towards the anchor).

    After them, the even (or odd) PEs of the 16-PE axis are packed into an 8-PE block at the anchored end; the
    phase planes of ``bundle`` hold the two parities, so the 16 values become two 8-blocks of one phase each.
    """
    for stage in range(3):
        moved = hop(b, pl, bundle, _toward(dim, anchor), 1 << stage)
        b.predicate_from(pl.at(layout.compaction_mask(dim, anchor, stage), 1, "compaction_mask"))
        b.mov(bundle, moved)
        b.setp()


def stage(channel: int, plan: plans.StagePlan) -> Kernel:
    """``staged_x[t]`` block (c % 4, c // 4) ``= polyphase(pooled[c] of tile t)`` for every tile t.

    1. Rows: copy the pooled map and its one-PE-shifted version into the two row phases, then compact rows;
    2. columns: the same with the two column phases: a 4-plane bundle (phase q = py + 2 px), 8 x 8 PEs per tile;
    3. walk: move the bundle (all tiles at once) by the planned stops; at each stop, deposit the blocks of the
       tiles that need exactly that translation, under (row block AND column block) predicates.
    """
    b, pl = _builder(f"stage[{channel}]")
    by, bx = plans.block_of(channel)
    pooled = pl.field("pooled", channel, 1, label=f"pooled[{channel}]")
    rows, bundle = pl.field("compaction_rows"), pl.field("bundle")
    b.setp()
    near, far = (0, 1) if plan.anchor_y == 0 else (1, 0)    # the phase off the anchor's parity is pre-shifted
    b.mov(pl.field("compaction_rows", near, 1), pooled)
    b.news(pl.field("compaction_rows", far, 1), pooled, NORTH if plan.anchor_y == 0 else SOUTH)
    _compact(b, pl, rows, 0, plan.anchor_y)
    near, far = (0, 2) if plan.anchor_x == 0 else (2, 0)
    b.mov(pl.field("bundle", near, 2), rows)
    b.news(pl.field("bundle", far, 2), rows, WEST if plan.anchor_x == 0 else EAST)
    _compact(b, pl, bundle, 1, plan.anchor_x)
    current, y, x = bundle, 0, 0
    for s in plan.stops:
        if s.restart:                                       # start again from the untouched bundle
            current, y, x = bundle, 0, 0
        current = hop(b, pl, current, SOUTH if s.dy > y else NORTH, abs(s.dy - y))
        current = hop(b, pl, current, EAST if s.dx > x else WEST, abs(s.dx - x))
        y, x = s.dy, s.dx
        for t in s.tiles:
            sy, sx = layout.staging_origin(t)
            b.predicate_from(pl.at(layout.block_mask(0, sy + 8 * by), 1, "row_block"))
            b.and_predicate(pl.at(layout.block_mask(1, sx + 8 * bx), 1, "column_block"))
            b.mov(pl.field("staged_x", 4 * t, 4, label=f"staged_x[t{t}]"), current)
        b.setp()
    return b.build()


# ── move ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def move(tile: int) -> Kernel:
    """``x.sign = shift(staged_x[t], R origin - staging origin of t)``: the frame's mosaic into the region R.

    Outside its 32 x 32 image the staging planes are zero (``prepare`` zeroes them), so x is zero outside R.
    """
    b, pl = _builder(f"move[t{tile}]")
    b.setp()
    sy, sx = layout.staging_origin(tile)
    dy, dx = layout.REGION_ORIGIN - sy, layout.REGION_ORIGIN - sx
    staged, x_sign = pl.field("staged_x", 4 * tile, 4, label=f"staged_x[t{tile}]"), pl.field("x", 4, 4,
                                                                                               label="x.sign")
    if dy == 0 and dx == 0:
        b.mov(x_sign, staged)
        return b.build()
    current = hop(b, pl, staged, SOUTH if dy > 0 else NORTH, abs(dy), None if dx else x_sign)
    hop(b, pl, current, EAST if dx > 0 else WEST, abs(dx), x_sign)
    return b.build()

