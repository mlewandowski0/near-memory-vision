"""The decisions the generator makes before it emits a single instruction, from the weights alone.

The deployed generator (``software/pixelrnn/cereals/m1.hpp``) is a small compiler: it looks at the 500 binary
weights and plans *how* to compute, then emits the kernels. Nothing here touches the ISA; it is plain Python on
lists of tap indices. Each planner is a line-by-line port of its C++ counterpart, including its tie-breaking, because
the order of the emitted instructions (and therefore the word identity) depends on it.

1. ``ChannelPlan`` (CNN sign tests). With ±1 weights, a channel's 5 x 5 correlation is ``Box - 2 P`` or
   ``2 P - Box``, where Box is the plain 5 x 5 sum of the inputs and P sums only the channel's *minority-sign* taps
   (at most 12 of 25). So each channel only adds up its minority taps.
2. ``CsePlan`` (shared sub-sums). Many channels share pairs of minority taps. The planner greedily builds *terms*
   (sums of up to 7 taps) out of the pair that occurs in the most channels, repeated while a pair is shared by at
   least two channels, with seeded tie-breaks; it keeps the cheapest of 200 seeds. Each channel then sums a few terms.
3. ``StagePlan`` (moving pooled maps to their staging images). Per channel, the pooled 16 x 16 map of each of the 9
   tiles must be moved to its place in its frame's 32 x 32 staging image. Tiles that need the same translation are
   deposited at one *stop*; the planner tries every stop order (and restarts from the untouched bundle) and keeps the
   cheapest walk that never pushes a not-yet-deposited block over the array edge (NEWS fills zeros there).
4. ``shared_triples`` (recurrent convolutions). A recurrent convolution counts, per phase and per weight sign, how
   many of its 25 input sign planes are set. Triples of planes that occur in two or more of the 8 (phase, sign) sets
   are counted once per frame by one full adder.
5. ``schedule`` (instruction order inside a tap kernel): a list scheduler that keeps every dependency and avoids
   placing an instruction right after the one whose result it reads (a back-to-back dependency).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Sequence

import layout

TAPS = 25                 #: a 5 x 5 kernel
MAX_TERM = 7              #: a term or partial sum of up to 7 taps fits 4 sign-extended planes
SEEDS = 200               #: tie-break seeds tried by the shared-term planner (m1.hpp plan_cse)
_MASK64 = (1 << 64) - 1
_LCG_A, _LCG_C = 6364136223846793005, 1442695040888963407


def cnn_weights(weights: Sequence[int], channel: int) -> list[int]:
    """The 25 weights of CNN channel 0..15, tap t = 5 ky + kx."""
    return list(weights[TAPS * channel:TAPS * (channel + 1)])


def recurrent_weights(weights: Sequence[int], conv: int) -> list[int]:
    """The 25 weights of recurrent convolution 16..19."""
    return list(weights[TAPS * conv:TAPS * (conv + 1)])


# ── 1. minority taps ──────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ChannelPlan:
    """Channel c's minority-sign taps M. ``negative`` is True when M are the taps with weight -1.

    w = -1 on M:  conv = Box - 2P,  and conv > 0  <=>  A - P >= 0   with A  = (Box - 1) >> 1
    w = +1 on M:  conv = 2P - Box,  and conv > 0  <=>  NG + P >= 0  with NG = -(Box >> 1) - 1
    """

    negative: bool
    taps: tuple[int, ...]


def plan_channel(weights: Sequence[int], channel: int) -> ChannelPlan:
    w = cnn_weights(weights, channel)
    neg = tuple(t for t in range(TAPS) if w[t] < 0)
    pos = tuple(t for t in range(TAPS) if w[t] >= 0)
    negative = len(neg) <= len(pos)
    return ChannelPlan(negative, neg if negative else pos)


# ── 2. shared terms ───────────────────────────────────────────────────────────────────────────────────────────────
def group_width(size: int) -> int:
    """Planes of a sign-extended sum of ``size`` taps (values -size..size): 2 for one tap, 3 up to 3, 4 up to 7."""
    return 2 if size <= 1 else 3 if size <= 3 else 4


@dataclass(frozen=True)
class Term:
    """A shared sub-sum: operands ``a``, ``b`` are taps (< 25) or earlier terms (25 + index)."""

    a: int
    b: int
    size: int


@dataclass
class CsePlan:
    terms: list[Term] = field(default_factory=list)
    groups: list[list[list[int]]] = field(default_factory=list)   # per channel: groups of operand ids
    cost: int = 0                                                 # the planner's model cycles per region

    def size(self, operand: int) -> int:
        return 1 if operand < TAPS else self.terms[operand - TAPS].size


def group_terms(sizes: Sequence[int]) -> tuple[int, list[list[int]]]:
    """Best split of a channel's operands into partial sums of total size <= 7 (exact dynamic programme over subsets).

    Model cost: a single operand is merged into the accumulator directly (XOP + 5-plane op: 6 cycles); a group of k
    operands is first summed into a partial of width w (XOP + (k - 1) w-plane ADDs), then merged (6).
    Returns (cost, groups as index lists, larger groups first).
    """
    n = len(sizes)
    full = (1 << n) - 1
    best = [1 << 30] * (1 << n)
    pick = [0] * (1 << n)
    best[0] = 0
    for mask in range(1, full + 1):
        low = (mask & -mask).bit_length() - 1
        rest = mask & ~(1 << low)
        sub = rest
        while True:                                   # every subset of rest, largest first (C++ order)
            g = sub | (1 << low)
            members = [j for j in range(n) if g >> j & 1]
            s = sum(sizes[j] for j in members)
            if s <= MAX_TERM:
                k = len(members)
                c = (6 if k == 1 else 1 + (k - 1) * group_width(s) + 6) + best[mask & ~g]
                if c < best[mask]:
                    best[mask], pick[mask] = c, g
            if sub == 0:
                break
            sub = (sub - 1) & rest
    groups, mask = [], full
    while mask:
        groups.append([j for j in range(n) if pick[mask] >> j & 1])
        mask &= ~pick[mask]
    groups.sort(key=len, reverse=True)                # stable, as std::stable_sort
    return best[full], groups


def _plan_cse_seed(channels: Sequence[ChannelPlan], seed: int) -> CsePlan:
    plan = CsePlan()
    lists = [list(c.taps) for c in channels]
    rng = (seed * _LCG_A + _LCG_C) & _MASK64
    build = 0
    while True:
        count: dict[tuple[int, int], int] = {}
        for ops in lists:
            for i in range(len(ops)):
                for j in range(i + 1, len(ops)):
                    a, b = min(ops[i], ops[j]), max(ops[i], ops[j])
                    if plan.size(a) + plan.size(b) <= MAX_TERM:
                        count[a, b] = count.get((a, b), 0) + 1
        top = max(count.values(), default=0)
        if top < 2:
            break
        candidates = sorted(p for p, n in count.items() if n == top)
        if seed:
            rng = (rng * _LCG_A + _LCG_C) & _MASK64
            chosen = candidates[(rng >> 33) % len(candidates)]
        else:                                         # seed 0: the first largest pair
            chosen = candidates[0]
            for cand in candidates:
                if plan.size(cand[0]) + plan.size(cand[1]) > plan.size(chosen[0]) + plan.size(chosen[1]):
                    chosen = cand
        new_id = TAPS + len(plan.terms)
        plan.terms.append(Term(chosen[0], chosen[1], plan.size(chosen[0]) + plan.size(chosen[1])))
        build += 5                                    # one three-address XOP + 4-plane ADD
        for ops in lists:
            if chosen[0] in ops and chosen[1] in ops:
                ops[:] = [o for o in ops if o not in chosen] + [new_id]
    plan.cost = build
    for ops in lists:
        cost, idx = group_terms([plan.size(o) for o in ops])
        plan.cost += cost
        plan.groups.append([[ops[j] for j in g] for g in idx])
    return plan


def plan_cse(channels: Sequence[ChannelPlan]) -> CsePlan:
    """The cheapest shared-term plan over the tie-break seeds (deterministic: same weights, same plan)."""
    best = _plan_cse_seed(channels, 0)
    for seed in range(1, SEEDS):
        candidate = _plan_cse_seed(channels, seed)
        if candidate.cost < best.cost:
            best = candidate
    return best


# ── 3. staging walks ──────────────────────────────────────────────────────────────────────────────────────────────
def block_of(channel: int) -> tuple[int, int]:
    """Block (row, column) of channel c's 8 x 8 polyphase block in the 32 x 32 staging image (mosaic layout)."""
    return channel % 4, channel // 4


def hop_cycles(dy: int, dx: int, bits: int = 4) -> int:
    """The planner's cost of moving a ``bits``-plane value by (dy, dx) single NEWS hops (west: bits + 2)."""
    return abs(dy) * bits + abs(dx) * (bits + 2 if dx < 0 else bits)


@dataclass(frozen=True)
class Stop:
    dy: int
    dx: int
    tiles: tuple[int, ...]
    restart: bool = False       # start this leg again from the untouched bundle


@dataclass(frozen=True)
class StagePlan:
    anchor_y: int
    anchor_x: int
    stops: tuple[Stop, ...]
    cycles: int


def plan_stage(channel: int, tiles: Sequence[int]) -> StagePlan:
    """The cheapest valid walk that deposits channel ``channel``'s block of every tile (m1.hpp plan_stage)."""
    by, bx = block_of(channel)
    best: StagePlan | None = None

    def inside(y: int, x: int) -> bool:
        return 0 <= y and y + 8 <= layout.SIDE and 0 <= x and x + 8 <= layout.SIDE

    for ay in (0, 1):
        for ax in (0, 1):
            moves: dict[tuple[int, int], list[int]] = {}
            for t in tiles:
                (sy, sx), (ty, tx) = layout.staging_origin(t), layout.tile_origin(t)
                moves.setdefault((sy + 8 * by - (ty + 8 * ay), sx + 8 * bx - (tx + 8 * ax)), []).append(t)
            stops = [Stop(dy, dx, tuple(ts)) for (dy, dx), ts in sorted(moves.items())]
            n = len(stops)
            compaction = 30 + (52 if ax else 70)          # rows, then columns east (52) or west (70)
            for order in itertools.permutations(range(n)):
                for restart in range(0, 1 << n, 2):       # bit i: stop order[i] restarts (never the first)
                    y = x = 0
                    cost, ok = compaction, True
                    for i in range(n):
                        if not ok:
                            break
                        if restart >> i & 1:
                            y = x = 0
                        pending = []
                        for j in range(i, n):
                            if j != i and restart >> j & 1:
                                break
                            pending += stops[order[j]].tiles
                        s = stops[order[i]]
                        cost += hop_cycles(s.dy - y, s.dx - x) + 1

                        def all_inside() -> bool:
                            return all(inside(layout.tile_origin(t)[0] + 8 * ay + y,
                                              layout.tile_origin(t)[1] + 8 * ax + x) for t in pending)
                        while y != s.dy and ok:
                            y += 1 if s.dy > y else -1
                            ok = all_inside()
                        while x != s.dx and ok:
                            x += 1 if s.dx > x else -1
                            ok = all_inside()
                        cost += 6 * len(s.tiles)
                    if ok and (best is None or cost < best.cycles):
                        walk = tuple(Stop(stops[k].dy, stops[k].dx, stops[k].tiles, bool(restart >> i & 1))
                                     for i, k in enumerate(order))
                        best = StagePlan(ay, ax, walk, cost)
    if best is None:
        raise ValueError(f"no valid staging walk for channel {channel}")
    return best


def round_tiles() -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Tiles of the frames of round 0 (frames 0..6) and round 1 (frames 7..15), in frame order.

    Round 0 holds 7 frames, in the 7 tiles whose staging image is cheapest to move to R; round 1 all 9 tiles. The
    smaller round goes first because the array waits while the host packs round 0, and round 1 is packed and loaded
    while round 0 computes.
    """
    first = layout.FRAMES - layout.TILES
    cost = sorted((hop_cycles(layout.REGION_ORIGIN - layout.staging_origin(t)[0],
                              layout.REGION_ORIGIN - layout.staging_origin(t)[1]), t) for t in range(layout.TILES))
    return tuple(sorted(t for _, t in cost[:first])), tuple(range(layout.TILES))


# ── 4. shared triples of the recurrent convolutions ───────────────────────────────────────────────────────────────
def recurrent_inputs(weights: Sequence[int], conv: int) -> list[list[list[int]]]:
    """``inputs[q][negative]``: the sign planes the 5 x 5 window of phase q reads under weight +1 / -1."""
    w = recurrent_weights(weights, conv)
    state = (conv - 16) % 2                           # 16, 18 read x; 17, 19 read h
    inputs: list[list[list[int]]] = [[[], []] for _ in range(4)]
    for q in range(4):
        for ky in range(5):
            for kx in range(5):
                plane = layout.recurrent_sign_plane(state, (q & 1) + ky - 2, (q >> 1) + kx - 2)
                inputs[q][int(w[5 * ky + kx] < 0)].append(plane)
    return inputs


def shared_triples(inputs: list[list[list[int]]]) -> tuple[list[tuple[int, int, int]], list[list[list[int]]]]:
    """Greedily take the triple of planes in the most (phase, sign) sets, while one is in at least two.

    Removes each taken triple from the sets that contain it (in place) and returns the triples and, per set, the
    indices of the triples it uses.
    """
    triples: list[tuple[int, int, int]] = []
    used: list[list[list[int]]] = [[[], []] for _ in range(4)]
    while True:
        count: dict[tuple[int, int, int], int] = {}
        for per_phase in inputs:
            for planes in per_phase:
                for triple in itertools.combinations(sorted(planes), 3):
                    count[triple] = count.get(triple, 0) + 1
        top, best = 1, None
        for triple in sorted(count):
            if count[triple] > top:
                top, best = count[triple], triple
        if best is None:
            break
        triples.append(best)
        for q in range(4):
            for sign in range(2):
                planes = inputs[q][sign]
                if all(p in planes for p in best):
                    planes[:] = [p for p in planes if p not in best]
                    used[q][sign].append(len(triples) - 1)
    return triples, used


# ── 5. list scheduling ────────────────────────────────────────────────────────────────────────────────────────────
Span = tuple[int, int]        # planes [lo, hi)


@dataclass
class Unit:
    """One macro (with its prefix), what it reads and writes, and a callable that emits it."""

    emit: object
    reads: list[Span]
    writes: list[Span]


def _overlap(a: Sequence[Span], b: Sequence[Span]) -> bool:
    return any(x[0] < y[1] and y[0] < x[1] for x in a for y in b)


def schedule(units: Sequence[Unit]) -> tuple[list[Unit], int]:
    """Order ``units`` keeping every plane dependency (RAW, WAW, WAR), preferring the first ready unit that does not
    read what the previous one wrote. Returns the order and the number of back-to-back dependencies left."""
    n = len(units)
    deps = [[i for i in range(j) if _overlap(units[i].writes, units[j].reads)
             or _overlap(units[i].writes, units[j].writes) or _overlap(units[i].reads, units[j].writes)]
            for j in range(n)]
    done = [False] * n
    order: list[Unit] = []
    last, adjacent = -1, 0
    for _ in range(n):
        pick = fallback = -1
        for j in range(n):
            if done[j] or not all(done[d] for d in deps[j]):
                continue
            if fallback < 0:
                fallback = j
            if last < 0 or not _overlap(units[last].writes, units[j].reads):
                pick = j
                break
        if pick < 0:
            pick = fallback
            adjacent += 1
        done[pick] = True
        order.append(units[pick])
        last = pick
    return order, adjacent
