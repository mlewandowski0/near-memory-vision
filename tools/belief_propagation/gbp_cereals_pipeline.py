#!/usr/bin/env python3
"""The full 8 -> 48 -> 96 GBP depth-inpainting solve as one resident CEREALS program.

Sizes: the names below are those of the 48 x 48 array (8 x 8 patch grid, 48 x 48, 96 x 96). The builder is
size-generic: on the 60 x 60 Cereals v1 array (FabricConfig(patches_per_side=10)) the same code builds the
10 x 10 -> 60 x 60 -> 120 x 120 program with the same segment names (level8 = the patch grid, level48 = one node
per PE, level96 = four pixels per PE); a patch node still sums 12 x 12 pixels, so every register width and the
memory map below are unchanged. Used that way by software/gbp_dff/cereals/export.py.

Segments, run in order with FabricSimulator.run(start, end):

  restrict   96x96 measurements -> 48x48 (sum of the 4 pixels in each PE) -> 8x8 patch grid
             (masked NEWS shift-add toward each patch's NE corner, then BCAST.PATCH.NE)
  level8     one patch-grid iteration; each patch node is replicated in its 36 PEs and a
             neighbour patch's values arrive by one NEWS hop plus BCAST.PATCH from the edge corner
  t8_48      warm-start 48x48 messages from the patch grid
  level48    one 48x48 iteration (one pixel per PE, NEWS)
  t48_96     warm-start 96x96 messages from 48x48
  level96    one 96x96 iteration: four pixels per PE; a neighbour inside the PE is read directly,
             one outside comes over NEWS

Each level segment starts with its belief section (belief precision, information and mean), which
also serves as the read-out. Messages are updated in two phases (vertical pair, then horizontal
pair), so only half of the new messages need buffering while the result stays exactly synchronous.
The integer contract is gbp_fixed.run_pipeline; the runner compares every level's messages with it.

Fixed memory map (bit planes): 96x96 inputs and masks [0,26), patch-grid state [26,160), 48x48
state [160,284), 96x96 messages [284,572), scratch arena [572,999) and [1000,1024). Each segment
carves its scratch from regions that are dead while it runs. Board run (KV260, bit-exact):
research/paper/gaussian_bp_depth_2026-09-28/README.md.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field

import numpy as np

from cereals import ALUOps, FabricConfig, FabricSimulator, Kernel, KernelBuilder, PatchCorner, Program
import gbp_fixed as fx
from gbp_cereals import FROM, Ops

CORNER = {"N": PatchCorner.NW, "S": PatchCorner.SW, "W": PatchCorner.NW, "E": PatchCorner.NE}
PAIRS = (("N", "S"), ("W", "E"))
EB_TERM = 4 * fx.LF_UNITS * 31 * fx.Q          # largest message contribution to a belief's information


def nbits(x: int) -> int:
    return int(x).bit_length()


@dataclass(frozen=True)
class Widths:
    lu: int
    eu: int
    lb: int
    eb: int
    num2: int


def widths(lu_max: int, eu_max: int) -> Widths:
    lb_max, eb_max = lu_max + 4 * fx.LF_UNITS, eu_max + EB_TERM
    return Widths(nbits(lu_max), nbits(eu_max), nbits(lb_max), nbits(eb_max), nbits(2 * eb_max + lb_max))


W96 = widths(fx.OBS_LU + fx.PRIOR[0], fx.OBS_LU * 31 * fx.Q + fx.PRIOR[1])
W48 = widths(4 * fx.OBS_LU + fx.PRIOR[0], 4 * fx.OBS_LU * 31 * fx.Q + fx.PRIOR[1])
W8 = widths(144 * fx.OBS_LU + fx.PRIOR[0], 144 * fx.OBS_LU * 31 * fx.Q + fx.PRIOR[1])
LANES = [(a, bb) for a in (0, 1) for bb in (0, 1)]       # lane index 2a + b holds pixel (2py + a, 2px + b)


class Carver:
    """Bump allocator handing out views of dead memory regions."""

    def __init__(self, *regions):
        self.free = [[r, 0] for r in regions]

    def take(self, bits: int):
        for slot in self.free:
            reg, used = slot
            if reg.bits - used >= bits:
                slot[1] += bits
                return reg.view(used, bits)
        raise MemoryError(f"no dead region left with {bits} planes")


@dataclass
class Lane:
    lm: dict
    mm: dict
    lu: object = None          # explicit unary registers (coarse levels)
    eu: object = None
    obs: object = None         # lean unary (96x96): observed flag and depth label
    z: object = None


@dataclass
class Level:
    name: str
    w: Widths
    exchange: str              # "bcast" (patch grid), "news" (48x48), "lanes" (96x96)
    lanes: list
    mu_fixed: object = None    # fixed-address mean register for coarse levels (read by transfers)
    belief: list = field(default_factory=list)   # per lane (LB, EB, MU) registers carved for the level


class PipelineBuilder:
    ops_class = Ops            # width-safe macros; gbp_cereals_fast.py substitutes faster equivalents

    def __init__(self):
        self.b = KernelBuilder("gbp_pyramid_8_48_96", description="GBP depth inpainting, 8 -> 48 -> 96 hierarchy on the 48x48 array")
        b = self.b
        # Inputs: lane l holds depth z (5 planes) and the observed flag at 6l..6l+5; planes 24 and 25 are
        # the patch-local masks (column != 0, row != 5), loaded from bits 6 and 7 of lane 0's frame.
        self.IN = b.reg("IN", 26, address=0)
        self.P8 = b.reg("P8", W8.lu + W8.eu + 72 + 9, address=self.IN.stop)
        self.P48 = b.reg("P48", W48.lu + W48.eu + 72 + 9, address=self.P8.stop)
        self.P96 = b.reg("P96", 4 * 72, address=self.P48.stop)
        self.A = b.reg("ARENA", 999 - self.P96.stop, address=self.P96.stop)
        self.B = b.reg("ARENA_HIGH", 24, address=1000)
        self.segments: dict[str, tuple[int, int]] = {}
        self.inputs = [(self.IN.view(6 * l, 5, name=f"z{l}"), self.IN.view(6 * l + 5, 1, name=f"obs{l}")) for l in range(4)]
        self.masks = (self.IN.view(24, 1, name="not_col0"), self.IN.view(25, 1, name="not_row5"))

        def coarse_state(region, w, tag):
            lu, eu = region.view(0, w.lu, name=f"LU{tag}"), region.view(w.lu, w.eu, name=f"EU{tag}")
            base = w.lu + w.eu
            lm = {d: region.view(base + 18 * i, 9, name=f"LM{tag}_{d}") for i, d in enumerate(fx.DIRS)}
            mm = {d: region.view(base + 18 * i + 9, 9, name=f"MM{tag}_{d}") for i, d in enumerate(fx.DIRS)}
            mu = region.view(base + 72, 9, name=f"MU{tag}")
            return Lane(lm, mm, lu=lu, eu=eu), mu

        l8, mu8 = coarse_state(self.P8, W8, "8")
        l48, mu48 = coarse_state(self.P48, W48, "48")
        lanes96 = []
        for l in range(4):
            base = 72 * l
            lm = {d: self.P96.view(base + 18 * i, 9, name=f"LM96.{l}_{d}") for i, d in enumerate(fx.DIRS)}
            mm = {d: self.P96.view(base + 18 * i + 9, 9, name=f"MM96.{l}_{d}") for i, d in enumerate(fx.DIRS)}
            lanes96.append(Lane(lm, mm, obs=self.inputs[l][1], z=self.inputs[l][0]))
        self.level8 = Level("level8", W8, "bcast", [l8], mu_fixed=mu8)
        self.level48 = Level("level48", W48, "news", [l48], mu_fixed=mu48)
        self.level96 = Level("level96", W96, "lanes", lanes96)

    # ---------------------------------------------------------------- helpers
    def _segment(self, name, fn):
        start = len(self.b.program)
        fn()
        self.segments[name] = (start, len(self.b.program))

    def _const(self, reg, value):
        """Load a constant wider than the 10-bit immediate, 10 planes at a time."""
        for off in range(0, reg.bits, 10):
            n = min(10, reg.bits - off)
            self.b.movi(reg.view(off, n), (value >> off) & ((1 << n) - 1))

    def _lean_unary(self, ops, lane, lb, eb, const, prod, xz):
        """LB <- observed * 21333 + 1 and EB <- observed * 21333 * 16 * z + 248: measurement plus one prior."""
        b = self.b
        b.setp()
        ops.zero(lb)
        b.predicate_from(lane.obs).mov(lb.view(0, const.bits), const)
        b.setp().addi(lb, fx.PRIOR[0])
        ops.umul(prod, const, lane.z, xz, "measurement information 21333 * z")
        ops.zero(eb)
        b.predicate_from(lane.obs).mov(eb.view(4, prod.bits), prod)
        b.setp().addi(eb, fx.PRIOR[1])

    # ---------------------------------------------------------------- level iteration
    def _emit_level(self, level: Level, carve: Carver):
        b, w = self.b, level.w
        zt = carve.take(32)
        ops = self.ops_class(b, zt=zt)
        n_lanes = len(level.lanes)
        level.belief = []
        for l in range(n_lanes):
            lb, eb = carve.take(w.lb), carve.take(w.eb)
            mu = level.mu_fixed if level.mu_fixed is not None else carve.take(fx.MEAN_BITS)
            level.belief.append((lb, eb, mu))
        buf = {(l, d): (carve.take(9), carve.take(9)) for l in range(n_lanes) for d in fx.DIRS[:2]}
        clloc, celoc, cl, ce, mj = carve.take(w.lb), carve.take(w.eb), carve.take(w.lb), carve.take(w.eb), carve.take(9)
        flags = carve.take(len(fx.HUBER_STEPS))     # bit k-1: |MU - MJ| > 16 * 2^(k-1)
        a = carve.take(9)
        den, num, num2, den2 = carve.take(w.lb + 1), carve.take(w.lb + 8), carve.take(w.num2), carve.take(w.lb + 1)
        rem, dz, tt = carve.take(w.lb + 11), carve.take(w.lb + 3), carve.take(w.lb + 3)
        dd, t2, dabs, t3 = dz.view(0, 10), tt.view(0, 10), rem.view(0, 10), rem.view(10, 11)
        hmt, xz = num2.view(0, 18), tt.view(0, 10)
        const = carve.take(15) if level.exchange == "lanes" else None

        def fetch(dst, src, d):
            if level.exchange == "bcast":
                t = zt.view(0, src.bits)
                b.news(t, src, FROM[d])
                b.broadcast_patch(dst, t, corner=CORNER[d])
            else:
                b.news(dst, src, FROM[d])

        def belief():
            if const is not None:
                b.setp(); self._const(const, fx.OBS_LU)
            for l, lane in enumerate(level.lanes):
                lb, eb, mu = level.belief[l]
                b.setp(label=f"{level.name} lane {l}: belief")
                if lane.lu is not None:
                    ops.zext_mov(lb, lane.lu); ops.zext_mov(eb, lane.eu)
                else:
                    self._lean_unary(ops, lane, lb, eb, const, num.view(0, const.bits + 5), tt.view(0, const.bits + 1))
                for d in fx.DIRS:
                    ops.add_zext(lb, lane.lm[d])
                    ops.umul(hmt, lane.lm[d], lane.mm[d], xz, f"{level.name} HM")
                    ops.add_zext(eb, hmt)
                ops.udiv(mu, eb, lb, fx.MEAN_BITS, rem, dz, tt, f"{level.name} lane {l}: mean")

        def sender(l, d):
            if level.exchange != "lanes":
                return 0, True
            (ra, rb), (dy, dx) = LANES[l], fx.OFFSET[d]
            sa, sb = ra + dy, rb + dx
            return LANES.index((sa % 2, sb % 2)), not (0 <= sa <= 1 and 0 <= sb <= 1)

        def message(l, d, out_lm, out_mm):
            o = fx.OPP[d]
            s, external = sender(l, d)
            s_lane, (s_lb, s_eb, s_mu) = level.lanes[s], level.belief[s]
            r_mu = level.belief[l][2]
            tcl, tce = (clloc, celoc) if external else (cl, ce)
            b.setp(label=f"{level.name} lane {l} from {d}: sender cavity ({'external' if external else 'same PE'})")
            b.mov(tcl, s_lb); ops.sub_zext(tcl, s_lane.lm[o])
            ops.umul(hmt, s_lane.lm[o], s_lane.mm[o], xz, "sender HM")
            b.mov(tce, s_eb); ops.sub_zext(tce, hmt)
            if external:
                fetch(cl, clloc, d); fetch(ce, celoc, d); fetch(mj, s_mu, d)
                src_mu = mj
            else:
                src_mu = s_mu
            b.setp()
            ops.zext_mov(dd, r_mu); ops.zext_mov(t2, src_mu); b.sub(dd, t2); b.abs(dabs, dd)
            # |d| > 16 * 2^(k-1)  <=>  |d| >= 1 and (|d| - 1) has a set plane at 3+k or above (|d| <= 496).
            # t3 = |d| + 1023 in 11 bits: plane 10 is (|d| >= 1), planes 0..9 hold |d| - 1.
            ops.zext_mov(t3, dabs); b.addi(t3, 1023)
            b.movi(flags, 0)
            b.predicate_from(t3, bit=10)                # flags only where |d| >= 1
            b.mov(flags.view(4, 1), t3.view(8, 1))
            for k in range(4, 0, -1):                   # cumulative OR from plane 8 down to plane 4
                b.mov(flags.view(k - 1, 1), flags.view(k, 1))
                b.or_(flags.view(k - 1, 1), t3.view(3 + k, 1))
            b.setp().movi(a, fx.LF_UNITS)
            ops.zero(num); b.mov(num.view(8, w.lb), cl)
            for k in range(1, len(fx.HUBER_STEPS) + 1):
                b.predicate_from(flags, bit=k - 1)      # flags are nested, so the last one set wins
                b.movi(a, fx.LF_UNITS >> k)
                ops.zero(num); b.mov(num.view(8 - k, w.lb), cl)
            b.setp()
            ops.zext_mov(den, cl); ops.add_zext(den, a)
            ops.udiv(out_lm, num, den, fx.LM_QUOTIENT_BITS, rem, dz, tt, "LM")
            b.setp()
            ops.zero(num2); b.mov(num2.view(1, w.eb), ce); ops.add_zext(num2, cl)
            ops.zero(den2); b.mov(den2.view(1, w.lb), cl)
            ops.udiv(out_mm, num2, den2, fx.MEAN_BITS, rem, dz, tt, "MM")

        def messages():
            for pair in PAIRS:
                for l in range(n_lanes):
                    for i, d in enumerate(pair):
                        message(l, d, *buf[(l, fx.DIRS[i])])
                b.setp(label=f"{level.name}: commit {pair}")
                for l in range(n_lanes):
                    for i, d in enumerate(pair):
                        n_lm, n_mm = buf[(l, fx.DIRS[i])]
                        b.mov(level.lanes[l].lm[d], n_lm); b.mov(level.lanes[l].mm[d], n_mm)

        self._segment(level.name + ".belief", belief)
        self._segment(level.name + ".messages", messages)

    # ---------------------------------------------------------------- restriction and transfers
    def _emit_restrict(self):
        b = self.b
        carve = Carver(self.A, self.B)
        ops = self.ops_class(b, zt=carve.take(32))
        l8, l48 = self.level8.lanes[0], self.level48.lanes[0]
        const, lb, eb = carve.take(15), carve.take(W96.lb), carve.take(W96.eb)
        prod, xz = carve.take(20), carve.take(16)
        notcol0, notrow5 = self.masks
        acc, tmp, acc2, rows, v = (carve.take(32) for _ in range(5))

        def patch_sum(dst, src, prior):
            """dst = prior + sum of (src - prior) over each 6x6 patch, replicated to the patch (dst.bits <= 32)."""
            wd = dst.bits
            av, tv, a2, rv, vv = acc.view(0, wd), tmp.view(0, wd), acc2.view(0, wd), rows.view(0, wd), v.view(0, wd)
            b.setp(label=f"patch sum into {dst.name}")
            ops.zext_mov(vv, src); b.subi(vv, prior); b.mov(av, vv)
            for _ in range(5):                     # running row sums toward each patch's east column
                b.setp().news(tv, av, FROM["W"])
                b.mov(a2, vv).predicate_from(notcol0).add(a2, tv)
                b.setp().mov(av, a2)
            b.setp().mov(rv, av).mov(a2, av)
            for _ in range(5):                     # running column sums toward row 0
                b.setp().news(tv, a2, FROM["S"])
                b.mov(av, rv).predicate_from(notrow5).add(av, tv)
                b.setp().mov(a2, av)
            b.setp().broadcast_patch(dst, a2, corner=PatchCorner.NE)
            b.addi(dst, prior)

        def body():
            # The patch-local masks arrive with lane 0's frame (bits 6 and 7). Predicate-from-immediates
            # would avoid that input, but the C++ host simulator does not execute it.
            b.setp(label="48x48 measurements: sum of the 4 pixels in each PE")
            self._const(const, fx.OBS_LU)
            ops.zero(l48.lu); ops.zero(l48.eu)
            for lane in self.level96.lanes:
                self._lean_unary(ops, lane, lb, eb, const, prod, xz)
                ops.add_zext(l48.lu, lb); ops.add_zext(l48.eu, eb)
            b.subi(l48.lu, 3 * fx.PRIOR[0]).subi(l48.eu, 3 * fx.PRIOR[1])   # four lane priors -> one
            patch_sum(l8.lu, l48.lu, fx.PRIOR[0])
            patch_sum(l8.eu, l48.eu, fx.PRIOR[1])
            b.setp(label="patch-grid messages start at zero")
            for d in fx.DIRS:
                b.movi(l8.lm[d], 0); b.movi(l8.mm[d], 0)

        self._segment("restrict", body)

    def _emit_io(self):
        """load{l}: LDG one lane's frame (z bits 0-4, observed bit 5; lane 0 also the masks in bits 6-7).
        store{l}: STG one lane's belief mean as labels * 8 (MU >> 1), after level96.belief has run."""
        b = self.b
        for l in range(4):
            def load(l=l):
                b.setp(label=f"load lane {l}")
                for bit in range(6):
                    b.program.ldg(self.IN.bit(6 * l + bit), bit_index=bit)
                if l == 0:
                    b.program.ldg(self.masks[0].bit(0), bit_index=6)
                    b.program.ldg(self.masks[1].bit(0), bit_index=7)
            self._segment(f"load{l}", load)
        for l in range(4):
            def store(l=l):
                b.setp(label=f"store lane {l}")
                b.store_u8(self.level96.belief[l][2].view(1, 8))
            self._segment(f"store{l}", store)

    def _emit_t8_48(self):
        b, l8, l48 = self.b, self.level8.lanes[0], self.level48.lanes[0]

        def body():
            b.setp(label="warm-start 48x48 from the patch grid")
            for d in fx.DIRS:
                b.mov(l48.lm[d], l8.lm[d])
                b.news(l48.mm[d], self.level8.mu_fixed, FROM[d])
        self._segment("t8_48", body)

    def _emit_t48_96(self):
        b, l48 = self.b, self.level48.lanes[0]

        def body():
            b.setp(label="warm-start 96x96 from 48x48")
            for l, (ra, rb) in enumerate(LANES):
                lane = self.level96.lanes[l]
                for d in fx.DIRS:
                    dy, dx = fx.OFFSET[d]
                    b.mov(lane.lm[d], l48.lm[d])
                    if 0 <= ra + dy <= 1 and 0 <= rb + dx <= 1:
                        b.mov(lane.mm[d], self.level48.mu_fixed)
                    else:
                        b.news(lane.mm[d], self.level48.mu_fixed, FROM[d])
        self._segment("t48_96", body)

    def build(self):
        self._emit_restrict()
        # P48 already holds the 48x48 measurements written by restrict, so the patch grid may not use it.
        self._emit_level(self.level8, Carver(self.P96, self.A, self.B))
        self._emit_t8_48()
        self._emit_level(self.level48, Carver(self.P96, self.A, self.B))
        self._emit_t48_96()
        self._emit_level(self.level96, Carver(self.P8, self.P48, self.A, self.B))
        self._emit_io()
        return self.b.build()


def pack_frames(obs: np.ndarray, z: np.ndarray) -> list[np.ndarray]:
    """Four input frames, one per lane: byte = z | observed << 5, and lane 0 carries the patch masks."""
    n = obs.shape[0] // 2
    yy, xx = np.indices((n, n))
    frames = []
    for l, (a, bb) in enumerate(LANES):
        f = (z[a::2, bb::2].astype(np.uint8) & 31) | (obs[a::2, bb::2].astype(np.uint8) << 5)
        if l == 0:
            f |= ((xx % 6 != 0).astype(np.uint8) << 6) | ((yy % 6 != 5).astype(np.uint8) << 7)
        frames.append(f.astype(np.uint8))
    return frames


def expected_output_frames(mu96: np.ndarray) -> list[np.ndarray]:
    """What the store segments return: each lane's belief mean as labels * 8 (MU >> 1)."""
    return [((mu96[a::2, bb::2] >> 1) & 0xFF).astype(np.uint8) for a, bb in LANES]


def segment_kernel(kernel, segments, names, label):
    """A Kernel holding only the given consecutive segments, for per-segment timing."""
    start, end = segments[names[0]][0], segments[names[-1]][1]
    return Kernel(label, Program(kernel.program.instructions[start:end]), kernel.registers)


def run(obs, z, iters=(20, 40, 5), config=None, check=True, verbose=True, build=None, input_stage=None):
    """Run the resident program in the functional simulator, in lockstep with the integer reference.

    ``build`` (optional) returns ``(PipelineBuilder, Kernel)`` for a program that extends this one;
    ``input_stage(fabric, pb, report)`` (optional) replaces the four LOAD segments: it must leave
    the IN planes as LOAD would for (obs, z) and return its command cycles, which then replace the
    LOAD cycles in the total. Used by focus_cereals.py (raw focal stack in place of measurements).
    """
    config = config or FabricConfig.release_20260930()
    pb, kernel = build() if build is not None else (lambda p: (p, p.build()))(PipelineBuilder())
    seg = pb.segments
    f = FabricSimulator(config, trace=False)
    f.load(kernel)
    report = {"mismatches": {}}

    def go(name):
        f.run(start=seg[name][0], end=seg[name][1])

    if input_stage is None:
        for l, frame in enumerate(pack_frames(obs, z)):     # input path: one DMA frame and one LDG segment per lane
            f.load_input(frame)
            go(f"load{l}")
    else:
        input_cycles = input_stage(f, pb, report)

    # integer reference, stepped in lockstep
    lu96, eu96 = fx.unary_96(obs, z)
    lu48, eu48 = fx.restrict(lu96, eu96, 2)
    lu8, eu8 = fx.restrict(lu48, eu48, 6)
    g8, g48, g96 = fx.FixedGBP(lu8, eu8), fx.FixedGBP(lu48, eu48), fx.FixedGBP(lu96, eu96)

    def compare(tag, pairs):
        bad = sum(int(np.count_nonzero(f.read(reg) != want)) for reg, want in pairs)
        report["mismatches"][tag] = bad
        if verbose:
            print(f"{tag}: {'exact match' if bad == 0 else f'{bad} values differ'}")

    go("restrict")
    n = config.grid_side
    yy, xx = np.indices((n, n))
    compare("masks", [(pb.masks[0], (xx % 6 != 0).astype(int)), (pb.masks[1], (yy % 6 != 5).astype(int))])
    l8, l48 = pb.level8.lanes[0], pb.level48.lanes[0]
    compare("restriction", [(l48.lu, lu48), (l48.eu, eu48), (l8.lu, fx.up(lu8, 6)), (l8.eu, fx.up(eu8, 6))])
    for _ in range(iters[0]):
        go("level8.belief"); go("level8.messages"); g8.iterate()
    compare("patch grid", [(l8.lm[d], fx.up(g8.lm[d], 6)) for d in fx.DIRS] + [(l8.mm[d], fx.up(g8.mm[d], 6)) for d in fx.DIRS])
    go("level8.belief"); go("t8_48"); fx.warm_start(g48, g8, 6)
    for _ in range(iters[1]):
        go("level48.belief"); go("level48.messages"); g48.iterate()
    compare("48x48", [(l48.lm[d], g48.lm[d]) for d in fx.DIRS] + [(l48.mm[d], g48.mm[d]) for d in fx.DIRS])
    go("level48.belief"); go("t48_96"); fx.warm_start(g96, g48, 2)
    for _ in range(iters[2]):
        go("level96.belief"); go("level96.messages"); g96.iterate()
    go("level96.belief")
    pairs, mu = [], np.zeros((2 * n, 2 * n), dtype=np.int64)
    for l, (a, bb) in enumerate(LANES):
        lane = pb.level96.lanes[l]
        for d in fx.DIRS:
            pairs += [(lane.lm[d], g96.lm[d][a::2, bb::2]), (lane.mm[d], g96.mm[d][a::2, bb::2])]
        mu[a::2, bb::2] = f.read(pb.level96.belief[l][2])
    compare("96x96", pairs)
    mu_ref = g96.belief()[3]
    report["mismatches"]["readout"] = int(np.count_nonzero(mu != mu_ref))
    bad_out = 0                                          # output path: one STG segment and one capture per lane
    for l, want in enumerate(expected_output_frames(mu_ref)):
        go(f"store{l}")
        bad_out += int(np.count_nonzero(f.read_output() != want))
    report["mismatches"]["output frames"] = bad_out
    if verbose:
        print(f"output frames: {'exact match' if bad_out == 0 else f'{bad_out} bytes differ'}")

    cfg = config
    cyc = {}
    for l in range(4):
        cyc[f"load{l}"] = segment_kernel(kernel, seg, [f"load{l}"], "load").timing(cfg).command_cycles
        cyc[f"store{l}"] = segment_kernel(kernel, seg, [f"store{l}"], "store").timing(cfg).command_cycles
    for label, names in (("restrict", ["restrict"]), ("level8 iteration", ["level8.belief", "level8.messages"]),
                         ("t8_48 (incl. level8 read-out)", ["level8.belief"]), ("level48 iteration", ["level48.belief", "level48.messages"]),
                         ("level96 iteration", ["level96.belief", "level96.messages"]), ("level96 read-out", ["level96.belief"])):
        cyc[label] = segment_kernel(kernel, seg, names, label).timing(cfg).command_cycles
    cyc["t8_48 (incl. level8 read-out)"] += segment_kernel(kernel, seg, ["t8_48"], "t").timing(cfg).command_cycles
    cyc["t48_96 (incl. level48 read-out)"] = (segment_kernel(kernel, seg, ["level48.belief"], "b").timing(cfg).command_cycles
                                              + segment_kernel(kernel, seg, ["t48_96"], "t").timing(cfg).command_cycles)
    total = (cyc["restrict"] + iters[0] * cyc["level8 iteration"] + cyc["t8_48 (incl. level8 read-out)"]
             + iters[1] * cyc["level48 iteration"] + cyc["t48_96 (incl. level48 read-out)"]
             + iters[2] * cyc["level96 iteration"] + cyc["level96 read-out"])
    total += sum(cyc[f"store{l}"] for l in range(4))
    total += sum(cyc[f"load{l}"] for l in range(4)) if input_stage is None else input_cycles
    report.update({
        "instructions": len(kernel.program),
        "total_includes": "array command cycles for load, solve and store segments; excludes DMA transfers and host launch overhead",
        "segment_instructions": {k: v[1] - v[0] for k, v in seg.items()},
        "cycles": cyc, "iterations": list(iters), "total_cycles": total,
        "total_milliseconds": total / cfg.clock_hz * 1e3,
        "memory_high_water": max(r.stop for r in kernel.registers.values()),
    })
    return report, mu, mu_ref


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="nyuv2_v2_96 .npz (96x96 sparse measurements)")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    import gbp_grid_models as gm
    c = np.load(args.case)
    obs, z, truth = c["focus_valid"].astype(bool), c["focus_measurement"].astype(np.int64), c["truth"].astype(float)
    report, mu, mu_ref = run(obs, z)
    report["case"] = args.case
    report["mae_labels"] = float(np.mean(np.abs(gm.to_labels(mu / fx.Q) - truth)))
    print(json.dumps(report, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=1)
    return 0 if all(v == 0 for v in report["mismatches"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
