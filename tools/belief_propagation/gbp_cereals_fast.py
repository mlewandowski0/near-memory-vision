#!/usr/bin/env python3
"""A faster GBP 8 -> 48 -> 96 program with the same output: stage-gated rewrites of
gbp_cereals_pipeline.PipelineBuilder.

Every stage keeps the integer contract (gbp_fixed.run_pipeline), the persistent memory map
(IN/P8/P48/P96), the segment names and the launch structure of the deployed program. The native
runner, the exporter and the focus stage therefore use it unchanged, and gbp_cereals_pipeline.run()
checks every level's messages and every output byte (9,216 at 96 x 96, 14,400 at 120 x 120) against
the reference. Stages are cumulative (FastPipelineBuilder(stage="S5") includes S1..S5); S11 is the
program of the 60 x 60 Cereals v1 port (software/gbp_dff/cereals), built with 10 x 10 patches:

  S1  zero-extension writes only the planes above the source (no full zero, then overwrite)
  S2  in-place restoring division: per quotient bit SUB, NOT (quotient bit), MOVP, predicated ADD
      to restore, in place of the copy of D - 1 and the subtract-from per bit
  S3  operands built in place: zero-padded scratch so most ADD/SUB need no zero-extended copy;
      the divisor is read where it sits; A * CL goes straight into the dividend by nested
      predicated moves; MM = floor((CE + (CL >> 1)) / CL), equal to floor((2CE + CL) / 2CL);
      CE arrives by NEWS directly in the dividend
  S4  HM = LM * MM with LM (<= 255) as the 9-plane multiplicand, no zero-extended copy
  S5  keep each HM from the belief for the sender cavity (levels 8 and 48; 72 more planes)
  S6  the restore ADD spans nd + 1 planes, so each step's sign plane survives as the inverted
      quotient bit, and one NOT at the end writes all quotient bits
  S7  patch grid: each patch node is replicated in its 36 PEs, so the four corners compute the four
      incoming messages at once (corner = receiver role); BCAST.PATCH returns them to the patch
  S8  the Huber weight A = 256 >> k as a one-hot plane set, so D = CL + A is one ADD
  S9  non-restoring division: one DIVSTEP per quotient bit (io-boost ISA)
  S10 XOP prefix (io-boost ISA): sources read zero- or sign-extended and three-address writes, so
      the zero-extended copies (LM, HM, MJ), the copy-then-subtract cavities, the zero-padding
      planes behind them and the copy before D = CL + A disappear; HM's first partial product is
      one AND with MM's plane 0 sign-extended; the 96x96 unary terms are three-address selects
  S11 A * CL = CL << (8 - k) by three predicated three-address shifts (by 1, 2, 4 for the bits of k)
      in place of the copy and five nested 18-plane MOVs; messages write MM and the pair's second
      direction straight into their registers (only the first direction's LM is buffered), and the
      planes that frees at 96x96 keep all 16 HM terms from the belief

What the rewrites rely on (each is a property of the contract, not of the input):
- LM <= 255 (gbp_fixed.LM_QUOTIENT_BITS = 8), so HM = LM * MM fits 18 planes and the 9-plane
  shift-add never carries past plane 17;
- the quotient-fits guard of every division (R0 < D * 2^q_bits), as in the deployed kernel;
- D == 0 only where the dividend is 0 too (outside the grid, where NEWS shifts in zeros), which the
  sign-plane quotient (S6) needs; D == 0 still gives all quotient bits set, as gbp_fixed does;
- (S10) HM = LM * MM <= 255 * 511 < 2^17, so HM needs 17 planes;
- (S11) k = (number of Huber flags set) <= 5 = b0 + 2 b1 + 4 b2; a message reads the old LM of the
  opposite direction only, and no MM once every HM term is kept from the belief.

Board evidence and stage costs: results/gbp_fabric/PROGRESS.md. Functional and timing check:

    PYTHONPATH=simulation:tools/belief_propagation python tools/belief_propagation/gbp_cereals_fast.py \\
        --case build/gbp-vs-discrete/nyuv2_v2_96/test/nyu0195.npz --stage S8 S9 S10

--xop-breakdown instead runs S9, then S10 with the XOP_PARTS rewrites added one at a time, then the
two S11 rewrites added to S10 one at a time and each alone (cycles saved per rewrite). The S10 program on the RTL: tests/rtl/test_gbp_xop.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import json

import numpy as np

from cereals import ALUOps, FabricConfig, PatchCorner
import gbp_cereals_pipeline as gp
import gbp_fixed as fx
from gbp_cereals import FROM, Ops

# The flags each stage adds; stage S<i> has the flags of the first i steps.
STEPS = (("zext",), ("div",), ("operands",), ("lm9",), ("hmreuse",), ("signplane",), ("corners",), ("onehot",),
         ("divstep",), ("xop",), ("aclshift", "direct"))
FLAGS = tuple(flag for step in STEPS for flag in step)
STAGES = {f"S{i}": frozenset(flag for step in STEPS[:i] for flag in step) for i in range(len(STEPS) + 1)}
STAGE_NAMES = {
    "S0": "deployed", "S1": "zero-extension writes only the upper planes", "S2": "in-place restoring division",
    "S3": "division operands built in place", "S4": "LM as the 9-plane multiplicand",
    "S5": "HM reused from the belief (levels 8, 48)", "S6": "quotient from the surviving sign planes",
    "S7": "patch grid: four corners in parallel", "S8": "one-hot Huber weight",
    "S9": "non-restoring division with DIVSTEP (io-boost ISA)",
    "S10": "XOP: extended sources, three-address writes (io-boost ISA)",
    "S11": "A * CL by three shifts; direct message writes",
}
HM_BITS_XOP = 17                         # LM * MM <= 255 * 511 < 2^17
# The S10 rewrites, in the order --xop-breakdown adds them cumulatively (S10 applies all of them):
XOP_PARTS = {
    "restrict": "Ops macros (restriction, 96x96 unary product): add_zext / umul extend through XOP",
    "unary": "96x96 unary terms: three-address selects from constants, AND-first multiply",
    "hmand": "HM's first partial product: LM AND MM[0] sign-extended (no zeroing, no MOVP)",
    "sums": "belief LB / EB: three-address first term, zero-extended LM / HM terms",
    "cavity": "sender cavity CL / CE: three-address SUB; 17-plane HM, no LM / HM pads",
    "mudiff": "MJ - MU in one three-address SUB from a 10-plane MJ",
    "onehot": "one-hot H by a three-address XOR; D = CL + A without the full copy",
    "hmkeep": "96x96: HM terms kept from the belief in the planes XOP freed",
}


def zero(b, r):
    for off in range(0, r.bits, 32):
        b.movi(r.view(off, min(32, r.bits - off)), 0)


def zext_mov(b, dst, src):
    """dst <- src zero-extended, writing each plane once."""
    if dst.bits > src.bits:
        zero(b, dst.view(src.bits, dst.bits - src.bits))
    b.mov(dst.view(0, src.bits), src)


def umul_xop(b, p, x, y):
    """p = x * y by shift-add with XOP (S10); predicate all ones on entry and on exit. The first
    partial product is x AND y[0], with y's plane 0 sign-extended across x's planes (no zeroing of
    p's low planes, no predicate); later ones add x zero-extended by one plane (no widened copy)."""
    assert p.bits == x.bits + y.bits
    b.op_ext(ALUOps.AND, x, y.view(0, 1), signed=True, into=p.view(0, x.bits))
    zero(b, p.view(x.bits, y.bits))
    for bit in range(1, y.bits):
        b.predicate_from(y, bit=bit)
        b.op_ext(ALUOps.ADD, p.view(bit, x.bits + 1), x)
    b.setp()


def udiv_inplace(b, q, r, d, nd, q_bits, signplane=False, divstep=False):
    """q[0:q_bits] = floor(R0 / D). r holds R0 in nd + q_bits + 1 planes (R0 < D * 2^q_bits, so the
    top plane is zero); d is a read-only view of nd + 2 planes (D < 2^nd, top two planes zero).
    D == 0 gives all quotient bits set, as gbp_fixed.restoring_div. r ends holding the remainder
    (restoring) or a signed partial remainder (divstep; no caller reads it).

    With divstep, each quotient bit is one DIVSTEP on r[k : k + nd + 2]: the window's sign (its top
    plane, the previous step's result shifted by the addressing) selects R + D or R - D, so the
    partial remainder stays in (-D, D) and fits nd + 2 signed planes. The sign left in plane
    k + nd + 1 is the inverted quotient bit, as in the restoring sign-plane form."""
    assert d.bits == nd + 2 and r.bits >= nd + q_bits + 1
    if divstep:
        b.setp()
        for k in range(q_bits - 1, -1, -1):
            b.divstep(r.view(k, nd + 2), d)
        b.not_(q.view(0, q_bits), r.view(nd + 1, q_bits))
        return
    for k in range(q_bits - 1, -1, -1):
        b.setp()
        b.sub(r.view(k, nd + 2), d)                           # (R >> k) - D
        if signplane:
            # Restoring nd + 1 planes leaves plane k + nd + 1 (never touched again) holding the borrow.
            b.predicate_from(r, bit=k + nd + 1)
            b.add(r.view(k, nd + 1), d.view(0, nd + 1))
        else:
            b.not_(q.view(k, 1), r.view(k + nd + 1, 1))       # quotient bit = no borrow
            b.predicate_from(r, bit=k + nd + 1)               # borrow: restore
            b.add(r.view(k, nd + 2), d)
    b.setp()
    if signplane:
        b.not_(q.view(0, q_bits), r.view(nd + 1, q_bits))


class ZextOps(Ops):
    """S1: zero-extension writes only the planes above the source."""

    def zext_mov(self, dst, src):
        zext_mov(self.b, dst, src)


class InplaceDivOps(ZextOps):
    """S2: in-place restoring division inside the deployed operand structure: the dividend is
    zero-extended into the remainder, the divisor into dz (read only), quotient bits written directly."""

    def udiv(self, q, num, den, q_bits, rem, dz, tt, label):
        b, nd = self.b, den.bits
        r, dzv = rem.view(0, nd + q_bits + 1), dz.view(0, nd + 2)
        b.setp(label=f"{label}: in-place restoring division, {q_bits} quotient bits")
        self.zext_mov(r, num)
        self.zext_mov(dzv, den)
        if q.bits > q_bits:
            self.zero(q.view(q_bits, q.bits - q_bits))
        udiv_inplace(b, q, r, dzv, nd, q_bits)


class XopOps(InplaceDivOps):
    """S10: the widening copies of add_zext / sub_zext / umul become XOP source widths (the restriction,
    and the 96x96 unary product while the "unary" part is off)."""

    def add_zext(self, dst, src):
        self.b.op_ext(ALUOps.ADD, dst, src)

    def sub_zext(self, dst, src):
        self.b.op_ext(ALUOps.SUB, dst, src)

    def umul(self, p, x, y, xz, label):
        self.b.setp(label=f"{label}: shift-add multiply (XOP)")
        umul_xop(self.b, p, x, y)


class FastPipelineBuilder(gp.PipelineBuilder):
    def __init__(self, stage: str = "S8", xop_parts=None, flags=None):
        """xop_parts (stages with "xop"): a subset of XOP_PARTS to apply, for the per-rewrite breakdown;
        None applies all of them. flags (breakdowns): a flag set used in place of the stage's."""
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}; expected one of {', '.join(STAGES)}")
        super().__init__()
        self.stage, self.flags = stage, STAGES[stage] if flags is None else frozenset(flags)
        if not self.flags <= set(FLAGS):
            raise ValueError(f"unknown flags {sorted(self.flags - set(FLAGS))}")
        parts = frozenset(XOP_PARTS if xop_parts is None else xop_parts)
        if not parts <= set(XOP_PARTS):
            raise ValueError(f"unknown XOP parts {sorted(parts - set(XOP_PARTS))}")
        self.xop_parts = parts if "xop" in self.flags else frozenset()
        if "restrict" in self.xop_parts:
            self.ops_class = XopOps
        elif "div" in self.flags:
            self.ops_class = InplaceDivOps
        elif "zext" in self.flags:
            self.ops_class = ZextOps
        self.memory = {}                 # per level: (region, planes, planes carved), for the report

    def _lean_unary_xop(self, lane, lb, eb, const, k1, k2, prod):
        """S10 form of _lean_unary: LB <- observed ? 21333 + 1 : 1 and EB <- observed ? 21333 * 16 * z
        + 248 : 248 as XOP three-address selects from constant registers k1 = PRIOR_LU and
        k2 = PRIOR_EU >> 4 (predicated-off PEs write the constant), no zeroing and no ADDI."""
        b = self.b
        lo = fx.PRIOR[1] & 15
        assert k1.bits == lb.bits and k2.bits == eb.bits - 4 >= prod.bits and fx.PRIOR[1] >> 4 < 1 << 10
        b.setp(label="measurement information 21333 * z: shift-add multiply (XOP)")
        umul_xop(b, prod, const, lane.z)
        b.predicate_from(lane.obs)
        b.op_ext(ALUOps.ADD, k1, const, into=lb)
        b.op_ext(ALUOps.ADD, k2, prod, into=eb.view(4, eb.bits - 4))
        b.setp()
        b.movi(eb.view(0, 4), lo)

    def _emit_level(self, level, carve):
        F = self.flags
        if "operands" not in F:
            return super()._emit_level(level, carve)
        b, w = self.b, level.w
        n_lanes = len(level.lanes)
        lb_n, eb_n = w.lb, w.eb
        signplane = "signplane" in F
        hm_reuse = "hmreuse" in F and level.exchange != "lanes"
        corners = "corners" in F and level.exchange == "bcast"
        onehot = "onehot" in F

        divstep = "divstep" in F
        X = self.xop_parts
        xop = "xop" in F
        if xop:
            assert "lm9" in F and onehot, "the XOP rewrites build on the LM-9 multiplicand and the one-hot weight"
        x_unary, x_hmand, x_sums, x_cavity, x_mudiff, x_onehot, x_hmkeep = (
            part in X for part in ("unary", "hmand", "sums", "cavity", "mudiff", "onehot", "hmkeep"))
        narrow = x_sums and x_cavity                      # every LM / HM reader extends through XOP
        aclshift = "aclshift" in F
        direct = "direct" in F and not corners            # the patch grid commits by BCAST.PATCH already
        if aclshift or direct:
            assert xop and X == frozenset(XOP_PARTS), "S11 builds on the complete S10 program"
        hm_bits = HM_BITS_XOP if xop else 18              # significant HM planes
        hm_reg = HM_BITS_XOP if narrow else eb_n          # HM register: no zero pads when read through XOP

        def divide(q, r, d, nd, q_bits):
            udiv_inplace(b, q, r, d, nd, q_bits, signplane, divstep)

        # ---------------------------------------------------------------- scratch
        pads = []                                         # views zeroed at every belief start
        level.belief, lbpad, mu10 = [], [], []
        for l in range(n_lanes):
            lbp = carve.take(lb_n + 2)                    # LB, then 2 zero planes (divisor of MU)
            pads.append(lbp.view(lb_n, 2))
            eb = carve.take(eb_n)
            if level.mu_fixed is not None:
                mu, mup = level.mu_fixed, None
            elif x_mudiff:
                mup = carve.take(fx.MEAN_BITS + 1)        # MU, then a zero plane: a sender's MJ read 10 wide
                pads.append(mup.view(fx.MEAN_BITS, 1))
                mu = mup.view(0, fx.MEAN_BITS)
            else:
                mu, mup = carve.take(fx.MEAN_BITS), None
            level.belief.append((lbp.view(0, lb_n), eb, mu))
            lbpad.append(lbp)
            mu10.append(mup)
        if direct:
            # Only the first direction of a pair is buffered, and only its LM (MM is read by no message
            # once every HM term is kept); mm_buf is added below if some 96x96 HM must be recomputed.
            lm_buf, mm_buf = [carve.take(9) for _ in range(n_lanes)], None
        else:
            buf = {(l, d): (carve.take(9), carve.take(9)) for l in range(n_lanes) for d in fx.DIRS[:2]}
        clloc, celoc = carve.take(lb_n), carve.take(eb_n)
        if aclshift:
            clpz = carve.take(lb_n + 11)                  # a zero plane, CL, then 10 zero planes
            pads.append(clpz.view(0, 1))
            clp = clpz.view(1, lb_n + 10)
        else:
            clp = carve.take(lb_n + 10)                   # CL, then 10 zero planes
        pads.append(clp.view(lb_n, 10))
        if not narrow:
            zl = carve.take(lb_n)                         # LM zero-extended to lb (planes 9.. zero)
            pads.append(zl.view(9, lb_n - 9))
        elif corners:
            zl = carve.take(9)                            # the corner role's LM, read zero-extended
        if hm_reuse:
            hms = {(l, d): carve.take(hm_reg) for l in range(n_lanes) for d in fx.DIRS}
            if not narrow:
                for h in hms.values():
                    pads.append(h.view(hm_bits, eb_n - hm_bits))
        elif direct:
            hmt = None                                    # only if some HM term does not fit (below)
        else:
            hmt = carve.take(hm_reg)
            if not narrow:
                pads.append(hmt.view(hm_bits, eb_n - hm_bits))
        if corners:
            assert hm_reuse, "the corner-parallel patch grid selects reused HM registers"
            hsel = carve.take(hm_reg)
            if not narrow:
                pads.append(hsel.view(hm_bits, eb_n - hm_bits))
        if onehot:
            U, H = carve.take(6), carve.take(6 if x_onehot else lb_n)
            if not x_onehot:
                pads.append(H.view(6, lb_n - 6))
        mj_wide = aclshift and level.exchange == "lanes"  # MJ fetched with the sender's zero plane 9
        if x_mudiff and aclshift:
            # The A * CL shifts run in a frame where R0 = CL << (8 - k) sits at plane 8 - k: accb holds
            # frame planes [5, lb + 10) (written [7, lb + 8)), accc frame planes [0, lb + 14) (written
            # [5, lb + 8)); the planes outside the written windows stay zero. DD lives in accb's window,
            # T3 (and at 96x96 MJ) in accc's: all are dead before the shifts write them.
            accb = carve.take(lb_n + 5)
            accc = carve.take(lb_n + 14)
            pads += [accb.view(0, 2), accb.view(lb_n + 3, 2), accc.view(0, 5), accc.view(lb_n + 8, 6)]
            dd, t3 = accb.view(2, 10), accc.view(5, 11)
            if mj_wide:
                mjp = accc.view(5, 10)
            else:
                mjp = carve.take(10)                      # MJ, then a zero plane: MJ - MU in 10 planes
                pads.append(mjp.view(9, 1))
            mj = mjp.view(0, 9)
        elif x_mudiff:
            mjp = carve.take(10)                          # MJ, then a zero plane: MJ - MU in 10 planes
            pads.append(mjp.view(9, 1))
            mj = mjp.view(0, 9)
            dd, t3 = carve.take(10), carve.take(11)
        else:
            mj = carve.take(9)
            dd, t2, t3 = carve.take(10), carve.take(10), carve.take(11)
            pads.append(t2.view(9, 1))
        if not xop:
            flags = carve.take(len(fx.HUBER_STEPS))
        rlm = carve.take(lb_n + 10)                       # LM division: nd = lb + 1, 8 quotient bits
        rmm = carve.take(lb_n + 10)                       # MM and MU divisions: nd = lb, 9 quotient bits
        # With the shifts, D is written after the last shift has read accc, into accc's window.
        dz = accc.view(5, lb_n + 3) if aclshift else carve.take(lb_n + 3)
        ft = carve.take(eb_n) if level.exchange == "bcast" else None
        if level.exchange == "lanes" and x_unary:
            # The lean unary terms are belief-only, so they live in message-only scratch: OBS_LU in D,
            # 21333 * z in the LM dividend, PRIOR_LU in CLloc and PRIOR_EU >> 4 in CEloc.
            const, prod = dz.view(0, 15), rlm.view(0, 20)
            k1, k2 = clloc, celoc.view(0, eb_n - 4)
        elif level.exchange == "lanes":
            const = carve.take(15)
            prod, xz = carve.take(20), carve.take(16)
            uops = self.ops_class(b, zt=carve.take(32))
        else:
            const = None
        hm_keep = {}                                      # 96x96 HM registers kept from the belief
        keys = [(l, d) for l in range(n_lanes) for d in fx.DIRS]
        if level.exchange == "lanes" and direct:
            # All 16 terms if they fit; otherwise HMT and an MM buffer (a recomputed HM reads MM), then
            # as many terms as fit.
            mark = [slot[1] for slot in carve.free]
            try:
                hm_keep = {key: carve.take(hm_reg) for key in keys}
            except MemoryError:
                for slot, used in zip(carve.free, mark):
                    slot[1] = used
                hmt, mm_buf = carve.take(hm_reg), [carve.take(9) for _ in range(n_lanes)]
                for key in keys:
                    try:
                        hm_keep[key] = carve.take(hm_reg)
                    except MemoryError:
                        break
        elif level.exchange == "lanes" and x_hmkeep:
            # The planes XOP freed hold as many of the 16 HM terms as fit, so those messages reuse the
            # belief's product instead of multiplying again (S5 did this for levels 8 and 48 only).
            for key in keys:
                try:
                    hm_keep[key] = carve.take(hm_reg)
                except MemoryError:
                    break
        self.hm_kept = getattr(self, "hm_kept", {})
        self.hm_kept[level.name] = 4 * n_lanes if hm_reuse else len(hm_keep)
        self.memory[level.name] = [(r.name, r.bits, used) for r, used in carve.free]

        def fetch(dst, src, d):
            if level.exchange == "bcast":
                t = ft.view(0, src.bits)
                b.news(t, src, FROM[d])
                b.broadcast_patch(dst, t, corner=gp.CORNER[d])
            else:
                b.news(dst, src, FROM[d])

        def umul_hm(p, lm, mm):
            """p[0:18] = LM * MM; p's planes above 18 stay as they are (zero padding). With XOP, p[0:17]:
            the first partial product is LM AND MM[0] (three-address, predicate all ones on entry)."""
            if x_hmand:
                b.op_ext(ALUOps.AND, lm, mm.view(0, 1), signed=True, into=p.view(0, 9))
                zero(b, p.view(9, hm_bits - 9))
                for bit in range(1, 9):
                    b.predicate_from(mm, bit=bit)
                    b.add(p.view(bit, 9), lm)            # LM <= 255: (partial >> bit) + LM < 512
                b.setp()
                return
            zero(b, p.view(0, hm_bits))
            if "lm9" in F:
                for bit in range(9):
                    b.predicate_from(mm, bit=bit)
                    b.add(p.view(bit, 9), lm)            # LM <= 255: (partial >> bit) + LM < 512
            else:
                zext_mov(b, dd, lm)                       # 10 planes
                for bit in range(9):
                    b.predicate_from(mm, bit=bit)
                    b.add(p.view(bit, 10), dd)
            b.setp()

        def belief():
            b.setp(label=f"{level.name}: zero padding planes")
            for p in pads:
                zero(b, p)
            if const is not None:
                self._const(const, fx.OBS_LU)
                if x_unary:
                    b.movi(k1, fx.PRIOR[0])
                    b.movi(k2, fx.PRIOR[1] >> 4)
            for l, lane in enumerate(level.lanes):
                lb, eb, mu = level.belief[l]
                b.setp(label=f"{level.name} lane {l}: belief")
                three = False                             # LB / EB's first term as a three-address ADD
                if lane.lu is None:
                    if x_unary:
                        self._lean_unary_xop(lane, lb, eb, const, k1, k2, prod)
                    else:
                        self._lean_unary(uops, lane, lb, eb, const, prod, xz)
                elif x_sums and lane.lu.bits == lb_n and lane.eu.bits == eb_n:
                    three = True
                else:
                    zext_mov(b, lb, lane.lu)
                    zext_mov(b, eb, lane.eu)
                for i, d in enumerate(fx.DIRS):
                    h = hms[(l, d)] if hm_reuse else hm_keep.get((l, d), hmt)
                    if x_sums:
                        # LB = LU + sum LM and EB = EU + sum HM, every term read zero-extended by XOP
                        if three and i == 0:
                            b.op_ext(ALUOps.ADD, lane.lu, lane.lm[d], into=lb)
                        else:
                            b.op_ext(ALUOps.ADD, lb, lane.lm[d])
                        umul_hm(h, lane.lm[d], lane.mm[d])
                        if three and i == 0:
                            b.op_ext(ALUOps.ADD, lane.eu, h, into=eb)
                        else:
                            b.op_ext(ALUOps.ADD, eb, h)
                    else:
                        b.mov(zl.view(0, 9), lane.lm[d])
                        b.add(lb, zl)
                        umul_hm(h, lane.lm[d], lane.mm[d])
                        b.add(eb, h)
                b.mov(rmm.view(0, eb_n), eb)
                zero(b, rmm.view(eb_n, rmm.bits - eb_n))
                divide(mu, rmm, lbpad[l].view(0, lb_n + 2), lb_n, fx.MEAN_BITS)

        def sender(l, d):
            if level.exchange != "lanes":
                return 0, True
            (ra, rb), (dy, dx) = gp.LANES[l], fx.OFFSET[d]
            sa, sb = ra + dy, rb + dx
            return gp.LANES.index((sa % 2, sb % 2)), not (0 <= sa <= 1 and 0 <= sb <= 1)

        def message(l, d, out_lm, out_mm):
            o = fx.OPP[d]
            s, external = sender(l, d)
            s_lane, (s_lb, s_eb, s_mu) = level.lanes[s], level.belief[s]
            r_mu = level.belief[l][2]
            tcl = clloc if external else clp.view(0, lb_n)
            tce = celoc if external else rmm.view(0, eb_n)
            b.setp(label=f"{level.name} lane {l} from {d}: sender cavity ({'external' if external else 'same PE'})")
            if x_cavity:
                b.op_ext(ALUOps.SUB, s_lb, s_lane.lm[o], into=tcl)       # CL = LB - LM_o, three-address
            else:
                b.mov(tcl, s_lb)
                b.mov(zl.view(0, 9), s_lane.lm[o])
                b.sub(tcl, zl)
            if hm_reuse:
                h = hms[(s, o)]
            elif (s, o) in hm_keep:
                h = hm_keep[(s, o)]
            else:
                h = hmt
                umul_hm(h, s_lane.lm[o], s_lane.mm[o])
            if x_cavity:
                b.op_ext(ALUOps.SUB, s_eb, h, into=tce)                  # CE = EB - HM_o, three-address
            else:
                b.mov(tce, s_eb)
                b.sub(tce, h)
            if external:
                fetch(clp.view(0, lb_n), clloc, d)
                fetch(rmm.view(0, eb_n), celoc, d)
                if mj_wide:
                    fetch(mjp, mu10[s], d)
                else:
                    fetch(mj, s_mu, d)
                src_mu = mjp if x_mudiff else mj
            else:
                src_mu = mu10[s] if x_mudiff else s_mu
            core(r_mu, src_mu, out_lm, out_mm)

        def core(r_mu, src_mu, out_lm, out_mm):
            """CL in clp[0:lb] (zero planes above), CE in rmm[0:eb]: Huber weight, LM and MM.
            With XOP, src_mu is MJ in 10 planes (plane 9 zero)."""
            b.setp()
            # |MU - MJ| (10 bits) and the nested Huber flags, as in the deployed kernel:
            # t3 = |d| + 1023 in 11 bits; plane 10 is (|d| >= 1), planes 0..9 hold |d| - 1.
            if x_mudiff:
                b.op_ext(ALUOps.SUB, src_mu, r_mu, into=dd)      # MJ - MU: the same |d|
            else:
                b.mov(dd.view(0, 9), r_mu)
                b.movi(dd.view(9, 1), 0)
                b.mov(t2.view(0, 9), src_mu)
                b.sub(dd, t2)
            b.abs(t3.view(0, 10), dd)
            b.movi(t3.view(10, 1), 0)
            b.addi(t3, 1023)
            if onehot:
                # Thermometer U (plane m = flag 5 - m, plane 5 = 1) -> one-hot H = U ^ (U << 1): H plane m
                # is [k == 5 - m], i.e. plane 3 + m of A = 256 >> k. D = CL + A is one ADD of H at plane 3.
                b.movi(U, 0)
                b.predicate_from(t3, bit=10)
                b.mov(U.view(0, 1), t3.view(8, 1))
                for k in range(4, 0, -1):
                    b.mov(U.view(5 - k, 1), U.view(4 - k, 1))
                    b.or_(U.view(5 - k, 1), t3.view(3 + k, 1))
                b.setp()
                b.movi(U.view(5, 1), 1)
                if x_onehot:
                    # H[1:6] = U[0:5] ^ U[1:6]. Rd is the lower window: a model that runs the macro in
                    # place on Rd and then moves it to C (the C++ host simulator) never reads a plane of
                    # Rs it has already overwritten.
                    b.mov(H.view(0, 1), U.view(0, 1))
                    b.xop(into=H.view(1, 5))
                    b.xor(U.view(0, 5), U.view(1, 5))
                else:
                    b.mov(H.view(0, 6), U)
                    b.xor(H.view(1, 5), U.view(0, 5))
                if aclshift:
                    # R0 = CL << (8 - k), k = b0 + 2 b1 + 4 b2 from the one-hot H (H[m] = [k == 5 - m]) and
                    # U[1] = [k >= 4]. Each shift is a predicated three-address MOV between frames, so the
                    # predicated-off PEs copy the unshifted planes and every written plane is fresh.
                    b.evaluate_predicate(ALUOps.OR, H, H, left_bit=4, right_bit=2)
                    b.or_predicate(H, bit=0)                                # b0: k in {1, 3, 5}
                    b.xop(into=accb.view(2, lb_n + 1))                     # frame [7, lb + 8)
                    b.mov(clpz.view(0, lb_n + 1), clpz.view(1, lb_n + 1))
                    b.evaluate_predicate(ALUOps.OR, H, H, left_bit=3, right_bit=2)   # b1: k in {2, 3}
                    b.xop(into=accc.view(5, lb_n + 3))                     # frame [5, lb + 8)
                    b.mov(accb.view(0, lb_n + 3), accb.view(2, lb_n + 3))
                    b.predicate_from(U, bit=1)                             # b2: k >= 4
                    b.xop(into=rlm)                                        # frame [0, lb + 10)
                    b.mov(accc.view(0, lb_n + 10), accc.view(4, lb_n + 10))
                    b.setp()
                    b.mov(dz.view(0, 3), clp.view(0, 3))
                    b.op_ext(ALUOps.ADD, clp.view(3, lb_n), H, into=dz.view(3, lb_n))   # D = CL + A
                    divide(out_lm, rlm, dz, lb_n + 1, fx.LM_QUOTIENT_BITS)
                    return mm_part(out_lm, out_mm)
                zero(b, rlm.view(0, 8))
                zero(b, rlm.view(lb_n + 9, 1))
                b.mov(rlm.view(8, lb_n + 1), clp.view(0, lb_n + 1))        # A * CL for A = 256
                if x_onehot:
                    b.mov(dz.view(0, 3), clp.view(0, 3))
                    b.op_ext(ALUOps.ADD, clp.view(3, lb_n), H, into=dz.view(3, lb_n))   # D = CL + A
                else:
                    b.mov(dz, clp.view(0, lb_n + 3))
                    b.add(dz.view(3, lb_n), H)                             # D = CL + A
                for k in range(1, len(fx.HUBER_STEPS) + 1):
                    b.predicate_from(U, bit=5 - k)                         # nested: the last one set wins
                    b.mov(rlm.view(8 - k, lb_n + 1), clp.view(0, lb_n + 1))
                b.setp()
            else:
                b.movi(flags, 0)
                b.predicate_from(t3, bit=10)                 # flags only where |d| >= 1
                b.mov(flags.view(4, 1), t3.view(8, 1))
                for k in range(4, 0, -1):                    # cumulative OR from plane 8 down to plane 4
                    b.mov(flags.view(k - 1, 1), flags.view(k, 1))
                    b.or_(flags.view(k - 1, 1), t3.view(3 + k, 1))
                b.setp()
                # LM = floor(A * CL / (A + CL)), A = 256 >> k
                zero(b, rlm.view(0, 8))
                zero(b, rlm.view(lb_n + 9, 1))
                b.mov(rlm.view(8, lb_n + 1), clp.view(0, lb_n + 1))        # A = 256
                b.mov(dz, clp.view(0, lb_n + 3))
                b.addi(dz.view(8, lb_n - 5), 1)                            # D = CL + 256
                for k in range(1, len(fx.HUBER_STEPS) + 1):
                    b.predicate_from(flags, bit=k - 1)                     # nested: the last one set wins
                    b.mov(rlm.view(8 - k, lb_n + 1), clp.view(0, lb_n + 1))  # also clears the old top plane
                    b.subi(dz.view(8 - k, lb_n + 3 - (8 - k)), 1)          # D -= 2^(8-k)
                b.setp()
            divide(out_lm, rlm, dz, lb_n + 1, fx.LM_QUOTIENT_BITS)
            mm_part(out_lm, out_mm)

        def mm_part(out_lm, out_mm):
            b.movi(out_lm.view(8, 1), 0)
            # MM = floor((CE + (CL >> 1)) / CL); CE is already in rmm[0:eb]
            if rmm.bits > eb_n:
                zero(b, rmm.view(eb_n, rmm.bits - eb_n))
            b.add(rmm.view(0, lb_n + 9), clp.view(1, lb_n + 9))
            divide(out_mm, rmm, clp.view(0, lb_n + 2), lb_n, fx.MEAN_BITS)

        # S7: corner = (receiver role, sender role). NW = (from N, cavity without LM_W),
        # NE = (from E, without LM_N), SW = (from W, without LM_S), SE = (from S, without LM_E); the
        # receiver's NEWS neighbour across the patch edge is exactly the corner holding the matching
        # sender role.
        row0, row5, col0, col5 = 0b000001, 0b100000, 0b000001, 0b100000
        corner_mask = {"NW": (row0, col0), "NE": (row0, col5), "SW": (row5, col0), "SE": (row5, col5)}
        receive = {"NW": "N", "NE": "E", "SW": "W", "SE": "S"}
        exclude = {"NW": "W", "NE": "N", "SW": "S", "SE": "E"}
        corner_enum = {"NW": PatchCorner.NW, "NE": PatchCorner.NE, "SW": PatchCorner.SW, "SE": PatchCorner.SE}

        def messages_corners():
            lane = level.lanes[0]
            lb, eb, mu = level.belief[0]
            out_lm, out_mm = buf[(0, "N")]
            b.setp(label=f"{level.name}: sender cavity per corner role")
            b.mov(zl.view(0, 9), lane.lm["W"])
            b.mov(hsel.view(0, hm_bits), hms[(0, "W")].view(0, hm_bits))
            for c in ("NE", "SW", "SE"):
                b.predicate_immediate(gp.ALUOps.AND, *corner_mask[c])
                o = exclude[c]
                b.mov(zl.view(0, 9), lane.lm[o])
                b.mov(hsel.view(0, hm_bits), hms[(0, o)].view(0, hm_bits))
            b.setp()
            if x_cavity:
                b.op_ext(ALUOps.SUB, lb, zl, into=clloc)
                b.op_ext(ALUOps.SUB, eb, hsel, into=celoc)
            else:
                b.mov(clloc, lb)
                b.sub(clloc, zl)
                b.mov(celoc, eb)
                b.sub(celoc, hsel)
            for c in ("NW", "NE", "SW", "SE"):
                b.predicate_immediate(gp.ALUOps.AND, *corner_mask[c])
                d = receive[c]
                b.news(clp.view(0, lb_n), clloc, FROM[d])
                b.news(rmm.view(0, eb_n), celoc, FROM[d])
                b.news(mj, mu, FROM[d])
            b.setp()
            core(mu, mjp if x_mudiff else mj, out_lm, out_mm)
            b.setp(label=f"{level.name}: corners -> all 36 PEs")
            for c in ("NW", "NE", "SW", "SE"):
                d = receive[c]
                b.broadcast_patch(lane.lm[d], out_lm, corner=corner_enum[c])
                b.broadcast_patch(lane.mm[d], out_mm, corner=corner_enum[c])

        def messages():
            if corners:
                return messages_corners()
            if direct:
                # Messages from the pair's first direction read the old LM of the second and vice versa,
                # and (every HM term kept) none reads MM. So all first-direction messages run first with
                # their LM buffered, then the second direction's write LM and MM in place; one commit.
                for first, second in gp.PAIRS:
                    for l in range(n_lanes):
                        lane = level.lanes[l]
                        message(l, first, lm_buf[l], mm_buf[l] if mm_buf else lane.mm[first])
                    for l in range(n_lanes):
                        lane = level.lanes[l]
                        message(l, second, lane.lm[second], lane.mm[second])
                    b.setp(label=f"{level.name}: commit {first}")
                    for l in range(n_lanes):
                        b.mov(level.lanes[l].lm[first], lm_buf[l])
                        if mm_buf:
                            b.mov(level.lanes[l].mm[first], mm_buf[l])
                return
            for pair in gp.PAIRS:
                for l in range(n_lanes):
                    for i, d in enumerate(pair):
                        message(l, d, *buf[(l, fx.DIRS[i])])
                b.setp(label=f"{level.name}: commit {pair}")
                for l in range(n_lanes):
                    for i, d in enumerate(pair):
                        n_lm, n_mm = buf[(l, fx.DIRS[i])]
                        b.mov(level.lanes[l].lm[d], n_lm)
                        b.mov(level.lanes[l].mm[d], n_mm)

        self._segment(level.name + ".belief", belief)
        self._segment(level.name + ".messages", messages)


def builder(stage: str, xop_parts=None, flags=None):
    """A zero-argument factory for gp.run(build=...) style callers: S0 is the deployed builder."""
    return gp.PipelineBuilder if stage == "S0" else (lambda: FastPipelineBuilder(stage, xop_parts, flags))


def evaluated_config() -> FabricConfig:
    """The evaluated image: 30 Sep 2026 release, 200 MHz, issue register, no driver MOV gaps."""
    return dataclasses.replace(FabricConfig.release_20260930(), issue_register=True, driver_mov_gaps=False,
                               clock_hz=200e6)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", required=True, help="nyuv2_v2_96 .npz")
    p.add_argument("--stage", nargs="+", default=list(STAGES), choices=list(STAGES))
    p.add_argument("--json", default=None)
    p.add_argument("--xop-breakdown", action="store_true",
                   help="instead of --stage: S9, S10 with the XOP_PARTS rewrites added one at a time, then the "
                        "S11 rewrites on S10")
    args = p.parse_args()
    c = np.load(args.case)
    obs, z = c["focus_valid"].astype(bool), c["focus_measurement"].astype(np.int64)
    cfg, out, prev = evaluated_config(), {}, None
    runs = [(stage, stage, None, None, STAGE_NAMES[stage]) for stage in args.stage]
    if args.xop_breakdown:
        parts, s10 = list(XOP_PARTS), STAGES["S10"]
        runs = ([("S9", "S9", None, None, STAGE_NAMES["S9"])]
                + [(f"S10[+{part}]", "S10", parts[:i + 1], None, XOP_PARTS[part]) for i, part in enumerate(parts)]
                + [("S11[+aclshift]", "S11", None, s10 | {"aclshift"}, "A * CL by three predicated shifts"),
                   ("S11[+direct]", "S11", None, STAGES["S11"], "direct message writes, all 96x96 HM kept"),
                   ("S10+direct", "S11", None, s10 | {"direct"}, "direct message writes alone (delta vs S11)")])
    for tag, stage, xop_parts, flags, name in runs:
        make = builder(stage, xop_parts, flags)
        rep, _, _ = gp.run(obs, z, config=cfg, verbose=False, build=lambda: (lambda pb: (pb, pb.build()))(make()))
        exact = not any(rep["mismatches"].values())
        delta = "" if prev is None else f"  {rep['total_cycles'] - prev:+8,} cycles"
        print(f"{tag:16s} {name[:72]:72s} {'exact' if exact else 'MISMATCH'}  words {rep['instructions']:5d}  "
              f"cycles {rep['total_cycles']:9,}  {rep['total_milliseconds']:.3f} ms{delta}")
        prev = rep["total_cycles"]
        out[tag] = {k: rep[k] for k in ("mismatches", "instructions", "cycles", "total_cycles", "total_milliseconds",
                                        "memory_high_water")}
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"case": args.case, "config": "evaluated: 200 MHz, issue register, no MOV gaps", "stages": out},
                      fh, indent=1)
    return 0 if all(not any(v["mismatches"].values()) for v in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
