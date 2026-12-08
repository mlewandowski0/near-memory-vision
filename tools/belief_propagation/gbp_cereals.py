#!/usr/bin/env python3
"""GBP depth inpainting as a CEREALS kernel: one synchronous iteration at one pixel per PE.

The kernel implements the integer contract in ``gbp_fixed.py`` with documented ISA operations
only (Type-1 ALU, predicates, NEWS). Building blocks:

* unsigned restoring division: per quotient bit, subtract the shifted divisor, take the sign
  plane as the predicate, and write back the remainder and the quotient bit under it;
* shift-add multiplication: per multiplier bit, a predicated ADD into a plane-offset view;
* the power-of-two Huber weight: threshold flags stored as predicate planes; A * CL is CL moved
  to a plane offset under those flags, so no multiplier is needed there.

Every instruction is at most 32 planes wide. Operands are zero-extended to equal widths before
ADD/SUB because a carry does not cross instructions. The kernel's first section (belief and mean)
doubles as the read-out.

Run ``python3 gbp_cereals.py --case <nyuv2_v2_48 npz>`` to execute iterations in the functional
simulator, compare every message register with the NumPy reference after every iteration, and
print the RTL-calibrated cycle model. Functional simulation; no board run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np

from cereals import FabricConfig, FabricSimulator, KernelBuilder, NEWS_DIR
import gbp_fixed as fx

# NEWS_DIR names the direction data moves: NEWS_DIR.SOUTH delivers the northern neighbour's value.
# Measured in research/paper/gaussian_bp_depth_2026-09-28/scripts/patch_level_on_cereals.py.
FROM = {"N": NEWS_DIR.SOUTH, "S": NEWS_DIR.NORTH, "W": NEWS_DIR.EAST, "E": NEWS_DIR.WEST}
W_LU, W_EU, W_LM, W_MM = 16, 25, fx.LM_BITS, fx.MEAN_BITS
W_LB, W_EB, W_HM = 17, 26, W_LM + W_MM


class Ops:
    """Width-safe macros over KernelBuilder."""

    def __init__(self, b: KernelBuilder, zt=None):
        self.b = b
        self.zt = zt if zt is not None else b.reg("tmp_zext", 32)

    def zero(self, r):
        for off in range(0, r.bits, 32):
            self.b.movi(r.view(off, min(32, r.bits - off)), 0)

    def zext_mov(self, dst, src):
        self.zero(dst)
        self.b.mov(dst.view(0, src.bits), src)

    def add_zext(self, dst, src):
        t = self.zt.view(0, dst.bits)
        self.zext_mov(t, src)
        self.b.add(dst, t)

    def sub_zext(self, dst, src):
        t = self.zt.view(0, dst.bits)
        self.zext_mov(t, src)
        self.b.sub(dst, t)

    def udiv(self, q, num, den, q_bits, rem, dz, tt, label):
        """q = floor(num / den) over q_bits quotient bits, assuming num < den * 2**q_bits.

        Per quotient bit: U = (D - 1) - (R >> k), whose sign plane is exactly (R >> k >= D); where it
        is set, write back NOT U = (R >> k) - D and set the quotient bit. No INVP is needed (the C++
        host simulator does not model INVP). D == 0 yields all quotient bits set, as in gbp_fixed.
        """
        b, nd = self.b, den.bits
        r = rem.view(0, nd + q_bits + 1)
        dzv, tv = dz.view(0, nd + 2), tt.view(0, nd + 2)
        b.setp(label=f"{label}: restoring division, {q_bits} quotient bits")
        self.zext_mov(r, num)
        self.zext_mov(dzv, den)
        b.subi(dzv, 1)
        self.zero(q)
        for k in range(q_bits - 1, -1, -1):
            b.setp()
            b.mov(tv, dzv)
            b.sub(tv, r.view(k, nd + 2))
            b.predicate_from(tv, bit=nd + 1)   # sign plane: 1 where R >> k >= D
            b.not_(r.view(k, nd + 2), tv)
            b.movi(q.view(k, 1), 1)
        b.setp()

    def umul(self, p, x, y, xz, label):
        """p = x * y by shift-add; p.bits == x.bits + y.bits."""
        b = self.b
        b.setp(label=f"{label}: shift-add multiply")
        self.zero(p)
        self.zext_mov(xz.view(0, x.bits + 1), x)
        for bit in range(y.bits):
            b.predicate_from(y, bit=bit)       # MOVP replaces the whole predicate, so no SETP is needed
            b.add(p.view(bit, x.bits + 1), xz.view(0, x.bits + 1))
        b.setp()


@dataclass
class GBPKernel:
    kernel: object
    belief_end: int      # program index where the belief/mean section ends (read-out boundary)


def build_iteration() -> GBPKernel:
    b = KernelBuilder("gbp_iteration_48", description="One synchronous GBP iteration, one pixel per PE, fixed-point contract gbp_fixed.py")
    ops = Ops(b)
    R = lambda name, bits: b.reg(name, bits)  # noqa: E731
    lu, eu = R("LU", W_LU), R("EU", W_EU)
    lm = {d: R(f"LM_{d}", W_LM) for d in fx.DIRS}
    mm = {d: R(f"MM_{d}", W_MM) for d in fx.DIRS}
    lmn = {d: R(f"LMn_{d}", W_LM) for d in fx.DIRS}
    mmn = {d: R(f"MMn_{d}", W_MM) for d in fx.DIRS}
    hm = {d: R(f"HM_{d}", W_HM) for d in fx.DIRS}
    lb, eb, mu = R("LB", W_LB), R("EB", W_EB), R("MU", W_MM)
    clloc, celoc, cl, ce, mj = R("CLloc", W_LB), R("CEloc", W_EB), R("CL", W_LB), R("CE", W_EB), R("MJ", W_MM)
    dd, t2, dabs, t3 = R("Dd", 10), R("T2", 10), R("Dabs", 10), R("T3", 11)
    flags = R("K", len(fx.HUBER_STEPS))      # bit k-1: |MU - MJ| > 16 * 2^(k-1)
    a = R("A", 9)
    den, num = R("Den", W_LB + 1), R("Num", W_LB + 8 + 1)
    num2, den2 = R("Num2", W_EB + 2), R("Den2", W_LB + 1)
    rem, dz, tt, xz = R("Rem", 28), R("Dz", 20), R("Tt", 20), R("Xz", W_LM + 1)

    # ---- belief and mean (also the read-out section) ----
    b.setp(label="belief precision LB = LU + sum LM")
    ops.zext_mov(lb, lu)
    for d in fx.DIRS:
        ops.add_zext(lb, lm[d])
    for d in fx.DIRS:
        ops.umul(hm[d], lm[d], mm[d], xz, f"message information HM_{d} = LM_{d} * MM_{d}")
    b.setp(label="belief information EB = EU + sum HM")
    ops.zext_mov(eb, eu)
    for d in fx.DIRS:
        ops.add_zext(eb, hm[d])
    ops.udiv(mu, eb, lb, fx.MEAN_BITS, rem, dz, tt, "belief mean MU = EB / LB")
    belief_end = len(b.program)

    # ---- new message from each direction ----
    for d in fx.DIRS:
        o = fx.OPP[d]
        b.setp(label=f"from {d}: neighbour cavity")
        b.mov(clloc, lb); ops.sub_zext(clloc, lm[o])
        b.mov(celoc, eb); ops.sub_zext(celoc, hm[o])
        b.news(cl, clloc, FROM[d]); b.news(ce, celoc, FROM[d]); b.news(mj, mu, FROM[d])
        b.setp(label=f"from {d}: power-of-two Huber weight")
        ops.zext_mov(dd, mu); ops.zext_mov(t2, mj); b.sub(dd, t2); b.abs(dabs, dd)
        # |d| > 16 * 2^(k-1) <=> |d| >= 1 and (|d| - 1) has a set plane at 3+k or above (|d| <= 496);
        # t3 = |d| + 1023 in 11 bits: plane 10 is (|d| >= 1), planes 0..9 hold |d| - 1.
        ops.zext_mov(t3, dabs); b.addi(t3, 1023)
        b.movi(flags, 0)
        b.predicate_from(t3, bit=10)
        b.mov(flags.view(4, 1), t3.view(8, 1))
        for k in range(4, 0, -1):
            b.mov(flags.view(k - 1, 1), flags.view(k, 1))
            b.or_(flags.view(k - 1, 1), t3.view(3 + k, 1))
        b.setp().movi(a, fx.LF_UNITS)
        ops.zero(num); b.mov(num.view(8, W_LB), cl)     # A * CL with A = 256
        for k in range(1, len(fx.HUBER_STEPS) + 1):
            b.predicate_from(flags, bit=k - 1)
            b.movi(a, fx.LF_UNITS >> k)
            ops.zero(num); b.mov(num.view(8 - k, W_LB), cl)
        b.setp()
        ops.zext_mov(den, cl); ops.add_zext(den, a)
        ops.udiv(lmn[d], num, den, fx.LM_QUOTIENT_BITS, rem, dz, tt, f"from {d}: LM = A*CL/(A+CL)")
        b.setp(label=f"from {d}: cavity mean, rounded")
        ops.zero(num2); b.mov(num2.view(1, W_EB), ce); ops.add_zext(num2, cl)
        ops.zero(den2); b.mov(den2.view(1, W_LB), cl)
        ops.udiv(mmn[d], num2, den2, fx.MEAN_BITS, rem, dz, tt, f"from {d}: MM = (2CE+CL)/(2CL)")
    b.setp(label="commit the synchronous update")
    for d in fx.DIRS:
        b.mov(lm[d], lmn[d]); b.mov(mm[d], mmn[d])
    return GBPKernel(b.build(), belief_end)


def run_case(lu, eu, iterations, config, check=True, verbose=True):
    g = build_iteration()
    fabric = FabricSimulator(config, trace=False)
    fabric.load(g.kernel)
    fabric.write("LU", lu); fabric.write("EU", eu)
    ref = fx.FixedGBP(lu, eu)
    mismatches = 0
    for it in range(1, iterations + 1):
        fabric.run()
        ref.iterate()
        if check:
            for d in fx.DIRS:
                for name, want in ((f"LM_{d}", ref.lm[d]), (f"MM_{d}", ref.mm[d])):
                    got = fabric.read(name)
                    bad = int(np.count_nonzero(got != want))
                    mismatches += bad
                    if bad and verbose:
                        print(f"iteration {it}: {name} differs at {bad} PEs")
        if verbose:
            print(f"iteration {it}: {'all 8 message registers match the reference' if check else 'ran'}")
    fabric.run(start=0, end=g.belief_end)            # read-out: belief mean
    mu = fabric.read("MU")
    mu_ref = ref.belief()[3]
    return g, mu, mu_ref, mismatches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="nyuv2_v2_48 .npz (48x48 sparse measurements)")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    import gbp_grid_models as gm

    cfg = FabricConfig.release_20260930()
    c = np.load(args.case)
    lam = c["focus_valid"].astype(float); z = c["focus_measurement"].astype(float); truth = c["truth"].astype(float)
    lu, eu = fx.encode_unary(lam, z, 0.03)
    g, mu, mu_ref, mismatches = run_case(lu, eu, args.iterations, cfg)
    timing = g.kernel.timing(cfg)
    regs = g.kernel.registers.values()
    high = max(r.stop for r in regs)
    report = {
        "case": args.case, "iterations": args.iterations,
        "message_mismatches": mismatches, "readout_matches": bool(np.array_equal(mu, mu_ref)),
        "mae_labels_after_iterations": float(np.mean(np.abs(gm.to_labels(mu / fx.Q) - truth))),
        "instructions": len(g.kernel.program), "belief_section_instructions": g.belief_end,
        "command_cycles_per_iteration": timing.command_cycles,
        "microseconds_per_iteration": timing.command_cycles / cfg.clock_hz * 1e6,
        "planes_high_water": high,
        "persistent_planes": W_LU + W_EU + 4 * (W_LM + W_MM),
    }
    print(json.dumps(report, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=1)
    return 0 if mismatches == 0 and report["readout_matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
