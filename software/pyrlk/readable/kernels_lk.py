"""The Lucas-Kanade solve, shared by the three levels: window sums, normalisation, the 2 x 2 solve, the division.

For each PE (each block) the flow update (u, v) solves the 2 x 2 least-squares system

    [ Sxx Sxy ] [u]     [ Sxt ]
    [ Sxy Syy ] [v] = - [ Syt ]       with S.. = the sum of the gradient products over a window,

so, by Cramer's rule, u = (Sxy Syt - Syy Sxt) / det and v = (Sxy Sxt - Sxx Syt) / det, det = Sxx Syy - Sxy^2.
The program works in integers, as the reference (``solve`` in ``reference.py``):

1. ``window_sum``: the five sums over a taps x taps window of PEs ``spacing`` apart (5 x 5 on the coarse levels,
   3 x 3 on the fine level, where each PE's products are already summed over its 9 pixels);
2. ``normalise``: block floating point, all five sums shifted right by the same k so the largest fits 12 bits;
3. ``solve``: det, the two numerators, and the gate det > Sxx + Syy (a badly conditioned system gives q = 0);
4. ``divide``: q = clip(num * 128 / det, +-128), a Q.7 quotient of at most one unit, by seven DIVSTEP instructions.

``lk_init`` clears the sums before the fine level's per-pixel products are accumulated into them.
"""

from __future__ import annotations

from cereals import ALUOps
from cereals.program import Register
from sim.simulator_ir import ALU_MOV   # MOV has no ALUOps member; op_ext passes the code through

import arith
from builder import PyrKernel
from layout import (ABS_XT, ABS_XY, ABS_YT, BOX_CHAIN, BOX_HOP_EVEN, BOX_HOP_ODD, BOX_ROWS, CLIP_TEST, DET, GATE,
                    GATE_TEST, LK_SUMS, N_XT, N_XX, N_XY, N_YT, N_YY, NORM_MAX, NORM_PREFIX, NUM_U, NUM_V,
                    OLD_GUARD_HIGH, OLD_GUARD_LOW, PRODUCT, PRODUCT_SIGN, REMAINDER, TRACE, Field)

#: Planes of an LK sum (|S| < 2^25 in the worst case: ``kernels.hpp``, box bounds), and of the normalised sums.
SUM_BITS, NORM_BITS = 26, 12
#: Q.7 quotient: q = 128 x the flow update, |q| <= 128 (one unit).
QF, Q_CLIP = 7, 1 << 7
#: Where the solve is used, det < 2^22 (the normalised Sxx, Syy are < 2^11).
DET_BITS = 22


def lk_init() -> PyrKernel:
    """sum_k = 0 for the five sums (the fine products are added into them, region by region).

    It also clears 28 planes that were the zero guard planes of the deployed generic multiplier (``vp::mul_pe``);
    the rewritten products do not use them, but the kernel is shared with the deployed program and kept as it ran.
    """
    k = PyrKernel("lk_init")
    for total in LK_SUMS:
        k.movi(k.f(total), 0)
    k.movi(k.f(OLD_GUARD_LOW), 0).movi(k.f(OLD_GUARD_HIGH), 0)
    return k


def window_sum(spacing: int, taps: int) -> PyrKernel:
    """sum_k = the sum of sum_k over a taps x taps window of PEs ``spacing`` apart (zero outside), for k = 0..4.

    Separable: rows first, ``box_rows = S + S(x +- spacing) + S(x +- 2 spacing)``, then the columns of box_rows.
    Each tap is chained from the previous one (``spacing`` NEWS hops, through the chain temp), so a 5-tap axis costs
    2 x spacing hops per direction, all on 26-plane values: this is where most of PyrLK's NEWS cycles go.
    """
    k = PyrKernel(f"window_sum_{taps}x{taps}_s{spacing}")
    rows, chain = k.f(BOX_ROWS), k.f(BOX_CHAIN)
    hop = {1: k.f(BOX_HOP_ODD), 0: k.f(BOX_HOP_EVEN)}
    half = taps // 2
    for total in LK_SUMS:
        s = k.f(total)
        for acc, src, axis in ((rows, s, 1), (s, rows, 0)):
            k.mov(acc, src)
            for sign in (+1, -1):
                current = src
                for d in range(1, half + 1):
                    nxt = hop[d % 2]
                    move = sign * spacing
                    k.chain(nxt, current, chain, move if axis == 0 else 0, move if axis == 1 else 0)
                    k.add(acc, nxt)
                    current = nxt
    return k


def normalise() -> PyrKernel:
    """n_k = sum_k >> e for the five sums, with e = max(0, (leading bit of max |sum|) - 10): block floating point.

    The leading bit of the largest |sum| is the leading bit of the OR of all five. Its prefix OR
    ``prefix[j] = OR of bits j..25`` tells, plane by plane, whether a bit at or above j is set, so "e >= st" is the
    single plane prefix[10 + st]. The shift by e is applied as four predicated stages of 8, 4, 2 and 1 planes,
    in place (destination below source, the planes are swept upward), on the sums and on the prefix itself, so the
    next stage reads the prefix of the already shifted value. Each stage costs (26 - st) planes per sum instead of a
    12-plane copy per possible e.
    """
    k = PyrKernel("normalise")
    biggest, prefix = k.f(NORM_MAX), k.f(NORM_PREFIX)
    sums = [k.f(total) for total in LK_SUMS]
    k.abs(biggest, sums[0])
    for s in sums[1:]:
        k.abs(prefix.view(0, SUM_BITS), s).or_(biggest, prefix.view(0, SUM_BITS))
    k.mov(prefix.view(25, 1), biggest.view(25, 1))
    for j in range(24, -1, -1):
        k.mov(prefix.view(j, 1), biggest.view(j, 1)).or_(prefix.view(j, 1), prefix.view(j + 1, 1))
    k.movi(prefix.view(SUM_BITS, 8), 0)            # the staged shifts read up to 8 planes above the sum
    for st in (8, 4, 2, 1):
        with k.where(prefix.view(NORM_BITS - 2 + st, 1)):
            for s in sums:
                k.mov(s.view(0, SUM_BITS - st), s.view(st, SUM_BITS - st))
            width = min(32, SUM_BITS + 8 - st)
            k.mov(prefix.view(0, width), prefix.view(st, width))
    for s, n in zip(sums, (N_XX, N_YY, N_XY, N_XT, N_YT)):
        k.mov(k.f(n), s.view(0, NORM_BITS))
    return k


def _signed_product(k: PyrKernel, out: Register, a: Register, b: Register, sign_a: Register, sign_b: Register,
                    sign_tmp: Register) -> None:
    """out = (|a| |b|) with the sign sign_a ^ sign_b (24 planes)."""
    arith.multiply_unsigned(k, out, a, b)
    arith.sign_of_product(k, sign_tmp, sign_a, sign_b)
    arith.negate_where(k, out, sign_tmp)


def solve() -> PyrKernel:
    """det = n_xx n_yy - n_xy^2, gate = det > n_xx + n_yy, num_u = n_xy n_yt - n_yy n_xt, num_v = n_xy n_xt - n_xx n_yt.

    24-plane signed results (each product < 2^22, |num| < 2^23). n_xx and n_yy are >= 0 and < 2^11, so they enter
    the multiplier as 11-plane unsigned values without an ABS; the signed sums enter as magnitudes, and the sign is
    applied by a predicated NEG. gate_test = det - trace - 1 is >= 0 exactly where det > trace; the trace and the
    gate test are formed without copies (an XOP-widened MOV, and a three-address SUB).
    """
    k = PyrKernel("solve")
    nxx, nyy, nxy, nxt, nyt = (k.f(f) for f in (N_XX, N_YY, N_XY, N_XT, N_YT))
    axy, axt, ayt = k.f(ABS_XY), k.f(ABS_XT), k.f(ABS_YT)
    det, product, sign = k.f(DET), k.f(PRODUCT), k.f(PRODUCT_SIGN)
    k.abs(axy, nxy).abs(axt, nxt).abs(ayt, nyt)
    arith.multiply_unsigned(k, det, nxx.view(0, 11), nyy.view(0, 11), extra=2)
    arith.multiply_unsigned(k, product, axy, axy)
    k.sub(det, product)
    trace, gate_test = k.f(TRACE), k.f(GATE_TEST)
    k.op_ext(ALU_MOV, trace, nxx).op_ext(ALUOps.ADD, trace, nyy)
    k.op_ext(ALUOps.SUB, det, trace, into=gate_test).subi(gate_test, 1)
    k.not_(k.f(GATE), gate_test.view(23, 1))
    # num_u = n_xy n_yt - n_yy n_xt and num_v = n_xy n_xt - n_xx n_yt: (|n_xy| |b|, sign) then minus (|c| n_d, sign)
    sign_bit = NORM_BITS - 1
    for num, b_mag, b, c_mag, c, d in ((NUM_U, ayt, nyt, axt, nxt, nyy), (NUM_V, axt, nxt, ayt, nyt, nxx)):
        out = k.f(num)
        _signed_product(k, out, axy, b_mag, nxy.view(sign_bit, 1), b.view(sign_bit, 1), sign)
        arith.multiply_unsigned(k, product, c_mag, d.view(0, 11), extra=1)
        arith.negate_where(k, product, c.view(sign_bit, 1))
        k.sub(out, product)
    return k


def divide(numerator: Field, quotient: Field) -> PyrKernel:
    """quotient = clip(sign(num) (|num| << 7) / det, +-128), 0 where not gate (9-plane signed Q.7).

    Non-restoring division with DIVSTEP (``Rd += det`` where Rd < 0, else ``Rd -= det``): the dividend |num| << 7
    sits in a 32-plane window; step k works on the 24-plane window starting k planes up, for k = 6 .. 0, and
    quotient bit k is NOT the sign of window k after its step (one 7-plane NOT reads the seven sign planes at once).
    Where |num| >= det the quotient would exceed one unit: one three-address SUB (|num| - det into clip_test) gives
    that test, and the quotient is set to 128 there. Then the sign of num, then 0 where the system is not used.
    """
    k = PyrKernel(f"divide_{quotient.name}")
    num, q = k.f(numerator), k.f(quotient)
    det, rem, clip = k.f(DET), k.f(REMAINDER), k.f(CLIP_TEST)
    k.movi(rem.view(0, QF), 0).abs(rem.view(QF, 24), num).movi(rem.view(31, 1), 0)
    k.op_ext(ALUOps.SUB, rem.view(QF, 25), det, into=clip)            # clip_test = |num| - det
    for step in range(QF - 1, -1, -1):
        k.divstep(rem.view(step, DET_BITS + 2), det)
    k.not_(q.view(0, QF), rem.view(DET_BITS + 1, QF))
    k.movi(q.view(QF, 2), 0)
    with k.where(clip.view(24, 1), inverted=True):                   # |num| >= det: one unit
        k.movi(q, Q_CLIP)
    with k.where(num.view(23, 1)):                                    # num < 0: negate
        k.xori(q, 511).addi(q, 1)
    with k.where(k.f(GATE), inverted=True):
        k.movi(q, 0)
    return k
