"""The coarse levels: the pyramid images, the coarse gradients, the coarse warp and the field updates.

The pyramid (all on the 60 x 60 PE grid, one value per PE)
----------------------------------------------------------
- level 1, one value per 3 x 3 block (one per PE): ``A1 = (sum of the block's 9 pixels) >> 3``, B1 likewise;
- level 2, the same grid smoothed: ``A2 = (3 x 3 PE box of A1 + 4) >> 3``, then one binomial round with taps 3 PEs
  apart (``kernels_smooth``). Level 2's gradients use neighbours 3 PEs away, so one level-2 step is 9 px.

Both coarse levels run the same Lucas-Kanade solve (``kernels_lk``) on per-PE products:

    it = BWC - 2 A          (BWC = 2 x B warped by the current field; 11-bit signed)
    ix = A(x + s) - A(x - s),  iy = A(y + s) - A(y - s)     (s = 3 on level 2, 1 on level 1; 0 near the edge)
    sum_xx = ix ix, sum_yy = iy iy, sum_xy = ix iy, sum_xt = ix it, sum_yt = iy it   (before the window)

Level 2 solves once against B2 unwarped; level 1 twice, each time after warping B1 by the current field: an exact
integer shift K1 (up to 6 PEs, by NEWS chains) and a bilinear quarter-unit residual (``coarse_warp``).

The field (``field_u`` / ``field_v``, 12 bits, Q.7: value / 128 units) carries the result from level to level:
level 2 writes 512 + q (bias 4 units); the hand-over gives level 1 its 2048 + 3 (F - 512) (one level-2 unit is 3
level-1 units), and level 1 hands the fine level 2048 + 3 (F1 - 2048), clipped to 12 bits.
"""

from __future__ import annotations

from cereals.program import Register

import arith
from builder import PyrKernel
from layout import (A1, A2, ABS_IT_C, ABS_IX_C, ABS_IY_C, ACC, B1, B1_SHIFTED, B2, B_WARPED2, BLOCK_SUM, CHAIN_TMP,
                    CW_CHAIN, CW_CHAIN2, CW_D2, CW_DIFF, CW_FLAG, CW_KU, CW_KV, CW_R0, CW_R1, CW_ROW0, CW_ROW1,
                    CW_SUM, CW_WU, CW_WV, CW_YA, CW_YB, CW_YC, CW_YD, EDGE1, EDGE3, FIELD_U, FIELD_V, FRAME_NEW,
                    FRAME_PREV, GRAD_SCRATCH, GRADIENTS, IT_COARSE, K1U, K1V, LK_SUMS, ONE_TMP, ONES, PIXEL_WIDE, Q_U,
                    Q_V, Q_WIDE, REGIONS, RESIDUAL1, SIGN_C, TMP1, TMP2, TMP3, TMP15, Field)

#: Q.7: a field value is 128 x the displacement in units of the level.
QF = 7
#: Level-2 field bias (4 units) and the level-1 / fine bias (16 units = 2048), as in the reference.
BIAS_L2, BIAS_L1 = 4 << QF, 16 << QF
#: Level-1 warp: integer PE shift K1 in [-6, 6], residual clamped to +-2 units around it (reference K1MAX, KMAX1).
K1_MAX, RESIDUAL_MAX = 6, 2


# ── setup and images ─────────────────────────────────────────────────────────────────────────────────────────────
def edges() -> PyrKernel:
    """The border flags of the PE grid: edge1 = 1 on the top row / bottom row / left / right column (N, S, W, E);
    edge3 = 1 within 3 PEs of that edge; ones = 1.

    A constant 1 moved by NEWS one (three) PEs from the north reads 0 exactly on the top row (top three rows),
    because NEWS fills with zeros beyond the edge; inverting gives the flag.
    """
    k = PyrKernel("edges")
    one, tmp = k.f(ONE_TMP), k.f(TMP1, bits=1)
    k.movi(one, 1).movi(k.f(ONES), 1)
    for i, (dy, dx) in enumerate(((-1, 0), (+1, 0), (0, -1), (0, +1))):     # N, S, W, E
        near, far = k.plane(EDGE1, i), k.plane(EDGE3, i)
        k.news_from(near, one, dy, dx).xori(near, 1)
        k.chain(far, one, tmp, 3 * dy, 3 * dx).xori(far, 1)
    return k


def block_images() -> PyrKernel:
    """a1 = (sum of A's 9 pixels in the block) >> 3, b1 likewise (9 bits; the 10th plane is a zero plane).

    The nine pixels of a block are the nine regions of the PE, so the sum is nine ADDs inside the PE, no NEWS: each
    pixel is zero-extended to the 12 planes of the sum (9 x 255 < 2^12) first.
    """
    k = PyrKernel("block_images")
    total, pixel = k.f(BLOCK_SUM), k.f(PIXEL_WIDE)
    for frame, image in ((FRAME_PREV, A1), (FRAME_NEW, B1)):
        k.movi(total, 0)
        for r in range(REGIONS):
            k.place(pixel, k.f(frame, r)).add(total, pixel)
        k.place(k.f(image), total.view(3, 9))
    return k


def level2_images() -> PyrKernel:
    """a2 = (3 x 3 PE box of a1 + 4) >> 3, b2 likewise (zero outside the array; 9 x 286 + 4 < 2^13).

    A separable box: the row sum (centre + east + west neighbour) in tmp1, then the column sum in tmp3. The second
    NEWS into tmp2 writes only 10 of its 13 planes: the 3 planes above are still zero from the first.
    """
    k = PyrKernel("level2_images")
    rows, nb, box = k.f(TMP1, bits=13), k.f(TMP2, bits=13), k.f(TMP3)
    for src, dst in ((A1, A2), (B1, B2)):
        image = k.f(src)
        k.place(rows, image)
        k.news_from(nb.view(0, 10), image, 0, +1).movi(nb.view(10, 3), 0).add(rows, nb)
        k.news_from(nb.view(0, 10), image, 0, -1).add(rows, nb)
        k.mov(box, rows)
        k.news_from(nb, rows, +1, 0).add(box, nb)
        k.news_from(nb, rows, -1, 0).add(box, nb)
        k.addi(box, 4)
        k.place(k.f(dst), box.view(3, 9))
    return k


def presmooth_in() -> PyrKernel:
    """field_u = a2, field_v = b2: the binomial round of level 2 is the field-smoothing kernel, so the two images are
    smoothed by moving them into the field's planes (values < 512 fit its 12 bits) and back (``presmooth_out``)."""
    k = PyrKernel("presmooth_in")
    k.place(k.f(FIELD_U), k.f(A2)).place(k.f(FIELD_V), k.f(B2))
    return k


def presmooth_out() -> PyrKernel:
    """a2 = field_u, b2 = field_v (10 planes each) after the smoothing round."""
    k = PyrKernel("presmooth_out")
    k.mov(k.f(A2), k.f(FIELD_U, bits=10)).mov(k.f(B2), k.f(FIELD_V, bits=10))
    return k


def level2_warp() -> PyrKernel:
    """b_warped2 = 2 x b2: level 2 solves once, against B unwarped."""
    k = PyrKernel("level2_warp")
    k.place(k.f(B_WARPED2), k.f(B2, bits=9), 1)
    return k


# ── coarse products ──────────────────────────────────────────────────────────────────────────────────────────────
def coarse_products(image: Field, spacing: int) -> PyrKernel:
    """The five LK products on a coarse level (``image`` = a2 with spacing 3, or a1 with spacing 1):

        it = b_warped2 - 2 a,  ix = a(x + s) - a(x - s),  iy = a(y + s) - a(y - s)   (ix = iy = 0 near the edge)
        sum_k = p_k for (ix ix, iy iy, ix iy, ix it, iy it), 26 planes

    |a| < 512 and |it| <= 1022, so the magnitudes are 9 (ix, iy) and 10 (it) bits: each product is an unsigned
    multiply of magnitudes, written straight into its 26-plane sum and negated where the signs differ (the window
    sum follows in ``kernels_lk.window_sum``).
    """
    k = PyrKernel(f"coarse_products_s{spacing}")
    a = k.f(image)
    it, scratch, chain = k.f(IT_COARSE), k.f(GRAD_SCRATCH), k.f(CHAIN_TMP)
    ix, iy = k.f(GRADIENTS, offset=0, bits=10), k.f(GRADIENTS, offset=10, bits=10)
    k.place(it, k.f(B_WARPED2))
    k.place(scratch, a.view(0, 9), 1)                                  # 2 a, 11 planes
    k.sub(it, scratch)
    left = scratch.view(0, 10)
    k.chain(left, a, chain, 0, -spacing).chain(ix, a, chain, 0, +spacing).sub(ix, left)
    k.chain(left, a, chain, -spacing, 0).chain(iy, a, chain, +spacing, 0).sub(iy, left)
    # zero the gradients where any +-s neighbour is outside the array (the OR of the four edge flags)
    near_edge, flags = chain.view(0, 1), EDGE1 if spacing == 1 else EDGE3
    k.mov(near_edge, k.plane(flags, 0))
    for i in range(1, 4):
        k.or_(near_edge, k.plane(flags, i))
    with k.where(near_edge):
        k.movi(ix, 0).movi(iy, 0)
    ax, ay, at = k.f(ABS_IX_C), k.f(ABS_IY_C), k.f(ABS_IT_C)
    k.abs(ax, ix).abs(ay, iy).abs(at, it)
    sign = k.f(SIGN_C)
    sign_ix, sign_iy, sign_it = ix.view(9, 1), iy.view(9, 1), it.view(10, 1)
    # (first factor, its width, second factor, signs): |ix|, |iy| < 2^9 and |it| < 2^10
    terms = ((ax, 9, ax, None), (ay, 9, ay, None), (ax, 9, ay, (sign_ix, sign_iy)), (at, 10, ax, (sign_it, sign_ix)),
             (at, 10, ay, (sign_it, sign_iy)))
    for total, (mag_a, width_a, mag_b, signs) in zip(LK_SUMS, terms):
        s = k.f(total)
        arith.multiply_unsigned(k, s, mag_a.view(0, width_a), mag_b.view(0, 9), extra=26 - width_a - 9)
        if signs:
            arith.sign_of_product(k, sign, *signs)
            arith.negate_where(k, s, sign)
    return k


# ── level-1 warp ─────────────────────────────────────────────────────────────────────────────────────────────────
def _k1_and_residual(k: PyrKernel, field: Register, k1: Register, residual: Register) -> None:
    """k1 = clip(floor((F - 2048 + 64) / 128), -6, 6) + 6 (4 planes) and residual = F - 128 (k1 - 6) (12 planes).

    F - 1984 in 13 signed planes (two SUBIs: the immediate is 10 bits), its planes 7.. are the floor of the
    division by 128; + 6, then the two clips by predicated MOVIs (the >= 13 test is a SUBI on a copy). Both the warp
    and the field update after the solve recompute it from the field, which is unchanged in between.
    """
    t1, t2 = k.f(TMP1), k.f(TMP2)
    k.place(t1.view(0, 13), field)
    k.subi(t1.view(0, 13), 1023).subi(t1.view(0, 13), 961)
    code, test = t2.view(0, 6), t2.view(6, 6)
    k.mov(code, t1.view(7, 6)).addi(code, K1_MAX)
    k.mov(test, code).subi(test, 2 * K1_MAX + 1).xori(t2.view(11, 1), 1)  # 1 where code >= 13
    with k.where(t2.view(11, 1)):
        k.movi(code, 2 * K1_MAX)
    with k.where(t2.view(5, 1)):                                          # negative: clip to 0
        k.movi(code, 0)
    k.mov(k1, code.view(0, 4))
    k.place(t1, field).addi(t1, 768)                                     # F + 768 - 128 k1 = F - 128 K1
    k.movi(t2, 0).mov(t2.view(7, 4), k1).sub(t1, t2)
    k.mov(residual, t1.view(0, 12))


def _residual_codes(k: PyrKernel, residual: Register, code: Register, weight: Register) -> None:
    """code = (clamp(Fr, 2048 +- 256) + 16 - 1792) >> 7 (0..4: k + 2) and weight = its planes 5..6 (quarter units)."""
    lo, hi = BIAS_L1 - (RESIDUAL_MAX << QF), BIAS_L1 + (RESIDUAL_MAX << QF)
    t1, t2 = k.f(TMP1, bits=13), k.f(TMP2, bits=13)
    arith.clamp(k, t1, residual, lo, hi, t2, k.f(ACC, bits=13))
    k.addi(t1, 16)
    k.movi_wide(t2, lo).sub(t1, t2)
    k.mov(code, t1.view(7, 4)).mov(weight, t1.view(5, 2))


def _gather_by_shift(k: PyrKernel, dst: Register, src: Register, k1: Register, axis: int) -> None:
    """dst(p) = src(p + K1(p)) along ``axis`` (0 = y, 1 = x) for the PE's own K1 in [-6, 6], zero outside.

    A running NEWS chain moves the whole image one PE per hop, in both directions; after hop h it is copied into
    dst where K1 == +h (then -h). Every PE pays for all 12 hops: the cost of a per-PE shift on a SIMD array.
    """
    flag = k.f(CW_FLAG)
    hops = (k.f(CW_CHAIN), k.f(CW_CHAIN2))
    k.mov(dst, src)
    for d in (+1, -1):
        current = src
        for h in range(1, K1_MAX + 1):
            nxt = hops[0] if h % 2 else hops[1]
            k.news_from(nxt, current, d if axis == 0 else 0, d if axis == 1 else 0)
            k.equals(flag, k1, K1_MAX + d * h)
            with k.where(flag.view(0, 1)):
                k.mov(dst, nxt)
            current = nxt


def _bilinear(k: PyrKernel, image: Register, spacing: int) -> None:
    """b_warped2 = 2 x bilinear(image) at the quarter-unit residual (codes cw_ku / cw_kv, weights cw_wu / cw_wv).

    Two-stage gather (``emit_cwarp_gather``): rows y + s k and y + s (k + 1) for the PE's code k (a NEWS chain per
    candidate k, selected under the flag code == c), then columns, then the blend
    R0 = 4 Ya + wx (Yb - Ya), R1 likewise, S = 4 R0 + wy (R1 - R0), BWC = S >> 3. A product by a 2-bit weight is
    two predicated adds (bit 0: + D, bit 1: + 2 D).
    """
    flag, chain, chain2 = k.f(CW_FLAG), k.f(CW_CHAIN), k.f(CW_CHAIN2)
    row0, row1 = k.f(CW_ROW0), k.f(CW_ROW1)
    k.movi(row0, 0).movi(row1, 0)
    for c in range(2 * RESIDUAL_MAX + 1):
        step = c - RESIDUAL_MAX
        k.equals(flag, k.f(CW_KV), c)
        for row, offset in ((row0, step), (row1, step + 1)):
            k.chain(chain, image, chain2, spacing * offset, 0)
            with k.where(flag.view(0, 1)):
                k.mov(row, chain)
    taps = [k.f(t) for t in (CW_YA, CW_YB, CW_YC, CW_YD)]
    for t in taps:
        k.movi(t, 0)
    for c in range(2 * RESIDUAL_MAX + 1):
        step = c - RESIDUAL_MAX
        k.equals(flag, k.f(CW_KU), c)
        for tap, row, offset in zip(taps, (row0, row0, row1, row1), (step, step + 1, step, step + 1)):
            k.chain(chain, row, chain2, 0, spacing * offset)
            with k.where(flag.view(0, 1)):
                k.mov(tap, chain)
    diff, t1, wu, wv = k.f(CW_DIFF), k.f(TMP1, bits=13), k.f(CW_WU), k.f(CW_WV)
    for left, right, blend in ((taps[0], taps[1], k.f(CW_R0)), (taps[2], taps[3], k.f(CW_R1))):
        k.place(diff, right)
        k.place(t1.view(0, 12), left).sub(diff, t1.view(0, 12))           # D = right - left, 12-bit signed
        k.place(blend, left, 2)                                             # 4 left
        k.mov(t1.view(0, 12), diff).sext(t1.view(12, 1), diff)             # D sign-extended to 13
        with k.where(wu.view(0, 1)):
            k.add(blend, t1)
        with k.where(wu.view(1, 1)):
            k.add(blend.view(1, 12), diff)
    d2, total, wide = k.f(CW_D2), k.f(CW_SUM), k.f(TMP15)
    r0, r1 = k.f(CW_R0), k.f(CW_R1)
    k.place(d2, r1)
    k.place(k.f(TMP1, bits=14), r0).sub(d2, k.f(TMP1, bits=14))           # R1 - R0, 14-bit signed
    k.place(total.view(0, 15), r0, 2)
    k.mov(wide.view(0, 14), d2).sext(wide.view(14, 1), d2)
    with k.where(wv.view(0, 1)):
        k.add(total, wide)
    with k.where(wv.view(1, 1)):
        k.add(total.view(1, 14), wide.view(0, 14))
    k.mov(k.f(B_WARPED2), total.view(3, 10))


def coarse_warp() -> PyrKernel:
    """b_warped2 = 2 x B1 warped by the level-1 field (``level1_warp`` of the reference):

        K1 = clip(round((F - 2048) / 128), +-6)                       per axis, from the current field
        b1_shifted(p) = B1(p + (K1v, K1u))                             exact: rows by K1v, then columns by K1u
        b_warped2 = 2 x bilinear(b1_shifted) at clamp(F - 128 K1, +-2 units), in quarter units
    """
    k = PyrKernel("coarse_warp")
    residual = k.f(RESIDUAL1)
    _k1_and_residual(k, k.f(FIELD_U), k.f(K1U), residual)
    _residual_codes(k, residual, k.f(CW_KU), k.f(CW_WU))
    _k1_and_residual(k, k.f(FIELD_V), k.f(K1V), residual)
    _residual_codes(k, residual, k.f(CW_KV), k.f(CW_WV))
    # The rows-gathered B1 reuses the planes of the warp's first row (dead until the bilinear stage writes it).
    rows_gathered = k.f(CW_ROW0).view(0, 10, name="b1_rows_gathered")
    _gather_by_shift(k, rows_gathered, k.f(B1), k.f(K1V), axis=0)
    _gather_by_shift(k, k.f(B1_SHIFTED), rows_gathered, k.f(K1U), axis=1)
    _bilinear(k, k.f(B1_SHIFTED), spacing=1)
    return k


# ── field updates ────────────────────────────────────────────────────────────────────────────────────────────────
def _widen_quotient(k: PyrKernel, q: Register, bits: int) -> Register:
    """q_wide = q sign-extended to ``bits`` planes."""
    wide = k.f(Q_WIDE, bits=bits)
    k.mov(wide.view(0, 9), q).sext(wide.view(9, bits - 9), q)
    return wide


def field_level2() -> PyrKernel:
    """field = 512 + q per axis (level 2 solves from B unwarped)."""
    k = PyrKernel("field_level2")
    for field, q in ((FIELD_U, Q_U), (FIELD_V, Q_V)):
        f = k.f(field)
        wide = _widen_quotient(k, k.f(q), 13)
        k.movi_wide(f, BIAS_L2).add(f, wide.view(0, 12))
    return k


def field_level1() -> PyrKernel:
    """field = 128 K1 + qbase(F - 128 K1) + q per axis: the update after a solve against the shifted, warped B1.

    qbase is the residual clamped to +-2 units and rounded to a quarter unit (the position the warp sampled):
    (clamp(Fr) + 16) with its low 5 planes cleared. K1 is recomputed from the field, which the solve did not change.
    """
    k = PyrKernel("field_level1")
    lo, hi = BIAS_L1 - (RESIDUAL_MAX << QF), BIAS_L1 + (RESIDUAL_MAX << QF)
    residual = k.f(RESIDUAL1)
    t1, t2 = k.f(TMP1, bits=13), k.f(TMP2, bits=13)
    for field, q, k1 in ((FIELD_U, Q_U, K1U), (FIELD_V, Q_V, K1V)):
        f = k.f(field)
        wide = _widen_quotient(k, k.f(q), 13)
        _k1_and_residual(k, f, k.f(k1), residual)
        arith.clamp(k, t1, residual, lo, hi, t2, k.f(ACC, bits=13))
        k.addi(t1, 16).movi(t1.view(0, 5), 0)                              # quarter-rounded residual
        k.movi(t2, 0).mov(t2.view(7, 4), k.f(k1)).add(t1, t2)              # + 128 (K1 + 6)
        k.subi(t1, 768)                                                    # - 768: + 128 K1
        k.mov(f, t1.view(0, 12)).add(f, wide.view(0, 12))
    return k


def handover_level2_to_level1() -> PyrKernel:
    """field = 2048 + 3 (F - 512) = 3 F + 512, in place (no clip: 3 x 896 + 512 < 4096, as the reference)."""
    k = PyrKernel("handover_l2_to_l1")
    t1, t2 = k.f(TMP1, bits=13), k.f(TMP2, bits=13)
    for field in (FIELD_U, FIELD_V):
        f = k.f(field)
        k.place(t1, f).place(t2, f, 1).add(t1, t2).addi(t1, 512)
        k.mov(f, t1.view(0, 12))
    return k


def handover_level1_to_fine() -> PyrKernel:
    """field = clip(3 F - 4096, 0, 4095) = clip(2048 + 3 (F - 2048)): level-1 units (3 px) to pixels."""
    k = PyrKernel("handover_l1_to_fine")
    t1, t2 = k.f(TMP1), k.f(TMP2)
    for field in (FIELD_U, FIELD_V):
        f = k.f(field)
        k.place(t1, f).place(t2, f, 1).add(t1, t2)
        k.movi(t2, 0).movi(t2.view(12, 1), 1).sub(t1, t2)                  # - 4096 (14-bit signed)
        with k.where(t1.view(13, 1)):                                      # < 0: 0
            k.movi(t1, 0)
        with k.where(t1.view(12, 1)):                                      # >= 4096: 4095
            k.movi(t1.view(0, 10), 1023).movi(t1.view(10, 2), 3)
        k.mov(f, t1.view(0, 12))
    return k
