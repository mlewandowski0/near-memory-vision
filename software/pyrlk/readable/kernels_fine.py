"""The fine level: two block Lucas-Kanade iterations on the full 180 x 180 frames.

Every PE still produces one flow vector for its 3 x 3 block, but now from its nine pixels:

1. **Block shift (once).** From the field handed down by level 1, each block gets an integer shift
   ``K = clip(floor((F - 2048 + 192) / 384), +-4)`` blocks (384 = 3 px in Q.7). B is moved by (3 Kv, 3 Ku) px:
   since a block is a PE, that is K whole-PE NEWS hops (``block_shift_codes``, ``block_shift``), computed once
   for both iterations into ``b_block_shifted``.
2. **Per-pixel residual (``split``).** The 60 x 60 field is upsampled to the 180 x 180 pixels (the centre pixel of
   a block keeps the PE's value; the others blend 3:1 with the neighbouring PE, ``upsample`` of the reference), the
   block shift is removed, and the remainder, clamped to +-2 px, is split into an integer part and a quarter-pixel
   weight per pixel and axis (codes ``code_kx``, ``weight_wx``, ...).
3. **Warp (``warp_rows``, ``warp_columns``).** ``b_warped4 = 4 x bilinear(b_block_shifted)`` at those per-pixel
   positions: a gather by -2 .. +3 pixels per axis, each candidate offset selected under its code flag, then the
   blend with the quarter weights.
4. **Products (``fine_products``).** Per pixel: ix, iy = central differences of A, it = (b_warped4 - 4 A) >> 1
   (zero on the frame's outer 1-px ring); the five products are summed over the block's nine pixels inside the PE.
5. The 3 x 3 PE window, normalisation, solve and division (``kernels_lk``), then the field update ``field_fine``:
   F = 384 (K + 4) + (the PE's own quarter-rounded residual) + q, clipped to 12 bits.

A pixel offset of d along x reads region ``(r % 3 + d) mod 3`` of the same PE or of the neighbouring one
(``PyrKernel.pixel_from``), so the per-pixel work is a loop over the 9 regions written out in full (the region
decides which source region and whether a NEWS is needed).
"""

from __future__ import annotations

from cereals import ALUOps
from cereals.program import Register
from sim.simulator_ir import ALU_MOV

import arith
from builder import PyrKernel
from layout import (ABS_IT, ABS_IX, ABS_IY, ACC, B_BLOCK_SHIFTED, B_ROWS_SHIFTED, B_WARPED4, CODE_KX, CODE_KY, EDGE1,
                    EQ_TMP, FIELD_U, FIELD_V, FQ_U, FQ_V, FRAME_NEW, FRAME_PREV, GRAD_SCRATCH, GRADIENTS, K_FLAGS_U,
                    K_FLAGS_V, K_U, K_V, LK_SUMS, MINUS384K_U, MINUS384K_V, PRODUCT_F, Q_U, Q_V, Q_WIDE, REGIONS,
                    RESID_CODE, ROW_ABOVE, ROW_BELOW, SHIFT_HOP_EVEN, SHIFT_HOP_ODD, SIGN_F, TMP1, TMP2, UPSAMPLED,
                    W_D2, W_DIFF, W_FLAG, W_R0, W_R1, W_SUM, W_YA, W_YB, W_YC, W_YD, WARP_ROW0, WARP_ROW1, WEIGHT_WX,
                    WEIGHT_WY)

#: Fine block shift in [-4, 4] blocks (reference KMAXB); the code stored is K + 4.
K_MAX = 4
#: Residual window of the warp: clamp(T - 384 (K + 4), 256, 768) is the residual + 512, i.e. +-2 px (FMIN, FMAX).
RESID_LO, RESID_HI = 256, 768
FIELD_BITS = 12
EDGE_N, EDGE_S, EDGE_W, EDGE_E = range(4)


def _k_flag_index(code: int) -> int:
    """Plane of k_flags_* holding the flag K + 4 == code, for code in 0..8 except 4 (K = 0 needs no flag)."""
    return code if code < K_MAX else code - 1


# ── 1. block shift ───────────────────────────────────────────────────────────────────────────────────────────────
def block_shift_codes() -> PyrKernel:
    """k_u, k_v = K + 4 = the number of j in 1..8 with F - 320 >= 384 j (a ladder of 8 compare-and-count steps),
    then one flag plane per non-zero K for the shift: k_flags_*[i] = (K + 4 == code), 8 flags per axis."""
    k = PyrKernel("block_shift_codes")
    t1, t2 = k.f(TMP1), k.f(TMP2)
    for field, code in ((FIELD_U, K_U), (FIELD_V, K_V)):
        kk = k.f(code)
        k.place(t1, k.f(field)).subi(t1, 320)                          # E = F - 320, 14-bit signed
        k.movi(kk, 0)
        for _ in range(8):
            k.subi(t1, 384)
            k.mov(t2.view(0, 1), t1.view(13, 1)).xori(t2.view(0, 1), 1)  # E - 384 (j + 1) >= 0
            with k.where(t2.view(0, 1)):
                k.addi(kk, 1)
    eq = k.f(EQ_TMP)
    for code, flags in ((K_U, K_FLAGS_U), (K_V, K_FLAGS_V)):
        for c in range(2 * K_MAX + 1):
            if c == K_MAX:
                continue
            k.equals(eq, k.f(code), c)
            k.mov(k.plane(flags, _k_flag_index(c)), eq.view(0, 1))
    return k


def block_shift(axis: int) -> PyrKernel:
    """axis 0: b_rows_shifted = B moved by Kv blocks along y; axis 1: b_block_shifted = that moved by Ku along x.

    ``gather_axis(gather_axis(b, 3 Kv, 0), 3 Ku, 1)`` of the reference, exactly: dst = src where K = 0; a running
    NEWS chain of src (all 9 regions per hop, so a whole block moves) is copied into dst at hop h where K = +-h.
    """
    k = PyrKernel(f"block_shift_{'yx'[axis]}")
    src = k.f(B_ROWS_SHIFTED if axis else FRAME_NEW, 0)
    dst = k.f(B_BLOCK_SHIFTED if axis else B_ROWS_SHIFTED, 0)
    flags = K_FLAGS_U if axis else K_FLAGS_V
    hops = {1: k.f(SHIFT_HOP_ODD, 0), 0: k.f(SHIFT_HOP_EVEN, 0)}
    with k.each_region():
        k.mov(dst, src)
    for d in (+1, -1):
        current = src
        for h in range(1, K_MAX + 1):
            nxt = hops[h % 2]
            with k.each_region():
                k.news_from(nxt, current, d if axis == 0 else 0, d if axis == 1 else 0)
            with k.where(k.plane(flags, _k_flag_index(d * h + K_MAX))):
                with k.each_region():
                    k.mov(dst, nxt)
            current = nxt
    return k


# ── 2. per-pixel residual codes ──────────────────────────────────────────────────────────────────────────────────
def _blend(k: PyrKernel, dst: Register, centre: Register, neighbour: Register) -> None:
    """dst = (3 centre + neighbour + 2) >> 2 in a 14-plane accumulator (two XOP-widened adds instead of copies)."""
    acc = k.f(ACC)
    k.place(acc, centre, 1).addi(acc, 2)
    k.op_ext(ALUOps.ADD, acc, centre).op_ext(ALUOps.ADD, acc, neighbour)
    k.mov(dst, acc.view(2, FIELD_BITS))


def _neighbour_or_self(k: PyrKernel, out: Register, value: Register, dy: int, dx: int, edge: int) -> None:
    """out = value of the neighbouring PE at (dy, dx), or the PE's own value on that edge of the array."""
    k.news_from(out, value, dy, dx)
    with k.where(k.plane(EDGE1, edge)):
        k.mov(out, value)


def _residual_codes(k: PyrKernel, upsampled: Register, minus384k: Register) -> Register:
    """resid_code = clamp(upsampled - 384 (K + 4), 256, 768) + 16 (planes 7..9: integer + 4, 5..6: quarter weight).

    The sum goes to resid_code by a three-address ADD; the lower clamp test is a three-address SUBI into tmp1.
    """
    code, t1 = k.f(RESID_CODE), k.f(TMP1)
    k.op_ext(ALUOps.ADD, minus384k, upsampled, into=code)
    k.xop(into=t1).subi(code, RESID_LO)
    with k.where(t1.view(13, 1)):
        k.movi(code, RESID_LO)
    k.movi(t1, RESID_HI).sub(t1, code)
    with k.where(t1.view(13, 1)):
        k.movi(code, RESID_HI)
    k.addi(code, 16)
    return code


def split() -> PyrKernel:
    """Per pixel and axis: the warp's integer code and quarter weight from the 60 x 60 field and the block shift.

        T = upsample(F) at the pixel;  code = clamp(T - 384 (K + 4), 256, 768) + 16
        code_k* = code >> 7 (k + 4, 2..6),  weight_w* = (code >> 5) & 3,  fq_* = (own code) >> 5

    The upsample (reference ``upsample``): the block's middle row is the PE's F, the top and bottom rows blend 3:1
    with the PE above / below (row_above, row_below); then the same blend along x for the outer columns.
    """
    k = PyrKernel("split")
    t2 = k.f(TMP2)
    for code, minus384k in ((K_U, MINUS384K_U), (K_V, MINUS384K_V)):
        cc = k.f(minus384k)
        k.movi(cc, 0)
        k.movi(t2, 0).mov(t2.view(7, 4), k.f(code)).sub(cc, t2)           # - 128 (K + 4)
        k.movi(t2, 0).mov(t2.view(8, 4), k.f(code)).sub(cc, t2)           # - 256 (K + 4)
    neighbour = t2.view(0, FIELD_BITS)
    for field, minus384k, code_field, weight_field, fq in ((FIELD_U, MINUS384K_U, CODE_KX, WEIGHT_WX, FQ_U),
                                                          (FIELD_V, MINUS384K_V, CODE_KY, WEIGHT_WY, FQ_V)):
        f, cc = k.f(field), k.f(minus384k)
        code = _residual_codes(k, f, cc)
        k.mov(k.f(fq), code.view(5, 5))
        above, below = k.f(ROW_ABOVE), k.f(ROW_BELOW)
        _neighbour_or_self(k, neighbour, f, -1, 0, EDGE_N)
        _blend(k, above, f, neighbour)
        _neighbour_or_self(k, neighbour, f, +1, 0, EDGE_S)
        _blend(k, below, f, neighbour)
        upsampled = k.f(UPSAMPLED)
        for r in range(REGIONS):
            ry, rx = divmod(r, 3)
            row = (above, f, below)[ry]
            if rx == 1:
                k.mov(upsampled, row)
            else:
                _neighbour_or_self(k, neighbour, row, 0, rx - 1, EDGE_W if rx == 0 else EDGE_E)
                _blend(k, upsampled, row, neighbour)
            code = _residual_codes(k, upsampled, cc)
            k.mov(k.f(code_field, r), code.view(7, 3)).mov(k.f(weight_field, r), code.view(5, 2))
    return k


# ── 3. warp ──────────────────────────────────────────────────────────────────────────────────────────────────────
#: The integer codes run over k + 4 = 2..6, i.e. offsets -2 .. +2 (and +1 more for the second tap).
CODES = range(2, 7)


def warp_rows() -> PyrKernel:
    """warp_row0 = B(y + ky), warp_row1 = B(y + ky + 1) per pixel, from b_block_shifted (zero outside the frame).

    For each region and each candidate code c: flag = (code_ky == c), then the two candidate pixels are copied in
    under the flag. Every PE runs every candidate: 5 codes x 2 taps x 9 regions.
    """
    k = PyrKernel("warp_rows")
    flag = k.f(W_FLAG)
    for r in range(REGIONS):
        row0, row1 = k.f(WARP_ROW0, r), k.f(WARP_ROW1, r)
        k.movi(row0, 0).movi(row1, 0)
        for c in CODES:
            k.equals(flag, k.f(CODE_KY, r), c)
            for row, dy in ((row0, c - 4), (row1, c - 3)):
                with k.where(flag.view(0, 1)):
                    k.pixel_from(row, B_BLOCK_SHIFTED, r, dy, 0)
    return k


def warp_columns() -> PyrKernel:
    """b_warped4 = 4 x bilinear(B) per pixel: the x taps of the two rows, then the quarter-weight blend.

        Ya = row0(x + kx), Yb = row0(x + kx + 1), Yc / Yd from row1
        R0 = 4 Ya + wx (Yb - Ya),  R1 = 4 Yc + wx (Yd - Yc),  b_warped4 = (4 R0 + wy (R1 - R0)) >> 2

    The flag is formed by a three-address XORI (no copy of the code); the differences read the 8-bit taps
    zero-extended and the weighted adds read them sign-extended (XOP), instead of widening copies.
    """
    k = PyrKernel("warp_columns")
    flag = k.f(W_FLAG)
    taps = [k.f(t) for t in (W_YA, W_YB, W_YC, W_YD)]
    diff, d2, total = k.f(W_DIFF), k.f(W_D2), k.f(W_SUM)
    r0, r1 = k.f(W_R0), k.f(W_R1)
    for r in range(REGIONS):
        for t in taps:
            k.movi(t, 0)
        for c in CODES:
            k.xop(into=flag).xori(k.f(CODE_KX, r), c)                   # flag = code ^ c, three-address
            k.or_(flag.view(0, 1), flag.view(1, 1)).or_(flag.view(0, 1), flag.view(2, 1)).xori(flag.view(0, 1), 1)
            for tap, row, dx in zip(taps, (WARP_ROW0, WARP_ROW0, WARP_ROW1, WARP_ROW1), (c - 4, c - 3, c - 4, c - 3)):
                with k.where(flag.view(0, 1)):
                    k.pixel_from(tap, row, r, 0, dx)
        wx, wy = k.f(WEIGHT_WX, r), k.f(WEIGHT_WY, r)
        for left, right, blend in ((taps[0], taps[1], r0), (taps[2], taps[3], r1)):
            k.op_ext(ALU_MOV, diff, right).op_ext(ALUOps.SUB, diff, left)   # D = right - left (10-bit signed)
            k.place(blend, left, 2)                                          # 4 left (11 planes)
            with k.where(wx.view(0, 1)):
                k.op_ext(ALUOps.ADD, blend, diff, signed=True)
            with k.where(wx.view(1, 1)):
                k.add(blend.view(1, 10), diff)
        k.op_ext(ALU_MOV, d2, r1).op_ext(ALUOps.SUB, d2, r0)                 # R1 - R0 (12-bit signed)
        k.place(total, r0, 2)
        with k.where(wy.view(0, 1)):
            k.op_ext(ALUOps.ADD, total, d2, signed=True)
        with k.where(wy.view(1, 1)):
            k.op_ext(ALUOps.ADD, total.view(1, 13), d2, signed=True)
        k.mov(k.f(B_WARPED4, r), total.view(2, 10))
    return k


# ── 4. products ──────────────────────────────────────────────────────────────────────────────────────────────────
def _gradients(k: PyrKernel, r: int) -> tuple[Register, Register, Register]:
    """ix, iy, it of region r's pixel: ix = A(x + 1) - A(x - 1), iy likewise, it = (b_warped4 - 4 A) >> 1.

    it is computed in 11 planes spanning ix and the bottom of iy (both written later), then its planes 1..10 are
    copied up: a free shift right by one.
    """
    grads, scratch = k.f(GRADIENTS), k.f(GRAD_SCRATCH)
    ix, iy, it = grads.view(0, 10), grads.view(10, 10), grads.view(20, 10)
    wide = grads.view(0, 11)
    k.place(scratch, k.f(FRAME_PREV, r), 2)                              # 4 A (11 planes)
    k.place(wide, k.f(B_WARPED4, r)).sub(wide, scratch)
    k.mov(it, wide.view(1, 10))
    for diff, (dy, dx) in ((ix, (0, 1)), (iy, (1, 0))):
        k.pixel_from(scratch.view(0, 8), FRAME_PREV, r, -dy, -dx)
        k.movi(scratch.view(8, 2), 0)
        k.pixel_from(diff.view(0, 8), FRAME_PREV, r, dy, dx)
        k.movi(diff.view(8, 2), 0)
        k.sub(diff, scratch.view(0, 10))
    return ix, iy, it


def fine_products() -> PyrKernel:
    """sum_k += p_k over the block's 9 pixels for (ix ix, iy iy, ix iy, it ix, it iy), per region:

    the gradients (``_gradients``), zeroed on the outer 1-px ring of the frame (the region's pixel is on the ring
    only in the PEs of the array's border rows / columns: the edge1 flags), then each product of magnitudes
    (|ix|, |iy| <= 255: 8 x 8 bits; |it| <= 510: 9 x 8), negated where the signs differ, added sign-extended.
    """
    k = PyrKernel("fine_products")
    ax, ay, at = k.f(ABS_IX), k.f(ABS_IY), k.f(ABS_IT)
    product, sign = k.f(PRODUCT_F), k.f(SIGN_F)
    for r in range(REGIONS):
        ix, iy, it = _gradients(k, r)
        ry, rx = divmod(r, 3)
        ring = [EDGE_N] * (ry == 0) + [EDGE_S] * (ry == 2) + [EDGE_W] * (rx == 0) + [EDGE_E] * (rx == 2)
        for edge in ring:
            with k.where(k.plane(EDGE1, edge)):
                k.movi(ix, 0).movi(iy, 0)
        k.abs(ax, ix).abs(ay, iy).abs(at, it)
        sx, sy, st = ix.view(9, 1), iy.view(9, 1), it.view(9, 1)
        terms = ((ax, 8, ax, None), (ay, 8, ay, None), (ax, 8, ay, (sx, sy)), (at, 9, ax, (st, sx)),
                 (at, 9, ay, (st, sy)))
        for total, (a, width, b, signs) in zip(LK_SUMS, terms):
            wp = width + 8 + (1 if signs else 0)
            arith.multiply_unsigned(k, product, a.view(0, width), b.view(0, 8), extra=1 if signs else 0)
            if signs:
                arith.sign_of_product(k, sign, *signs)
                arith.negate_where(k, product.view(0, wp), sign)
            k.op_ext(ALUOps.ADD, k.f(total), product.view(0, wp), signed=bool(signs))
    return k


# ── 5. field update ──────────────────────────────────────────────────────────────────────────────────────────────
def field_fine() -> PyrKernel:
    """field = clip(384 (K + 4) + (fq << 5) + q, 0, 4095) per axis (14-plane signed sum)."""
    k = PyrKernel("field_fine")
    t1, t2, wide = k.f(TMP1), k.f(TMP2), k.f(Q_WIDE)
    for field, q, fq, code in ((FIELD_U, Q_U, FQ_U, K_U), (FIELD_V, Q_V, FQ_V, K_V)):
        k.movi(t1, 0).mov(t1.view(7, 4), k.f(code))                       # 128 (K + 4)
        k.movi(t2, 0).mov(t2.view(8, 4), k.f(code)).add(t1, t2)           # + 256 (K + 4)
        k.movi(t2, 0).mov(t2.view(5, 5), k.f(fq)).add(t1, t2)             # + fq << 5
        k.mov(wide.view(0, 9), k.f(q)).sext(wide.view(9, 5), k.f(q)).add(t1, wide)   # + q
        with k.where(t1.view(13, 1)):
            k.movi(t1, 0)
        with k.where(t1.view(12, 1)):
            k.movi(t1.view(0, 10), 1023).movi(t1.view(10, 2), 3)
        k.mov(k.f(field), t1.view(0, FIELD_BITS))
    return k
