"""The PE memory map of the measured PyrLK program: every named field, its planes, width and lifetime.

How the 180 x 180 frames sit in a 60 x 60 array
-----------------------------------------------
Each PE holds one 3 x 3-pixel *block* of every frame (virtual patching with R = 3). The nine pixels of a block are
the nine *regions* of the PE's memory: region r holds pixel (r // 3, r % 3) of the block, and every region is
``REGION_PLANES`` = 111 bit planes long, so the nine regions fill planes 0 .. 998 of the 1,024. A value that exists
once per *pixel* (the frames, the warped frame, the warp codes) is stored at the same *region-relative* offset in
every region: pixel field ``f`` of region r is at plane ``r * 111 + f.offset``. A loop over the regions is then one
hardware REPEAT with a destination and source stride of 111.

A value that exists once per *PE* (once per block: the coarse pyramid levels, the five Lucas-Kanade sums, the 2 x 2
solve, the flow field) needs one copy only. It is put at an absolute plane inside the parts of some region that the
pixel fields of the current stage leave free: "chunk A" (region-relative planes 16 .. 60), "chunk Q" (71 .. 80) and
"chunk B" (81 .. 110) of region r. ``chunk_a(r, k)`` is plane k of region r's chunk A, and so on.

So one plane can hold different values at different stages: chunk A of region 0 holds the warp codes of the fine
level (pixel fields at offsets 16 .. 25), and, at other times, the first LK sum or the coarse warp's row gather. The
C++ generator (``software/pyrlk/cereals/kernels.hpp`` and ``lk_kernels.hpp``) keeps them apart with static_asserts;
here every field records its planes, and a kernel registers each field it uses with the KernelBuilder, which refuses
two overlapping registers in one kernel. The one exception, a scratch field reusing another's planes later in the
same kernel, is declared and listed (``PyrKernel.reuses``; ``test_identity.py`` pins it).

This file is data: the only place a plane number appears. Each field keeps the C++ name (``cpp``) so a reader can
find it in the generator. Kinds (``FIELD_KINDS`` of ``readable.figures``):

- ``persistent``  kept from one output to the next (the previous frame);
- ``input``       written by LDG (the new frame);
- ``output``      read out by STG (the flow field, which also carries the result from stage to stage);
- ``transient``   scratch, rewritten stage by stage.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Pixels per PE along each axis (virtual patching): a PE holds a 3 x 3 block, 9 regions.
R = 3
REGIONS = R * R
#: Planes per region (``RS`` in the C++ generator); 9 x 111 = 999 of the 1,024 planes.
REGION_PLANES = 111
#: The array: 60 x 60 PEs (10 x 10 patches of 6 x 6); frames are 3 x 60 = 180 px square.
PE_SIDE = 60
FRAME_SIDE = R * PE_SIDE

# region-relative start of the three per-PE chunks (C++: CA(r), Q(r), CB(r) = PB(r))
CHUNK_A, CHUNK_A_PLANES = 16, 45
CHUNK_Q, CHUNK_Q_PLANES = 71, 10
CHUNK_B, CHUNK_B_PLANES = 81, 30


def chunk_a(region: int, offset: int = 0) -> int:
    """Absolute plane ``offset`` of region ``region``'s chunk A (C++ ``CA(r) + offset``)."""
    assert 0 <= offset < CHUNK_A_PLANES
    return region * REGION_PLANES + CHUNK_A + offset


def chunk_q(region: int, offset: int = 0) -> int:
    """Absolute plane ``offset`` of region ``region``'s chunk Q (C++ ``Q(r) + offset``)."""
    assert 0 <= offset < CHUNK_Q_PLANES
    return region * REGION_PLANES + CHUNK_Q + offset


def chunk_b(region: int, offset: int = 0) -> int:
    """Absolute plane ``offset`` of region ``region``'s chunk B (C++ ``CB(r) + offset`` / ``PB(r) + offset``)."""
    assert 0 <= offset < CHUNK_B_PLANES
    return region * REGION_PLANES + CHUNK_B + offset


@dataclass(frozen=True)
class Field:
    """A named run of consecutive bit planes (least-significant bit first)."""

    name: str
    address: int        # absolute plane, or the region-relative offset of a per-pixel field
    bits: int
    kind: str           # persistent / input / output / transient
    doc: str
    cpp: str = ""       # the C++ generator's name
    per_pixel: bool = False
    signed: bool = False
    group: str = ""     # the stage that uses it (rows of the plane-map figure)

    def plane(self, region: int | None = None) -> int:
        """First absolute plane; per-pixel fields need the region."""
        if self.per_pixel:
            if region is None or not 0 <= region < REGIONS:
                raise ValueError(f"{self.name} is a per-pixel field: give its region (0..8)")
            return region * REGION_PLANES + self.address
        if region is not None:
            raise ValueError(f"{self.name} is a per-PE field: it has no region")
        return self.address

    def planes(self, region: int | None = None) -> range:
        start = self.plane(region)
        return range(start, start + self.bits)


def _pix(name, offset, bits, kind, doc, cpp, group, signed=False) -> Field:
    return Field(name, offset, bits, kind, doc, cpp, per_pixel=True, signed=signed, group=group)


def _pe(name, plane, bits, kind, doc, cpp, group, signed=False) -> Field:
    return Field(name, plane, bits, kind, doc, cpp, per_pixel=False, signed=signed, group=group)


T = "transient"

# ── per-pixel fields (region-relative offsets, one copy in each of the 9 regions) ─────────────────────────────────
FRAME_PREV = _pix("frame_prev", 0, 8, "persistent", "A: the previous frame (frame u), grey uint8", "F_S0", "frames")
FRAME_NEW = _pix("frame_new", 8, 8, "input", "B: the new frame (frame u + 1), grey uint8", "F_S1", "frames")
B_ROWS_SHIFTED = _pix("b_rows_shifted", 16, 8, T, "B moved by 3 Kv px along y (first half of the block shift)",
                      "F_BSY", "fine block shift")
SHIFT_HOP_ODD = _pix("shift_hop_odd", 42, 8, T, "block-shift chain: B moved by an odd number of PEs", "42",
                     "fine block shift")
SHIFT_HOP_EVEN = _pix("shift_hop_even", 50, 8, T, "block-shift chain: B moved by an even number of PEs", "50",
                      "fine block shift")
B_BLOCK_SHIFTED = _pix("b_block_shifted", 71, 8, T, "B moved by (3 Kv, 3 Ku) px, the block shift (both fine "
                       "iterations read it)", "F_BS", "fine block shift")
CODE_KY = _pix("code_ky", 16, 3, T, "per pixel: integer part of the y residual + 4 (2..6)", "F_KY", "fine warp")
CODE_KX = _pix("code_kx", 19, 3, T, "per pixel: integer part of the x residual + 4 (2..6)", "F_KX", "fine warp")
WEIGHT_WX = _pix("weight_wx", 22, 2, T, "per pixel: quarter-pixel weight along x (0..3)", "F_WX", "fine warp")
WEIGHT_WY = _pix("weight_wy", 24, 2, T, "per pixel: quarter-pixel weight along y (0..3)", "F_WY", "fine warp")
WARP_ROW0 = _pix("warp_row0", 26, 8, T, "y stage of the warp: B(y + ky)", "F_X0", "fine warp")
WARP_ROW1 = _pix("warp_row1", 34, 8, T, "y stage of the warp: B(y + ky + 1)", "F_X1", "fine warp")
B_WARPED4 = _pix("b_warped4", 61, 10, T, "4 x the bilinearly warped B (10 bits)", "F_BW4", "fine warp")

PIXEL_FIELDS = (FRAME_PREV, FRAME_NEW, B_ROWS_SHIFTED, CODE_KY, CODE_KX, WEIGHT_WX, WEIGHT_WY, WARP_ROW0, WARP_ROW1,
                SHIFT_HOP_ODD, SHIFT_HOP_EVEN, B_WARPED4, B_BLOCK_SHIFTED)

# ── per-PE fields that live through the whole output ──────────────────────────────────────────────────────────────
FIELD_U = _pe("field_u", chunk_b(3, 0), 12, "output", "the flow field, u component: 12-bit Q.7, bias 2048 = 16 px "
              "(level 2: bias 512; level 1 and fine: 2048)", "FU_", "flow field")
FIELD_V = _pe("field_v", chunk_b(3, 12), 12, "output", "the flow field, v component", "FV_", "flow field")
EDGE1 = _pe("edge1", chunk_b(3, 24), 4, T, "1 on the PE grid's top row / bottom row / left / right column "
            "(N, S, W, E)", "EDGE_", "flow field")
EDGE3 = _pe("edge3", chunk_b(5, 24), 4, T, "1 within 3 PEs of the top / bottom / left / right edge", "EDGE3_",
            "flow field")
ONES = _pe("ones", chunk_b(5, 28), 1, T, "constant 1: chained by NEWS it flags 'the neighbour exists'", "ONES_",
           "flow field")
ZERO24 = _pe("zero24", 24, 1, T, "plane 24, cleared before the read-back (the C++ calls it the STG zero source)",
             "ZERO_PLANE", "flow field")

# ── coarse pyramid images (chunk Q) ───────────────────────────────────────────────────────────────────────────────
A1 = _pe("a1", chunk_q(1), 10, T, "level 1 image of A: (sum of the 3 x 3 block) >> 3, 9 bits + a zero plane",
         "A1_", "coarse images")
B1 = _pe("b1", chunk_q(2), 10, T, "level 1 image of B", "B1_", "coarse images")
A2 = _pe("a2", chunk_q(3), 10, T, "level 2 image of A: (3 x 3 PE box of A1 + 4) >> 3, smoothed", "A2_",
         "coarse images")
B2 = _pe("b2", chunk_q(4), 10, T, "level 2 image of B", "B2_", "coarse images")
B_WARPED2 = _pe("b_warped2", chunk_q(7), 10, T, "2 x the warped coarse B image (BWC)", "BWC_", "coarse images")
B1_SHIFTED = _pe("b1_shifted", chunk_q(0), 10, T, "B1 moved per PE by the integer level-1 shift (K1v, K1u)", "BS1_",
                 "coarse images")

# ── the Lucas-Kanade solve (shared by the three levels) ──────────────────────────────────────────────────────────
SUM_XX = _pe("sum_xx", chunk_a(0), 26, T, "LK sum of ix * ix over the window", "SUMP(0)", "LK sums", True)
SUM_YY = _pe("sum_yy", chunk_a(1), 26, T, "LK sum of iy * iy", "SUMP(1)", "LK sums", True)
SUM_XY = _pe("sum_xy", chunk_a(2), 26, T, "LK sum of ix * iy", "SUMP(2)", "LK sums", True)
SUM_XT = _pe("sum_xt", chunk_a(3), 26, T, "LK sum of ix * it", "SUMP(3)", "LK sums", True)
SUM_YT = _pe("sum_yt", chunk_a(4), 26, T, "LK sum of iy * it", "SUMP(4)", "LK sums", True)
LK_SUMS = (SUM_XX, SUM_YY, SUM_XY, SUM_XT, SUM_YT)
OLD_GUARD_LOW = _pe("old_guard_low", chunk_a(7), 9, T, "zeroed by lk_init: guard planes of the deployed multiplier",
                    "TAZ", "LK sums")
OLD_GUARD_HIGH = _pe("old_guard_high", chunk_a(7, 19), 19, T, "zeroed by lk_init: guard planes of the deployed "
                     "multiplier", "TA + WG", "LK sums")

BOX_ROWS = _pe("box_rows", chunk_a(5), 26, T, "window sum: the row pass", "BT0", "window sums", True)
BOX_HOP_ODD = _pe("box_hop_odd", chunk_a(6), 26, T, "window sum: a sum moved by an odd number of taps", "BT1",
                  "window sums", True)
BOX_CHAIN = _pe("box_chain", chunk_a(7), 26, T, "window sum: NEWS chain temp", "BXT_", "window sums", True)
BOX_HOP_EVEN = _pe("box_hop_even", chunk_a(8), 26, T, "window sum: a sum moved by an even number of taps", "BXT2_",
                   "window sums", True)

NORM_MAX = _pe("norm_max", chunk_a(5), 26, T, "OR of the five |sums| (its leading bit = that of the largest)", "BT0",
               "normalisation")
NORM_PREFIX = _pe("norm_prefix", chunk_a(6), 34, T, "prefix OR: plane j = 1 if any bit j..25 of norm_max is set; "
                  "8 zero planes above", "BT1", "normalisation")
N_XX = _pe("n_xx", chunk_b(0, 0), 12, T, "sum_xx >> k (block floating point to 12 bits, >= 0)", "SXX_",
           "normalisation", True)
N_YY = _pe("n_yy", chunk_b(0, 12), 12, T, "sum_yy >> k", "SYY_", "normalisation", True)
N_XY = _pe("n_xy", chunk_b(1, 0), 12, T, "sum_xy >> k", "SXY_", "normalisation", True)
N_XT = _pe("n_xt", chunk_b(1, 12), 12, T, "sum_xt >> k", "SXT_", "normalisation", True)
N_YT = _pe("n_yt", chunk_b(2, 0), 12, T, "sum_yt >> k", "SYT_", "normalisation", True)

DET = _pe("det", chunk_a(0), 24, T, "n_xx n_yy - n_xy^2", "DET", "solve", True)
NUM_U = _pe("num_u", chunk_a(1), 24, T, "n_xy n_yt - n_yy n_xt", "NUMU", "solve", True)
NUM_V = _pe("num_v", chunk_a(2), 24, T, "n_xy n_xt - n_xx n_yt", "NUMV", "solve", True)
ABS_XY = _pe("abs_xy", chunk_a(3, 0), 12, T, "|n_xy|", "ASXY", "solve")
ABS_XT = _pe("abs_xt", chunk_a(3, 12), 12, T, "|n_xt|", "ASXT", "solve")
ABS_YT = _pe("abs_yt", chunk_a(3, 24), 12, T, "|n_yt|", "ASYT", "solve")
PRODUCT = _pe("product", chunk_a(4, 0), 24, T, "the second product of each 2 x 2 term", "TPV", "solve", True)
PRODUCT_SIGN = _pe("product_sign", chunk_a(4, 30), 1, T, "sign of a product, sign(a) ^ sign(b)", "TSG2", "solve")
TRACE = _pe("trace", chunk_a(6), 24, T, "n_xx + n_yy", "TRX", "solve")
GATE_TEST = _pe("gate_test", chunk_a(7), 24, T, "det - trace - 1 (>= 0 where the system is well conditioned)", "GG",
                "solve", True)
GATE = _pe("gate", chunk_a(5, 25), 1, T, "1 where det > trace: the solve is used, else q = 0", "GATE_", "solve")

REMAINDER = _pe("remainder", chunk_a(4), 32, T, "division: |num| << 7, then the running remainders", "DR",
                "division", True)
CLIP_TEST = _pe("clip_test", chunk_a(6), 25, T, "|num| - det (negative: no clipping)", "DCMP", "division", True)
Q_U = _pe("q_u", chunk_a(8, 0), 9, T, "Q.7 quotient u = clip(num_u * 128 / det, +-128)", "QU_", "division", True)
Q_V = _pe("q_v", chunk_a(8, 9), 9, T, "Q.7 quotient v", "QV_", "division", True)
Q_WIDE = _pe("q_wide", chunk_a(8, 18), 14, T, "a quotient sign-extended for the field update", "QUS_",
             "field updates", True)

# ── gradients and products ───────────────────────────────────────────────────────────────────────────────────────
GRADIENTS = _pe("gradients", chunk_b(7), 30, T, "ix (planes 0..9), iy (10..19), it (20..29), 10-bit signed each",
                "IX/IY/IT", "products", True)
GRAD_SCRATCH = _pe("grad_scratch", chunk_a(8, 29), 11, T, "gradient scratch: a shifted neighbour, 2 A, 4 A", "GS",
                   "products", True)
IT_COARSE = _pe("it_coarse", chunk_a(5), 11, T, "coarse temporal difference BWC - 2 A (11-bit signed)", "IT11_",
                "products", True)
CHAIN_TMP = _pe("chain_tmp", chunk_a(6), 10, T, "coarse gradient: NEWS chain temp, then the edge OR", "CHT_",
                "products")
ABS_IX_C = _pe("abs_ix_c", chunk_a(7, 0), 10, T, "coarse |ix|", "CAX", "products")
ABS_IY_C = _pe("abs_iy_c", chunk_a(7, 10), 10, T, "coarse |iy|", "CAY", "products")
ABS_IT_C = _pe("abs_it_c", chunk_a(7, 20), 11, T, "coarse |it|", "CAT", "products")
SIGN_C = _pe("sign_c", chunk_a(8), 1, T, "coarse product sign", "CTS", "products")
ABS_IX = _pe("abs_ix", chunk_a(5, 0), 10, T, "fine |ix|", "AX", "products")
ABS_IY = _pe("abs_iy", chunk_a(5, 10), 10, T, "fine |iy|", "AY", "products")
ABS_IT = _pe("abs_it", chunk_a(5, 20), 10, T, "fine |it|", "AT", "products")
PRODUCT_F = _pe("product_f", chunk_a(6, 0), 18, T, "one fine product", "PV", "products", True)
SIGN_F = _pe("sign_f", chunk_a(6, 20), 1, T, "fine product sign", "TSV", "products")

# ── general temps, smoothing and medians ─────────────────────────────────────────────────────────────────────────
TMP1 = _pe("tmp1", chunk_a(3, 10), 14, T, "general 14-plane temp", "TN1", "temps", True)
TMP2 = _pe("tmp2", chunk_a(4, 10), 14, T, "general 14-plane temp", "TN2", "temps", True)
TMP3 = _pe("tmp3", chunk_a(5, 10), 13, T, "13-plane temp (level-2 image)", "TCH", "temps")
TMP15 = _pe("tmp15", chunk_a(6, 10), 15, T, "15-plane temp (coarse warp blend)", "TW15", "temps", True)
ACC = _pe("acc", chunk_b(6, 12), 14, T, "14-plane accumulator", "ACC", "temps", True)
BLOCK_SUM = _pe("block_sum", chunk_b(4, 0), 12, T, "sum of a block's nine pixels (<= 2295)", "T1", "coarse images")
PIXEL_WIDE = _pe("pixel_wide", chunk_b(4, 12), 12, T, "one pixel zero-extended to 12 planes", "T2", "coarse images")
ONE_TMP = _pe("one_tmp", chunk_b(4, 0), 1, T, "constant 1 to be moved by NEWS", "T1", "flow field")
K_FLAGS_U = _pe("k_flags_u", chunk_b(4, 0), 8, T, "1 where Ku = -4, -3, -2, -1, 1, 2, 3, 4", "T1",
                "fine block shift")
K_FLAGS_V = _pe("k_flags_v", chunk_b(4, 12), 8, T, "1 where Kv = -4 .. 4 (not 0)", "T2", "fine block shift")
EQ_TMP = _pe("eq_tmp", chunk_b(4, 24), 4, T, "an equality flag (plane 0; planes 1..3 scratch)", "T3",
             "fine block shift")

FETCH_A = _pe("fetch_a", chunk_a(3, 10), 29, T, "neighbour fetch: chain temp [u 12 | 0 0 | v 12 | 0 0 | ones]",
              "SA_", "smoothing")
FETCH_LO = _pe("fetch_lo", chunk_a(4, 10), 29, T, "neighbour s PEs before: [u 12 | 0 0 | v 12 | 0 0 | exists]",
               "LO_", "smoothing")
FETCH_HI = _pe("fetch_hi", chunk_a(5, 10), 29, T, "neighbour s PEs after", "HI_", "smoothing")
MED_CENTRE = _pe("med_centre", chunk_a(6, 10), 13, T, "median: the centre value, 13 planes", "MC_", "smoothing")
MED_DIFF = _pe("med_diff", chunk_a(6, 23), 13, T, "median: a difference", "MD_", "smoothing", True)
MED_FLAGS = _pe("med_flags", chunk_a(7, 10), 4, T, "median: lo < c, c < hi, lo < hi, select lo", "MS_",
                "smoothing")

# ── coarse warp (level 1) ────────────────────────────────────────────────────────────────────────────────────────
CW_ROW0 = _pe("cw_row0", chunk_a(0, 0), 10, T, "coarse warp y stage: B(y + k)", "X0c", "coarse warp")
CW_ROW1 = _pe("cw_row1", chunk_a(0, 10), 10, T, "coarse warp y stage: B(y + k + 1)", "X1c", "coarse warp")
CW_YA = _pe("cw_ya", chunk_a(1, 0), 10, T, "x stage: row0(x + k)", "YAc", "coarse warp")
CW_YB = _pe("cw_yb", chunk_a(1, 10), 10, T, "x stage: row0(x + k + 1)", "YBc", "coarse warp")
CW_YC = _pe("cw_yc", chunk_a(1, 20), 10, T, "x stage: row1(x + k)", "YCc", "coarse warp")
CW_YD = _pe("cw_yd", chunk_a(1, 30), 10, T, "x stage: row1(x + k + 1)", "YDc", "coarse warp")
CW_DIFF = _pe("cw_diff", chunk_a(2, 0), 12, T, "yb - ya (12-bit signed)", "DDc", "coarse warp", True)
CW_R0 = _pe("cw_r0", chunk_a(2, 12), 13, T, "4 ya + wx (yb - ya)", "R0c", "coarse warp")
CW_R1 = _pe("cw_r1", chunk_a(2, 26), 13, T, "4 yc + wx (yd - yc)", "R1c", "coarse warp")
CW_FLAG = _pe("cw_flag", chunk_a(2, 39), 4, T, "equality flag of a 4-bit code", "FLGc", "coarse warp")
CW_D2 = _pe("cw_d2", chunk_a(5, 0), 14, T, "r1 - r0 (14-bit signed)", "D2c", "coarse warp", True)
CW_SUM = _pe("cw_sum", chunk_a(5, 14), 15, T, "4 r0 + wy (r1 - r0)", "SSc", "coarse warp")
CW_KU = _pe("cw_ku", chunk_a(3, 30), 4, T, "x integer code of the residual (0 .. 2 kmax)", "KCU", "coarse warp")
CW_WU = _pe("cw_wu", chunk_a(3, 34), 2, T, "x quarter weight", "WCU", "coarse warp")
CW_KV = _pe("cw_kv", chunk_a(3, 36), 4, T, "y integer code", "KCV", "coarse warp")
CW_WV = _pe("cw_wv", chunk_a(3, 40), 2, T, "y quarter weight", "WCV", "coarse warp")
CW_CHAIN = _pe("cw_chain", chunk_a(4, 0), 10, T, "gather chain: the image moved h PEs", "CHW_", "coarse warp")
CW_CHAIN2 = _pe("cw_chain2", chunk_a(4, 12), 10, T, "gather chain ping-pong temp", "CHW2_", "coarse warp")
K1U = _pe("k1u", chunk_b(0, 0), 4, T, "level-1 integer shift K1u + 6 (0..12)", "K1U6_", "coarse warp")
K1V = _pe("k1v", chunk_b(0, 4), 4, T, "level-1 integer shift K1v + 6", "K1V6_", "coarse warp")
RESIDUAL1 = _pe("residual1", chunk_b(1, 0), 12, T, "level-1 residual Fr = F - 128 K1", "FR_", "coarse warp")

# ── fine level: block shift, split into per-pixel codes, warp ───────────────────────────────────────────────────
K_U = _pe("k_u", chunk_b(0, 24), 4, T, "fine block shift Ku + 4 (0..8), kept for both iterations", "KU_",
          "fine block shift")
K_V = _pe("k_v", chunk_b(1, 24), 4, T, "fine block shift Kv + 4", "KV_", "fine block shift")
MINUS384K_U = _pe("minus384k_u", chunk_a(0, 26), 14, T, "-384 (Ku + 4), 14-bit signed", "CCU_", "fine split", True)
MINUS384K_V = _pe("minus384k_v", chunk_a(1, 26), 14, T, "-384 (Kv + 4)", "CCV_", "fine split", True)
RESID_CODE = _pe("resid_code", chunk_a(2, 26), 14, T, "clamp(T - 384 (K + 4), 256, 768) + 16: planes 7..9 = k + 4, "
                 "5..6 = quarter weight", "DT_", "fine split", True)
UPSAMPLED = _pe("upsampled", chunk_a(5, 10), 12, T, "the field upsampled at one region's pixel", "UT12_",
                "fine split")
ROW_ABOVE = _pe("row_above", chunk_b(5, 0), 12, T, "(3 F + F(y - 1) + 2) >> 2: the field for the block's top row",
                "RV0_", "fine split")
ROW_BELOW = _pe("row_below", chunk_b(5, 12), 12, T, "(3 F + F(y + 1) + 2) >> 2: for the bottom row", "RV2_",
                "fine split")
FQ_U = _pe("fq_u", chunk_b(6, 0), 5, T, "the PE's own quarter-rounded residual code, u", "FQ_U", "fine split")
FQ_V = _pe("fq_v", chunk_b(6, 5), 5, T, "the PE's own quarter-rounded residual code, v", "FQ_V", "fine split")
W_YA = _pe("w_ya", chunk_a(0, 26), 8, T, "warp x stage: row0(x + kx)", "YA", "fine warp")
W_YB = _pe("w_yb", chunk_a(0, 34), 8, T, "row0(x + kx + 1)", "YB", "fine warp")
W_YC = _pe("w_yc", chunk_a(1, 26), 8, T, "row1(x + kx)", "YC", "fine warp")
W_YD = _pe("w_yd", chunk_a(1, 34), 8, T, "row1(x + kx + 1)", "YD", "fine warp")
W_DIFF = _pe("w_diff", chunk_a(2, 26), 10, T, "yb - ya", "DD", "fine warp", True)
W_R0 = _pe("w_r0", chunk_a(3, 26), 11, T, "4 ya + wx (yb - ya)", "R0", "fine warp")
W_R1 = _pe("w_r1", chunk_a(4, 26), 11, T, "4 yc + wx (yd - yc)", "R1", "fine warp")
W_D2 = _pe("w_d2", chunk_a(5, 26), 12, T, "r1 - r0", "D2", "fine warp", True)
W_SUM = _pe("w_sum", chunk_a(6, 26), 14, T, "4 r0 + wy (r1 - r0)", "SS", "fine warp")
W_FLAG = _pe("w_flag", chunk_a(7, 26), 3, T, "equality flag of a 3-bit code", "FLG", "fine warp")


def all_fields() -> tuple[Field, ...]:
    """Every field of this module, in source order."""
    return tuple(v for v in globals().values() if isinstance(v, Field))
