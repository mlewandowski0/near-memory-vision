"""Where each layer of the RETINE CNN computes, and the weights the host writes into those PEs before the first digit.

Coordinates: PE (r, c) of the 60 x 60 array is in patch (r // 6, c // 6) at local index L = 6 (r % 6) + c % 6.

CONV1 (16 channels, 4 x 4, stride 2, on 24 x 24 -> 11 x 11)
    The array is cut into a 4 x 4 grid of 12 x 12 *regions* (the top-left 48 x 48 PEs). Region (I, J) computes channel
    ``region_channel(I, J)`` for all 11 x 11 output positions, one per PE. Its PEs hold that channel's 16 weights.
CONV2 (24 channels, 5 x 5 x 16, stride 2, on 11 x 11 -> 4 x 4)
    Quadrant (a, b) (24 x 24 PEs, 4 x 4 patches) holds four of the 16 CONV1 channels, ``4 (2 a + b) + s``. Patch
    (4 a + oy, 4 b + ox) computes output position (oy, ox) over those four channels: PE L < 24 of the patch computes
    output channel L, and holds that channel's 100 weights (4 channels x 25 window taps). The four quadrants' partial
    sums are added afterwards.
FC1 (384 -> 150)
    Patch (2 h + rr, cc), h < 5, rr < 2, cc < 8, handles input position (2 rr + cc // 4, cc % 4) of the 4 x 4 map; PE
    L < 30 computes the partial sum of output 30 h + L over the 24 channels of that position, and holds those 24
    weights. The 16 partial sums of each 2 x 8 block of patches are added into patch (2 h, 0).
FC2 (150 -> 10)
    The 150 PEs that hold an FC1 output hold that output's 10 weights.
"""

from __future__ import annotations

import numpy as np
from cnn_common import PATCH, SIDE, value_planes

from .layout import CONV2_INPUTS, FC1_INPUTS, FC2_OUTPUTS, WEIGHT_BITS, Layout

ROW, COL = np.mgrid[0:SIDE, 0:SIDE]
PATCH_ROW, PATCH_COL = ROW // PATCH, COL // PATCH
LOCAL = PATCH * (ROW % PATCH) + COL % PATCH

#: CONV1 region side: an 11 x 11 output plus one PE of margin.
REGION = 12
#: Side of a quadrant (2 x 2 regions).
QUADRANT = 2 * REGION


def region_channel(i: np.ndarray | int, j: np.ndarray | int):
    """The CONV1 channel that region (I, J) computes: quadrant (I // 2, J // 2) gets channels 4 q .. 4 q + 3."""
    return 4 * (2 * (i // 2) + j // 2) + 2 * (i % 2) + (j % 2)


def conv2_input(t: int) -> tuple[int, int, int]:
    """CONV2 input ``t`` of a patch: (window row i, window column j, channel slot s), t = 25 s + 5 i + j."""
    s, rest = divmod(t, 25)
    i, j = divmod(rest, 5)
    return i, j, s


# ── where each layer works ─────────────────────────────────────────────────────────────────────────────────────────
IN_REGIONS = (ROW < 4 * REGION) & (COL < 4 * REGION)
CONV1_OUT = IN_REGIONS & (ROW % REGION < 11) & (COL % REGION < 11)
CONV2_PE = (PATCH_ROW < 8) & (PATCH_COL < 8) & (LOCAL < 24)
FC1_PE = (PATCH_ROW < 10) & (PATCH_COL < 8) & (LOCAL < 30)
FC1_OUT = (PATCH_ROW % 2 == 0) & (PATCH_COL == 0) & (LOCAL < 30) & (PATCH_ROW < 10)


def patch_block(row: int, col_lo: int, col_hi: int) -> np.ndarray:
    """PEs of patch row ``row``, patch columns ``col_lo .. col_hi - 1``."""
    return (PATCH_ROW == row) & (PATCH_COL >= col_lo) & (PATCH_COL < col_hi)


def values(p: dict) -> dict[str, np.ndarray]:
    """The value (60, 60) of every resident field that is not zero, from the weights."""
    w1, w2, w3, w4 = (np.asarray(p[k], dtype=np.int64) for k in ("w1", "w2", "w3", "w4"))
    out: dict[str, np.ndarray] = {}

    channel = np.where(IN_REGIONS, region_channel(ROW // REGION, COL // REGION), 0)
    for ky in range(4):
        for kx in range(4):
            out[f"w1_{ky}{kx}"] = np.where(IN_REGIONS, w1[channel, 0, ky, kx], 0)

    for k in range(4):   # window expansion: rows (columns) 6k .. 6k + 4 of each quadrant
        out[f"row_mask{k}"] = (ROW % QUADRANT >= 6 * k) & (ROW % QUADRANT <= 6 * k + 4) & (ROW < 2 * QUADRANT)
        out[f"col_mask{k}"] = (COL % QUADRANT >= 6 * k) & (COL % QUADRANT <= 6 * k + 4) & (COL < 2 * QUADRANT)

    in_8x8 = (PATCH_ROW < 8) & (PATCH_COL < 8)
    quadrant = 2 * (ROW // QUADRANT) + COL // QUADRANT
    out_channel = np.where(CONV2_PE, LOCAL, 0)
    for t in range(CONV2_INPUTS):
        i, j, s = conv2_input(t)
        in_channel = np.where(in_8x8, 4 * quadrant + s, 0)
        out[f"w2_{t:03d}"] = np.where(CONV2_PE, w2[out_channel, in_channel, i, j], 0)

    rr, cc = PATCH_ROW % 2, PATCH_COL
    pos_y, pos_x = 2 * rr + cc // 4, cc % 4
    fc1_out = np.where(FC1_PE, 30 * (PATCH_ROW // 2) + LOCAL, 0)
    for t in range(FC1_INPUTS):
        feature = np.where(FC1_PE, t * 16 + pos_y * 4 + pos_x, 0)     # (channel, row, column) order
        out[f"w3_{t:02d}"] = np.where(FC1_PE, w3[fc1_out, feature], 0)

    out["fc1_out_mask"] = FC1_OUT
    held = np.where(FC1_OUT, 30 * (PATCH_ROW // 2) + LOCAL, 0)
    for k in range(FC2_OUTPUTS):
        out[f"w4_{k}"] = np.where(FC1_OUT, w4[k, held], 0)

    out["mask_r1_c0_3"] = patch_block(1, 0, 4)
    out["mask_r0_c4_7"] = patch_block(0, 4, 8)
    out["mask_r1_c4_7"] = patch_block(1, 4, 8)
    for h in range(5):
        out[f"mask_block{h}"] = ((PATCH_ROW == 2 * h) | (PATCH_ROW == 2 * h + 1)) & (PATCH_COL < 8)
    return out


def planes(layout: Layout, p: dict) -> dict[int, np.ndarray]:
    """{plane: (60, 60) 0/1} for every resident plane (weights in two's complement, least-significant plane first)."""
    assert all(np.asarray(p[k]).min() >= -(1 << (WEIGHT_BITS - 1)) and np.asarray(p[k]).max() < 1 << (WEIGHT_BITS - 1)
               for k in ("w1", "w2", "w3", "w4")), "weights must be 4-bit"
    v = values(p)
    out: dict[int, np.ndarray] = {}
    for name in layout.resident:
        f = layout[name]
        for k, plane in enumerate(value_planes(v.get(name, np.zeros((SIDE, SIDE), dtype=np.int64)), f.bits)):
            out[f.start + k] = plane
    return out

