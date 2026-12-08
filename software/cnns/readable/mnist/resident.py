"""What the host writes into the MNIST CNN's PEs once, before the first digit: masks, FC weights and zero planes.

Where the FC layer's inputs live. After pooling, channel ``c``'s 8 x 8 map sits at the top-left PE of every 4 x 4
block. The CONV kernel then moves it to PE ``(4 py + jy, 4 px + jx)`` of block ``(py, px)``, with
``(jy, jx) = divmod(c % 16, 4)``, and keeps it in slot ``s = c // 16`` of ``fc_inputs``. So the PE at ``(y, x)`` holds,
in slot ``s``, the pooled value of channel ``16 s + 4 (y % 4) + (x % 4)`` at position ``(y // 4, x // 4)``, which is FC
input number ``f = 64 c + 8 py + px`` (the reference flattens in (channel, row, column) order).

The FC weights are ternary. For output ``o`` and slot ``s`` the host writes two one-bit masks: where the weight of the
PE's input is +1, and where it is -1 (zero weights are in neither). The CONV weights are not here: they are in the
instruction stream (``conv_plan``).
"""

from __future__ import annotations

import numpy as np
from cnn_common import SIDE, value_planes

from .layout import CLASSES, IMAGE, POOL, SLOTS, Layout

ROW, COL = np.mgrid[0:SIDE, 0:SIDE]
IN_DIGIT = (ROW < IMAGE) & (COL < IMAGE)


def fc_input_index(slot: int) -> np.ndarray:
    """(60, 60): the FC input number each PE holds in ``slot`` (0 outside the digit)."""
    channel = 16 * slot + POOL * (ROW % POOL) + COL % POOL
    feature = channel * (IMAGE // POOL) ** 2 + (ROW // POOL) * (IMAGE // POOL) + COL // POOL
    return np.where(IN_DIGIT, feature, 0)


def block_mask(j: int) -> np.ndarray:
    """PEs at offset ``divmod(j, 4)`` inside every 4 x 4 block of the digit."""
    return (ROW % POOL == j // POOL) & (COL % POOL == j % POOL) & IN_DIGIT


def planes(layout: Layout, w_fc: np.ndarray) -> dict[int, np.ndarray]:
    """{plane: (60, 60) 0/1} for every resident plane. ``w_fc``: the FC weights (10, 4096) in {-1, 0, +1}."""
    w_fc = np.asarray(w_fc, dtype=np.int64)
    values: dict[str, np.ndarray] = {}
    for j in range(POOL * POOL):
        values[f"block_mask_{j // 4}{j % 4}"] = block_mask(j)
    values["region"] = IN_DIGIT
    for o in range(CLASSES):
        for s in range(SLOTS):
            w = np.where(IN_DIGIT, w_fc[o, fc_input_index(s)], 0)
            values[f"fc_plus_{o}_{s}"] = w > 0
            values[f"fc_minus_{o}_{s}"] = w < 0
    out: dict[int, np.ndarray] = {}
    for name in layout.resident:
        f = layout[name]
        v = values.get(name, np.zeros((SIDE, SIDE), dtype=np.int64))   # every other resident field starts at zero
        for k, plane in enumerate(value_planes(v, f.bits)):
            out[f.start + k] = plane
    return out
