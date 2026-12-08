"""Run the readable program in the Python functional simulator and decode its output (the functional check).

The simulator (``cereals.FabricSimulator``, bit-exact for the instructions used here, XOP included) runs the 178
launches of one output in order, with the PE memory persisting from launch to launch as on the board. The host side
is replayed in plain NumPy:

* once, before any output (untimed on the board too): the constant planes of ``pixelrnn_m1.cpp`` (region, tile
  edges, compaction and block masks, and the four K planes of the recurrent convolutions), written directly;
* per round and packet p, the input frame that ``FETCH.CHIP`` delivers to the input slot: tile t's PE (y, x) gets
  the byte of the 2-bit codes of pixels (4y + p, 4x .. 4x + 3) of its frame, as ``pack.hpp`` / ``round_packet``
  pack it; it is staged right before ``ldg[p]``;
* after each ``stg_out[q]``, the 32 x 32 window at R of the capture buffer (what ``UNLOAD.DRAM`` sends), decoded
  into phase q of the 64 x 64 int8 output.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from cereals import FabricSimulator

import layout
import plans
from program import V1, Program

_R = slice(layout.REGION_ORIGIN, layout.REGION_ORIGIN + layout.REGION_SIDE)


def _compaction_writes(anchor: int, stage: int, i: int) -> bool:
    """Whether compaction stage ``stage`` (shift 2**stage towards the anchor) writes tile-relative position i."""
    s, j = 1 << stage, (15 - i if anchor else i)
    return any((k & s) and 2 * k - (k & (2 * s - 1)) == j for k in range(8))


def k_value(weights: Sequence[int], conv: int, y: int, x: int, q: int) -> int:
    """K of recurrent convolution ``conv`` (16..19) at PE (y, x), phase q: the sum of the in-image weights."""
    if not layout.in_region(y, x):
        return 0
    w = plans.recurrent_weights(weights, conv)
    py, px = 2 * (y - layout.REGION_ORIGIN) + (q & 1), 2 * (x - layout.REGION_ORIGIN) + (q >> 1)
    return sum(w[5 * ky + kx] for ky in range(5) for kx in range(5)
               if 0 <= py + ky - 2 < 64 and 0 <= px + kx - 2 < 64)


def constant_planes(weights: Sequence[int]) -> dict[int, np.ndarray]:
    """Every constant plane, keyed by address (``m1::mask_bit`` and ``m1::k_value``)."""
    n = layout.SIDE
    y, x = np.mgrid[0:n, 0:n]
    ty, tx = y % layout.TILE, x % layout.TILE
    planes = {
        layout.FIELD["region"].start: np.vectorize(layout.in_region)(y, x),
        layout.NOT_TOP: ty != 0, layout.NOT_BOTTOM: ty != layout.TILE - 1,
        layout.NOT_LEFT: tx != 0, layout.NOT_RIGHT: tx != layout.TILE - 1,
    }
    for dim in (0, 1):
        for anchor in (0, 1):
            for stage in range(3):
                pos = tx if dim else ty
                planes[layout.compaction_mask(dim, anchor, stage)] = np.vectorize(
                    lambda i, a=anchor, s=stage: _compaction_writes(a, s, int(i)))(pos)
    for axis, coord in ((0, y), (1, x)):
        for start in layout.block_starts(axis):
            planes[layout.block_mask(axis, start)] = (coord >= start) & (coord < start + 8)
    for conv in range(4):
        values = np.array([[[k_value(weights, 16 + conv, yy, xx, q) for q in range(4)] for xx in range(n)]
                           for yy in range(n)]) & 0x7F
        for q in range(4):
            base = layout.FIELD["k_constants"].start + 28 * conv + layout.CONV_BITS * q
            for bit in range(layout.CONV_BITS):
                planes[base + bit] = (values[:, :, q] >> bit) & 1
    return {address: np.asarray(p, dtype=np.int64) for address, p in planes.items()}


def codes(frame: np.ndarray) -> np.ndarray:
    """The 2-bit two's-complement code of the sign of each pixel: -1 -> 3, 0 -> 0, +1 -> 1."""
    return np.where(frame < 0, 3, np.where(frame > 0, 1, 0)).astype(np.uint8)


def input_packet(frames: dict[int, np.ndarray], packet: int) -> np.ndarray:
    """The 60 x 60 input frame of packet p: tile t holds pixel row 4y + p of its frame ``frames[t]``."""
    out = np.zeros((layout.SIDE, layout.SIDE), dtype=np.uint8)
    for tile, frame in frames.items():
        c = codes(frame)[packet::4, :].reshape(16, 16, 4)          # [y, x, k] = pixel (4y + p, 4x + k)
        byte = sum(c[:, :, k].astype(np.uint16) << (2 * k) for k in range(4)).astype(np.uint8)
        oy, ox = layout.tile_origin(tile)
        out[oy:oy + 16, ox:ox + 16] = byte
    return out


def run_sequence(program: Program, sequence: np.ndarray, fabric: FabricSimulator | None = None) -> np.ndarray:
    """The 64 x 64 int8 output of one 16-frame sequence (16 x 64 x 64 floats), computed by the readable program."""
    if fabric is None:
        fabric = FabricSimulator(V1, trace=False)
        for address, plane in constant_planes([int(v) for v in program.weights]).items():
            fabric.backend.set_register_content_ints_grid(address, 1, plane.tolist())
    output = np.zeros((64, 64), dtype=np.int8)
    rounds = [dict(zip(program.rounds[0], sequence[:7])), dict(zip(program.rounds[1], sequence[7:]))]
    for launch in program.launch_list():
        name = launch.kernel.name
        if name.startswith("ldg["):
            fabric.backend.load_input(input_packet(rounds[launch.round], int(name[4])))
        fabric.load(launch.kernel)
        fabric.run()
        if name.startswith("stg_out"):
            q = int(name[-2])
            raw = fabric.read_output()[_R, _R].astype(np.int16) & 0x7F
            output[(q & 1)::2, (q >> 1)::2] = np.where(raw >= 64, raw - 128, raw)
    return output
