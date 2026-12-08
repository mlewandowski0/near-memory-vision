"""One depth map: the ordered launches of the array program and the host's command list around them.

Read this file first: it is the whole program at a glance. Each entry of ``launches()`` is one kernel launch
(CMD_EXECUTE ... READY on the array), in the order the command list runs them for one depth map:

=====================  ========  ==================================================================================
stage                  launches  what happens
=====================  ========  ==================================================================================
focus                  162       clear; per focal slice, 4 lane loads and one slice update; the threshold
restrict               1         the 60 x 60 and 10 x 10 unary terms from the 120 x 120 measurements
10 x 10 (V = 1/36)     20 + 1    20 iterations, then the belief section alone (the means for the warm start)
10 -> 60 transfer      1         warm-start the 60 x 60 messages
60 x 60 (V = 1)        40 + 1    40 iterations, then the belief section alone
60 -> 120 transfer     1         warm-start the 120 x 120 messages
120 x 120 (V = 4)      5 + 1     5 iterations, then the belief section alone (the final means)
output                 4         one STG kernel per lane; the host streams each lane frame out
=====================  ========  ==================================================================================

The host does very little: it DMAs the 460,800-byte focal stack into the on-chip store, starts one command list,
and receives 14,400 bytes. The command list (``command_list()``) interleaves the launches with FETCH.CHIP commands,
which cut each 60 x 60 lane frame of a slice out of the stack into an input slot, and UNLOAD.DRAM commands, which
stream each output lane frame to DRAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from cereals import FabricConfig, Kernel

from . import focus, solve
from .layout import LANES

#: Iterations of the 10 x 10, 60 x 60 and 120 x 120 levels (``software/gbp_dff/README.md``, "Why these sizes").
ITERATIONS = (20, 40, 5)
#: The deployed image (60 x 60 PEs, 1,024 planes); the words do not depend on the configuration.
CONFIG = FabricConfig.cereals_v1()
IMAGE_SIDE, LANE_SIDE = 120, 60

# Stage names, as the report groups the launches.
FOCUS, RESTRICT, PATCH, PATCH_TO_NODES, NODES, NODES_TO_PIXELS, PIXELS, OUTPUT = (
    "focus", "restrict", "10x10 level (V=1/36)", "10->60 transfer", "60x60 level (V=1)", "60->120 transfer",
    "120x120 level (V=4)", "output")
STAGES = (FOCUS, RESTRICT, PATCH, PATCH_TO_NODES, NODES, NODES_TO_PIXELS, PIXELS, OUTPUT)


@lru_cache(maxsize=1)
def kernels() -> dict[str, Kernel]:
    """The 20 distinct kernels of the program, by name (built once)."""
    patch, nodes, pixels = solve.patch_level(), solve.node_level(), solve.pixel_level()
    out = {"focus.init": focus.init()}
    out |= {f"focus.load{lane}": focus.load(lane) for lane in range(4)}
    out |= {"focus.slice": focus.slice_update(), "focus.threshold": focus.threshold(), "restrict": solve.restrict()}
    for level in (patch, nodes, pixels):
        out[f"{level.name}.iteration"] = solve.level_kernel(level, messages=True)
        out[f"{level.name}.belief"] = solve.level_kernel(level, messages=False)
    out |= {"patch_to_nodes": solve.patch_to_nodes(), "nodes_to_pixels": solve.nodes_to_pixels()}
    out |= {f"store{lane}": solve.store(lane) for lane in range(4)}
    return out


@lru_cache(maxsize=1)
def _words() -> dict[str, tuple[int, ...]]:
    return {name: tuple(k.rtl_words(CONFIG)) for name, k in kernels().items()}


def launch_names(iterations: tuple[int, int, int] = ITERATIONS) -> list[tuple[str, str]]:
    """``(stage, kernel name)`` of every launch of one depth map, in order."""
    out = [(FOCUS, "focus.init")]
    for _slice in range(focus.SLICES):
        out += [(FOCUS, f"focus.load{lane}") for lane in range(4)]
        out.append((FOCUS, "focus.slice"))
    out += [(FOCUS, "focus.threshold"), (RESTRICT, "restrict")]
    for stage, level, n, transfer in ((PATCH, "patch_grid", iterations[0], (PATCH_TO_NODES, "patch_to_nodes")),
                                      (NODES, "nodes", iterations[1], (NODES_TO_PIXELS, "nodes_to_pixels")),
                                      (PIXELS, "pixels", iterations[2], None)):
        out += [(stage, f"{level}.iteration")] * n
        out.append((stage, f"{level}.belief"))
        if transfer:
            out.append(transfer)
    out += [(OUTPUT, f"store{lane}") for lane in range(4)]
    return out


def launches(iterations: tuple[int, int, int] = ITERATIONS) -> list[tuple[str, str, tuple[int, ...]]]:
    """``(stage, kernel name, instruction words)`` of every launch of one depth map (237 at 20 / 40 / 5)."""
    words = _words()
    return [(stage, name, words[name]) for stage, name in launch_names(iterations)]


# ── the host side ────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Command:
    """One 16-byte command of the io-boost command list (``hardware/fpga/linux/io_boost.hpp``)."""

    kind: str            # LAUNCH, FETCH.CHIP, UNLOAD.DRAM, END
    detail: str


def lane_fetch(slice_index: int, lane: int) -> tuple[int, int]:
    """FETCH.CHIP of lane (a, b) of one slice: (first store byte, watermark = last byte read + 1).

    The stack is raster, slice-major: pixel (y, x) of slice k is store byte 14,400 k + 120 y + x. Lane (a, b) is
    every second pixel of every second row from (a, b): row stride 240, column step 2, 60 x 60 bytes.
    """
    a, b = LANES[lane]
    base = slice_index * IMAGE_SIDE * IMAGE_SIDE + IMAGE_SIDE * a + b
    last = base + (LANE_SIDE - 1) * 2 * IMAGE_SIDE + (LANE_SIDE - 1) * 2
    return base, last + 1


def command_list(iterations: tuple[int, int, int] = ITERATIONS) -> list[Command]:
    """The command list of one depth map, as ``build_list`` in ``cereals/gbp_iob60_runner.cpp`` writes it.

    The watermark makes each FETCH wait only until its own bytes of the stack have arrived in the store, so the
    focus stage runs behind the store DMA instead of after it.
    """
    out: list[Command] = []
    names = iter(launch_names(iterations))
    for stage, name in names:
        if name.startswith("focus.load"):
            lane = int(name[-1])
            k = sum(1 for c in out if c.kind == "FETCH.CHIP") // 4
            base, need = lane_fetch(k, lane)
            out.append(Command("FETCH.CHIP", f"slice {k} lane {lane}: base {base}, row stride {2 * IMAGE_SIDE}, SX 2, "
                                             f"watermark {need}"))
        out.append(Command("LAUNCH", name))
        if stage == OUTPUT:
            out.append(Command("UNLOAD.DRAM", f"dense 60 x 60 lane frame{' (last)' if name == 'store3' else ''}"))
    out.append(Command("END", ""))
    return out


def host_steps() -> list[tuple[str, str]]:
    """The host's work per depth map (``cereals/README.md`` sections 4 and 5)."""
    stack = focus.SLICES * IMAGE_SIDE * IMAGE_SIDE
    return [
        ("store DMA", f"the {focus.SLICES} x {IMAGE_SIDE} x {IMAGE_SIDE} uint8 focal stack, {stack:,} B, from DRAM "
                      "into the on-chip store (MM2S)"),
        ("list start", "one command list (above), stored behind the stack once at start-up"),
        ("receive", f"{4 * LANE_SIDE * LANE_SIDE:,} B: four {LANE_SIDE} x {LANE_SIDE} lane frames back to back "
                    "(S2MM); lane 2a + b holds pixel (2y + a, 2x + b)"),
    ]
