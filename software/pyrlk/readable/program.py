"""One output of the measured PyrLK program: the 157 kernel launches in order, and the host's part around them.

Read this file after ``layout.py``: it is the whole schedule (``run_unit`` of ``software/pyrlk/cereals/main.cpp``,
stream mode), and each kernel it names is a function of one of the ``kernels_*`` modules.

    input          the previous frame stays; the new frame enters region by region
    pyramid        level-1 and level-2 images, level-2 image smoothing
    level 2        one LK solve on the level-2 image (taps 3 PEs apart), median, 4 binomial rounds
    level 1 (x2)   warp B1 by the field, LK solve on the block image, median, 5 binomial rounds
    fine (x2)      block shift (once), per-pixel warp of B, block LK on the full frames, field update, 3 rounds
    output         the 24-plane field leaves as three byte frames

The host's part of one output (``main_iob.cpp``, the measured io-boost path) is one command list, plain data here
(``HOST_STEPS``): no host computation happens between the launches.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import kernels_fine as fine
import kernels_io as io
import kernels_lk as lk
import kernels_pyramid as pyramid
import kernels_smooth as smooth
from builder import PyrKernel
from layout import A1, A2, NUM_U, NUM_V, Q_U, Q_V, REGIONS

#: Binomial rounds after each solve, tap spacing per round (reference SCHED0 / SCHED1 / SCHED2).
SCHEDULE_FINE, SCHEDULE_LEVEL1, SCHEDULE_LEVEL2 = (1, 2, 3), (1, 2, 3, 4, 6), (3, 6, 9, 12)
#: The medians' outside value: the zero of the field at that level (level 2: 512; level 1: 2048).
MEDIAN_BIAS_LEVEL2, MEDIAN_BIAS_LEVEL1 = 4 << 7, 16 << 7
#: LK windows: (spacing in PEs, taps) for the fine level, level 1 and level 2.
WINDOW_FINE, WINDOW_LEVEL1, WINDOW_LEVEL2 = (1, 3), (1, 5), (3, 5)
#: Read-back: the 24 field planes leave as 3 frames of one byte per PE.
READBACK_FRAMES = 3

#: The host's part of one output, in order (the command list of ``main_iob.cpp``; 170 commands).
HOST_STEPS = (
    "store DMA (LOAD.DRAM) of the new 180 x 180 frame, 32,416 B, into the accelerator's URAM store",
    "LAUNCH shift_frames",
    "9 x (FETCH.CHIP of region r: frame[r // 3 :: 3, r % 3 :: 3], waiting for the whole frame; LAUNCH load_region_r)",
    "144 compute launches, back to back (no host work between them)",
    "3 x (LAUNCH store_field_byte_k; UNLOAD.DRAM of 3,600 B: byte k of every PE's 24-bit field)",
    "END; one output DMA of 10,800 B; the host unpacks the three bytes per PE into (Fu, Fv) uint16 records",
)


@dataclass(frozen=True)
class Launch:
    """One kernel launch: where it belongs (level, step) and what it runs."""

    index: int
    level: str        # input, pyramid, level 2, level 1 (1), level 1 (2), fine (1), fine (2), output
    step: str         # what the kernel does: products, window sums, solve, ...
    kernel: PyrKernel

    @property
    def name(self) -> str:
        return self.kernel.name


@lru_cache(maxsize=1)
def kernels() -> dict[str, PyrKernel]:
    """Every distinct kernel of a stream output, built once: 60 kernels (the C++ cache also holds the 9 pairs-mode
    loads of frame A, which a stream output does not launch)."""
    built = [io.shift_frames(), *(io.load_region(r) for r in range(REGIONS)), io.zero24(),
             *(io.store_field_byte(i) for i in range(READBACK_FRAMES)),
             pyramid.edges(), pyramid.block_images(), pyramid.level2_images(), pyramid.presmooth_in(),
             pyramid.presmooth_out(), pyramid.level2_warp(), pyramid.coarse_products(A2, 3),
             pyramid.coarse_products(A1, 1), pyramid.coarse_warp(), pyramid.field_level2(), pyramid.field_level1(),
             pyramid.handover_level2_to_level1(), pyramid.handover_level1_to_fine(),
             *(lk.window_sum(s, t) for s, t in (WINDOW_FINE, WINDOW_LEVEL1, WINDOW_LEVEL2)),
             lk.normalise(), lk.solve(), lk.divide(NUM_U, Q_U), lk.divide(NUM_V, Q_V), lk.lk_init(),
             smooth.smooth_blend(), smooth.median(3, MEDIAN_BIAS_LEVEL2), smooth.median(1, MEDIAN_BIAS_LEVEL1),
             *(smooth.smooth_fetch(axis, s) for axis in (0, 1)
               for s in sorted(set(SCHEDULE_FINE + SCHEDULE_LEVEL1 + SCHEDULE_LEVEL2))),
             fine.block_shift_codes(), fine.block_shift(0), fine.block_shift(1), fine.split(), fine.warp_rows(),
             fine.warp_columns(), fine.fine_products(), fine.field_fine()]
    return {k.name: k for k in built}


def schedule() -> list[tuple[str, str, str]]:
    """The launch order of one stream output as (level, step, kernel name): ``run_unit`` of main.cpp."""
    out: list[tuple[str, str, str]] = []

    def run(level: str, step: str, *names: str) -> None:
        out.extend((level, step, n) for n in names)

    def smoothing(level: str, spacings: tuple[int, ...]) -> None:
        for s in spacings:                                    # one round: y then x, each a fetch and a blend
            run(level, "smoothing and medians", f"smooth_fetch_y{s}", "smooth_blend", f"smooth_fetch_x{s}",
                "smooth_blend")

    def lk_solve(level: str, spacing: int, taps: int) -> None:
        run(level, "window sums", f"window_sum_{taps}x{taps}_s{spacing}")
        run(level, "normalisation", "normalise")
        run(level, "2 x 2 solve", "solve")
        run(level, "division", "divide_q_u", "divide_q_v")

    # input: the previous frame stays on the array; the new frame enters one region (one pixel of every block) at a time
    run("input", "input and output", "shift_frames", *(f"load_region_{r}" for r in range(REGIONS)))
    # the pyramid images; the level-2 image is smoothed with the field-smoothing kernels (one round, taps 3 PEs)
    run("pyramid", "pyramid images", "edges", "block_images", "level2_images", "presmooth_in")
    smoothing("pyramid", (3,))
    run("pyramid", "pyramid images", "presmooth_out")
    # level 2: one solve against B2 unwarped
    run("level 2", "warp and sampling", "level2_warp")
    run("level 2", "gradients and products", "coarse_products_s3")
    lk_solve("level 2", *WINDOW_LEVEL2)
    run("level 2", "field updates", "field_level2")
    run("level 2", "smoothing and medians", "median_s3")
    smoothing("level 2", SCHEDULE_LEVEL2)
    run("level 2", "field updates", "handover_l2_to_l1")
    # level 1: two solves, each after a warp of B1 by the current field
    for i in (1, 2):
        level = f"level 1 ({i})"
        run(level, "warp and sampling", "coarse_warp")
        run(level, "gradients and products", "coarse_products_s1")
        lk_solve(level, *WINDOW_LEVEL1)
        run(level, "field updates", "field_level1")
        run(level, "smoothing and medians", "median_s1")
        smoothing(level, SCHEDULE_LEVEL1)
    run("level 1 (2)", "field updates", "handover_l1_to_fine")
    # fine level: the block shift once, then two block-LK iterations
    run("fine (1)", "warp and sampling", "block_shift_codes", "block_shift_y", "block_shift_x")
    for i in (1, 2):
        level = f"fine ({i})"
        if i == 2:
            smoothing(level, SCHEDULE_FINE)
        run(level, "warp and sampling", "split", "warp_rows", "warp_columns")
        run(level, "gradients and products", "lk_init", "fine_products")
        lk_solve(level, *WINDOW_FINE)
        run(level, "field updates", "field_fine")
    smoothing("fine (2)", SCHEDULE_FINE)
    run("output", "input and output", "zero24", *(f"store_field_byte_{i}" for i in range(READBACK_FRAMES)))
    return out


def launches() -> list[Launch]:
    """The launches of one output with their kernels."""
    built = kernels()
    return [Launch(i, level, step, built[name]) for i, (level, step, name) in enumerate(schedule())]


def launch_words() -> list[tuple[str, str, list[int]]]:
    """(step, kernel name, words) per launch: the form ``readable.identity.check_launches`` compares."""
    words = {name: k.words() for name, k in kernels().items()}
    return [(launch.step, launch.name, words[launch.name]) for launch in launches()]
