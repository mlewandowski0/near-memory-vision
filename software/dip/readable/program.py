"""One DIP frame as the board runs it: the command list, its 65 kernel launches, and the host's steps around it.

The host does very little per frame (io-boost path, ``software/dip/cereals/main.cpp``, ``dip_iob::Path``):

1. it uploads this frame's search-code kernel ``k_sdesc(s)`` (25 words, over AXI-Lite) into its fixed slot;
2. it starts the frame's command list, which the accelerator runs on its own: 16 FETCH.CHIP (the fetch engine copies
   the polyphase sub-image of each region from the raw 240 x 240 frame in the on-chip store into an input frame
   slot), 65 LAUNCH (kernels), 2 sparse UNLOAD.DRAM (the feature records to host memory), END;
3. it decodes the sparse records into the 240 x 240 feature plane.

Meanwhile the next frame's 57,600 bytes are DMA'd into the store (double-buffered). Nothing else crosses the array
boundary: DESC, F and BM stay in the array from frame to frame.

The layout stage (dilation steps) does not touch the image planes, so the list interleaves it with the 16 input
loads: about two layout kernels before each LDG, so that the fetch engine fills a slot while the array dilates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from cereals import Kernel

import kernels as K
from layout import N, R, V

#: The official search code is a +1 counter c. Ray i of this program samples the official ray RAY_OF_OFFICIAL[i];
#: the official value bit (7 - ray) means "sample > centre", the complement of our bit i ("centre >= sample").
RAY_OF_OFFICIAL = (6, 2, 0, 4, 7, 5, 1, 3)
COUNTER_START = 0       #: S10's counter start: frame t (1-based) uses c = t
FRAME_SLOTS = 3         #: input frame slots of the v1 image: three FETCH.CHIP run ahead of their LDGs


def search_code(counter: int) -> int:
    """The frame's 8-bit search code from the official counter value (``ctr_code`` in ``main.cpp``)."""
    return sum((1 - ((counter >> (7 - RAY_OF_OFFICIAL[i])) & 1)) << i for i in range(8))


def search_code_of_frame(frame: int, start: int = COUNTER_START) -> int:
    """The search code of the ``frame``-th frame (1-based) after a tracker start."""
    return search_code((start + frame) & 0xFF)


@dataclass(frozen=True)
class Command:
    """One command of the frame's command list."""

    op: str                     # FETCH.CHIP | LAUNCH | UNLOAD.DRAM | END
    stage: str = ""
    kernel: Kernel | None = None
    detail: str = ""


def layout_items() -> list[Kernel]:
    """The 33 layout kernels after k_start / k_sdesc: 20 descriptor-dilation steps, X1 = M, 12 exclusion steps."""
    items = [K.dilation_step(d, carry_descriptor=True) for d in K.step_order(K.LAYOUT_R)]
    items.append(K.k_m2_init())
    items += [K.dilation_step(d, carry_descriptor=False) for d in K.step_order(K.EXCL_R)]
    return items


def compute_kernels() -> list[tuple[str, Kernel]]:
    """The kernels after the input and the layout, with their stage. Tracking runs before the 5 x 5 maximum so
    that ISO is dead before the maximum needs its scratch planes (the 63-plane layout depends on this order)."""
    return [
        ("response", K.k_blur()), ("response", K.k_response()),
        ("isolation", K.k_isomax()), ("isolation", K.k_gate()),
        ("tracking", K.k_trk()), ("tracking", K.k_lmt_flags()), ("tracking", K.k_lmt()), ("tracking", K.k_track()),
        ("detection", K.k_mask_map()), ("detection", K.k_max()), ("detection", K.k_detect()),
        ("end and readback", K.k_end()),
    ]


def fetch(region: int) -> Command:
    ry, rx = divmod(region, R)
    return Command("FETCH.CHIP", "input", None,
                   f"region {region}: frame[{ry}::{R}, {rx}::{R}] (store base + {ry * N + rx}, row stride {R * N}, "
                   f"column step {R}) -> an input frame slot")


def frame_list(search: int) -> list[Command]:
    """The command list of one frame (``dip_iob::Path::build_frame_list``)."""
    cmds: list[Command] = []
    launch = lambda stage, kern: cmds.append(Command("LAUNCH", stage, kern))   # noqa: E731
    for r in range(FRAME_SLOTS):                         # fill the three frame slots first
        cmds.append(fetch(r))
    launch("layout", K.k_start())
    launch("layout", K.k_sdesc(search))
    lay = layout_items()
    done = 0
    for r in range(V):
        until = (r + 1) * len(lay) // V                 # about 33 / 16 layout kernels before each LDG
        for item in lay[done:until]:
            launch("layout", item)
        done = until
        launch("input", K.k_ldg(r))
        if r + FRAME_SLOTS < V:                         # LDG r frees its slot for the region three ahead
            cmds.append(fetch(r + FRAME_SLOTS))
    for item in lay[done:]:
        launch("layout", item)
    for stage, kern in compute_kernels():
        launch(stage, kern)
    for i in range((V + 7) // 8):
        launch("end and readback", K.k_stg_features(8 * i))
        cmds.append(Command("UNLOAD.DRAM", "end and readback", None,
                            "sparse: one 32-bit record {flags << 16 | PE index} per PE with a feature"
                            + (", last" if i == (V + 7) // 8 - 1 else "")))
    cmds.append(Command("END"))
    return cmds


def launches(search: int) -> list[tuple[str, str, Sequence[int]]]:
    """The launches of one frame as ``(stage, kernel name, instruction words)``, in execution order."""
    return [(c.stage, c.kernel.name, c.kernel.rtl_words()) for c in frame_list(search) if c.op == "LAUNCH"]


def tracker_start() -> list[Command]:
    """The init list, once per tracker start (outside the timed frame): clear every plane, load the border mask."""
    cmds = [Command("LAUNCH", "init", K.k_init())]
    for r in range(V):
        cmds.append(Command("FETCH.CHIP", "init", None, f"border-mask sub-image of region {r}"))
        cmds.append(Command("LAUNCH", "init", K.k_ldg_border(r)))
    cmds.append(Command("END"))
    return cmds


def descriptor_readback() -> list[Command]:
    """The checking-only descriptor readback (16 dense frames; not timed, not part of the output)."""
    cmds: list[Command] = []
    for r in range(V):
        cmds.append(Command("LAUNCH", "descriptor readback", K.k_stg_descriptor(r)))
        cmds.append(Command("UNLOAD.DRAM", "descriptor readback", None, f"dense frame of region {r}"))
    cmds.append(Command("END"))
    return cmds


#: What the host does around one frame's list, as plain data (inside the board's timed interval unless noted).
HOST_STEPS = (
    ("arm the output DMA", "rx_arm"),
    ("start the store DMA of frame t + 1", "57,600 B into the other input buffer of the store, overlapping the list"),
    ("upload k_sdesc(s)", "25 words over AXI-Lite into its fixed instruction-memory slot"),
    ("start the frame's command list", "84 commands: 16 FETCH.CHIP, 65 LAUNCH, 2 UNLOAD.DRAM, END"),
    ("wait for the list and the store DMA", ""),
    ("receive the sparse records", "with the cache invalidate of the receive buffer"),
    ("decode the records into the 240 x 240 feature plane", "memset + one byte per feature"),
)
