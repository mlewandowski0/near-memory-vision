"""One MNIST CNN inference on Cereals v1: the launches in order, the host's steps around them, and the data the
host prepares (the input frame, the resident planes).

    program = build()                       # from chip_head_to_head/weights/bose2l.npz
    program.launches                        # [Launch(stage, name, kernel, ...)] x 5
    program.command_list()                  # what the board's I/O subsystem runs for one digit
    program.input_frame(digit)              # the 60 x 60 frame the host DMAs for a 32 x 32 digit

Per digit the host packs the digit into a frame, DMAs it into the I/O store and starts one command list: FETCH.CHIP
of the frame into the array's input buffer, a LAUNCH per kernel, and after each of the two STG launches an
UNLOAD.DRAM of the 2 x 8-pixel window that holds the logits (cereals-benchmarks
``experiments/cnn_workloads/src/cereals/mnist_iob.cpp``). The resident planes are written once at start-up and
are not part of the time per digit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from cnn_common import SIDE, Field, Launch, logits_at_pe, read, weights

from . import conv_plan, kernels, layout, resident

NET = "bose2l"


@dataclass(frozen=True)
class Program:
    plan: conv_plan.ConvPlan
    layout: layout.Layout
    launches: tuple[Launch, ...]
    resident: dict[int, np.ndarray]      # plane -> (60, 60) 0/1, written once before the first digit
    shift: int                           # n1 of the network

    def readable_launches(self) -> list[tuple[str, str, list[int]]]:
        """``[(stage, kernel name, words)]`` for ``readable.identity.check_launches``."""
        return [(launch.stage, launch.name, launch.words) for launch in self.launches]

    @staticmethod
    def input_frame(digit: np.ndarray) -> np.ndarray:
        """The 32 x 32 grey digit at the top-left of a zero 60 x 60 frame: one pixel per PE."""
        frame = np.zeros((SIDE, SIDE), dtype=np.uint8)
        frame[:layout.IMAGE, :layout.IMAGE] = digit
        return frame

    # ── where the results are, for the functional check ──────────────────────────────────────────────────────────
    def read_pool(self, fabric) -> np.ndarray:
        """(64, 8, 8): the pooled activations, from the four slots of ``fc_inputs`` (see ``resident``)."""
        f = self.layout["fc_inputs"]
        out = np.zeros((layout.CHANNELS, 8, 8), dtype=np.int64)
        for s in range(layout.SLOTS):
            slot = read(fabric, Field("slot", f.start + layout.ACT_BITS * s, layout.ACT_BITS, "transient", ""))
            for j in range(layout.POOL ** 2):
                out[16 * s + j] = slot[j // 4:layout.IMAGE:4, j % 4:layout.IMAGE:4]
        return out

    def read_logits(self, fabric) -> np.ndarray:
        return logits_at_pe(read(fabric, self.layout["logits"], signed=True))

    def probes(self) -> dict[str, list[tuple[str, Callable]]]:
        """After which launch each result can be read, and how (names as in the reference ``nets.bose2l``)."""
        return {"conv": [("pool", self.read_pool)], "fc_out_hi": [("logits", self.read_logits)]}

    def command_list(self) -> list[tuple[str, str]]:
        """The board's command list for one digit, as (command, what it does)."""
        cmds = []
        for launch in self.launches:
            if launch.frame:
                cmds.append(("FETCH.CHIP", "input frame from the I/O store into the array's input buffer"))
            cmds.append(("LAUNCH", f"kernel `{launch.name}` ({len(launch.words):,} words)"))
            if launch.unload:
                cmds.append(("UNLOAD.DRAM", "the 2 x 8-pixel window of the captured frame that holds the logits"))
        cmds.append(("END", "the host's list_wait returns"))
        return cmds


def build(params: dict | None = None) -> Program:
    """The measured program, from the trained integer weights (``w1`` the +-1 filters, ``w2`` the ternary FC
    weights, ``n1`` the shift after the convolution)."""
    p = params if params is not None else weights(NET)
    signs = np.asarray(p["w1"], dtype=np.int64)[:, 0].reshape(layout.CHANNELS, conv_plan.TAPS)
    plan = conv_plan.plan(signs)
    lay = layout.build(plan)
    shift = int(p["n1"])
    launches = (
        kernels.load(lay),
        kernels.conv(lay, plan, shift),
        kernels.fully_connected(lay),
        *kernels.logits_out(lay),
    )
    return Program(plan, lay, launches, resident.planes(lay, p["w2"]), shift)
