"""One RETINE CNN inference on Cereals v1: the launches in order, the host's steps around them, and the data the
host prepares (the input frame, the resident planes).

    program = build()                       # from chip_head_to_head/weights/retine.npz
    program.launches                        # [Launch(stage, name, kernel, ...)] x 11
    program.command_list()                  # what the board's I/O subsystem runs for one digit
    program.input_frame(digit)              # the 60 x 60 frame the host DMAs for a 24 x 24 binary digit

Per digit the host packs the binary digit into 12 x 12 bytes (one byte per 2 x 2 block), DMAs the frame into the I/O
store and starts one command list: FETCH.CHIP of the frame, a LAUNCH per kernel, and after each of the two STG
launches an UNLOAD.DRAM of the 2 x 8-pixel window that holds the logits (cereals-benchmarks
``experiments/cnn_workloads/src/cereals/mnist_iob.cpp``). The resident planes are written once at start-up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from cnn_common import SIDE, Launch, logits_at_pe, read, weights

from . import kernels, layout, resident

NET = "retine"
#: The binary input digit's side (the 24 x 24 centre of an MNIST digit, binarised).
INPUT = 24


@dataclass(frozen=True)
class Program:
    layout: layout.Layout
    launches: tuple[Launch, ...]
    resident: dict[int, np.ndarray]
    params: dict

    def readable_launches(self) -> list[tuple[str, str, list[int]]]:
        return [(launch.stage, launch.name, launch.words) for launch in self.launches]

    @staticmethod
    def input_frame(digit: np.ndarray) -> np.ndarray:
        """Byte (Y, X) = sum over a, b of digit[2Y + a, 2X + b] << (2a + b): a 2 x 2 block of pixels per PE."""
        frame = np.zeros((SIDE, SIDE), dtype=np.uint8)
        half = INPUT // 2
        for a in range(2):
            for b in range(2):
                frame[:half, :half] |= np.asarray(digit[a::2, b::2], dtype=np.uint8) << (2 * a + b)
        return frame

    # ── where the results are, for the functional check ──────────────────────────────────────────────────────────
    def read_a1(self, fabric) -> np.ndarray:
        """(16, 11, 11): channel ``region_channel(I, J)`` at PEs (12 I + y, 12 J + x)."""
        v = read(fabric, self.layout["a1"])
        out = np.zeros((16, 11, 11), dtype=np.int64)
        for i in range(4):
            for j in range(4):
                r, c = resident.REGION * i, resident.REGION * j
                out[resident.region_channel(i, j)] = v[r:r + 11, c:c + 11]
        return out

    def read_a2(self, fabric) -> np.ndarray:
        """(24, 4, 4): channel L at local PE L of patch (oy, ox)."""
        v = read(fabric, self.layout["a2"])
        out = np.zeros((24, 4, 4), dtype=np.int64)
        for oy in range(4):
            for ox in range(4):
                out[:, oy, ox] = v[6 * oy:6 * oy + 6, 6 * ox:6 * ox + 6].reshape(36)[:24]
        return out

    def read_a3(self, fabric) -> np.ndarray:
        """(150,): output 30 h + L at local PE L of patch (2 h, 0)."""
        v = read(fabric, self.layout["a3"])
        return np.concatenate([v[12 * h:12 * h + 6, 0:6].reshape(36)[:30] for h in range(5)])

    def read_logits(self, fabric) -> np.ndarray:
        return logits_at_pe(read(fabric, self.layout["logits"], signed=True))

    def probes(self) -> dict[str, list[tuple[str, Callable]]]:
        """After which launch each result can be read (later launches re-use its planes), and how (names as in the
        reference ``nets.retine``)."""
        return {"conv1": [("a1", self.read_a1)], "conv2_reduce": [("a2", self.read_a2)],
                "fc1_reduce": [("a3", self.read_a3)], "fc2_out_hi": [("logits", self.read_logits)]}

    def command_list(self) -> list[tuple[str, str]]:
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
    """The measured program, from the trained integer weights (``w1`` .. ``w4``, 4-bit), the shared biases ``b1`` ..
    ``b3`` and shifts ``n1`` .. ``n3``."""
    p = params if params is not None else weights(NET)
    assert int(p.get("wb", 4)) == 4, "the measured network has 4-bit weights"
    lay = layout.build()
    widths = layout.accumulator_bits(p)
    for name, bits in widths.items():
        assert lay[name].bits == bits, f"{name}: layout has {lay[name].bits} planes, the weights need {bits}"
    b1, b2, b3 = (int(p[k]) for k in ("b1", "b2", "b3"))
    n1, n2, n3 = (int(p[k]) for k in ("n1", "n2", "n3"))
    launches = (
        kernels.load(lay),
        kernels.conv1(lay, b1, n1),
        kernels.conv2_gather(lay),
        kernels.conv2(lay),
        kernels.conv2_reduce(lay, b2, n2),
        kernels.fc1_distribute(lay),
        kernels.fc1(lay),
        kernels.fc1_reduce(lay, b3, n3),
        kernels.fc2(lay),
        *kernels.logits_out(lay),
    )
    return Program(lay, launches, resident.planes(lay, p), p)
