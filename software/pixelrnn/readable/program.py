"""One output of PixelRNN on Cereals v1: the ordered launches and the host steps between them.

The board runs one output (one 16-frame sequence) as a stored *command list* (``pixelrnn_m1.cpp``,
``Path::build_update``): the fetch engine executes it without the host, launching each kernel in turn and pulling
input packets from the accelerator's store. The host only packs the frames into the store before and reads the
output after::

    LAUNCH reset
    round 0 (frames 0..6, 7 tiles):  4 x (FETCH.CHIP packet p ; LAUNCH ldg[p]) ; prepare ; taps[0..15] ; stage[0..15]
        frames 0..6:  move[t] ; copies ; conv16 ; conv17 ; gate ; update
                      (after frame 5: the 4 FETCH.CHIPs of round 1, into the free input slots)
    round 1 (frames 7..15, 9 tiles): 4 x LAUNCH ldg[p] ; prepare ; taps[0..15] ; stage[0..15]
        frames 7..15: as above; frame 15: ... gate ; conv18 ; conv19 ; save ; update
    4 x (LAUNCH stg_out[q] ; UNLOAD.DRAM of the 32 x 32 window at R)
    END

That is 178 launches. ``Program`` builds every kernel once (the deployed program installs 59 distinct ones for an
output) and ``launches()`` returns them in that order as ``(stage, kernel_name, words)``, the form
``readable.identity.check_launches`` compares with the recorded deployed run.

The weights are not in the code: they are read from the diagnostic bundle the deployed program uses
(``build/pixelrnn-packed/weights.i8``: 20 x 5 x 5 values of ±1, channels 0..15 of the CNN, then the recurrent
kernels 16..19), whose SHA-256 is recorded in ``software/common/data/README.md``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from cereals import FabricConfig, Kernel

from readable import paths

import kernels_cnn as cnn
import kernels_recurrence as rec
import layout
import plans

#: The bundle the deployed runner reads (``software/pixelrnn/cereals/README.md``, section 8).
BUNDLE = paths.REPO / "build" / "pixelrnn-packed"
#: SHA-256 of ``weights.i8`` (``software/common/data/README.md``, "Hashes").
WEIGHTS_SHA256 = "d001fb143bfaf21955417a14f1c9d768def65de76b25312179881e78bccf220e"
#: Round 1's FETCH.CHIPs follow this frame of round 0 (``Path::kRound1FetchAfter``).
ROUND1_FETCH_AFTER = 5
V1 = FabricConfig.cereals_v1()

#: Stage names of the report, in program order.
STAGES = ("reset", "input (LDG)", "prepare", "CNN taps", "staging", "move to R", "recurrent copies",
          "conv16 (x)", "conv17 (h)", "gate + update", "output (conv18/19, save)", "readout (STG)")


def load_weights(path: Path | None = None) -> np.ndarray:
    """The 500 binary weights, checked against the recorded hash."""
    path = path or BUNDLE / "weights.i8"
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHTS_SHA256:
        raise ValueError(f"{path} is not the deployed weights.i8 (SHA-256 differs)")
    weights = np.frombuffer(data, dtype=np.int8)
    if weights.size != 500 or not np.all(np.abs(weights) == 1):
        raise ValueError("expected 500 weights of +-1")
    return weights


@dataclass(frozen=True)
class Launch:
    stage: str
    kernel: Kernel
    frame: int | None = None          # frame of the recurrence (or None)
    round: int | None = None          # CNN round (or None)


@dataclass
class Program:
    """Every kernel of the M1 mapping, built from the weights, plus the plans they were built from."""

    weights: np.ndarray
    channels: list[plans.ChannelPlan] = field(init=False)
    cse: plans.CsePlan = field(init=False)
    stage_plans: list[plans.StagePlan] = field(init=False)
    rounds: tuple[tuple[int, ...], tuple[int, ...]] = field(init=False)
    adjacent_dependencies: int = field(init=False)
    kernels: dict[str, Kernel] = field(init=False)

    def __post_init__(self) -> None:
        w = [int(v) for v in self.weights]
        self.rounds = plans.round_tiles()
        self.channels = [plans.plan_channel(w, c) for c in range(16)]
        self.stage_plans = [plans.plan_stage(c, range(layout.TILES)) for c in range(16)]
        self.cse = plans.plan_cse(self.channels)
        k: dict[str, Kernel] = {"reset": rec.reset()}
        for p in range(4):
            k[f"ldg[{p}]"] = cnn.ldg(p)
        k["prepare"] = cnn.prepare()
        self.adjacent_dependencies = 0
        for r in range(16):
            k[f"taps[{r}]"], adjacent = cnn.taps(r, self.channels, self.cse)
            self.adjacent_dependencies += adjacent
        for c in range(16):
            k[f"stage[{c}]"] = cnn.stage(c, self.stage_plans[c])
        for t in range(layout.TILES):
            k[f"move[t{t}]"] = cnn.move(t)
        k["copies"] = rec.copies()
        for index in (16, 17, 18, 19):
            k[f"conv{index}"] = rec.convolution(index, w)
        k["gate"], k["update"], k["save"] = rec.gate(), rec.update(), rec.save()
        for q in range(4):
            k[f"stg_out[q{q}]"] = rec.stg_out(q)
        self.kernels = k

    def tile_of(self, frame: int) -> int:
        first = self.rounds[0]
        return first[frame] if frame < len(first) else self.rounds[1][frame - len(first)]

    def launch_list(self) -> list[Launch]:
        """The launches of one output, in command-list order."""
        k, out = self.kernels, []
        out.append(Launch("reset", k["reset"]))
        frame = 0
        for rnd, tiles in enumerate(self.rounds):
            out += [Launch("input (LDG)", k[f"ldg[{p}]"], round=rnd) for p in range(4)]
            out.append(Launch("prepare", k["prepare"], round=rnd))
            out += [Launch("CNN taps", k[f"taps[{r}]"], round=rnd) for r in range(16)]
            out += [Launch("staging", k[f"stage[{c}]"], round=rnd) for c in range(16)]
            for _ in tiles:
                f = frame
                out.append(Launch("move to R", k[f"move[t{self.tile_of(f)}]"], frame=f))
                out.append(Launch("recurrent copies", k["copies"], frame=f))
                out.append(Launch("conv16 (x)", k["conv16"], frame=f))
                out.append(Launch("conv17 (h)", k["conv17"], frame=f))
                out.append(Launch("gate + update", k["gate"], frame=f))
                if f == layout.FRAMES - 1:
                    out += [Launch("output (conv18/19, save)", k[n], frame=f) for n in ("conv18", "conv19", "save")]
                out.append(Launch("gate + update", k["update"], frame=f))
                frame += 1
        out += [Launch("readout (STG)", k[f"stg_out[q{q}]"]) for q in range(4)]
        return out

    def launches(self) -> list[tuple[str, str, Sequence[int]]]:
        """``[(stage, kernel_name, words)]`` for ``readable.identity`` and ``readable.cost``."""
        return [(launch.stage, launch.kernel.name, launch.kernel.rtl_words(V1)) for launch in self.launch_list()]

    def host_steps(self) -> list[str]:
        """The host and fetch-engine steps around the launches (plain description of ``Path::update``)."""
        return [
            "rx_arm; STORE_WPTR = 0; list_start (the stored update list starts and runs LAUNCH reset)",
            "round 0: the CPU sign-packs frames 0..6 (NEON, 2-bit codes, 4 pixels per byte) into the TX buffer, one "
            "tile row (3 KB) per store DMA; the list's first FETCH.CHIP waits for the round's watermark",
            "FETCH.CHIP packet p of round 0 into an input frame slot before each LAUNCH ldg[p] (p = 0..3)",
            "round 1: the CPU packs and DMAs frames 7..15 while round 0 computes on the array",
            f"after frame {ROUND1_FETCH_AFTER}'s update: the 4 FETCH.CHIPs of round 1",
            "after each stg_out[q]: UNLOAD.DRAM of the 32 x 32 window at R (rows 16..47, words 4..11); the last "
            "closes the receive (4,096 bytes)",
            "list_wait; rx_wait; store_wait; the CPU unpacks the four 32 x 32 phases into the int8 64 x 64 output",
        ]
