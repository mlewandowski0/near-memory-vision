"""Run the readable program in the Python functional simulator and compare it with the reference, bit for bit.

The simulator (``cereals.FabricSimulator``, the NumPy model of the 60 x 60 array) executes the kernels of
``program.py`` launch by launch, with its state kept between launches as on the board. The host side is played by
this module, with the same data the command list moves:

* before each ``k_ldg(r)`` / ``k_ldg_border(r)``: the input frame slot holds the sub-image ``frame[ry::4, rx::4]`` of
  region r (what FETCH.CHIP copies from the store);
* after each ``k_stg_f``: the output byte of every PE carries F of 8 regions, one per bit (what the sparse
  UNLOAD.DRAM sends, as records of the non-zero bytes);
* after the checking-only ``k_stg_desc(r)``: the output byte is DESC of region r.

The independent reference is ``software/dip/reference/reference.py`` (``Tracker``, setting S10). It never sees the
array program, and this module never sees the reference's internals: only the two outputs are compared.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from cereals import FabricConfig, FabricSimulator, Kernel

import program
from layout import ARRAY_SIDE, N, R, V

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "reference.py"
BORDER = 6


def load_reference():
    """Import ``software/dip/reference/reference.py`` as a module (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location("dip_reference", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("dip_reference", module)
    spec.loader.exec_module(module)
    return module


def sub_image(image: np.ndarray, region: int) -> np.ndarray:
    """The 60 x 60 polyphase sub-image of a region: ``image[ry::4, rx::4]``."""
    ry, rx = divmod(region, R)
    return np.ascontiguousarray(image[ry::R, rx::R])


def border_mask() -> np.ndarray:
    bm = np.zeros((N, N), dtype=np.uint8)
    bm[BORDER:N - BORDER, BORDER:N - BORDER] = 1
    return bm


@dataclass
class Board:
    """The array (functional simulator) plus the host's side of the command lists."""

    fabric: FabricSimulator
    transform: Callable[[Kernel], Kernel] | None = None     # a what-if variant of every kernel (analysis.py)

    @classmethod
    def new(cls, transform: Callable[[Kernel], Kernel] | None = None) -> "Board":
        return cls(FabricSimulator(FabricConfig.cereals_v1(), trace=False), transform)

    def launch(self, kernel: Kernel) -> None:
        if self.transform is not None:
            kernel = self.transform(kernel)
        self.fabric.load(kernel)                 # the state planes stay; only the instruction memory changes
        self.fabric.backend.execute()            # functional only: the cycle model is cost.py's job

    def start_tracker(self) -> None:
        bm = border_mask()
        for cmd in program.tracker_start():
            if cmd.op != "LAUNCH":
                continue
            if cmd.kernel.name.startswith("k_ldg_bm_"):
                self.fabric.load_input(sub_image(bm, int(cmd.kernel.name.rsplit("_", 1)[1])))
            self.launch(cmd.kernel)

    def frame(self, image: np.ndarray, search: int) -> np.ndarray:
        """Run one frame's list; return the 240 x 240 feature plane read back by the two k_stg_f."""
        features = np.zeros((N, N), dtype=np.uint8)
        for cmd in program.frame_list(search):
            if cmd.op != "LAUNCH":
                continue
            name = cmd.kernel.name
            if name.startswith("k_ldg_"):
                self.fabric.load_input(sub_image(image, int(name.rsplit("_", 1)[1])))
            self.launch(cmd.kernel)
            if name.startswith("k_stg_f_"):
                first = 8 * int(name.rsplit("_", 1)[1])
                byte = self.fabric.read_output().astype(np.uint8)
                for b in range(8):
                    ry, rx = divmod(first + b, R)
                    features[ry::R, rx::R] = (byte >> b) & 1
        return features

    def descriptors(self) -> np.ndarray:
        """The checking-only descriptor readback: DESC of every pixel."""
        desc = np.zeros((N, N), dtype=np.uint8)
        for cmd in program.descriptor_readback():
            if cmd.op != "LAUNCH":
                continue
            self.launch(cmd.kernel)
            ry, rx = divmod(int(cmd.kernel.name.rsplit("_", 1)[1]), R)
            desc[ry::R, rx::R] = self.fabric.read_output().astype(np.uint8)
        return desc


@dataclass
class FrameCheck:
    frame: int
    search_code: int
    features: int
    feature_mismatches: int
    descriptor_mismatches: int


def run(clip: np.ndarray, transform: Callable[[Kernel], Kernel] | None = None
        ) -> tuple[list[FrameCheck], str, str]:
    """Track ``clip`` (frames x 240 x 240 uint8) on the simulator and with the reference.

    ``transform``: run a modified version of every kernel instead (for a what-if; ``None`` runs the program itself).

    Returns one check per frame and the canonical SHA-256 of both runs (per frame: the 240 x 240 feature bytes, then
    the descriptors with feature-free cells zeroed; ``reference.py canonical_update``).
    """
    ref = load_reference()
    tracker = ref.Tracker(N, ref.PRESETS["s10"])
    board = Board.new(transform)
    board.start_tracker()
    h_sim, h_ref = hashlib.sha256(), hashlib.sha256()
    checks = []
    assert ARRAY_SIDE * R == N and V == 16
    for t, image in enumerate(clip, start=1):
        s = program.search_code_of_frame(t)
        f_sim = board.frame(image, s) == 1
        d_sim = board.descriptors()
        f_ref, d_ref = tracker.step(image)
        ref.canonical_update(h_sim, f_sim, d_sim)
        ref.canonical_update(h_ref, f_ref, d_ref)
        checks.append(FrameCheck(t, s, int(f_ref.sum()), int((f_sim != f_ref).sum()),
                                 int((f_ref & (d_sim != (d_ref & 0xFF))).sum())))
    return checks, h_sim.hexdigest(), h_ref.hexdigest()


def synthetic_clip(frames: int) -> np.ndarray:
    """The clip the deployed trace was recorded on: ``reference.py synth --n 240 --frames 4`` (seed 2026)."""
    import tempfile

    ref = load_reference()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "clip.u8"
        ref.synth(path, n=N, frames=frames)
        return np.fromfile(path, np.uint8).reshape(frames, N, N)
