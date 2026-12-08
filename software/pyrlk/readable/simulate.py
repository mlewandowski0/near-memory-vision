"""Run one output of the readable program in the Python functional simulator and compare it with the reference.

The simulator (``cereals.FabricSimulator``, the NumPy model of the 60 x 60 array) executes the kernels' IR
instruction by instruction; its memory persists between launches, as the array's does. The host's part is played
here as on the board: before the output, frame u is loaded into ``frame_new`` (the stream's "prime"); then the
launches run in order, each ``load_region_r`` after staging pixel (r // 3, r % 3) of every block of frame u + 1 in
the input buffer (what the fetch engine does), and each ``store_field_byte_k`` followed by reading the output
buffer. The three bytes per PE are the 24-bit field ``Fu | Fv << 12``.

The reference is ``software/pyrlk/reference/reference.py`` (``lkpyr_field``), an independent NumPy specification.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
from cereals import FabricConfig, FabricSimulator

import program
from layout import FRAME_SIDE, R, REGIONS

REPO = Path(__file__).resolve().parents[3]
REFERENCE = REPO / "software" / "pyrlk" / "reference" / "reference.py"


def reference_module() -> ModuleType:
    """``reference.py`` loaded from its path (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location("pyrlk_reference", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def region_image(frame: np.ndarray, region: int) -> np.ndarray:
    """Pixel (region // 3, region % 3) of every 3 x 3 block: the 60 x 60 input frame of one LDG kernel."""
    return frame[region // R::R, region % R::R]


def run_stream(frames: np.ndarray, config: FabricConfig | None = None) -> list[np.ndarray]:
    """The fields of the stream outputs (frames[u], frames[u + 1]), u = 0 .. len(frames) - 2, in one simulator.

    As on the board, the array's memory is never cleared: each output finds the previous frame where the last one
    left it, and only the new frame is loaded. Returns one (60, 60, 2) uint16 field (Fu, Fv) per output.
    """
    assert frames.ndim == 3 and frames.shape[1:] == (FRAME_SIDE, FRAME_SIDE) and len(frames) >= 2
    fabric = FabricSimulator(config or FabricConfig.cereals_v1(), trace=False)
    kernels = {name: k.build() for name, k in program.kernels().items()}

    def launch(name: str) -> None:
        fabric.load(kernels[name])
        fabric.run()

    for r in range(REGIONS):                                        # prime: frame 0 into frame_new
        fabric.load_input(region_image(frames[0], r))
        launch(f"load_region_{r}")
    fields = []
    for new in frames[1:]:
        packed = np.zeros(fabric.shape, dtype=np.uint32)
        for item in program.launches():
            if item.name.startswith("load_region_"):
                fabric.load_input(region_image(new, int(item.name.rsplit("_", 1)[1])))
            launch(item.name)
            if item.name.startswith("store_field_byte_"):
                byte = int(item.name.rsplit("_", 1)[1])
                packed |= fabric.read_output().astype(np.uint32) << (8 * byte)
        fields.append(np.stack([packed & 0xFFF, (packed >> 12) & 0xFFF], axis=-1).astype(np.uint16))
    return fields


def run_output(previous: np.ndarray, new: np.ndarray, config: FabricConfig | None = None) -> np.ndarray:
    """The field of one output (previous -> new), from a fresh simulator."""
    return run_stream(np.stack([previous, new]), config)[0]


def synthetic_pairs(units: int = 8, seed: int = 2026) -> np.ndarray:
    """``reference.py synth`` at 180 px, in memory: (units, 2, 180, 180) uint8 (texture moved 0.3 .. 6 px)."""
    import contextlib
    import io
    import tempfile

    ref = reference_module()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        path = Path(tmp) / "pairs.u8"
        ref.synth(path, units=units, seed=seed, N=FRAME_SIDE)
        return np.fromfile(path, np.uint8).reshape(units, 2, FRAME_SIDE, FRAME_SIDE)


def mismatches(frames: np.ndarray) -> list[int]:
    """For a stream of frames: per output, the number of the 7,200 field values that differ from the reference."""
    ref = reference_module()
    return [int(np.count_nonzero(field != ref.lkpyr_field(frames[u], frames[u + 1])))
            for u, field in enumerate(run_stream(frames))]
