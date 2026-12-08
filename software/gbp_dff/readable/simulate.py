"""Run the readable program in the Python functional simulator and compare it with the integer reference.

The simulator (``cereals.FabricSimulator``) executes the kernels' instructions on a model of the 60 x 60 array;
its PE memory persists across launches, as on the board. The host side is modelled directly: before each
``focus.load{l}`` the lane frame of the current slice is placed in the input slot (what FETCH.CHIP does), and
after each ``store{l}`` the capture frame is read (what UNLOAD.DRAM streams out).

The reference is independent of the array program: ``focus_fixed.streaming_focus`` then ``gbp_fixed.run_pipeline``
(``tools/belief_propagation``), plain NumPy.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from cereals import FabricSimulator, Kernel

from . import program
from .layout import LANES

REPO = Path(__file__).resolve().parents[3]
REFERENCE_DIR = REPO / "tools" / "belief_propagation"
#: The timed case: nyu0195 at 120 x 120 (``software/gbp_dff/reference/README.md``); generated, not committed.
CASE = REPO / "build" / "gbp-dff-iob60" / "cases" / "n120" / "nyu0195.npz"


def load_stack(case: Path = CASE) -> np.ndarray:
    """The 32 x 120 x 120 uint8 focal stack of a case file (``clip(rint(sensor_float))``, as ``export.py``)."""
    with np.load(case) as c:
        if "stack" in c.files:
            return c["stack"].astype(np.uint8)
        return np.clip(np.rint(c["sensor_float"]), 0, 255).astype(np.uint8)


def reference_output(stack: np.ndarray, iterations: tuple[int, int, int]) -> list[np.ndarray]:
    """The four expected 60 x 60 output lane frames, from the independent integer reference."""
    if str(REFERENCE_DIR) not in sys.path:
        sys.path.append(str(REFERENCE_DIR))
    import focus_fixed
    import gbp_fixed

    want = focus_fixed.streaming_focus(stack, response_bits=10)
    _, mu = gbp_fixed.run_pipeline(want.observed, want.label.astype(np.int64), tuple(iterations))
    return [((mu[a::2, b::2] >> 1) & 0xFF).astype(np.uint8) for a, b in LANES]


@dataclass
class FunctionalResult:
    iterations: tuple[int, int, int]
    launches: int
    output: list[np.ndarray]
    expected: list[np.ndarray]

    @property
    def mismatches(self) -> int:
        return int(sum(np.count_nonzero(o != e) for o, e in zip(self.output, self.expected)))


def run(stack: np.ndarray, iterations: tuple[int, int, int] = program.ITERATIONS, *,
        garbage_seed: int | None = None, kernels: dict[str, Kernel] | None = None) -> FunctionalResult:
    """Execute every launch of one depth map on the functional simulator; return the four output lane frames.

    ``garbage_seed``: start from PE memory filled with random bits instead of zeros, as on the board, where the
    memory holds the previous depth map's state. An exact output is then evidence (for this input) that the program
    writes every plane before it reads it. ``kernels``: replacements for some of ``program.kernels()``, by name.
    """
    kernels = {**program.kernels(), **(kernels or {})}
    fabric = FabricSimulator(program.CONFIG, trace=False)
    if garbage_seed is not None:
        memory = fabric.backend.mem
        memory[:] = np.random.default_rng(garbage_seed).integers(0, 2, memory.shape, dtype=memory.dtype)
    loaded, slice_index, output = None, 0, []
    for _stage, name, _words in program.launches(iterations):
        if name != loaded:
            fabric.load(kernels[name])                # replaces the program; the PE memory is kept
            loaded = name
        if name.startswith("focus.load"):
            a, b = LANES[int(name[-1])]
            fabric.load_input(stack[slice_index, a::2, b::2])
        fabric.run()
        if name == "focus.slice":
            slice_index += 1
        if name.startswith("store"):
            output.append(fabric.read_output().astype(np.uint8))
    return FunctionalResult(tuple(iterations), len(program.launch_names(iterations)), output,
                            reference_output(stack, iterations))
