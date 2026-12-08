"""The readable PyrLK program is the measured one, and it computes the reference's field.

    PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/pyrlk/readable

1. Word identity (the primary evidence): the 157 launches of one stream output, built here with KernelBuilder,
   equal the deployed trace (``readable.paths.trace_path("pyrlk")``: unit 3 of a stream-mode run of the C++ host
   simulator on ``reference.py synth --units 3``) word for word and in order. The deployed program ran bit-exactly on
   the KV260 (272,467 checked fields, ``software/pyrlk/README.md``).
2. The modelled cost of that output is the published 97,088 array cycles.
3. The functional check: the Python simulator runs the readable kernels over a stream of frames, memory kept from
   output to output as on the board, and every field equals ``reference.py``'s ``lkpyr_field``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from readable import cost, identity, paths, trace

import program
import simulate

#: Published model cycles per output (``software/pyrlk/README.md``: cycles.py, equal to Verilator on every program).
PUBLISHED_CYCLES = 97_088
DRONE = paths.REPO / "build" / "data" / "drone_180" / "frames.u8"


def test_launches_equal_the_deployed_trace():
    deployed = trace.load(paths.trace_path("pyrlk"))
    result = identity.check_launches(program.launch_words(), deployed)
    result.raise_if_failed()
    assert result.launches_readable == 157 and result.distinct_deployed == 60


def test_every_kernel_built_is_launched():
    launched = {launch.name for launch in program.launches()}
    assert launched == set(program.kernels())


def test_only_the_declared_plane_reuse():
    """One kernel reuses scratch planes of another field for a later step; nothing else overlaps."""
    reuses = {name: k.reuses for name, k in program.kernels().items() if k.reuses}
    assert reuses == {"coarse_warp": [("cw_chain2", "tmp2")]}


def test_modelled_cycles_are_the_published_figure():
    rows = cost.cost_launches(program.launch_words())
    assert sum(row.cost.command_cycles for row in rows) == PUBLISHED_CYCLES


def test_simulator_matches_the_reference_on_the_traced_stream():
    """The five stream outputs of ``reference.py synth --units 3`` (the traced run's input; output 3 is the trace)."""
    frames = simulate.synthetic_pairs(3).reshape(-1, simulate.FRAME_SIDE, simulate.FRAME_SIDE)
    assert simulate.mismatches(frames) == [0] * 5


def test_simulator_matches_the_reference_on_large_motion():
    """The 6 px pair of ``synth --units 8``: block shifts and level-1 shifts are exercised."""
    pairs = simulate.synthetic_pairs(8)
    assert simulate.mismatches(pairs[7]) == [0]


@pytest.mark.skipif(not Path(DRONE).exists(), reason=f"{DRONE} not available")
def test_simulator_matches_the_reference_on_the_drone_clip():
    """The first 8 stream outputs of the measured clip (build/data/drone_180)."""
    frames = np.fromfile(DRONE, np.uint8).reshape(-1, simulate.FRAME_SIDE, simulate.FRAME_SIDE)
    assert simulate.mismatches(frames[:9]) == [0] * 8
