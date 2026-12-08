"""The readable DIP program is the measured one, and it computes what the reference computes.

    PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/dip/readable

1. **Word identity** (the primary evidence). The deployed trace holds one output of the program the board ran: frame
   4 of a 4-frame run of the synthetic clip, 65 launches of 41 distinct programs, recorded by the C++ host simulator.
   ``program.launches`` must produce every launch's words exactly, in order.
2. **The one data-dependent kernel.** ``k_sdesc`` holds the frame's search code as immediates. The code used in the
   trace is decoded from the trace's own words and must equal the counter's code of frame 4.
3. **Functional check.** The readable kernels run in the Python functional simulator, launch by launch, and the
   feature plane and the descriptors of every frame must equal those of the independent NumPy reference
   (``software/dip/reference/reference.py``), bit for bit. On the trace's clip the canonical hash must also equal
   the one the C++ host simulator printed when the trace was recorded.
"""

from __future__ import annotations

import gzip
import os
import re
from pathlib import Path

import numpy as np
import pytest

from readable import disasm, identity, paths, trace

import functional
import kernels
import program

TRACE_FRAME = 4                 #: the traced output is the 4th frame after the tracker start
TRACE_LOG = paths.TRACES / "dip" / "run.log.gz"
DRONE = paths.REPO / "build" / "data" / "drone_240" / "frames.u8"
#: Canonical SHA-256 of the 834-frame drone clip on the board, the host simulator and the A53 (software/dip/README.md).
DRONE_SHA256 = "82073c005e91822e047e08f554e20f4a5bef1889ddc5f382e8864ac5dfa7f1f7"


@pytest.fixture(scope="module")
def deployed() -> trace.DeployedRun:
    return trace.load(paths.trace_path("dip"))


def recovered_search_code(words: tuple[int, ...]) -> int:
    """Decode the search code from the words of a deployed ``k_sdesc``: per bit i an OR (bit 1) or an AND (bit 0)."""
    ops = [disasm.name(w) for w in words if disasm.name(w) in ("OR", "AND")]
    assert len(ops) == 8, ops
    return sum((op == "OR") << i for i, op in enumerate(ops))


def test_search_code_of_the_trace(deployed):
    sdesc = [i for i, (_, name, _) in enumerate(program.launches(0)) if name == "k_sdesc"]
    assert sdesc == [1]
    assert recovered_search_code(deployed.words(1)) == program.search_code_of_frame(TRACE_FRAME)
    # the official counter's first codes, as main.cpp's static_assert
    assert [program.search_code(c) for c in (1, 2, 3, 4)] == [0xEF, 0xFE, 0xEE, 0xDF]


def test_launches_equal_the_deployed_trace(deployed):
    readable = program.launches(program.search_code_of_frame(TRACE_FRAME))
    result = identity.check_launches(readable, deployed)
    result.raise_if_failed()
    assert result.launches_deployed == 65 and result.distinct_deployed == 41


def test_kernel_cache_size():
    """The host caches 74 kernels in 1,774 instruction words (k_sdesc's slot included), as its log says."""
    cached = kernels.all_cached_kernels()
    words = sum(len(k.rtl_words()) for k in cached.values()) + len(kernels.k_sdesc(0).rtl_words())
    assert (len(cached) + 1, words) == (74, 1774)
    log = gzip.open(TRACE_LOG, "rt").read()
    assert "[KC] 74 kernels, 1774 / 8064 words" in log


@pytest.mark.parametrize("hyst", [0, 1, 2, 3, 4, 7, 96, 1023])
def test_tracking_objective_orders_like_the_reference(hyst):
    """TRK'' (16 planes) compares every pair of cells like the reference's 4 ISO + hyst F - 4096 NOT BM."""
    rng = np.random.default_rng(hyst)
    iso = rng.integers(-4080, 4081, (2, 20000))
    iso[1, :5000] = iso[0, :5000]                        # many ties in X
    feat = rng.integers(0, 2, (2, 20000)).astype(bool)
    inside = rng.integers(0, 2, (2, 20000)).astype(bool)
    reference = 4 * iso + hyst * feat - 4096 * ~inside
    ours = np.vectorize(kernels.tracking_objective)(iso, feat, inside, hyst)
    assert np.array_equal(np.sign(reference[0] - reference[1]), np.sign(ours[0] - ours[1]))
    assert ours.min() >= -(1 << 15) and ours.max() < (1 << 15)


def trace_run_hash() -> str:
    match = re.search(r"sha256_fabric=([0-9a-f]{64})", gzip.open(TRACE_LOG, "rt").read())
    assert match
    return match.group(1)


def test_simulator_equals_reference_on_the_trace_clip():
    checks, h_sim, h_ref = functional.run(functional.synthetic_clip(4))
    assert all(c.feature_mismatches == 0 and c.descriptor_mismatches == 0 for c in checks), checks
    assert all(c.features > 0 for c in checks)
    assert h_sim == h_ref == trace_run_hash()


def test_simulator_equals_reference_on_30_synthetic_frames():
    checks, h_sim, h_ref = functional.run(functional.synthetic_clip(30))
    assert sum(c.feature_mismatches + c.descriptor_mismatches for c in checks) == 0
    assert h_sim == h_ref


@pytest.mark.skipif(not os.environ.get("DIP_READABLE_DRONE") or not Path(DRONE).exists(),
                    reason="set DIP_READABLE_DRONE=1 (about 4 minutes) with build/data/drone_240 in place")
def test_simulator_reproduces_the_board_hash_on_the_drone_clip():
    clip = np.fromfile(DRONE, np.uint8).reshape(-1, 240, 240)
    checks, h_sim, h_ref = functional.run(clip)
    assert len(checks) == 834
    assert h_sim == h_ref == DRONE_SHA256
