"""The readable PixelRNN program is the deployed one, and it computes the reference's output.

    PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/pixelrnn/readable

1. **Word identity** (the primary evidence): the 178 launches of one output equal, word for word and in order, the
   launches the deployed program executed (C++ host-simulator trace of update 7 of the ``pixelrnn-packed`` bundle).
   The deployed program is the one measured on the KV260, bit-exact on every checked output.
2. **Functional check**: the readable program, run in the Python functional simulator, gives for each sequence of
   the diagnostic bundle exactly the bundle's expected output, gate and hidden state of frame 15, and exactly what the
   independent NumPy reference (``software/pixelrnn/reference/reference.py``) computes, for those sequences and for
   seeded random ones. The sequences run back to back on one simulated array, as on the board.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache

import numpy as np
import pytest
from cereals import FabricSimulator

import layout
import plans
import simulate
from program import BUNDLE, V1, Program, load_weights
from readable import identity, paths, trace

REFERENCE = paths.REPO / "software/pixelrnn/reference/reference.py"


@lru_cache(maxsize=1)
def program() -> Program:
    return Program(load_weights())


def reference_module():
    spec = importlib.util.spec_from_file_location("pixelrnn_reference", REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_output(sequence: np.ndarray, weights: np.ndarray, threshold: float) -> dict:
    """The reference's maps of frame 15 (h = +1 at the start)."""
    ref, h, maps = reference_module(), None, None
    w = weights.reshape(20, 5, 5)
    for frame in sequence:
        maps = ref.frame(frame, h, w, threshold)
        h = maps["hidden"]
    return maps


def threshold() -> float:
    """The CNN threshold of the bundle (``decoder.f32`` element 6; reference/README.md)."""
    return float(np.fromfile(BUNDLE / "decoder.f32", dtype=np.float32)[6])


# ── 1. word identity ──────────────────────────────────────────────────────────────────────────────────────────────
def test_launches_equal_the_deployed_trace():
    deployed = trace.load(paths.trace_path("pixelrnn"))
    result = identity.check_launches(program().launches(), deployed)
    result.raise_if_failed()
    assert result.launches_deployed == 178 and result.distinct_deployed == 59


def test_plans_match_the_runner_summary():
    """The plans the runner prints at start-up (README 2.1, 2.4): 32 shared terms, no back-to-back tap macros,
    round 0 in tiles 1, 3..8."""
    p = program()
    assert len(p.cse.terms) == 32 and p.cse.cost == 506
    assert p.adjacent_dependencies == 0
    assert p.rounds[0] == (1, 3, 4, 5, 6, 7, 8)


def test_memory_map_holds_what_the_kernels_use():
    p = program()
    terms = layout.FIELD["shared_terms"]
    assert all(terms.start <= s and s + layout.TERM_BITS <= terms.start + terms.bits
               for s in layout.term_slots(len(p.cse.terms)))
    chunks = layout.FIELD["shared_chunks"]
    w = [int(v) for v in p.weights]
    most = max(len(plans.shared_triples(plans.recurrent_inputs(w, c))[0]) for c in (16, 17, 18, 19))
    assert layout.SHARED_CHUNKS + 2 * most <= chunks.start + chunks.bits
    assert all(f.start + f.bits <= layout.USABLE_PLANES for f in layout.FIELDS)


# ── 2. functional check ───────────────────────────────────────────────────────────────────────────────────────────
def _sign_image(fabric: FabricSimulator, address: int) -> np.ndarray:
    """A polyphase sign image of R (4 planes from ``address``) as a 64 x 64 array of ±1."""
    out = np.zeros((64, 64), dtype=np.int8)
    r = slice(layout.REGION_ORIGIN, layout.REGION_ORIGIN + layout.REGION_SIDE)
    for q in range(4):
        out[(q & 1)::2, (q >> 1)::2] = 1 - 2 * fabric.backend.read_memory(address + q, 1)[r, r].astype(np.int8)
    return out


def test_simulated_bundle_sequences_equal_expected_and_reference():
    p = program()
    inputs = np.fromfile(BUNDLE / "inputs.f32", dtype=np.float32).reshape(-1, 16, 64, 64)
    expected = np.fromfile(BUNDLE / "expected.i8", dtype=np.int8).reshape(-1, 16, 23, 64, 64)
    fabric = FabricSimulator(V1, trace=False)
    for address, plane in simulate.constant_planes([int(v) for v in p.weights]).items():
        fabric.backend.set_register_content_ints_grid(address, 1, plane.tolist())
    for s, sequence in enumerate(inputs):
        out = simulate.run_sequence(p, sequence, fabric)
        ref = reference_output(sequence, p.weights, threshold())
        np.testing.assert_array_equal(out, expected[s, 15, 20], err_msg=f"sequence {s}: output vs expected.i8")
        np.testing.assert_array_equal(out, ref["output"], err_msg=f"sequence {s}: output vs reference.py")
        np.testing.assert_array_equal(_sign_image(fabric, layout.FIELD["gate"].start), expected[s, 15, 21])
        np.testing.assert_array_equal(_sign_image(fabric, layout.FIELD["hidden"].start + 4), expected[s, 15, 22])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_simulated_random_sequences_equal_reference(seed):
    """Seeded random sign sequences (mixtures of -1, 0, +1 at varying densities) against the reference."""
    rng = np.random.default_rng(20261113 + seed)
    density = rng.uniform(0.1, 0.9, size=(16, 1, 1))
    sequence = (rng.choice([-1.0, 1.0], size=(16, 64, 64)) * (rng.random((16, 64, 64)) < density)).astype(np.float32)
    p = program()
    np.testing.assert_array_equal(simulate.run_sequence(p, sequence),
                                  reference_output(sequence, p.weights, threshold())["output"])
