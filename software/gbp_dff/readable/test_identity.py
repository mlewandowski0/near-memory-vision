"""The readable GBP-DFF program is the measured program, and it computes the reference's depth map.

    PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/gbp_dff/readable

1. Every launch of one depth map equals, word for word and in order, the recorded deployed run
   (``readable.paths.trace_path("gbp")``: 237 launches, recorded with the C++ host simulator).
2. Development aid, also kept as a test: the same words equal the deployed generator's segments in Python
   (``tools/belief_propagation``: ``gbp_cereals_fast.FastPipelineBuilder("S11")`` + ``focus_cereals.FocusStage``).
3. Functional: the readable kernels, run in the Python functional simulator on the timed case nyu0195, produce
   the four output lane frames of ``focus_fixed`` + ``gbp_fixed.run_pipeline`` bit for bit (skipped if the case
   file, which is generated and not committed, is absent).
"""

from __future__ import annotations

import hashlib
import sys

import pytest

from readable import identity, paths, trace
from software.gbp_dff.readable import program, simulate


def test_launches_equal_the_deployed_trace() -> None:
    deployed = trace.load(paths.trace_path("gbp"))
    result = identity.check_launches(program.launches(), deployed)
    result.raise_if_failed()
    assert result.launches_deployed == 237 and result.distinct_deployed == 20


def test_kernels_equal_the_deployed_generator() -> None:
    """Each readable kernel is the corresponding slice of the deployed 3,170-word program."""
    sys.path[:0] = [str(paths.REPO / "tools" / "belief_propagation")]
    try:
        import focus_cereals as fc
        import gbp_cereals_fast as fast
    except ImportError as exc:                                        # pragma: no cover
        pytest.skip(f"deployed generator not importable: {exc}")
    finally:
        del sys.path[0]
    pb, _stage, kernel = fc.build_combined(program.CONFIG, fast.builder("S11"))
    words = kernel.rtl_words(program.CONFIG)
    assert len(words) == 3170
    segments = pb.segments
    deployed_name = {
        "patch_grid": "level8", "nodes": "level48", "pixels": "level96",
        "patch_to_nodes": "t8_48", "nodes_to_pixels": "t48_96",
    }

    def segment(*names: str) -> list[int]:
        return words[segments[names[0]][0]:segments[names[-1]][1]]

    for name, kern in program.kernels().items():
        level, _, part = name.partition(".")
        if level in ("patch_grid", "nodes", "pixels"):
            base = deployed_name[level]
            want = segment(f"{base}.belief", f"{base}.messages") if part == "iteration" else segment(f"{base}.belief")
        elif name == "focus.threshold":
            want = segment("focus.threshold", "focus.clear")
        else:
            want = segment(deployed_name.get(name, name))
        diff = identity.compare_words(kern.rtl_words(program.CONFIG), want)
        assert diff is None, f"{name}: {diff}"


def test_command_list_shape() -> None:
    """370 commands per depth map: 237 LAUNCH, 128 FETCH.CHIP, 4 UNLOAD.DRAM, END (``cereals/README.md`` 4)."""
    kinds = [c.kind for c in program.command_list()]
    assert len(kinds) == 370
    assert (kinds.count("LAUNCH"), kinds.count("FETCH.CHIP"), kinds.count("UNLOAD.DRAM"), kinds[-1]) == \
        (237, 128, 4, "END")


@pytest.mark.skipif(not simulate.CASE.exists(), reason=f"case file {simulate.CASE} not generated")
@pytest.mark.parametrize("garbage_seed", [None, 1])
def test_functional_output_equals_the_reference(garbage_seed: int | None) -> None:
    """Exact output from zeroed PE memory, and from random PE memory (the previous depth map's leftovers)."""
    result = simulate.run(simulate.load_stack(), program.ITERATIONS, garbage_seed=garbage_seed)
    assert result.mismatches == 0
    # The exported expected lanes of nyu0195 (software/gbp_dff/reference/README.md, "Cereals bundle").
    prefixes = [hashlib.sha256(frame.tobytes()).hexdigest()[:8] for frame in result.output]
    assert prefixes == ["bdb4fa0d", "b479d5ad", "591b639e", "f5ae87b8"]
