"""The readable fViT program is the deployed one: words, command list and store image; and it computes the model.

    PYTHONPATH=simulation:software/common .venv/bin/python -m pytest -q software/fvit/readable

1. **Kernels and launches** (mandatory): every launch of one output equals the deployed trace word for word, in
   order, at 6 passes (fViT, 1,561 launches) and 3 passes (fViT-small, 814).
2. **Command list**: the readable list (FETCH.CHIP / LAUNCH / SPILL.CHIP / UNLOAD.DRAM / END, with every address and
   field) equals the bytes the deployed C++ list builder recorded (``lists.txt`` of the 26 October session, whose
   ``programs.txt`` is byte-identical to the trace's kernels), LAUNCH resolved through the deployed kernel cache.
3. **Store image**: the resident weight, bias, norm and constant frames equal the deployed ``resident.bin``.
4. **Function**: the readable command list, run in the Python functional simulator (with the RTL's MAC-lane
   semantics), reproduces every intermediate of the archive's test vectors and the latent, bit for bit, for crop 16.
"""

from __future__ import annotations

import pytest

from readable import identity, paths, trace

import layout
import model
import program
import simulate

TRACES = {6: "fvit_x2tokf_p6", 3: "fvit_x2tokf_p3"}
CROP = 15          # the traced output: crop 16 of the archive's test vectors (0-based 15)


@pytest.fixture(scope="module")
def archive() -> dict:
    if not model.ARCHIVE.exists():
        pytest.skip(f"{model.ARCHIVE} missing: run software/fvit/reference/fetch_archive.sh")
    return model.load_archive()


@pytest.fixture(scope="module")
def outputs(archive) -> dict:
    return {n: program.one_output(archive, n) for n in TRACES}


def test_layout_is_consistent():
    layout.check_layout()


@pytest.mark.parametrize("n_passes", sorted(TRACES))
def test_launches_equal_the_deployed_trace(outputs, n_passes):
    commands, _ = outputs[n_passes]
    deployed = trace.load(paths.trace_path(TRACES[n_passes]))
    identity.check_launches(program.launches(commands), deployed).raise_if_failed()


@pytest.mark.parametrize("n_passes", sorted(TRACES))
def test_command_list_equals_the_deployed_list(outputs, n_passes):
    run = program.deployed_run(n_passes)
    if run is None:
        pytest.skip("the deployed session's lists.txt / programs.txt are not available")
    commands, _ = outputs[n_passes]
    readable = [program.comparable(c) for c in commands]
    deployed = [program.comparable(c) for c in run.commands]
    assert len(readable) == len(deployed)
    for i, (r, d) in enumerate(zip(readable, deployed)):
        assert r == d, f"command {i}: readable {r[:4]}, deployed {d[:4]}"


def test_setup_kernels_are_deployed_kernels(archive):
    """The set-up kernels (not in the per-output trace) are among the deployed kernel cache's programs."""
    folder = program.DEPLOYED_SESSION / "x2tokf_p6" / "programs.txt"
    if not folder.exists():
        pytest.skip("the deployed session's programs.txt is not available")
    deployed = {tuple(int(w, 16) for w in line.split()[2:]) for line in folder.read_text().splitlines()}
    store_map = program.store_map(model.model_constants(archive, 6), program.layers(), 6)
    for c in simulate.setup_commands(store_map):
        if isinstance(c, program.Launch):
            assert c.words in deployed, c.kernel


@pytest.mark.parametrize("n_passes", sorted(TRACES))
def test_resident_image_equals_the_deployed_store(archive, n_passes):
    run = program.deployed_run(n_passes)
    if run is None or run.resident is None:
        pytest.skip("the deployed session's resident.bin is not available")
    assert program.resident_image(archive, n_passes) == run.resident


@pytest.mark.parametrize("n_passes", sorted(TRACES))
def test_functional_simulation_reproduces_the_test_vectors(archive, n_passes):
    checks, _ = simulate.check_output(archive, n_passes, CROP)
    expected = 2 + 14 * n_passes + 1        # pictures, x0, 14 tensors a pass (scores and attn included), latent
    assert len(checks) == expected
    bad = [c for c in checks if c.mismatches]
    assert not bad, f"{len(bad)} stages differ, first: {bad[0]}"
