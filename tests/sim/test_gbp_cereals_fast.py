"""The faster GBP program stages (gbp_cereals_fast.py) must match gbp_fixed.run_pipeline bit for
bit, and the deployed program must stay word for word the one the board runs.

The stage checks run on a 12x12 fabric (2x2 patches), as test_gbp_cereals_pipeline.py does: every
level's messages and the read-out are compared. Two inputs: a smooth step, and a 0/31 depth edge,
which drives |MU - MJ| through every Huber step.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "belief_propagation"))

import gbp_cereals_fast as fast  # noqa: E402
import gbp_cereals_pipeline as gp  # noqa: E402
from cereals import FabricConfig  # noqa: E402

# program.bin of build/gbp-cereals-export/nyu0195 (research/paper/gaussian_bp_depth_2026-09-28).
DEPLOYED_PROGRAM_SHA256 = "a2a401ae0e1d4321b3ce6527a1a6cba3bbd1882f88fca6f99322277f999ceeb1"


def inputs(kind, n=24):
    rng = np.random.default_rng(3 if kind == "step" else 11)
    obs = rng.random((n, n)) < 0.25
    if kind == "step":
        z = 6 + 16 * (np.arange(n)[None, :] >= n // 2) + rng.normal(0, 1.5, (n, n))
    else:
        z = np.where((np.arange(n)[:, None] // 5 + np.arange(n)[None, :] // 7) % 2 == 0, 0, 31) + rng.normal(0, 1, (n, n))
    return obs, np.clip(np.round(z), 0, 31).astype(np.int64)


@pytest.mark.parametrize("kind", ["step", "edge"])
@pytest.mark.parametrize("stage", [s for s in fast.STAGES if s != "S0"])
def test_stage_matches_integer_reference(stage, kind):
    obs, z = inputs(kind)
    make = fast.builder(stage)
    report, mu, mu_ref = gp.run(obs, z, iters=(2, 2, 2), config=FabricConfig(patches_per_side=2), verbose=False,
                                build=lambda: (lambda pb: (pb, pb.build()))(make()))
    assert report["mismatches"] == {k: 0 for k in report["mismatches"]}
    assert np.array_equal(mu, mu_ref)


def test_deployed_program_unchanged():
    words = gp.PipelineBuilder().build().rtl_words(FabricConfig.release_20260930())
    blob = b"".join(int(w).to_bytes(4, "little") for w in words)
    assert hashlib.sha256(blob).hexdigest() == DEPLOYED_PROGRAM_SHA256
    assert fast.builder("S0") is gp.PipelineBuilder


def test_stages_keep_segments_and_shrink():
    deployed = gp.PipelineBuilder()
    n_deployed = len(deployed.build().program)
    previous = n_deployed
    for stage in [s for s in fast.STAGES if s != "S0"]:
        pb = fast.FastPipelineBuilder(stage)
        n = len(pb.build().program)
        assert list(pb.segments) == list(deployed.segments)
        assert n <= previous
        previous = n
    assert previous < n_deployed
